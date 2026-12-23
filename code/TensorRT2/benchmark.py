"""Run MobileNetV2's FP16 × CUDA Graph experiment on the existing TensorRT 10.8 setup."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "TensorRT"
sys.path.insert(0, str(BASE))

import numpy as np

from baseline import MODEL, MODEL_SHA, SHAPE, build_engine, execute, metrics, ort, prepare_image, prepare_sdk

MODES = {
    "baseline": ("fp32.plan", False),
    "fp16": ("fp16.plan", False),
    "graph": ("fp32.plan", True),
    "fp16_graph": ("fp16.plan", True),
}
ORDERS = [
    ("baseline", "fp16", "fp16_graph", "graph"),
    ("fp16", "graph", "baseline", "fp16_graph"),
    ("graph", "fp16_graph", "fp16", "baseline"),
    ("fp16_graph", "baseline", "graph", "fp16"),
]
WARMUP_MS = 500
DURATION_S = 10


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gpu_status(fields):
    return subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], text=True
    ).strip()


def prepare_inputs(run):
    inputs = run / "inputs"
    inputs.mkdir()
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    samples = ["astronaut.png", "chelsea.png", "coffee.png", "motorcycle_left.png", "rocket.jpg"]
    sources = [BASE / "dog.jpg", *(ROOT / "samples" / name for name in samples)]
    for source in sources:
        _, tensor = prepare_image(source)
        tensor.tofile(inputs / f"{source.stem}.bin")
        np.save(inputs / f"{source.stem}.npy", session.run(None, {"input": tensor})[0].ravel())


def infer(exe, run, mode, sample, name, *timing):
    engine, graph = MODES[mode]
    graph_args = ["--useCudaGraph"] if graph else []
    return execute(exe, run, name, "--loadEngine=" + engine, "--shapes=" + SHAPE,
                   f"--loadInputs=input:inputs/{sample}.bin", f"--exportOutput={name}.json",
                   *graph_args, *timing)


def verify_config(log, mode):
    uses_graph = MODES[mode][1]
    expected = "Enabled" if uses_graph else "Disabled"
    if f"CUDA Graph: {expected}" not in log or "Data transfers: Enabled" not in log or "Inference Streams: 1" not in log:
        raise ValueError(f"Inference settings do not match {mode}")
    if uses_graph and "Successfully captured CUDA graph for the current execution context" not in log:
        raise ValueError(f"Missing successful CUDA Graph capture for {mode}")
    for line in log.splitlines():
        if re.search(r"(cuda.graph|capture)", line, re.I) and re.search(r"fail|fallback|ignor|not support", line, re.I):
            raise ValueError(line)


def diff(reference, actual):
    def softmax(scores):
        weights = np.exp(scores - scores.max())
        return weights / weights.sum()

    ranked = np.argsort(-reference, kind="stable")[:5]
    predicted = np.argsort(-actual, kind="stable")[:5]
    delta = np.abs(actual - reference)
    return dict(top1_match=bool(ranked[0] == predicted[0]),
                top5_order_match=bool(np.array_equal(ranked, predicted)),
                top5_set_match=bool(set(ranked) == set(predicted)),
                max_abs_logit=float(delta.max()), mae_logit=float(delta.mean()),
                max_abs_probability=float(np.abs(softmax(actual) - softmax(reference)).max()))


def logits(path):
    values = np.array(json.loads(path.read_text())[0]["values"], dtype=np.float64)
    if values.shape != (1000,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid output {path}")
    return values


def summarize(run):
    rounds = []
    samples = sorted(tensor.stem for tensor in (run / "inputs").glob("*.bin"))
    reference = {sample: np.load(run / "inputs" / f"{sample}.npy").astype(np.float64) for sample in samples}
    output_rows = []
    summaries = []
    states = json.loads((run / "gpu_samples.json").read_text(encoding="utf-8"))
    labels = (BASE / "imagenet_classes.txt").read_text(encoding="utf-8").splitlines()
    for mode in MODES:
        rows = []
        timings = []
        host_times = []
        for block, order in enumerate(ORDERS, 1):
            name = f"round{block}_{mode}"
            log = (run / f"{name}.log").read_text(errors="replace", encoding="utf-8")
            verify_config(log, mode)
            row = metrics(log, block)
            trace = json.loads((run / f"{name}_times.json").read_text())
            latency = np.array([entry["latencyMs"] for entry in trace])
            if len(latency) != row["queries"] or not np.isclose(latency.mean(), row["latency_mean_ms"], atol=0.0001):
                raise ValueError(f"Raw trace disagrees with round summary for {name}")
            wall_time = float(re.search(r"Total Host Walltime: ([0-9.]+) s", log)[1])
            timings.extend(latency)
            host_times.append(wall_time)
            checks = diff(reference["dog"], logits(run / f"{name}.json"))
            rows.append(dict(mode=mode, position=order.index(mode) + 1, **row, wall_s=wall_time,
                             gpu_before=states[name]["before"], gpu_after=states[name]["after"],
                             dog_top1_match=checks["top1_match"], dog_max_abs_logit_cpu=checks["max_abs_logit"]))
        rounds.extend(rows)

        mode_checks = []
        for sample in samples:
            suffix = "round4_" if sample == "dog" else "check_" + sample + "_"
            base = logits(run / f"{suffix}baseline.json")
            actual = logits(run / f"{suffix}{mode}.json")
            cpu = reference[sample]
            for key, values in [("cpu", cpu), ("baseline", base)]:
                result = dict(mode=mode, sample=sample, reference=key, **diff(values, actual),
                              ref_class=labels[values.argmax()], actual_class=labels[actual.argmax()])
                output_rows.append(result)
                mode_checks.append(result)

        summary = dict(mode=mode, runs=len(rows), queries=len(timings),
                       mean_ms=float(np.mean(timings)), p50_ms=float(np.percentile(timings, 50)),
                       p95_ms=float(np.percentile(timings, 95)), p99_ms=float(np.percentile(timings, 99)),
                       qps=len(timings) / sum(host_times),
                       qps_min=min(r["qps"] for r in rows), qps_max=max(r["qps"] for r in rows),
                       gpu_ms=float(np.average([r["gpu_mean_ms"] for r in rows], weights=[r["queries"] for r in rows])),
                       enqueue_ms=float(np.average([r["enqueue_mean_ms"] for r in rows], weights=[r["queries"] for r in rows])))
        for key in ("cpu", "baseline"):
            checked = [r for r in mode_checks if r["reference"] == key]
            summary[f"consistency_{key}"] = dict(
                images=len(checked), top1=sum(r["top1_match"] for r in checked),
                top5_set=sum(r["top5_set_match"] for r in checked),
                top5_order=sum(r["top5_order_match"] for r in checked),
                max_abs_logit=max(r["max_abs_logit"] for r in checked),
                mae_logit=float(np.mean([r["mae_logit"] for r in checked])),
                max_abs_probability=max(r["max_abs_probability"] for r in checked))
        summaries.append(summary)

    base = summaries[0]
    for item in summaries:
        item["delta_qps_pct"] = 100 * (item["qps"] / base["qps"] - 1)
        item["delta_mean_pct"] = 100 * (item["mean_ms"] / base["mean_ms"] - 1)
        item["delta_p95_pct"] = 100 * (item["p95_ms"] / base["p95_ms"] - 1)
    same_engine = []
    for sample in samples:
        suffix = "round4_" if sample == "dog" else "check_" + sample + "_"
        for mode, graph in [("baseline", "graph"), ("fp16", "fp16_graph")]:
            same_engine.append(dict(sample=sample, engine=MODES[mode][0],
                                    **diff(logits(run / f"{suffix}{mode}.json"),
                                           logits(run / f"{suffix}{graph}.json"))))

    save_csv(run / "rounds.csv", rounds)
    save_csv(run / "output_consistency.csv", output_rows)
    save_csv(run / "graph_consistency.csv", same_engine)
    save_csv(run / "comparison.csv", [{k: v for k, v in row.items() if not isinstance(v, dict)} for row in summaries])
    save_json(run / "summary.json", dict(configurations=summaries, samples=samples,
                                       max_abs_logit_graph_only=max(r["max_abs_logit"] for r in same_engine)))
    for row in summaries:
        print(f"{row['mode']}: {row['qps']:.2f} img/s, mean {row['mean_ms']:.4f} ms, p95 {row['p95_ms']:.4f} ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--summarize", type=Path, help="Recompute tables from completed logs and traces")
    action.add_argument("--baseline-engine", type=Path, help="Reuse a compatible default FP32 TensorRT plan")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize.resolve())
        return

    if sha256(MODEL) != MODEL_SHA:
        raise ValueError("ONNX model checksum mismatch")
    if args.baseline_engine and not args.baseline_engine.is_file():
        parser.error(f"Baseline engine not found: {args.baseline_engine}")
    exe = prepare_sdk()
    run = ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True)
    print(run, flush=True)
    prepare_inputs(run)
    if args.baseline_engine:
        shutil.copyfile(args.baseline_engine, run / "fp32.plan")
    else:
        build_engine(exe, run, "build_fp32", "fp32.plan")
    log = build_engine(exe, run, "build_fp16", "fp16.plan", "--fp16")
    if "Precision: FP32+FP16" not in log:
        raise ValueError("FP16 build did not report mixed precision")

    save_json(run / "environment.json", dict(
        gpu=gpu_status("name,memory.total,driver_version,driver_model.current"),
        python=sys.version.split()[0], onnxruntime=ort.__version__, numpy=np.__version__,
        baseline_engine_source="provided" if args.baseline_engine else "built",
        model_sha256=MODEL_SHA, input_shape=SHAPE, warmup_ms=WARMUP_MS, duration_s=DURATION_S,
        engine_sha256={name: sha256(run / name) for name in ("fp32.plan", "fp16.plan")},
        sample_sha256={p.stem: sha256(p) for p in (run / "inputs").glob("*.bin")}, orders=ORDERS))
    snapshots = {}
    for block, order in enumerate(ORDERS, 1):
        for mode in order:
            name = f"round{block}_{mode}"
            fields = "temperature.gpu,clocks.sm,pstate"
            before = gpu_status(fields)
            log = infer(exe, run, mode, "dog", name, f"--warmUp={WARMUP_MS}", f"--duration={DURATION_S}",
                        f"--exportTimes={name}_times.json")
            verify_config(log, mode)
            snapshots[name] = dict(before=before, after=gpu_status(fields))
            save_json(run / "gpu_samples.json", snapshots)

    for tensor in sorted((run / "inputs").glob("*.bin")):
        if tensor.stem == "dog":
            continue
        for mode in MODES:
            log = infer(exe, run, mode, tensor.stem, f"check_{tensor.stem}_{mode}",
                        "--warmUp=0", "--duration=0", "--iterations=1")
            verify_config(log, mode)
    summarize(run)


if __name__ == "__main__":
    main()
