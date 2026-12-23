"""Reproduce the default TensorRT 10.8 MobileNetV2 baseline on Windows."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".reference"))
import onnxruntime as ort

MODEL = ROOT / "mobilenetv2-12.onnx"
MODEL_SHA = "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5"
SHAPE = "input:1x3x224x224"
SDK = ROOT / "TensorRT-10.8.0.43"


def prepare_sdk():
    sdk = Path(os.environ.get("TENSORRT_HOME", SDK)).expanduser().resolve()
    exe = sdk / "bin" / "trtexec.exe"
    if not exe.exists():
        archive_path = ROOT / "TensorRT-10.8.zip"
        if sdk != SDK or not archive_path.is_file():
            raise FileNotFoundError(f"Set TENSORRT_HOME to the TensorRT 10.8.0.43 Windows SDK directory: {exe}")
        with zipfile.ZipFile(archive_path) as archive:
            for item in archive.namelist():
                if item.endswith("/bin/trtexec.exe") or "/lib/" in item and item.endswith(".dll"):
                    archive.extract(item, ROOT)
    if not exe.exists():
        raise FileNotFoundError(exe)
    os.environ["PATH"] = str(sdk / "lib") + os.pathsep + os.environ["PATH"]
    return exe


def prepare_image(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    scale = 256 / min(image.size)
    image = image.resize(tuple(round(d * scale) for d in image.size), Image.Resampling.BILINEAR)
    x, y = ((d - 224) // 2 for d in image.size)
    crop = image.crop((x, y, x + 224, y + 224))
    rgb = np.asarray(crop, dtype=np.float32) / 255
    rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    return crop, tensor


def prepare_reference(folder):
    crop, tensor = prepare_image(ROOT / "dog.jpg")
    crop.save(folder / "crop.png")
    tensor.tofile(folder / "input.bin")
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    logits = session.run(None, {"input": tensor})[0].ravel()
    np.save(folder / "reference.npy", logits)
    return logits


def execute(exe, folder, name, *args):
    log = folder / (name + ".log")
    print("trtexec", *args, flush=True)
    with log.open("wb") as stream:
        run = subprocess.run([str(exe), *args], cwd=folder, stdout=stream, stderr=subprocess.STDOUT)
    text = log.read_text(encoding="utf-8", errors="replace")
    if run.returncode or "&&&& PASSED" not in text:
        raise RuntimeError(f"trtexec failed ({run.returncode:#x}), see {log}\n{text[-1800:]}")
    return text


def build_engine(exe, folder, log_name, engine_name, *options):
    return execute(exe, folder, log_name, "--onnx=" + os.path.relpath(MODEL, folder),
                   "--shapes=" + SHAPE, f"--saveEngine={engine_name}", "--skipInference", *options)


def check_output(folder, reference):
    data = json.loads((folder / "output.json").read_text())
    scores = np.asarray(data[0]["values"], dtype=np.float64)
    labels = (ROOT / "imagenet_classes.txt").read_text(encoding="utf-8").splitlines()
    if scores.shape != reference.shape or scores.size != len(labels) or not np.isfinite(scores).all():
        raise ValueError("Unexpected output tensor")
    probs = []
    ranks = []
    for a in [reference.astype(float), scores]:
        weights = np.exp(a - a.max())
        probs.append(weights / weights.sum())
        ranks.append(np.argsort(-a)[:5])
    predictions = []
    for i in ranks[1]:
        predictions.append(dict(index=int(i), label=labels[i], cpu_prob=probs[0][i], trt_prob=probs[1][i]))
    delta = abs(scores - reference)
    return dict(top5=predictions, cpu_top5=ranks[0].tolist(), trt_top5=ranks[1].tolist(),
                max_abs_logit_error=delta.max(), mean_abs_logit_error=delta.mean(),
                max_abs_prob_error=abs(probs[0] - probs[1]).max(),
                cosine=float(np.dot(reference, scores) / (np.linalg.norm(reference.astype(float)) * np.linalg.norm(scores))))


def metrics(text, number):
    def read(pattern):
        match = re.search(pattern, text)
        if not match:
            raise ValueError(f"Missing trtexec field {pattern}")
        return float(match[1])

    result = dict(round=number, queries=int(read(r"Timing trace has (\d+) queries over")),
                  qps=read(r"Throughput: ([\d.]+) qps"))
    for label, field in [("Latency", "latency"), ("GPU Compute Time", "gpu"),
                         ("Enqueue Time", "enqueue"), ("H2D Latency", "h2d"), ("D2H Latency", "d2h")]:
        pattern = r"\[I\]\s+" + label + r": [^\n]*?"
        result[field + "_mean_ms"] = read(pattern + r"mean = ([\d.]+) ms")
        if field == "latency":
            result["p50_ms"] = read(pattern + r"median = ([\d.]+) ms")
            result["p95_ms"] = read(pattern + r"percentile\(95%\) = ([\d.]+) ms")
            result["p99_ms"] = read(pattern + r"percentile\(99%\) = ([\d.]+) ms")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", type=Path, help="Re-read an existing run without using the GPU")
    args = parser.parse_args()
    if args.summarize:
        folder = args.summarize
    else:
        if hashlib.sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA:
            raise ValueError("ONNX model checksum mismatch")
        exe = prepare_sdk()
        folder = ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        print(folder, flush=True)
        prepare_reference(folder)
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                       "--format=csv,noheader"], text=True)
        info = dict(gpu=gpu.strip(), python=sys.version.split()[0], onnxruntime=ort.__version__,
                    numpy=np.__version__, model_sha256=MODEL_SHA, input_shape=SHAPE)
        (folder / "environment.json").write_text(json.dumps(info, indent=2))
        build_engine(exe, folder, "build", "mobilenet.plan")
        for n in range(1, 4):
            execute(exe, folder, f"round{n}", "--loadEngine=mobilenet.plan", "--shapes=" + SHAPE,
                    "--loadInputs=input:input.bin", "--warmUp=500", "--duration=10",
                    f"--exportTimes=times{n}.json", "--exportOutput=output.json")

    rows = [metrics((folder / f"round{n}.log").read_text(encoding="utf-8", errors="replace"), n)
            for n in range(1, 4)]
    latency = []
    for row in rows:
        trace = json.loads((folder / f"times{row['round']}.json").read_text())
        samples = [entry["latencyMs"] for entry in trace]
        if len(samples) != row["queries"] or not np.isclose(np.mean(samples), row["latency_mean_ms"], atol=0.0001):
            raise ValueError(f"Trace and log disagree for round {row['round']}")
        latency.extend(samples)
    with (folder / "rounds.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparison = check_output(folder, np.load(folder / "reference.npy"))
    means = {key: np.mean([row[key] for row in rows]) for key in rows[0] if key not in ("queries", "round")}
    result = dict(total_queries=len(latency), round_means=means,
                  pooled_mean_ms=np.mean(latency), pooled_p95_ms=np.percentile(latency, 95),
                  comparison=comparison)
    report = json.dumps(result, indent=2, allow_nan=False)
    (folder / "summary.json").write_text(report, encoding="utf-8")
    print(report)
    if comparison["cpu_top5"][0] != comparison["trt_top5"][0]:
        raise ValueError("Top-1 prediction mismatch")


if __name__ == "__main__":
    main()
