"""Download the model and the exact sample assets used by both experiments."""
import hashlib
from pathlib import Path
from urllib.request import urlopen


CODE = Path(__file__).resolve().parent
PYTORCH_HUB = "https://raw.githubusercontent.com/pytorch/hub/master"
SKIMAGE = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.18.3/skimage/data"
MODEL_URL = "https://huggingface.co/onnxmodelzoo/mobilenetv2-12/resolve/main/mobilenetv2-12.onnx"

ASSETS = {
    "TensorRT/mobilenetv2-12.onnx": (
        MODEL_URL, "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5"),
    "TensorRT/dog.jpg": (
        f"{PYTORCH_HUB}/images/dog.jpg", "f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a"),
    "TensorRT/imagenet_classes.txt": (
        f"{PYTORCH_HUB}/imagenet_classes.txt", "1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5"),
    "TensorRT2/samples/astronaut.png": (
        f"{SKIMAGE}/astronaut.png", "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"),
    "TensorRT2/samples/chelsea.png": (
        f"{SKIMAGE}/chelsea.png", "596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb"),
    "TensorRT2/samples/coffee.png": (
        f"{SKIMAGE}/coffee.png", "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7"),
    "TensorRT2/samples/motorcycle_left.png": (
        f"{SKIMAGE}/motorcycle_left.png", "db18e9c4157617403c3537a6ba355dfeafe9a7eabb6b9b94cb33f6525dd49179"),
    "TensorRT2/samples/rocket.jpg": (
        f"{SKIMAGE}/rocket.jpg", "c2dd0de7c538df8d111e479619b129464d0269d0ae5fd18ca91d33a7fdfea95c"),
}


def fetch_assets():
    for relative, (url, checksum) in ASSETS.items():
        target = CODE / relative
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch for existing file: {target}")
        else:
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch for {url}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        print(f"Verified {relative}", flush=True)


if __name__ == "__main__":
    fetch_assets()
