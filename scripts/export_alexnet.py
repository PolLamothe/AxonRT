"""Export pretrained torchvision AlexNet (ImageNet, 1000 classes) weights,
a reference 224x224 input/output sample, and ImageNet class labels for AxonRT.

Usage:
  .venv/bin/python scripts/export_alexnet.py                # deterministic synthetic input
  .venv/bin/python scripts/export_alexnet.py path/to/img.jpg  # real image
"""

from pathlib import Path
import struct
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import AlexNet_Weights, alexnet

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "build"


def write_matrix_bin(f, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(np.atleast_2d(arr), dtype="<f4")
    rows, cols = arr.shape
    f.write(struct.pack("<II", rows, cols))
    f.write(arr.tobytes())


def write_tensor3d_bin(f, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype="<f4")
    assert arr.ndim == 3, f"Expected 3D tensor, got shape {arr.shape}"
    c, h, w = arr.shape
    f.write(struct.pack("<III", c, h, w))
    f.write(arr.tobytes())


def write_conv_bin(f, layer: nn.Conv2d) -> None:
    w = np.ascontiguousarray(layer.weight.detach().cpu().numpy(), dtype="<f4")
    b = np.ascontiguousarray(layer.bias.detach().cpu().numpy(), dtype="<f4")
    out_c, in_c, kh, kw = w.shape
    f.write(struct.pack("<IIII", out_c, in_c, kh, kw))
    f.write(w.tobytes())
    f.write(struct.pack("<I", b.shape[0]))
    f.write(b.tobytes())


def prepare_input(weights: AlexNet_Weights, img_arg: str | None) -> torch.Tensor:
    if img_arg is not None:
        from PIL import Image

        img = Image.open(img_arg).convert("RGB")
        preprocess = weights.transforms()
        return preprocess(img).unsqueeze(0)

    rng = np.random.default_rng(42)
    arr = rng.normal(0.0, 1.0, size=(1, 3, 224, 224)).astype(np.float32)
    return torch.from_numpy(arr)


def main() -> None:
    img_arg = sys.argv[1] if len(sys.argv) > 1 else None

    weights = AlexNet_Weights.DEFAULT
    model = alexnet(weights=weights)
    model.eval()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = OUT_DIR / "alexnet_weights.bin"
    with open(weights_path, "wb") as f:
        for layer in model.features:
            if isinstance(layer, nn.Conv2d):
                write_conv_bin(f, layer)
        for layer in model.classifier:
            if isinstance(layer, nn.Linear):
                # AxonRT Linear computes input @ W + b with W shape (in_features, out_features)
                write_matrix_bin(f, layer.weight.detach().cpu().numpy().T)
                write_matrix_bin(f, layer.bias.detach().cpu().numpy().reshape(1, -1))

    sample_x = prepare_input(weights, img_arg)
    with torch.no_grad():
        # Warm-up + timed inference
        expected_y = model(sample_x)
        t0 = time.perf_counter()
        expected_y = model(sample_x)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    sample_path = OUT_DIR / "alexnet_sample.bin"
    with open(sample_path, "wb") as f:
        write_tensor3d_bin(f, sample_x[0].cpu().numpy())
        write_matrix_bin(f, expected_y.cpu().numpy())

    labels = weights.meta["categories"]
    labels_path = OUT_DIR / "imagenet_labels.txt"
    labels_path.write_text("\n".join(labels) + "\n", encoding="utf-8")

    probs = torch.softmax(expected_y[0], dim=0)
    top5_probs, top5_ids = torch.topk(probs, 5)

    print(f"Exported AlexNet weights to {weights_path} ({weights_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Exported sample to {sample_path} ({sample_path.stat().st_size} bytes)")
    print(f"Exported {len(labels)} labels to {labels_path}")
    print(f"PyTorch CPU inference: {elapsed_ms:.2f} ms")
    print("PyTorch Top-5:")
    for rank, (prob, idx) in enumerate(zip(top5_probs.tolist(), top5_ids.tolist()), start=1):
        print(f"  {rank}. [{idx:3d}] {labels[idx]} ({prob * 100:.2f}%)")


if __name__ == "__main__":
    main()
