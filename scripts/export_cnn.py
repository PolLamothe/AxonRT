"""Export weights and a reference test sample from a Neural-Network-Scratch CNN
into a compact little-endian binary format for AxonRT parity testing.

Architecture (identical to Neural-Network-Scratch/imageDetection/numberDetectionTools.py):
  Conv2D(1->4, 3x3, pad_after=1) -> ReLU -> BatchNorm(4) -> MaxPool(2)
  Conv2D(4->8, 3x3, pad_after=1) -> ReLU -> BatchNorm(8) -> MaxPool(2)
  Conv2D(8->16, 3x3, pad_after=0) -> ReLU -> BatchNorm(16)
  Flatten(16*5*5 = 400)
  Linear(400->128, Tanh) -> Dropout(0.2, off) -> Linear(128->10, Sigmoid)
"""

from pathlib import Path
import struct
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NNS_DIR = ROOT / "external" / "Neural-Network-Scratch"
OUT_DIR = ROOT / "build"

sys.path.insert(0, str(NNS_DIR))
from classe import (  # noqa: E402
    BatchNormalization,
    CNN,
    ConvolutionalLayer,
    Dropout,
    FlateningLayer,
    FullyConnectedLayer,
    PoolingLayer,
    Relu,
    Sigmoid,
    Tanh,
)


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


def write_conv_bin(f, layer: ConvolutionalLayer) -> None:
    k = np.ascontiguousarray(layer.K, dtype="<f4")  # (F, C_in, K_h, K_w)
    b = np.ascontiguousarray(layer.B, dtype="<f4")  # (F,)
    out_c, in_c, kh, kw = k.shape
    f.write(struct.pack("<IIII", out_c, in_c, kh, kw))
    f.write(k.tobytes())
    f.write(struct.pack("<I", b.shape[0]))
    f.write(b.tobytes())


def write_bn_bin(f, layer: BatchNormalization) -> None:
    gamma = np.ascontiguousarray(layer.gamma.reshape(-1), dtype="<f4")
    beta = np.ascontiguousarray(layer.beta.reshape(-1), dtype="<f4")
    mean = np.ascontiguousarray(layer.means.reshape(-1), dtype="<f4")
    var = np.ascontiguousarray(layer.vars.reshape(-1), dtype="<f4")
    c = gamma.shape[0]
    f.write(struct.pack("<I", c))
    f.write(gamma.tobytes())
    f.write(beta.tobytes())
    f.write(mean.tobytes())
    f.write(var.tobytes())


def build_cnn() -> CNN:
    np.random.seed(42)
    kernels_size = [3, 3, 3]
    kernels_number = [4, 8, 16]
    lr = 0.1
    batch_size = 8

    return CNN(
        [
            ConvolutionalLayer(28, 28, kernels_size[0], kernels_number[0], activation=Relu, depth=1, learning_rate=lr, batch_size=batch_size),
            BatchNormalization(learning_rate=lr),
            PoolingLayer(28, 14, depth=kernels_number[0], batch_size=batch_size),
            ConvolutionalLayer(14, 14, kernels_size[1], kernels_number[1], activation=Relu, depth=kernels_number[0], learning_rate=lr, batch_size=batch_size),
            BatchNormalization(learning_rate=lr),
            PoolingLayer(14, 7, depth=kernels_number[1], batch_size=batch_size),
            ConvolutionalLayer(7, 5, kernels_size[2], kernels_number[2], activation=Relu, depth=kernels_number[1], learning_rate=lr, batch_size=batch_size),
            BatchNormalization(learning_rate=lr),
            FlateningLayer(5, kernels_number[-1], batch_size=batch_size),
            FullyConnectedLayer(5 * 5 * kernels_number[-1], 128, Tanh, learningRate=lr, batch_size=batch_size),
            Dropout(0.2),
            FullyConnectedLayer(128, 10, Sigmoid, learningRate=lr, batch_size=batch_size),
        ],
        batch_size=batch_size,
    )


def main() -> None:
    network = build_cnn()
    rng = np.random.default_rng(123)

    # Run a small calibration batch so BatchNorm running means/vars are populated
    calib_batch = rng.uniform(0.0, 1.0, size=(8, 1, 28, 28)).astype(np.float32)
    network.forward(calib_batch)

    # Give non-trivial per-channel gamma and beta to every BatchNorm layer
    for layer in network.layers:
        if isinstance(layer, BatchNormalization):
            c = layer.means.shape[1]
            layer.gamma = rng.uniform(0.5, 1.5, size=(1, c, 1, 1)).astype(np.float32)
            layer.beta = rng.uniform(-0.5, 0.5, size=(1, c, 1, 1)).astype(np.float32)

    # Switch to inference mode (disables Dropout)
    network.turnOffTraining()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = OUT_DIR / "cnn_weights.bin"
    with open(weights_path, "wb") as f:
        for layer in network.layers:
            if isinstance(layer, ConvolutionalLayer):
                write_conv_bin(f, layer)
            elif isinstance(layer, BatchNormalization):
                write_bn_bin(f, layer)
            elif isinstance(layer, FullyConnectedLayer):
                write_matrix_bin(f, layer.W.T)
                write_matrix_bin(f, layer.B)

    sample_x = rng.uniform(0.0, 1.0, size=(1, 1, 28, 28)).astype(np.float32)
    expected_y = network.forward(sample_x)

    sample_path = OUT_DIR / "cnn_sample.bin"
    with open(sample_path, "wb") as f:
        write_tensor3d_bin(f, sample_x[0])
        write_matrix_bin(f, expected_y)

    print(f"Exported CNN weights to {weights_path} ({weights_path.stat().st_size} bytes)")
    print(f"Exported CNN sample to {sample_path} ({sample_path.stat().st_size} bytes)")
    print("Python output:", np.round(expected_y[0], 6))
    print("Python predicted class:", int(np.argmax(expected_y[0])))


if __name__ == "__main__":
    main()
