"""Export weights and a reference test sample from Neural-Network-Scratch's
trained MNIST model (numberDetection.pkl) into a compact binary format for AxonRT.

Binary layout per matrix (little-endian):
  - uint32 rows
  - uint32 cols
  - float32[rows * cols] in row-major order
"""

from pathlib import Path
import pickle
import struct
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NNS_DIR = ROOT / "external" / "Neural-Network-Scratch"
PKL_PATH = NNS_DIR / "numberDetection" / "numberDetection.pkl"
OUT_DIR = ROOT / "build"

sys.path.insert(0, str(NNS_DIR))


def write_matrix_bin(f, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(np.atleast_2d(arr), dtype="<f4")
    rows, cols = arr.shape
    f.write(struct.pack("<II", rows, cols))
    f.write(arr.tobytes())


def main() -> None:
    with open(PKL_PATH, "rb") as f:
        network = pickle.load(f)

    print(f"Loaded network with {len(network.layers)} layers:")
    for idx, layer in enumerate(network.layers):
        print(
            f"  Layer {idx}: W.T={layer.W.T.shape}, B={layer.B.shape}, "
            f"activation={layer.activation.__name__}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    weights_path = OUT_DIR / "mnist_weights.bin"
    with open(weights_path, "wb") as f:
        for layer in network.layers:
            write_matrix_bin(f, layer.W.T)
            write_matrix_bin(f, layer.B)

    rng = np.random.default_rng(42)
    sample_x = rng.uniform(0.0, 1.0, size=(1, network.layers[0].input_size)).astype(np.float32)
    expected_y = network.forward(sample_x)

    sample_path = OUT_DIR / "mnist_sample.bin"
    with open(sample_path, "wb") as f:
        write_matrix_bin(f, sample_x)
        write_matrix_bin(f, expected_y)

    print(f"\nExported weights to {weights_path} ({weights_path.stat().st_size} bytes)")
    print(f"Exported reference sample to {sample_path} ({sample_path.stat().st_size} bytes)")
    print("Python output:", np.round(expected_y[0], 5))
    print("Python predicted digit:", int(np.argmax(expected_y[0])))


if __name__ == "__main__":
    main()
