"""Check that every project dependency imports and works.

Run from the project folder:
    .\\.venv\\Scripts\\python.exe tests\\check_environment.py
"""

import importlib
import io
import sys

# Import name -> name shown to the user (some differ, e.g. cv2 is OpenCV).
PACKAGES = {
    "torch": "PyTorch",
    "torchvision": "Torchvision",
    "numpy": "NumPy",
    "matplotlib": "Matplotlib",
    "cv2": "OpenCV",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "tqdm": "tqdm",
}


def check_torch_cpu():
    """Multiply two matrices, then differentiate y = x^2 at x = 3 (dy/dx = 6)."""
    import torch

    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    product = a @ b
    print(f"       device: {product.device}, A @ B = {product.tolist()}")
    assert product.device.type == "cpu"
    assert product.tolist() == [[19.0, 22.0], [43.0, 50.0]]

    x = torch.tensor(3.0, requires_grad=True)
    (x**2).backward()
    print(f"       d(x^2)/dx at x=3: {x.grad.item()}")
    assert x.grad.item() == 6.0


def check_image_pipeline():
    """Pass a small image through NumPy, OpenCV, Pillow and Torchvision."""
    import cv2
    import numpy as np
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    rgb = np.full((8, 8, 3), 255, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tensor = to_tensor(Image.fromarray(gray))
    assert tuple(tensor.shape) == (1, 8, 8) and tensor.max().item() == 1.0


def check_metrics_and_plot():
    """Compute an accuracy, draw a plot in memory, and run a progress bar."""
    import matplotlib

    matplotlib.use("Agg")  # draw without opening a window
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score
    from tqdm import tqdm

    assert accuracy_score([0, 1, 2, 3], [0, 1, 2, 0]) == 0.75
    assert sum(tqdm(range(3), disable=True)) == 3
    buffer = io.BytesIO()
    plt.plot([0, 1], [0, 1])
    plt.savefig(buffer, format="png")
    plt.close()
    assert buffer.tell() > 0


def check_packages():
    """Import every package, reporting all failures rather than only the first."""
    failed = []
    for module_name, label in PACKAGES.items():
        try:
            module = importlib.import_module(module_name)
            print(f"       {label:<13} {module.__version__}")
        except Exception as error:
            failed.append(f"{label} ({error})")
    assert not failed, "could not import: " + "; ".join(failed)


def main():
    print(f"Python {sys.version.split()[0]} at {sys.executable}\n")
    checks = [check_packages, check_torch_cpu, check_image_pipeline, check_metrics_and_plot]
    failures = 0
    for check in checks:
        try:
            check()
            print(f"[PASS] {check.__name__}")
        except Exception as error:
            failures += 1
            print(f"[FAIL] {check.__name__}: {type(error).__name__}: {error}")
    print(f"\n{len(checks) - failures}/{len(checks)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
