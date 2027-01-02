"""Load and show images."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch


def load_gray(path: str | Path) -> np.ndarray:
    """Read an image as 8-bit gray levels."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read {path}")
    return image


def load_gray_tensor(path: str | Path) -> torch.Tensor:
    """Read an image as a float tensor of gray levels from 0 to 255."""
    return torch.from_numpy(load_gray(path)).float()


def show(images: dict[str, np.ndarray | torch.Tensor], size: float = 6, **options) -> None:
    """Show images side by side with their titles."""
    figsize = (size * len(images), size)
    _, axes = plt.subplots(1, len(images), figsize=figsize, layout="constrained", squeeze=False)
    for ax, (title, image) in zip(axes[0], images.items()):
        ax.imshow(image, **{"cmap": "gray", **options})
        ax.set_title(title)
        ax.axis("off")
    plt.show()


def orientation_colors(dx: torch.Tensor, dy: torch.Tensor) -> np.ndarray:
    """Return one color per pixel, which depends on the direction of its gradient."""
    return plt.cm.hsv((torch.atan2(dy, dx) / (2 * torch.pi) % 1).numpy())[..., :3]
