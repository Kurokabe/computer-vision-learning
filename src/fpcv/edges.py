"""Methods from the edge detection notebooks."""

import math

import torch
import torch.nn.functional as F
from torchvision.transforms.v2.functional import gaussian_blur

from fpcv.binary import EIGHT_CONNECTED, region_growing

SOBEL = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])


def filter_image(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Slide a kernel over an image, mirroring the image at its borders."""
    height, width = kernel.shape
    padding = (width // 2, (width - 1) // 2, height // 2, (height - 1) // 2)
    padded = F.pad(image[None, None], padding, mode="reflect")
    return F.conv2d(padded, kernel[None, None])[0, 0]


def compute_gradient(
    image: torch.Tensor, kernel: torch.Tensor = SOBEL
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the derivatives of an image along x and y, with y pointing up."""
    kernel = kernel / kernel[kernel > 0].sum()
    return filter_image(image, kernel), filter_image(image, torch.rot90(kernel))


def max_filter(image: torch.Tensor, size: int) -> torch.Tensor:
    """Replace each pixel by the maximum of the window around it."""
    return F.max_pool2d(image[None], size, stride=1, padding=size // 2)[0]


def smooth(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur an image with a Gaussian, cut off at 4 standard deviations."""
    size = 2 * math.ceil(4 * sigma) + 1
    return gaussian_blur(image[None], [size, size], [sigma, sigma])[0]


def find_candidates(image: torch.Tensor, sigma: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the edge strength, in gray levels, and the zero-crossings along the gradient."""
    dx, dy = compute_gradient(smooth(image, sigma))
    (dxx, dxy), (_, dyy) = compute_gradient(dx), compute_gradient(dy)
    positive = dx**2 * dxx + 2 * dx * dy * dxy + dy**2 * dyy >= 0  # the denominator has no effect

    right = (positive[:, :-1] != positive[:, 1:]) & (positive[:, :-1] == (dx[:, :-1] > 0))
    below = (positive[:-1] != positive[1:]) & (positive[:-1] == (dy[:-1] < 0))  # y points up
    candidates = torch.zeros(image.shape, dtype=torch.bool)
    candidates[:, :-1] |= right
    candidates[:-1] |= below
    return torch.hypot(dx, dy) * math.sqrt(2 * math.pi) * sigma / 2, candidates


def canny(image: torch.Tensor, sigma: float, low: float = 20, high: float = 50) -> torch.Tensor:
    """Keep the chains of zero-crossings above low that contain a pixel above high."""
    strength, candidates = find_candidates(image, sigma)
    weak = candidates & (strength >= low)
    labels = torch.from_numpy(region_growing(weak.int().numpy(), EIGHT_CONNECTED))
    return weak & torch.isin(labels, labels[weak & (strength >= high)])
