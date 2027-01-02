"""Methods from the corner detection notebook."""

import torch
from torchvision.transforms.v2.functional import gaussian_blur

from fpcv.edges import compute_gradient, max_filter


def gradient_products(image: torch.Tensor) -> torch.Tensor:
    """Return Ix², 2·Ix·Iy and Iy² as three channels."""
    dx, dy = compute_gradient(image)
    return torch.stack([dx**2, 2 * dx * dy, dy**2])


def second_moments(image: torch.Tensor, sigma: float = 2) -> torch.Tensor:
    """Return the second moments a, b and c of the gradients around every pixel."""
    return gaussian_blur(gradient_products(image), [13, 13], [sigma, sigma])


def harris_response(moments: torch.Tensor, k: float = 0.05) -> torch.Tensor:
    """Return a value that is positive at corners and negative on edges."""
    a, b, c = moments
    return a * c - b**2 / 4 - k * (a + c) ** 2


def find_corners(response: torch.Tensor, fraction: float = 0.1, size: int = 11) -> torch.Tensor:
    """Return the x and y of the local maxima above a fraction of the highest one."""
    is_maximum = response == max_filter(response, size)
    return torch.argwhere(is_maximum & (response > fraction * response.max())).flip(1)
