"""Methods from the binary images notebooks."""

from collections import deque
from typing import NamedTuple

import cv2
import numpy as np
import numpy.typing as npt

GrayImage = npt.NDArray[np.uint8]
BinaryImage = npt.NDArray[np.int_]
LabelImage = npt.NDArray[np.int_]
Neighborhood = tuple[tuple[int, int], ...]  # (row, column) offsets

HISTOGRAM_SMOOTHING = 8  # standard deviation, in gray levels

FOUR_CONNECTED: Neighborhood = ((-1, 0), (0, -1), (0, 1), (1, 0))
EIGHT_CONNECTED: Neighborhood = (*FOUR_CONNECTED, (-1, -1), (-1, 1), (1, -1), (1, 1))
SIX_CONNECTED: Neighborhood = (*FOUR_CONNECTED, (-1, -1), (1, 1))


def smooth_histogram(
    gray: GrayImage, sigma: float = HISTOGRAM_SMOOTHING
) -> npt.NDArray[np.float32]:
    """Count the pixels at each gray level and smooth the counts with a Gaussian."""
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float32)
    row = histogram.reshape(1, -1)
    return cv2.GaussianBlur(row, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE).ravel()


def find_threshold(gray: GrayImage) -> int:
    """Return the first valley of the histogram after the background peak."""
    histogram = smooth_histogram(gray)
    peak = int(histogram.argmax())
    rising = np.flatnonzero(np.diff(histogram[peak:]) > 0)
    if rising.size == 0:
        raise ValueError("The histogram has no valley after its main peak")
    return peak + int(rising[0])


def binarize(gray: GrayImage, threshold: int) -> BinaryImage:
    """Return 1 where the gray level reaches the threshold, 0 elsewhere."""
    return (gray >= threshold).astype(int)


class Point(NamedTuple):
    """Position in the image, with x along the rows and y along the columns."""

    x: float
    y: float


def pixel_indices(binary: BinaryImage) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]:
    """Return the row index i and column index j of every pixel, starting at 1."""
    i, j = np.indices(binary.shape) + 1
    return i, j


def compute_area(binary: BinaryImage) -> int:
    """Return the number of object pixels."""
    return int(binary.sum())


def compute_center(binary: BinaryImage) -> Point:
    """Return the center of area of the object."""
    area = compute_area(binary)
    if area == 0:
        raise ValueError("The image does not contain any object pixel")
    i, j = pixel_indices(binary)
    return Point(x=(i * binary).sum() / area, y=(j * binary).sum() / area)


class SecondMoments(NamedTuple):
    """Second moments of an object about its center."""

    a: float
    b: float
    c: float


def compute_second_moments(binary: BinaryImage) -> SecondMoments:
    """Compute the moments about the image corner, then shift them to the center."""
    i, j = pixel_indices(binary)
    a_prime = (i**2 * binary).sum()
    b_prime = 2 * (i * j * binary).sum()
    c_prime = (j**2 * binary).sum()

    area = compute_area(binary)
    center = compute_center(binary)
    return SecondMoments(
        a=a_prime - area * center.x**2,
        b=b_prime - 2 * area * center.x * center.y,
        c=c_prime - area * center.y**2,
    )


def compute_orientation(moments: SecondMoments) -> float:
    """Return the angle of the axis of least second moment, in radians."""
    a, b, c = moments
    return float(np.arctan2(b, a - c) / 2)


def second_moment_about_axis(
    theta: float | npt.NDArray[np.float64], moments: SecondMoments
) -> float | npt.NDArray[np.float64]:
    """Evaluate E for an axis through the center at angle theta."""
    a, b, c = moments
    sin, cos = np.sin(theta), np.cos(theta)
    return a * sin**2 - b * sin * cos + c * cos**2


def compute_roundedness(moments: SecondMoments) -> float:
    """Return a value from 0 (thin line) to 1 (equal spread in all directions)."""
    theta = compute_orientation(moments)
    e_min = second_moment_about_axis(theta, moments)
    e_max = second_moment_about_axis(theta + np.pi / 2, moments)
    return float(np.sqrt(e_min / e_max))


def region_growing(binary: BinaryImage, neighborhood: Neighborhood) -> LabelImage:
    """Label the connected components of 1s from 1 to n, leaving the background at 0."""
    padded = np.pad(binary, 1)  # a border of 0s, so that every pixel has all its neighbors
    labels = np.zeros_like(padded)
    label = 0

    for seed in zip(*np.nonzero(padded)):
        if labels[seed]:
            continue
        label += 1
        labels[seed] = label
        to_visit = deque([seed])
        while to_visit:
            i, j = to_visit.popleft()
            for di, dj in neighborhood:
                neighbor = (i + di, j + dj)
                if padded[neighbor] and not labels[neighbor]:
                    labels[neighbor] = label
                    to_visit.append(neighbor)

    return labels[1:-1, 1:-1]
