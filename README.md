# Computer vision from first principles

Python implementations of the methods taught in [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/), the lecture series by Shree Nayar (Columbia University). Each notebook follows one video, with the main steps of the math next to the code. The binary images notebooks use NumPy and the later ones PyTorch, with OpenCV to check the results.

![Orientation and roundedness of a wrench, a bottle and a ball](binary_images/results.png)

*Orientation and roundedness computed from binary images.*

![Six objects separated by sequential labeling, with their centers and axes](binary_images/segmentation.png)

*Objects separated by sequential labeling, with the center and axis of each one.*

![A person, a wrench and a bottle thinned to their skeletons](binary_images/thinning.gif)

*Objects thinned to their skeletons, one layer at a time.*

![Edges of the same images from the gradient and from the Laplacian](edge_detection/zero_crossings.png)

*Thick edges from the gradient and thin ones from the zero-crossings of the Laplacian.*

![Thin edges of several objects and of a cat, colored by orientation](edge_detection/canny.png)

*Edges found by the Canny detector, colored by orientation.*

![A circuit board, its corner response and its corners](edge_detection/corners.png)

*Corners of a circuit board found by the Harris detector.*

## Notebooks

| Lecture | Notebook | Topics | Video |
|---|---|---|---|
| Binary Images | [Geometric properties](binary_images/1_geometric_properties.ipynb) | Thresholding, area, center, axis of least second moment, roundedness | [Watch](https://www.youtube.com/watch?v=ZPQiKXqHYrM) |
| Binary Images | [Segmenting binary images](binary_images/2_segmenting_binary_images.ipynb) | Connected components, region growing, 4-, 8- and 6-connectedness, sequential labeling | [Watch](https://www.youtube.com/watch?v=2ckNxEwF5YU) |
| Binary Images | [Iterative modification](binary_images/3_iterative_modification.ipynb) | Euler number, neighborhood sets, growing, thinning, skeletons | [Watch](https://www.youtube.com/watch?v=AYzWnCHnfSc) |
| Edge Detection | [Edge detection using gradients](edge_detection/1_edge_detection_using_gradients.ipynb) | Gradient magnitude and orientation, Roberts, Prewitt and Sobel operators, noise, hysteresis | [Watch](https://www.youtube.com/watch?v=lOEBsQodtEQ) |
| Edge Detection | [Edge detection using the Laplacian](edge_detection/2_edge_detection_using_laplacian.ipynb) | Second derivatives, zero-crossings, Laplacian of Gaussian, comparison with the gradient | [Watch](https://www.youtube.com/watch?v=uNP6ZwQ3r6A) |
| Edge Detection | [Canny edge detector](edge_detection/3_canny_edge_detector.ipynb) | Second derivative along the gradient, non-maximum suppression, hysteresis, scale, comparison with OpenCV | [Watch](https://www.youtube.com/watch?v=hUC1uoigH6s) |
| Edge Detection | [Corner detection](edge_detection/4_corner_detection.ipynb) | Harris detector, second moments of the gradients, non-maximal suppression, rotation, comparison with OpenCV | [Watch](https://www.youtube.com/watch?v=Z_HwkG90Yvw) |

## Shared code

A method is written out in the notebook that introduces it. If later notebooks need it, they import it from the `fpcv` package in [src/fpcv](src/fpcv). A test checks that the code in the notebooks and in the package is the same.

## Running the notebooks

The project uses [uv](https://docs.astral.sh/uv/):

```
uv sync
```

This also installs the `fpcv` package and the CPU version of PyTorch. Then open a notebook in VS Code and select the `.venv` environment as its kernel. The tests run with `uv run pytest`.

## Credits

The methods and most of the example images come from Shree Nayar's lectures and [monographs](https://fpcv.cs.columbia.edu/Monographs).
