# Computer vision from first principles

Python implementations of the methods taught in [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/), the lecture series by Shree Nayar (Columbia University). Each notebook follows one video, with the main steps of the math next to the code.

![Orientation and roundedness of a wrench, a bottle and a ball](binary_images/results.png)

*Orientation and roundedness computed from binary images.*

## Notebooks

| Lecture | Notebook | Topics | Video |
|---|---|---|---|
| Binary Images | [Geometric properties](binary_images/1_geometric_properties.ipynb) | Thresholding, area, center, axis of least second moment, roundedness | [Watch](https://www.youtube.com/watch?v=ZPQiKXqHYrM) |

## Running the notebooks

The project uses [uv](https://docs.astral.sh/uv/):

```
uv sync
```

Then open a notebook in VS Code and select the `.venv` environment as its kernel.

## Credits

The methods and example images come from Shree Nayar's lectures and [monographs](https://fpcv.cs.columbia.edu/Monographs).
