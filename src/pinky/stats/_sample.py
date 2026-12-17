from typing import Any

import numpy as np
import scipy
from packaging.version import Version
from scipy.interpolate import RectBivariateSpline, interp1d, interp2d


def sample(p_num: np.ndarray, n_samples: int, **kwargs: Any) -> np.ndarray:
    # Get key word arguments
    extent = kwargs.get("extent", np.array([-1, 1, -1, 1]))
    noise = kwargs.get("noise", False)
    rng = kwargs.get("rng")
    conditional = kwargs.get("conditional", True)

    if rng is None:
        rng = np.random.default_rng()

    if np.any(np.array(p_num.shape) <= 100):  # noqa: PLR2004
        r = kwargs.get("r", 10)
    else:
        r = kwargs.get("r", 1)

    # Reshape extent to more convenient shape
    extent = [[extent[0], extent[1]], [extent[2], extent[3]]]

    # Check valid probability distribution was passed
    _check_dist(p_num)

    # Build axes
    axes = [np.linspace(extent[i][0], extent[i][1], p_num.T.shape[i]) for i in range(2)]
    tmp_axes = [np.linspace(0, 1, axes[i].shape[0]) for i in range(2)]

    # Create forward scale transformers,  range --> [0,1]
    xf = interp1d(axes[0], tmp_axes[0])
    yf = interp1d(axes[1], tmp_axes[1])

    # Create reverse scale transformers, [0, 1] --> range
    xr = interp1d(tmp_axes[0], axes[0])
    yr = interp1d(tmp_axes[1], axes[1])

    # Build interpolated P distribution
    if r < 1:
        err_msg = "Resolution factor must be int type >= 1."
        raise AttributeError(err_msg)
    if type(r) is not int:
        err_msg = "Resolution factor should be of type integer."
        raise TypeError(err_msg)

    # Interpolate probability density on reduced scale coordinates
    # and edefining axes with resolution factor
    if Version(scipy.__version__) <= Version("1.14"):
        p = interp2d(yf(axes[1]), xf(axes[0]), p_num.T)
        tmp_axes = [np.linspace(0, 1, int(r * p_num.T.shape[i])) for i in range(2)]
    else:
        p0 = RectBivariateSpline(yf(axes[1]), xf(axes[0]), p_num, kx=1, ky=1)

        def p(xnew: np.ndarray, ynew: np.ndarray) -> np.ndarray:
            return p0(xnew, ynew).T

        tmp_axes = [
            np.linspace(0, 1, int(r * p_num.shape[i])) for i in range(1, -1, -1)
        ]

    # Evaluate the interpolated two-dimensional PDF
    p_grid = np.asarray(p(tmp_axes[1], tmp_axes[0]))
    p_col = p_grid.sum(axis=1)

    # Randomly sample values along x
    x_indices = _gendist(p_col, n_samples, rng=rng)
    x0 = xr(tmp_axes[0])[x_indices]

    if not conditional:
        # Randomly sample values along y
        try:
            y_indices = [
                _gendist(np.squeeze(p(tmp_axes[1], xf(i))), 1, rng=rng) for i in x0
            ]
        except:  # noqa: E722
            y_indices = _gendist(p(tmp_axes[1], xf(x0)), 1, rng=rng)
        y0 = yr(tmp_axes[1])[np.squeeze(y_indices)]
    else:
        x_indices = np.atleast_1d(x_indices).astype(int)
        # Sample y from the conditional distribution associated with each x.
        y_indices = _sample_conditional_indices(
            p_grid,
            x_indices,
            rng,
        )
        y0 = yr(tmp_axes[1])[y_indices]

    samples = np.column_stack([x0, y0])

    if noise is False:
        return samples
    return _add_noise(samples, rng=rng)


def _sample_conditional_indices(
    p_grid: np.ndarray, x_indices: np.ndarray, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Sample conditional y indices for the selected x-grid rows."""
    y_indices = np.empty(len(x_indices), dtype=int)

    # Group samples sharing the same x-grid row. Stable sorting preserves
    # their original order within each group.
    order = np.argsort(x_indices, kind="stable")
    sorted_x_idxs = x_indices[order]

    used_rows, starts, cnts = np.unique(
        sorted_x_idxs, return_index=True, return_counts=True
    )

    # Each conditional grid row is sampled once for all sources assigned
    # to that row, instead of re-evaluating the spline for every source.
    for row, start, count in zip(used_rows, starts, cnts, strict=True):
        positions = order[start : start + count]
        draws = _gendist(p_grid[row], int(count), rng=rng)
        y_indices[positions] = np.atleast_1d(draws)

    return y_indices


def _add_noise(x: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    eps = _variance(x, rng=rng)
    return x + eps


def _variance(x: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    return rng.normal(size=x.shape) * x.std(0) ** 2


def _gendist(
    p: np.ndarray, n: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()

    if np.any(p < 0):
        err_msg = "All elements of P must be positive."
        raise AttributeError(err_msg)

    # Normalize P
    pnorm = np.append(0, p) / p.sum()

    # Create cumulative distribution
    pcum = np.cumsum(pnorm)

    # Create random matrix
    r = rng.random((1, n))

    # Calculate output matrix
    v = np.arange(p.shape[0], dtype=int)
    idx = np.digitize(r, pcum) - 1
    return np.squeeze(v[idx.astype(int)].reshape(n))


def _check_dist(p: np.ndarray) -> None:
    if len(p.shape) != 2:  # noqa: PLR2004
        err_msg = "Input distribution must be an N x M matrix."
        raise AttributeError(err_msg)
    if np.any(p < 0):
        err_msg = "All input probability values must be positive."
        raise AttributeError(err_msg)
