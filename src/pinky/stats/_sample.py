import numpy as np
import scipy
from packaging.version import Version
from scipy.interpolate import RectBivariateSpline, interp1d, interp2d


def sample(P_num, n_samples, **kwargs):
    # Get key word arguments
    extent = kwargs.get("extent", np.array([-1, 1, -1, 1]))
    noise = kwargs.get("noise", False)
    rng = kwargs.get("rng")
    conditional = kwargs.get("conditional", True)

    if rng is None:
        rng = np.random.default_rng()

    if np.any(np.array(P_num.shape) <= 100):
        r = kwargs.get("r", 10)
    else:
        r = kwargs.get("r", 1)

    # Reshape extent to more convenient shape
    extent = [[extent[0], extent[1]], [extent[2], extent[3]]]

    # Check valid probability distribution was passed
    _check_dist(P_num)

    # Build axes
    axes = [np.linspace(extent[i][0], extent[i][1], P_num.T.shape[i]) for i in range(2)]
    tmp_axes = [np.linspace(0, 1, axes[i].shape[0]) for i in range(2)]

    # Create forward scale transformers,  range --> [0,1]
    Xf = interp1d(axes[0], tmp_axes[0])
    Yf = interp1d(axes[1], tmp_axes[1])

    # Create reverse scale transformers, [0, 1] --> range
    Xr = interp1d(tmp_axes[0], axes[0])
    Yr = interp1d(tmp_axes[1], axes[1])

    # Build interpolated P distribution
    if r < 1:
        raise AttributeError("""
        Resolution factor must be int type >= 1.""")
    if type(r) != int:
        raise TypeError("""
        Resolution factor should be of type integer.""")

    # Interpolate probability density on reduced scale coordinates
    # and edefining axes with resolution factor
    if Version(scipy.__version__) <= Version("1.14"):
        P = interp2d(Yf(axes[1]), Xf(axes[0]), P_num.T)
        tmp_axes = [np.linspace(0, 1, int(r * P_num.T.shape[i])) for i in range(2)]
    else:
        P0 = RectBivariateSpline(Yf(axes[1]), Xf(axes[0]), P_num, kx=1, ky=1)
        P = lambda xnew, ynew: P0(xnew, ynew).T
        tmp_axes = [
            np.linspace(0, 1, int(r * P_num.shape[i])) for i in range(1, -1, -1)
        ]

    # Evaluate the interpolated two-dimensional PDF
    P_grid = np.asarray(P(tmp_axes[1], tmp_axes[0]))
    P_col = P_grid.sum(axis=1)

    # Randomly sample values along x
    x_indices = _gendist(P_col, n_samples, rng=rng)
    x0 = Xr(tmp_axes[0])[x_indices]

    if not conditional:
        # Randomly sample values along y
        try:
            y_indices = [
                _gendist(np.squeeze(P(tmp_axes[1], Xf(i))), 1, rng=rng) for i in x0
            ]
        except:
            y_indices = _gendist(P(tmp_axes[1], Xf(x0)), 1, rng=rng)
        y0 = Yr(tmp_axes[1])[np.squeeze(y_indices)]
    else:
        x_indices = np.atleast_1d(x_indices).astype(int)
        # Sample y from the conditional distribution associated with each x.
        y_indices = _sample_conditional_indices(
            P_grid,
            x_indices,
            rng,
        )
        y0 = Yr(tmp_axes[1])[y_indices]

    samples = np.column_stack([x0, y0])

    if noise is False:
        return samples
    return _add_noise(samples, rng=rng)


def _sample_conditional_indices(P_grid, x_indices, rng):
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
        draws = _gendist(P_grid[row], int(count), rng=rng)
        y_indices[positions] = np.atleast_1d(draws)

    return y_indices


def _add_noise(X, rng=None):
    eps = _variance(X, rng=rng)
    return X + eps


def _variance(X, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    return rng.normal(size=X.shape) * X.std(0) ** 2


def _gendist(P, n, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    if np.any(P < 0):
        raise AttributeError("""
        All elements of P must be positive.""")

    # Normalize P
    Pnorm = np.append(0, P) / P.sum()

    # Create cumulative distribution
    Pcum = np.cumsum(Pnorm)

    # Create random matrix
    R = rng.random((1, n))

    # Calculate output matrix
    V = np.arange(P.shape[0], dtype=int)
    idx = np.digitize(R, Pcum) - 1
    return np.squeeze(V[idx.astype(int)].reshape(n))


def _check_dist(P):
    if len(P.shape) != 2:
        raise AttributeError("""
        Input distribution must be an N x M matrix.""")
    if np.any(P < 0):
        raise AttributeError("""
        All input probability values must be positive.""")
