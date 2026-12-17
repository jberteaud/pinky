"""pinky module."""

from typing import Any

import numpy as np

from pinky import stats


class Pinky:
    """Pinky object."""

    def __init__(self, P: np.ndarray | None = None, **kwargs: Any) -> None:  # noqa: N803
        """Initialize the Pinky object."""
        self.P = P
        self.extent = kwargs.get("extent", np.array([-1, 1, -1, 1]))
        self.bins = kwargs.get("bins", 100)

    def Gaussian(self, **kwargs: Any) -> None:  # noqa: N802
        """Gaussian distribution."""
        stats.functions._gaussian.dist(self, **kwargs)  # noqa: SLF001

    def sample(self, n_samples: int = 1, **kwargs: Any) -> np.ndarray:
        """Sample."""
        if self.P is None:
            err_msg = "Probability distribution not defined."
            raise AttributeError(err_msg)
        return stats.sample(self.P, n_samples, extent=self.extent, **kwargs)
