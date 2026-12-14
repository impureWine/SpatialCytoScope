"""Spatial metrics shared by the workbench and evaluation CLI."""

from typing import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.spatial import cKDTree


def percentage_abnormal_spots(coordinates: NDArray[np.floating], labels: Sequence[object],
                              n_neighbors: int = 6) -> float:
    """Measure spots with at least four disagreeing neighbors among exactly six.

    Args:
        coordinates: N by 2 finite pixel coordinates.
        labels: N supervised predicted domain labels.
        n_neighbors: Must equal six for this fixed PAS definition.

    Returns:
        Abnormal-spot fraction between zero and one; multiply by 100 for percent.

    Raises:
        ValueError: If fewer than seven spots or invalid labels/coordinates exist.
    """
    xy = np.asarray(coordinates, dtype=np.float64)
    groups = np.asarray(labels)
    if (n_neighbors != 6 or xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 7
            or groups.shape != (len(xy),) or not np.isfinite(xy).all() or pd.isna(groups).any()):
        raise ValueError("PAS requires >=7 finite 2D spots, complete labels and exactly six neighbors")
    _, candidates = cKDTree(xy).query(xy, k=7, workers=1)
    neighbors = np.vstack([row[row != i][:6] for i, row in enumerate(candidates)])
    disagreements = (groups[neighbors] != groups[:, None]).sum(axis=1)
    return float(np.mean(disagreements >= 4))
