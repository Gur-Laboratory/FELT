"""Separation of resolved basin cores using frame coordinates on a fixed grid."""

import numpy as np
from scipy.ndimage import binary_erosion, maximum_filter, minimum_filter


class CoreSeparation:
    """Frame moments and local intensity maxima used throughout global merging."""

    def __init__(self, image, xy, rows, cols, distance_limit):
        points = np.asarray(xy, dtype=float)
        rows, cols = np.asarray(rows), np.asarray(cols)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("xy must contain two finite projected coordinates per frame")
        if rows.shape != (len(points),) or cols.shape != (len(points),):
            raise ValueError("rows and cols must contain one grid index per frame")
        for indices, axis_size in zip((rows, cols), image.shape):
            if not np.issubdtype(indices.dtype, np.integer):
                raise ValueError("rows and cols must be integer indices")
            if np.any((indices < 0) | (indices >= axis_size)):
                raise ValueError("rows and cols must be zero-based indices inside the grid")

        self.distance_limit = distance_limit
        # Standardization protects the covariance calculation against changes of units.
        # Frame positions, including their within-bin variation, are retained.
        if len(points):
            spread = points.std(axis=0)
            points = (points - points.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
        x, y = points.T
        index = np.ravel_multi_index((rows, cols), image.shape)
        quantities = (np.ones(len(x)), x, y, x*x, x*y, y*y)
        self.moments = np.array([
            np.bincount(index, weights=values, minlength=image.size)
            for values in quantities
        ]).reshape(6, *image.shape)
        self.occupied = self.moments[0] > 0
        # Larger intensity on the normalized -G image means lower free energy.
        self.local_maxima = ((image == maximum_filter(image, size=3)) &
                             (image > minimum_filter(image, size=3)))

    def _contains_minimum(self, core):
        interior = binary_erosion(core & self.occupied, structure=np.ones((3, 3), bool))
        return np.any(interior & self.local_maxima)

    def _statistics(self, core):
        n, x, y, xx, xy, yy = self.moments[:, core].sum(axis=1)
        # A resolved 3-by-3 minimum guarantees at least nine sampled frames.
        mean = np.array([x, y]) / n
        second = np.array([[xx, xy], [xy, yy]])
        covariance = (second - n * np.outer(mean, mean)) / (n - 1)
        return mean, covariance

    def vetoes_merge(self, first_core, second_core):
        if not self._contains_minimum(first_core) or not self._contains_minimum(second_core):
            return False
        mean1, cov1 = self._statistics(first_core)
        mean2, cov2 = self._statistics(second_core)
        eigenvalues, basis = np.linalg.eigh((cov1 + cov2) * 0.5)
        delta = basis.T @ (mean1 - mean2)
        positive = eigenvalues > max(1.0, eigenvalues.max()) * 1e-12
        if np.any(np.abs(delta[~positive]) > 1e-7):
            return True
        distance = np.sqrt(np.sum(delta[positive]**2 / eigenvalues[positive]))
        return distance > self.distance_limit
