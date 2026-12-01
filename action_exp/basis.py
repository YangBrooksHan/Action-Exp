"""Time bases and weighted least-squares geometry for fully observed windows."""
import numpy as np


def clamped_bspline(times, count, degree=3):
    """Evaluate a uniform clamped B-spline basis on normalized times in [0, 1]."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0 or not np.all(np.isfinite(times)):
        raise ValueError("expected a finite, nonempty vector of times")
    if np.any((times < 0) | (times > 1)):
        raise ValueError("times must be in [0, 1]")
    if degree < 0 or count <= degree:
        raise ValueError("require 0 <= degree < count")

    knots = np.r_[np.zeros(degree), np.linspace(0, 1, count - degree + 1), np.ones(degree)]
    x = times[:, None]
    basis = ((knots[:-1] <= x) & (x < knots[1:])).astype(float)
    for order in range(1, degree + 1):
        left_span = knots[order:-1] - knots[:-order-1]
        right_span = knots[order+1:] - knots[1:-order]
        left = np.divide(x - knots[:-order-1], left_span, out=np.zeros_like(basis[:, :-1]),
                         where=left_span > 0)
        right = np.divide(knots[order+1:] - x, right_span, out=np.zeros_like(basis[:, 1:]),
                          where=right_span > 0)
        basis = left * basis[:, :-1] + right * basis[:, 1:]
    basis[times == 1, -1] = 1
    return basis


def dct_basis(sample_count, count):
    """Return the first count orthonormal DCT-II synthesis vectors."""
    if not 1 <= count <= sample_count:
        raise ValueError("require 1 <= count <= sample_count")
    time = np.arange(sample_count)[:, None] + 0.5
    frequency = np.arange(count)[None, :]
    basis = np.sqrt(2 / sample_count) * np.cos(np.pi * time * frequency / sample_count)
    basis[:, 0] /= np.sqrt(2)
    return basis


class MetricBasis:
    """Whiten one fixed time basis under a diagonal positive physical metric."""

    def __init__(self, basis, weights):
        self.basis = np.array(basis, dtype=float, copy=True)
        weights = np.asarray(weights, dtype=float)
        if self.basis.ndim != 2 or min(self.basis.shape) == 0 or weights.shape != self.basis.shape[:1]:
            raise ValueError("expected a [time, rank] basis and one weight per time")
        if not np.all(np.isfinite(self.basis)) or not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("the basis must be finite and weights must be finite and positive")
        self.sqrt_weights = np.sqrt(weights)
        weighted = self.sqrt_weights[:, None] * self.basis
        if np.linalg.matrix_rank(weighted) != weighted.shape[1]:
            raise ValueError("the weighted basis must have full column rank")
        self.orthogonal, self.factor = np.linalg.qr(weighted, mode="reduced")

    def encode(self, samples):
        """Map [time, channels] samples to orthonormal coefficient coordinates."""
        samples = self._matrix(samples, self.basis.shape[0])
        return self.orthogonal.T @ (self.sqrt_weights[:, None] * samples)

    def decode(self, coordinates):
        """Decode orthonormal coefficient coordinates into physical samples."""
        coordinates = self._matrix(coordinates, self.basis.shape[1])
        return (self.orthogonal @ coordinates) / self.sqrt_weights[:, None]

    def coefficients(self, coordinates):
        """Recover the coefficients in the original, locally supported basis."""
        return np.linalg.solve(self.factor, self._matrix(coordinates, self.basis.shape[1]))

    def error_terms(self, samples, prediction):
        """Return exact weighted squared floor, coefficient error, and decoded error."""
        samples = self._matrix(samples, self.basis.shape[0])
        fitted = self.encode(samples)
        prediction = self._matrix(prediction, self.basis.shape[1])
        if prediction.shape != fitted.shape:
            raise ValueError("prediction and samples must have the same channel count")
        residual = self.sqrt_weights[:, None] * (samples - self.decode(fitted))
        total = self.sqrt_weights[:, None] * (samples - self.decode(prediction))
        return dict(floor=float(np.sum(residual**2)),
                    prediction=float(np.sum((prediction - fitted)**2)),
                    total=float(np.sum(total**2)))

    @staticmethod
    def _matrix(values, rows):
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[0] != rows or not np.all(np.isfinite(values)):
            raise ValueError(f"expected a finite matrix with {rows} rows")
        return values
