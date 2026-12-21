"""Linear Kalman filter and Rauch-Tung-Striebel (RTS) smoother."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from . import matrix as mx


@dataclass
class FilterResult:
    """History produced by :meth:`KalmanFilter.run`.

    ``predicted_states[k]`` is the state predicted *before* measurement
    ``k`` was incorporated (for ``k == 0`` it is the prior), and
    ``filtered_states[k]`` is the state after incorporating it.  Keeping
    both is exactly what the RTS smoother needs.
    """

    filtered_states: List[mx.Vector] = field(default_factory=list)
    filtered_covariances: List[mx.Matrix] = field(default_factory=list)
    predicted_states: List[mx.Vector] = field(default_factory=list)
    predicted_covariances: List[mx.Matrix] = field(default_factory=list)
    innovations: List[mx.Vector] = field(default_factory=list)


class KalmanFilter:
    """General linear Kalman filter.

    State transition:   ``x <- F x + B u``   (control term optional)
    Measurement model:  ``z = H x + noise``  with covariance ``R``
    Process noise covariance: ``Q``

    Parameters are plain lists: ``x0`` is a vector, the rest are matrices.
    """

    def __init__(
        self,
        x0: Sequence[float],
        p0: Sequence[Sequence[float]],
        f: Sequence[Sequence[float]],
        h: Sequence[Sequence[float]],
        q: Sequence[Sequence[float]],
        r: Sequence[Sequence[float]],
        b: Optional[Sequence[Sequence[float]]] = None,
    ) -> None:
        if not x0:
            raise ValueError("x0 must be non-empty")
        self._x: mx.Vector = [float(v) for v in x0]
        self._p: mx.Matrix = mx.copy_matrix(p0)
        self.F = mx.copy_matrix(f)
        self.H = mx.copy_matrix(h)
        self.Q = mx.copy_matrix(q)
        self.R = mx.copy_matrix(r)
        self.B = mx.copy_matrix(b) if b is not None else None
        n = len(self._x)
        if len(self._p) != n or len(self._p[0]) != n:
            raise ValueError("p0 must be n x n where n = len(x0)")
        if len(self.F) != n or len(self.F[0]) != n:
            raise ValueError("f must be n x n where n = len(x0)")
        if len(self.Q) != n or len(self.Q[0]) != n:
            raise ValueError("q must be n x n where n = len(x0)")
        if len(self.H[0]) != n:
            raise ValueError("h must have n columns where n = len(x0)")
        m = len(self.H)
        if len(self.R) != m or len(self.R[0]) != m:
            raise ValueError("r must be m x m where m = number of rows of h")
        if self.B is not None and len(self.B) != n:
            raise ValueError("b must have n rows where n = len(x0)")

    @property
    def x(self) -> mx.Vector:
        """Current state estimate (a copy)."""
        return list(self._x)

    @property
    def p(self) -> mx.Matrix:
        """Current state covariance (a copy)."""
        return mx.copy_matrix(self._p)

    @property
    def state_dim(self) -> int:
        return len(self._x)

    @property
    def measurement_dim(self) -> int:
        return len(self.H)

    def predict(self, u: Optional[Sequence[float]] = None) -> mx.Vector:
        """Propagate the state one step through the dynamics model."""
        self._x = mx.matvec(self.F, self._x)
        if u is not None:
            if self.B is None:
                raise ValueError("control input given but no B matrix was provided")
            self._x = mx.vec_add(self._x, mx.matvec(self.B, u))
        self._p = mx.add(
            mx.matmul(mx.matmul(self.F, self._p), mx.transpose(self.F)), self.Q
        )
        self._p = mx.symmetrize(self._p)
        return self.x

    def update(self, z: Sequence[float]) -> mx.Vector:
        """Incorporate measurement *z* and return the updated state."""
        if len(z) != self.measurement_dim:
            raise ValueError(
                f"measurement has length {len(z)}, expected {self.measurement_dim}"
            )
        innovation = mx.vec_subtract(z, mx.matvec(self.H, self._x))
        s = mx.add(
            mx.matmul(mx.matmul(self.H, self._p), mx.transpose(self.H)), self.R
        )
        # Kalman gain K = P H^T S^-1
        gain = mx.matmul(mx.matmul(self._p, mx.transpose(self.H)), mx.inverse(s))
        self._x = mx.vec_add(self._x, mx.matvec(gain, innovation))
        # Joseph form keeps P symmetric positive semi-definite:
        # P = (I - K H) P (I - K H)^T + K R K^T
        ikh = mx.subtract(mx.identity(self.state_dim), mx.matmul(gain, self.H))
        self._p = mx.add(
            mx.matmul(mx.matmul(ikh, self._p), mx.transpose(ikh)),
            mx.matmul(mx.matmul(gain, self.R), mx.transpose(gain)),
        )
        self._p = mx.symmetrize(self._p)
        return self.x

    def step(
        self, z: Sequence[float], u: Optional[Sequence[float]] = None
    ) -> mx.Vector:
        """One full predict-then-update cycle."""
        self.predict(u)
        return self.update(z)

    def run(self, measurements: Sequence[Sequence[float]]) -> FilterResult:
        """Filter a sequence of measurements.

        The first measurement updates the prior directly; every later
        measurement is preceded by a prediction step.  This matches the
        common convention where the prior describes the state at the time
        of the first measurement.
        """
        result = FilterResult()
        for index, z in enumerate(measurements):
            if index > 0:
                self.predict()
            result.predicted_states.append(self.x)
            result.predicted_covariances.append(self.p)
            innovation = mx.vec_subtract(z, mx.matvec(self.H, self._x))
            result.innovations.append(innovation)
            self.update(z)
            result.filtered_states.append(self.x)
            result.filtered_covariances.append(self.p)
        return result


def rts_smoother(
    result: FilterResult,
    f: Sequence[Sequence[float]],
) -> tuple[List[mx.Vector], List[mx.Matrix]]:
    """Rauch-Tung-Striebel smoother over a :class:`FilterResult`.

    Uses the constant transition matrix *f* that produced the result.
    Returns ``(smoothed_states, smoothed_covariances)``.  The final
    smoothed state always equals the final filtered state.
    """
    n_steps = len(result.filtered_states)
    if n_steps == 0:
        return [], []
    f_mat = mx.copy_matrix(f)
    f_t = mx.transpose(f_mat)
    smoothed_states: List[mx.Vector] = [[] for _ in range(n_steps)]
    smoothed_covariances: List[mx.Matrix] = [[] for _ in range(n_steps)]
    smoothed_states[-1] = list(result.filtered_states[-1])
    smoothed_covariances[-1] = mx.copy_matrix(result.filtered_covariances[-1])

    for k in range(n_steps - 2, -1, -1):
        p_filt = result.filtered_covariances[k]
        p_pred_next = result.predicted_covariances[k + 1]
        # Smoother gain G = P_filt[k] F^T P_pred[k+1]^-1
        gain = mx.matmul(mx.matmul(p_filt, f_t), mx.inverse(p_pred_next))
        state_diff = mx.vec_subtract(
            smoothed_states[k + 1], result.predicted_states[k + 1]
        )
        smoothed_states[k] = mx.vec_add(
            result.filtered_states[k], mx.matvec(gain, state_diff)
        )
        cov_diff = mx.subtract(smoothed_covariances[k + 1], p_pred_next)
        smoothed_covariances[k] = mx.symmetrize(
            mx.add(p_filt, mx.matmul(mx.matmul(gain, cov_diff), mx.transpose(gain)))
        )
    return smoothed_states, smoothed_covariances
