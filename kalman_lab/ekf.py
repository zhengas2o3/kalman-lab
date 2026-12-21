"""Extended Kalman filter (EKF) with numerical Jacobians."""

from __future__ import annotations

from typing import Callable, List, Sequence

from . import matrix as mx
from .kalman import FilterResult

StateFunction = Callable[[Sequence[float]], Sequence[float]]


def numerical_jacobian(
    func: StateFunction, x: Sequence[float], eps: float = 1e-6
) -> mx.Matrix:
    """Central-difference Jacobian of *func* evaluated at *x*.

    Returns a matrix with one row per output component and one column per
    input component.
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    x_list = [float(v) for v in x]
    base = func(x_list)
    rows = len(base)
    cols = len(x_list)
    jacobian = mx.zeros(rows, cols)
    for j in range(cols):
        step = eps * max(1.0, abs(x_list[j]))
        x_plus = list(x_list)
        x_minus = list(x_list)
        x_plus[j] += step
        x_minus[j] -= step
        y_plus = func(x_plus)
        y_minus = func(x_minus)
        for i in range(rows):
            jacobian[i][j] = (float(y_plus[i]) - float(y_minus[i])) / (2.0 * step)
    return jacobian


class ExtendedKalmanFilter:
    """Extended Kalman filter for nonlinear dynamics/measurements.

    ``f`` maps a state to the next state, ``h`` maps a state to the
    expected measurement.  Jacobians are computed numerically, so callers
    only supply the two functions plus noise covariances ``q`` and ``r``.
    """

    def __init__(
        self,
        x0: Sequence[float],
        p0: Sequence[Sequence[float]],
        f: StateFunction,
        h: StateFunction,
        q: Sequence[Sequence[float]],
        r: Sequence[Sequence[float]],
    ) -> None:
        if not x0:
            raise ValueError("x0 must be non-empty")
        self._x: mx.Vector = [float(v) for v in x0]
        self._p: mx.Matrix = mx.copy_matrix(p0)
        self.f = f
        self.h = h
        self.Q = mx.copy_matrix(q)
        self.R = mx.copy_matrix(r)
        n = len(self._x)
        if len(self._p) != n or len(self._p[0]) != n:
            raise ValueError("p0 must be n x n where n = len(x0)")
        if len(self.Q) != n or len(self.Q[0]) != n:
            raise ValueError("q must be n x n where n = len(x0)")
        m = len(self.h(self._x))
        if len(self.R) != m or len(self.R[0]) != m:
            raise ValueError("r must be m x m where m = len(h(x0))")

    @property
    def x(self) -> mx.Vector:
        return list(self._x)

    @property
    def p(self) -> mx.Matrix:
        return mx.copy_matrix(self._p)

    @property
    def state_dim(self) -> int:
        return len(self._x)

    def predict(self) -> mx.Vector:
        """Propagate through the nonlinear dynamics ``f``."""
        jac = numerical_jacobian(self.f, self._x)
        self._x = [float(v) for v in self.f(self._x)]
        self._p = mx.symmetrize(
            mx.add(mx.matmul(mx.matmul(jac, self._p), mx.transpose(jac)), self.Q)
        )
        return self.x

    def update(self, z: Sequence[float]) -> mx.Vector:
        """Incorporate measurement *z* through the nonlinear model ``h``."""
        expected = [float(v) for v in self.h(self._x)]
        if len(z) != len(expected):
            raise ValueError(
                f"measurement has length {len(z)}, expected {len(expected)}"
            )
        jac = numerical_jacobian(self.h, self._x)
        innovation = mx.vec_subtract(z, expected)
        s = mx.add(mx.matmul(mx.matmul(jac, self._p), mx.transpose(jac)), self.R)
        gain = mx.matmul(mx.matmul(self._p, mx.transpose(jac)), mx.inverse(s))
        self._x = mx.vec_add(self._x, mx.matvec(gain, innovation))
        ikh = mx.subtract(mx.identity(self.state_dim), mx.matmul(gain, jac))
        self._p = mx.symmetrize(
            mx.add(
                mx.matmul(mx.matmul(ikh, self._p), mx.transpose(ikh)),
                mx.matmul(mx.matmul(gain, self.R), mx.transpose(gain)),
            )
        )
        return self.x

    def step(self, z: Sequence[float]) -> mx.Vector:
        """One full predict-then-update cycle."""
        self.predict()
        return self.update(z)

    def run(self, measurements: Sequence[Sequence[float]]) -> FilterResult:
        """Filter a sequence; first measurement updates the prior directly."""
        result = FilterResult()
        for index, z in enumerate(measurements):
            if index > 0:
                self.predict()
            result.predicted_states.append(self.x)
            result.predicted_covariances.append(self.p)
            result.innovations.append(
                mx.vec_subtract(z, [float(v) for v in self.h(self._x)])
            )
            self.update(z)
            result.filtered_states.append(self.x)
            result.filtered_covariances.append(self.p)
        return result
