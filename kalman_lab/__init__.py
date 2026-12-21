"""kalman-lab: a zero-dependency Kalman filter toolkit.

Provides a general linear Kalman filter, a Rauch-Tung-Striebel smoother,
an extended Kalman filter with numerical Jacobians, ready-made motion
models, seeded synthetic-data generation and error metrics — all built on
the Python standard library alone.
"""

from .ekf import ExtendedKalmanFilter, numerical_jacobian
from .kalman import FilterResult, KalmanFilter, rts_smoother
from .metrics import mae, max_abs_error, rmse
from .models import (
    constant_acceleration_model,
    constant_velocity_model,
    generate_cv_data,
    generate_pendulum_data,
    generate_random_walk_data,
    make_model,
    pendulum_dynamics,
    random_walk_model,
)

__version__ = "0.1.0"

__all__ = [
    "ExtendedKalmanFilter",
    "FilterResult",
    "KalmanFilter",
    "constant_acceleration_model",
    "constant_velocity_model",
    "generate_cv_data",
    "generate_pendulum_data",
    "generate_random_walk_data",
    "mae",
    "make_model",
    "max_abs_error",
    "numerical_jacobian",
    "pendulum_dynamics",
    "random_walk_model",
    "rmse",
    "rts_smoother",
    "__version__",
]
