"""Ready-made motion models and seeded synthetic-data generation."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence

from . import matrix as mx


def constant_velocity_model(
    dt: float = 1.0,
    process_noise: float = 0.05,
    measurement_noise: float = 1.0,
) -> Dict[str, object]:
    """2-D constant-velocity model, state ``[position, velocity]``.

    ``process_noise`` is the spectral density of a continuous white-noise
    acceleration; ``measurement_noise`` is the position measurement
    variance.  Only position is observed.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    if process_noise < 0 or measurement_noise <= 0:
        raise ValueError("process_noise must be >= 0 and measurement_noise > 0")
    q = process_noise
    return {
        "F": [[1.0, dt], [0.0, 1.0]],
        "H": [[1.0, 0.0]],
        "Q": [
            [q * dt**4 / 4.0, q * dt**3 / 2.0],
            [q * dt**3 / 2.0, q * dt**2],
        ],
        "R": [[float(measurement_noise)]],
        "x0": [0.0, 0.0],
        "P0": mx.diag([10.0, 10.0]),
    }


def constant_acceleration_model(
    dt: float = 1.0,
    process_noise: float = 0.01,
    measurement_noise: float = 1.0,
) -> Dict[str, object]:
    """3-D constant-acceleration model, state ``[position, velocity, accel]``.

    ``process_noise`` scales a discrete white-noise jerk term;
    ``measurement_noise`` is the position measurement variance.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    if process_noise < 0 or measurement_noise <= 0:
        raise ValueError("process_noise must be >= 0 and measurement_noise > 0")
    g = [dt**3 / 6.0, dt**2 / 2.0, dt]
    q = [[process_noise * g[i] * g[j] for j in range(3)] for i in range(3)]
    return {
        "F": [
            [1.0, dt, dt**2 / 2.0],
            [0.0, 1.0, dt],
            [0.0, 0.0, 1.0],
        ],
        "H": [[1.0, 0.0, 0.0]],
        "Q": q,
        "R": [[float(measurement_noise)]],
        "x0": [0.0, 0.0, 0.0],
        "P0": mx.diag([10.0, 10.0, 10.0]),
    }


def random_walk_model(
    process_noise: float = 0.1,
    measurement_noise: float = 1.0,
) -> Dict[str, object]:
    """1-D random-walk model, state ``[value]``, fully observed."""
    if process_noise < 0 or measurement_noise <= 0:
        raise ValueError("process_noise must be >= 0 and measurement_noise > 0")
    return {
        "F": [[1.0]],
        "H": [[1.0]],
        "Q": [[float(process_noise)]],
        "R": [[float(measurement_noise)]],
        "x0": [0.0],
        "P0": [[10.0]],
    }


MODELS = {
    "cv": constant_velocity_model,
    "ca": constant_acceleration_model,
    "rw": random_walk_model,
}


def make_model(
    name: str,
    dt: float = 1.0,
    process_noise: float = 0.05,
    measurement_noise: float = 1.0,
) -> Dict[str, object]:
    """Build a named model (``cv``, ``ca`` or ``rw``)."""
    key = name.lower()
    if key == "rw":
        return random_walk_model(process_noise, measurement_noise)
    if key in MODELS:
        return MODELS[key](dt, process_noise, measurement_noise)  # type: ignore[operator]
    raise ValueError(f"unknown model {name!r}; choose from cv, ca, rw")


def generate_cv_data(
    n: int = 60,
    dt: float = 1.0,
    seed: int = 42,
    measurement_std: float = 2.0,
    accel_std: float = 0.1,
    initial_position: float = 0.0,
    initial_velocity: float = 1.0,
) -> Dict[str, List[float]]:
    """Seeded constant-velocity tracking data with noisy measurements.

    Returns parallel lists ``t``, ``true_position``, ``true_velocity`` and
    ``measurement``.  The same seed always produces the same data.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if dt <= 0 or measurement_std < 0 or accel_std < 0:
        raise ValueError("dt must be > 0 and noise levels must be >= 0")
    rng = random.Random(seed)
    position = float(initial_position)
    velocity = float(initial_velocity)
    data: Dict[str, List[float]] = {
        "t": [],
        "true_position": [],
        "true_velocity": [],
        "measurement": [],
    }
    for i in range(n):
        data["t"].append(i * dt)
        data["true_position"].append(position)
        data["true_velocity"].append(velocity)
        data["measurement"].append(position + rng.gauss(0.0, measurement_std))
        accel = rng.gauss(0.0, accel_std)
        position += velocity * dt + 0.5 * accel * dt**2
        velocity += accel * dt
    return data


def generate_random_walk_data(
    n: int = 60,
    seed: int = 42,
    step_std: float = 0.3,
    measurement_std: float = 1.0,
    initial_value: float = 0.0,
) -> Dict[str, List[float]]:
    """Seeded random-walk data with noisy measurements."""
    if n <= 0:
        raise ValueError("n must be positive")
    if step_std < 0 or measurement_std < 0:
        raise ValueError("noise levels must be >= 0")
    rng = random.Random(seed)
    value = float(initial_value)
    data: Dict[str, List[float]] = {"t": [], "true_value": [], "measurement": []}
    for i in range(n):
        data["t"].append(float(i))
        data["true_value"].append(value)
        data["measurement"].append(value + rng.gauss(0.0, measurement_std))
        value += rng.gauss(0.0, step_std)
    return data


def pendulum_dynamics(dt: float = 0.1, gravity: float = 9.81, length: float = 1.0):
    """Return the nonlinear pendulum transition function ``f(x)``.

    State is ``[angle, angular_velocity]``; integration is semi-implicit
    Euler.  Intended as an EKF example.
    """
    if dt <= 0 or length <= 0:
        raise ValueError("dt and length must be positive")

    def f(x: Sequence[float]) -> List[float]:
        angle, omega = float(x[0]), float(x[1])
        omega_next = omega - (gravity / length) * math.sin(angle) * dt
        angle_next = angle + omega_next * dt
        return [angle_next, omega_next]

    return f


def generate_pendulum_data(
    n: int = 100,
    dt: float = 0.1,
    seed: int = 42,
    measurement_std: float = 0.05,
    initial_angle: float = 0.5,
    initial_omega: float = 0.0,
) -> Dict[str, List[float]]:
    """Seeded pendulum angle measurements for the EKF demo."""
    if n <= 0:
        raise ValueError("n must be positive")
    if measurement_std < 0:
        raise ValueError("measurement_std must be >= 0")
    rng = random.Random(seed)
    f = pendulum_dynamics(dt)
    state = [float(initial_angle), float(initial_omega)]
    data: Dict[str, List[float]] = {
        "t": [],
        "true_angle": [],
        "true_omega": [],
        "measurement": [],
    }
    for i in range(n):
        data["t"].append(i * dt)
        data["true_angle"].append(state[0])
        data["true_omega"].append(state[1])
        data["measurement"].append(state[0] + rng.gauss(0.0, measurement_std))
        state = f(state)
    return data
