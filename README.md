# kalman-lab

[![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](pyproject.toml)

A zero-dependency Kalman filter toolkit for Python. `kalman-lab` implements
the classic state-estimation toolbox — a general linear Kalman filter, a
Rauch–Tung–Striebel (RTS) smoother, and an extended Kalman filter (EKF)
with numerical Jacobians — using nothing but the Python standard library.
Matrix operations (multiplication, transpose, Gauss–Jordan inversion with
partial pivoting) are hand-written and readable, which makes the package
equally suited to teaching, prototyping, and embedding in environments
where installing NumPy is not an option.

## Features

- **General linear Kalman filter** — arbitrary state/measurement
  dimensions, optional control input (`B u`), Joseph-form covariance
  update for numerical symmetry, and a full predict/update history.
- **RTS smoother** — backward Rauch–Tung–Striebel pass over a filter run;
  the smoothed endpoint equals the filtered endpoint by construction.
- **Extended Kalman filter** — supply nonlinear dynamics `f(x)` and
  measurement `h(x)` callables; Jacobians are computed by central
  differences, so no analytic derivatives are needed.
- **Ready-made motion models** — 1-D random walk, constant velocity, and
  constant acceleration, with textbook discrete process-noise matrices.
- **Seeded synthetic data** — reproducible constant-velocity tracking,
  random-walk, and pendulum data sets for experiments and benchmarks.
- **RMSE evaluation** — compare raw measurements, filtered estimates, and
  smoothed estimates against ground truth.
- **CSV in/out and JSON summaries** — filter a CSV of measurements from
  the command line, optionally with smoothing.
- **Zero third-party dependencies**, Python ≥ 3.9, fully unit-tested
  (80+ tests, including hand-verified closed-form reference values).

## Installation

```bash
git clone https://github.com/zhengas2o3/kalman-lab.git
cd kalman-lab
pip install .
```

Or simply run it from the source tree — there is nothing to install:

```bash
python3 -m kalman_lab demo
```

## Quickstart

### Command line

Run the seeded constant-velocity tracking demo. A target moves at roughly
constant velocity while position measurements arrive with noise
(σ = 2.0); the filter and smoother recover the trajectory:

```bash
$ kalman-lab demo
Kalman filter demo (constant-velocity tracking)
  samples: 60  seed: 42  dt: 1.0
  measurement noise std: 2.00
  RMSE raw measurements: 1.8029
  RMSE filtered:         1.0026
  RMSE smoothed (RTS):   0.4886
  final true position:     49.8601
  final filtered position: 49.3686
  final filtered velocity: 0.7944 (true 1.0037)
```

Filtering cuts the position error almost in half, and the RTS smoother —
which also uses future measurements — halves it again.

The EKF demo tracks a nonlinear pendulum from noisy angle measurements:

```bash
$ kalman-lab ekf-demo
Extended Kalman filter demo (pendulum)
  samples: 100  seed: 42  dt: 0.1
  measurement noise std: 0.05
  RMSE raw measurements: 0.0440
  RMSE filtered (EKF):   0.0104
  final true angle:     0.4106
  final filtered angle: 0.4070
  final filtered omega: 1.0334 (true 1.0954)
```

Generate synthetic data and filter it back from CSV, with smoothing:

```bash
$ kalman-lab generate --n 60 -o data.csv
Wrote 60 rows to data.csv
$ kalman-lab track data.csv --smooth | head -6
t,measurement,estimate,velocity
0,-0.288181,-0.112366,1.027980
1,0.768723,0.917774,1.032302
2,1.753987,1.950953,1.034056
3,3.651841,2.983521,1.031081
4,3.443092,4.012222,1.026321
```

Every subcommand accepts `--json` for a machine-readable summary, e.g.
`kalman-lab demo --json`. `track` supports `--model cv|ca|rw`,
`--process-noise`, `--measurement-noise`, `--dt`, and `-o/--output`.
Input CSVs may name the measurement column `measurement`, `value`, `z`,
`position`, `y`, or `observed`; otherwise the second column (or the only
column) is used.

### Library

```python
from kalman_lab import KalmanFilter, generate_cv_data, make_model, rmse, rts_smoother

data = generate_cv_data(n=60, seed=42, measurement_std=2.0)
model = make_model("cv", dt=1.0, process_noise=0.05, measurement_noise=4.0)

kf = KalmanFilter(model["x0"], model["P0"], model["F"],
                  model["H"], model["Q"], model["R"])
result = kf.run([[z] for z in data["measurement"]])
smoothed, _ = rts_smoother(result, model["F"])

print("raw RMSE:     ", rmse(data["measurement"], data["true_position"]))
print("filtered RMSE:", rmse([s[0] for s in result.filtered_states],
                               data["true_position"]))
print("smoothed RMSE:", rmse([s[0] for s in smoothed], data["true_position"]))
```

For nonlinear systems, hand the EKF two callables:

```python
from kalman_lab import ExtendedKalmanFilter, pendulum_dynamics
from kalman_lab import matrix as mx

ekf = ExtendedKalmanFilter(
    x0=[0.4, 0.0],
    p0=mx.diag([0.1, 0.1]),
    f=pendulum_dynamics(dt=0.1),   # nonlinear dynamics
    h=lambda x: [x[0]],            # observe the angle only
    q=mx.diag([1e-5, 1e-4]),
    r=[[0.05 ** 2]],
)
state = ekf.step([0.48])           # predict + update with one measurement
```

## How it works

The linear filter alternates two steps. **Predict** propagates the state
and covariance through the dynamics model (`x ← Fx`, `P ← FPFᵀ + Q`).
**Update** folds in a measurement with the Kalman gain
`K = PHᵀ(HPHᵀ + R)⁻¹`, using the Joseph form
`P ← (I − KH)P(I − KH)ᵀ + KRKᵀ` so the covariance stays symmetric.
The RTS smoother then walks the recorded history backwards, refining each
estimate with everything learned later. The EKF linearises `f` and `h`
around the current estimate at every step via central-difference
Jacobians, and otherwise reuses the same machinery.

## Project structure

```
kalman-lab/
├── kalman_lab/
│   ├── __init__.py     # public API re-exports
│   ├── __main__.py     # python -m kalman_lab
│   ├── cli.py          # demo / ekf-demo / generate / track subcommands
│   ├── ekf.py          # extended Kalman filter + numerical Jacobians
│   ├── kalman.py       # linear Kalman filter + RTS smoother
│   ├── matrix.py       # hand-written dense matrix operations
│   ├── metrics.py      # RMSE / MAE / max-abs-error
│   └── models.py       # motion models + seeded synthetic data
├── tests/              # unittest suite (80+ tests)
├── pyproject.toml
├── LICENSE
└── README.md
```

## Development

```bash
python3 -m unittest discover -s tests   # run the test suite
python3 -m kalman_lab demo              # smoke-test the CLI
```

## Roadmap

- [ ] Unscented Kalman filter (UKF) with sigma points
- [ ] Multi-dimensional (2-D/3-D) constant-velocity tracking models
- [ ] Fixed-lag smoother and missing-measurement handling
- [ ] Innovation-based adaptive noise estimation
- [ ] Optional plotting helpers (kept dependency-free via SVG output)

## License

MIT © 2026 Ruizhao Zheng. See [LICENSE](LICENSE) for details.
