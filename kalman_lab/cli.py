"""Command-line interface for kalman-lab.

Subcommands:
  demo      seeded constant-velocity tracking demo (filter + RTS smoother)
  ekf-demo  seeded pendulum demo for the extended Kalman filter
  generate  write synthetic constant-velocity data as CSV
  track     filter a CSV file of measurements
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from typing import List, Optional, Sequence, Tuple

from . import matrix as mx
from .ekf import ExtendedKalmanFilter
from .kalman import KalmanFilter, rts_smoother
from .metrics import rmse
from .models import (
    generate_cv_data,
    generate_pendulum_data,
    make_model,
    pendulum_dynamics,
)

_MEASUREMENT_COLUMNS = ("measurement", "value", "z", "position", "y", "observed")


def _run_cv_demo(args: argparse.Namespace) -> dict:
    data = generate_cv_data(
        n=args.n,
        dt=args.dt,
        seed=args.seed,
        measurement_std=args.measurement_std,
        accel_std=args.accel_std,
    )
    model = make_model(
        "cv",
        dt=args.dt,
        process_noise=args.process_noise,
        measurement_noise=args.measurement_std**2,
    )
    kf = KalmanFilter(
        model["x0"], model["P0"], model["F"], model["H"], model["Q"], model["R"]  # type: ignore[arg-type]
    )
    result = kf.run([[z] for z in data["measurement"]])
    smoothed, _ = rts_smoother(result, model["F"])  # type: ignore[arg-type]
    filtered_pos = [state[0] for state in result.filtered_states]
    smoothed_pos = [state[0] for state in smoothed]
    return {
        "command": "demo",
        "model": "constant-velocity",
        "n": args.n,
        "seed": args.seed,
        "dt": args.dt,
        "measurement_std": args.measurement_std,
        "rmse_raw": rmse(data["measurement"], data["true_position"]),
        "rmse_filtered": rmse(filtered_pos, data["true_position"]),
        "rmse_smoothed": rmse(smoothed_pos, data["true_position"]),
        "final_true_position": data["true_position"][-1],
        "final_filtered_position": filtered_pos[-1],
        "final_filtered_velocity": result.filtered_states[-1][1],
        "final_true_velocity": data["true_velocity"][-1],
    }


def _cmd_demo(args: argparse.Namespace) -> int:
    summary = _run_cv_demo(args)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print("Kalman filter demo (constant-velocity tracking)")
    print(f"  samples: {summary['n']}  seed: {summary['seed']}  dt: {summary['dt']}")
    print(f"  measurement noise std: {summary['measurement_std']:.2f}")
    print(f"  RMSE raw measurements: {summary['rmse_raw']:.4f}")
    print(f"  RMSE filtered:         {summary['rmse_filtered']:.4f}")
    print(f"  RMSE smoothed (RTS):   {summary['rmse_smoothed']:.4f}")
    print(f"  final true position:     {summary['final_true_position']:.4f}")
    print(f"  final filtered position: {summary['final_filtered_position']:.4f}")
    print(
        f"  final filtered velocity: {summary['final_filtered_velocity']:.4f}"
        f" (true {summary['final_true_velocity']:.4f})"
    )
    return 0


def _cmd_ekf_demo(args: argparse.Namespace) -> int:
    data = generate_pendulum_data(
        n=args.n, dt=args.dt, seed=args.seed, measurement_std=args.measurement_std
    )
    ekf = ExtendedKalmanFilter(
        x0=[0.4, 0.0],
        p0=mx.diag([0.1, 0.1]),
        f=pendulum_dynamics(args.dt),
        h=lambda x: [x[0]],
        q=mx.diag([1e-5, 1e-4]),
        r=[[args.measurement_std**2]],
    )
    result = ekf.run([[z] for z in data["measurement"]])
    filtered_angle = [state[0] for state in result.filtered_states]
    summary = {
        "command": "ekf-demo",
        "model": "pendulum",
        "n": args.n,
        "seed": args.seed,
        "dt": args.dt,
        "measurement_std": args.measurement_std,
        "rmse_raw": rmse(data["measurement"], data["true_angle"]),
        "rmse_filtered": rmse(filtered_angle, data["true_angle"]),
        "final_true_angle": data["true_angle"][-1],
        "final_filtered_angle": filtered_angle[-1],
        "final_filtered_omega": result.filtered_states[-1][1],
        "final_true_omega": data["true_omega"][-1],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print("Extended Kalman filter demo (pendulum)")
    print(f"  samples: {summary['n']}  seed: {summary['seed']}  dt: {summary['dt']}")
    print(f"  measurement noise std: {summary['measurement_std']:.2f}")
    print(f"  RMSE raw measurements: {summary['rmse_raw']:.4f}")
    print(f"  RMSE filtered (EKF):   {summary['rmse_filtered']:.4f}")
    print(f"  final true angle:     {summary['final_true_angle']:.4f}")
    print(f"  final filtered angle: {summary['final_filtered_angle']:.4f}")
    print(
        f"  final filtered omega: {summary['final_filtered_omega']:.4f}"
        f" (true {summary['final_true_omega']:.4f})"
    )
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    data = generate_cv_data(
        n=args.n,
        dt=args.dt,
        seed=args.seed,
        measurement_std=args.measurement_std,
        accel_std=args.accel_std,
    )
    rows = [
        [f"{t:.6g}", f"{p:.6f}", f"{v:.6f}", f"{z:.6f}"]
        for t, p, v, z in zip(
            data["t"], data["true_position"], data["true_velocity"], data["measurement"]
        )
    ]
    header = ["t", "true_position", "true_velocity", "measurement"]
    if args.output:
        with open(args.output, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
    if args.json:
        print(
            json.dumps(
                {
                    "command": "generate",
                    "n": args.n,
                    "seed": args.seed,
                    "dt": args.dt,
                    "output": args.output,
                },
                indent=2,
            )
        )
    elif not args.output:
        writer = csv.writer(sys.stdout)
        writer.writerow(header)
        writer.writerows(rows)
    else:
        print(f"Wrote {args.n} rows to {args.output}")
    return 0


def read_measurements(path: str, dt: float) -> Tuple[List[float], List[float]]:
    """Read ``(times, measurements)`` from a CSV file.

    The measurement column is picked by header name when possible
    (``measurement``, ``value``, ``z``, ``position``, ``y``, ``observed``);
    otherwise the second column is used, or the only column for
    single-column files.  A ``t``/``time`` column supplies timestamps,
    otherwise times are ``index * dt``.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.reader(handle) if row and any(c.strip() for c in row)]
    if not rows:
        raise ValueError(f"{path}: file is empty")

    header = [cell.strip().lower() for cell in rows[0]]
    has_header = any(not _is_number(cell) for cell in header)
    times: List[float] = []
    measurements: List[float] = []

    if has_header:
        meas_idx = next(
            (header.index(name) for name in _MEASUREMENT_COLUMNS if name in header),
            1 if len(header) > 1 else 0,
        )
        time_idx = next(
            (header.index(name) for name in ("t", "time") if name in header), None
        )
        data_rows = rows[1:]
    else:
        meas_idx = 1 if len(rows[0]) > 1 else 0
        time_idx = 0 if len(rows[0]) > 1 else None
        data_rows = rows

    for index, row in enumerate(data_rows):
        if meas_idx >= len(row):
            raise ValueError(f"{path}: row {index + 1} has no measurement column")
        measurements.append(float(row[meas_idx]))
        if time_idx is not None and time_idx < len(row) and time_idx != meas_idx:
            times.append(float(row[time_idx]))
        else:
            times.append(index * dt)
    if not measurements:
        raise ValueError(f"{path}: no measurement rows found")
    return times, measurements


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _cmd_track(args: argparse.Namespace) -> int:
    times, measurements = read_measurements(args.input, args.dt)
    model = make_model(
        args.model,
        dt=args.dt,
        process_noise=args.process_noise,
        measurement_noise=args.measurement_noise,
    )
    kf = KalmanFilter(
        model["x0"], model["P0"], model["F"], model["H"], model["Q"], model["R"]  # type: ignore[arg-type]
    )
    result = kf.run([[z] for z in measurements])
    states = result.filtered_states
    if args.smooth:
        states, _ = rts_smoother(result, model["F"])  # type: ignore[arg-type]

    rows = []
    for t, z, state in zip(times, measurements, states):
        velocity = f"{state[1]:.6f}" if len(state) > 1 else ""
        rows.append([f"{t:.6g}", f"{z:.6f}", f"{state[0]:.6f}", velocity])
    header = ["t", "measurement", "estimate", "velocity"]

    if args.output:
        with open(args.output, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    if args.json:
        summary = {
            "command": "track",
            "model": args.model,
            "smooth": bool(args.smooth),
            "n": len(measurements),
            "input": args.input,
            "output": args.output,
            "final_estimate": states[-1][0],
            "final_velocity": states[-1][1] if len(states[-1]) > 1 else None,
        }
        if not args.output:
            summary["estimates"] = [state[0] for state in states]
        print(json.dumps(summary, indent=2))
    elif not args.output:
        writer = csv.writer(sys.stdout)
        writer.writerow(header)
        writer.writerows(rows)
    else:
        print(f"Wrote {len(rows)} rows to {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kalman-lab",
        description="Kalman filter toolkit: linear KF, RTS smoother and EKF.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="seeded constant-velocity tracking demo")
    demo.add_argument("--n", type=int, default=60, help="number of samples")
    demo.add_argument("--seed", type=int, default=42, help="random seed")
    demo.add_argument("--dt", type=float, default=1.0, help="time step")
    demo.add_argument("--measurement-std", type=float, default=2.0)
    demo.add_argument("--accel-std", type=float, default=0.1)
    demo.add_argument("--process-noise", type=float, default=0.05)
    demo.add_argument("--json", action="store_true", help="emit JSON summary")
    demo.set_defaults(func=_cmd_demo)

    ekf = sub.add_parser("ekf-demo", help="seeded pendulum EKF demo")
    ekf.add_argument("--n", type=int, default=100, help="number of samples")
    ekf.add_argument("--seed", type=int, default=42, help="random seed")
    ekf.add_argument("--dt", type=float, default=0.1, help="time step")
    ekf.add_argument("--measurement-std", type=float, default=0.05)
    ekf.add_argument("--json", action="store_true", help="emit JSON summary")
    ekf.set_defaults(func=_cmd_ekf_demo)

    gen = sub.add_parser("generate", help="write synthetic tracking data as CSV")
    gen.add_argument("--n", type=int, default=60, help="number of samples")
    gen.add_argument("--seed", type=int, default=42, help="random seed")
    gen.add_argument("--dt", type=float, default=1.0, help="time step")
    gen.add_argument("--measurement-std", type=float, default=2.0)
    gen.add_argument("--accel-std", type=float, default=0.1)
    gen.add_argument("-o", "--output", help="output CSV path (default: stdout)")
    gen.add_argument("--json", action="store_true", help="emit JSON summary")
    gen.set_defaults(func=_cmd_generate)

    track = sub.add_parser("track", help="filter measurements from a CSV file")
    track.add_argument("input", help="input CSV with a measurement column")
    track.add_argument("-o", "--output", help="output CSV path (default: stdout)")
    track.add_argument("--model", choices=["cv", "ca", "rw"], default="cv")
    track.add_argument("--dt", type=float, default=1.0, help="time step")
    track.add_argument("--process-noise", type=float, default=0.05)
    track.add_argument(
        "--measurement-noise",
        type=float,
        default=4.0,
        help="measurement variance (default matches demo std of 2.0)",
    )
    track.add_argument(
        "--smooth", action="store_true", help="apply the RTS smoother"
    )
    track.add_argument("--json", action="store_true", help="emit JSON summary")
    track.set_defaults(func=_cmd_track)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
