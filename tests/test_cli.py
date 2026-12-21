import csv
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from kalman_lab.cli import main, read_measurements


def run_cli(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class TestDemoCommand(unittest.TestCase):
    def test_demo_text_output(self):
        code, out, _ = run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("Kalman filter demo", out)
        self.assertIn("RMSE filtered", out)
        self.assertIn("RMSE smoothed (RTS)", out)

    def test_demo_json_filtered_beats_raw_and_smoothed_beats_filtered(self):
        code, out, _ = run_cli(["demo", "--json"])
        self.assertEqual(code, 0)
        summary = json.loads(out)
        self.assertEqual(summary["n"], 60)
        self.assertLess(summary["rmse_filtered"], summary["rmse_raw"])
        self.assertLess(summary["rmse_smoothed"], summary["rmse_filtered"])

    def test_demo_is_deterministic(self):
        _, out_a, _ = run_cli(["demo", "--json", "--seed", "5"])
        _, out_b, _ = run_cli(["demo", "--json", "--seed", "5"])
        self.assertEqual(out_a, out_b)

    def test_ekf_demo_json(self):
        code, out, _ = run_cli(["ekf-demo", "--json"])
        self.assertEqual(code, 0)
        summary = json.loads(out)
        self.assertEqual(summary["model"], "pendulum")
        self.assertLess(summary["rmse_filtered"], summary["rmse_raw"])


class TestGenerateCommand(unittest.TestCase):
    def test_generate_to_stdout_csv(self):
        code, out, _ = run_cli(["generate", "--n", "5"])
        self.assertEqual(code, 0)
        rows = list(csv.reader(io.StringIO(out)))
        self.assertEqual(rows[0], ["t", "true_position", "true_velocity", "measurement"])
        self.assertEqual(len(rows), 6)

    def test_generate_to_file_with_json_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.csv")
            code, out, _ = run_cli(["generate", "--n", "4", "-o", path, "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["output"], path)
            with open(path, newline="", encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.reader(handle))), 5)


class TestTrackCommand(unittest.TestCase):
    def _write_csv(self, tmp, header, rows, name="in.csv"):
        path = os.path.join(tmp, name)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if header:
                writer.writerow(header)
            writer.writerows(rows)
        return path

    def test_track_to_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_csv(
                tmp, ["t", "measurement"],
                [[i, i + 0.1] for i in range(10)],
            )
            code, out, _ = run_cli(["track", path])
            self.assertEqual(code, 0)
            rows = list(csv.reader(io.StringIO(out)))
            self.assertEqual(rows[0], ["t", "measurement", "estimate", "velocity"])
            self.assertEqual(len(rows), 11)
            # Final estimate should be near the last measurement (9.1).
            self.assertAlmostEqual(float(rows[-1][2]), 9.1, delta=0.5)

    def test_track_smooth_json_with_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_csv(
                tmp, ["t", "measurement"], [[i, float(i)] for i in range(15)]
            )
            out_path = os.path.join(tmp, "out.csv")
            code, out, _ = run_cli(
                ["track", path, "-o", out_path, "--smooth", "--json"]
            )
            self.assertEqual(code, 0)
            summary = json.loads(out)
            self.assertTrue(summary["smooth"])
            self.assertEqual(summary["n"], 15)
            self.assertTrue(os.path.exists(out_path))

    def test_track_random_walk_model_has_no_velocity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_csv(tmp, ["measurement"], [[1.0], [1.2], [0.9]])
            code, out, _ = run_cli(["track", path, "--model", "rw"])
            self.assertEqual(code, 0)
            rows = list(csv.reader(io.StringIO(out)))
            self.assertEqual(rows[1][3], "")

    def test_track_missing_file_returns_error_code(self):
        code, _, err = run_cli(["track", "/nonexistent/measurements.csv"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


class TestReadMeasurements(unittest.TestCase):
    def _write(self, tmp, text):
        path = os.path.join(tmp, "data.csv")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    def test_named_measurement_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "t,measurement\n0,1.5\n1,2.5\n")
            times, values = read_measurements(path, dt=1.0)
            self.assertEqual(times, [0.0, 1.0])
            self.assertEqual(values, [1.5, 2.5])

    def test_single_column_without_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "1.0\n2.0\n3.0\n")
            times, values = read_measurements(path, dt=0.5)
            self.assertEqual(values, [1.0, 2.0, 3.0])
            self.assertEqual(times, [0.0, 0.5, 1.0])

    def test_two_columns_without_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "0,10.0\n2,11.0\n")
            times, values = read_measurements(path, dt=1.0)
            self.assertEqual(times, [0.0, 2.0])
            self.assertEqual(values, [10.0, 11.0])

    def test_empty_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "")
            with self.assertRaises(ValueError):
                read_measurements(path, dt=1.0)


if __name__ == "__main__":
    unittest.main()
