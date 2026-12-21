import math
import unittest

from kalman_lab import (
    ExtendedKalmanFilter,
    KalmanFilter,
    constant_acceleration_model,
    constant_velocity_model,
    generate_cv_data,
    generate_pendulum_data,
    generate_random_walk_data,
    make_model,
    numerical_jacobian,
    pendulum_dynamics,
    random_walk_model,
    rmse,
)
from kalman_lab import matrix as mx


class TestNumericalJacobian(unittest.TestCase):
    def test_jacobian_of_quadratic(self):
        # f(x) = [x0^2, x0*x1]; J at (3, 2) = [[6, 0], [2, 3]]
        jac = numerical_jacobian(lambda x: [x[0] ** 2, x[0] * x[1]], [3.0, 2.0])
        self.assertAlmostEqual(jac[0][0], 6.0, places=5)
        self.assertAlmostEqual(jac[0][1], 0.0, places=5)
        self.assertAlmostEqual(jac[1][0], 2.0, places=5)
        self.assertAlmostEqual(jac[1][1], 3.0, places=5)

    def test_jacobian_of_linear_map_recovers_matrix(self):
        a = [[1.0, 2.0], [3.0, -1.0]]
        jac = numerical_jacobian(lambda x: mx.matvec(a, x), [0.7, -1.2])
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(jac[i][j], a[i][j], places=5)

    def test_jacobian_rejects_bad_eps(self):
        with self.assertRaises(ValueError):
            numerical_jacobian(lambda x: x, [1.0], eps=0.0)


class TestEkf(unittest.TestCase):
    def test_ekf_on_linear_model_matches_kalman_filter(self):
        model = constant_velocity_model(dt=1.0, process_noise=0.05,
                                        measurement_noise=4.0)
        f_mat, h_mat = model["F"], model["H"]
        data = generate_cv_data(n=30, seed=3)
        measurements = [[z] for z in data["measurement"]]

        kf = KalmanFilter(model["x0"], model["P0"], f_mat, h_mat,
                          model["Q"], model["R"])
        kf_result = kf.run(measurements)

        ekf = ExtendedKalmanFilter(
            model["x0"], model["P0"],
            f=lambda x: mx.matvec(f_mat, x),
            h=lambda x: mx.matvec(h_mat, x),
            q=model["Q"], r=model["R"],
        )
        ekf_result = ekf.run(measurements)

        for kf_state, ekf_state in zip(kf_result.filtered_states,
                                       ekf_result.filtered_states):
            self.assertAlmostEqual(kf_state[0], ekf_state[0], places=5)
            self.assertAlmostEqual(kf_state[1], ekf_state[1], places=5)

    def test_ekf_pendulum_beats_raw_measurements(self):
        data = generate_pendulum_data(n=100, dt=0.1, seed=42,
                                      measurement_std=0.05)
        ekf = ExtendedKalmanFilter(
            [0.4, 0.0], mx.diag([0.1, 0.1]),
            f=pendulum_dynamics(0.1), h=lambda x: [x[0]],
            q=mx.diag([1e-5, 1e-4]), r=[[0.05 ** 2]],
        )
        result = ekf.run([[z] for z in data["measurement"]])
        filtered = [s[0] for s in result.filtered_states]
        self.assertLess(rmse(filtered, data["true_angle"]),
                        rmse(data["measurement"], data["true_angle"]))

    def test_ekf_update_dimension_validation(self):
        ekf = ExtendedKalmanFilter(
            [0.0], [[1.0]], f=lambda x: x, h=lambda x: [x[0], x[0]],
            q=[[0.1]], r=mx.identity(2),
        )
        with self.assertRaises(ValueError):
            ekf.update([1.0])

    def test_ekf_dimension_validation(self):
        with self.assertRaises(ValueError):
            ExtendedKalmanFilter(
                [0.0, 0.0], [[1.0]], f=lambda x: x, h=lambda x: [x[0]],
                q=mx.identity(2), r=[[1.0]],
            )


class TestModels(unittest.TestCase):
    def test_constant_velocity_matrices(self):
        model = constant_velocity_model(dt=2.0, process_noise=0.05,
                                        measurement_noise=4.0)
        self.assertEqual(model["F"], [[1.0, 2.0], [0.0, 1.0]])
        self.assertEqual(model["H"], [[1.0, 0.0]])
        self.assertEqual(model["R"], [[4.0]])
        # Q = q * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]] = 0.05 * [[4,4],[4,4]]
        for row in model["Q"]:
            for value in row:
                self.assertAlmostEqual(value, 0.2)

    def test_constant_acceleration_transition(self):
        model = constant_acceleration_model(dt=2.0)
        self.assertEqual(model["F"],
                         [[1.0, 2.0, 2.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
        self.assertEqual(len(model["x0"]), 3)

    def test_random_walk_model(self):
        model = random_walk_model(process_noise=0.3, measurement_noise=2.0)
        self.assertEqual(model["F"], [[1.0]])
        self.assertEqual(model["Q"], [[0.3]])
        self.assertEqual(model["R"], [[2.0]])

    def test_make_model_dispatch_and_unknown(self):
        self.assertEqual(len(make_model("cv")["x0"]), 2)
        self.assertEqual(len(make_model("ca")["x0"]), 3)
        self.assertEqual(len(make_model("rw")["x0"]), 1)
        with self.assertRaises(ValueError):
            make_model("nope")

    def test_model_parameter_validation(self):
        with self.assertRaises(ValueError):
            constant_velocity_model(dt=0.0)
        with self.assertRaises(ValueError):
            constant_velocity_model(measurement_noise=0.0)
        with self.assertRaises(ValueError):
            random_walk_model(process_noise=-1.0)


class TestSyntheticData(unittest.TestCase):
    def test_cv_data_is_reproducible(self):
        a = generate_cv_data(n=20, seed=42)
        b = generate_cv_data(n=20, seed=42)
        self.assertEqual(a, b)

    def test_cv_data_differs_with_seed(self):
        a = generate_cv_data(n=20, seed=1)
        b = generate_cv_data(n=20, seed=2)
        self.assertNotEqual(a["measurement"], b["measurement"])

    def test_cv_data_noiseless_measurement_equals_truth(self):
        data = generate_cv_data(n=10, seed=42, measurement_std=0.0, accel_std=0.0)
        self.assertEqual(data["measurement"], data["true_position"])
        # Pure constant velocity from 0 at speed 1: positions 0..9.
        self.assertEqual(data["true_position"], [float(i) for i in range(10)])

    def test_cv_data_lengths_and_times(self):
        data = generate_cv_data(n=5, dt=0.5, seed=42)
        self.assertEqual(data["t"], [0.0, 0.5, 1.0, 1.5, 2.0])
        self.assertEqual(len(data["measurement"]), 5)

    def test_random_walk_data_noiseless(self):
        data = generate_random_walk_data(n=8, seed=42, step_std=0.0,
                                         measurement_std=0.0, initial_value=3.0)
        self.assertEqual(data["true_value"], [3.0] * 8)
        self.assertEqual(data["measurement"], [3.0] * 8)

    def test_pendulum_data_reproducible_and_bounded(self):
        a = generate_pendulum_data(n=50, seed=42)
        b = generate_pendulum_data(n=50, seed=42)
        self.assertEqual(a, b)
        self.assertTrue(all(abs(v) <= 0.6 for v in a["true_angle"]))

    def test_pendulum_dynamics_equilibrium_and_quarter_turn(self):
        f = pendulum_dynamics(dt=0.1)
        self.assertEqual(f([0.0, 0.0]), [0.0, 0.0])
        # angle=pi/2: omega' = -9.81*0.1 = -0.981, angle' = pi/2 - 0.0981
        angle_next, omega_next = f([math.pi / 2, 0.0])
        self.assertAlmostEqual(omega_next, -0.981, places=9)
        self.assertAlmostEqual(angle_next, math.pi / 2 - 0.0981, places=9)

    def test_data_generation_validation(self):
        with self.assertRaises(ValueError):
            generate_cv_data(n=0)
        with self.assertRaises(ValueError):
            generate_random_walk_data(n=-1)
        with self.assertRaises(ValueError):
            generate_pendulum_data(measurement_std=-0.1)


if __name__ == "__main__":
    unittest.main()
