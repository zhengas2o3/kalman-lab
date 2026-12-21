import unittest

from kalman_lab import KalmanFilter, generate_cv_data, make_model, rmse, rts_smoother
from kalman_lab import matrix as mx
from kalman_lab.metrics import mae, max_abs_error


def scalar_filter():
    return KalmanFilter(
        x0=[0.0], p0=[[1.0]], f=[[1.0]], h=[[1.0]], q=[[0.0]], r=[[1.0]]
    )


class TestScalarKalman(unittest.TestCase):
    def test_predict_keeps_state_and_covariance_without_process_noise(self):
        kf = scalar_filter()
        kf.predict()
        self.assertEqual(kf.x, [0.0])
        self.assertEqual(kf.p, [[1.0]])

    def test_first_update_closed_form(self):
        # K = P/(P+R) = 1/2, x = 0 + 0.5*(2-0) = 1, P = (1-K)P = 0.5
        kf = scalar_filter()
        kf.update([2.0])
        self.assertAlmostEqual(kf.x[0], 1.0)
        self.assertAlmostEqual(kf.p[0][0], 0.5)

    def test_second_update_closed_form(self):
        # K = 0.5/1.5 = 1/3, x = 1 + (1/3)(2-1) = 4/3, P = (2/3)*0.5 = 1/3
        kf = scalar_filter()
        kf.update([2.0])
        kf.update([2.0])
        self.assertAlmostEqual(kf.x[0], 4.0 / 3.0)
        self.assertAlmostEqual(kf.p[0][0], 1.0 / 3.0)

    def test_predict_adds_process_noise(self):
        kf = KalmanFilter([0.0], [[1.0]], [[1.0]], [[1.0]], [[0.25]], [[1.0]])
        kf.predict()
        self.assertAlmostEqual(kf.p[0][0], 1.25)

    def test_predict_scales_covariance_by_f(self):
        # F=2: P <- 4*P + Q = 4*3 + 0 = 12, x <- 2*1.5 = 3
        kf = KalmanFilter([1.5], [[3.0]], [[2.0]], [[1.0]], [[0.0]], [[1.0]])
        kf.predict()
        self.assertAlmostEqual(kf.x[0], 3.0)
        self.assertAlmostEqual(kf.p[0][0], 12.0)

    def test_very_noisy_measurement_barely_moves_estimate(self):
        kf = KalmanFilter([0.0], [[1.0]], [[1.0]], [[1.0]], [[0.0]], [[1e9]])
        kf.update([100.0])
        self.assertLess(abs(kf.x[0]), 1e-6)

    def test_very_precise_measurement_dominates(self):
        kf = KalmanFilter([0.0], [[1.0]], [[1.0]], [[1.0]], [[0.0]], [[1e-9]])
        kf.update([5.0])
        self.assertAlmostEqual(kf.x[0], 5.0, places=6)


class TestKalmanFilterGeneral(unittest.TestCase):
    def test_control_input(self):
        kf = KalmanFilter(
            [0.0, 0.0], mx.identity(2), mx.identity(2), [[1.0, 0.0]],
            mx.zeros(2, 2), [[1.0]], b=[[1.0], [0.5]],
        )
        kf.predict(u=[2.0])
        self.assertEqual(kf.x, [2.0, 1.0])

    def test_control_without_b_raises(self):
        kf = scalar_filter()
        with self.assertRaises(ValueError):
            kf.predict(u=[1.0])

    def test_dimension_validation(self):
        with self.assertRaises(ValueError):
            KalmanFilter([0.0, 0.0], [[1.0]], mx.identity(2), [[1.0, 0.0]],
                         mx.zeros(2, 2), [[1.0]])
        with self.assertRaises(ValueError):
            KalmanFilter([0.0], [[1.0]], [[1.0]], [[1.0, 0.0]], [[0.0]], [[1.0]])

    def test_update_dimension_validation(self):
        kf = scalar_filter()
        with self.assertRaises(ValueError):
            kf.update([1.0, 2.0])

    def test_state_property_returns_copy(self):
        kf = scalar_filter()
        snapshot = kf.x
        snapshot[0] = 99.0
        self.assertEqual(kf.x, [0.0])

    def test_run_records_history(self):
        model = make_model("cv", measurement_noise=4.0)
        kf = KalmanFilter(model["x0"], model["P0"], model["F"], model["H"],
                          model["Q"], model["R"])
        result = kf.run([[0.1], [1.2], [1.9], [3.1]])
        self.assertEqual(len(result.filtered_states), 4)
        self.assertEqual(len(result.predicted_states), 4)
        self.assertEqual(len(result.innovations), 4)
        # First prediction is the prior itself.
        self.assertEqual(result.predicted_states[0], [0.0, 0.0])

    def test_covariance_stays_symmetric_with_positive_diagonal(self):
        data = generate_cv_data(n=40, seed=7)
        model = make_model("cv", measurement_noise=4.0)
        kf = KalmanFilter(model["x0"], model["P0"], model["F"], model["H"],
                          model["Q"], model["R"])
        result = kf.run([[z] for z in data["measurement"]])
        for cov in result.filtered_covariances:
            self.assertTrue(mx.is_symmetric(cov, tol=1e-9))
            self.assertGreater(cov[0][0], 0.0)
            self.assertGreater(cov[1][1], 0.0)

    def test_filtered_rmse_beats_raw_on_seeded_demo(self):
        data = generate_cv_data(n=60, seed=42, measurement_std=2.0)
        model = make_model("cv", measurement_noise=4.0)
        kf = KalmanFilter(model["x0"], model["P0"], model["F"], model["H"],
                          model["Q"], model["R"])
        result = kf.run([[z] for z in data["measurement"]])
        filtered = [s[0] for s in result.filtered_states]
        self.assertLess(rmse(filtered, data["true_position"]),
                        rmse(data["measurement"], data["true_position"]))

    def test_velocity_is_recovered(self):
        # Noiseless constant-velocity measurements: velocity should converge to 1.
        model = make_model("cv", process_noise=0.0, measurement_noise=0.01)
        kf = KalmanFilter(model["x0"], model["P0"], model["F"], model["H"],
                          model["Q"], model["R"])
        result = kf.run([[float(i)] for i in range(20)])
        self.assertAlmostEqual(result.filtered_states[-1][0], 19.0, places=2)
        self.assertAlmostEqual(result.filtered_states[-1][1], 1.0, places=2)


class TestRtsSmoother(unittest.TestCase):
    def _demo_result(self):
        data = generate_cv_data(n=60, seed=42, measurement_std=2.0)
        model = make_model("cv", measurement_noise=4.0)
        kf = KalmanFilter(model["x0"], model["P0"], model["F"], model["H"],
                          model["Q"], model["R"])
        return data, model, kf.run([[z] for z in data["measurement"]])

    def test_smoother_endpoint_equals_filter_endpoint(self):
        _, model, result = self._demo_result()
        smoothed, smoothed_cov = rts_smoother(result, model["F"])
        self.assertEqual(smoothed[-1], result.filtered_states[-1])
        self.assertEqual(smoothed_cov[-1], result.filtered_covariances[-1])

    def test_smoothed_rmse_beats_filtered_on_seeded_demo(self):
        data, model, result = self._demo_result()
        smoothed, _ = rts_smoother(result, model["F"])
        filtered_rmse = rmse([s[0] for s in result.filtered_states],
                             data["true_position"])
        smoothed_rmse = rmse([s[0] for s in smoothed], data["true_position"])
        self.assertLess(smoothed_rmse, filtered_rmse)

    def test_smoother_reduces_interior_covariance_trace(self):
        _, model, result = self._demo_result()
        _, smoothed_cov = rts_smoother(result, model["F"])
        self.assertLessEqual(mx.trace(smoothed_cov[10]),
                             mx.trace(result.filtered_covariances[10]) + 1e-9)

    def test_smoother_empty_input(self):
        from kalman_lab import FilterResult

        states, covs = rts_smoother(FilterResult(), [[1.0]])
        self.assertEqual(states, [])
        self.assertEqual(covs, [])

    def test_smoother_single_measurement(self):
        kf = scalar_filter()
        result = kf.run([[2.0]])
        smoothed, _ = rts_smoother(result, [[1.0]])
        self.assertEqual(smoothed, result.filtered_states)


class TestMetrics(unittest.TestCase):
    def test_rmse_known_value(self):
        # errors 0 and -2 -> sqrt((0+4)/2) = sqrt(2)
        self.assertAlmostEqual(rmse([1.0, 2.0], [1.0, 4.0]), 2 ** 0.5)

    def test_rmse_perfect_is_zero(self):
        self.assertEqual(rmse([1.0, 2.0], [1.0, 2.0]), 0.0)

    def test_mae_and_max_abs_error(self):
        self.assertAlmostEqual(mae([1.0, 2.0], [1.0, 4.0]), 1.0)
        self.assertAlmostEqual(max_abs_error([1.0, 2.0], [1.0, 4.0]), 2.0)

    def test_metrics_reject_mismatched_or_empty(self):
        with self.assertRaises(ValueError):
            rmse([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            rmse([], [])


if __name__ == "__main__":
    unittest.main()
