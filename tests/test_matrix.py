import unittest

from kalman_lab import matrix as mx


class TestMatrixBasics(unittest.TestCase):
    def assertMatrixAlmostEqual(self, a, b, places=9):
        self.assertEqual(len(a), len(b))
        for row_a, row_b in zip(a, b):
            self.assertEqual(len(row_a), len(row_b))
            for x, y in zip(row_a, row_b):
                self.assertAlmostEqual(x, y, places=places)

    def test_identity(self):
        self.assertEqual(mx.identity(3), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    def test_identity_rejects_zero(self):
        with self.assertRaises(ValueError):
            mx.identity(0)

    def test_zeros_and_diag(self):
        self.assertEqual(mx.zeros(2, 3), [[0.0] * 3, [0.0] * 3])
        self.assertEqual(mx.diag([2, 3]), [[2.0, 0.0], [0.0, 3.0]])

    def test_transpose(self):
        self.assertEqual(mx.transpose([[1, 2, 3], [4, 5, 6]]), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])

    def test_add_and_subtract(self):
        a = [[1, 2], [3, 4]]
        b = [[10, 20], [30, 40]]
        self.assertEqual(mx.add(a, b), [[11.0, 22.0], [33.0, 44.0]])
        self.assertEqual(mx.subtract(b, a), [[9.0, 18.0], [27.0, 36.0]])

    def test_add_shape_mismatch(self):
        with self.assertRaises(ValueError):
            mx.add([[1, 2]], [[1], [2]])

    def test_scale(self):
        self.assertEqual(mx.scale([[1, -2], [3, 4]], 0.5), [[0.5, -1.0], [1.5, 2.0]])

    def test_matmul_known_value(self):
        # [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]
        self.assertEqual(mx.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]),
                         [[19.0, 22.0], [43.0, 50.0]])

    def test_matmul_rectangular(self):
        self.assertEqual(mx.matmul([[1, 2, 3]], [[4], [5], [6]]), [[32.0]])

    def test_matmul_shape_mismatch(self):
        with self.assertRaises(ValueError):
            mx.matmul([[1, 2]], [[1, 2]])

    def test_matvec_known_value(self):
        self.assertEqual(mx.matvec([[1, 2], [3, 4]], [5, 6]), [17.0, 39.0])

    def test_matvec_length_mismatch(self):
        with self.assertRaises(ValueError):
            mx.matvec([[1, 2]], [1, 2, 3])

    def test_vec_add_subtract(self):
        self.assertEqual(mx.vec_add([1, 2], [3, 4]), [4.0, 6.0])
        self.assertEqual(mx.vec_subtract([3, 4], [1, 2]), [2.0, 2.0])
        with self.assertRaises(ValueError):
            mx.vec_add([1], [1, 2])


class TestMatrixInverse(unittest.TestCase):
    def assertMatrixAlmostEqual(self, a, b, places=9):
        self.assertEqual(len(a), len(b))
        for row_a, row_b in zip(a, b):
            for x, y in zip(row_a, row_b):
                self.assertAlmostEqual(x, y, places=places)

    def test_inverse_known_2x2(self):
        # inv([[2,1],[1,3]]) = 1/5 * [[3,-1],[-1,2]]
        self.assertMatrixAlmostEqual(
            mx.inverse([[2, 1], [1, 3]]), [[0.6, -0.2], [-0.2, 0.4]]
        )

    def test_inverse_identity(self):
        self.assertMatrixAlmostEqual(mx.inverse(mx.identity(4)), mx.identity(4))

    def test_inverse_diagonal(self):
        self.assertMatrixAlmostEqual(
            mx.inverse(mx.diag([2.0, 4.0, 5.0])), mx.diag([0.5, 0.25, 0.2])
        )

    def test_inverse_times_original_is_identity(self):
        a = [[3.0, 1.0, 2.0], [0.0, 2.0, 1.0], [1.0, 0.0, 4.0]]
        self.assertMatrixAlmostEqual(mx.matmul(a, mx.inverse(a)), mx.identity(3), places=8)

    def test_inverse_singular_raises(self):
        with self.assertRaises(ValueError):
            mx.inverse([[1, 2], [2, 4]])

    def test_inverse_non_square_raises(self):
        with self.assertRaises(ValueError):
            mx.inverse([[1, 2, 3], [4, 5, 6]])

    def test_inverse_requires_pivot_swap(self):
        # Zero on the diagonal forces a row swap; inv([[0,1],[1,0]]) is itself.
        self.assertMatrixAlmostEqual(mx.inverse([[0, 1], [1, 0]]), [[0.0, 1.0], [1.0, 0.0]])


class TestMatrixProperties(unittest.TestCase):
    def test_symmetrize(self):
        self.assertEqual(mx.symmetrize([[1, 3], [1, 2]]), [[1.0, 2.0], [2.0, 2.0]])

    def test_is_symmetric(self):
        self.assertTrue(mx.is_symmetric([[1, 2], [2, 3]]))
        self.assertFalse(mx.is_symmetric([[1, 2], [3, 4]]))
        self.assertFalse(mx.is_symmetric([[1, 2, 3], [4, 5, 6]]))

    def test_trace(self):
        self.assertEqual(mx.trace([[1, 9], [9, 4]]), 5.0)
        with self.assertRaises(ValueError):
            mx.trace([[1, 2, 3]])

    def test_ragged_matrix_rejected(self):
        with self.assertRaises(ValueError):
            mx.transpose([[1, 2], [3]])

    def test_all_finite(self):
        self.assertTrue(mx.all_finite([[1.0, 2.0]]))
        self.assertFalse(mx.all_finite([[float("inf")]]))


if __name__ == "__main__":
    unittest.main()
