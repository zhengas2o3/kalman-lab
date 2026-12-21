"""Small dense-matrix helpers implemented with the standard library only.

Matrices are represented as ``list[list[float]]`` and vectors as
``list[float]``.  The functions here intentionally favour clarity and
explicit dimension checking over raw speed: they are meant for the small
state dimensions typical of Kalman filtering examples and prototypes.
"""

from __future__ import annotations

import copy
import math
from typing import List, Sequence

Matrix = List[List[float]]
Vector = List[float]


def _check_matrix(a: Sequence[Sequence[float]], name: str = "matrix") -> tuple[int, int]:
    if not a or not a[0]:
        raise ValueError(f"{name} must be a non-empty matrix")
    width = len(a[0])
    for row in a:
        if len(row) != width:
            raise ValueError(f"{name} must be rectangular")
    return len(a), width


def zeros(rows: int, cols: int) -> Matrix:
    """Return a ``rows`` x ``cols`` matrix of zeros."""
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    return [[0.0] * cols for _ in range(rows)]


def identity(n: int) -> Matrix:
    """Return the ``n`` x ``n`` identity matrix."""
    if n <= 0:
        raise ValueError("n must be positive")
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def diag(values: Sequence[float]) -> Matrix:
    """Return a diagonal matrix built from *values*."""
    if not values:
        raise ValueError("values must be non-empty")
    n = len(values)
    return [[float(values[i]) if i == j else 0.0 for j in range(n)] for i in range(n)]


def transpose(a: Sequence[Sequence[float]]) -> Matrix:
    """Return the transpose of matrix *a*."""
    rows, cols = _check_matrix(a)
    return [[float(a[i][j]) for i in range(rows)] for j in range(cols)]


def add(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """Return ``a + b`` for matrices of equal shape."""
    ra, ca = _check_matrix(a, "a")
    rb, cb = _check_matrix(b, "b")
    if (ra, ca) != (rb, cb):
        raise ValueError(f"shape mismatch: {(ra, ca)} vs {(rb, cb)}")
    return [[float(a[i][j]) + float(b[i][j]) for j in range(ca)] for i in range(ra)]


def subtract(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """Return ``a - b`` for matrices of equal shape."""
    ra, ca = _check_matrix(a, "a")
    rb, cb = _check_matrix(b, "b")
    if (ra, ca) != (rb, cb):
        raise ValueError(f"shape mismatch: {(ra, ca)} vs {(rb, cb)}")
    return [[float(a[i][j]) - float(b[i][j]) for j in range(ca)] for i in range(ra)]


def scale(a: Sequence[Sequence[float]], factor: float) -> Matrix:
    """Return matrix *a* multiplied by scalar *factor*."""
    rows, cols = _check_matrix(a)
    return [[float(a[i][j]) * factor for j in range(cols)] for i in range(rows)]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """Return the matrix product ``a @ b``."""
    ra, ca = _check_matrix(a, "a")
    rb, cb = _check_matrix(b, "b")
    if ca != rb:
        raise ValueError(f"shape mismatch: {(ra, ca)} @ {(rb, cb)}")
    result = zeros(ra, cb)
    for i in range(ra):
        for k in range(ca):
            aik = float(a[i][k])
            if aik == 0.0:
                continue
            for j in range(cb):
                result[i][j] += aik * float(b[k][j])
    return result


def matvec(a: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    """Return the matrix-vector product ``a @ v``."""
    rows, cols = _check_matrix(a)
    if len(v) != cols:
        raise ValueError(f"shape mismatch: {(rows, cols)} @ vector of length {len(v)}")
    return [sum(float(a[i][j]) * float(v[j]) for j in range(cols)) for i in range(rows)]


def vec_add(a: Sequence[float], b: Sequence[float]) -> Vector:
    """Return element-wise ``a + b`` for vectors of equal length."""
    if len(a) != len(b):
        raise ValueError("vector length mismatch")
    return [float(x) + float(y) for x, y in zip(a, b)]


def vec_subtract(a: Sequence[float], b: Sequence[float]) -> Vector:
    """Return element-wise ``a - b`` for vectors of equal length."""
    if len(a) != len(b):
        raise ValueError("vector length mismatch")
    return [float(x) - float(y) for x, y in zip(a, b)]


def inverse(a: Sequence[Sequence[float]]) -> Matrix:
    """Return the inverse of a square matrix via Gauss-Jordan elimination.

    Partial pivoting is used for numerical stability.  Raises
    :class:`ValueError` if the matrix is not square or is singular
    (within a small tolerance).
    """
    rows, cols = _check_matrix(a)
    if rows != cols:
        raise ValueError("only square matrices can be inverted")
    n = rows
    # Augment with the identity matrix.
    aug = [[float(a[i][j]) for j in range(n)] + identity(n)[i] for i in range(n)]

    for col in range(n):
        # Partial pivot: largest absolute value in this column at/below col.
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("matrix is singular")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        aug[col] = [value / pivot_value for value in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor != 0.0:
                aug[row] = [
                    value - factor * pivot_entry
                    for value, pivot_entry in zip(aug[row], aug[col])
                ]
    return [row[n:] for row in aug]


def symmetrize(a: Sequence[Sequence[float]]) -> Matrix:
    """Return ``(a + a.T) / 2``; useful to clean up covariance round-off."""
    rows, cols = _check_matrix(a)
    if rows != cols:
        raise ValueError("symmetrize requires a square matrix")
    return [
        [0.5 * (float(a[i][j]) + float(a[j][i])) for j in range(cols)]
        for i in range(rows)
    ]


def is_symmetric(a: Sequence[Sequence[float]], tol: float = 1e-9) -> bool:
    """Return True if *a* is square and symmetric within *tol*."""
    try:
        rows, cols = _check_matrix(a)
    except ValueError:
        return False
    if rows != cols:
        return False
    return all(
        abs(float(a[i][j]) - float(a[j][i])) <= tol
        for i in range(rows)
        for j in range(cols)
    )


def trace(a: Sequence[Sequence[float]]) -> float:
    """Return the trace (sum of diagonal entries) of a square matrix."""
    rows, cols = _check_matrix(a)
    if rows != cols:
        raise ValueError("trace requires a square matrix")
    return sum(float(a[i][i]) for i in range(rows))


def copy_matrix(a: Sequence[Sequence[float]]) -> Matrix:
    """Return a deep copy of matrix *a* as floats."""
    _check_matrix(a)
    return copy.deepcopy([[float(value) for value in row] for row in a])


def all_finite(a: Sequence[Sequence[float]]) -> bool:
    """Return True if every entry of *a* is finite."""
    return all(math.isfinite(float(value)) for row in a for value in row)
