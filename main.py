import numpy as np

student_code = input(
    "Enter your 6-digit student code, separated by spaces (e.g. '1 2 3 4 5 6'): "
)
vals = [int(x) for x in student_code.strip().split()]

a, b, c, d, e, f = vals

# 2.
A = np.array([[3, 0], [-1, 2], [1, 1]])
B = np.array([[4, -1], [0, 2]])
C = np.array([[1, 4, 2], [3, 1, 5]])

## a
result = A.T @ ((2 * C) - B @ A.T).T

print("1.a:\n", result)

## b
result = B.T @ ((C @ C.T) - A.T @ A)

print("1.b:\n", result)

## c
result = np.linalg.matrix_power(B, 3) - 3 * np.linalg.matrix_power(B, 2) + 3 * B

print("1.c:\n", result)

## 4.
coefficients = np.array([[1, 2, 2], [2, 3, 5], [3, 7, 4]])
solution_matrix = np.array([[3], [10], [3]])

result = np.linalg.solve(coefficients, solution_matrix)
check = coefficients @ result

print("4, result:\n", result)
print("4, check:\n", check)

## 5.
student_matrix = np.array([[a, b, c], [d, e, f]])
P = student_matrix.T @ student_matrix

print("5, P:\n", P)

## 6.

det_P = np.linalg.det(P)

if np.abs(det_P) < 1e-10:
    print("Matrix is nearly singular, inversion is unstable!")
else:
    print("6, det(P):\n", det_P)
    inverse_P = np.linalg.inv(P)

    print("6, inv(P):\n", inverse_P)
    print("6, inv, check:\n", P @ inverse_P)

## 7.
coefficients = P
F = np.array([[a + 2 * d], [b + e * e], [c + 2 * f]])

result = np.linalg.solve(coefficients, F)
check = coefficients @ result

print("7, result:\n", result)
print("7, check:\n", check)

## 8.
Y, residuals, rank, s = np.linalg.lstsq(
    student_matrix, np.array([[1], [2]]), rcond=None
)
print("8, result (one solution):\n", Y)

## 9.
is_solution = np.allclose(P @ Y, F)

if is_solution:
    print("9, solution is valid!")
else:
    print("9, solution is invalid!")
