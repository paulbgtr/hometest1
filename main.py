import numpy as np
import pandas as pd

# Prompt for student code
student_code = input(
    "Enter your 6-digit student code, separated by spaces (e.g. '1 2 3 4 5 6'): "
)
vals = [int(x) for x in student_code.strip().split()]
a, b, c, d, e, f = vals

# Store results in a dictionary for easy DataFrame creation
results = {}

# 2. Matrix definitions
A = np.array([[3, 0], [-1, 2], [1, 1]])
B = np.array([[4, -1], [0, 2]])
C = np.array([[1, 4, 2], [3, 1, 5]])

# 2a
results["2a"] = A.T @ ((2 * C) - B @ A.T).T

# 2b
results["2b"] = B.T @ ((C @ C.T) - A.T @ A)

# 2c
results["2c"] = np.linalg.matrix_power(B, 3) - 3 * np.linalg.matrix_power(B, 2) + 3 * B

# 4. System of equations
coefficients = np.array([[1, 2, 2], [2, 3, 5], [3, 7, 4]])
solution_matrix = np.array([[3], [10], [3]])
sol4 = np.linalg.solve(coefficients, solution_matrix)
results["4_solution"] = sol4.flatten()
results["4_check"] = (coefficients @ sol4).flatten()

# 5. Student matrix and P
student_matrix = np.array([[a, b, c], [d, e, f]])
P = student_matrix.T @ student_matrix
results["5_P"] = P

# 6. Determinant and inverse
det_P = np.linalg.det(P)
results["6_det_P"] = det_P
if np.abs(det_P) < 1e-10:
    results["6_inverse_P"] = "Matrix is nearly singular, inversion is unstable!"
else:
    inverse_P = np.linalg.inv(P)
    results["6_inverse_P"] = inverse_P
    results["6_inv_check"] = P @ inverse_P

# 7. Solve PX = F
F = np.array([[a + 2 * d], [b + 2 * e], [c + 2 * f]])
try:
    sol7 = np.linalg.solve(P, F)
    results["7_solution"] = sol7.flatten()
    results["7_check"] = (P @ sol7).flatten()
except np.linalg.LinAlgError:
    results["7_solution"] = "No solution (singular matrix)"
    results["7_check"] = "N/A"

# 8. Least squares for MY = [1, 2]
Y, residuals, rank, s = np.linalg.lstsq(
    student_matrix, np.array([[1], [2]]), rcond=None
)
results["8_least_squares"] = Y.flatten()

# 9. Check if Y solves PX = F
if isinstance(results["7_solution"], str):
    results["9_Y_solves_PXF"] = "N/A"
else:
    is_solution = np.allclose(P @ Y, F)
    results["9_Y_solves_PXF"] = is_solution


def flatten_result(val):
    if isinstance(val, np.ndarray):
        return val.flatten().tolist()
    return val


df = pd.DataFrame({k: [flatten_result(v)] for k, v in results.items()})
df = df.T

# Export to Excel
df.to_excel("matrix_homework_results.xlsx", header=False)
print("Results exported to matrix_homework_results.xlsx")
