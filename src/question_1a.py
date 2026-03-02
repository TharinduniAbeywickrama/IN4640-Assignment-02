import numpy as np
from numpy.linalg import lstsq
import os

# Confirm the file path for lines.csv
file_path = "data/lines.csv"

# Check if file exists
if os.path.exists(file_path):
    print(f"File found at: {os.path.abspath(file_path)}")
else:
    print(f"File NOT found at: {os.path.abspath(file_path)}")

# Load the dataset
D = np.genfromtxt(file_path, delimiter=",", skip_header=1)

# Extract the first set of data points (x1, y1)
X_first = D[:, 0]  # x1
Y_first = D[:, 3]  # y1

# Prepare the matrix for least squares fitting
A = np.vstack([X_first, np.ones(len(X_first))]).T  # x1 values and intercept term

# Perform the least squares fit (total least squares)
params, _, _, _ = lstsq(A, Y_first, rcond=None)

# Ensure the output folder exists, create it if it doesn't
output_folder = "output"
os.makedirs(output_folder, exist_ok=True)

# Write the result to a text file in the output folder
output_file_path = os.path.join(output_folder, "result_1a.txt")
with open(output_file_path, "w") as file:
    file.write(f"Total Least Squares Parameters (Line 1):\n")
    file.write(f"Slope = {params[0]}\n")
    file.write(f"Intercept = {params[1]}\n")

# Print the results to console as well
print(f"Total Least Squares Parameters (Line 1):")
print(f"Slope = {params[0]}")
print(f"Intercept = {params[1]}")