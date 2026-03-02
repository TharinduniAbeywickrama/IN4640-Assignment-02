import numpy as np
from sklearn.linear_model import RANSACRegressor
import matplotlib.pyplot as plt
import os

# Load the dataset
file_path = "data/lines.csv"
D = np.genfromtxt(file_path, delimiter=",", skip_header=1)

# Extract all the coordinates for the points
X_all = D[:, :3]  # x1, x2, x3
Y_all = D[:, 3:]  # y1, y2, y3

# Initialize RANSAC regressor
ransac = RANSACRegressor()

# Fit the first line (x1, y1)
ransac.fit(X_all[:, 0].reshape(-1, 1), Y_all[:, 0])
line1_params = ransac.estimator_.coef_, ransac.estimator_.intercept_

# Mask the inliers (consensus set) for the second fit
inliers1 = ransac.inlier_mask_
X_all2 = X_all[inliers1]  # Use inliers for second fit
Y_all2 = Y_all[inliers1]

# Fit the second line (x2, y2) using only inliers from the first fit
ransac.fit(X_all2[:, 0].reshape(-1, 1), Y_all2[:, 1])
line2_params = ransac.estimator_.coef_, ransac.estimator_.intercept_

# Mask the inliers (consensus set) for the third fit
inliers2 = ransac.inlier_mask_
X_all3 = X_all[inliers2]  # Use inliers for third fit
Y_all3 = Y_all[inliers2]

# Fit the third line (x3, y3) using only inliers from the second fit
ransac.fit(X_all3[:, 0].reshape(-1, 1), Y_all3[:, 2])
line3_params = ransac.estimator_.coef_, ransac.estimator_.intercept_

# Ensure the output folder exists, create it if it doesn't
output_folder = "output"
os.makedirs(output_folder, exist_ok=True)
os.makedirs(os.path.join(output_folder, "plots"), exist_ok=True)

# Write the results to a text file
output_file_path = os.path.join(output_folder, "result_1b.txt")
with open(output_file_path, "w") as file:
    file.write(f"RANSAC Line Parameters:\n")
    file.write(f"Line 1: Slope = {line1_params[0]}, Intercept = {line1_params[1]}\n")
    file.write(f"Line 2: Slope = {line2_params[0]}, Intercept = {line2_params[1]}\n")
    file.write(f"Line 3: Slope = {line3_params[0]}, Intercept = {line3_params[1]}\n")

# Plot the fitted lines
plt.scatter(X_all[:, 0], Y_all[:, 0], color="black", label="Data Points")
plt.plot(X_all[:, 0], ransac.predict(X_all[:, 0].reshape(-1, 1)), color="red", label="Line 1")
plt.plot(X_all2[:, 0], ransac.predict(X_all2[:, 0].reshape(-1, 1)), color="green", label="Line 2")
plt.plot(X_all3[:, 0], ransac.predict(X_all3[:, 0].reshape(-1, 1)), color="blue", label="Line 3")
plt.legend()
plt.xlabel("X")
plt.ylabel("Y")
plt.title("RANSAC Line Fitting")

# Save the plot
plot_file_path = os.path.join(output_folder, "plots", "fitted_lines.png")
plt.savefig(plot_file_path)
plt.show()

# Print the results to console as well
print(f"Line 1 parameters: {line1_params}")
print(f"Line 2 parameters: {line2_params}")
print(f"Line 3 parameters: {line3_params}")