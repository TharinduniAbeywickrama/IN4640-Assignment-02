import numpy as np
import os

# Given parameters
focal_length = 8  # in mm
pixel_size_mm = 2.2 * 10**-3  # Pixel size in mm (2.2 μm converted to mm)
object_distance = 720  # in mm

# Image size of the earrings in pixels 
image_size_pixels = 100 

# Calculate the real size in mm using the pinhole camera model
real_size = (image_size_pixels * object_distance * pixel_size_mm) / focal_length

# Correct the output path to write to the result_2.txt in the output folder
output_folder = "../output"  
os.makedirs(output_folder, exist_ok=True)

output_file_path = os.path.join(output_folder, "result_2.txt")

# Open the file and write the result
try:
    with open(output_file_path, "w") as file:
        file.write(f"Real size of the earrings: {real_size} mm\n")
        print(f"Successfully written to {output_file_path}")
except Exception as e:
    print(f"Error writing to file: {e}")

# Print the result to console as well
print(f"Real size of the earrings: {real_size} mm")