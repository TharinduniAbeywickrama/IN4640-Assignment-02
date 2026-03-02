import cv2
import numpy as np
import os

# ---------------------------
# Robust ordering that fixes upside-down issue:
# Always returns TL, TR, BR, BL (CLOCKWISE)
# ---------------------------
def order_points_clockwise(pts):
    pts = np.array(pts, dtype=np.float32)

    # sort by y (top 2, bottom 2)
    pts = pts[np.argsort(pts[:, 1])]
    top = pts[:2]
    bottom = pts[2:]

    # sort left->right within top and bottom
    top = top[np.argsort(top[:, 0])]
    bottom = bottom[np.argsort(bottom[:, 0])]

    tl, tr = top[0], top[1]
    bl, br = bottom[0], bottom[1]

    # CLOCKWISE: TL, TR, BR, BL
    return np.array([tl, tr, br, bl], dtype=np.float32)

def polygon_area(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

# ---------------------------
# Click 4 points
# ---------------------------
points = []

def mouse_callback(event, x, y, flags, param):
    global points, img_display
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        print(f"Point {len(points)}: ({x}, {y})")
        cv2.circle(img_display, (x, y), 6, (0, 0, 255), -1)
        cv2.imshow("Turf (click 4 corners)", img_display)

        if len(points) == 4:
            print("\n4 points captured. Press any key to warp & overlay...")

# ---------------------------
# Paths
# ---------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TURF_PATH = os.path.join(DATA_DIR, "turf.jpg")
FLAG_PATH = os.path.join(DATA_DIR, "flag_of_Sri_Lanka.png")
OUT_PATH = os.path.join(OUTPUT_DIR, "final_image_with_flag.jpg")
DEBUG_QUAD_PATH = os.path.join(OUTPUT_DIR, "debug_selected_quad.jpg")

# ---------------------------
# Load images
# ---------------------------
turf = cv2.imread(TURF_PATH, cv2.IMREAD_COLOR)
if turf is None:
    raise FileNotFoundError(f"Could not read: {TURF_PATH}")

flag = cv2.imread(FLAG_PATH, cv2.IMREAD_UNCHANGED)
if flag is None:
    raise FileNotFoundError(f"Could not read: {FLAG_PATH}")

# Split alpha if PNG has transparency
if flag.ndim == 3 and flag.shape[2] == 4:
    flag_bgr = flag[:, :, :3]
    flag_alpha = flag[:, :, 3]
else:
    flag_bgr = flag
    flag_alpha = None

# ---------------------------
# Select points
# ---------------------------
img_display = turf.copy()
cv2.namedWindow("Turf (click 4 corners)")
cv2.setMouseCallback("Turf (click 4 corners)", mouse_callback)
cv2.imshow("Turf (click 4 corners)", img_display)
cv2.waitKey(0)
cv2.destroyAllWindows()

if len(points) != 4:
    raise ValueError("You must click exactly 4 points.")

# ---------------------------
# Order and validate quad
# ---------------------------
dst_pts = order_points_clockwise(points)

area = polygon_area(dst_pts)
print("\nOrdered points (TL, TR, BR, BL):")
print(dst_pts)
print(f"Quad area = {area:.2f}")

if area < 500:
    raise ValueError(
        "Selected quad area is too small (almost a line). "
        "Click 4 well-separated corners again."
    )

# Debug: draw quad outline
debug = turf.copy()
cv2.polylines(debug, [dst_pts.astype(np.int32)], isClosed=True, color=(0, 0, 255), thickness=3)
cv2.imwrite(DEBUG_QUAD_PATH, debug)
print(f"Saved quad debug image: {DEBUG_QUAD_PATH}")

# ---------------------------
# Homography: flag corners -> selected quad
# ---------------------------
h_f, w_f = flag_bgr.shape[:2]
src_pts = np.array([
    [0, 0],
    [w_f - 1, 0],
    [w_f - 1, h_f - 1],
    [0, h_f - 1]
], dtype=np.float32)

H = cv2.getPerspectiveTransform(src_pts, dst_pts)

# Warp flag into full turf canvas
warped_flag = cv2.warpPerspective(flag_bgr, H, (turf.shape[1], turf.shape[0]))

# Quad mask (255 inside quad)
quad_mask = np.zeros((turf.shape[0], turf.shape[1]), dtype=np.uint8)
cv2.fillConvexPoly(quad_mask, dst_pts.astype(np.int32), 255)

# If alpha exists, warp alpha and combine with quad mask
if flag_alpha is not None:
    warped_alpha = cv2.warpPerspective(flag_alpha, H, (turf.shape[1], turf.shape[0]))
    quad_mask = cv2.bitwise_and(quad_mask, warped_alpha)

# ---------------------------
# Blend using mask
# ---------------------------
inv = cv2.bitwise_not(quad_mask)
bg = cv2.bitwise_and(turf, turf, mask=inv)
fg = cv2.bitwise_and(warped_flag, warped_flag, mask=quad_mask)
final = cv2.add(bg, fg)

# ---------------------------
# Save and show
# ---------------------------
cv2.imwrite(OUT_PATH, final)
print(f"\nSaved final output: {OUT_PATH}")

cv2.imshow("Final Image", final)
cv2.waitKey(0)
cv2.destroyAllWindows()