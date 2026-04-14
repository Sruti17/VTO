import cv2
import mediapipe as mp
import numpy as np
import math

# === Initialize Mediapipe Pose ===
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1)
mp_drawing = mp.solutions.drawing_utils

# === Load the T-shirt image with alpha channel ===
overlay = cv2.imread("dress_6.png", cv2.IMREAD_UNCHANGED)
if overlay is None:
    print("Error: Could not load t-shirt image.")
    exit()

# === Trim empty transparent space ===
def trim_transparent(image):
    alpha = image[:, :, 3]
    non_zero_coords = cv2.findNonZero(alpha)
    x, y, w, h = cv2.boundingRect(non_zero_coords)
    return image[y:y+h, x:x+w]

overlay = trim_transparent(overlay)

# === Capture image from webcam ===
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()

if not ret:
    print("Error: Could not capture image.")
    exit()

height, width, _ = frame.shape
results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

if not results.pose_landmarks:
    print("No pose detected.")
    exit()

# === Get key body points ===
lm = results.pose_landmarks.landmark
l_shoulder = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
r_shoulder = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
l_hip = lm[mp_pose.PoseLandmark.LEFT_HIP]
r_hip = lm[mp_pose.PoseLandmark.RIGHT_HIP]

# === Convert to pixel coords ===
l_sh_x, l_sh_y = int(l_shoulder.x * width), int(l_shoulder.y * height)
r_sh_x, r_sh_y = int(r_shoulder.x * width), int(r_shoulder.y * height)
l_hip_x, l_hip_y = int(l_hip.x * width), int(l_hip.y * height)
r_hip_x, r_hip_y = int(r_hip.x * width), int(r_hip.y * height)

# === Midpoints and angle (shoulder + hip vector) ===
shoulder_vec = np.array([r_sh_x - l_sh_x, r_sh_y - l_sh_y])
hip_vec = np.array([r_hip_x - l_hip_x, r_hip_y - l_hip_y])
avg_vec = (shoulder_vec + hip_vec) / 2
angle_deg = math.degrees(math.atan2(avg_vec[1], avg_vec[0]))

# Normalize angle
if angle_deg < -90:
    angle_deg += 180
elif angle_deg > 90:
    angle_deg -= 180

# Midpoint between shoulders
mid_sh_x = (l_sh_x + r_sh_x) // 2
mid_sh_y = (l_sh_y + r_sh_y) // 2
mid_hip_y = (l_hip_y + r_hip_y) // 2

# === Shirt size (slightly shorter and more upward) ===
shirt_width = int(1.82 * abs(r_sh_x - l_sh_x))  # better fit
shirt_height = int(1.24* abs(mid_hip_y - mid_sh_y))  # slightly shorter

# === Resize and rotate overlay ===
resized_overlay = cv2.resize(overlay, (shirt_width, shirt_height))
center = (shirt_width // 2, shirt_height // 2)
M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
rotated_overlay = cv2.warpAffine(resized_overlay, M, (shirt_width, shirt_height), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))

# === Extract RGB and alpha ===
overlay_rgb = rotated_overlay[:, :, :3]
overlay_alpha = rotated_overlay[:, :, 3] / 255.0

# === Slight brightness match ===
overlay_rgb = cv2.convertScaleAbs(overlay_rgb, alpha=1.05, beta=-10)

# === Overlay placement ===
x_offset = mid_sh_x - shirt_width // 2
# Move shirt slightly higher above shoulders to align perfectly and cover sleeves
y_offset = mid_sh_y - int(0.15 * shirt_height)

# Clamp position
x1 = max(x_offset, 0)
y1 = max(y_offset, 0)
x2 = min(x1 + overlay_rgb.shape[1], width)
y2 = min(y1 + overlay_rgb.shape[0], height)

# Adjust overlay if it goes out of bounds
overlay_rgb = overlay_rgb[0:(y2 - y1), 0:(x2 - x1)]
overlay_alpha = overlay_alpha[0:(y2 - y1), 0:(x2 - x1)]

# === Blend overlay ===
roi = frame[y1:y2, x1:x2]
for c in range(3):
    roi[:, :, c] = (overlay_alpha * overlay_rgb[:, :, c] + (1 - overlay_alpha) * roi[:, :, c])
frame[y1:y2, x1:x2] = roi

# === Draw landmarks (optional) ===
mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

# === Show result ===
cv2.imshow("Virtual Try-On - Improved Accuracy", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
