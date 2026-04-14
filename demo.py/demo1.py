import cv2
import mediapipe as mp
import numpy as np
import math

# === Initialize Mediapipe Pose ===
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1, enable_segmentation=False)
mp_drawing = mp.solutions.drawing_utils

# === Load t-shirt images for all views ===
def load_and_trim(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Error loading {path}")
        exit()
    alpha = img[:, :, 3]
    coords = cv2.findNonZero(alpha)
    x, y, w, h = cv2.boundingRect(coords)
    return img[y:y+h, x:x+w]

shirts = {
    "front": load_and_trim("dress_6.png"),
    "side": load_and_trim("dress_side.png"),
    "back": load_and_trim("dress_back.png")
}

# === Start webcam feed ===
cap = cv2.VideoCapture(0)
with mp_pose.Pose(static_image_mode=False, model_complexity=1) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break
        height, width, _ = frame.shape
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            try:
                l_sh = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
                r_sh = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
                l_hip = lm[mp_pose.PoseLandmark.LEFT_HIP]
                r_hip = lm[mp_pose.PoseLandmark.RIGHT_HIP]

                # Shoulder Z-depth difference to estimate angle
                shoulder_z_diff = l_sh.z - r_sh.z
                view = "front"
                if abs(shoulder_z_diff) > 0.2:
                    view = "side"
                if l_sh.visibility < 0.5 and r_sh.visibility < 0.5:
                    view = "back"

                overlay = shirts[view]

                # Convert normalized to pixel coords
                l_sh_x, l_sh_y = int(l_sh.x * width), int(l_sh.y * height)
                r_sh_x, r_sh_y = int(r_sh.x * width), int(r_sh.y * height)
                l_hip_x, l_hip_y = int(l_hip.x * width), int(l_hip.y * height)
                r_hip_x, r_hip_y = int(r_hip.x * width), int(r_hip.y * height)

                # Compute positions
                mid_sh_x = (l_sh_x + r_sh_x) // 2
                mid_sh_y = (l_sh_y + r_sh_y) // 2
                mid_hip_y = (l_hip_y + r_hip_y) // 2

                shirt_width = int(1.82 * abs(r_sh_x - l_sh_x))
                shirt_height = int(1.24 * abs(mid_hip_y - mid_sh_y))

                resized_overlay = cv2.resize(overlay, (shirt_width, shirt_height))
                overlay_rgb = resized_overlay[:, :, :3]
                overlay_alpha = resized_overlay[:, :, 3] / 255.0

                x_offset = mid_sh_x - shirt_width // 2
                y_offset = mid_sh_y - int(0.15 * shirt_height)

                x1 = max(x_offset, 0)
                y1 = max(y_offset, 0)
                x2 = min(x1 + overlay_rgb.shape[1], width)
                y2 = min(y1 + overlay_rgb.shape[0], height)

                overlay_rgb = overlay_rgb[0:(y2 - y1), 0:(x2 - x1)]
                overlay_alpha = overlay_alpha[0:(y2 - y1), 0:(x2 - x1)]
                roi = frame[y1:y2, x1:x2]

                for c in range(3):
                    roi[:, :, c] = (overlay_alpha * overlay_rgb[:, :, c] + (1 - overlay_alpha) * roi[:, :, c])

                frame[y1:y2, x1:x2] = roi

                mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                cv2.putText(frame, f"View: {view}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            except Exception as e:
                print("Pose landmark error:", e)

        cv2.imshow("360 Virtual Try-On", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
