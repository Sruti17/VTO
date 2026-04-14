import cv2
import mediapipe as mp
import numpy as np
import math

# === Initialize Mediapipe Pose ===
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1, enable_segmentation=False)
mp_drawing = mp.solutions.drawing_utils

# === Load and trim the T-shirt overlay with alpha ===
overlay = cv2.imread("DS4.png", cv2.IMREAD_UNCHANGED)
if overlay is None:
    print("Error: Could not load t-shirt image.")
    exit()

def trim_transparent(image):
    alpha = image[:, :, 3]
    non_zero_coords = cv2.findNonZero(alpha)
    x, y, w, h = cv2.boundingRect(non_zero_coords)
    return image[y:y+h, x:x+w]

overlay = trim_transparent(overlay)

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
                l_shoulder = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
                r_shoulder = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
                l_hip = lm[mp_pose.PoseLandmark.LEFT_HIP]
                r_hip = lm[mp_pose.PoseLandmark.RIGHT_HIP]

                l_sh_x, l_sh_y = int(l_shoulder.x * width), int(l_shoulder.y * height)
                r_sh_x, r_sh_y = int(r_shoulder.x * width), int(r_shoulder.y * height)
                l_hip_x, l_hip_y = int(l_hip.x * width), int(l_hip.y * height)
                r_hip_x, r_hip_y = int(r_hip.x * width), int(r_hip.y * height)

                # Midpoints and angle
                shoulder_vec = np.array([r_sh_x - l_sh_x, r_sh_y - l_sh_y])
                hip_vec = np.array([r_hip_x - l_hip_x, r_hip_y - l_hip_y])
                avg_vec = (shoulder_vec + hip_vec) / 2
                angle_deg = math.degrees(math.atan2(avg_vec[1], avg_vec[0]))

                if angle_deg < -90:
                    angle_deg += 180
                elif angle_deg > 90:
                    angle_deg -= 180

                mid_sh_x = (l_sh_x + r_sh_x) // 2
                mid_sh_y = (l_sh_y + r_sh_y) // 2
                mid_hip_y = (l_hip_y + r_hip_y) // 2

                shirt_width = int(1.82 * abs(r_sh_x - l_sh_x))
                shirt_height = int(1.24 * abs(mid_hip_y - mid_sh_y))

                resized_overlay = cv2.resize(overlay, (shirt_width, shirt_height))
                center = (shirt_width // 2, shirt_height // 2)
                M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
                rotated_overlay = cv2.warpAffine(resized_overlay, M, (shirt_width, shirt_height),
                                                 flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))

                overlay_rgb = rotated_overlay[:, :, :3]
                overlay_alpha = rotated_overlay[:, :, 3] / 255.0
                overlay_rgb = cv2.convertScaleAbs(overlay_rgb, alpha=1.05, beta=-10)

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

                # Optional: draw landmarks
                mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            except Exception as e:
                print("Pose landmark error:", e)

        # === Display live feed ===
        cv2.imshow("Virtual Try-On (Live)", frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
