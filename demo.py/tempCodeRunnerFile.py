import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

# Capture image from webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

ret, frame = cap.read()
cap.release()

if not ret:
    print("Error: Could not read frame.")
    exit()

# Process the frame for pose landmarks
results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

if results.pose_landmarks:
    # Get image dimensions
    height, width, _ = frame.shape

    # Extract key landmarks (e.g., left and right shoulders and hips)
    left_shoulder = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
    right_shoulder = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    left_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
    right_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]

    # Map landmarks to pixel coordinates
    left_shoulder_x, left_shoulder_y = int(left_shoulder.x * width), int(left_shoulder.y * height)
    right_shoulder_x, right_shoulder_y = int(right_shoulder.x * width), int(right_shoulder.y * height)
    left_hip_x, left_hip_y = int(left_hip.x * width), int(left_hip.y * height)
    right_hip_x, right_hip_y = int(right_hip.x * width), int(right_hip.y * height)

    # Calculate the center point and size of the overlay
    center_x = (left_shoulder_x + right_shoulder_x) // 2
    top_y = min(left_shoulder_y, right_shoulder_y)
    bottom_y = max(left_hip_y, right_hip_y)
    overlay_height = bottom_y - top_y
    overlay_width = abs(right_shoulder_x - left_shoulder_x)

    # Load overlay image and check for alpha channel
    overlay_image = cv2.imread('dress_2.png', cv2.IMREAD_UNCHANGED)
    if overlay_image is None:
        print("Error: Overlay image not found.")
        exit()

    if overlay_image.shape[2] == 4:  # Check if overlay has an alpha channel
        overlay_rgb = overlay_image[:, :, :3]
        alpha_channel = overlay_image[:, :, 3] / 255.0

        # Resize the overlay image and alpha channel
        overlay_resized = cv2.resize(overlay_rgb, (overlay_width, overlay_height))
        alpha_resized = cv2.resize(alpha_channel, (overlay_width, overlay_height))

        # Determine position for the overlay
        x_offset = center_x - overlay_width // 2
        y_offset = top_y

        # Ensure overlay fits within the frame boundaries
        if y_offset + overlay_height > height:
            overlay_height = height - y_offset
        if x_offset + overlay_width > width:
            overlay_width = width - x_offset
        if x_offset < 0:
            x_offset = 0
        if y_offset < 0:
            y_offset = 0

        # Blend overlay with the base image
        for c in range(3):
            frame[y_offset:y_offset+overlay_height, x_offset:x_offset+overlay_width, c] = (
                alpha_resized * overlay_resized[:, :, c] +
                (1 - alpha_resized) * frame[y_offset:y_offset+overlay_height, x_offset:x_offset+overlay_width, c]
            )

        # Display the result
        cv2.imshow('Pose-Aligned Overlay', frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Error: Overlay image does not have an alpha channel.")
else:
    print("No landmarks detected.")
    cv2.imshow('Captured Image', frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
