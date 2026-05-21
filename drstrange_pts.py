import cv2
import mediapipe as mp
import numpy as np
import math

# === CONFIG ===
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
MAX_IMG_HEIGHT = WINDOW_HEIGHT // 2

# === Load image ===
original_img = cv2.imread("image.jpg")
if original_img is None:
    raise Exception("Image not found. Make sure 'image.jpg' exists in the same folder.")

# Resize original image to fit bottom area while maintaining aspect ratio
h, w = original_img.shape[:2]
scale = min(WINDOW_WIDTH / w, MAX_IMG_HEIGHT / h)
resized_w = int(w * scale)
resized_h = int(h * scale)
original_img = cv2.resize(original_img, (resized_w, resized_h))
blurred_bg = cv2.GaussianBlur(original_img, (51, 51), 0)

# === Setup MediaPipe ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7)
cap = cv2.VideoCapture(0)

# === Control Parameters ===
zoom = 1.0
saturation = 1.0
angle = 0.0
pan_offset = np.array([0.0, 0.0])


def distance(pt1, pt2):
    return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

def adjust_saturation(img, sat_scale):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[...,1] *= sat_scale
    hsv[...,1] = np.clip(hsv[...,1], 0, 255)
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def rotate_scale_translate(img, angle_deg, scale, offset):
    center = (img.shape[1] // 2, img.shape[0] // 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    M[0,2] += offset[0]
    M[1,2] += offset[1]
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    # Resize webcam while maintaining aspect ratio
    h, w = frame.shape[:2]
    scale = min(WINDOW_WIDTH / w, MAX_IMG_HEIGHT / h)
    cam_w = int(w * scale)
    cam_h = int(h * scale)
    frame_resized = cv2.resize(frame, (cam_w, cam_h))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    right_hand = None
    left_hand = None
    center_left = None
    center_right = None

    if result.multi_hand_landmarks:
        for hand_landmarks, hand_info in zip(result.multi_hand_landmarks, result.multi_handedness):
            label = hand_info.classification[0].label
            lm = hand_landmarks.landmark

            index_finger = (int(lm[8].x * frame.shape[1]), int(lm[8].y * frame.shape[0]))
            thumb = (int(lm[4].x * frame.shape[1]), int(lm[4].y * frame.shape[0]))

            if label == "Right":
                right_hand = (index_finger, thumb)
            else:
                left_hand = (index_finger, thumb)

        if right_hand:
            zoom_dist = distance(*right_hand)
            zoom = max(1.0, zoom_dist / 80)

        if left_hand:
            sat_dist = distance(*left_hand)
            saturation = np.clip(sat_dist / 100, 0.2, 2.5)

        if right_hand and left_hand:
            w, h = frame.shape[1], frame.shape[0]
            center_right = np.array([int(result.multi_hand_landmarks[0].landmark[0].x * w), int(result.multi_hand_landmarks[0].landmark[0].y * h)])
            center_left = np.array([int(result.multi_hand_landmarks[1].landmark[0].x * w), int(result.multi_hand_landmarks[1].landmark[0].y * h)])
            dy = center_right[1] - center_left[1]
            dx = center_right[0] - center_left[0]
            raw_angle = math.degrees(math.atan2(dy, dx))
            angle = 0.8 * angle + 0.2 * raw_angle  # Smooth sudden angle changes

            hands_center = (center_left + center_right) / 2
            offset_x = (hands_center[0] - frame.shape[1] / 2) * zoom
            offset_y = (hands_center[1] - frame.shape[0] / 2) * zoom
            pan_offset = 0.8 * pan_offset + 0.2 * np.array([offset_x, offset_y])  # Smooth pan movement

            # Overlay gesture values
            cv2.line(frame_resized, tuple(center_left.astype(int)), tuple(center_right.astype(int)), (0,255,255), 2)
            cv2.putText(frame_resized, f"Zoom: {zoom:.2f}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(frame_resized, f"Saturation: {saturation:.2f}", (20,80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
            cv2.putText(frame_resized, f"Angle: {angle:.1f}", (20,120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    # === Process image ===
    edited_img = adjust_saturation(original_img, saturation)
    transformed = rotate_scale_translate(edited_img, angle, zoom, pan_offset)

    # Pad image to center if not full width
    pad_x = (WINDOW_WIDTH - transformed.shape[1]) // 2
    transformed_padded = cv2.copyMakeBorder(transformed, 0, 0, pad_x, WINDOW_WIDTH - transformed.shape[1] - pad_x, cv2.BORDER_CONSTANT, value=(30,30,30))

    # Pad webcam if smaller than window
    pad_x_cam = (WINDOW_WIDTH - frame_resized.shape[1]) // 2
    frame_padded = cv2.copyMakeBorder(frame_resized, 0, 0, pad_x_cam, WINDOW_WIDTH - frame_resized.shape[1] - pad_x_cam, cv2.BORDER_CONSTANT, value=(0,0,0))

    # Combine top and bottom
    full_frame = np.vstack((frame_padded, transformed_padded))

    cv2.imshow("Gesture Image Control - Split View", full_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
