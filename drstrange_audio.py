import cv2
import mediapipe as mp
import numpy as np
import math
import pygame

# Hàm tính khoảng cách giữa 2 điểm
def distance(pt1, pt2):
    return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

# Mediapipe khởi tạo
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Khởi động pygame và phát nhạc
pygame.mixer.init()
pygame.mixer.music.load("song.mp3")  # Đảm bảo file mp3 nằm cùng thư mục
pygame.mixer.music.play(-1)  # Lặp vô hạn

# Webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    right_hand = None
    left_hand = None

    if result.multi_hand_landmarks:
        for hand_landmarks, hand_info in zip(result.multi_hand_landmarks, result.multi_handedness):
            label = hand_info.classification[0].label
            lm = hand_landmarks.landmark

            index_finger = (int(lm[8].x * frame.shape[1]), int(lm[8].y * frame.shape[0]))
            thumb = (int(lm[4].x * frame.shape[1]), int(lm[4].y * frame.shape[0]))

            cv2.line(frame, index_finger, thumb, (0, 255, 0), 2)

            if label == "Right":
                right_hand = (index_finger, thumb)
            else:
                left_hand = (index_finger, thumb)

        # Volume (tay phải)
        if right_hand:
            vol_dist = distance(*right_hand)
            volume = np.clip(vol_dist / 200, 0.0, 1.0)
            vol_pos = tuple(np.mean(right_hand, axis=0).astype(int))
            cv2.putText(frame, f"Vol: {volume:.2f}", vol_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            pygame.mixer.music.set_volume(volume)

        # Pitch (tay trái)
        if left_hand:
            pitch_dist = distance(*left_hand)
            pitch = np.clip(pitch_dist / 100, 0.5, 2.0)
            pitch_pos = tuple(np.mean(left_hand, axis=0).astype(int))
            cv2.putText(frame, f"Pitch: {pitch:.2f}", pitch_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

        # Speed (khoảng cách 2 tay)
        if right_hand and left_hand:
            center_right = np.mean(right_hand, axis=0)
            center_left = np.mean(left_hand, axis=0)
            speed_dist = distance(center_right, center_left)
            playback_speed = np.clip(speed_dist / 300, 0.5, 2.0)
            speed_pos = tuple(((center_left + center_right) / 2).astype(int))
            cv2.putText(frame, f"Speed: {playback_speed:.2f}", speed_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.imshow("Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()
