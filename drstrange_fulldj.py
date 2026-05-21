import cv2
import mediapipe as mp
import numpy as np
import math
import threading
import librosa
import sounddevice as sd

# === CONFIG ===
AUDIO_FILE = "song.wav"
SAMPLE_RATE = 44100
BUFFER_DURATION = 0.5  # seconds

# === LOAD AUDIO ===
audio_data, sr = librosa.load(AUDIO_FILE, sr=SAMPLE_RATE, mono=False)
audio_len = audio_data.shape[1]

# === SHARED STATE ===
position_sample = 0
paused = False
hands_visible = False

current_pitch = 0
current_volume = 1.0
current_pan = 0.0  # -1.0 (left) to 1.0 (right)

lock = threading.Lock()

# === UTILITY ===
def distance(pt1, pt2):
    return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

def apply_pan(stereo_samples, pan):
    left_gain = np.clip(1.0 - pan, 0.0, 1.0)
    right_gain = np.clip(1.0 + pan, 0.0, 1.0)
    return np.array([
        stereo_samples[0] * left_gain,
        stereo_samples[1] * right_gain
    ])

# === AUDIO STREAM CALLBACK ===
def audio_callback(outdata, frames, time_info, status):
    global position_sample, audio_data

    if paused:
        outdata[:] = np.zeros((frames, 2), dtype=np.float32)
        return

    with lock:
        end_sample = position_sample + frames
        if end_sample >= audio_len:
            position_sample = 0
            end_sample = frames

        chunk = audio_data[:, position_sample:end_sample]

        if chunk.shape[1] < frames:
            pad = np.zeros((2, frames - chunk.shape[1]))
            chunk = np.concatenate([chunk, pad], axis=1)

        try:
            if current_pitch != 0:
                chunk = librosa.effects.pitch_shift(chunk, sr=sr, n_steps=current_pitch)
        except Exception:
            chunk = np.zeros((2, frames))

        chunk *= current_volume
        chunk = apply_pan(chunk, current_pan)

        out_chunk = chunk.T.astype(np.float32)
        outdata[:] = out_chunk
        position_sample += frames

# === START AUDIO STREAM ===
stream = sd.OutputStream(
    samplerate=sr,
    channels=2,
    dtype='float32',
    callback=audio_callback,
    blocksize=0
)
stream.start()

# === SETUP MEDIAPIPE ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7
)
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
    new_pitch = current_pitch
    new_volume = current_volume
    new_pan = current_pan
    hands_visible = False

    if result.multi_hand_landmarks:
        hands_visible = True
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

        if right_hand:
            vol_dist = distance(*right_hand)
            new_volume = np.clip(vol_dist / 200, 0.0, 1.0)
            vol_pos = tuple(np.mean(right_hand, axis=0).astype(int))
            cv2.putText(frame, f"Vol: {new_volume:.2f}", vol_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        if left_hand:
            pitch_dist = distance(*left_hand)
            new_pitch = np.clip((pitch_dist - 50) / 10, -5, 5)
            pitch_pos = tuple(np.mean(left_hand, axis=0).astype(int))
            cv2.putText(frame, f"Pitch: {new_pitch:.1f}", pitch_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        if right_hand and left_hand:
            y_left = left_hand[0][1]
            y_right = right_hand[0][1]
            delta_y = np.clip((y_right - y_left) / 200, -1.0, 1.0)
            new_pan = delta_y
            pan_pos = (50, 50)
            cv2.putText(frame, f"Pan: {new_pan:.2f}", pan_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 0, 255), 2)

            # === VISUALIZER: line between 2 hands ===
            center_right = np.mean(right_hand, axis=0).astype(int)
            center_left = np.mean(left_hand, axis=0).astype(int)

            line_thickness = int(1 + current_volume * 8)
            if current_pan < -0.3:
                color = (255, 0, 0)
            elif current_pan > 0.3:
                color = (0, 0, 255)
            else:
                color = (255, 255, 255)

            cv2.line(frame, tuple(center_left), tuple(center_right), color, line_thickness)

    with lock:
        current_pitch = new_pitch
        current_volume = new_volume
        current_pan = new_pan
        paused = not hands_visible

    cv2.imshow("Dr. Strange DJ (Stereo Pan Mode)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
stream.stop()
stream.close()