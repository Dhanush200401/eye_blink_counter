import numpy as np

class BlinkDetector:
    def __init__(self, blink_threshold=0.23, consecutive_frames=3):
        self.blink_threshold = blink_threshold
        self.consecutive_frames = consecutive_frames
        self.counter = 0
        self.total_blinks = 0

    def _euclidean_distance(self, p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))

    def eye_aspect_ratio(self, eye_landmarks):
        # eye_landmarks: list of 6 points [(x, y), ...]
        A = self._euclidean_distance(eye_landmarks[1], eye_landmarks[5])
        B = self._euclidean_distance(eye_landmarks[2], eye_landmarks[4])
        C = self._euclidean_distance(eye_landmarks[0], eye_landmarks[3])
        ear = (A + B) / (2.0 * C)
        return ear

    def process_eyes(self, left_eye, right_eye):
        left_ear = self.eye_aspect_ratio(left_eye)
        right_ear = self.eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0

        if ear < self.blink_threshold:
            self.counter += 1
        else:
            if self.counter >= self.consecutive_frames:
                self.total_blinks += 1
            self.counter = 0

        return self.total_blinks, ear
