"""Head pose from the 5 face keypoints, and the guided 5-step enrolment.

Keypoint order: eye, eye, nose tip, mouth corner, mouth corner.
"""
import numpy as np

STEPS = ["front", "left", "right", "up", "down"]

FRONT_MAX_YAW = 0.10
SIDE_MIN_YAW = 0.18
MIN_PITCH_CHANGE = 0.08
SAME_PERSON_MIN = 0.30


def head_pose(kps):
    """Return (yaw, pitch). Both are ratios, not degrees; head tilt is removed."""
    pts = np.asarray(kps, dtype=float)
    dx, dy = pts[1] - pts[0]
    angle = np.arctan2(dy, dx)
    c, s = np.cos(angle), np.sin(angle)
    pts = (pts - (pts[0] + pts[1]) / 2) @ np.array([[c, -s], [s, c]])
    eye_distance = np.hypot(dx, dy)
    mouth_y = (pts[3, 1] + pts[4, 1]) / 2
    return float(pts[2, 0] / eye_distance), float(pts[2, 1] / mouth_y)


class Enrollment:
    """Collects one sample per head position before anything is saved."""

    def __init__(self):
        self.embeddings = []
        self.front_pitch = None
        self.first_side = 0.0

    @property
    def step(self):
        """Current step name, or None when all steps are done."""
        done = len(self.embeddings)
        return STEPS[done] if done < len(STEPS) else None

    def add(self, kps, embedding):
        """Accept the sample if it fits the current step.

        Returns None on success, otherwise "pose" or "person".
        """
        step = self.step
        if step is None:
            return None
        yaw, pitch = head_pose(kps)
        if self.embeddings and float(np.dot(self.embeddings[0], embedding)) < SAME_PERSON_MIN:
            return "person"

        if step == "front":
            ok = abs(yaw) <= FRONT_MAX_YAW
        elif step == "left":
            # Cameras may or may not mirror, so the first side can be either one;
            # the next step must then be the opposite side.
            ok = abs(yaw) >= SIDE_MIN_YAW
        elif step == "right":
            ok = abs(yaw) >= SIDE_MIN_YAW and yaw * self.first_side < 0
        elif step == "up":
            ok = pitch <= self.front_pitch - MIN_PITCH_CHANGE
        else:
            ok = pitch >= self.front_pitch + MIN_PITCH_CHANGE
        if not ok:
            return "pose"

        if step == "front":
            self.front_pitch = pitch
        elif step == "left":
            self.first_side = yaw
        self.embeddings.append(np.asarray(embedding, dtype=np.float32))
        return None
