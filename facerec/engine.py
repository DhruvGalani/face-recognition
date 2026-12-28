"""Face detection, embeddings and the on-device face database."""
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np

DEFAULT_THRESHOLD = 0.40
DB_PATH = Path("data/faces.npz")
Face = namedtuple("Face", "box embedding kps")


class FaceEngine:
    """InsightFace: detects faces and returns one 512-d embedding per face."""

    def __init__(self, model="buffalo_l"):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(
            name=model,
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=(640, 640))

    def detect(self, image_bgr):
        """Return [Face, ...], largest face first."""
        faces = [Face(f.bbox.astype(int), f.normed_embedding, f.kps) for f in self.app.get(image_bgr)]
        return sorted(
            faces,
            key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]),
            reverse=True,
        )


class FaceDB:
    """Stores embeddings only, never photos."""

    def __init__(self, path=DB_PATH):
        self.path = Path(path) if path else None
        self.names = []
        self.vectors = np.empty((0, 512), dtype=np.float32)
        if self.path and self.path.exists():
            with np.load(self.path, allow_pickle=False) as f:
                self.names = f["names"].tolist()
                self.vectors = f["vectors"]

    def add(self, name, embedding):
        vector = np.asarray(embedding, dtype=np.float32)
        vector = vector / np.linalg.norm(vector)
        self.names.append(name)
        self.vectors = np.vstack([self.vectors, vector])
        self._save()

    def delete(self, name):
        keep = [i for i, n in enumerate(self.names) if n != name]
        self.names = [self.names[i] for i in keep]
        self.vectors = self.vectors[keep]
        self._save()

    def people(self):
        return {n: self.names.count(n) for n in sorted(set(self.names))}

    def best_match(self, embedding):
        """Closest stored person and cosine similarity, with no threshold."""
        if not self.names:
            return None, 0.0
        vector = np.asarray(embedding, dtype=np.float32)
        scores = self.vectors @ (vector / np.linalg.norm(vector))
        i = int(np.argmax(scores))
        return self.names[i], float(scores[i])

    def identify(self, embedding, threshold=DEFAULT_THRESHOLD):
        name, score = self.best_match(embedding)
        if name is None or score < threshold:
            return "Unknown", score
        return name, score

    def _save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, names=np.array(self.names, dtype=str), vectors=self.vectors)


def annotate(image_bgr, engine, db, threshold=DEFAULT_THRESHOLD,
             unknown_label="Unknown"):
    """Draw boxes and names. Returns (new_image, [(name, score), ...])."""
    out = image_bgr.copy()
    results = []
    for box, embedding, _ in engine.detect(image_bgr):
        name, score = db.identify(embedding, threshold)
        results.append((name, score))
        color = (0, 0, 255) if name == "Unknown" else (0, 180, 0)
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = unknown_label if name == "Unknown" else name
        cv2.putText(out, f"{label} {score:.2f}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out, results


def read_image(data: bytes):
    """Decode uploaded bytes to a BGR image, or None if it is not an image."""
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
