"""Real-time webcam recognition. Press q to quit.

    python live.py --register NAME --lang de   # move your head as asked
    python live.py                             # recognize
"""
import argparse

import cv2

from facerec.engine import DEFAULT_THRESHOLD, FaceDB, FaceEngine, annotate
from facerec.i18n import TEXT
from facerec.pose import Enrollment


def ascii_text(text):
    """OpenCV's built-in font cannot draw umlauts."""
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        text = text.replace(a, b)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", metavar="NAME")
    parser.add_argument("--lang", choices=["en", "de"], default="en")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    t = TEXT[args.lang]

    engine, db = FaceEngine(), FaceDB()
    enrollment = Enrollment() if args.register else None
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if enrollment:
                faces = engine.detect(frame)
                if len(faces) == 1:
                    enrollment.add(faces[0].kps, faces[0].embedding)
                if enrollment.step is None:
                    for embedding in enrollment.embeddings:
                        db.add(args.register, embedding)
                    print(t["saved"].format(name=args.register))
                    break
                out = frame.copy()
                cv2.putText(out, ascii_text(t[enrollment.step]), (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                out, _ = annotate(frame, engine, db, args.threshold, t["unknown"])
            cv2.imshow("Face Recognition (q)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
