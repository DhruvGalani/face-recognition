"""Real-time recognition from the webcam. Press q to quit."""
import argparse

import cv2

from facerec.engine import DEFAULT_THRESHOLD, FaceDB, FaceEngine, annotate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    engine, db = FaceEngine(), FaceDB()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out, _ = annotate(frame, engine, db, args.threshold)
            cv2.imshow("Face Recognition (q = quit)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
