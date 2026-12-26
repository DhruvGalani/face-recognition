"""Measure false accepts, false rejects and wrong names at several thresholds.

eval_data/known/<person>/*.jpg   first --enroll photos are registered, the rest tested
eval_data/unknown/*.jpg          people who are never registered
"""
import argparse
from pathlib import Path

import numpy as np

from facerec.engine import FaceDB, FaceEngine, read_image

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def images_in(folder):
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)


def embed(engine, path):
    image = read_image(path.read_bytes())
    faces = engine.detect(image) if image is not None else []
    return faces[0][1] if faces else None


def rates(known, unknown, threshold):
    """known: [(true_name, best_name, score)], unknown: [score]."""
    false_reject = sum(score < threshold for _, _, score in known)
    wrong_name = sum(score >= threshold and best != true for true, best, score in known)
    false_accept = sum(score >= threshold for score in unknown)
    return (false_accept / len(unknown), false_reject / len(known), wrong_name / len(known))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("eval_data"))
    parser.add_argument("--enroll", type=int, default=3)
    args = parser.parse_args()

    engine, db = FaceEngine(), FaceDB(path=None)
    tests, missed, people = [], 0, 0

    known_dir = args.data / "known"
    for person in sorted(p for p in known_dir.glob("*") if p.is_dir()):
        files = images_in(person)
        if len(files) <= args.enroll:
            print(f"Skipping {person.name}: needs more than {args.enroll} photos")
            continue
        enrolled = [e for e in (embed(engine, f) for f in files[:args.enroll]) if e is not None]
        if not enrolled:
            print(f"Skipping {person.name}: no face in the enrolment photos")
            continue
        people += 1
        for vector in enrolled:
            db.add(person.name, vector)
        tests += [(person.name, f) for f in files[args.enroll:]]

    known = []
    for name, path in tests:
        vector = embed(engine, path)
        if vector is None:
            missed += 1
            continue
        known.append((name, *db.best_match(vector)))

    unknown = []
    for path in images_in(args.data / "unknown"):
        vector = embed(engine, path)
        if vector is None:
            missed += 1
            continue
        unknown.append(db.best_match(vector)[1])

    if not known or not unknown:
        raise SystemExit("Need test photos in both eval_data/known and eval_data/unknown.")

    print(f"\nRegistered people: {people} | known tests: {len(known)} | "
          f"unknown tests: {len(unknown)} | no face found: {missed}\n")
    print("threshold  false_accept  false_reject  wrong_name")
    for threshold in np.arange(0.20, 0.61, 0.05):
        fa, fr, wn = rates(known, unknown, threshold)
        print(f"{threshold:9.2f}  {fa:11.1%}  {fr:11.1%}  {wn:9.1%}")


if __name__ == "__main__":
    main()
