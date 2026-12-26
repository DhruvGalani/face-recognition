# Face Recognition System

A web app and webcam tool that detects faces and recognizes registered people.
Anyone not registered is shown as `Unknown`.

**Live demo:** https://face-recognition-dhruv.streamlit.app/

## Features

- Register a person from uploaded photos or a camera snapshot
- Recognize several faces in one image, with a similarity score for each
- Adjustable match threshold
- Real-time webcam recognition (local, `live.py`)
- Evaluation script for false accepts, false rejects and wrong names

## How it works

1. InsightFace `buffalo_l` (pretrained) detects each face.
2. The same model pack turns each face into a 512-number embedding.
3. The embedding is compared with registered ones using cosine similarity.
4. If the best score is below the threshold, the face is `Unknown`.

## Tech stack

Python, InsightFace, ONNX Runtime, OpenCV, NumPy, Streamlit, pytest

## Run locally

    git clone <your-repo-url>
    cd face-recognition
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

The first run downloads the model (about 280 MB).

Webcam mode:

    python register.py NAME photo1.jpg photo2.jpg
    python live.py                 # press q to quit

Tests:

    pytest

## Evaluate

    eval_data/known/<person>/*.jpg   at least 4 photos each
    eval_data/unknown/*.jpg          people who are never registered

    python evaluate.py

## Project structure

    app.py            Streamlit web app
    live.py           real-time webcam recognition
    register.py       register faces for live.py
    evaluate.py       error rates at different thresholds
    facerec/engine.py detection, embeddings, matching
    tests/            pytest tests

## Privacy and limitations

- The web app keeps embeddings in memory for one session only.
- `live.py` stores embeddings in `data/faces.npz` on your computer.
- Embeddings are biometric data: register people only with their consent.
- No liveness detection, so a printed photo or phone screen can fool it.
  Do not use it for access control.
- The pretrained InsightFace models are for non-commercial research use only.


Author: Dhruv Galani, TU Chemnitz
