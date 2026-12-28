# Face Recognition System

A web app and webcam tool that detects faces and recognizes registered people.
Anyone not registered is shown as `Unknown`.

[Deutsche Version](README.de.md)

**Live demo:** https://face-recognition-dhruv.streamlit.app/?lang=en

## Features

- Automatic camera registration, no button: front, left, right, up and down
- Head position is checked automatically from the face keypoints
- Interface in English and German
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

    git clone https://github.com/DhruvGalani/face-recognition
    cd face-recognition
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

The first run downloads the model (about 280 MB).

Webcam mode:

    python live.py --register NAME     # move your head as asked
    python live.py --lang de           # recognize, press q to quit

Tests:

    pytest

## Evaluate

    eval_data/known/<person>/*.jpg   at least 4 photos each
    eval_data/unknown/*.jpg          people who are never registered

    python evaluate.py

## Project structure

    app.py            Streamlit web app
    live.py           real-time webcam recognition
    evaluate.py       error rates at different thresholds
    facerec/engine.py detection, embeddings, matching
    facerec/autocam/  live camera in the browser
    facerec/camera.py connects the camera to Python
    facerec/pose.py   head position and guided registration
    facerec/i18n.py   English and German text
    tests/            pytest tests

## Privacy and limitations

- The web app keeps embeddings in memory for one session only.
- `live.py` stores embeddings in `data/faces.npz` on your computer.
- Embeddings are biometric data: register people only with their consent.
- No liveness detection, so a printed photo or phone screen can fool it.
  Do not use it for access control.
- The pretrained InsightFace models are for non-commercial research use only.
