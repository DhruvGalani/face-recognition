# Face Recognition System

Detects faces and recognizes registered people, using pretrained InsightFace
`buffalo_l` models (detection + 512-d embeddings). Matching is cosine similarity
with a threshold, so unregistered faces are shown as `Unknown`.

## Run

    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py           # web app
    python live.py                 # real-time webcam
    pytest                         # tests

The first run downloads the model (about 280 MB). Python 3.13 was used for testing.

## Evaluate

    eval_data/known/<person>/*.jpg   at least 4 photos each
    eval_data/unknown/*.jpg          people who are never registered

    python evaluate.py

Choose the threshold on one set of photos and report the final numbers on a
second set, otherwise the results look better than they are.

## Results

Fill in after running on your own data.

## Privacy and limits

- Only embeddings are stored, locally in `data/faces.npz`. They are still
  biometric data: register people only with consent and delete on request.
- No liveness detection: a printed photo or a phone screen can fool it.
  Do not use it for access control.
- The pretrained InsightFace models are for non-commercial research use only.


**Author:** Dhruv Galani, TU Chemnitz
