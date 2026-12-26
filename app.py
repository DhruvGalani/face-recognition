"""Streamlit app: register, recognize and delete faces."""
import streamlit as st

from facerec.engine import DEFAULT_THRESHOLD, FaceDB, FaceEngine, annotate, read_image

st.set_page_config(page_title="Face Recognition System")


@st.cache_resource(show_spinner="Loading model (first run downloads it)...")
def load_engine():
    return FaceEngine()


def pick_images(key):
    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True, key=f"{key}_src")
    if source == "Camera":
        shot = st.camera_input("Take a photo", key=f"{key}_cam")
        return [shot] if shot else []
    return st.file_uploader("Photos", type=["jpg", "jpeg", "png"],
                            accept_multiple_files=True, key=f"{key}_up")


engine = load_engine()
db = FaceDB()

st.title("Face Recognition System")
threshold = st.sidebar.slider("Match threshold", 0.20, 0.70, DEFAULT_THRESHOLD, 0.01,
                              help="Higher = fewer false accepts, more false rejects")
register, recognize, manage = st.tabs(["Register", "Recognize", "Manage"])

with register:
    name = st.text_input("Name (English letters)").strip()
    consent = st.checkbox("This person agreed to have their face data stored on this computer")
    files = pick_images("reg")
    if st.button("Register", disabled=not (name and consent and files)):
        if name.lower() == "unknown" or not name.isascii():
            st.error("Choose another name, using English letters.")
        else:
            added = 0
            for f in files:
                image = read_image(f.getvalue())
                faces = engine.detect(image) if image is not None else []
                if len(faces) != 1:
                    st.warning(f"{f.name}: need exactly one face, found {len(faces)}. Skipped.")
                    continue
                db.add(name, faces[0][1])
                added += 1
            if added:
                st.success(f"Saved {added} sample(s) for {name}.")

with recognize:
    if not db.names:
        st.info("Register at least one person first. Until then every face is Unknown.")
    for f in pick_images("rec"):
        image = read_image(f.getvalue())
        if image is None:
            st.error(f"{f.name}: could not read this image.")
            continue
        out, results = annotate(image, engine, db, threshold)
        st.image(out, channels="BGR")
        if not results:
            st.warning("No face found.")
        for who, score in results:
            st.write(f"**{who}** (similarity {score:.2f})")

with manage:
    people = db.people()
    if not people:
        st.write("No one is registered.")
    for person, count in people.items():
        left, right = st.columns([3, 1])
        left.write(f"{person}: {count} sample(s)")
        if right.button("Delete", key=f"del_{person}"):
            db.delete(person)
            st.rerun()
