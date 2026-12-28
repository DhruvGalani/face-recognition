"""Streamlit app: camera-only registration and recognition, English and German."""
import streamlit as st

from facerec.engine import DEFAULT_THRESHOLD, FaceDB, FaceEngine, annotate, read_image
from facerec.i18n import TEXT
from facerec.pose import STEPS, Enrollment

st.set_page_config(page_title="Face Recognition System")

language = st.sidebar.radio("Language / Sprache", ["en", "de"], horizontal=True,
                            format_func={"en": "English", "de": "Deutsch"}.get)
t = TEXT[language]
state = st.session_state


@st.cache_resource(show_spinner=False)
def load_engine():
    return FaceEngine()


def reset_enrollment():
    state.enrollment = Enrollment()
    state.enrollment_name = None
    state.round = state.get("round", 0) + 1  # new camera widget, old photo gone


with st.spinner(t["loading"]):
    engine = load_engine()

# Each visitor gets a private, in-memory database: nothing is written to disk.
if "db" not in state:
    state.db = FaceDB(path=None)
    reset_enrollment()
db = state.db

st.title(t["title"])
st.caption(t["caption"])
threshold = st.sidebar.slider(t["threshold"], 0.20, 0.70, DEFAULT_THRESHOLD, 0.01,
                              help=t["threshold_help"], key=f"threshold_{language}")
register, recognize, manage = st.tabs([t["register"], t["recognize"], t["manage"]])

with register:
    name = st.text_input(t["name"], key="name").strip()
    consent = st.checkbox(t["consent"], key="consent")
    if state.get("saved_name"):
        st.success(t["saved"].format(name=state.pop("saved_name")))

    # Samples of one person must never be saved under another name.
    if state.enrollment.embeddings and (name != state.enrollment_name or not consent):
        reset_enrollment()

    if not (name and consent):
        st.info(t["need_consent"])
    elif name.lower() in ("unknown", "unbekannt") or not name.isascii():
        st.error(t["bad_name"])
    else:
        enrollment = state.enrollment
        done, step = len(enrollment.embeddings), enrollment.step
        st.progress(done / len(STEPS), text=t["step"].format(n=done + 1, total=len(STEPS)))
        st.subheader(t[step])
        shot = st.camera_input(t["take"], key=f"reg_{state.round}_{done}")
        if shot:
            image = read_image(shot.getvalue())
            faces = engine.detect(image) if image is not None else []
            if len(faces) != 1:
                st.warning(t["one_face"].format(n=len(faces)))
            else:
                problem = enrollment.add(faces[0].kps, faces[0].embedding)
                if problem:
                    st.warning(t[problem])
                else:
                    state.enrollment_name = name
                    if enrollment.step is None:
                        for embedding in enrollment.embeddings:
                            db.add(name, embedding)
                        state.saved_name = name
                        reset_enrollment()
                        # Clear the consent box for the next person.
                        del state["consent"], state["name"]
                    st.rerun()
        if done and st.button(t["restart"]):
            reset_enrollment()
            st.rerun()

with recognize:
    if not db.names:
        st.info(t["register_first"])
    else:
        shot = st.camera_input(t["take"], key="recognize_camera")
        image = read_image(shot.getvalue()) if shot else None
        if image is not None:
            out, results = annotate(image, engine, db, threshold, t["unknown"])
            st.image(out, channels="BGR")
            if not results:
                st.warning(t["no_face"])
            for who, score in results:
                who = t["unknown"] if who == "Unknown" else who
                st.write(f"**{who}** ({t['similarity']} {score:.2f})")

with manage:
    people = db.people()
    if not people:
        st.write(t["nobody"])
    for person, count in people.items():
        left, right = st.columns([3, 1])
        left.write(t["samples"].format(name=person, n=count))
        if right.button(t["delete"], key=f"del_{person}"):
            db.delete(person)
            st.rerun()
