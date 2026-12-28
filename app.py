"""Streamlit app: automatic camera registration and recognition, English and German."""
import streamlit as st

from facerec.camera import new_frame, show_camera
from facerec.engine import DEFAULT_THRESHOLD, FaceDB, FaceEngine
from facerec.i18n import TEXT
from facerec.pose import STEPS, Enrollment

st.set_page_config(page_title="Face Recognition System")

state = st.session_state
if "lang" not in state:
    state["lang"] = "de" if st.query_params.get("lang") == "de" else "en"
language = st.sidebar.radio("Language / Sprache", ["en", "de"], key="lang", horizontal=True,
                            format_func={"en": "English", "de": "Deutsch"}.get)
st.query_params["lang"] = language
t = TEXT[language]


@st.cache_resource(show_spinner=False)
def load_engine():
    return FaceEngine()


def reset_enrollment():
    state.enrollment = Enrollment()
    state.enrollment_name = None
    state.round = state.get("round", 0) + 1  # new camera, old frames dropped
    state.hint = None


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
# Not st.tabs: only the visible page may use the camera.
page = st.radio("page", ["register", "recognize", "manage"], horizontal=True,
                format_func=t.get, label_visibility="collapsed", key=f"page_{language}",
                index=["register", "recognize", "manage"].index(state.get("page", "register")))
state.page = page


@st.fragment
def register_camera(name):
    """Capture automatically each time the head is in the requested position."""
    key = f"register_camera_{state.round}"
    enrollment = state.enrollment
    image = new_frame(key)
    if image is not None:
        faces = engine.detect(image)
        if len(faces) != 1:
            state.hint = ("one_face", len(faces))
        else:
            problem = enrollment.add(faces[0].kps, faces[0].embedding)
            # A wrong head position is normal while moving: just keep watching.
            state.hint = ("person", 1) if problem == "person" else None
            if not problem:
                state.enrollment_name = name
        if enrollment.step is None:
            for embedding in enrollment.embeddings:
                db.add(name, embedding)
            state.saved_name = name
            reset_enrollment()
            # New keys give an empty name and consent box for the next person.
            state.person = state.get("person", 0) + 1
            st.rerun()

    done, step = len(enrollment.embeddings), enrollment.step
    st.progress(done / len(STEPS), text=t["step"].format(n=done + 1, total=len(STEPS)))
    st.subheader(t[step])
    if state.hint:
        st.warning(t[state.hint[0]].format(n=state.hint[1]))
    show_camera(key, t["camera_error"])
    if done and st.button(t["restart"]):
        reset_enrollment()
        st.rerun()


@st.fragment
def recognize_camera():
    key = "recognize_camera"
    image = new_frame(key)
    if image is not None:
        boxes, lines = [], []
        for face in engine.detect(image):
            who, score = db.identify(face.embedding, threshold)
            known = who != "Unknown"
            who = who if known else t["unknown"]
            boxes.append([*(int(v) for v in face.box), f"{who} {score:.2f}", known])
            lines.append(f"**{who}** ({t['similarity']} {score:.2f})")
        state.result = (boxes, lines)
    boxes, lines = state.get("result", ([], None))
    show_camera(key, t["camera_error"], boxes, interval=900)
    if lines == []:
        st.warning(t["no_face"])
    for line in lines or []:
        st.write(line)


if page != "recognize":
    state.pop("result", None)

if page == "register":
    name = st.text_input(t["name"], key=f"name_{state.get('person', 0)}").strip()
    consent = st.checkbox(t["consent"], key=f"consent_{state.get('person', 0)}")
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
        register_camera(name)

elif page == "recognize":
    if not db.names:
        st.info(t["register_first"])
    else:
        recognize_camera()

else:
    people = db.people()
    if not people:
        st.write(t["nobody"])
    for person, count in people.items():
        left, right = st.columns([3, 1])
        left.write(t["samples"].format(name=person, n=count))
        if right.button(t["delete"], key=f"del_{person}"):
            db.delete(person)
            st.rerun()
