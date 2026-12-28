"""Python side of the automatic camera component."""
import base64
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from facerec.engine import read_image

_component = components.declare_component("autocam", path=str(Path(__file__).parent / "autocam"))


def new_frame(key):
    """Return the latest camera frame as a BGR image, once. Otherwise None."""
    value = st.session_state.get(key)
    if not value or value["seq"] == st.session_state.get(f"{key}_ack"):
        return None
    st.session_state[f"{key}_ack"] = value["seq"]
    return read_image(base64.b64decode(value["image"].split(",", 1)[1]))


def show_camera(key, error_text, boxes=(), interval=600):
    """Draw the live camera. Call after new_frame() so the frame is acknowledged."""
    _component(key=key, ack=st.session_state.get(f"{key}_ack"), boxes=list(boxes),
               error=error_text, interval=interval, default=None)
