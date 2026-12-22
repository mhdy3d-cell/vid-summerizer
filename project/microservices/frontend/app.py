"""Front end: it only shows things. All the work is done by the four services."""

import re

import streamlit as st

from client import SERVICES, ServiceError, is_running, make_document, summarize_lecture
from transcribe import format_time

DEMO_LINK = "https://www.youtube.com/watch?v=AuPkYT8wv9w"
METHOD_NAMES = {"textrank": "TextRank", "bart": "BART", "hybrid": "Hybrid"}


def plain(text):
    """Escape the Markdown signs, so that the text is displayed as it is."""
    return re.sub(r"([\\`*_~#$:<>&\[\]{}()|.+-])", r"\\\1", text)


def show_services():
    """One column per service: is it running, and how long did it work?"""
    seconds = st.session_state.get("seconds", {})
    for column, service in zip(st.columns(4), SERVICES):
        column.markdown(f"**{service}**")
        column.markdown("Running" if is_running(service) else "Stopped")
        if service in seconds:
            column.caption(f"{seconds[service]:.1f} s for this lecture")


def show_three_columns(texts):
    for column, (method, name) in zip(st.columns(3, gap="large"), METHOD_NAMES.items()):
        column.markdown(f"**{name}**, {len(texts[method].split())} words")
        column.markdown(plain(texts[method]))


def show_download(lecture):
    """If the export service is stopped, only this part of the page is missing."""
    st.subheader("Document", anchor=False)
    method = st.radio("Summaries in the document", list(METHOD_NAMES), index=2,
                      format_func=METHOD_NAMES.get, horizontal=True)
    try:
        pdf = make_document(lecture, method, "pdf")
        text = make_document(lecture, method, "markdown")
    except ServiceError as error:
        st.warning(f"{error} The summaries are still available.")
        return
    st.download_button("Download the PDF", pdf, f"lecture_{method}.pdf", "application/pdf",
                       on_click="ignore", type="primary")
    st.download_button("Download the Markdown", text, f"lecture_{method}.md", "text/markdown",
                       on_click="ignore")


def show_lecture(lecture):
    st.header(plain(lecture["title"]), anchor=False)
    st.subheader("Overview", anchor=False)
    show_three_columns(lecture["overviews"])
    for number, chapter in enumerate(lecture["chapters"], start=1):
        st.divider()
        st.subheader(f"{number}. {plain(chapter['title'])}", anchor=False)
        st.markdown(f"Starts at [{format_time(chapter['start'])}]({lecture['url']}&t={int(chapter['start'])}s)")
        show_three_columns(chapter["summaries"])


st.set_page_config(page_title="Lecture summarizer, microservices", layout="wide")
st.title("Lecture video summarizer", anchor=False)
st.markdown("Four small services do the work. This page only calls them, one after the other.")

with st.form("input", border=False):
    source = st.text_input("YouTube link", value=DEMO_LINK).strip()
    pressed = st.form_submit_button("Summarize the lecture", type="primary")
if pressed:
    try:
        with st.spinner("The services are working.", show_time=True):
            st.session_state.lecture, st.session_state.seconds = summarize_lecture(source)
    except ServiceError as error:
        st.error(str(error))

show_services()
if "lecture" in st.session_state:
    if st.session_state.lecture["chapters"]:
        show_download(st.session_state.lecture)
        show_lecture(st.session_state.lecture)
    else:
        st.error("No speech was found in this video.")
