"""Streamlit demo: one lecture, the same chapters, three summaries side by side.

The tabs follow the story of the project: what each method produced, how the raw
transcript was preprocessed, how each method scored, and the final document.

The pipeline only runs when the button is pressed. Its result stays in the session, so
changing tab, choosing a sentence or jumping to a chapter computes nothing again.

Run: streamlit run app.py
"""

import html
import mimetypes
import re
import socket
import sys
import tempfile
import traceback
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from clean import clean_steps, clean_text
from export import METHOD_NAMES, export_lecture, safe_filename
from transcribe import format_time, get_transcript, get_youtube_id

DEMO_LINK = "https://www.youtube.com/watch?v=AuPkYT8wv9w"  # already in the cache
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
ROUGE_FILE = PROJECT_ROOT / "outputs" / "rouge_results.csv"

AUDIO_TYPES = ["mp3", "wav", "m4a", "ogg", "flac"]
VIDEO_TYPES = ["mp4", "webm", "mov", "mkv", "avi"]

METHOD_DESCRIPTIONS = {
    "textrank": "Extractive: keeps the most central sentences of the chapter, word for word.",
    "bart": "Abstractive: a neural network reads the whole chapter and writes a summary.",
    "hybrid": "Extract, then abstract: TextRank picks sentences, BART rewrites only those.",
}

# Only for the preprocessing tab: removed words, and a part of speech under each word
STYLE = """<style>
del { color: #555555; background: #dddddd; }
.word { display: inline-block; margin: 0 1rem 0.5rem 0; }
.word small { display: block; color: #555555; }
.line { display: flex; gap: 1rem; margin-bottom: 0.5rem; }
.line span:first-child { flex: 0 0 13rem; color: #555555; }
.line.time span:first-child { flex-basis: 4rem; }
</style>"""


# ---------- 1. Input ----------

def ask_for_source():
    """Show the input form. Return a link or an uploaded file once the button is pressed."""
    kind = st.radio("Lecture", ["YouTube link", "Video or audio file"], horizontal=True)
    with st.form("input", border=False):
        if kind == "YouTube link":
            source = st.text_input("YouTube link", value=DEMO_LINK).strip()
        else:
            source = st.file_uploader("Video or audio file", type=VIDEO_TYPES + AUDIO_TYPES)
        pressed = st.form_submit_button("Summarize the lecture", type="primary")

    if not pressed:
        return None
    if kind == "YouTube link" and not get_youtube_id(source):
        st.error("This is not a link to a YouTube video. Example: " + DEMO_LINK)
        return None
    if not source:
        st.error("Choose a file first.")
        return None
    return source


def save_upload(upload):
    """Write the uploaded file in data/uploads/. Its name becomes the title of the lecture."""
    name = Path(upload.name)
    path = UPLOAD_DIR / (safe_filename(name.stem) + name.suffix.lower())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(upload.getbuffer())
    return str(path)


# ---------- 2. Pipeline ----------

@st.cache_resource(show_spinner="Loading the language tools, only the first time.")
def load_pipeline():
    """Import the pipeline and spaCy once. It takes about 20 s, so it is not done at the top."""
    from preprocess import load_spacy
    from summarize import summarize_lecture

    load_spacy()
    return summarize_lecture


def prepare_lecture(source):
    """Run the whole pipeline and keep the result in the session. Return True if it worked."""
    transcript = None
    try:
        if not isinstance(source, str):
            source = save_upload(source)
        with st.spinner("Step 1 of 2: Whisper turns the speech into text. "
                        "The first time, about 1 minute for a 13-minute lecture.", show_time=True):
            transcript = get_transcript(source)
        with st.spinner("Step 2 of 2: cleaning, chapters, then three summaries per chapter.",
                        show_time=True):
            lecture = load_pipeline()(source)
    except Exception as error:
        traceback.print_exc()  # the details are for the terminal, not for the jury
        st.error(explain_error(error, reading_audio=transcript is None))
        return False

    if not lecture["chapters"]:
        st.error("No speech was found in this recording.")
        return False

    st.session_state.lecture = lecture
    st.session_state.segments = transcript["segments"]
    st.session_state.media = transcript["url"] or source
    st.session_state.video_start = None  # no chapter chosen yet
    st.session_state.example = find_cleaned_sentence(lecture["sentences"], transcript["segments"])
    st.session_state.documents = {}
    return True


def has_internet():
    try:
        socket.create_connection(("www.youtube.com", 443), timeout=3).close()
        return True
    except OSError:
        return False


def explain_error(error, reading_audio):
    """Say what went wrong in one plain sentence."""
    from av import FFmpegError
    from yt_dlp.utils import DownloadError

    if reading_audio and isinstance(error, (ValueError, FFmpegError)):
        return "No audio could be read in this recording. Check that it plays and has sound."
    if not has_internet():
        return ("There is no internet connection. "
                "Only the lectures that were already summarized can be opened.")
    if isinstance(error, DownloadError):
        return "YouTube did not give this video. It may be private, deleted or blocked."
    return "Something went wrong with this lecture. The details are in the terminal."


# ---------- 3. Small display helpers ----------

def plain(text):
    """Escape the Markdown signs: "$5 or $6" is not a formula and "1. " does not start a list."""
    return re.sub(r"([\\`*_~#$:<>&\[\]{}()|.+-])", r"\\\1", text)


def count_words(text):
    return len(text.split())


def show_lines(lines, css_class="line"):
    """Two columns of HTML: a label in grey, then its text."""
    st.html("".join(
        f'<div class="{css_class}"><span>{label}</span><span>{text}</span></div>'
        for label, text in lines
    ))


def show_words(words):
    """Words side by side, already in HTML."""
    st.html("".join(f'<span class="word">{word}</span>' for word in words)
            or "None in this sentence")


# ---------- 4. Summaries tab ----------

def jump_to(seconds):
    st.session_state.video_start = int(seconds)


def show_player():
    """The video, at the start of the chosen chapter."""
    media = st.session_state.media
    start = st.session_state.video_start
    options = {"start_time": start or 0, "autoplay": start is not None}
    if media.startswith("https://"):
        st.video(media, **options)
        st.caption("The video comes from YouTube. Everything else is on this computer.")
        return
    file_type = mimetypes.guess_type(media)[0]
    if Path(media).suffix[1:] in AUDIO_TYPES:
        st.audio(media, format=file_type or "audio/wav", **options)
    else:
        st.video(media, format=file_type or "video/mp4", **options)


def show_three_columns(texts):
    """One column per method: name, number of words, text."""
    for column, (method, name) in zip(st.columns(3, gap="large"), METHOD_NAMES.items()):
        column.markdown(f"**{name}**, {count_words(texts[method])} words")
        column.markdown(plain(texts[method]))


def show_summaries(lecture):
    chapters = lecture["chapters"]
    left, right = st.columns(2, gap="large")
    with left:
        show_player()
    with right:
        st.markdown("**Chapters.** Click on one to play the video from there.")
        # A long lecture has many chapters: the list scrolls
        with st.container(height=450 if len(chapters) > 8 else "content", gap="xsmall"):
            for chapter in chapters:
                label = f"**{format_time(chapter['start'])}** {plain(chapter['title'])}"
                st.button(label, key=f"chapter {chapter['index']}", type="tertiary",
                          on_click=jump_to, args=(chapter["start"],))

    st.subheader("Same chapters, three methods", anchor=False)
    for column, (method, name) in zip(st.columns(3, gap="large"), METHOD_NAMES.items()):
        column.markdown(f"**{name}**")
        column.markdown(METHOD_DESCRIPTIONS[method])

    st.subheader("Overview of the lecture", anchor=False)
    st.markdown("In each column, BART summarizes the chapter summaries of the method.")
    show_three_columns(lecture["overviews"])

    for number, chapter in enumerate(chapters, start=1):
        st.divider()
        st.subheader(f"{number}. {plain(chapter['title'])}", anchor=False)
        sentences = [lecture["sentences"][i]["text"] for i in chapter["sentence_indices"]]
        words = count_words(" ".join(sentences))
        st.markdown(f"Starts at {format_time(chapter['start'])}, {words} words in the transcript")
        show_three_columns(chapter["summaries"])


# ---------- 5. Preprocessing tab ----------

def find_segments(index, sentences, segments):
    """The Whisper segments that contain a sentence: from its start until its last word."""
    sentence = sentences[index]
    limit = sentences[index + 1]["start"] if index + 1 < len(sentences) else float("inf")
    found = []
    for segment in segments:
        if sentence["start"] <= segment["start"] <= limit:
            found.append(segment)
            if sentence["text"] in clean_text(join_text(found)):
                break
    return found


def join_text(segments):
    return " ".join(segment["text"] for segment in segments)


def find_cleaned_sentence(sentences, segments):
    """Index of the first sentence that the cleaning really changed (0 if there is none)."""
    for sentence in sentences:
        raw = join_text(find_segments(sentence["index"], sentences, segments))
        if sentence["text"] not in raw:
            return sentence["index"]
    return 0


def mark_removed(before, after):
    """HTML of the text before a cleaning step, with the removed words struck out."""
    before, after = re.findall(r"\w+|\W", before), re.findall(r"\w+|\W", after)
    result = ""
    for change, a, b, c, d in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if change in ("delete", "replace"):
            result += f"<del>{html.escape(''.join(before[a:b]))}</del>"
        result += html.escape("".join(after[c:d]))
    return result


def show_preprocessing(lecture, segments):
    sentences = lecture["sentences"]
    with st.expander(f"The raw Whisper transcript: {len(segments)} segments"):
        with st.container(height=400):
            show_lines([(format_time(s["start"]), html.escape(s["text"])) for s in segments],
                       "line time")

    index = st.selectbox(
        "Sentence to follow through each step",
        range(len(sentences)),
        index=st.session_state.example,
        format_func=lambda i: f"{format_time(sentences[i]['start'])}  {sentences[i]['text']}",
    )
    used = find_segments(index, sentences, segments)
    tokens = lecture["processed"][index]["tokens"]

    st.subheader("Light track: readable text, for BART and for the reader", anchor=False)

    st.markdown("**1. Raw Whisper segments.** Whisper cuts on pauses, not on sentences.")
    show_lines([(format_time(s["start"]), html.escape(s["text"])) for s in used], "line time")

    st.markdown("**2. Cleaning with regular expressions.** What each step removes is struck out.")
    stages = clean_steps(join_text(used))
    show_lines([
        (name.capitalize(), mark_removed(before, after) if after != before else "No change")
        for (_, before), (name, after) in zip(stages, stages[1:])
    ])

    st.markdown("**3. Sentence found by spaCy.** It keeps its number and its start time.")
    start = format_time(sentences[index]["start"])
    show_lines([(f"Sentence {index}, {start}", html.escape(sentences[index]["text"]))])

    st.subheader("Heavy track: only to score the sentences and find keywords", anchor=False)

    st.markdown("**4. Tokens and their part of speech**")
    show_words(f"{html.escape(t['text'])}<small>{t['pos']}</small>" for t in tokens)

    st.markdown("**5. Lemmas.** The dictionary form of each word, in bold when it changed.")
    show_words(
        html.escape(t["lemma"]) if t["lemma"].lower() == t["text"].lower()
        else f"<b>{html.escape(t['lemma'])}</b>"
        for t in tokens
    )

    st.markdown("**6. Lemmas without stopwords and punctuation.** TextRank compares these.")
    show_words(html.escape(word) for word in lecture["processed"][index]["lemmas"])

    st.markdown("**7. Keywords.** Nouns, proper nouns and adjectives, used for the chapter titles.")
    show_words(html.escape(word) for word in lecture["processed"][index]["keywords"])


# ---------- 6. Results tab ----------

def show_results():
    st.subheader("ROUGE scores on lectures of the VT-SSum dataset", anchor=False)
    try:
        table = pd.read_csv(ROUGE_FILE)
    except (OSError, ValueError):  # not written yet, or not readable
        st.markdown("The evaluation has not been run yet. Run: python src/evaluate.py")
        return
    for column in table.select_dtypes("float"):
        table[column] = table[column].map("{:.1f}".format)
    st.table(table, hide_index=True)
    st.markdown(
        "From 0 to 100, a score says how much of its wording a summary shares with the "
        "reference summary. The VT-SSum references are sentences taken from the transcript "
        "(extractive), which favours TextRank."
    )
    st.markdown(
        "The three methods are too close to say that one is the best. All of them do better "
        "than random sentences, but not clearly better than the first 3 sentences."
    )


# ---------- 7. Download tab ----------

def make_documents(lecture, method):
    """Return [(file name, content)] for the Markdown and the PDF of one method."""
    # In a temporary folder, because a PDF that is open in a reader cannot be replaced
    with tempfile.TemporaryDirectory() as folder:
        return [(path.name, path.read_bytes()) for path in export_lecture(lecture, method, folder)]


def show_download(lecture):
    method = st.radio("Summaries in the document", list(METHOD_NAMES),
                      index=list(METHOD_NAMES).index("hybrid"),
                      format_func=METHOD_NAMES.get, horizontal=True)
    documents = st.session_state.documents
    if method not in documents:
        documents[method] = make_documents(lecture, method)
    (md_name, md_content), (pdf_name, pdf_content) = documents[method]
    st.download_button("Download the PDF", pdf_content, pdf_name, "application/pdf",
                       on_click="ignore", type="primary")
    st.download_button("Download the Markdown", md_content, md_name, "text/markdown",
                       on_click="ignore")


# ---------- Page ----------

def main():
    st.set_page_config(page_title="Lecture video summarizer", layout="wide")
    st.html(STYLE)
    st.title("Lecture video summarizer", anchor=False)

    if "lecture" not in st.session_state:
        st.markdown("From the speech of a lecture to chapters, with three summaries of each one: "
                    "TextRank, BART, and a hybrid of both.")
        source = ask_for_source()
    else:
        with st.expander("Summarize another lecture"):
            source = ask_for_source()

    if source and prepare_lecture(source):
        st.rerun()  # draw the page again, now with the lecture

    if "lecture" not in st.session_state:
        load_pipeline()  # the page is already visible: load spaCy before the first click
        return

    lecture = st.session_state.lecture
    segments = st.session_state.segments
    st.header(plain(lecture["title"]), anchor=False)
    st.markdown(f"Duration: {format_time(lecture['duration'])}. Whisper segments: {len(segments)}. "
                f"Sentences: {len(lecture['sentences'])}. Chapters: {len(lecture['chapters'])}.")

    summaries, preprocessing, results, download = st.tabs(
        ["Summaries", "Preprocessing", "Results", "Download"]
    )
    with summaries:
        show_summaries(lecture)
    with preprocessing:
        show_preprocessing(lecture, segments)
    with results:
        show_results()
    with download:
        show_download(lecture)


main()
