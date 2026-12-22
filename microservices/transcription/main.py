"""Transcription service: YouTube link -> transcript with timestamps (Whisper)."""

from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from yt_dlp.utils import DownloadError

from transcribe import get_transcript, get_youtube_id

app = FastAPI(title="Transcription service")
one_at_a_time = Lock()  # Whisper is heavy: a second request waits for the first one


class Video(BaseModel):
    source: str  # YouTube link


@app.get("/health")
def health():
    return {"status": "running"}


@app.post("/transcribe")
def transcribe(video: Video):
    # get_transcript also opens local files: a service must never do that for a stranger
    if not get_youtube_id(video.source):
        raise HTTPException(400, "This is not a link to a YouTube video.")
    try:
        with one_at_a_time:
            return get_transcript(video.source)
    except DownloadError:
        raise HTTPException(502, "YouTube did not give this video. It may be private, deleted or blocked.")
