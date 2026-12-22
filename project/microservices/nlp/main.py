"""NLP service: transcript segments -> clean sentences, lemmas and chapters (spaCy, NLTK)."""

from fastapi import FastAPI
from pydantic import BaseModel

from preprocess import heavy_preprocess, load_spacy, split_sentences
from segment import make_chapters

app = FastAPI(title="NLP service")
load_spacy()  # when the service starts, so that the first request is not slower


class Segment(BaseModel):
    start: float
    end: float
    text: str


class Transcript(BaseModel):
    segments: list[Segment]


@app.get("/health")
def health():
    return {"status": "running"}


@app.post("/analyze")
def analyze(transcript: Transcript):
    sentences = split_sentences([segment.model_dump() for segment in transcript.segments])
    processed = heavy_preprocess(sentences)
    return {
        "sentences": sentences,
        "processed": processed,
        "chapters": make_chapters(sentences, processed),
    }
