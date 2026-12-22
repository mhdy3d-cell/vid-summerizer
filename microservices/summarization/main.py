"""Summarization service: chapters -> three summaries each (TextRank, BART, hybrid)."""

from threading import Lock

from fastapi import FastAPI
from pydantic import BaseModel

from bart_summarizer import bart_summary, write_overview
from hybrid import hybrid_summary
from textrank import textrank_summary

METHODS = ("textrank", "bart", "hybrid")

app = FastAPI(title="Summarization service")
one_at_a_time = Lock()  # BART is heavy: a second request waits for the first one


# Only the fields that this service needs. FastAPI ignores the others.
class Sentence(BaseModel):
    index: int
    text: str


class ProcessedSentence(BaseModel):
    index: int
    lemmas: list[str]


class Chapter(BaseModel):
    sentence_indices: list[int]


class Analysis(BaseModel):
    sentences: list[Sentence]
    processed: list[ProcessedSentence]
    chapters: list[Chapter]


@app.get("/health")
def health():
    return {"status": "running"}


@app.post("/summarize")
def summarize(analysis: Analysis):
    data = analysis.model_dump()
    sentences, processed = data["sentences"], data["processed"]
    with one_at_a_time:
        summaries = [
            {
                "textrank": textrank_summary(chapter, sentences, processed),
                "bart": bart_summary(chapter, sentences),
                "hybrid": hybrid_summary(chapter, sentences, processed),
            }
            for chapter in data["chapters"]
        ]
        overviews = {
            method: write_overview([summary[method] for summary in summaries])
            for method in METHODS
        }
    return {"summaries": summaries, "overviews": overviews}
