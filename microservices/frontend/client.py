"""Calls the four services over HTTP, in the order of the pipeline."""

import os
import time

import requests

# Docker Compose gives the addresses. Without Docker, everything runs on this computer.
SERVICES = {
    "transcription": os.environ.get("TRANSCRIPTION_URL", "http://127.0.0.1:8001"),
    "nlp": os.environ.get("NLP_URL", "http://127.0.0.1:8002"),
    "summarization": os.environ.get("SUMMARIZATION_URL", "http://127.0.0.1:8003"),
    "export": os.environ.get("EXPORT_URL", "http://127.0.0.1:8004"),
}
MAX_WAIT = 1800  # seconds: Whisper and BART are slow on a processor without GPU


class ServiceError(Exception):
    """A service is stopped, or it refused the request. The message is for the user."""


def is_running(service):
    try:
        return requests.get(SERVICES[service] + "/health", timeout=2).ok
    except requests.RequestException:
        return False


def call(service, path, data, **parameters):
    """Send JSON to a service and return its answer."""
    try:
        answer = requests.post(SERVICES[service] + path, json=data, params=parameters, timeout=MAX_WAIT)
    except requests.RequestException:
        raise ServiceError(f"The {service} service does not answer.")
    if answer.status_code in (400, 502):  # errors explained by our own services
        raise ServiceError(answer.json()["detail"])
    if not answer.ok:
        raise ServiceError(f"The {service} service failed (error {answer.status_code}).")
    return answer


def summarize_lecture(source):
    """Return (lecture, seconds spent in each service)."""
    seconds = {}

    def timed_call(service, path, data):
        start = time.perf_counter()
        result = call(service, path, data).json()
        seconds[service] = time.perf_counter() - start
        return result

    transcript = timed_call("transcription", "/transcribe", {"source": source})
    analysis = timed_call("nlp", "/analyze", {"segments": transcript["segments"]})
    result = timed_call("summarization", "/summarize", analysis)

    for chapter, summaries in zip(analysis["chapters"], result["summaries"]):
        chapter["summaries"] = summaries
    lecture = {
        "title": transcript["title"],
        "url": transcript["url"],
        "duration": transcript["duration"],
        **analysis,
        "overviews": result["overviews"],
    }
    return lecture, seconds


def make_document(lecture, method, kind):
    """Return the content of the document. `kind` is "pdf" or "markdown"."""
    return call("export", f"/{kind}", lecture, method=method).content
