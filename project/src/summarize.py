"""The whole pipeline: lecture video -> chapters -> three summaries per chapter.

All three methods receive the SAME chapters, so their summaries can be compared.

Run: python src/summarize.py <youtube link or video file>
"""

import sys

from bart_summarizer import bart_summary, write_overview
from hybrid import hybrid_summary
from preprocess import heavy_preprocess, split_sentences
from segment import make_chapters
from textrank import textrank_summary
from transcribe import format_time, get_transcript

METHODS = ("textrank", "bart", "hybrid")


def summarize_lecture(source):
    """Run every step and return the lecture described in docs/interfaces.md."""
    transcript = get_transcript(source)
    sentences = split_sentences(transcript["segments"])  # light track: readable text
    processed = heavy_preprocess(sentences)              # heavy track: only for scoring
    chapters = make_chapters(sentences, processed)

    for chapter in chapters:
        chapter["summaries"] = {
            "textrank": textrank_summary(chapter, sentences, processed),
            "bart": bart_summary(chapter, sentences),
            "hybrid": hybrid_summary(chapter, sentences, processed),
        }

    # The overview of the whole video: BART summarizes the chapter summaries.
    overviews = {
        method: write_overview([chapter["summaries"][method] for chapter in chapters])
        for method in METHODS
    }
    return {
        "title": transcript["title"],
        "url": transcript["url"],
        "duration": transcript["duration"],
        "sentences": sentences,
        "processed": processed,
        "chapters": chapters,
        "overviews": overviews,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")

    from export import export_lecture

    lecture = summarize_lecture(sys.argv[1])
    for chapter in lecture["chapters"]:
        print(f"\n=== {format_time(chapter['start'])}  {chapter['title']}")
        for method in METHODS:
            print(f"\n[{method}] {chapter['summaries'][method]}")
    for method in METHODS:
        print(f"\n=== Overview from {method}\n{lecture['overviews'][method]}")
        for path in export_lecture(lecture, method):
            print("Written:", path)
