"""Export service: summarized lecture -> Markdown or PDF document."""

from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Response
from pydantic import BaseModel

import export

# The container runs Linux, which has no Arial. Liberation Sans has the same letter widths.
LINUX_FONTS = Path("/usr/share/fonts/truetype/liberation")
if LINUX_FONTS.exists():
    export.FONT_FOLDER = LINUX_FONTS
    export.FONT_FAMILIES = [tuple(
        f"LiberationSans-{style}.ttf" for style in ("Regular", "Bold", "Italic", "BoldItalic")
    )]

app = FastAPI(title="Export service")
Method = Literal["textrank", "bart", "hybrid"]


class Chapter(BaseModel):
    title: str
    start: float
    summaries: dict[Method, str]


class Lecture(BaseModel):
    title: str
    url: str | None
    duration: float
    chapters: list[Chapter]
    overviews: dict[Method, str]


@app.get("/health")
def health():
    return {"status": "running"}


@app.post("/markdown")
def make_markdown(lecture: Lecture, method: Method = "hybrid"):
    text = export.to_markdown(lecture.model_dump(), method)
    return Response(text, media_type="text/markdown")


@app.post("/pdf")
def make_pdf(lecture: Lecture, method: Method = "hybrid"):
    file = BytesIO()
    export.write_pdf(export.to_markdown(lecture.model_dump(), method), file)
    return Response(file.getvalue(), media_type="application/pdf")
