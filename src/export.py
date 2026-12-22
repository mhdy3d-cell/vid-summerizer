"""Last step: summarized lecture -> Markdown document -> PDF.

The Markdown is the real document. The PDF is only a printed version of it:
Markdown -> HTML (markdown library) -> PDF pages (fpdf2).

Run: python src/export.py   (writes a small example to a temporary folder)
"""

import html
import logging
import re
import sys
import tempfile
from pathlib import Path

import markdown
from fpdf import FPDF
from fpdf.fonts import FontFace, TextStyle

# fpdf2 shrinks the fonts with fontTools, which prints a harmless warning about the symbol font
logging.getLogger("fontTools.subset").setLevel(logging.ERROR)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

METHOD_NAMES = {"textrank": "TextRank", "bart": "BART", "hybrid": "Hybrid"}

# Regular, bold, italic and bold-italic files. The first complete family is used.
FONT_FOLDER = Path("C:/Windows/Fonts")
FONT_FAMILIES = [
    ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    ("georgia.ttf", "georgiab.ttf", "georgiai.ttf", "georgiaz.ttf"),
]
SYMBOL_FONT = "seguisym.ttf"  # for the rare symbols that the main font does not have

BLACK = (0, 0, 0)
GREY = (110, 110, 110)
TEXT_SIZE = 11  # points
LINE_HEIGHT = 1.5
MARGIN = 25  # mm
HEADING_SPACE = 40  # mm: a heading, its start time and the first lines of its summary


# ---------- 1. Markdown ----------

def format_time(seconds):
    """75.4 -> '01:15' and 3675 -> '1:01:15'"""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def escape_markdown(text):
    """Make sure the text is displayed as it is: "C# [part_1]" -> "C\\# \\[part\\_1\\]"."""
    text = " ".join(text.split())
    # HTML tags and codes: "<b>" and "&copy;" must stay visible. "R&D" needs no change.
    text = re.sub(r"&(?=#?\w+;)", "&amp;", text).replace("<", "&lt;")
    text = re.sub(r"([\\`*_\[\]#])", r"\\\1", text)
    # At the start of a line, "1. ", "- ", "+ " and "> " would begin a list or a quote
    return re.sub(r"^(\d+(?=[.)]\s)|(?=[-+>]))", r"\1\\", text)


def time_link(url, seconds):
    """Link to this moment of the YouTube video, or plain text for a local file."""
    if url is None:
        return format_time(seconds)
    return f"[{format_time(seconds)}]({url}&t={int(seconds)}s)"


def to_markdown(lecture, method="hybrid"):
    """Return the whole document as Markdown text, with the summaries of one method."""
    if method not in METHOD_NAMES:
        raise ValueError(f"Unknown method {method!r}. Choose one of: {', '.join(METHOD_NAMES)}")

    url = lecture["url"]
    source = "local file"
    if url:
        short_url = url.removeprefix("https://www.")  # so that the line fits the page width
        source = f"[{escape_markdown(short_url)}]({url})"
    blocks = [
        f"# {escape_markdown(lecture['title'])}",
        f"Source: {source} | Duration: {format_time(lecture['duration'])} | "
        f"Method: {METHOD_NAMES[method]}",
        "## Overview",
        escape_markdown(lecture["overviews"][method]),
    ]
    for number, chapter in enumerate(lecture["chapters"], start=1):
        blocks += [
            f"## {number}. {escape_markdown(chapter['title'])}",
            f"Starts at {time_link(url, chapter['start'])}",
            escape_markdown(chapter["summaries"][method]),
        ]
    return "\n\n".join(blocks) + "\n"


# ---------- 2. PDF ----------

class Document(FPDF):
    def footer(self):
        """Called by fpdf2 at the end of every page: the page number."""
        self.set_y(-15)
        self.set_font(size=9)
        self.set_text_color(GREY)
        self.cell(0, 5, f"{self.page_no()} / {{nb}}", align="C")  # {nb} = number of pages


def load_font(pdf):
    """Use a Windows font, which has accents, curly quotes, dashes and arrows.

    Return False if there is none: only the basic PDF font is left, without those characters.
    """
    for files in FONT_FAMILIES:
        paths = [FONT_FOLDER / file for file in files]
        if all(path.exists() for path in paths):
            for style, path in zip(("", "B", "I", "BI"), paths):
                pdf.add_font("main", style, path)
            if (FONT_FOLDER / SYMBOL_FONT).exists():
                pdf.add_font("symbols", "", FONT_FOLDER / SYMBOL_FONT)
                pdf.set_fallback_fonts(["symbols"], exact_match=False)
            pdf.set_font("main", size=TEXT_SIZE)
            return True
    pdf.set_font("Helvetica", size=TEXT_SIZE)
    return False


def simplify_characters(text):
    """For the basic PDF font: curly quotes become straight, unknown characters become "?"."""
    simple = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "...", "→": "->"}
    text = text.translate(str.maketrans(simple))
    return text.encode("latin-1", "replace").decode("latin-1")


def write_heading(pdf, level, text):
    """Bold heading: level 1 is the title of the document, level 2 a section.

    write_html() can draw headings too, but it puts the lines of a long title too close.
    """
    size = 18 if level == 1 else 13
    pdf.start_section(text, level - 1)  # bookmark in the side panel of the PDF reader
    pdf.set_font(style="B", size=size)
    pdf.multi_cell(0, size * 0.44, text, align="L", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(style="", size=TEXT_SIZE)


def write_pdf(markdown_text, path):
    """Print the Markdown document as an A4 PDF, in black and grey only."""
    pdf = Document(format="A4")
    pdf.set_margin(MARGIN)
    pdf.set_auto_page_break(True, margin=MARGIN)
    has_all_characters = load_font(pdf)
    pdf.add_page()

    page = markdown.markdown(markdown_text)
    page = page.replace("<p>", f'<p line-height="{LINE_HEIGHT}">')
    if not has_all_characters:
        page = simplify_characters(page)

    styles = {
        "p": TextStyle(t_margin=1.5),
        "a": FontFace(color=BLACK, emphasis="UNDERLINE"),  # fpdf2 links are blue by default
    }
    # Our document is a list of headings, each followed by its paragraphs
    for level, heading, body in re.findall(r"<h([12])>(.*?)</h[12]>(.*?)(?=<h[12]>|$)", page, re.S):
        # A heading must not stay alone at the bottom of a page
        if pdf.will_page_break(HEADING_SPACE):
            pdf.add_page()
        elif level == "2":
            pdf.ln(7)
        write_heading(pdf, int(level), html.unescape(heading))
        pdf.write_html(body, tag_styles=styles)
    pdf.output(path)


# ---------- 3. Files ----------

def safe_filename(title):
    """Remove the characters that Windows forbids in file names, and shorten long titles."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", title)
    name = " ".join(name.split())[:80]
    return name.strip(" .") or "lecture"


def export_lecture(lecture, method="hybrid", folder=OUTPUT_DIR):
    """Write <title>_<method>.md and .pdf in the folder. Return (md path, pdf path)."""
    text = to_markdown(lecture, method)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{safe_filename(lecture['title'])}_{method}"
    md_path = folder / f"{name}.md"
    pdf_path = folder / f"{name}.pdf"
    md_path.write_text(text, encoding="utf-8")
    write_pdf(text, pdf_path)
    return md_path, pdf_path


# ---------- Demonstration ----------

def example_lecture():
    """A tiny lecture with only the fields that the export reads."""
    first = "A project starts with a question — not with a tool. Write it down in one sentence."
    second = "Meet your advisor every week, and bring “what I did → what I do next” on one page."
    overview = "How to choose a research question, and how to keep the project moving."
    return {
        "title": "Managing a Research Project: a résumé",
        "url": "https://www.youtube.com/watch?v=AuPkYT8wv9w",
        "duration": 773.6,
        "overviews": {"hybrid": overview},
        "chapters": [
            {"title": "Question, Project, Tool", "start": 0.0, "summaries": {"hybrid": first}},
            {"title": "Advisor, Meeting, Week", "start": 135.4, "summaries": {"hybrid": second}},
        ],
    }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # the document may contain any character
    lecture = example_lecture()
    paths = export_lecture(lecture, folder=tempfile.mkdtemp(prefix="lecture_export_"))
    print(to_markdown(lecture))
    for path in paths:
        print(f"Written: {path}")
