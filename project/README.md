# Lecture video summarizer

Final project for the NLP course (TALN), École Nationale Polytechnique, Algiers.

Give it a lecture video. It writes the transcript, splits it into chapters, and summarizes
each chapter with three methods that can be compared: **TextRank** (extractive), **BART**
(abstractive) and a **hybrid** of both. The result is a document with timestamps, so that a
student can read the lecture instead of watching it.

## Pipeline

```
Video or YouTube link
  -> Whisper transcript with timestamps        src/transcribe.py
  -> light cleaning with regular expressions   src/clean.py
  -> sentences, POS tags, lemmas, stopwords    src/preprocess.py
  -> chapters (TextTiling) and titles (TF-IDF) src/segment.py
  -> summaries: TextRank | BART | hybrid       src/textrank.py, bart_summarizer.py, hybrid.py
  -> Markdown and PDF document                 src/export.py
  -> demo                                      app.py
```

The transcript is preprocessed at two levels:

- **Light:** fillers and repetitions are removed, sentences stay natural. For BART, which
  needs normal text, and for the reader.
- **Heavy:** lemmas without stopwords. Only used to score sentences and find keywords. Each
  processed sentence keeps the number of its original, and the original is what we print.

## Installation

All commands are run from this folder, `project`.

Python 3.13 on Windows. An NVIDIA GPU is used if there is one, otherwise the CPU. ffmpeg is not
needed. Node.js is needed to download videos from YouTube.

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The first run downloads Whisper `small` (0.5 GB) and BART (1.6 GB).

## Usage

```
.venv\Scripts\python -m streamlit run app.py          the demo
.venv\Scripts\python src\summarize.py <link or file>  the whole pipeline in the terminal
.venv\Scripts\python src\evaluate.py                  the ROUGE evaluation
```

Each file in `src` can also be run alone to show its own step. Transcripts and BART summaries
are saved in `cache/`, so a lecture that was already processed opens without internet.

Before a presentation, open the demo in advance: the language tools take about 30 seconds to
load the first time.

## Results

ROUGE F1 on 191 segments from 20 lectures of the VT-SSum dataset:

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Words |
|---|---|---|---|---|
| TextRank | 39.6 | 28.5 | 34.5 | 71 |
| BART | 39.3 | 27.2 | 32.4 | 56 |
| Hybrid | 39.1 | 26.1 | 32.3 | 44 |
| First 3 sentences | 37.8 | 26.7 | 32.7 | 44 |
| Random 3 sentences | 33.9 | 20.4 | 28.0 | 43 |

The three methods are too close to be ranked. All of them do better than random sentences, but
not clearly better than the first 3 sentences. BART sometimes invents names, which ROUGE does
not detect. Details: [rouge_results.md](outputs/rouge_results.md) and
[report_notes.md](docs/report_notes.md).

## Limits

- English only.
- Whisper makes mistakes, and they reach the summaries.
- Chapters are clear when each topic has its own words, and approximate otherwise.
- BART can write things that the speaker never said.

## Credits

- **Starting point:** M. Kreager, *Automated Lecture Video Summarization*, University of
  Ottawa, and its code [mkreager/nlp-summarization](https://github.com/mkreager/nlp-summarization).
  The idea of giving TextRank's output to an abstractive model comes from there. The code of
  this project was written separately.
- **TextRank:** R. Mihalcea and P. Tarau, *TextRank: Bringing Order into Texts*, 2004.
- **TextTiling:** M. Hearst, *TextTiling: Segmenting Text into Multi-paragraph Subtopic
  Passages*, 1997.
- **Dataset:** [VT-SSum](https://github.com/Dod-o/VT-SSum), licence CC BY-NC-ND 4.0. It is
  downloaded by the evaluation script and not included here.
- **Demo lecture:** [Managing a Research Project](https://www.youtube.com/watch?v=AuPkYT8wv9w),
  Nick Rober, MIT OpenCourseWare, licence CC BY-NC-SA.
- **Models:** Whisper (OpenAI, through faster-whisper), `facebook/bart-large-cnn`, spaCy
  `en_core_web_sm`.
