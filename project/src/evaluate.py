"""Evaluation: ROUGE scores of the three methods on lecture transcripts from VT-SSum.

ROUGE counts what a summary has in common with a reference summary:
- ROUGE-1: the words they share.
- ROUGE-2: the pairs of consecutive words they share.
- ROUGE-L: the longest list of words found in both, in the same order (gaps allowed).
Recall = shared / length of the reference. Precision = shared / length of the summary.
F1 combines both, so a method cannot win only by writing more or by writing less.

A score means little alone, so two baselines that understand nothing are added: the
first 3 sentences and 3 random sentences. A useful method should beat them.

Dataset: VT-SSum (https://github.com/Dod-o/VT-SSum), licence CC BY-NC-ND 4.0. The files
stay in data/vtssum/, which is not committed, and no transcript text goes in the results.
The protocol was fixed before seeing any score: docs/interfaces.md, "Checkpoint 3".

Run: python src/evaluate.py
"""

import csv
import json
import random
import sys
import urllib.request

import numpy as np
from rouge_score.rouge_scorer import RougeScorer

from bart_summarizer import bart_summary
from clean import clean_text
from hybrid import hybrid_summary
from preprocess import heavy_preprocess
from textrank import textrank_summary
from transcribe import PROJECT_ROOT, save_json

DATA_DIR = PROJECT_ROOT / "data" / "vtssum"
CSV_FILE = PROJECT_ROOT / "outputs" / "rouge_results.csv"
REPORT_FILE = PROJECT_ROOT / "outputs" / "rouge_results.md"

LIST_URL = "https://api.github.com/repos/Dod-o/VT-SSum/git/trees/main:test"
FILE_URL = "https://raw.githubusercontent.com/Dod-o/VT-SSum/main/test/"

SEED = 42  # the same videos, random sentences and intervals at every run
VIDEO_COUNT = 20
MORE_THAN_SENTENCES = 6  # the hybrid picks 6 sentences: below that, nothing to select
BASELINE_SENTENCES = 3  # as many as TextRank
BOOTSTRAP_ROUNDS = 10_000

METHODS = ["TextRank", "BART", "Hybrid", "First 3 sentences", "Random 3 sentences"]
METRICS = {"rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L"}
COMPARISONS = [
    ("Hybrid", "BART"),
    ("TextRank", "First 3 sentences"),
    # Added after the first run, to check that each method does better than chance
    ("TextRank", "Random 3 sentences"),
    ("BART", "Random 3 sentences"),
    ("Hybrid", "Random 3 sentences"),
]


# ---------- 1. The dataset ----------

def download_json(url, path):
    """Download a JSON file once, then read the local copy."""
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            save_json(json.load(response), path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_videos():
    """The sample: files drawn with a fixed seed from the sorted list of the test folder."""
    listing = download_json(LIST_URL, DATA_DIR / "file_list.json")
    names = sorted(entry["path"] for entry in listing["tree"] if entry["path"].endswith(".json"))
    sample = random.Random(SEED).sample(names, VIDEO_COUNT)
    return [download_json(FILE_URL + name, DATA_DIR / name) for name in sample]


def make_item(video_number, clip):
    """One segment of a lecture, with its source sentences and its reference summary.

    Both come from `summarization_data`, so they always belong to the same segment.
    """
    rows = clip["summarization_data"]
    # The dataset is already split into sentences: we clean them but do not split again.
    texts = [text for text in (clean_text(row["sent"]) for row in rows) if text]
    return {
        "video": video_number,
        # The same format as our own transcripts. VT-SSum gives no times, and none is used.
        "sentences": [{"index": i, "start": 0.0, "text": text} for i, text in enumerate(texts)],
        "reference": " ".join(row["sent"].strip() for row in rows if row["label"] == 1),
    }


def select_items(videos):
    """Keep the segments that can be evaluated, and count the others by reason."""
    items = []
    excluded = {"not a summarization sample": 0, "6 sentences or fewer": 0}
    for video_number, video in enumerate(videos):
        for clip in video["summarization"].values():
            item = make_item(video_number, clip)
            if not clip["is_summarization_sample"]:
                excluded["not a summarization sample"] += 1
            elif len(item["sentences"]) <= MORE_THAN_SENTENCES:
                excluded["6 sentences or fewer"] += 1
            else:
                items.append(item)
    return items, excluded


# ---------- 2. Summaries and scores ----------

def summarize_item(item, random_generator):
    """The summary of one segment by every method. The segment plays the role of a chapter."""
    sentences = item["sentences"]
    processed = heavy_preprocess(sentences)
    chapter = {"sentence_indices": list(range(len(sentences)))}

    def join(indices):
        return " ".join(sentences[i]["text"] for i in indices)

    random_picks = random_generator.sample(chapter["sentence_indices"], BASELINE_SENTENCES)
    return {
        "TextRank": textrank_summary(chapter, sentences, processed),
        "BART": bart_summary(chapter, sentences),
        "Hybrid": hybrid_summary(chapter, sentences, processed),
        "First 3 sentences": join(range(BASELINE_SENTENCES)),
        "Random 3 sentences": join(sorted(random_picks)),
    }


def score_items(items):
    """Scores from 0 to 100: {(method, metric, "f1" | "precision" | "recall"): [one per item]}.

    The lengths in words are stored too, under (method, "words").
    """
    # Stemming: "models" and "model" count as the same word
    scorer = RougeScorer(list(METRICS), use_stemmer=True)
    random_generator = random.Random(SEED)
    scores = {}
    for number, item in enumerate(items, start=1):
        print(f"  segment {number}/{len(items)}: {len(item['sentences'])} sentences", flush=True)
        for method, summary in summarize_item(item, random_generator).items():
            scores.setdefault((method, "words"), []).append(len(summary.split()))
            for metric, score in scorer.score(item["reference"], summary).items():
                scores.setdefault((method, metric, "f1"), []).append(100 * score.fmeasure)
                scores.setdefault((method, metric, "precision"), []).append(100 * score.precision)
                scores.setdefault((method, metric, "recall"), []).append(100 * score.recall)
    return {key: np.array(values, dtype=float) for key, values in scores.items()}


def confidence_interval(values, videos):
    """95% interval of a mean, by bootstrap: how much would it move with other videos?

    We draw as many videos as we have, with replacement, compute the mean again, and
    repeat. The middle 95% of these means is the interval. Whole videos are drawn, not
    segments, because the segments of one lecture (same speaker, same topic) are alike.
    """
    names = np.unique(videos)
    totals = np.array([values[videos == name].sum() for name in names])
    counts = np.array([(videos == name).sum() for name in names])
    # Same seed at each call: every method is judged on the same draws of videos
    draws = np.random.default_rng(SEED).integers(len(names), size=(BOOTSTRAP_ROUNDS, len(names)))
    means = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])


# ---------- 3. Results ----------

def write_csv(scores):
    """The small table shown in the demo."""
    CSV_FILE.parent.mkdir(exist_ok=True)
    with open(CSV_FILE, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Method", *METRICS.values(), "Words"])
        for method in METHODS:
            f1_scores = [f"{scores[method, metric, 'f1'].mean():.1f}" for metric in METRICS]
            writer.writerow([method, *f1_scores, f"{scores[method, 'words'].mean():.0f}"])


def markdown_table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def f1_table(scores, videos):
    rows = []
    for method in METHODS:
        row = [method]
        for metric in METRICS:
            values = scores[method, metric, "f1"]
            low, high = confidence_interval(values, videos)
            row.append(f"{values.mean():.1f} [{low:.1f}, {high:.1f}]")
        rows.append(row)
    return markdown_table(["Method", *METRICS.values()], rows)


def precision_recall_table(scores):
    header = ["Method"] + [f"{name} {part}" for name in METRICS.values() for part in ("P", "R")]
    rows = [
        [method] + [f"{scores[method, metric, part].mean():.1f}"
                    for metric in METRICS for part in ("precision", "recall")]
        for method in METHODS
    ]
    return markdown_table(header, rows)


def length_table(scores, items):
    reference_words = np.mean([len(item["reference"].split()) for item in items])
    rows = [[method, f"{scores[method, 'words'].mean():.0f}"] for method in METHODS]
    return markdown_table(["", "Mean words"], [*rows, ["Reference", f"{reference_words:.0f}"]])


def difference_table(scores, videos):
    """Paired comparison: both methods summarized the same segments, so we subtract."""
    rows = []
    for method, other in COMPARISONS:
        for metric, name in METRICS.items():
            difference = scores[method, metric, "f1"] - scores[other, metric, "f1"]
            low, high = confidence_interval(difference, videos)
            verdict = "no" if low <= 0 <= high else "yes"
            rows.append([f"{method} minus {other}", name, f"{difference.mean():+.1f}",
                         f"[{low:+.1f}, {high:+.1f}]", verdict])
    return markdown_table(
        ["Comparison", "Metric", "Mean F1 difference", "95% interval", "Distinguishable from 0"], rows)


def write_report(scores, items, excluded):
    videos = np.array([item["video"] for item in items])
    segment_count = len(items) + sum(excluded.values())
    source_words = np.mean([sum(len(s["text"].split()) for s in item["sentences"]) for item in items])
    reasons = "\n".join(f"  - {count} excluded: {reason}" for reason, count in excluded.items())

    REPORT_FILE.write_text(f"""# ROUGE evaluation on VT-SSum

Generated by `src/evaluate.py`. The protocol was fixed before seeing any score.

## Sample

- Dataset: [VT-SSum](https://github.com/Dod-o/VT-SSum) (lectures from VideoLectures.NET),
  licence CC BY-NC-ND 4.0. No transcript text is reproduced here.
- {VIDEO_COUNT} videos drawn from the `test` folder with a fixed seed ({SEED}).
- {segment_count} segments in these videos:
  - **{len(items)} evaluated**, from {len(np.unique(videos))} of the videos
{reasons}
- An evaluated segment has {np.mean([len(item["sentences"]) for item in items]):.0f} sentences and \
{source_words:.0f} words on average after light cleaning.

## F1 scores (0 to 100), with 95% confidence intervals

{f1_table(scores, videos)}

Mean over the segments. Intervals: bootstrap over the videos, {BOOTSTRAP_ROUNDS} draws. Words are
stemmed. ROUGE-L is computed on the whole text, not sentence by sentence.

## Precision (P) and recall (R)

{precision_recall_table(scores)}

## Length

{length_table(scores, items)}

## Paired differences

Both methods summarize the same segments, so their scores are subtracted segment by segment.
This is more precise than comparing the two intervals of the first table. The comparisons
with "Random 3 sentences" were added after the first run; nothing else was changed.

{difference_table(scores, videos)}

"no" means that the interval contains 0: the difference may be due to the choice of videos.

## How to read this

- **The references favour extractive methods.** They are not written summaries. They are
  sentences of the transcript, chosen by the dataset authors because they match the text of
  the slides. TextRank and the two baselines copy whole sentences, so they can match
  a reference exactly. BART loses points when it rephrases, even if the meaning is right.
- **ROUGE measures word overlap, not quality.** It does not see whether a summary is
  correct, clear or pleasant to read.
- **Length matters.** A longer summary gains recall and loses precision, so read the F1
  scores together with the length table.
- The baselines give the scale: a method close to "Random 3 sentences" has not
  shown on this data that it finds the important sentences.
- The sample is small. The transcripts and the segments come from the dataset, not from
  Whisper and TextTiling, so this evaluates the summarizers and not the whole pipeline.
""", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Loading {VIDEO_COUNT} videos of VT-SSum...", flush=True)
    items, excluded = select_items(load_videos())
    print(f"{len(items)} segments kept, excluded: {excluded}", flush=True)

    scores = score_items(items)
    write_csv(scores)
    write_report(scores, items, excluded)
    print("\n" + REPORT_FILE.read_text(encoding="utf-8"))
    print(f"Written: {CSV_FILE}\nWritten: {REPORT_FILE}")


if __name__ == "__main__":
    main()
