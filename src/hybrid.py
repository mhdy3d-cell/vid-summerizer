"""Hybrid: extract, then abstract. TextRank picks sentences, BART rewrites only those.

The idea: TextRank removes the less central sentences of a chapter (greetings, asides),
so BART has less noise to read. The same principle is used by Kreager (TextRank, then
the LED model); we apply it chapter by chapter with BART.

BART receives the original light-cleaned sentences. The lemmas are only used by TextRank
to choose them.

Run: python src/hybrid.py cache/transcripts/<transcript>.json
"""

import json
import sys

from bart_summarizer import bart_summarize, write_overview
from textrank import pick_sentences

# TextRank alone keeps 3 sentences, but the hybrid gives BART more, to leave it something
# to compress. Measured on the 7 chapters of the MIT lecture (one video only):
#
#   sentences given to BART | words in -> out | sentences copied from the input
#            3              |   473 -> 267    |  11 of 16  (one chapter: nothing removed)
#            5              |   712 -> 312    |  14 of 20
#            6              |   849 -> 306    |  16 of 22
#            8              |  1019 -> 327    |  20 of 24
#
# With 3, BART keeps more than half of the words. From 5 to 8 the summary stays about
# 45 words long, so more input only means more compression, but 8 is nearly half of all
# the sentences and TextRank no longer selects much. 6 is about a third of the lecture,
# close to the 30% kept by Kreager. 5 and 6 are close, and BART copies a lot in all cases.
SENTENCES_FOR_BART = 6


def hybrid_summary(chapter, sentences, processed, count=SENTENCES_FOR_BART):
    """TextRank picks `count` sentences of the chapter, BART summarizes them."""
    picked = pick_sentences(chapter, processed, count)
    return bart_summarize(" ".join(sentences[i]["text"] for i in picked))


# ---------- Demonstration ----------

def main():
    from preprocess import heavy_preprocess, split_sentences  # only needed here
    from segment import format_time, make_chapters

    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")
    with open(sys.argv[1], encoding="utf-8") as file:
        segments = json.load(file)["segments"]

    sentences = split_sentences(segments)
    processed = heavy_preprocess(sentences)
    summaries = []
    for chapter in make_chapters(sentences, processed):
        summary = hybrid_summary(chapter, sentences, processed)
        summaries.append(summary)
        picked = pick_sentences(chapter, processed, SENTENCES_FOR_BART)
        words_in = sum(len(sentences[i]["text"].split()) for i in picked)
        print(f"\n{format_time(chapter['start'])}  {chapter['title']}")
        print(f"  {len(picked)} of {len(chapter['sentence_indices'])} sentences, "
              f"{words_in} words -> {len(summary.split())} words")
        print(f"  {summary}")
    print(f"\nOVERVIEW\n  {write_overview(summaries)}")


if __name__ == "__main__":
    main()
