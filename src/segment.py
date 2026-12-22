"""Chapters: cut the lecture where the topic changes (NLTK TextTiling), then title each chapter.

How TextTiling works (simple counting, no training):
1. The text is cut into pseudo-sentences of w = 75 words.
2. At every gap between two pseudo-sentences, the k = 5 pseudo-sentences before
   the gap are compared with the 5 after it: cosine similarity of their word counts.
3. Same topic -> same words -> high similarity. Topic change -> the curve dips.
4. The deep dips become boundaries, moved to the nearest blank line of the text.

Whisper gives no blank lines, so we create them: every N sentences form a paragraph.
N only decides where a cut may land, not how the words are compared.

Run: python src/segment.py cache/transcripts/<transcript>.json
"""

import json
import os
import re
import sys
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import TextTilingTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer

# The NLTK defaults (w=20, k=10) cut a 13-minute lecture into 16 chapters. Larger blocks
# give about 2 minutes per chapter (measurements in docs/report_notes.md).
PSEUDO_SENTENCE_WORDS = 75  # w
BLOCK_SIZE = 5  # k
MIN_BREAK_POSITION = 100  # NLTK ignores a blank line closer than 100 characters to the last one
TITLE_WORDS = 4

# Nouns and adjectives of everyday speech that say nothing about the topic. spaCy does not
# count them as stopwords, so we keep them out of the titles ourselves.
EMPTY_WORDS = set(
    "thing stuff lot bit kind sort couple way today day ok okay yeah"
    " able good bad new big little different important".split()
)


# ---------- 1. TextTiling ----------

def load_stopwords():
    """English stopwords from NLTK, downloaded the first time only."""
    try:
        return stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return stopwords.words("english")


def build_tiling_text(sentences, sentences_per_paragraph):
    """Join the sentences into paragraphs separated by blank lines.

    Only lowercase words are kept. NLTK counts "don't" as two words when it compares
    blocks but as one word when it places the cut, so on a long transcript the cuts
    would slide away from the real topic change. With plain words both counts agree.
    """
    paragraphs = []
    for i in range(0, len(sentences), sentences_per_paragraph):
        group = sentences[i:i + sentences_per_paragraph]
        words = re.findall(r"[a-z]+", " ".join(s["text"] for s in group).lower())
        paragraphs.append(" ".join(words))
    return "\n\n".join(paragraphs)


def find_topic_changes(text):
    """Run TextTiling and return the topic changes, as numbers of words from the start."""
    # NLTK raises an error with fewer than 4 pseudo-sentences or no usable blank line:
    # a text that short stays in one piece.
    too_few_words = len(text.split()) <= 3 * PSEUDO_SENTENCE_WORDS
    no_paragraph_break = text.rfind("\n\n") < MIN_BREAK_POSITION
    if too_few_words or no_paragraph_break:
        return []
    # demo_mode returns the decision for every gap (1 = topic change) instead of the cut
    # text. We need it because NLTK places its cuts one pseudo-sentence too early.
    tokenizer = TextTilingTokenizer(
        w=PSEUDO_SENTENCE_WORDS, k=BLOCK_SIZE, stopwords=load_stopwords(), demo_mode=True
    )
    decisions = tokenizer.tokenize(text)[-1]
    # Gap 0 is after the first pseudo-sentence, so gap i is after (i + 1) * w words.
    return [(i + 1) * PSEUDO_SENTENCE_WORDS for i, cut in enumerate(decisions) if cut]


def group_sentences(sentences, sentences_per_paragraph):
    """Return one list of sentence indices per chapter."""
    if not sentences:
        return []
    text = build_tiling_text(sentences, sentences_per_paragraph)

    # Position of each paragraph limit, as {number of words before it: first sentence after it}
    limits = {}
    words_before = 0
    for number, paragraph in enumerate(text.split("\n\n")):
        if words_before > 0:
            limits.setdefault(words_before, number * sentences_per_paragraph)
        words_before += len(paragraph.split())

    # A chapter can only start with a paragraph, so each cut moves to the nearest limit.
    starts = {0}
    for change in find_topic_changes(text):
        nearest = min(limits, key=lambda position: abs(position - change))
        starts.add(limits[nearest])
    starts = sorted(starts)
    ends = starts[1:] + [len(sentences)]
    return [list(range(start, end)) for start, end in zip(starts, ends)]


# ---------- 2. Titles ----------

def too_similar(word, other):
    """True for words like volcano / volcanic: same first 5 letters, or one starts the other."""
    shared = os.path.commonprefix([word, other])
    return len(shared) >= min(5, len(word), len(other))


def most_common_forms(processed):
    """Map each lemma to the form said most often: "datum" -> "data"."""
    forms = {}
    for sentence in processed:
        for token in sentence["tokens"]:
            forms.setdefault(token["lemma"].lower(), Counter())[token["text"].lower()] += 1
    return {lemma: counter.most_common(1)[0][0] for lemma, counter in forms.items()}


def make_titles(groups, processed):
    """Title of each chapter = its 4 best keywords by TF-IDF.

    Each chapter is one document. TF-IDF favours words that are frequent in this
    chapter but rare in the others, so they describe what is special about it.
    """
    documents = [
        [word for i in group for word in processed[i]["keywords"] if word not in EMPTY_WORDS]
        for group in groups
    ]
    if not any(documents):
        return [f"Chapter {number}" for number in range(1, len(groups) + 1)]

    # The keywords are already tokenized, so the analyzer returns them unchanged.
    vectorizer = TfidfVectorizer(analyzer=lambda keywords: keywords)
    scores = vectorizer.fit_transform(documents).toarray()
    column = vectorizer.vocabulary_
    spoken_form = most_common_forms(processed)

    titles = []
    for number, (keywords, row) in enumerate(zip(documents, scores), start=1):
        # dict.fromkeys removes repeats but keeps the order: on a tie, the word said first wins.
        ranked = sorted(dict.fromkeys(keywords), key=lambda word: -row[column[word]])
        chosen = []
        for word in ranked:
            if len(chosen) < TITLE_WORDS and not any(too_similar(word, c) for c in chosen):
                chosen.append(word)
        title = ", ".join(spoken_form[word].capitalize() for word in chosen)
        titles.append(title or f"Chapter {number}")
    return titles


# ---------- 3. Chapters ----------

def make_chapters(sentences, processed, sentences_per_paragraph=5):
    """Split the lecture into titled chapters that cover every sentence exactly once."""
    groups = group_sentences(sentences, sentences_per_paragraph)
    titles = make_titles(groups, processed)
    return [
        {
            "index": i,
            "title": title,
            "start": sentences[group[0]]["start"],
            "sentence_indices": group,
        }
        for i, (group, title) in enumerate(zip(groups, titles))
    ]


# ---------- 4. Experiment for the report: 1 vs 5 sentences per paragraph ----------

def format_time(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


def compare_paragraph_sizes(sentences, processed):
    """Run TextTiling with 1 and 5 sentences per paragraph, print and return the numbers."""
    results = []
    for size in (1, 5):
        chapters = make_chapters(sentences, processed, sentences_per_paragraph=size)
        lengths = [len(c["sentence_indices"]) for c in chapters] or [0]
        # We only know when sentences start, so the lecture "ends" at its last sentence.
        total_time = sentences[-1]["start"] - sentences[0]["start"] if sentences else 0.0
        results.append({
            "sentences_per_paragraph": size,
            "chapters": len(chapters),
            "mean_sentences": sum(lengths) / len(lengths),
            "min_sentences": min(lengths),
            "max_sentences": max(lengths),
            "mean_duration": total_time / len(lengths),
            "cuts": [c["start"] for c in chapters[1:]],
        })

    print("sent./paragraph | chapters | sentences per chapter: mean  min  max | mean duration")
    for r in results:
        print(
            f"{r['sentences_per_paragraph']:>15} | {r['chapters']:>8} | "
            f"{r['mean_sentences']:>27.1f} {r['min_sentences']:>4} {r['max_sentences']:>4} | "
            f"{format_time(r['mean_duration']):>13}"
        )
    for r in results:
        cuts = " ".join(format_time(cut) for cut in r["cuts"]) or "none"
        print(f"cuts with {r['sentences_per_paragraph']}: {cuts}")
    return results


# ---------- Demonstration ----------

def main():
    from preprocess import heavy_preprocess, split_sentences  # spaCy is only needed here

    if len(sys.argv) < 2:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as file:
        segments = json.load(file)["segments"]

    sentences = split_sentences(segments)
    processed = heavy_preprocess(sentences)

    print("Experiment: 1 vs 5 sentences per paragraph")
    compare_paragraph_sizes(sentences, processed)

    print("\nChapters (5 sentences per paragraph)")
    for chapter in make_chapters(sentences, processed):
        count = len(chapter["sentence_indices"])
        print(f"{format_time(chapter['start'])}  {chapter['title']}  ({count} sentences)")


if __name__ == "__main__":
    main()
