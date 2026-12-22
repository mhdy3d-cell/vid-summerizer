"""Chapters: cut the lecture where the topic changes (NLTK TextTiling), then title each chapter.

How TextTiling works (simple counting, no training):
1. The text is cut into pseudo-sentences of w = 20 words.
2. At every gap between two pseudo-sentences, the k = 10 pseudo-sentences before
   the gap are compared with the 10 after it: cosine similarity of their word counts.
3. Same topic -> same words -> high similarity. Topic change -> the curve dips.
4. The deep dips become boundaries, moved to the nearest blank line of the text.

Whisper gives no blank lines, so we create them: every N sentences form a paragraph.
N only decides where a cut may land, not how the words are compared.

Run: python src/segment.py [transcript.json]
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

PSEUDO_SENTENCE_WORDS = 20  # w, the NLTK default
BLOCK_SIZE = 10  # k, the NLTK default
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


def cut_into_tiles(text):
    """Run TextTiling. A text too short to be compared stays in one piece."""
    # NLTK raises an error with fewer than 4 pseudo-sentences or no usable blank line.
    too_few_words = len(text.split()) <= 3 * PSEUDO_SENTENCE_WORDS
    no_paragraph_break = text.rfind("\n\n") < MIN_BREAK_POSITION
    if too_few_words or no_paragraph_break:
        return [text]
    tokenizer = TextTilingTokenizer(
        w=PSEUDO_SENTENCE_WORDS, k=BLOCK_SIZE, stopwords=load_stopwords()
    )
    return tokenizer.tokenize(text)


def group_sentences(sentences, sentences_per_paragraph):
    """Return one list of sentence indices per chapter."""
    if not sentences:
        return []
    tiles = cut_into_tiles(build_tiling_text(sentences, sentences_per_paragraph))

    groups = []
    position = 0
    for i, tile in enumerate(tiles):
        # Tiles are whole paragraphs, so we count paragraphs to find the sentences again.
        # NLTK cuts just BEFORE a blank line: every tile except the first starts with one.
        paragraph_count = tile.count("\n\n") + (1 if i == 0 else 0)
        end = position + paragraph_count * sentences_per_paragraph
        groups.append([s["index"] for s in sentences[position:end]])
        position = end
    return groups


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

EXAMPLE = """
Plants turn sunlight into food, and this process is called photosynthesis.
It happens inside the leaf, in small green structures called chloroplasts.
The chloroplasts contain chlorophyll, a pigment that absorbs red and blue light.
When light hits the leaf, the pigment captures energy and water molecules are split.
The plant releases oxygen and stores the energy for later.
Then carbon dioxide enters the leaf through small pores called stomata.
An enzyme attaches the carbon dioxide to a sugar molecule.
After several steps the plant obtains glucose, which it stores as starch.
On a dry day the leaf closes its stomata to save water, and photosynthesis slows down.
So a leaf needs light, water and carbon dioxide to make sugar.
Now let's talk about the Roman empire and how it governed so many people.
Rome began as a small city, and for centuries it was a republic led by the senate.
The army conquered new provinces, and the generals became more powerful than the senate.
Caesar started a civil war, and after his death Augustus became the first emperor.
The emperor kept the senate, but he held the real power over the army.
Each province had a governor who collected taxes and judged disputes.
Roads let the legions march quickly from one province to another.
Cities in the provinces copied Rome, with a forum, baths and temples.
Later the empire was split, and the western provinces fell to invading kings.
The eastern empire survived for another thousand years with Roman law.
"""


def example_segments():
    """The small example in Whisper format, one segment every 6 seconds."""
    lines = EXAMPLE.strip().splitlines()
    return [{"start": 6.0 * i, "end": 6.0 * (i + 1), "text": line} for i, line in enumerate(lines)]


def main():
    from preprocess import heavy_preprocess, split_sentences  # spaCy is only needed here

    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as file:
            segments = json.load(file)["segments"]
    else:
        segments = example_segments()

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
