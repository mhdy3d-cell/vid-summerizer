"""TextRank: extractive summary of a chapter, our own version on a networkx graph.

The idea (Mihalcea and Tarau, 2004), with no training:
1. Every sentence of the chapter is a node.
2. Two sentences that share lemmas are linked. The edge weight is their similarity:
   number of shared lemmas / (log|Si| + log|Sj|), where |S| is the number of lemmas.
3. PageRank runs on this graph: a sentence is important if it is similar to many
   sentences that are important themselves.
4. The best 3 sentences, put back in their original order, are the summary.

The lemmas are only used for the scores. We print the original sentences.

Run: python src/textrank.py cache/transcripts/<transcript>.json
"""

import json
import sys
from itertools import combinations
from math import log

import networkx as nx


def similarity(lemmas_a, lemmas_b):
    """Overlap of two sets of lemmas, divided by the logs of their sizes.

    The logs keep long sentences from winning only because they contain more words.
    """
    log_sizes = log(len(lemmas_a) or 1) + log(len(lemmas_b) or 1)
    if log_sizes == 0:  # both sentences have 0 or 1 lemma: the formula would divide by zero
        return 0.0
    return len(lemmas_a & lemmas_b) / log_sizes


def build_graph(processed):
    """One node per sentence, one weighted edge per pair of sentences sharing a lemma."""
    # Sets, not counts: as in the paper, a sentence is the set of its words. Speakers
    # repeat themselves, and saying "project" three times is not three things in common.
    lemma_sets = {sentence["index"]: set(sentence["lemmas"]) for sentence in processed}

    graph = nx.Graph()
    graph.add_nodes_from(lemma_sets)  # also the sentences that will have no edge
    for a, b in combinations(lemma_sets, 2):
        weight = similarity(lemma_sets[a], lemma_sets[b])
        if weight > 0:
            graph.add_edge(a, b, weight=weight)
    return graph


def rank_sentences(processed):
    """PageRank score of each sentence: {index: score}. The scores add up to 1.

    A sentence without any edge only gets the small score that PageRank gives to every
    node. If there is no edge at all, every sentence gets the same score.
    """
    return nx.pagerank(build_graph(processed), weight="weight")


def pick_sentences(chapter, processed, count=3):
    """Indices of the best sentences of a chapter, in their original order."""
    indices = chapter["sentence_indices"]
    if len(indices) <= count:
        return list(indices)
    scores = rank_sentences([processed[i] for i in indices])
    # Rounding hides tiny floating-point differences. On a tie, the first sentence wins.
    best_first = sorted(indices, key=lambda i: (-round(scores[i], 9), i))
    return sorted(best_first[:count])


def textrank_summary(chapter, sentences, processed, count=3):
    """The picked sentences, in their original readable form."""
    return " ".join(sentences[i]["text"] for i in pick_sentences(chapter, processed, count))


# ---------- Demonstration ----------

def show_strongest_edges(chapter, sentences, processed, count=5):
    """Print the most similar pairs of sentences, with the lemmas that link them."""
    graph = build_graph([processed[i] for i in chapter["sentence_indices"]])
    print(f"Graph of chapter 1: {graph.number_of_nodes()} sentences, {graph.number_of_edges()} edges")
    edges = sorted(graph.edges(data="weight"), key=lambda edge: -edge[2])
    for a, b, weight in edges[:count]:
        shared = sorted(set(processed[a]["lemmas"]) & set(processed[b]["lemmas"]))
        print(f"\n  weight {weight:.2f}, shared lemmas: {', '.join(shared)}")
        print(f"    [{a}] {sentences[a]['text']}")
        print(f"    [{b}] {sentences[b]['text']}")


def main():
    from preprocess import heavy_preprocess, split_sentences  # only needed here
    from segment import format_time, make_chapters

    if len(sys.argv) < 2:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as file:
        segments = json.load(file)["segments"]

    sentences = split_sentences(segments)
    processed = heavy_preprocess(sentences)
    chapters = make_chapters(sentences, processed)

    if chapters:
        show_strongest_edges(chapters[0], sentences, processed)
    for chapter in chapters:
        indices = chapter["sentence_indices"]
        scores = rank_sentences([processed[i] for i in indices])
        print(f"\n{format_time(chapter['start'])}  {chapter['title']}  ({len(indices)} sentences)")
        for i in pick_sentences(chapter, processed):
            print(f"  {format_time(sentences[i]['start'])}  score {scores[i]:.3f}  {sentences[i]['text']}")


if __name__ == "__main__":
    main()
