"""Sentence segmentation, then heavy preprocessing (POS, lemmas, stopwords) with spaCy.

The heavy version is only used to SCORE sentences (TextRank, keywords). Each
processed sentence keeps the index of its original sentence, and the original is
what we print: this is the readability rule.
"""

from bisect import bisect_right
from functools import lru_cache

import spacy

from clean import clean_text

# Parts of speech that carry the topic of a sentence.
KEYWORD_POS = {"NOUN", "PROPN", "ADJ"}


@lru_cache(maxsize=1)
def load_spacy():
    """Load the small English model once (named entities are not needed)."""
    return spacy.load("en_core_web_sm", exclude=["ner"])


def split_sentences(segments):
    """Turn Whisper segments into sentences: [{"index", "start", "text"}].

    Whisper cuts on pauses, not on sentences, so we join the cleaned segments and
    let spaCy find the sentences. We remember at which character each segment
    begins, which gives back the time of a sentence without writing any timestamp
    in the text.
    """
    full_text = ""
    segment_offsets = []  # position of each segment's first character in full_text
    segment_starts = []   # start time of the same segment, in seconds
    for segment in segments:
        text = clean_text(segment["text"])
        if not text:
            continue
        if full_text:
            full_text += " "
        segment_offsets.append(len(full_text))
        segment_starts.append(segment["start"])
        full_text += text

    sentences = []
    for sentence in load_spacy()(full_text).sents:
        # Second cleaning: some noise only appears once the segments are joined, such as
        # "of the" + "the model", or ", you know," cut in two by a segment border.
        text = clean_text(sentence.text)
        if not text:
            continue
        # The last segment that begins at or before the sentence contains its start.
        position = bisect_right(segment_offsets, sentence.start_char) - 1
        sentences.append(
            {"index": len(sentences), "start": segment_starts[position], "text": text}
        )
    return sentences


def is_content_token(token):
    """True for a word that carries meaning: not punctuation, not a stopword."""
    has_letter_or_digit = any(character.isalnum() for character in token.text)
    # "having" is not in the stopword list but its lemma "have" is: check both.
    lemma_is_stopword = token.vocab[token.lemma_.lower()].is_stop
    return has_letter_or_digit and not token.is_stop and not lemma_is_stopword


def heavy_preprocess(sentences):
    """POS tags + lemmas in one spaCy pass, then stopwords and punctuation out.

    The parser is switched off: the sentences are already split and must not be
    split again, so there is exactly one result per sentence, with the same index.
    """
    texts = [sentence["text"] for sentence in sentences]
    processed = []
    for sentence, doc in zip(sentences, load_spacy().pipe(texts, disable=["parser"])):
        content = [token for token in doc if is_content_token(token)]
        processed.append({
            "index": sentence["index"],
            "tokens": [
                {"text": token.text, "lemma": token.lemma_, "pos": token.pos_}
                for token in doc
            ],
            "lemmas": [token.lemma_.lower() for token in content],
            "keywords": [
                token.lemma_.lower() for token in content if token.pos_ in KEYWORD_POS
            ],
        })
    return processed


if __name__ == "__main__":
    # Three Whisper-like segments: the first sentence runs over two of them.
    example_segments = [
        {"start": 0.0, "end": 4.2, "text": " [Music] Um, so the neural networks are, uh, learning the"},
        {"start": 4.2, "end": 8.9, "text": " the hidden patterns in these images. You know, that's the main idea."},
        {"start": 8.9, "end": 12.5, "text": " Then we we compute the gradients of the loss."},
    ]
    sentences = split_sentences(example_segments)
    processed = heavy_preprocess(sentences)

    print("WHISPER SEGMENTS")
    for segment in example_segments:
        print(f"  {segment['start']:5.1f}s {segment['text']}")
    print("\nSENTENCES (cleaned, with the start time of their segment)")
    for sentence in sentences:
        print(f"  [{sentence['index']}] {sentence['start']:5.1f}s  {sentence['text']}")

    first = processed[0]
    print("\nSENTENCE 0 AT EACH STAGE")
    print("  raw               :", " |".join(s["text"] for s in example_segments[:2]))
    print("  cleaned           :", sentences[0]["text"])
    print("  tokens with POS   :", " ".join(f"{t['text']}/{t['pos']}" for t in first["tokens"]))
    print("  lemmas            :", " ".join(t["lemma"] for t in first["tokens"]))
    print("  without stopwords :", " ".join(first["lemmas"]))
    print("  keywords          :", " ".join(first["keywords"]))
