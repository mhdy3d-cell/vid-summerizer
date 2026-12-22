"""BART: abstractive summary of a chapter. The model writes new sentences.

The idea, with no training on our side:
1. BART reads the whole text (encoder), then writes a summary word by word (decoder).
   facebook/bart-large-cnn was fine-tuned by its authors on CNN / Daily Mail news.
2. It has its own tokenizer and needs natural sentences, so it gets the light-cleaned
   text: no lemmas, no stopword removal.
3. It reads at most 1,024 tokens at once. Our chapters are the pieces it reads, and a
   longer chapter is split between two sentences.

Being abstractive, BART can also write something the speaker never said.

Run: python src/bart_summarizer.py cache/transcripts/<transcript>.json
"""

import hashlib
import json
import re
import sys
from functools import lru_cache
from math import ceil
from pathlib import Path

from transcribe import save_json

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "bart"
MODEL_NAME = "facebook/bart-large-cnn"
MAX_INPUT_TOKENS = 1024  # the limit of the model, with its 2 special tokens <s> and </s>

# A shorter text (2 or 3 spoken sentences) is returned unchanged. When we forced BART on
# such texts it only copied or reordered them, sometimes with the end missing
# ("My name is Nick Rober." -> "Nick Rober is"). It starts to compress at about 50 words.
MIN_WORDS_TO_SUMMARIZE = 50

# Summary length in tokens (about 0.8 word each). 56 and 142 are the values the model was
# tuned with. On a short text, forcing 56 tokens would push BART to add things, so the
# minimum is at most a quarter of the input, and the maximum is at most the input itself.
# A tighter maximum does not make BART more concise, it cuts the last sentence in two.
MIN_SUMMARY_TOKENS = 56
MAX_SUMMARY_TOKENS = 142
MIN_SUMMARY_SHARE = 0.25
# In transformers 5, min_length and max_length count every token written by the decoder,
# with its 3 special ones (start, <s>, </s>). They do not count the input text.
SPECIAL_TOKENS = 3

# Beam search: keep the 4 best unfinished summaries at every word instead of only one.
# Nothing is drawn at random, so the same text always gives the same summary.
GENERATION = {
    "num_beams": 4,
    "do_sample": False,
    "length_penalty": 2.0,      # above 1: prefers longer summaries
    # Never writes the same 5 tokens twice: protects against loops. The usual value for
    # this model is 3, but then it cannot write "-term milestones" twice in a summary and
    # avoids the rule with broken words such as "Long- term" or "keep inmind".
    "no_repeat_ngram_size": 5,
    "early_stopping": True,     # stops when 4 complete summaries are found
}


# BART favours the beginning of what it reads. Given all the chapter summaries at once, it
# never spoke about the end of the lecture, so the overview is written in 3 parts.
OVERVIEW_PARTS = 3  # beginning, middle, end


# ---------- 1. The model ----------

@lru_cache(maxsize=1)
def load_bart():
    """Load the tokenizer and the model once (1.6 GB, downloaded the first time)."""
    import torch  # slow to import, and useless when the summary is in the cache
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    # Half precision (16-bit numbers) takes half the memory and is faster on a GPU
    has_gpu = torch.cuda.is_available()
    precision = torch.float16 if has_gpu else torch.float32

    def load(only_from_disk):
        options = {"local_files_only": only_from_disk}
        return (
            AutoTokenizer.from_pretrained(MODEL_NAME, **options),
            AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, dtype=precision, **options),
        )

    # From the disk first: without internet, Hugging Face retries for more than a minute
    try:
        tokenizer, model = load(only_from_disk=True)
    except OSError:
        tokenizer, model = load(only_from_disk=False)

    if not has_gpu:
        print("NOTICE: no GPU found, BART runs on the CPU, this will be slower.")
        return tokenizer, model
    try:
        model.to("cuda")
    except RuntimeError as error:
        move_to_cpu(model, error)
    return tokenizer, model


def move_to_cpu(model, error):
    """The GPU failed (often: not enough memory). The model stays on the CPU afterwards."""
    print(f"NOTICE: the GPU could not be used ({error}).")
    print("NOTICE: BART uses the CPU instead, this will be slower.")
    model.to("cpu").float()  # full precision: 16-bit numbers are slow on a CPU


def length_limits(input_tokens):
    """Shortest and longest summary allowed for an input of this length, in tokens."""
    shortest = min(MIN_SUMMARY_TOKENS, int(input_tokens * MIN_SUMMARY_SHARE))
    longest = min(MAX_SUMMARY_TOKENS, input_tokens + SPECIAL_TOKENS)
    return shortest, longest


def generate_summary(token_ids, tokenizer, model):
    """Summarize one piece of text that fits in the model."""
    import torch

    shortest, longest = length_limits(len(token_ids))
    inputs = torch.tensor([[tokenizer.bos_token_id, *token_ids, tokenizer.eos_token_id]])

    def run():
        return model.generate(
            input_ids=inputs.to(model.device),
            attention_mask=torch.ones_like(inputs).to(model.device),
            min_length=shortest,
            max_length=longest,
            **GENERATION,
        )

    try:
        output = run()
    except RuntimeError as error:
        if model.device.type == "cpu":
            raise
        move_to_cpu(model, error)
        output = run()
    return tokenizer.decode(output[0], skip_special_tokens=True)


# ---------- 2. Any text -> summary ----------

def split_into_pieces(text, tokenizer):
    """Cut a text into lists of tokens that BART can read, between two sentences."""
    limit = MAX_INPUT_TOKENS - 2  # room for <s> and </s>
    sentences = [text]
    if len(tokenizer.encode(" " + text, add_special_tokens=False)) > limit:
        from preprocess import load_spacy  # the same sentence splitter everywhere

        sentences = [sentence.text for sentence in load_spacy()(text).sents]
    encoded = [tokenizer.encode(" " + s.strip(), add_special_tokens=False) for s in sentences]

    # Pieces of similar length: 1,100 tokens become 550 + 550, not 1,022 + 78
    total = sum(len(tokens) for tokens in encoded)
    piece_count = ceil(total / limit)
    target = total / piece_count

    pieces = [[]]
    for tokens in encoded:
        # A single sentence above the limit has to be cut inside, every `limit` tokens
        for start in range(0, len(tokens), limit):
            part = tokens[start:start + limit]
            if len(pieces[-1]) >= target or len(pieces[-1]) + len(part) > limit:
                pieces.append([])
            pieces[-1] += part
    return pieces


def is_too_short(text):
    return len(text.split()) < MIN_WORDS_TO_SUMMARIZE


def fix_spacing(text):
    """BART learned from news files written "like this ." : remove the extra spaces."""
    text = re.sub(r"\s+([.,;:!?])(?=\s|$)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def cache_path(text):
    """The file name changes if the text, the model or any setting changes."""
    settings = {
        **GENERATION,
        "length": [MIN_SUMMARY_TOKENS, MAX_SUMMARY_TOKENS, MIN_SUMMARY_SHARE],
        "max_input_tokens": MAX_INPUT_TOKENS,
        "min_words": MIN_WORDS_TO_SUMMARIZE,
    }
    key = json.dumps([MODEL_NAME, settings, text], sort_keys=True)
    return CACHE_DIR / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]}.json"


def bart_summarize(text):
    """Summarize a light-cleaned text of any length."""
    text = text.strip()
    if is_too_short(text):
        return text

    # BART is slow, so each text is summarized only once
    cache_file = cache_path(text)
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))["summary"]

    tokenizer, model = load_bart()
    summaries = []
    for piece in split_into_pieces(text, tokenizer):
        piece_text = tokenizer.decode(piece)
        if is_too_short(piece_text):  # a few words left at the end
            summaries.append(piece_text)
        else:
            summaries.append(generate_summary(piece, tokenizer, model))
    summary = fix_spacing(" ".join(summaries))

    save_json({"model": MODEL_NAME, "text": text, "summary": summary}, cache_file)
    return summary


# ---------- 3. Chapter and overview ----------

def bart_summary(chapter, sentences):
    """Summary of one chapter: BART reads all of its sentences."""
    return bart_summarize(" ".join(sentences[i]["text"] for i in chapter["sentence_indices"]))


def write_overview(chapter_summaries):
    """Short overview of the whole lecture: BART summarizes the chapter summaries.

    The beginning, the middle and the end are summarized separately, then joined.
    """
    count = len(chapter_summaries)
    parts = []
    for part in range(OVERVIEW_PARTS):
        start = part * count // OVERVIEW_PARTS
        end = (part + 1) * count // OVERVIEW_PARTS
        parts.append(bart_summarize(" ".join(chapter_summaries[start:end])))
    return " ".join(part for part in parts if part)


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
    summaries = []
    for chapter in make_chapters(sentences, heavy_preprocess(sentences)):
        summary = bart_summary(chapter, sentences)
        summaries.append(summary)
        words_in = sum(len(sentences[i]["text"].split()) for i in chapter["sentence_indices"])
        print(f"\n{format_time(chapter['start'])}  {chapter['title']}")
        print(f"  {words_in} words -> {len(summary.split())} words")
        print(f"  {summary}")
    print(f"\nOVERVIEW\n  {write_overview(summaries)}")


if __name__ == "__main__":
    main()
