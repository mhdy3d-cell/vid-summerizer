"""Light cleaning of the spoken transcript with regular expressions.

Speech is noisy: hesitations, stutters, sound tags. We remove that noise but keep
normal, full sentences, because BART and the reader both need natural text.
(No lemmas and no stopword removal here: that is the heavy track, preprocess.py.)
"""

import re

# ---------------------------------------------------------------- 1. sound tags
# [Music], [Applause], [BLANK_AUDIO]. Letters only, so "[0, 1]" and "x[i]" survive.
SQUARE_TAG = re.compile(r"(?<!\w)\[[A-Za-z_ ]{3,}\]")

# (applause), (audience laughing). Only known sounds: real parentheses must survive.
ROUND_TAG = re.compile(
    r"\((?:(?:audience|students|crowd|upbeat|soft|gentle) )?"
    r"(?:applause|applauding|laughter|laughs|laughing|music|silence|inaudible"
    r"|coughs|coughing|sighs)\)",
    re.IGNORECASE,
)

# ------------------------------------------------------- 2. and 3. filler words
# Where a sentence can begin: start of the text, after . ! ? (not "..."), or
# just after an opening quote or parenthesis.
SENTENCE_START = r"""(^\s*|(?<!\.)[.!?]\s+|["“(])"""

# "like" is a verb, not a filler, in "comment, like, and subscribe".
LIKE = r"ike(?!,\s+(?:and|or|share|subscribe)\b)"

# "You know, the model..." / "Like, we could..." at the start of a sentence.
OPENING_PHRASE = re.compile(SENTENCE_START + rf"(You know|L{LIKE}),\s*(\w?)")

# The comma before a filler goes away with it: "we, uh, want" -> "we want".
# It stays after a number ("in 1990, um, 500 people") and after "know"
# ("as you know, um, the loss"), where losing it would change the meaning.
COMMA_BEFORE = r"(?<!\d)(?<!know),"

# ", you know," and ", like," need a comma on BOTH sides, so "you know the answer"
# and "looks like" are never touched.
MIDDLE_PHRASE = re.compile(rf"(?:{COMMA_BEFORE}|(?<=,))\s*(?:you know|l{LIKE}),")

# um, umm, uh, uhm, erm, euh as whole words. "uh-huh" and "uh-oh" have a meaning,
# and capitals such as "UM" are acronyms, so both are kept.
HESITATION = r"(?<![\w'’-])(?:[Uu]h+m*|[Uu]m+|[Ee]rm+|[Ee]uh+)(?!['’-]?\w)"

# One or more hesitations opening a sentence, with the punctuation that follows them.
OPENING_HESITATION = re.compile(
    SENTENCE_START + rf"((?:{HESITATION}(?:[\s,!?…—–]|\.{{2,}}|[.-](?!\w))*)+)(\w?)"
)

# A hesitation anywhere else, with its own commas.
MIDDLE_HESITATION = re.compile(rf"(?:{COMMA_BEFORE})?\s*{HESITATION}(?:[,…—–]|\.{{2,}})?")

# ------------------------------------------------------------ 4. repeated words
# Doubles that can be correct English, emphasis, or numbers read aloud.
LEGITIMATE_DOUBLES = (
    "that|had|her|very|really|no|blah|log"
    "|zero|one|two|three|four|five|six|seven|eight|nine"
)

# "the the" -> "the". \1 means "the same word again". Digits ("0 0 1") and single
# letters ("A A transpose") are not matched, except the words "a" and "I".
REPEATED_WORD = re.compile(
    rf"(?<![\w'’-])(?!(?:{LEGITIMATE_DOUBLES})\b)"
    r"([a-z]+['’][a-z]+|[a-z]{2,}|(?-i:a|I))(?:\s+\1)+(?!-?\w)",
    re.IGNORECASE,
)

# "the, the" -> "the". Only for small words, because a comma repeat is often
# correct: "if you run it, it works", "very, very good".
REPEATED_WITH_COMMA = re.compile(
    r"(?<![\w'’-])(the|an|and|of|we|I)(?:,\s+\1)+(?!-?\w)", re.IGNORECASE
)

# -------------------------------------------------- 5. punctuation and spacing
# A full stop left alone after a removed tag: "Thanks. [Applause]. Next".
ORPHAN_PERIOD = re.compile(r"(?:^|(?<=[.!?]))\s+\.(?=\s|$)")

# A comma directly followed by other punctuation: ", ," or ", ."
USELESS_COMMA = re.compile(r",\s*(?=[,;:!?]|\.(?!\w))")

# "word ," -> "word,". Leaves " .5", " .NET" and " != " alone.
SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+(?=[,;:!?](?!=)|\.(?!\w))")

LEADING_COMMA = re.compile(r"^[\s,]+")
WHITESPACE = re.compile(r"\s+")


def drop_opening_filler(match):
    """Remove a filler that opens a sentence and give its capital to the next word.

    "Um, so today" -> "So today". A lowercase "um" at the very start of the text is
    a Whisper segment that continues a sentence, so nothing is capitalised there.
    """
    before, filler, next_letter = match.groups()
    if filler[0].isupper() or before.strip() in (".", "!", "?"):
        next_letter = next_letter.upper()
    return before + next_letter


def remove_tags(text):
    return ROUND_TAG.sub(" ", SQUARE_TAG.sub(" ", text))


def remove_filler_phrases(text):
    text = OPENING_PHRASE.sub(drop_opening_filler, text)
    return MIDDLE_PHRASE.sub("", text)


def remove_hesitations(text):
    text = OPENING_HESITATION.sub(drop_opening_filler, text)
    return MIDDLE_HESITATION.sub("", text)


def remove_repeated_words(text):
    text = REPEATED_WITH_COMMA.sub(r"\1", text)
    return REPEATED_WORD.sub(r"\1", text)


def tidy_spacing(text):
    text = ORPHAN_PERIOD.sub("", text)
    text = USELESS_COMMA.sub("", text)
    text = SPACE_BEFORE_PUNCTUATION.sub("", text)
    text = LEADING_COMMA.sub("", text)
    text = WHITESPACE.sub(" ", text).strip()
    # Only punctuation left ("." or "..."): there is no speech to keep.
    return text if re.search(r"\w", text) else ""


# The order matters. Phrases go before hesitations, because they are recognised by
# their commas and removing "um" also removes commas. Repeats come after both,
# because "the um the" only becomes "the the" once "um" is gone.
CLEANING_STEPS = [
    ("sound tags removed", remove_tags),
    ("filler phrases removed", remove_filler_phrases),
    ("hesitations removed", remove_hesitations),
    ("repeated words removed", remove_repeated_words),
    ("spacing tidied", tidy_spacing),
]


def clean_steps(text):
    """Return [(step name, text after that step)], starting with the raw text."""
    stages = [("raw", text)]
    for name, step in CLEANING_STEPS:
        text = step(text)
        stages.append((name, text))
    return stages


def clean_text(text):
    """Return the light-cleaned text (the result of the last cleaning step)."""
    return clean_steps(text)[-1][1]


if __name__ == "__main__":
    example = (
        " [Music] Um, so today we, uh, want to talk about the the gradient . "
        "You know, it looks like a slope, and, you know, you know the formula already. "
        "It has, like, 1,000 parameters (applause) and I think that that is, erm, a lot."
    )
    for name, text in clean_steps(example):
        print(f"--- {name}\n{text}\n")
