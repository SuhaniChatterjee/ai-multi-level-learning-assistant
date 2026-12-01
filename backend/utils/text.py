"""Text normalisation, tokenisation and sentence splitting.

Pure standard library plus a light optional NLTK path, so it works offline.
"""

from __future__ import annotations

import re
import unicodedata

# Abbreviations that must not end a sentence.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
    "fig", "eq", "no", "vol", "ch", "sec", "approx", "al", "inc", "ltd", "co",
}

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
_WS = re.compile(r"[ \t ]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")

# Small English stopword list — avoids an NLTK data download.
STOPWORDS: frozenset[str] = frozenset("""
a about above after again against all am an and any are aren't as at be because been
before being below between both but by can't cannot could couldn't did didn't do does
doesn't doing don't down during each few for from further had hadn't has hasn't have
haven't having he he'd he'll he's her here here's hers herself him himself his how
how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
mustn't my myself no nor not of off on once only or other ought our ours ourselves out
over own same shan't she she'd she'll she's should shouldn't so some such than that
that's the their theirs them themselves then there there's these they they'd they'll
they're they've this those through to too under until up very was wasn't we we'd we'll
we're we've were weren't what what's when when's where where's which while who who's
whom why why's with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".split())


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs and cap consecutive blank lines at two."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _MULTI_NEWLINE.sub("\n\n", text).strip()


def normalize_unicode(text: str) -> str:
    """NFKC-normalise and strip control characters except tab/newline."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        ch for ch in text
        if ch in "\n\t" or not unicodedata.category(ch).startswith("C")
    )


def clean_text(text: str) -> str:
    """Standard cleanup applied to every extracted document."""
    return normalize_whitespace(normalize_unicode(text))


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase word tokenisation used by BM25 and lexical scoring."""
    tokens = _TOKEN.findall(text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, respecting common abbreviations.

    Deliberately conservative: it is far worse to split mid-sentence (which
    corrupts chunk semantics) than to leave two short sentences joined.
    """
    if not text.strip():
        return []
    parts = _SENTENCE_END.split(text)
    sentences: list[str] = []
    buffer = ""
    for part in parts:
        candidate = f"{buffer} {part}".strip() if buffer else part.strip()
        if not candidate:
            continue
        # Re-join if the fragment ends in a known abbreviation or a lone initial.
        last_word = candidate.split()[-1].rstrip(".").lower() if candidate.split() else ""
        if last_word in _ABBREVIATIONS or (len(last_word) == 1 and candidate.endswith(".")):
            buffer = candidate
            continue
        sentences.append(candidate)
        buffer = ""
    if buffer:
        sentences.append(buffer)
    return sentences


def truncate(text: str, max_chars: int, suffix: str = " …") -> str:
    """Truncate on a word boundary when possible."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    space = cut.rfind(" ")
    if space > max_chars * 0.6:
        cut = cut[:space]
    return cut.rstrip() + suffix


def word_count(text: str) -> int:
    return len(text.split())
