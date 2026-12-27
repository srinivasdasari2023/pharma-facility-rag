"""Checks that a generated answer is supported by the passages it cites.

These checks are deterministic. They catch missing citations and figures that are not in the
source, which are the errors that matter most for limits and set points. They do not prove that
a sentence means the same as its source.
"""

import re

from facility_rag.answering.passages import statements
from facility_rag.models import RetrievedChunk

CITATION = re.compile(r"\[(\d+)\]")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
# The position of each word is its value.
NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve"


def cited_numbers(text: str) -> list[int]:
    return list(dict.fromkeys(int(n) for n in CITATION.findall(text)))


def figures(text: str) -> set[str]:
    """Return the figures in a text in one form: "1,000" is "1000", "5.0" is "5", "two" is "2"."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", CITATION.sub(" ", text).lower())
    found = {f"{float(number):g}" for number in NUMBER.findall(text)}
    words = set(re.findall(r"[a-z]+", text))
    return found | {str(i) for i, word in enumerate(NUMBER_WORDS.split()) if word in words}


def problems(answer: str, question: str, sources: list[RetrievedChunk]) -> list[str]:
    """Return the reasons to reject an answer. An empty list means that it passed."""
    # Keep a citation that follows the full stop with its own sentence.
    answer = re.sub(r"([.!?])\s*((?:\[\d+\]\s*)+)", r" \2\1 ", answer)
    found = []
    allowed = figures(question)
    for sentence in statements(answer):
        numbers = cited_numbers(sentence)
        if not numbers:
            found.append(f"No citation: {sentence}")
            continue
        if any(not 1 <= n <= len(sources) for n in numbers):
            found.append(f"Citation to a source that does not exist: {sentence}")
            continue
        cited = [sources[n - 1] for n in numbers]
        supported = allowed.union(*(figures(f"{c.title} {c.section} {c.text}") for c in cited))
        # "one" is usually a pronoun, so a bare 1 is only checked when written as a digit.
        unsupported = figures(re.sub(r"\bone\b", "", sentence, flags=re.IGNORECASE)) - supported
        if unsupported:
            found.append(f"Figures not in the cited source ({', '.join(sorted(unsupported))})")
    return found or ([] if answer.strip() else ["Empty answer"])
