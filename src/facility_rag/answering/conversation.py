"""Make a follow-up question stand on its own, without a language model."""

import re

from facility_rag.records import find_tags

FOLLOW_UP = re.compile(
    r"^(and|also|what about|how about|what if|why)\b|\b(it|its|that|they|them|those|these)\b",
    re.IGNORECASE,
)


def resolve(question: str, previous: str | None) -> str:
    """Add the previous question when the new one refers back to it.

    "What about AHU-02?" after a question on AHU-01 repeats that question for AHU-02.
    """
    if previous is None or not FOLLOW_UP.search(question):
        return question
    new_tags, old_tags = find_tags(question), find_tags(previous)
    if len(new_tags) == 1 and len(old_tags) == 1:
        if re.match(r"^(and|also|what about|how about)\b", question, re.IGNORECASE):
            return re.sub(re.escape(old_tags[0]), new_tags[0], previous, flags=re.IGNORECASE)
        return question
    if new_tags:
        return question
    return f"{previous} {question}"
