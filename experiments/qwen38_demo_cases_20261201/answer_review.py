"""Evidence-based text labels; a length stop does not excuse repetitive garbage.

Semantic facts must be supplied by a reviewer; this is not a general answer judge.
"""
import re


def classify(text, *, complete_correct=False, correct_prefix=False,
             fluent_offtopic=False, malformed_bytes=False):
    repeat = re.search(r'([^\w\s])\1{2,}$', text)
    if complete_correct:
        return 'CORRECT_WITH_REPETITIVE_SUFFIX' if repeat else 'CORRECT'
    if fluent_offtopic:
        return 'FLUENT_OFF_TOPIC'
    if repeat:
        prefix = text[:repeat.start()].strip()
        return 'PARTIAL_ANSWER_THEN_GARBAGE' if prefix and correct_prefix else 'GARBLED_NO_ANSWER'
    if malformed_bytes:
        return 'MALFORMED_BYTE_GARBAGE'
    if correct_prefix:
        return 'CORRECT_BUT_TRUNCATED'
    return 'SEMANTIC_REVIEW_REQUIRED'
