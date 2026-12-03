"""Fixed short questions for the next frozen regression; no historical relabeling."""
import re
from .effect_raw import canonical
import hashlib

QUESTIONS=(
    ('P1','What is 2 + 2? Reply with only the number.','4'),
    ('P2','Sort 3, 1, 2 in ascending order. Reply with only the numbers.','1,2,3'),
    ('P3','What is 8 + 10? Reply with only the number.','18'),
    ('P4','Reverse the letters in cat. Reply with only the reversed word.','tac'),
    ('B1','How many even integers are there from 1 through 16 inclusive? Reply with only the number.','8'),
    ('B2','How many even integers are there from 1 through 18 inclusive? Reply with only the number.','9'),
    ('B3','How many even integers are there from 1 through 20 inclusive? Reply with only the number.','10'),
    ('B4','How many even integers are there from 1 through 22 inclusive? Reply with only the number.','11'),
)


def manifest(batch=False):
    rows=[dict(id=i,prompt=p,expected_answer=a) for i,p,a in (QUESTIONS if batch else QUESTIONS[:4])]
    return dict(schema='dcat.effect.questions.v1',questions=rows,
        sha256=hashlib.sha256(canonical(rows)).hexdigest(),generation_tokens=4,
        temperature=0,seed=42,maximum_questions=8,
        long_context_and_visual_trigger='Deployment-specific prefix/image must be recorded separately; do not drop trigger')


def answer_review(text,expected,finish_reason):
    cleaned=re.sub(r'[\s,.，。]+','',text).casefold()
    correct=cleaned==re.sub(r'[\s,.，。]+','',expected).casefold()
    # A four-token truncation cannot establish semantic failure. Keep the raw
    # response and require review instead of claiming corruption from a prefix.
    label='MATCHES_FIXED_ANSWER' if correct else 'TRUNCATED_REVIEW_REQUIRED' if finish_reason=='length' else 'DOES_NOT_MATCH_FIXED_ANSWER_REVIEW_REQUIRED'
    return dict(label=label,expected_answer=expected,actual_answer=text,finish_reason=finish_reason,
                reviewer='EXACT_TEXT_NORMALIZATION_ONLY',effect_grade=None)
