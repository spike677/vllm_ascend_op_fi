"""Eight original questions with a declared trigger prefix, never synthetic hits."""
import hashlib
from tools.effect_raw_questions import manifest
from tools.product_effect_probe import canonical


def query_prefill():
    q=manifest(True);prefix='Read these numbers: '+', '.join(str(x) for x in range(1,180))+'. '
    for row in q['questions']:row['prompt']=prefix+row['prompt']
    q.update(trigger='fresh prefill query32 partition; decode observed as outside variant',
        sha256=hashlib.sha256(canonical(q['questions'])).hexdigest())
    return q


def rope8k(tokenizer):
    prefix=tokenizer.encode('Read these numbers: '+', '.join(str(x) for x in range(1,2000)))[:4608]
    if len(prefix)!=4608:raise ValueError('ROPE_REAL_4096_THRESHOLD_PREFIX_REQUIRED')
    q=manifest(True)
    for row in q['questions']:
        row['prompt_text']=row['prompt'];row['prompt']=prefix+tokenizer.encode('\n'+row['prompt'],add_special_tokens=False)
        if not 4096<len(row['prompt'])<=8188:raise ValueError('ROPE_EFFECT_OUTSIDE_REVIEWED_8K')
    q.update(trigger='4608 real tokenizer IDs plus each original question; 8192 deployment',
        sha256=hashlib.sha256(canonical(q['questions'])).hexdigest())
    return q
