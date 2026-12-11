"""Independent evidence check for real prefix hits and subsequent invalidation."""
import json,re
from pathlib import Path
from p3_live_checks import audit_members

def check(root,members):
    root=Path(root)
    before=json.loads((root/'prefix-business-before.json').read_bytes())
    after=json.loads((root/'prefix-business-after.json').read_bytes())
    assert before['injection'] is after['injection'] is False,'PREFIX_PROBE_INJECTED'
    assert before['request']==after['request'],'PREFIX_PROBE_REQUEST_CHANGED'
    tokenized=json.loads((root/'prefix-business-tokenize.json').read_bytes())
    blocks=[int(v) for v in re.findall(r'Setting attention block size to (\d+) tokens',(root/'server.log').read_text(errors='replace'))]
    assert blocks and before['block_size']==max(blocks),'PREFIX_PROBE_BLOCK_PROOF'
    assert before['prompt_tokens']==tokenized['count']==len(tokenized['tokens']) and 2*max(blocks)<tokenized['count']<=8188,'PREFIX_PROBE_LENGTH_PROOF'
    replies=before['responses'];assert len(replies)==2,'PREFIX_PROBE_TWO_REQUESTS'
    assert all(len(r.get('choices',[]))==1 for r in replies+[after['response']]),'PREFIX_PROBE_RESPONSE_FAILED'
    hits=[r['usage']['prompt_tokens_details']['cached_tokens'] for r in replies]
    clean=after['response']['usage']['prompt_tokens_details']['cached_tokens']
    assert all(type(n) is int and n>=0 for n in hits+[clean]),'PREFIX_PROBE_USAGE_UNPROVEN'
    assert hits[1]>0 and clean==0,'PREFIX_PROBE_NOT_REUSED_OR_NOT_CLEARED'
    assert before['cached_tokens']==hits and after['cached_tokens']==clean,'PREFIX_PROBE_SUMMARY_MISMATCH'
    for phase in ('before','after'):audit_members(json.loads((root/('prefix-business-'+phase+'-audit.json')).read_bytes()),members)
    return dict(status='PASSED',cached_tokens_before=hits,cached_tokens_after_clean=clean,all_worker_audit_zero=True)
