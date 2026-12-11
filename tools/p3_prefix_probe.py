"""Non-injected business requests prove prefix reuse and post-clean invalidation."""
import json,re
from pathlib import Path
from p3_live_checks import actual_members,audit_members

def cached(reply):
    assert isinstance(reply.get('choices'),list) and len(reply['choices'])==1,'C3_PREFIX_REQUEST_FAILED'
    count=reply.get('usage',{}).get('prompt_tokens_details',{}).get('cached_tokens')
    assert type(count) is int and count>=0,'C3_PREFIX_CACHED_USAGE_MISSING'
    return count

def run(w,m,root,phase):
    members=actual_members(m.rpc('group',{}));audit_members(m.rpc('audit',{}),members)
    root=Path(root)
    if phase=='before':
        body=dict(model='acceptance',prompt='C3 prefix-cache boundary check. '+
            'The archive contains a blue notebook and a red pencil. '*512+
            'Reply with the word blue.',max_tokens=4,temperature=0,seed=42)
        blocks=[int(v) for v in re.findall(r'Setting attention block size to (\d+) tokens',(root/'server.log').read_text(errors='replace'))]
        assert blocks,'C3_PREFIX_ACTUAL_BLOCK_SIZE_MISSING'
        tokenized=w.request('/tokenize',dict(model='acceptance',prompt=body['prompt'],add_special_tokens=True),timeout=60)
        w.save('prefix-business-tokenize.json',tokenized)
        count=tokenized['count'];block=max(blocks)
        assert type(count) is int and count==len(tokenized['tokens']) and 2*block<count<=8188,'C3_PREFIX_PROMPT_BLOCK_OR_CONTEXT'
        first=w.request('/v1/completions',body,timeout=180)
        second=w.request('/v1/completions',body,timeout=180)
        record=dict(injection=False,request=body,responses=[first,second],cached_tokens=[cached(first),cached(second)],prompt_tokens=count,block_size=block)
        w.save('prefix-business-before.json',record)
        assert record['cached_tokens'][1]>0,'C3_PREFIX_REUSE_NOT_OBSERVED'
    else:
        assert phase=='after'
        before=json.loads((root/'prefix-business-before.json').read_bytes());body=before['request']
        result=w.request('/v1/completions',body,timeout=180)
        record=dict(injection=False,request=body,response=result,cached_tokens=cached(result))
        w.save('prefix-business-after.json',record)
        assert record['cached_tokens']==0,'C3_PREFIX_CLEAN_DID_NOT_INVALIDATE'
    audit=m.rpc('audit',{});audit_members(audit,members);w.save('prefix-business-'+phase+'-audit.json',audit)
