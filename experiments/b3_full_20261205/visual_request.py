"""Pure request/evidence checks for one-image B.3 developer validation."""
import base64
import hashlib
from pathlib import Path
import re
import struct


def fixture(path, expected_sha256):
    path=Path(path)
    if not path.is_file() or not 32<=path.stat().st_size<=4*1024*1024:
        raise ValueError('B3_VISUAL_FIXTURE_SIZE')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('B3_VISUAL_FIXTURE_SHA')
    if raw[:8]!=b'\x89PNG\r\n\x1a\n' or raw[12:16]!=b'IHDR':raise ValueError('B3_VISUAL_FIXTURE_PNG_REQUIRED')
    width,height=struct.unpack('>II',raw[16:24])
    if not width or not height:raise ValueError('B3_VISUAL_FIXTURE_DIMENSIONS')
    return dict(url='data:image/png;base64,'+base64.b64encode(raw).decode(),sha256=expected_sha256,
                width=width,height=height,bytes=len(raw))


def body(image, question, tokens, request_id):
    if tokens not in (4,8) or not isinstance(question,str) or not question or not request_id:
        raise ValueError('B3_VISUAL_REQUEST_CONTRACT')
    return dict(model='acceptance',messages=[dict(role='user',content=[
        dict(type='image_url',image_url=dict(url=image['url'])),dict(type='text',text=question)])],
        max_tokens=tokens,temperature=0,seed=42,stream=False,request_id=request_id)


def result(response, evidence, members, request_id, seconds, image_sha256):
    rows=evidence.get('ranks',[])
    if (evidence.get('exit_code')!=0 or len(rows)!=len(members) or
            any(type(r.get('rank')) is not int or r.get('ok') is not True for r in rows) or
            sorted(r['rank'] for r in rows)!=sorted(members)):
        raise ValueError('B3_VISUAL_EVIDENCE_RANK_SET')
    prefix='chatcmpl-'+request_id;hashes=[];actual_ids=set()
    for row in sorted(rows,key=lambda r:r['rank']):
        requests=row['value']['requests']
        if len(requests)!=1:raise ValueError('B3_VISUAL_SINGLE_REQUEST_JOIN')
        actual_id,steps=next(iter(requests.items()));actual_ids.add(actual_id)
        if actual_id!=prefix and not actual_id.startswith(prefix+'-'):
            raise ValueError('B3_VISUAL_REQUEST_ID_MISMATCH')
        if not steps or any(s.get('request_row_join') is not True or
            not re.fullmatch('[0-9a-f]{64}',s.get('logits_sha256','')) for s in steps):
            raise ValueError('B3_VISUAL_FULL_LOGITS_JOIN_MISSING')
        hashes.append(dict(rank=row['rank'],steps=[s['logits_sha256'] for s in steps]))
    if len(actual_ids)!=1:raise ValueError('B3_VISUAL_RANK_REQUEST_ID_MISMATCH')
    nonfinite=response.get('status')=='NONFINITE_RESULT'
    choices=[]
    if not nonfinite:
        raw=response.get('choices',[])
        if len(raw)!=1 or raw[0].get('index')!=0 or not isinstance(raw[0].get('message',{}).get('content'),str):
            raise ValueError('B3_VISUAL_SINGLE_TEXT_CHOICE_REQUIRED')
        choices=[dict(index=0,text=raw[0]['message']['content'],finish_reason=raw[0].get('finish_reason'))]
    count=response.get('usage',{}).get('completion_tokens')
    return dict(choices=choices,nonfinite=nonfinite,hashes=hashes,seconds=seconds,
                tokens_per_second=count/seconds if count and seconds>0 else None,
                image_sha256=image_sha256,actual_request_id=next(iter(actual_ids)))
