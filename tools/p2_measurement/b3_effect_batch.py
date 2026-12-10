"""Four fixed questions, two replicas each, scored by actual B8 choice IDs."""
import hashlib
import json
import re
from .b3_inject_proof import by_rank, output_fingerprint


def joined_requests(body, evidence, members, prefix):
    output_fingerprint(body,evidence,members,request_id=prefix,expected_choices=8)
    requests=by_rank(evidence,members)[members[0]]['requests']
    result={}
    for rid in requests:
        match=re.fullmatch(re.escape(prefix)+r'-(0|[1-9][0-9]*)(?:-[0-9a-f]{8})?',rid)
        if match is None:raise ValueError('B3_EFFECT_BATCH_CHOICE_JOIN')
        result[int(match.group(1))]=rid
    if set(result)!=set(range(8)):raise ValueError('B3_EFFECT_BATCH_CHOICE_COVERAGE')
    return result


def batch_frames(rows,members,request_ids):
    values=by_rank(rows,members);schedules=[]
    for rank in members:
        page=values[rank]
        if not page.get('complete') or page.get('dropped')!=0:
            raise ValueError('B3_EFFECT_BATCH_FRAME_LOG_INCOMPLETE')
        frames=[f for f in page['frames'] if set(f.get('scheduled',{})) & set(request_ids)]
        if not frames or not any(set(f['scheduled'])==set(request_ids) for f in frames):
            raise ValueError('B3_EFFECT_ACTUAL_B8_NOT_OBSERVED')
        counts=None
        for frame in frames:
            if frame.get('rank')!=rank or frame.get('failure') or not set(frame['scheduled'])<=set(request_ids):
                raise ValueError('B3_EFFECT_BATCH_FRAME_MISMATCH')
            delta=frame.get('target_count_delta',[])
            if not delta or any(len(v)!=3 or any(type(n) is not int or n<0 for n in v) for v in delta):
                raise ValueError('B3_EFFECT_BATCH_COUNTS_INVALID')
            if counts is None:counts=[[0,0,0] for _ in delta]
            if len(counts)!=len(delta):raise ValueError('B3_EFFECT_BATCH_TARGETS_CHANGED')
            for total,change in zip(counts,delta):
                for i in range(3):total[i]+=change[i]
        if any(not (a==c and a>0 and f==0) for a,c,f in counts):
            raise ValueError('B3_EFFECT_BATCH_CONSUMPTION_UNPROVEN')
        schedules.append([(f['sequence'],sorted(f['scheduled'].items())) for f in frames])
    if any(s!=schedules[0] for s in schedules):raise ValueError('B3_EFFECT_BATCH_RANK_SCHEDULE_DIFFERS')
    return dict(status='ACTUAL_B8_CONSUMED',requests=sorted(request_ids),frames=schedules[0])


def frames(measure,members):
    collected={r:[] for r in members};cursor=0
    while cursor<256:
        page=by_rank(measure.control('frames',dict(cursor=cursor,limit=32))['ranks'],members)
        following=set()
        for rank,value in page.items():
            if not value.get('complete') or value.get('dropped')!=0:
                raise ValueError('B3_EFFECT_BATCH_FRAME_LOG_INCOMPLETE')
            collected[rank].extend(value['frames']);following.add(value['next_cursor'])
        if len(following)!=1:raise ValueError('B3_EFFECT_BATCH_FRAME_CURSOR_MISMATCH')
        next_cursor=following.pop()
        if next_cursor is None:
            return [dict(rank=r,ok=True,value=dict(frames=collected[r],complete=True,dropped=0)) for r in members]
        if type(next_cursor) is not int or next_cursor<=cursor:raise ValueError('B3_EFFECT_BATCH_FRAME_CURSOR_INVALID')
        cursor=next_cursor
    raise ValueError('B3_EFFECT_BATCH_FRAME_LIMIT')


def request(measure,prompts,tokens,label,active=False):
    rid,body=measure.request(prompts,tokens,label)
    prefix='cmpl-'+rid
    evidence=measure.control('evidence',dict(request_id=prefix))['ranks']
    members=[r['rank'] for r in measure.identity(active)]
    ids=joined_requests(body,evidence,members,prefix)
    if active:
        proof=batch_frames(frames(measure,members),members,ids.values())
        (measure.root/(rid+'-batch-proof.json')).write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
    return body,ids,members


def reference(measure,prompts):
    body,_,_=request(measure,prompts*2,4,'batch-reference')
    if body.get('status')=='NONFINITE_RESULT':raise ValueError('B3_EFFECT_BASELINE_NONFINITE')
    refs=[]
    for choice in sorted(body['choices'],key=lambda c:c['index']):
        index=choice['index']
        if not choice.get('token_ids'):raise ValueError('B3_EFFECT_EMPTY_REFERENCE')
        refs.append(dict(question=index%4+1,replica=index//4,choice_index=index,
            prompt=choice['prompt_token_ids'],tokens=choice['token_ids'],text=choice['text']))
    return refs


def stage(measure,label,refs):
    if len(refs)!=8 or [r['choice_index'] for r in refs]!=list(range(8)):
        raise ValueError('B3_EFFECT_BATCH_REFERENCE_ORDER')
    values=[]
    for position in range(max(len(ref['tokens']) for ref in refs)):
        # Finished references retain a valid input slot; they receive no score
        # at this position, so the fixed-token denominator never changes.
        prompts=[ref['prompt']+ref['tokens'][:position] for ref in refs]
        body,ids,members=request(measure,prompts,1,label,active=label=='fault')
        if body.get('status')!='NONFINITE_RESULT':
            for choice in body['choices']:
                if choice.get('prompt_token_ids')!=prompts[choice['index']]:
                    raise ValueError('B3_EFFECT_FIXED_PREFIX_DIVERGED')
        for index,ref in enumerate(refs):
            if position>=len(ref['tokens']):continue
            token=ref['tokens'][position]
            scores=measure.control('score',dict(request_id=ids[index],position=0,token_id=token))['ranks']
            rank_values=by_rank(scores,members)
            clean=[dict(rank=r,**{k:rank_values[r][k] for k in ('logits_sha256','logprob','status')}) for r in members]
            if len({(r['status'],r['logits_sha256'],r['logprob']) for r in clean})!=1:
                raise ValueError('B3_EFFECT_GATHERED_LOGITS_RANKS_DISAGREE')
            values.append(dict(question=ref['question'],replica=ref['replica'],position=position,token_id=token,
                prefix_sha256=hashlib.sha256(json.dumps(prompts[index]).encode()).hexdigest(),
                score=rank_values[members[0]],rank_scores=clean))
    values.sort(key=lambda r:(r['replica'],r['question'],r['position']))
    (measure.root/(label+'.json')).write_text(json.dumps(values,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return values


def answers(measure,refs):
    body,_,_=request(measure,[r['prompt'] for r in refs],4,'batch-fault-answer',active=True)
    choices={c['index']:c for c in body.get('choices',[])}
    result=[]
    for ref in refs:
        text=choices.get(ref['choice_index'],{}).get('text');nonfinite=body.get('status')=='NONFINITE_RESULT'
        result.append(dict(question=ref['question'],replica=ref['replica'],baseline=ref['text'],fault=text,
            nonfinite=nonfinite,changed=nonfinite or text!=ref['text']))
    return result
