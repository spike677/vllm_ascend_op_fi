"""Strict owner-level EFFECT-RAW assembly; no qualification or E1--E4 grading."""
from pathlib import Path
import hashlib,json
from .effect_raw import canonical,token_sha,generation_difference


def assemble(*,mechanism,owner,implementation_sha256,deployment_sha256,workers,
             question_manifest,answers,prompt_logprobs=None,sampler=False,service_context=None):
    from dcatpfi_tools.records import hexsha
    if not mechanism or not owner or not all(hexsha(x) for x in (implementation_sha256,deployment_sha256)):
        raise ValueError('EFFECT_REPORT_IDENTITY_REQUIRED')
    if sorted(w.get('rank') for w in workers)!=[0,1]:raise ValueError('EFFECT_REPORT_TWO_RANKS_REQUIRED')
    references=None
    for worker in workers:
        if (worker.get('owner')!=owner or worker.get('full_logits_persisted') is not False
                or worker.get('retained_tensor_bytes')!=0):raise ValueError('EFFECT_REPORT_OWNER_OR_STORAGE_UNPROVEN')
        current=worker.get('references',{})
        if not current:raise ValueError('EFFECT_REPORT_REFERENCE_REQUIRED')
        for value in current.values():
            if token_sha(value['token_ids'])!=value.get('sha256'):raise ValueError('EFFECT_REPORT_REFERENCE_SHA_MISMATCH')
        if references is None:references=current
        elif current!=references:raise ValueError('EFFECT_REPORT_RANK_REFERENCE_MISMATCH')
        phases={p['phase']:p for p in worker.get('phases',[])}
        if len(phases)!=len(worker.get('phases',[])):raise ValueError('EFFECT_REPORT_DUPLICATE_PHASE')
        required={'baseline','repeat1','fault','off','health'} if service_context is None else {'fault','off','health'}
        tf_required=not sampler and (service_context is None or
            (service_context.get('cycle_index')==0 and service_context.get('cross_process_only') is False))
        if tf_required:required.add('fault_tf')
        if not required<=phases.keys():raise ValueError('EFFECT_REPORT_PHASES_INCOMPLETE')
        expected={(key,pos) for key,r in current.items() for pos in range(len(r['token_ids']))}
        for name,phase in phases.items():
            rows=phase.get('logits',[])
            keys=[(r['logical_request'],r['position']) for r in rows]
            if len(keys)!=len(expected) or set(keys)!=expected:raise ValueError('EFFECT_REPORT_POSITION_JOIN_INCOMPLETE')
            for row in rows:
                if row.get('rank',worker['rank'])!=worker['rank'] or row.get('owner',owner)!=owner:
                    raise ValueError('EFFECT_REPORT_POSITION_RANK_OWNER_MISMATCH')
                stats=row.get('statistics')
                if stats:
                    if any(not isinstance(v,(str,int,float,bool,type(None),dict)) for v in stats.values()):
                        raise ValueError('EFFECT_REPORT_VECTOR_OUTPUT_FORBIDDEN')
                    if name=='fault_tf' and stats.get('same_prefix') is not True:
                        raise ValueError('EFFECT_REPORT_TEACHER_FORCING_PREFIX_UNPROVEN')
        if tf_required and phases['fault_tf'].get('teacher_forcing') is not True:
            raise ValueError('EFFECT_REPORT_TEACHER_FORCING_REQUIRED')
    questions=question_manifest.get('questions',[])
    if not 1<=len(questions)<=8 or len(answers)!=len(questions):raise ValueError('EFFECT_REPORT_QUESTIONS_REQUIRED')
    if any(not a.get('answer_review') or a.get('question_id')!=q.get('id') for q,a in zip(questions,answers)):
        raise ValueError('EFFECT_REPORT_ANSWER_REVIEW_REQUIRED')
    by_answer={a['logical_request']:a for a in answers}
    if set(by_answer)!=set(references) or len(by_answer)!=len(answers):raise ValueError('EFFECT_REPORT_QUESTION_JOIN_UNPROVEN')
    generations=[]
    for worker in workers:
        phases={p['phase']:p for p in worker['phases']}
        for logical,reference in references.items():
            samples=sorted((r for r in phases['fault']['samples'] if r['logical_request']==logical),key=lambda r:r['position'])
            if [r['position'] for r in samples]!=list(range(len(reference['token_ids']))):raise ValueError('EFFECT_REPORT_FAULT_GENERATION_INCOMPLETE')
            answer=by_answer[logical]
            diff=generation_difference(reference['token_ids'],[s['natural_sample_token_id'] for s in samples],answer['base_text'],answer['fault_text'])
            generations.append(dict(rank=worker['rank'],logical_request=logical,**diff))
    sampled_counts=None
    if sampler:
        from collections import Counter
        sampled_counts=[dict(rank=w['rank'],phase=p['phase'],counts=dict(Counter(str(s['natural_sample_token_id']) for s in p['samples']))) for w in workers for p in w['phases'] if p['phase'] in ('baseline','fault')]
    out=dict(schema='dcat.effect_raw.v1',mechanism=mechanism,owner=owner,
        implementation_sha256=implementation_sha256,deployment_sha256=deployment_sha256,
        workers=workers,prompt_logprobs=prompt_logprobs,questions=question_manifest,answers=answers,
        generation=generations,observed_sample_frequencies=sampled_counts,
        sampler_effect='TOKEN_DISTRIBUTION_NO_LOGITS_CHANGE_REQUIREMENT' if sampler else None,
        effect_grade=None,qualification_granted=False,full_logits_persisted=False)
    if service_context is not None:
        out.update(service_context)
        from dcatpfi_tools.service_baseline import expand
        expand(out) # validate the external original without copying it into output
    canonical(out);return out


def write(path,record):
    raw=canonical(record)+b'\n'
    with Path(path).open('xb') as f:f.write(raw)
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
