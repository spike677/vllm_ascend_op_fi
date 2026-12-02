"""Explicit 8K collection policy; no deployment changes or API prompt scoring."""
import math

REASON='API_PROMPT_SCORING_NOT_APPLICABLE_8K'
MECHANISM='external.row6_rope_clip4096'
OOM_ROOT='/home/dcat-q38-full-20261201/p1-1796199770823500353/full_rope8k/evidence/'


def policy():
    return dict(reason=REASON,baseline_api_requested=False,fault_api_requested=False,
        method='WORKER_REFERENCE_FORCED_DECODE',deployment_parameters_changed=False,
        oom_log=dict(path=OOM_ROOT+'http-server.log',sha256='3a91055d31e66da2036bd7d7a4da3b0f197b6e1d0015f01cde84b06a72f900f9'),
        oom_receipt=dict(path=OOM_ROOT+'report.json',sha256='91126af848bbd19e5c6ccc54359a2a28d0f2d31beb07a9a59436a2ef4881c7ed'))


def validate(mechanism,max_context,questions,api_sender):
    if mechanism!=MECHANISM or max_context!=8192 or api_sender is not None:
        raise ValueError('8K_SCORING_POLICY_OUTSIDE_EXPLICIT_SCOPE')
    if questions.get('generation_tokens')!=4 or not questions.get('questions'):
        raise ValueError('8K_SCORING_REQUESTS_REQUIRED')
    for row in questions['questions']:
        ids=row.get('prompt')
        if type(ids) is not list or not 4096<len(ids)<=8188 or any(type(i) is not int or i<0 for i in ids):
            raise ValueError('8K_SCORING_REAL_LONG_TOKEN_IDS_REQUIRED')


def annotate(record):
    if record['mechanism']!=MECHANISM:raise ValueError('8K_SCORING_WRONG_MECHANISM')
    record['api_prompt_scoring']=policy()
    rows=[]
    for worker in record['workers']:
        for phase in worker['phases']:
            if phase['phase']!='fault_tf':continue
            if phase.get('teacher_forcing') is not True:raise ValueError('8K_REFERENCE_FORCING_UNPROVEN')
            for row in phase['logits']:
                prompt=worker['references'][row['logical_request']]['prompt_token_ids']
                position=row['position'];absolute=len(prompt)-1+position
                stats=row.get('statistics',{})
                if not 0<=position<4 or absolute<4096 or stats.get('same_prefix') is not True:
                    raise ValueError('8K_REFERENCE_POSITION_UNPROVEN')
                values={k:stats.get(k) for k in ('base_nll','fault_nll','kl_base_fault')}
                if any(type(v) not in (int,float) or not math.isfinite(v) for v in values.values()):
                    raise ValueError('8K_REFERENCE_DECODE_METRICS_REQUIRED')
                rows.append(dict(rank=worker['rank'],logical_request=row['logical_request'],
                    generation_position=position,absolute_input_position=absolute,
                    forward_kind='PREFILL_LAST_POSITION' if position==0 else 'DECODE',**values))
    record['reference_forced_long_position_metrics']=rows
