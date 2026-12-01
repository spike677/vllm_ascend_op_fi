"""Read-only whole-model recovery observations, outside the product lifecycle."""
import re


def validate(trace, steps, *, finite=True):
    if not isinstance(trace,list) or sorted(r.get('rank') for r in trace)!=[0,1]:
        raise ValueError('RECOVERY_TRACE_RANKS_REQUIRED')
    for rank in trace:
        for kind in ('hidden','logits'):
            values=rank.get(kind)
            if not isinstance(values,list) or len(values)!=steps:
                raise ValueError('RECOVERY_TRACE_ALL_STEPS_REQUIRED')
            for tensors in values:
                if not tensors:raise ValueError('RECOVERY_TRACE_TENSOR_MISSING')
                for tensor in tensors:
                    if ((finite and tensor.get('finite') is not True) or not tensor.get('shape')
                            or not tensor.get('dtype') or not isinstance(tensor.get('sha256'),str)
                            or not re.fullmatch('[0-9a-f]{64}',tensor['sha256'])):
                        raise ValueError('RECOVERY_TRACE_FULL_TENSOR_REQUIRED')


def capture(ex,inference,prompts,phase,*,batched=False):
    prompts=prompts if isinstance(prompts,list) else [prompts]
    ex.collective_rpc('rows_control',args=('trace_start',dict(phase=phase,hash_only=batched)))
    try:
        if batched:
            reply=inference(prompts)
            if len(prompts)!=8 or sorted(c.get('index') for c in reply.get('choices',[]))!=list(range(8)):
                raise ValueError('B8_REAL_REQUEST_CHOICES_REQUIRED')
        else:
            for prompt in prompts:inference(prompt)
    finally:
        trace=ex.collective_rpc('rows_control',args=('trace_stop',{}))
    validate(trace,4 if batched else 4*len(prompts),finite=False)
    if batched and any(t['shape'][0]!=8 for rank in trace for step in rank['logits'] for t in step):
        raise ValueError('B8_ACTUAL_LOGITS_ROWS_REQUIRED')
    return trace


def stable_baseline(ex,inference,prompts,*,batched=False):
    history=[]
    for _ in range(6):
        history.append(capture(ex,inference,prompts,'normal',batched=batched))
        all_finite=all(t['finite'] is True for r in history[-1] for k in ('hidden','logits') for step in r[k] for t in step)
        if len(history)>=2 and all_finite and history[-1]==history[-2]:
            return dict(warmup=history,normal=history[-1],steps=4 if batched else 4*(len(prompts) if isinstance(prompts,list) else 1),
                        request_mode='B8_REQUEST_LIST' if batched else 'SERIAL_REQUESTS')
    raise ValueError('PUBLIC_FULL_BASELINE_UNSTABLE')


def finish_recovery(record,ex,inference,prompts):
    batched=record.get('request_mode')=='B8_REQUEST_LIST'
    record['off']=capture(ex,inference,prompts,'off',batched=batched)
    record['health']=capture(ex,inference,prompts,'health',batched=batched)
    record['exact']=record['normal']==record['off']==record['health']
    if not record['exact']:raise ValueError('PUBLIC_FULL_RECOVERY_NOT_EXACT')


def verify(record):
    steps=record.get('steps')
    if type(steps) is not int or steps not in (4,32):raise ValueError('RECOVERY_TRACE_STEP_BUDGET_INVALID')
    history=record.get('warmup',[])
    if not 2<=len(history)<=6:raise ValueError('RECOVERY_TRACE_WARMUP_MISSING')
    values=history[-2:]+[record.get(k) for k in ('normal','off','health')]
    for trace in values:validate(trace,steps)
    if record.get('request_mode')=='B8_REQUEST_LIST':
        if steps!=4 or any(t['shape'][0]!=8 for trace in values for rank in trace for step in rank['logits'] for t in step):
            raise ValueError('B8_ACTUAL_LOGITS_ROWS_REQUIRED')
    if not all(t==values[0] for t in values):raise ValueError('OFF_HEALTH_FULL_OUTPUT_NOT_EXACT')
    return True
