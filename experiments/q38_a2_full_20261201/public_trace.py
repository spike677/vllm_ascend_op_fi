"""Read-only whole-model recovery observations, outside the product lifecycle."""
import re


def validate_batch(trace,*,finite=True):
    if not isinstance(trace,list) or len(trace)!=2:raise ValueError('RECOVERY_TRACE_RANKS_REQUIRED')
    steps=len(trace[0].get('logits',[]))
    if not 4<=steps<=32:raise ValueError('B8_FORWARD_COUNT_OUTSIDE_COMPLETE_GENERATION')
    validate(trace,steps,finite=finite)
    signatures=[]
    for rank in trace:
        if any(len(step)!=1 for step in rank['logits']):raise ValueError('B8_LOGITS_TENSOR_AMBIGUOUS')
        rows=[step[0]['shape'][0] for step in rank['logits']]
        if any(type(n) is not int or not 1<=n<=8 for n in rows) or sum(rows)!=32 or max(rows)!=8:
            raise ValueError('B8_COMPLETE_32_LOGITS_ROWS_AND_ACTUAL_B8_REQUIRED')
        signatures.append(rows)
    if signatures[0]!=signatures[1]:raise ValueError('B8_RANK_SCHEDULE_MISMATCH')
    return steps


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


def capture(ex,inference,prompts,phase,*,batched=False,layer_rows=False):
    prompts=prompts if isinstance(prompts,list) else [prompts]
    options=dict(phase=phase,hash_only=batched,request_rows=batched)
    if layer_rows:options['layer_rows']=True
    ex.collective_rpc('rows_control',args=('trace_start',options))
    failure=None
    try:
        if batched:
            reply=inference(prompts)
            if (len(prompts)!=8 or sorted(c.get('index') for c in reply.get('choices',[]))!=list(range(8))
                    or (reply.get('usage') or {}).get('completion_tokens')!=32):
                raise ValueError('B8_REAL_REQUEST_CHOICES_REQUIRED')
        else:
            for prompt in prompts:inference(prompt)
    except Exception as error:
        failure=error
    finally:
        trace=ex.collective_rpc('rows_control',args=('trace_stop',{}))
    if failure is not None:
        failure.recovery_trace_diagnostic=dict(phase=phase,batched=batched,trace=trace)
        raise failure
    try:
        if batched:
            validate_batch(trace,finite=False)
            from recovery_request_rows import normalized
            normalized(trace)
        else:validate(trace,4*len(prompts),finite=False)
    except ValueError as error:
        error.recovery_trace_diagnostic=dict(phase=phase,batched=batched,trace=trace)
        raise
    return trace


def stable_baseline(ex,inference,prompts,*,batched=False):
    history=[]
    for _ in range(6):
        history.append(capture(ex,inference,prompts,'normal',batched=batched))
        all_finite=all(t['finite'] is True for r in history[-1] for k in ('hidden','logits') for step in r[k] for t in step)
        if len(history)>=2 and all_finite and equivalent(history[-1],history[-2],batched=batched):
            return dict(warmup=history,normal=history[-1],steps=len(history[-1][0]['logits']) if batched else 4*(len(prompts) if isinstance(prompts,list) else 1),
                        request_mode='B8_REQUEST_LIST' if batched else 'SERIAL_REQUESTS')
    error=ValueError('PUBLIC_FULL_BASELINE_UNSTABLE')
    error.recovery_trace_diagnostic=dict(batched=batched,warmup=history)
    raise error


def finish_recovery(record,ex,inference,prompts):
    batched=record.get('request_mode')=='B8_REQUEST_LIST'
    record['off']=capture(ex,inference,prompts,'off',batched=batched)
    record['health']=capture(ex,inference,prompts,'health',batched=batched)
    record['exact']=equivalent(record['normal'],record['off'],batched=batched) and equivalent(record['normal'],record['health'],batched=batched)
    if not record['exact']:raise ValueError('PUBLIC_FULL_RECOVERY_NOT_EXACT')


def verify(record):
    steps=record.get('steps')
    batched=record.get('request_mode')=='B8_REQUEST_LIST'
    if type(steps) is not int or (not 4<=steps<=32 if batched else steps not in (4,32)):
        raise ValueError('RECOVERY_TRACE_STEP_BUDGET_INVALID')
    history=record.get('warmup',[])
    if not 2<=len(history)<=6:raise ValueError('RECOVERY_TRACE_WARMUP_MISSING')
    values=history[-2:]+[record.get(k) for k in ('normal','off','health')]
    if batched:
        for trace in values:validate_batch(trace)
    else:
        for trace in values:validate(trace,steps)
    if not all(equivalent(t,values[0],batched=batched) for t in values):raise ValueError('OFF_HEALTH_FULL_OUTPUT_NOT_EXACT')
    return True


def equivalent(a,b,*,batched):
    if batched and (any('request_rows' in r for r in a) or any('request_rows' in r for r in b)):
        from recovery_request_rows import normalized
        return normalized(a)==normalized(b)
    # Historical traces without row joins can only retain their original exact
    # whole-batch proof. They cannot be retrospectively relabeled as per-request.
    return a==b
