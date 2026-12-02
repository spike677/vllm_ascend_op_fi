"""Same-service B8 contrast with actual request rows and no fault installation."""
import json,time
from public_trace import capture,equivalent
from tools.effect_raw_questions import manifest


def memberships(trace):
    result={}
    for rank in trace:
        rows=rank['request_rows']
        for row in rows:
            members=[r for r in rows if r['call']==row['call']]
            result[(rank['rank'],row['logical_request'],row['position'])]=len(members)
    return result


def staggered_sender(inference):
    """Eight real HTTP requests with a declared arrival gap; observe, don't assume, scheduling."""
    def send(prompts):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures=[pool.submit(inference,prompts[0])]
            time.sleep(.1)
            futures.extend(pool.submit(inference,prompt) for prompt in prompts[1:])
            replies=[future.result() for future in futures]
        if any(len(r.get('choices',[]))!=1 for r in replies):raise ValueError('B8_CONTRAST_REAL_HTTP_CHOICES_REQUIRED')
        return dict(choices=[dict(r['choices'][0],index=i) for i,r in enumerate(replies)],
            usage=dict(completion_tokens=sum(r['usage']['completion_tokens'] for r in replies)))
    return send


def run(ex,inference,root):
    started=time.monotonic();out=dict(schema='dcat.b8.no_injection.contrast.v1',status='STARTED',
        fault_installed=False,phases=[],comparison='FULL_REQUEST_HIDDEN_AND_LOGITS_SHA256_NO_TOLERANCE')
    target=root/'batch-no-injection-contrast.json'
    def save():target.write_text(json.dumps(out,indent=2)+'\n')
    out['before']=ex.collective_rpc('rows_control',args=('no_fault_audit',{}));save()
    if any(r['runtime_exists'] or r['bindings'] or r['observer_active'] for r in out['before']):
        raise ValueError('B8_CONTRAST_REQUIRES_NEVER_ATTACHED_SERVICE')
    prompts=[q['prompt'] for q in manifest(True)['questions']]
    try:
        # Do not demand a stable baseline here: instability without injection is
        # precisely the diagnostic under investigation. Preserve every original.
        out['warmup']=capture(ex,inference,prompts,'warmup',batched=True,layer_rows=True);save()
        base=capture(ex,inference,prompts,'normal',batched=True,layer_rows=True)
        out['baseline']=dict(normal=base);save();base_members=memberships(base)
        for phase,order in [('reverse1',list(reversed(prompts))),('repeat',prompts),('reverse2',list(reversed(prompts)))]:
            sender=staggered_sender(inference) if phase.startswith('reverse') else inference
            trace=capture(ex,sender,order,phase,batched=True,layer_rows=True)
            group=memberships(trace)
            out['phases'].append(dict(phase=phase,submission='8_INDIVIDUAL_HTTP_100MS_FIRST_ARRIVAL_GAP' if phase.startswith('reverse') else 'HTTP_PROMPT_LIST',
                trace=trace,exact=equivalent(base,trace,batched=True),
                positions_with_different_batch_size=sum(base_members[k]!=group[k] for k in base_members)))
            if not out['phases'][-1]['exact']:
                from batch_layer_rows import first_difference
                out['phases'][-1]['first_layer_difference']=first_difference(base,trace)
            save()
        changed=any(p['positions_with_different_batch_size'] for p in out['phases'])
        finite=all(t['finite'] is True for trace in [base]+[p['trace'] for p in out['phases']]
            for rank in trace for kind in ('hidden','logits') for step in rank[kind] for t in step)
        differences=[p for p in out['phases'] if not p['exact']]
        out['status']=('NO_INJECTION_NONFINITE' if not finite else
            'NO_INJECTION_DIFFERENCE_WITHOUT_CHANGED_PARTITION' if any(not p['positions_with_different_batch_size'] for p in differences) else
            'DIFFERENT_BATCH_PARTITION_NOT_OBSERVED' if not changed else
            'NO_INJECTION_BATCH_DEPENDENCE_OBSERVED' if differences else
            'NO_INJECTION_EXACT_ACROSS_OBSERVED_PARTITIONS')
    except BaseException as error:
        out['status']='FAILED';out['error']=repr(error)
        out['diagnostic']=getattr(error,'recovery_trace_diagnostic',None)
        raise
    finally:
        out['after']=ex.collective_rpc('rows_control',args=('no_fault_audit',{}))
        if any(r['runtime_exists'] or r['bindings'] or r['observer_active'] for r in out['after']):
            out['status']='FAILED';out['error']='B8_CONTRAST_NOT_CLEAN'
        out['seconds']=time.monotonic()-started;save()
    if any(r['runtime_exists'] or r['bindings'] or r['observer_active'] for r in out['after']):
        raise ValueError('B8_CONTRAST_NOT_CLEAN')
    return out
