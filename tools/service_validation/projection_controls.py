"""Independent replay of the isolated projection controls; no device access."""
from math import prod


def check(value, reason):
    if not value:
        raise ValueError(reason)


def expected(k):
    """Compute unique sign orderings and reference bounds independently."""
    fp32 = (2**24 - 1) * 2**104
    high = next(e for e in range(64) if k//2 * 4**e > fp32)
    # At these power-of-two lengths, block size >= K/2 is the half control.
    check(k in (1024,2048,4096), 'PROBE_K')
    yield 'half',high-1,False
    yield 'half',high,True
    for size in (1024,512,256,1):
        if size < k//2:
            yield ('block'+str(size) if size>1 else 'alternating'),high,size*4**high > fp32


def counts(value, columns):
    check(value['shape']==[1,columns] and value['dtype']=='torch.bfloat16','PROBE_SHAPE')
    keys=('positive_inf','negative_inf','nan','finite_nonzero','zeros')
    check(all(type(value[k]) is int and value[k]>=0 for k in (*keys,'nonfinite'))
          and sum(value[k] for k in keys)==columns and
          sum(value[k] for k in keys[:3])==value['nonfinite'], 'PROBE_COUNTS')
    return {k:value[k] for k in keys}


def examine(event, app, model):
    q=model=='q4'
    dispatch='aten.linear.default' if q else 'vllm.unquantized_gemm.default'
    site='language_model.lm_head' if q else 'language_model.model.layers.0.self_attn.wo_b'
    columns,k=(124160,2048) if q else (5120,4096)
    check(event['site']==site and not event['truncated'] and not event['qualified']
          and len(event['applications'])==1, 'PROBE_SITE')
    if q:
        check(event['rows']==1 and event['valid']==[0] and not event['bias']
              and event['gathers']==[True], 'PROBE_ROW')
    else:
        check(event['actual']==event['attention_rows']==event['hidden_rows']==1
              and event['reduce_results'] and event['projected_return'] and event['post_input'],
              'PROBE_ROW')
    edge='vllm.all_gather.default' if q else 'vllm.all_reduce.default'
    check(sum(e['op']==edge and e['local_inputs']==[0] for e in event['edges'])==1,
          'PROBE_ORIGINAL_READER')
    check(app['dispatch']==dispatch and app['weight_view']=='direct' and not app['bias']
          and not app['native_call_proven'] and not app['qualified'], 'PROBE_DISPATCH')
    for key,shape in [('input',[1,k]),('weight',[columns,k]),('output',[1,columns])]:
        tensor=app[key]
        check(tensor['shape']==shape and tensor['format']==2 and tensor['dtype']=='torch.bfloat16'
              and tensor['device']==app['input']['device'] and tensor['stride']==[shape[1],1]
              and (prod(shape)+tensor['offset'])*2<=tensor['backing_bytes']<=512<<20, 'PROBE_STORAGE')
    compare=app['comparison']
    check(compare['business_consumed'] is False and compare['native_proven'] is False
          and compare['accumulator_proven'] is False, 'PROBE_SCOPE')
    counts(compare['baseline'],columns)
    check(compare['baseline']['nonfinite']==0 and compare['reserve']==(2<<30)+2*columns
          and compare['free_bytes']>=compare['reserve']+2*(columns*k+4*k), 'PROBE_BASELINE')
    cases=list(expected(k))
    check(len(compare['controls'])==len(cases),'PROBE_COUNT')
    results=[]
    for r,(pattern,exponent,bound) in zip(compare['controls'],cases):
        check(r['dispatch']==dispatch and r['k']==k and r['exponent']==exponent
              and r['product_exponent']==exponent*2 and r['pattern']==pattern
              and r['exact_dot']==0 and r['operands_verified'] is True
              and r['reference_prefix_exceeds_fp32'] is bound, 'PROBE_REFERENCE')
        results.append(dict(order=pattern,exponent=exponent,reference_exceeds=bound,
                            counts=counts(r['observed'],columns)))
    def observed(case):
        c=case['counts']
        return c['nan']+c['positive_inf']+c['negative_inf']
    # Summarize, don't assert that any particular control must overflow.
    low,high,*orders=results
    evidence=dict(low_all_zero=low['counts']['zeros']==columns,
                  half_nonfinite=observed(high),
                  same_amplitude_zero=[case['order'] for case in orders
                                       if case['counts']['zeros']==columns],
                  same_amplitude_nonfinite=[case['order'] for case in orders if observed(case)])
    return dict(rank=event['rank'],call=event['call'],k=k,columns=columns,site=site,
                local_observations=evidence,
                dispatch=dispatch,original_reader=edge,controls=results)


def replay(verified, *, model, wheel):
    """Read an already authenticated survey. Never give trial or product access."""
    check(model in ('q4','v41') and verified['build']['sha256']==wheel,
          'PROBE_ARTIFACT')
    survey=verified['survey']
    check(not survey['injections'] and not survey['qualified']
          and not survey['actual_native_symbol'] and not survey['accumulator_proven'],
          'PROBE_GRANT')
    checks={}
    for i,batch in enumerate(survey['business']):
        for rank,steps in batch['steps'].items():
            for step in steps:
                for a in step['applications']:
                    check(not any(f in a for f in ('control_error','control_skip')), 'PROBE_INCOMPLETE')
                    if 'comparison' not in a:
                        continue
                    check(rank==str(step['rank']) and step['tp']==[0,1] and i==0
                          and rank not in checks, 'PROBE_OWNER')
                    checks[rank]=examine(step,a,model)
    check(set(checks)=={'0','1'} and checks['0']['call']==checks['1']['call'],'PROBE_PAIR')
    return dict(wheel=wheel,model=model,scope='isolated-local-control',tp=[0,1],
                original_digests=survey['jsonl_sha256'],checks=checks,
                injections=0,control_sent_to_reader=False,accumulator_proven=False,
                native_proven=False,qualification_granted=False)
