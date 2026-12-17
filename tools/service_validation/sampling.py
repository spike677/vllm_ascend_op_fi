"""Independent checks for two different random-sampling deployments. No product imports."""
import re

NAME = 'b3.row24.sampling_noise_bias'
PUBLIC = 'sampling.noise_bias'
CDF = ('categorical_sample', 'repeat_counter', 1, '3.0.0')
EXP = ('probs.div_.argmax', 'exponential_noise', 65536, '3.1.0')
SOURCES = {
    "q4": {
        "vllm_ascend.worker.v2.model_runner": "d19e22ad00e55a8769d2837c9be8e7ec668b4dce35e552d21b0c767213dbf066",
        "vllm.v1.worker.gpu.sample.sampler": "984b334c4d996550481d9bae4d9ccd57b3c208ad3fe1579d9c9f794e0be58b40",
        "vllm_ascend.triton_kernel_overrides": "1c7f4f935a1883dcee9b806c00f3e4bf31a9617e67d4e82b2f06a54cf2d40c3e",
        "vllm_ascend.ops.triton.sample.categorical_sample": "bb47a7b5285fe266a3119b254ed53dd6bb0eead44e1d37f991e9b772b30ecf3a",
        "vllm.triton_utils.dispatcher": "b7827576f02fba67c55fc99cd72f69825c2b20ea5136cb5f87c2136f319fa185",
        "vllm.v1.worker.gpu.model_runner": "50b8ca4107a579fcf9a889c55325624ea7a5c9c120b0bb9f85e37941a854bc72"
    },
    "v41": {
        "vllm_ascend.worker.v1.model_runner": "9a7092b0a88a40692c6e4f7bae31dace61a01de7213ae94af909e597bdaa5ea6",
        "vllm.v1.sample.sampler": "a67286eb78aac98185b6922ac33d8c754ca5ff9788d893965ba52f2b5a0e18d1",
        "vllm_ascend.sample.sampler": "9a571abd9ee3e9203e0487c32f8d270591a0631226c3fa83d69fef86b426edd4"
    }
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(v):
    return isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) is not None


def site_check(group, micro):
    check(set(group) == {'0','1'}, 'SAMPLING_RANKS')
    model = 'v41' if micro else 'q4'
    consumer, mode, gain, version = EXP if micro else CDF
    for i in (0,1):
        s = group[str(i)]
        check(s['site'] == ('sampler.exponential_noise' if micro else 'sampler.categorical_sample')
              and s['method'] == ('V41Sampling' if micro else 'Q4Sampling')
              and sha(s['witness']) and s['role']=='sampler', 'SAMPLING_SITE')
        check(s['dispatch']==dict(sources=SOURCES[model], model=model, consumer=consumer,
                                   mode=mode, gain=gain, version=version), 'SAMPLING_ROUTE')
        cls = ('vllm_ascend.sample.sampler.AscendSampler' if micro else
               'vllm.v1.worker.gpu.sample.sampler.Sampler')
        check(s['operands']==s['replica']==dict(sampler=cls, transient=True, draws='framework')
              and s['ownership']==dict(members=[0,1], member=i, layout='unsharded_sampler'),
              'SAMPLING_OWNER')


def recipe_check(recipe):
    micro = recipe['consumer']==EXP[0]
    check(recipe['name']==NAME and recipe['role']=='sampler'
          and (recipe['consumer'],recipe['mode'],recipe['gain'],recipe['semantic_version']) ==
          (EXP if micro else CDF), 'SAMPLING_CONTRACT')
    return micro


def sample_values(x, micro):
    rows, f = x['rows'], x['read']
    n, valid, cols = f['rows'], f['valid'], f['columns']
    check(type(n) is int and 1<=n<=8 and type(cols) is int and cols>=2
          and len(set(rows))==len(rows) and all(type(i) is int and 0<=i<n for i in rows)
          and len(f['random'])==n and all(type(i) is bool for i in f['random'])
          and valid==[i for i in rows if f['random'][i]] and valid, 'SAMPLING_ELIGIBILITY')
    check(f['restored'] is True and f['before']==f['after'] and sha(f['before'])
          and sha(f['chosen']), 'SAMPLING_KEEP_INPUT')
    if micro:
        indices=f['overrides']
        check(len(set(indices))==len(indices) and all(type(i) is int and 0<=i<n for i in indices)
              and f['full_draw'] is (len(indices)!=n)
              and f['changed']==len(valid)*(cols//2)
              and sha(f['divisor']) and f['reference']==f['divisor']!=f['before']
              and all(sha(f[k]) for k in ('probabilities','quotient','random_choices')),
              'SAMPLING_DRAW_CONSUMPTION')
    else:
        before, after = f['source_positions'], f['counters']
        check(len(f['state_indices'])==len(set(f['state_indices']))==len(before)==n
              and all(type(p) is int and p>=0 for p in before) and sha(f['logits'])
              and after==[p % CDF[2] if i in valid else p for i,p in enumerate(before)]
              and f['changed']==sum(b!=a for b,a in zip(before,after))>0
              and sha(f['counter']) and f['counter']!=f['before'], 'SAMPLING_COUNTER')
    return dict(step=x['step'],valid=rows,selected=valid,changed=f['changed'],
                data=f['before'],operand=f['divisor' if micro else 'counter'],chosen=f['chosen'])


def samples(recipe, records, snapshots, rank):
    micro=recipe_check(recipe)
    check(records and not snapshots and rank in (0,1),'SAMPLING_MEASURE')
    out={}
    for k,x in records.items():
        check(k==str(len(x['rows']))+'-random','SAMPLING_MEASURE_WAVE')
        out[k]=sample_values(x,micro)
    return out


def report(r, micro):
    t = r['sampling']
    reader,mode,gain,version = EXP if micro else CDF
    check((r['reader'],r['mode'],r['gain'],t['version'])==(reader,mode,gain,version)
          and r['role']=='sampler' and t['operation']==mode and not r['persistent_writes']
          and not any(r[k] for k in ('first_failure','missing','rejected')), 'SAMPLING_READ')
    counts = {k:t[k] for k in ('valid','eligible','greedy','discarded','changed','mixed')}
    check(all(type(i) is int and i>=0 for i in counts.values()) and
          t['valid']==t['eligible']+t['greedy'] and t['eligible']==r['readers']
          and t['discarded']==r['padding'] and t['mixed']<=min(t['eligible'],t['greedy'])
          and sum(int(k.split('-')[0])*n for k,n in r['batches'].items())==t['valid'],
          'SAMPLING_COUNTS')
    return counts


def wave(current, previous, *, micro, random, greedy=0):
    """Counts are valid output rows, independent of the number of scheduler steps."""
    check(set(current)==set(previous)=={0,1}, 'SAMPLING_GROUP')
    joined=[]
    for i,r in current.items():
        t=report(r,micro)
        prior=report(previous[i],micro) if previous[i] else {}
        delta={k:n-prior.get(k,0) for k,n in t.items()}
        check(min(delta.values())>=0 and delta['eligible']==random and delta['greedy']==greedy
              and (delta['changed']>0)==bool(random), 'SAMPLING_DELTA')
        joined.append(delta)
    check(joined[0]==joined[1] and len({r['membership_sha256'] for r in current.values()})==1,
          'SAMPLING_MEMBERSHIP')
    return dict(verified=True,**joined[0])


def request(r, *, greedy=False):
    check(r['sampling']==dict(temperature=0 if greedy else 0.8, seed=42, ignore_eos=True)
          and len(r['tokens'])==len(r['prompts'])>0, 'SAMPLING_REQUEST')
    return sum(map(len,r['tokens']))
