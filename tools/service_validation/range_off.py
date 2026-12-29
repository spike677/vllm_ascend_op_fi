"""Offline diagnostics for the Qwen4 range trial, outside formal score matching."""
import hashlib
import json
from pathlib import Path
import tarfile
from itertools import permutations, product

if __package__:
    from .replay.receipts import OUTPUT, check, pack, read, read_archive, sha
    from .service_trial21 import RANGE_WHEEL
else:
    from replay.receipts import OUTPUT, check, pack, read, read_archive, sha
    from service_trial21 import RANGE_WHEEL

FORMAL = 'eb6a1b89783d79f2c5536a1b44a7ed512aca241d21928b0bed7cca5ec3258c5a'
MEASURED = '3d3fb332a9e5c2d16be698690fb9a2f31de23f48c8c09e2f1894933cb35f6718'
PROBE = 'd05556af1de0500ed37aa570b12c3dca1678509a05098d662f75a305a31ff30d'
CONTROL = '403fd6bad0e226e74c49d427f5348a2de1c1777e0224642431c2455b0833eb64'
ROOT = 'attempt-0/full_k_cancellation-'
PHASES = ('base','work-0','work-1','work-2','work-3','restored')
WIDTHS = (3,1,1,2,3,3)


def candidates(waves,tokens):
    """Conditional on consecutive decoding, greedy choice, no extra or masked rows.

    Keep all within-step permutations and all request arrival orders. This
    does not supply an observed sample mask or a verified scoring identity.
    """
    check([len(w) for w in waves]==[1,2,3,3,2,1] and len(tokens)==3
          and all(len(row)==4 for row in tokens),'RANGE_OFF_SHAPE')
    results = []
    for arrival in permutations(range(3)):
        paths = []
        for step,wave in enumerate(waves):
            live = [(i,step-start) for start,i in enumerate(arrival) if start<=step<start+4]
            possible = [order for order in permutations(live)
                        if all(tokens[c][p] in row['max_ids'] for row,(c,p) in zip(wave,order))]
            paths.append(possible)
        for path in product(*paths):
            results.append({(c,p):(step,k) for step,order in enumerate(path)
                            for k,(c,p) in enumerate(order)})
    return dict(assignments=len(results),
                second_first=[waves[t][k] for t,k in sorted({m[1,0] for m in results})],
                observed_sampling_mask=False,verified_row_binding=False)


def raw_case(tag,expected,control=False):
    base = Path('.codex-tmp/dcat-blue-1215-service-'+tag)
    raw,h,meta = read_archive(base)
    reviewed = read(OUTPUT/(tag+'-review.json'))
    check(meta['archive']==expected==reviewed['archive'] and meta['build']['sha256']==RANGE_WHEEL
          and meta['guard_ended'] and reviewed['release']['removed']
          and reviewed['release']['exit']==0 and reviewed['no_process_after']==[2,5]
          and reviewed['device']['result']=='FINISHED','RANGE_OFF_ARCHIVE')
    check(json.loads(raw['in/inputs.json'])['service_probe20.py']==(CONTROL if control else PROBE),
          'RANGE_OFF_PROTOCOL')
    with tarfile.open(base/'evidence.tar.gz') as tar:
        replies = {f.name:tar.extractfile(f).read() for f in tar
                   if f.isfile() and f.name.startswith('device/') and f.name.endswith('.raw')}
    def get(label):
        path = 'device/'+label
        answer = replies[path+'.raw']
        check(sha(answer)==h[path+'.raw'],'RANGE_OFF_RAW')
        doc = json.loads(raw[path+'.json'])
        choices = sorted(json.loads(answer)['choices'],key=lambda r:r['index'])
        check([r['index'] for r in choices]==list(range(len(doc['prompts'])))
              and [r['text'] for r in choices]==doc['text']
              and [r['token_ids'] for r in choices]==doc['tokens']
              and all(len(r['token_ids'])==4 and r.get('logprobs') is None for r in choices)
              and doc['cached']==0 and json.loads(answer)['usage']['prompt_tokens_details']['cached_tokens']==0,
              'RANGE_OFF_CHOICE')
        return dict(doc,raw_sha256=h[path+'.raw'])
    return base,raw,h,reviewed,get


def probe():
    import numpy as np
    if __package__:
        from .replay.controls import report
    else:
        from replay.controls import report
    trace=report('qx35')
    check(trace==read(OUTPUT/'qx35-logits.json') and trace['same_indices']
          and trace['range_proof']['finite_before_and_after'],'RANGE_OFF_LOGITS')
    folder,raw,h,run,get = raw_case('qxe35',MEASURED)
    labels=ROOT+'dcat/'
    start=trace['range_proof']['before']
    end=start+sum(w['last']-w['first']+1 for w in trace['range_proof']['waves'])
    observed={}
    with tarfile.open(folder/'evidence.tar.gz') as tar:
        for label,first in (('base',start-5),('restored',end+1)):
            reply=get(labels+label)
            waves=[]
            for step in range(first,first+6):
                name=f'device/logits-rank-0/{step:05d}.bin'
                buf=tar.extractfile(name).read()
                check(sha(buf)==h[name],'RANGE_OFF_BITS')
                values=(np.frombuffer(buf,dtype='<u2').astype('<u4')<<16).view('<f4').reshape(-1,248320)
                check(np.isfinite(values).all(),'RANGE_OFF_NONFINITE')
                waves.append([dict(step=step,row=i,logit220=float(x[220]),logit561=float(x[561]),
                                   max_ids=np.flatnonzero(x==x.max()).tolist())
                              for i,x in enumerate(values)])
            observed[label]=dict(candidates(waves,reply['tokens']),first=first,
                                 available_220_rows=[r for w in waves for r in w if 220 in r['max_ids']],
                                 raw_sha256=reply['raw_sha256'])
    return dict(measurement=MEASURED,formal_logits_available=False,windows=observed,control_only=True,
                assumption='Last six calls per OFF interval, one active row per step and no sampling mask. '
                           'Candidate checks only. Do not bind a formal choice or assign a score.',
                qualified=False)

def compare_control(tag='qxplain35'):
    if __package__:
        from .replay.controls import compare
    else:
        from replay.controls import compare
    from collections import Counter
    plain=read(OUTPUT/(tag+'-review.json'))
    _,raw,h,control,fetch=raw_case(tag,plain['archive'],True)
    _,_,_,formal,get=raw_case('qx35',FORMAL)
    check(control['release']['reason']=='plain' and control['plain_preflight']['plugin'] is False
          and 'device/identity.json' not in raw and 'device/scoped-trial.json' not in raw
          and control['device']['image']==formal['device']['image'],'RANGE_PLAIN_IDENTITY')
    check(h['in/range-requests.json']==json.loads(raw['in/inputs.json'])['range-requests.json'],
          'RANGE_PLAIN_REQUEST_HASH')
    cfg=json.loads(raw['in/range-requests.json'])
    check(cfg['source']==FORMAL and len(cfg['starts'])==len(WIDTHS),'RANGE_PLAIN_ORIGINAL')
    reference=[get(ROOT+'dcat/'+name) for name in PHASES]
    check(cfg['starts']==[round(x['started']-reference[0]['started'],5) for x in reference],
          'RANGE_PLAIN_TIMING')
    primary=reference[0]['tokens'][1]
    alternate=reference[-1]['tokens'][1]
    check(primary==[220,18,11,220] and alternate==[561,24959,303,34217]
          and reference[0]['prompts']==cfg['prompts']==reference[-1]['prompts'],
          'RANGE_SECOND_ORIGINAL')
    pair_count=19
    results=[]
    stages=Counter()
    first=Counter()
    other_choices=Counter()
    for i in range(pair_count):
        rec=[]
        for j,n in enumerate(WIDTHS):
            doc=fetch(f'pair-{i:02d}-{j}')
            check(doc['prompts']==cfg['prompts'][:n]==reference[j]['prompts']
                  and not doc.get('cache_salt'),'RANGE_PLAIN_COMPARABLE')
            if not j:
                origin=doc['started']
            match=None
            if n==3:
                ids=doc['tokens'][1]
                first[str(ids[0])]+=1
                match='primary' if ids==primary else 'alternate' if ids==alternate else 'other'
                stages[PHASES[j]+'_'+match]+=1
                for k,tokens in enumerate(doc['tokens']):
                    if tokens==alternate:
                        other_choices[str(k)]+=1
            rec.append(dict(phase=PHASES[j],offset=round(doc['started']-origin,5),
                            raw=doc['raw_sha256'],second_match=match))
        results.append(rec)
    return dict(archive=control['archive'],formal=FORMAL,plain=tag,token_only=True,temperature=0,
                seed=42,target_index=1,second_baseline=primary,second_alternate=alternate,
                original_offsets=cfg['starts'],cache_hits=0,steps=results,
                triples=3*pair_count,matched_phase=pair_count,by_phase=dict(stages),
                first_token=dict(first),same_sequence_by_choice=dict(other_choices),
                plain_comparison=compare(tag,'qx35'),no_writes=True,
                observed_sampling_mask=False,proven_cause=False,qualification_granted=False)
