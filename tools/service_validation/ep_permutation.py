"""Offline replay of signed expert destinations. No service actions or write permit."""
from collections import Counter
from hashlib import sha256
import json

import torch

from dcatpfi_tools.service_ep_observer import fingerprint
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_catalogue import CONTRACTS, OVERFLOW_NAME
from fault_injection.b3.service_dispatch_ops import checked_dispatch, overflow_weights
from ep_observation_review import one, review
from replica_archive import check

_FIELDS = ('sha256','dtype','shape')
_DTYPE = {'torch.int32':torch.int32,'torch.int64':torch.int64}


def matrix(record, data):
    check(record['dtype'] in _DTYPE, 'EP_INDEX_TYPE')
    t = torch.tensor(data,dtype=_DTYPE[record['dtype']]).reshape(record['shape'])
    check(fingerprint(t)==record, 'EP_INDEX_CONTENT')
    return t


def equal_bits(summary, part):
    return all(summary[k]==part[k] for k in _FIELDS)


def classes(records, step):
    """Use the two scheduler frames. A DP placeholder can have positive token counts."""
    spans, tags = [], []
    for i,r in enumerate(records):
        n=step['valid'][i]
        x=r['scheduler']
        if n:
            check(not x['dummy'] and n==sum(x['counts'])==r['local'], 'EP_LENGTHS')
            spans.append(Span('source-'+str(i), i*step['extent'], i*step['extent']+n))
        else:
            check(x['dummy'] and r['local']==1, 'EP_HOLE')
        tags.extend((['valid']*n if n else ['dummy'])+['pad']*(step['extent']-r['local']))
    return spans,tags


def statuses(meta, height, width):
    check(meta['shape']==[height,width] and meta['dtype'] in
          ('torch.float32','torch.bfloat16','torch.float16'), 'EP_FLOAT_GEOMETRY')
    counts=[meta[key] for key in ('nan','posinf','neginf')]
    check(all(len(seq)==height and all(type(i) is int and 0<=i<=width for i in seq)
              for seq in counts),'EP_FLOAT_COUNTS')
    totals=[sum(row) for row in zip(*counts,strict=True)]
    check(max(totals)<=width,'EP_NONFINITE_COUNT')
    return totals


def check_data(rows, step):
    size=step['extent']
    gathers=[one([x for x in r['events'] if 'source' in x], 'all_gather') for r in rows]
    for x in gathers:
        check(x['gathered']==gathers[0]['gathered'] and len(x['parts'])==2 and
              all(equal_bits(y['source'],p) for y,p in zip(gathers,x['parts'],strict=True)),
              'EP_SOURCE_CHANGE')
        statuses(x['source'],size,256)
    return gathers[0]['gathered']


def trace(rows, step, owners):
    """The original all-bit criterion is mandatory for the strict audit."""
    return _trace(rows, step, owners, strict=True)


def _trace(rows, step, owners, *, strict, destinations=None):
    spans,tags=classes(rows,step)
    scores=check_data(rows,step)
    n=len(tags)
    bad=Counter()
    results=[]
    comparisons=[]
    first=None
    for dst,r in enumerate(rows):
        calls=r['events']
        check(r['sequence_parallel'] is False, 'EP_SP')
        sel=one(calls,'_select_experts')
        sent=one(calls,'token_dispatch')
        consumed=one(calls,'npu_moe_token_unpermute')
        fused=one(calls,'fused_experts')
        check(sel['scores']==scores and sent['shared_input'] is False, 'EP_SCORE_READER')
        check(sel['selected']==fused['ids'], 'EP_SELECTION_TO_DISPATCH')
        check(sel['weights']==sent['weights'], 'EP_WEIGHT_TRANSFER')
        check(sent['expanded_digest']==consumed['expanded_digest'], 'EP_PERMUTATION_CHANGE')
        expected, observed = sent['converted'], consumed['weights']
        if strict:
            check(expected==observed, 'EP_PROBS_CHANGE')
        check({k:v for k,v in expected.items() if k!='sha256'}==
              {k:v for k,v in observed.items() if k!='sha256'},'EP_PROBS_CLASS')
        comparisons.append(dict(owner=dst, exact=expected==observed,
                                expected=expected['sha256'], observed=observed['sha256'],
                                all_nan=sum(observed['nan'])==n*8,
                                dummy_nan=sum(v for v,key in zip(observed['nan'],tags,strict=True)
                                              if key=='dummy'),
                                valid_positions=tags.count('valid')))
        source=matrix(sel['logical'],sel['selected'])
        ids=matrix(sent['physical'],fused['ids'])
        signed=matrix(consumed['expanded_digest'],consumed['expanded'])
        check(source.shape==ids.shape==signed.shape==(n,8),'EP_ID_WIDTH')
        finite=consumed['finite']
        check(len(finite)==n and all(len(row)==8 and all(type(b) is bool for b in row)
                                    for row in finite),'EP_FINITE_BITS')
        readers=statuses(consumed['weights'],n,8)
        check(readers==[row.count(False) for row in finite], 'EP_FINITE_COUNTS')
        lead=statuses(scores,n,256)
        selected=statuses(sel['weights'],n,8)
        masked=statuses(sent['masked'],n,8)
        for i,key in enumerate(tags):
            if key=='valid':
                check(not (lead[i] or selected[i] or masked[i] or readers[i]),'EP_NONFINITE_BUSINESS')
            bad[key+'_score_nonfinite']+=lead[i]
            bad[key+'_weight_nonfinite']+=selected[i]
            bad[key+'_masked_nonfinite']+=masked[i]
            bad[key+'_reader_nonfinite']+=readers[i]
            bad[key+'_reader_nan']+=consumed['weights']['nan'][i]
            for k,e in enumerate(fused['ids'][i]):
                if e in owners[dst] or not consumed['effective'][i][k]:
                    continue
                cause='finite_nonzero' if finite[i][k] else 'nonfinite'
                bad[key+'_nonlocal_'+cause]+=1
        if not spans:
            continue
        local=owners[dst]
        check(local==list(range(local[0],local[0]+128)),'EP_CONTIGUOUS_OWNER')
        plan=checked_dispatch(source,ids,signed.flatten(),torch.tensor(fused['counts']),spans,
                              experts=256,local_start=local[0])
        check(len(plan.valid)==sum(step['valid']),'EP_VALID')
        if destinations is not None:
            destinations.append(plan)
        if first is None:
            first=(plan.logical,plan.valid)
        check(first==(plan.logical,plan.valid), 'EP_DIFFERENT_DOMAIN')
        # The recorded booleans prove participation only. These CPU 0/1 inputs
        # are an order diagnostic, never a claim of actual instruction execution.
        indicator=torch.tensor(consumed['effective'],dtype=torch.bfloat16)
        after,m=overflow_weights(plan,indicator,CONTRACTS[OVERFLOW_NAME])
        check(torch.equal(after[[k!='valid' for k in tags]],indicator[[k!='valid' for k in tags]]),
              'EP_PADDING_CHANGED')
        results.append(dict(stats=m,negative_indices=int((signed<0).sum()),
                            order_sha256=sha256(json.dumps(plan.local_order).encode()).hexdigest()))
    check(sum(bad.get('dummy_nonlocal_'+k,0) for k in ('nonfinite','finite_nonzero'))
          ==sum(map(sum,step['dummy_nonlocal'])),'EP_ABNORMAL_BITS')
    if results:
        a,b=[x['stats'] for x in results]
        check(all(a[k]==b[k] for k in ('expert','capacity','assigned','valid_rows','over_capacity'))
              and a['owned'] is not b['owned'] and a['changed']+b['changed']==a['over_capacity'],
              'EP_GLOBAL_SCOPE')
    return dict(step=step['sequence'],nonfinite_and_nonlocal=dict(bad),cpu_reference=results,
                comparisons=comparisons)

def signed_review(files,report):
    return _permutation(files,report,strict=True)


def permutation_diagnostic(files,report):
    """Disjoint evidence only. Never upgrades a byte mismatch to a pass."""
    return _permutation(files,report,strict=False)


def _permutation(files,report,*,strict):
    proof=review(files,report)
    order=proof['ordered_dp']
    docs=json.loads(files['device/'+proof['run']+'-api-0/discovery-final.json'])
    by_rank={r['rank']:r['ep_observation'] for r in docs['status']}
    schemas = [z.get('schema') for z in by_rank.values()]
    check(all(type(v) is int and v in (2,3) for v in schemas) and
          len(set(schemas))==1,'EP_SCHEMA')
    owners=[report['groups']['experts_by_ep'][str(report['census']['ep'].index(rank))]
            for rank in order]
    records=[by_rank[rank]['rows'] for rank in order]
    details=[_trace(rows, step, owners, strict=strict) for rows,step in
             zip(zip(*records,strict=True),proof['steps'],strict=True)]
    totals=Counter()
    for row in details:
        totals.update(row['nonfinite_and_nonlocal'])
    plans=[z['cpu_reference'] for z in details if z['cpu_reference']]
    check(len(plans)+proof['both_idle']==proof['calls_per_worker'],'EP_ACTIVE')
    contrasts = [v for row in details for v in row['comparisons']]
    differences = [v for v in contrasts if not v['exact']]
    proof.update(details=details, totals=dict(totals),
                 comparison_scope='strict' if strict else 'diagnostic',
                 batch_bit_matches=len(contrasts)-len(differences),
                 batch_bit_mismatches=len(differences),
                 mixed_unresolved=sum(bool(v['valid_positions']) for v in differences),
                 strict_check_passed=bool(strict and not differences),
                 first_error='COLD_EP_PROBS_CHANGE' if differences else None,
                 business_positions=sum(proof['demand']),
                 valid_reader_finiteness_proven=True,
                 owner_slot_checks=len(plans),signed_indices_observed_before_abs=True,
                 cpu_over_capacity_steps=sum(bool(p[0]['stats']['over_capacity']) for p in plans),
                 cpu_excess=sum(p[0]['stats']['over_capacity'] for p in plans),
                 actual_overflow_writes=0, selector_changes_proven=False,
                 permission_granted=False)
    return proof
