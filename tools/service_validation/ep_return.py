"""Per-row read-only replay for the two-source Qwen4 AllGather diagnostic."""
from collections import Counter
from hashlib import sha256
import json
import re

from ep_observation_review import one
from ep_permutation import classes, permutation_diagnostic
from replica_archive import check


def bits(witness, n, width, original=None):
    check(witness['shape']==[n,width] and witness['dtype']=='torch.bfloat16', 'EP_ROW_GEOMETRY')
    rows, bad = witness['digests'], witness['nonfinite']
    check(len(rows)==len(bad)==n and all(type(v) is int and 0<=v<=width for v in bad)
          and all(type(v) is str and re.fullmatch('[0-9a-f]{64}', v)
                  for v in (witness['sha256'], *rows)), 'EP_ROW_FORMAT')
    if original is not None:
        check(all(witness[k]==original[k] for k in ('shape','dtype','sha256'))
              and bad==[a+b+c for a,b,c in zip(original['nan'],original['posinf'],
                                             original['neginf'],strict=True)], 'EP_ROW_PARENT')
        codes = witness['nan_bits']
        check(isinstance(codes,list) and all(isinstance(k,str) and re.fullmatch('[0-9a-f]{4}',k)
              and (int(k,16) & 0x7fff) > 0x7f80 for k in codes)
              and codes == sorted(set(codes)) and bool(codes) == any(original['nan'])
              and len(codes) <= sum(original['nan']), 'EP_NAN_ENCODING')
        if len(codes) == 1:
            repeated = sha256(int(codes[0],16).to_bytes(2,'little') * width).hexdigest()
            check(all(count != width or h == repeated for count,h in
                      zip(original['nan'],rows,strict=True)), 'EP_NAN_ROW_BITS')
    return rows, bad


def route(events, tags, local, extent, active):
    """Check weights and return data on both sides of the DP collective.

    The inputs and the outputs of ReduceScatter are different computations.
    Equality is required only through the unchanged edges on either side.
    """
    n = len(tags)
    dispatch = one(events, 'token_dispatch')
    reader = one(events, 'npu_moe_token_unpermute')
    reference = dispatch['reference_rows']
    observed = reader['received_rows']
    before, x = bits(reference,n,8,dispatch['converted'])
    after, y = bits(observed,n,8,reader['weights'])
    check(x==y and (before==after)==(reference['sha256']==observed['sha256']), 'EP_ROW_DIGEST')
    result = Counter()
    for i,tag in enumerate(tags):
        if tag=='valid':
            check(not x[i], 'EP_BUSINESS_FINITE')
        if before[i]!=after[i]:
            check(tag=='dummy' and x[i]==dispatch['converted']['nan'][i]==8
                  and reader['weights']['nan'][i]==8, 'EP_ROW_PROBS_CHANGE')
            result['dummy_nan_mismatch']+=1
        else:
            result[tag+'_exact']+=1
    combine = one(events,'token_combine')['combined']
    scatter = one(events,'reduce_scatter')
    check(reader['unpermuted']==combine==scatter['scatter_input'], 'EP_COMBINE_READER')
    _, merged_bad = bits(combine,n,2048)
    for tag,bad in zip(tags, merged_bad, strict=True):
        check(tag!='valid' or not bad,'EP_NONFINITE_COMBINE')
        result[tag+'_combine_nonfinite']+=bad
    returned = one(events,'finalize')['returned']
    full,z = bits(scatter['scatter_output'],extent,2048)
    final,f = bits(returned,local,2048)
    check(0<local<=extent and full[:local]==final and z[:local]==f, 'EP_RETURN_CROP')
    if active:
        check(local==active and not any(f), 'EP_NONFINITE_RETURN')
        result['valid_returned']+=active
    else:
        result['dummy_return_nonfinite']+=sum(f)
    return dict(counts=dict(result), expected_nan=reference['nan_bits'], actual_nan=observed['nan_bits'],
                combined=combine['sha256'], returned=returned['sha256'])


def return_review(files, report):
    previous = permutation_diagnostic(files,report)
    raw = json.loads(files['device/'+previous['run']+'-api-0/discovery-final.json'])
    ranks = {x['rank']:x['ep_observation'] for x in raw['status']}
    check(all(x['schema']==3 for x in ranks.values()), 'EP_RETURN_SCHEMA')
    steps = [ranks[i]['rows'] for i in previous['ordered_dp']]
    totals = Counter()
    details = []
    for records,step in zip(zip(*steps,strict=True),previous['steps'],strict=True):
        _, tags = classes(records,step)
        pair = []
        for i,record in enumerate(records):
            item = route(record['events'], tags, record['local'], step['extent'], step['valid'][i])
            pair.append(item)
            totals.update(item['counts'])
        details.append(dict(sequence=step['sequence'],valid=step['valid'],receipts=pair))
    positions = previous['business_positions']
    check(totals['valid_returned']==positions and totals['valid_exact']==positions*2 and positions>0,
          'EP_RETURN_COVERAGE')
    return dict(source=report['archive'],run=report['run'],wheel=report['wheel'],
                ordered_dp=previous['ordered_dp'],site=previous['site'],sources=previous['sources'],
                actual_business_positions=positions, totals=dict(totals), details=details,
                original_whole_batch_error=previous['first_error'],
                original_batch_mismatches=previous['batch_bit_mismatches'],
                original_batch_matches=previous['batch_bit_matches'],
                strict_batch_passed=not previous['batch_bit_mismatches'],
                effective_weight_bits_verified=True, return_crop_verified=True,
                scatter_math_verified=False, tp_sum=False, injected=False, qualification_granted=False)
