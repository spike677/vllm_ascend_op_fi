"""Complete request slices, with strict coverage of every original hidden row."""
from math import prod
from .records import canonical,hexsha


def normalized(calls):
    # Historical originals cannot acquire evidence which was never collected.
    if not any('request_tensors' in c for c in calls):
        return sorted(calls,key=lambda c:canonical(c['requests']))
    result=[];seen=set()
    for call in calls:
        rows=call.get('request_tensors');whole=call.get('tensors',[])
        if not rows or not whole or len(rows)!=len(call.get('requests',[])):
            raise ValueError('HIDDEN_REQUEST_SLICE_COVERAGE_REQUIRED')
        offset=0
        for row,identity in zip(rows,call['requests']):
            key=(row['logical_request'],row['generation_position'])
            if key in seen or identity!={k:row[k] for k in ('logical_request','generation_position')}:
                raise ValueError('HIDDEN_REQUEST_SLICE_JOIN_INVALID')
            seen.add(key)
            n=row.get('count');prompt=row.get('prompt_length')
            if (type(n) is not int or type(prompt) is not int or prompt<=0 or n<=0
                    or row.get('offset')!=offset or n!=(prompt if key[1]==0 else 1)
                    or type(key[1]) is not int or not 0<=key[1]<4):
                raise ValueError('HIDDEN_REQUEST_INTERVAL_UNPROVEN')
            parts=row.get('tensors',[])
            if len(parts)!=len(whole):raise ValueError('HIDDEN_REQUEST_TENSOR_COUNT')
            for part,full in zip(parts,whole):
                if (len(full.get('shape',[]))!=2 or part.get('shape')!=[n,*full['shape'][1:]]
                        or part.get('dtype')!=full.get('dtype') or not hexsha(part.get('sha256'))):
                    raise ValueError('HIDDEN_REQUEST_SLICE_SHAPE_OR_SHA')
                nf=part.get('nonfinite',{})
                if (nf.get('elements')!=prod(part['shape']) or any(type(nf.get(k)) is not int or nf[k]<0 for k in ('nan','posinf','neginf'))
                        or sum(nf[k] for k in ('nan','posinf','neginf'))>nf['elements']):
                    raise ValueError('HIDDEN_REQUEST_SLICE_NONFINITE_INVALID')
            offset+=n
            result.append(dict(logical_request=key[0],generation_position=key[1],tensors=parts))
        if any(t['shape'][0]!=offset for t in whole):raise ValueError('HIDDEN_REQUEST_FULL_INTERVAL_REQUIRED')
        for index,full in enumerate(whole):
            if any(sum(r['tensors'][index]['nonfinite'][k] for r in rows)!=full.get('nonfinite',{}).get(k)
                    for k in ('elements','nan','posinf','neginf')):
                raise ValueError('HIDDEN_REQUEST_WHOLE_NONFINITE_CONTRADICTION')
    return sorted(result,key=lambda r:(r['logical_request'],r['generation_position']))
