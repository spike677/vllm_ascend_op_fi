"""Join completion choice indices to 0.26's actual randomized engine IDs."""
import re

INPUT_PROCESSOR_PATH='/vllm-workspace/vllm/vllm/v1/engine/input_processor.py'
INPUT_PROCESSOR_SHA256='c5673988c0f7cfec268220e3f044e718702c015a4f236c020937cfd40a793f15'

def resolve_ids(evidence,base_id,members):
    ranks=evidence.get('ranks',[])
    if sorted(r['rank'] for r in ranks)!=sorted(members):raise ValueError('B3_BATCH_ID_RANK_SET')
    pattern=re.compile(re.escape(base_id)+r'-([0-7])-[0-9a-f]{8}')
    canonical=None
    for row in ranks:
        if row.get('ok') is not True:raise ValueError('B3_BATCH_ID_RANK_REJECTED')
        actual=row['value']['requests'];mapping={}
        for rid in actual:
            match=pattern.fullmatch(rid)
            if not match:raise ValueError('B3_BATCH_ID_SOURCE_SHAPE')
            index=int(match.group(1))
            if index in mapping:raise ValueError('B3_BATCH_ID_DUPLICATE_CHOICE')
            mapping[index]=rid
        if set(mapping)!=set(range(8)):raise ValueError('B3_BATCH_ID_MISSING_CHOICE')
        if canonical is not None and mapping!=canonical:raise ValueError('B3_BATCH_ID_CROSS_RANK')
        canonical=mapping
    return [canonical[i] for i in range(8)]
