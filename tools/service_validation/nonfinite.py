"""Evidence checks for a private projection output. No inference of GEMM overflow."""
import hashlib
import json
import math
import re

NAME = 'b3.row23.nonfinite_projection'
PUBLIC = 'projection.nonfinite'
HEAD = 'logits_processor._gather_logits'
SHARED = 'torch._foreach_add'
HEAD_SITE = 'language_model.lm_head'
V41_SITE = 'language_model.model.layers.3.mlp.shared_experts.down_proj'
REPLAY = 'vllm_ascend.models.deepseek_v41.decoder_replay_layers'
REPLAY_SHA = '8c03e8d66d39609b8987c4065825c76b163db79ed9b824d4b8ecd5890d3fc944'
TP, DP = 'TENSOR_PARALLEL', 'SHARED_EXPERT_DATA_PARALLEL_ONLY'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def count(n):
    return type(n) is int and n >= 0


def digest(s):
    return isinstance(s, str) and re.fullmatch('[0-9a-f]{64}', s) is not None


def recipe_check(recipe):
    micro = recipe['consumer'] == SHARED
    require(recipe['name'] == NAME and recipe['role'] == 'projection_output'
            and recipe['mode'] == recipe['handler'] == 'output_inf'
            and type(recipe['gain']) is int and recipe['gain'] == 1
            and recipe['consumer'] == (SHARED if micro else HEAD)
            and recipe['semantic_version'] in (('3.1.0','3.2.0') if micro else ('3.0.0',))
            and recipe['scope'] == (V41_SITE if micro else HEAD_SITE), 'OUTPUT_RECIPE')
    return micro


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def site_check(group, micro):
    """Check the two measured A2 deployments, including the replay-enabled four-layer sample."""
    if __package__:
        from .vocabulary_trial75 import dimensions, partition, SOURCES
        from .service_trial21 import GATE_SOURCES
    else:
        from vocabulary_trial75 import dimensions, partition, SOURCES
        from service_trial21 import GATE_SOURCES
    require(set(group) == {'0', '1'}, 'OUTPUT_BLUE_GROUP')
    for member in (0, 1):
        site = group[str(member)]
        require(site['site'] == (V41_SITE if micro else HEAD_SITE)
                and site['role'] == 'projection_output'
                and site['method'] == ('V41Nonfinite' if micro else 'Q4Nonfinite')
                and digest(site['witness']), 'OUTPUT_BINDING')
        d, parts = site['dispatch'], site['operands']
        w = parts['weight']
        require(d == group['0']['dispatch'] and d['columns'] == 1
                and d['consumer'] == (SHARED if micro else HEAD), 'OUTPUT_DISPATCH')
        if not micro:
            n, h = dimensions(False)
            partition(site['ownership']['partition'], member, False)
            require(sha(d['sources']) == SOURCES[0] and d['feature'] == 0
                    and d['group'] == [0,1] and d['hidden'] == h and d['storage_format'] == 2
                    and d['mode'] == 'STANDARD' and d['gather'] == 'all_gather'
                    and site['replica'] is None and w['shape'] == [n//2,h]
                    and w['stride'] == [h,1] and w['dtype'] == 'torch.bfloat16', 'OUTPUT_HEAD')
            continue
        source = dict(d['sources'])
        require(source.pop(REPLAY) == REPLAY_SHA and sha(source) == GATE_SOURCES[True]
                and d['layer'] == d['replay_start'] == 3 and d['depth'] == 4
                and d['path'] == 'A8_INT_FUSED' and d['layout'] in (TP, DP)
                and d['hidden'] == 5120 and d['intermediate'] > 0
                and site['ownership'] == dict(layout=d['layout'], member=member, members=[0,1]),
                'OUTPUT_SHARED_SITE')
        replica = parts if d['layout'] == DP else {
            k:dict(shape=x['shape'], dtype=x['dtype']) for k,x in parts.items()}
        require(w['shape'] == [d['intermediate'],5120] and w['dtype'] == 'torch.int8'
                and math.prod(parts['weight_scale']['shape']) == 5120
                and all(digest(t['sha256']) for t in parts.values())
                and replica == site['replica'] == group['0']['replica'], 'OUTPUT_SHARED_TENSOR')

def samples(recipe, records, snapshots, rank):
    micro = recipe_check(recipe)
    require(records and not snapshots and rank in (0,1), 'OUTPUT_SAMPLES')
    out = {}
    for key, sample in records.items():
        f = sample['read']
        idx, n = f['valid'], f['valid_rows']
        require(count(sample['step']) and sample['step'] > 0 and key.split('-')[0] == str(n)
                and n == len(idx) == len(set(idx)) == f['changed'] and 0 < n <= 8
                and all(count(i) and i < f['rows'] for i in idx)
                and f['feature'] == 0 and f['original_finite'] is True
                and f['positive_infinity'] is True and f['nontarget_exact'] is True
                and all(digest(f[k]) for k in ('before','after','original','received'))
                and f['original'] != f['received'] and f['before'] != f['after']
                and f['finite_operands'] is True, 'OUTPUT_SAMPLE_SCOPE')
        if micro:
            offset, size, active = f['offset'], f['shard_rows'], f['active']
            local = [i-offset for i in idx if offset <= i < offset+size]
            require(f['width'] == 5120 and 0 < active <= f['rows'] and max(idx) < active
                    and idx == sorted(idx) and idx[-1] == active-1 and size > 0
                    and len(f['logical']) == n and all(count(i) and i>=r for i,r in zip(f['logical'],idx))
                    and all(i<j for i,j in zip(f['logical'],f['logical'][1:]))
                    and f['local'] == local and f['output_inf'] is True
                    and all(digest(f[k]) for k in ('qmm','codes','scale','output')),
                    'OUTPUT_SAMPLE_SHARED')
        else:
            if __package__:
                from .vocabulary_trial75 import dimensions
            else:
                from vocabulary_trial75 import dimensions
            width, hidden = dimensions(False)
            require(f['width'] == width//2 and f['k'] == hidden
                    and f['global_column'] == rank*(width//2)
                    and all(digest(f[k]) for k in ('hidden','weight_row','sent'))
                    and f['sent'] == f['received']
                    and len(f['absolute_product_sums']) == n
                    and all(math.isfinite(x) and x >= 0 for x in f['absolute_product_sums']),
                    'OUTPUT_SAMPLE_HEAD')
        out[key] = dict(f, step=sample['step'])
    return out


def observed(r, rank, micro):
    d = r['nonfinite']
    require(d['member'] == rank and r['role'] == 'projection_output'
            and r['reader'] == (SHARED if micro else HEAD) and r['mode'] == 'output_inf'
            and r['gain'] == 1 and d['stage'] == 'projection_output'
            and not r['first_failure'] and not r['rejected'] and not r['missing']
            and r['persistent_writes'] == 0 and not r['persistent_sha256']
            and digest(r['membership_sha256']), 'OUTPUT_REPORT')
    require(count(r['readers']) and d['received_rows'] == d['changed'] == r['readers']
            and d['joined'] == r['steps'] == r['attempts']['consumed']
            and set(r['skipped']) <= (set() if micro else {'NO_OUTPUT'}), 'OUTPUT_READER')
    if micro and 'origins' in d:
        origins = d['origins']
        require(sum(f['steps'] for f in origins.values()) == d['joined']
                and sum(f['rows'] for f in origins.values()) == d['received_rows'],'OUTPUT_ORIGIN_COUNT')
        for path, f in origins.items():
            name, mode = path.rsplit('/',1)
            compact = f['scheduled'] > f['valid']
            require(mode == ('compact' if compact else 'full')
                    and (name == V41_SITE or (compact and name==V41_SITE.replace('layers.3.','layers.0.')))
                    and f['scheduled'] >= f['valid'] > 0 and f['shape'][1] == 5120
                    and f['shape'][0] >= f['valid'] and f['logical'][-1] == f['scheduled']-1
                    and f['selected'][-1] == f['valid']-1
                    and f['reduction_input_verified'] is True and f['add_feature_exact'] is True,
                    'OUTPUT_ORIGIN_EVIDENCE')
    if micro:
        require(d['members'] == [0,1] and d['layout'] in (DP,TP), 'OUTPUT_MEMBERS')
    else:
        if __package__:
            from .vocabulary_trial75 import partition
        else:
            from vocabulary_trial75 import partition
        partition(d['partition'], rank, False)
        require(d['global_column'] == rank*d['partition']['weight_rows'], 'OUTPUT_COLUMN')
    return d


def recovery(r, rank, micro):
    observed(r, rank, micro)
    require(not r.get('physical_recovery'), 'OUTPUT_UNEXPECTED_STORAGE')


def wave(reports, previous, *, micro):
    require(set(reports) == set(previous) == {0,1}, 'OUTPUT_JOIN_GROUP')
    proof, shared = {}, None
    for rank, r in reports.items():
        d = observed(r, rank, micro)
        old = previous[rank]
        if old:
            observed(old, rank, micro)
        rows = r['readers'] - old.get('readers',0)
        fields = ('attempts','consumed','hits','skips','failed')
        delta = {k:r['attempts'][k]-old.get('attempts',{}).get(k,0) for k in fields}
        empty = r['skipped'].get('NO_OUTPUT',0)-old.get('skipped',{}).get('NO_OUTPUT',0)
        require(all(count(x) for x in (*delta.values(), empty))
                and delta['attempts'] == delta['consumed'] == delta['hits']+empty
                and rows >= delta['hits'] > 0 and not delta['failed'] and delta['skips']==empty,
                'OUTPUT_CALLS')
        identity = rows, delta, d.get('layout'), r['membership_sha256'], r['batches']
        require(shared is None or identity == shared, 'OUTPUT_MEMBERSHIP')
        shared = identity
        proof[rank] = dict(**delta, valid_rows=rows, changed=rows, received=rows,
                           reader=r['reader'], global_column=d.get('global_column'))
    return dict(verified=True, by_rank=proof, intermediate_overflow_proven=False)

def cross_samples(by_rank, reports, micro):
    """Validate one event per bucket. Never infer local ownership from batch size."""
    a, b = (by_rank[str(i)] for i in (0, 1))
    require(a and a.keys() == b.keys(), 'OUTPUT_SAMPLE_COHORT')
    for key, left in a.items():
        right = b[key]
        fields = ('step','valid','rows','width') + (('logical','active') if micro else ('hidden','k'))
        require(all(left[k] == right[k] for k in fields), 'OUTPUT_DISJOINT_STEPS')
        if not micro:
            require(left['global_column'] == 0 and right['global_column'] == left['width'],
                    'OUTPUT_DUPLICATE_SHARD')
            continue
        owners = []
        for rank, sample in enumerate((left,right)):
            layout = reports[rank]['nonfinite']['layout']
            rows = sample['rows']
            size = rows if layout == TP else (rows+1)//2
            start = 0 if layout == TP else rank*size
            require(layout in (TP,DP) and sample['offset']==start and sample['shard_rows']==size,
                    'OUTPUT_REPLAY_SLICE')
            owners.extend(start+i for i in sample['local'])
        copies = 2 if reports[0]['nonfinite']['layout']==TP else 1
        require(sorted(owners) == sorted(left['valid']*copies), 'OUTPUT_ROW_COVERAGE')
        if copies == 1:
            require(all(left[k]==right[k] for k in ('before','after')), 'OUTPUT_SHARED_GATHER')
