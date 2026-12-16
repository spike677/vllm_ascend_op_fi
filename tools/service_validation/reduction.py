"""Check vocabulary reduction evidence without importing the installed provider.

Deltas are counts of unequal finite BF16 elements. The segmented forward
reference and the original GEMM are separate controls. The scope is a single
rank's effective rows in one contiguous vocabulary shard, or their disjoint sum.
"""
import hashlib
import json
import re


NAME = 'b3.row19.accumulation_precision'
PUBLIC = 'lm_head.accumulation_precision'
READER = 'logits_processor._gather_logits'
BF16 = 'torch.bfloat16'
GROUPS = 32
DELTAS = ('order_deltas', 'baseline_deltas', 'output_deltas', 'tree_deltas')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(s):
    return isinstance(s, str) and re.fullmatch('[0-9a-f]{64}', s) is not None


def count(n):
    return type(n) is int and n >= 0


def compare(deltas, *, elements, received):
    """A validated order contrast and an observed output effect are independent."""
    require(count(elements) and elements and type(received) is bool, 'ORDER_SCOPE')
    d = {key: deltas.get(key) for key in DELTAS}
    require(all(count(n) and n <= elements for n in d.values()), 'ORDER_COUNTS')
    # Hamming distances among forward, reverse, original obey all three bounds.
    a, b, c = d['order_deltas'], d['baseline_deltas'], d['output_deltas']
    require(abs(a - b) <= c <= a + b, 'ORDER_INCONSISTENT_DELTAS')
    return dict(**d, elements=elements, order_sensitive=a > 0,
                segmented_forward_differs=b > 0, tree_differs=d['tree_deltas'] > 0,
                reverse_received=received, output_affected=received and c > 0)


def recipe_check(recipe):
    require(recipe['name'] == NAME and recipe['role'] == 'head_reduction'
            and recipe['mode'] == recipe['handler'] == 'reverse_bf16'
            and recipe['consumer'] == READER and recipe['gain'] == GROUPS
            and recipe['semantic_version'] == '3.0.0'
            and recipe['scope'] == 'language_model.lm_head', 'ORDER_RECIPE')


def sample_check(fact, width):
    valid = fact['valid']
    require(count(fact['rows']) and 0 < len(valid) == fact['valid_rows'] <= 8
            and all(count(i) and i < fact['rows'] for i in valid)
            and len(set(valid)) == len(valid) and fact['local_columns'] == width
            and fact['dtype'] == BF16 and fact['groups'] == GROUPS, 'ORDER_SAMPLE_SCOPE')
    require(all(digest(fact[k]) for k in
                ('forward', 'reverse', 'tree', 'original', 'received', 'hidden')),
            'ORDER_SAMPLE_SHA')
    require(fact['received'] == fact['reverse'], 'ORDER_NOT_RECEIVED')
    # A different byte hash alone need not imply arithmetic difference (+0 / -0).
    for key, left, right in (('order_deltas', 'forward', 'reverse'),
                             ('baseline_deltas', 'forward', 'original'),
                             ('output_deltas', 'reverse', 'original'),
                             ('tree_deltas', 'tree', 'forward')):
        require(fact.get(key) == 0 or fact[left] != fact[right], 'ORDER_SAMPLE_CONTRADICTION')
    return compare(fact, elements=len(valid)*width, received=True)


def samples(recipe, records, snapshots, rank):
    recipe_check(recipe)
    require(records and not snapshots and count(rank), 'ORDER_SAMPLE_SET')
    out = {}
    for key, sample in records.items():
        r = sample['read']
        require(key == str(r['valid_rows']) and count(sample['step']) and sample['step'] > 0,
                'ORDER_SAMPLE_BUCKET')
        out[key] = dict(r, comparison=sample_check(r, r['local_columns']))
    return out

def site_check(group, micro):
    # Use the original measured source hashes and shard partition check. The
    # weight-collision handler and the reduction handler have different owners.
    from vocabulary_trial75 import dimensions, partition, SOURCES
    require(set(group) == {'0','1'}, 'ORDER_BLUE_GROUP')
    n, h = dimensions(micro)
    for member in (0,1):
        site = group[str(member)]
        require(site['site'] == 'language_model.lm_head'
                and site['role'] == 'head_reduction'
                and site['method'] == ('V41Reduction' if micro else 'Q4Reduction')
                and site['replica'] is None and digest(site['witness']), 'ORDER_SITE')
        dispatch = site['dispatch']
        source = json.dumps(dispatch['sources'], sort_keys=True, separators=(',', ':')).encode()
        require(hashlib.sha256(source).hexdigest() == SOURCES[int(micro)]
                and dispatch['groups'] == GROUPS and dispatch['hidden'] == h
                and dispatch['storage_format'] == 2 and dispatch['mode'] == 'STANDARD'
                and dispatch['group'] == [0,1] and dispatch['consumer'] == READER
                and dispatch['gather'] == 'all_gather', 'ORDER_SITE_DISPATCH')
        partition(site['ownership']['partition'], member, micro)
        w = site['operands']['weight']
        require(w['shape'] == [n//2,h] and w['dtype'] == BF16
                and w['stride'] == [h,1], 'ORDER_SITE_WEIGHT')


def observed(r, rank, micro):
    from vocabulary_trial75 import partition
    d = r['reduction']
    partition(d['partition'], rank, micro)
    require(d['member'] == rank and r['role'] == 'head_reduction' and r['reader'] == READER
            and r['mode'] == 'reverse_bf16' and r['gain'] == d['groups'] == GROUPS
            and d['partial_dtype'] == d['accumulator_dtype'] == BF16
            and not r['first_failure'] and not r['rejected'] and not r['missing']
            and r['persistent_writes'] == 0 and not r['persistent_sha256']
            and digest(r['membership_sha256']), 'ORDER_REPORT')
    require(count(r['readers']) and d['reverse_received_rows'] == r['readers']
            and d['joined'] == r['steps'] == r['attempts']['consumed'], 'ORDER_RECEIPT')
    require(set(r['skipped']) <= {'NO_OUTPUT','SAME_VALUE'}, 'ORDER_SKIP_REASON')
    require(all(count(d[k]) for k in DELTAS), 'ORDER_MISSING_CONTROL')
    return d


def recovery(r, rank, micro):
    observed(r, rank, micro)
    require(not r.get('physical_recovery'), 'ORDER_UNEXPECTED_STORAGE')

def wave(reports, previous, *, micro):
    """Count each call once. A changed segmented GEMM is not an order test."""
    require(set(reports) == set(previous) == {0,1}, 'ORDER_JOIN_GROUP')
    proof = {}
    shared = None
    for rank, r in reports.items():
        d = observed(r, rank, micro)
        old = previous[rank]
        prior = observed(old, rank, micro) if old else {}
        n = r['readers'] - old.get('readers', 0)
        fields = ('attempts','consumed','hits','skips','failed')
        delta = {k:r['attempts'][k] - old.get('attempts',{}).get(k,0) for k in fields}
        empty, same = (r['skipped'].get(k,0) - old.get('skipped',{}).get(k,0)
                       for k in ('NO_OUTPUT','SAME_VALUE'))
        valid = delta['consumed'] - empty
        require(all(count(v) for v in (*delta.values(), empty, same))
                and delta['attempts'] == delta['consumed'] == delta['hits'] + delta['skips']
                and n >= valid > 0 and not delta['failed']
                and delta['skips'] == empty + same, 'ORDER_CALLS')
        width = d['partition']['weight_rows']
        diff = {key:d[key] - prior.get(key,0) for key in DELTAS}
        result = compare(diff, elements=n*width, received=True)
        require((delta['hits'] > 0) == result['output_affected']
                and delta['hits'] <= diff['output_deltas'], 'ORDER_HIT_CONTRADICTION')
        identity = n, empty, valid, r['membership_sha256'], r['batches']
        require(shared is None or identity == shared, 'ORDER_MEMBERSHIP')
        shared = identity
        proof[rank] = dict(**delta, **result, valid_rows=n, valid_batches=valid)
    total = compare({k:sum(p[k] for p in proof.values()) for k in DELTAS},
                    elements=sum(p['elements'] for p in proof.values()), received=True)
    # Transport, order sensitivity, and output effect remain independent.
    return dict(verified=True, by_rank=proof, comparison=total)
