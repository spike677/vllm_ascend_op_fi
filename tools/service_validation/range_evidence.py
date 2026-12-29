"""Audit live full-K projection reads, numerical outcomes and recovery separately."""
import hashlib
import json
import re

NAME = 'b3.row39.accumulation_range'
PUBLIC = 'matmul.accumulation_range'
ROLE = 'matmul_inputs'
MODE = 'full_k_cancellation'
READER = 'logits_processor._gather_logits'
SITE = 'language_model.lm_head'
OP = 'aten.linear.default'
BF16 = 'torch.bfloat16'
WIDTH, K = 124160, 2048
WEIGHT_BYTES = WIDTH * K * 2
KINDS = ('positive_inf', 'negative_inf', 'nan', 'nonfinite', 'zeros', 'finite_nonzero')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def count(x):
    return type(x) is int and x >= 0


def digest(x):
    return isinstance(x, str) and re.fullmatch('[0-9a-f]{64}', x) is not None


def recipe_check(recipe):
    require(recipe['name'] == NAME and recipe['role'] == ROLE
            and recipe['handler'] == recipe['mode'] == MODE
            and recipe['consumer'] == READER and recipe['scope'] == SITE
            and recipe['semantic_version'] == '3.0.0' and recipe['gain'] == 1
            and type(recipe['gain']) is int, 'RANGE_RECIPE')


def site_check(group, micro):
    if __package__:
        from .vocabulary_trial75 import partition, SOURCES
    else:
        from vocabulary_trial75 import partition, SOURCES
    require(micro is False and set(group) == {'0','1'}, 'RANGE_BLUE_GROUP')
    for rank in (0,1):
        site = group[str(rank)]
        require(site['role'] == ROLE and site['site'] == SITE and site['method'] == 'Q4Range'
                and site['replica'] is None and digest(site['witness']), 'RANGE_SITE')
        d = site['dispatch']
        source = json.dumps(d['sources'], sort_keys=True, separators=(',', ':')).encode()
        require(hashlib.sha256(source).hexdigest() == SOURCES[0] and d['hidden'] == K
                and d['storage_format'] == 2 and d['mode'] == 'STANDARD'
                and d['consumer'] == READER and d['group'] == [0,1]
                and d['gather'] == 'all_gather' and d['operator'] == OP
                and d['exponent'] == 59 and d['pattern'] == 'half'
                and d['weight_backing'] == WEIGHT_BYTES, 'RANGE_DISPATCH')
        partition(site['ownership']['partition'], rank, micro)
        w = site['operands']['weight']
        require(w['shape'] == [WIDTH,K] and w['stride'] == [K,1]
                and w['dtype'] == BF16, 'RANGE_SITE_WEIGHT')


def distribution(d, size):
    require(all(count(d[k]) for k in KINDS)
            and d['positive_inf'] + d['negative_inf'] + d['nan'] == d['nonfinite']
            and d['nonfinite'] + d['zeros'] + d['finite_nonzero'] == size,
            'RANGE_ELEMENT_ACCOUNTING')


def no_overclaim(d):
    require(d['accumulator_proven'] is False and d['output_replaced'] is False,
            'RANGE_UNPROVEN_INTERNALS')


def samples(recipe, records, snapshots, rank):
    recipe_check(recipe)
    require(records and not snapshots and count(rank) and rank in (0,1), 'RANGE_SAMPLE_SET')
    out = {}
    for key, sample in records.items():
        f = sample['read']
        n = f['valid_rows']
        require(count(n) and 1 <= n <= 8 and key == str(n) and count(sample['step'])
                and sample['step'] > 0 and f['start'] == rank * WIDTH, 'RANGE_SAMPLE_BUCKET')
        require(f['columns'] == WIDTH and f['k'] == K and f['exponent'] == 59
                and f['product_exponent'] == 118 and f['pattern'] == 'half'
                and f['operands_verified'] is True and f['exact_dot'] == 0
                and f['reference_prefix_exceeds_fp32'] is True and f['dispatch'] == OP
                and n*K*2 <= f['input_backing'] <= 512<<20
                and f['weight_backing'] == WEIGHT_BYTES, 'RANGE_SAMPLE_OPERATOR')
        no_overclaim(f)
        local = f['local']
        require(f['bits_verified'] is True and digest(f['local_sha256'])
                and f['local_sha256'] == f['received_sha256'] and local == f['received']
                and local['dtype'] == BF16 and local['shape'] == [n,WIDTH],
                'RANGE_GATHER_PROOF')
        distribution(local, n*WIDTH)
        out[key] = dict(f, step=sample['step'])
    return out


def observed(r, rank, micro):
    if __package__:
        from .vocabulary_trial75 import partition
    else:
        from vocabulary_trial75 import partition
    d = r['cancellation']
    require(micro is False and rank in (0,1) and d['member'] == rank, 'RANGE_MEMBER')
    partition(d['partition'], rank, micro)
    no_overclaim(d)
    require(r['role'] == ROLE and r['reader'] == READER and r['mode'] == MODE and r['gain'] == 1
            and not r['first_failure'] and not r['rejected'] and not r['missing']
            and r['persistent_writes'] == 0 and not r['persistent_sha256']
            and digest(r['membership_sha256']), 'RANGE_REPORT')
    c = r['attempts']
    require(all(count(c[k]) for k in ('attempts','consumed','hits','skips','failed'))
            and count(r['readers']) and r['readers'] == d['received_rows']
            and d['joined'] == r['steps'] == c['consumed'] == c['attempts']
            and c['consumed'] == c['hits'] + c['skips'] and not c['failed']
            and c['hits'] == d['operand_reads'] and c['hits'] <= r['readers']
            and set(r['skipped']) <= {'NO_OUTPUT'}
            and d['partial_skips'] == c['skips'] == r['skipped'].get('NO_OUTPUT',0),
            'RANGE_CALLS')
    # A gather of unchanged data on an incomplete step is never a hit.
    batches = r['batches']
    require(all(re.fullmatch('[0-9]+-single',key) and count(v) for key,v in batches.items())
            and sum(batches.values()) == c['attempts'] and batches.get('0-single',0) == c['skips']
            and sum(int(k.split('-')[0])*v for k,v in batches.items()) == r['readers'],
            'RANGE_VALID_ROWS')
    if d['operand_reads']:
        distribution(d, r['readers']*WIDTH)
    return d


def recovery(r, rank, micro):
    observed(r, rank, micro)
    require(not r.get('physical_recovery'), 'RANGE_UNEXPECTED_STORAGE')


def wave(reports, previous, *, micro):
    require(set(reports) == set(previous) == {0,1}, 'RANGE_GROUP')
    shared = None
    proof = {}
    for rank,r in reports.items():
        d = observed(r, rank, micro)
        old = previous[rank]
        before = observed(old, rank, micro) if old else {}
        fields = ('attempts','consumed','hits','skips','failed')
        delta = {k:r['attempts'][k]-old.get('attempts',{}).get(k,0) for k in fields}
        rows = r['readers']-old.get('readers',0)
        require(all(count(x) for x in delta.values()) and rows >= delta['hits'] > 0
                and all(r['batches'].get(k,0) >= v for k,v in old.get('batches',{}).items()),
                'RANGE_NO_NEW_READ')
        effects = {k:d[k]-before.get(k,0) for k in KINDS}
        distribution(effects, rows*WIDTH)
        identity = rows, delta, r['membership_sha256'], r['batches']
        require(shared is None or shared == identity, 'RANGE_MEMBERSHIP')
        shared = identity
        proof[rank] = dict(**delta, valid_rows=rows, operand_reads=delta['hits'],
                           received_elements=rows*WIDTH, **effects)
    return dict(verified=True, by_rank=proof, accumulator_proven=False, output_replaced=False)

def cross_samples(by_rank, reports):
    require(set(by_rank) == {'0','1'} and set(reports) == {0,1}, 'RANGE_SAMPLE_RANKS')
    a, b = (by_rank[str(i)] for i in (0,1))
    require(a and a.keys() == b.keys(), 'RANGE_SAMPLE_KEYS')
    for key in a:
        require(all(a[key][k] == b[key][k] for k in ('step','valid_rows','k','columns',
                'exponent','product_exponent','pattern','exact_dot','dispatch')), 'RANGE_SAMPLE_STEP')
    for rank, samples_by_count in enumerate((a,b)):
        r = reports[rank]
        observed(r,rank,False)
        require(len(samples_by_count) <= r['cancellation']['operand_reads']
                and len(set(s['step'] for s in samples_by_count.values())) == len(samples_by_count),
                'RANGE_SAMPLE_COUNT')
        require(all(s['step'] <= r['steps'] and r['batches'][key+'-single'] > 0
                    and s['start'] == rank*WIDTH for key,s in samples_by_count.items()),
                'RANGE_SAMPLE_SEQUENCE')
        for kind in KINDS:
            require(sum(s['received'][kind] for s in samples_by_count.values())
                    <= r['cancellation'][kind], 'RANGE_SAMPLE_TOTAL')


def report(joined):
    require(set(joined['variants']) == {PUBLIC}, 'RANGE_VARIANTS')
    case = joined['variants'][PUBLIC]
    recipe_check(case['recipe'])
    require(set(case['routes']) == {'dcat','cfe'} and joined['formal'] != joined['measured']
            and joined['formal_archive'] != joined['measurement_archive']
            and all(digest(joined[k]) for k in ('artifact','formal_archive','measurement_archive')),
            'RANGE_ORIGINALS')
    routes = {}
    for entry,row in [*case['routes'].items(),('measurement',case['measurement'])]:
        require(row['audit'] is True and row['recovery'] == 'state_verified'
                and digest(row['proof']) and digest(row['query']), 'RANGE_CLEAN')
        result = row['cancellation']
        no_overclaim(result)
        ranks = result['by_rank']
        require(result['verified'] is True and set(ranks) == {'0','1'}, 'RANGE_RECEIPTS')
        for rank, p in ranks.items():
            c = row['counts'][rank]
            require(all(count(c[k]) and p[k] == c[k] for k in
                        ('attempts','consumed','hits','skips','failed'))
                    and p['attempts'] == p['consumed'] == p['hits'] + p['skips']
                    and count(p['valid_rows']) and not p['failed']
                    and p['valid_rows'] >= p['hits'] == p['operand_reads'] > 0
                    and p['received_elements'] == p['valid_rows']*WIDTH,
                    'RANGE_COUNTERS')
            distribution(p,p['received_elements'])
        require(all(ranks['0'][k] == ranks['1'][k] for k in
                    ('valid_rows','operand_reads','skips','consumed')), 'RANGE_RANK_COUNTS')
        routes[entry] = dict(ranks=ranks, query_sha256=row['query'], proof_sha256=row['proof'],
            nonfinite_in_received_shards=sum(r['nonfinite'] for r in ranks.values()),
            verified_rows=ranks['0']['valid_rows'])
    return dict(artifact=joined['artifact'], formal_archive=joined['formal_archive'],
                measurement_archive=joined['measurement_archive'], entries=routes,
                k=K, exact_dot=0, finite_operands=True, exponent=59, pattern='half',
                operator=OP, consumer=READER, output_replaced=False,
                accumulator_proven=False, historical_reproduction=False, qualification_granted=False)

def logits(indices, found, read):
    """Match complete Qwen4 BF16 traces to non-overlapping ON waves.

    A worker sees the whole gathered vocabulary. Never sum two replicas.
    """
    require(set(indices) == {'0','1'} and indices['0'] and indices['0'] == indices['1'],
            'RANGE_TRACE_REPLICA')
    steps = indices['0']
    n = len(steps)
    paths = {f'device/logits-rank-{i}/{t:05d}.bin' for i in (0,1) for t in range(1,n+1)}
    require(paths == set(found), 'RANGE_TRACE_COUNT')
    def counts(t):
        a,b = [found[f'device/logits-rank-{i}/{t:05d}.bin'] for i in (0,1)]
        require(a == b and steps[t-1]['shape'][1] == WIDTH*2 and steps[t-1]['step'] == t,
                'RANGE_TRACE_DOMAIN')
        return a
    def trace(rows):
        require([r['rank'] for r in rows] == [0,1], 'RANGE_TRACE_RANKS')
        a,b = [r['value']['trace'] for r in rows]
        require(a == b and not a['dropped'] and not a['failed'], 'RANGE_TRACE_DROPS')
        return a['calls']
    previous = {0:{},1:{}}
    waves = []
    for i in range(4):
        ranks = read('query-'+str(i))['ranks']
        end = trace(ranks)
        current = {r['rank']:r['value']['report'] for r in ranks}
        by_rank = wave(current, previous, micro=False)['by_rank']
        if not i:
            before = last = end-current[0]['steps']
            require(before >= len(read('base')['tokens'][0]), 'RANGE_TRACE_BASE')
        require(last < end <= n and end-before == current[0]['steps'], 'RANGE_TRACE_STEPS')
        seen = [counts(t) for t in range(last+1,end+1)]
        proof = by_rank[0]
        raw_rows = sum(s['shape'][0] for s in steps[last:end])
        require(raw_rows >= proof['valid_rows'] and proof['valid_rows'] ==
                sum(map(len,read('work-'+str(i))['tokens'])), 'RANGE_TRACE_ROWS')
        nums = {}
        for key,field in (('pos_inf','positive_inf'),('neg_inf','negative_inf'),('nan','nan')):
            nums[key] = sum(x[key] for x in seen)
            require(nums[key] == sum(s[field] for s in by_rank.values()), 'RANGE_TRACE_VALUES')
        waves.append(dict(first=last+1,last=end,rows=proof['valid_rows'],
                          skipped_rows=raw_rows-proof['valid_rows'],**nums))
        last = end
        previous = current
    require(trace(read('idle')['ranks']) == n > last and read('close')['recovery_proven']
            and read('result')['audit'], 'RANGE_TRACE_IDLE')
    require(all(not any(counts(t).values()) for t in (*range(1,before+1), *range(last+1,n+1))),
            'RANGE_TRACE_OFF')
    return dict(waves=waves, before=before, after=n-last, finite_before_and_after=True,
                rows=sum(w['rows'] for w in waves), accumulator_proven=False,
                formal_logits=False, qualification_granted=False)
