"""Audit cold attention calls. Do not confuse logical blocks, launches and reductions."""
import hashlib
import json
from collections import defaultdict
from itertools import combinations


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def hex_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate_row(row, v41):
    path = row['path']
    check(row['actual_tiling_key'] is None and row['actual_partition'] is None
          and 0 <= row['local'] < row['q_shape'][0] and len(row['q_shape']) == 3
          and row['keys'] > 0 and row['keys'] <= row['position']+1
          and all(hex_digest(row[k]) for k in ('query','raw','key_order')), 'TRACE_ROW')
    check(row['pages'] and row['page_size'] > 0 and
          len(set(p[1] for p in row['pages'])) == len(row['pages']), 'TRACE_PAGES')
    if v41:
        check(path in ('csa','swa') and row['ratio'] == (2 if path == 'csa' else 0)
              and row['keys'] == min(row['left'],row['position']) + 1
              and row['mode'] == 4 and hex_digest(row['sink']) and hex_digest(row['joint']),
              'TRACE_SWA')
        if path == 'csa':
            check(row['cmp_causal'] == (row['position'] + 1)//2 and
                  0 <= row['cmp_unique'] <= row['cmp_keys'] <= row['cmp_bound'] <= row['cmp_causal']
                  and hex_digest(row['cmp_order']) and hex_digest(row['cmp_slot_digest'])
                  and (hex_digest(row['cmp_joint']) if row['cmp_keys'] else row['cmp_joint'] is None),
                  'TRACE_CSA')
    else:
        check(path in ('gbsa','gbsa_union') and row['blocks'] == ([1,4] if path=='gbsa' else [8,4])
              and row['sink'] is None and hex_digest(row['k']) and hex_digest(row['v']), 'TRACE_GBSA')


def span(calls, length, sites, v41):
    """Demand complete cold prefill and both subsequent decode forwards, per site."""
    by_site = defaultdict(list)
    for c in calls:
        by_site[c['site']].append(c)
    check(set(by_site) == set(sites) and len(sites) == (2 if v41 else 1), 'TRACE_SITES')
    coords = {}
    for site, steps in by_site.items():
        start = 0
        coords[site] = []
        for step in steps:
            end = step['last']
            check(step['first'] == start <= end and step['length'] == end-start+1, 'TRACE_GAP')
            wanted = sorted(i for i in {90,511,513,end} if start <= i <= end)
            check([row['position'] for row in step['rows']] == wanted and
                  [row['parent_row'] for row in step['rows']] == [i-start for i in wanted], 'TRACE_SELECTION')
            for row in step['rows']:
                validate_row(row, v41)
            coords[site].append([start,end])
            start = end+1
        check(start == length+2 and coords[site][-2:] == [[length,length],[length+1,length+1]],
              'TRACE_FORWARD_COUNT')
    if v41:
        check({row['path'] for call in calls for row in call['rows']} == {'swa','csa'}, 'TRACE_CSA_SOURCE')
    return coords


def call_changes(a, b):
    """Compare observed call arguments, never infer a launch key or reduction."""
    # The same GBSA path string can cover both an output argument and an
    # allocating call. A replayed SWA also uses a different cache reader.
    # Physical page IDs may change between requests without changing the data.
    dispatch = ('path', 'blocks', 'mode', 'residual', 'direct', 'page_size',
                'replay', 'left', 'ratio', 'cmp_page_size')
    geometry = ('q_shape', 'sparse_shape', 'metadata_shape', 'cmp_shape')
    missing = object()
    def changed(keys):
        return any(a.get(k, missing) != b.get(k, missing) for k in keys)
    return changed(dispatch), changed(geometry)


def compare(samples):
    """Only compare prefill rows present in both requests with the same token prefix."""
    groups = defaultdict(list)
    for sample in samples:
        for rank, calls in sample['steps'].items():
            for c in calls:
                for row in c['rows']:
                    if row['position'] < sample['length']:
                        groups[rank,c['site'],row['position']].append((sample['case'],row))
    pairs = []
    for (rank,site,pos), items in sorted(groups.items()):
        for (left,a),(right,b) in combinations(items,2):
            # Page addresses can change. Contents and the ordered logical support must match.
            operands = ('query','scale','dtype','keys','key_order','sink','k','v','joint',
                        'cmp_keys','cmp_order','cmp_joint','ratio')
            differ = [k for k in operands if a.get(k) != b.get(k)]
            if a['q_shape'][1:] != b['q_shape'][1:]:
                differ.append('head_shape')
            path_change, shape_change = call_changes(a, b)
            pairs.append(dict(rank=int(rank), site=site, position=pos, first=left, second=right,
                              mismatch=differ, same_operands=not differ,
                              path_change=path_change, shape_change=shape_change,
                              output_change=a['raw'] != b['raw']))
    return pairs


def review(folder, data, hashes, info, unarmed):
    get,original,records,counts,profile = unarmed(folder,data,hashes,info,attention=True)
    v41 = profile['model']=='v41'
    check(profile['model'] in ('v41','q4') and
          profile['operation'] == ('roles-long-measure' if v41 else 'roles-measure'), 'TRACE_PROFILE')
    sites = {r['rank']: r['value']['trace']['sites'] for r in original['ranks']}
    start = counts(original)
    check(start == {0:0,1:0} and sites[0] == sites[1], 'TRACE_ORIGIN')
    samples = []
    for i,length in enumerate((91,512,514,4096)*2):
        req = get('survey-%d'%i)
        file = 'device/survey-%d'%i
        raw = json.loads(data[file+'.raw'])
        prefix = [400]+[51+(j%200) for j in range(length-1)]
        check(req['prompts']==[prefix] and len(req['tokens'])==1 and len(req['tokens'][0])==3
              and req.get('cache_salt') == (None if v41 else 'attention-shape-%02d'%i)
              and len(raw['choices']) == 1 and raw['choices'][0]['index'] == 0
              and raw['choices'][0]['token_ids'] == req['tokens'][0]
              and raw['usage']['prompt_tokens'] == length, 'TRACE_REQUEST')
        state = get('survey-after-%d'%i)
        after = counts(state)
        check(sites == {r['rank']: r['value']['trace']['sites'] for r in state['ranks']}, 'TRACE_SITE_DRIFT')
        spans, sample = {}, {}
        for rank,events in records.items():
            check(0 <= start[rank] < after[rank] <= len(events), 'TRACE_CALLS')
            calls = events[start[rank]:after[rank]]
            spans[rank] = span(calls,length,sites[rank],v41)
            sample[str(rank)] = [{k:v for k,v in c.items() if k!='boot'} for c in calls]
        check(spans[0] == spans[1], 'TRACE_RANK_SPANS')
        samples.append(dict(case=i, length=length, tokens=req['tokens'][0], steps=sample,
                            prompt_sha256=hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),
                            request_sha256=hashes[file+'.json'], response_sha256=hashes[file+'.raw']))
        start = after
    check(all(len(rows)==start[r] for r,rows in records.items()), 'TRACE_TRAILING')
    pairs = compare(samples)
    return dict(protocol='attention-survey-v1', injections=0, qualified=False,
                actual_partition_proven=False, reduction_proven=False,
                samples=samples, pairs=pairs, decode=decode_rows(samples),
                controls=same_input_controls(samples,pairs),
                jsonl_sha256={k:v for k,v in hashes.items() if k.startswith('device/attention-')})

def same_input_controls(samples, pairs):
    """Require both repeat pairs to be stable before counting a shape contrast."""
    by_request = {s['case']: s for s in samples}
    groups = defaultdict(dict)
    for p in pairs:
        if p['position'] == 90:
            groups[p['rank'], p['site']][p['first'],p['second']] = p
    evidence = []
    for (rank,site),rows in sorted(groups.items()):
        repeated = [rows[i, i+4] for i in (0,3)]
        # Compare the actual rank-local raw attention output before subsequent layers.
        stable = [r['same_operands'] and not r['output_change'] and not r['shape_change']
                  and not r['path_change'] for r in repeated]
        contrasts = [rows[i, i+3] for i in (0,4)]
        if not all((by_request[r['first']]['length'],by_request[r['second']]['length']) == (91,4096)
                   for r in contrasts):
            raise ValueError('TRACE_SHAPES')
        comparable = all(stable) and all(r['same_operands'] and r['shape_change']
                                         and not r['path_change'] for r in contrasts)
        evidence.append(dict(rank=rank, site=site, position=90, lengths=[91,4096],
                             stable=stable, comparable=comparable,
                             changed_in_both=comparable and all(r['output_change'] for r in contrasts),
                             path_change=[r['path_change'] for r in contrasts],
                             input_mismatches=[r['mismatch'] for r in contrasts],
                             shape_change=[r['shape_change'] for r in contrasts],
                             raw_differences=[r['output_change'] for r in contrasts],
                             reduction_order_proven=False))
    if not evidence:
        raise ValueError('TRACE_NO_PAIRS')
    return evidence


def decode_rows(samples):
    """Keep the original window and the compressed operand separate."""
    result = []
    for sample in samples:
        n = sample['length']
        for rank,calls in sample['steps'].items():
            for c in calls:
                if c['first'] < n:
                    continue
                row, = c['rows']
                if row['position'] not in (n,n+1) or c['length'] != 1:
                    raise ValueError('TRACE_DECODE_POSITION')
                result.append(dict(case=sample['case'], rank=int(rank), length=n, site=c['site'],
                                   position=row['position'], path=row['path'], q_shape=row['q_shape'],
                                   pages=len(row['pages']), page_size=row['page_size'],
                                   logical_keys=row['keys'], compression=row.get('ratio'),
                                   compressed_keys=row.get('cmp_keys'), distinct=row.get('cmp_unique'),
                                   replay=row.get('replay'), sparse_blocks=row.get('blocks'),
                                   tiling_key=None, reduction_partition=None))
    return result
