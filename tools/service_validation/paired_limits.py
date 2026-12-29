"""Offline supplement for Qwen4 rows 33–35. No RPC, write permit or field verdict.

Run as python -m tools.service_validation.paired_limits from the development
checkout. Only the three pinned *historical* runs use the TP2 survey protocol.
"""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

from .attention_evidence import call_changes, compare, span
from .dedicated_review import require
from .qsa_producer_review import _archive, sha


ARCHIVES = {
    'qatt39': 'a30e180f9451e7667365926905fbf9b3d7befbd31faa7f44aa24e58d0a705775',
    'qctrl34': 'b201d766d46e9cf18d09735c4d273a6965cb71e440bfca2fee79864a56ddf702',
    'qvis43': '5dac8a259dd58dd806c00e4ce91cd39b37dafe63d40cfe1f28341bd3f616974c',
}
HEADER_SHA = '144980cde7d5eabda9c351cd83b12319704204a1ce5de0a160fb55a6f082378a'


def read_run(ledger, vault, name):
    raw = (vault / f'dcat-blue-1215-service-{name}' / 'evidence.tar.gz').read_bytes()
    review = (ledger / f'{name}-review.json').read_bytes()
    doc = json.loads(review)
    require(sha(raw) == doc['archive'] == ARCHIVES[name], 'LIMITS_ARCHIVE')
    with _archive(raw) as archive:
        files = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    hashes = json.loads(files['device/files.json'])
    require({n[7:]: sha(b) for n, b in files.items()
             if n.startswith('device/') and n != 'device/files.json'} == hashes, 'LIMITS_CONTENT')
    start = json.loads(files['device/begin.json'])
    require(json.loads(files['in/build.json']) == doc['build']
            and start['image'] == doc['device']['image'] and start['model'] == doc['model']
            and json.loads(files['device/release.json']) == doc['release']
            and doc['device']['result'] == 'FINISHED' and doc['release']['removed']
            and doc['release']['exit'] == 0 and doc['guard_ended']
            and doc['no_process_after'] == [2, 5] and not doc['qualification_granted'],
            'LIMITS_RUN')
    index = dict(archive=sha(raw), review=sha(review), wheel=doc['build']['sha256'],
                 image=start['image'], model=start['model'], device_files=len(hashes))
    return doc, files, index


def prefix_at(prompt, tokens, position):
    # The second decode query includes the first *two* generated tokens.
    sequence = prompt + tokens
    require(0 <= position < len(sequence), 'LIMITS_POSITION')
    return sequence[:position + 1]


def fingerprint(sequence):
    return sha(json.dumps(sequence, separators=(',', ':')).encode())


def classify(a, b):
    """Describe measured differences only. Even matching rows cannot prove a launch."""
    inputs = ('query', 'k', 'v', 'key_order', 'keys', 'scale', 'dtype', 'sink')
    missing = [key for key in inputs if a[key] != b[key]]
    if a['q_shape'][1:] != b['q_shape'][1:]:
        missing.append('head_shape')
    path, shape = call_changes(a, b)
    return dict(path_changed=path, shape_changed=shape,
                differing_operands=missing, output_changed=a['raw'] != b['raw'],
                physical_pages_changed=a['pages'] != b['pages'])


def trace_counts(state, identity):
    require(state['identity'] == identity and state['active_key'] is None
            and identity and len({w['rank'] for w in identity}) == len(identity)
            and [r['rank'] for r in state['ranks']] == [w['rank'] for w in identity],
            'LIMITS_IDENTITY')
    counts = {}
    for item in state['ranks']:
        trace = item['value']['trace']
        require(type(trace['calls']) is int and trace['calls'] >= 0
                and item['ok'] and trace['read_only'] and not trace['dropped']
                and not trace['failed'] and not trace['pending'], 'LIMITS_TRACE')
        counts[item['rank']] = trace['calls']
    return counts


def replay_attention(review, files):
    data = review['attention']
    samples = data['samples']
    before = json.loads(files['device/survey-before.json'])
    identity = before['identity']
    counts = trace_counts(before, identity)
    require([w['rank'] for w in identity] == [0, 1] and not any(counts.values())
            and data['injections'] == 0 and data['protocol'] == 'attention-survey-v1'
            and all(data[k] is False for k in ('qualified','actual_partition_proven','reduction_proven'))
            and len(samples) == 8, 'LIMITS_HISTORY')
    streams = {}
    for worker in identity:
        r = worker['rank']
        stream = files[f'device/attention-{r}.jsonl'].splitlines()
        calls = [json.loads(line) for line in stream]
        require(all(c['boot'] == worker['boot'] and c['rank'] == r and c['tp'] == worker['tp']
                    and c['call'] == i and not c['qualified'] for i, c in enumerate(calls)),
                'LIMITS_BOOT')
        streams[r] = [{k: v for k, v in c.items() if k != 'boot'} for c in calls]

    groups = defaultdict(list)
    decodes = []
    for i, sample in enumerate(samples):
        base = f'device/survey-{i}'
        req, rpc = (json.loads(files[base + suffix]) for suffix in ('.json', '.raw'))
        choice, = rpc['choices']
        prompt, = req['prompts']
        tokens, = req['tokens']
        n = len(prompt)
        require(choice['index'] == 0 and prompt == choice['prompt_token_ids']
                and n == sample['length'] == rpc['usage']['prompt_tokens']
                and sample['case'] == i and req['cached'] == 0
                and req['cache_salt'] == f'attention-shape-{i:02d}'
                and len(tokens) == 3 and tokens == choice['token_ids'] == sample['tokens']
                and sample['request_sha256'] == sha(files[base + '.json'])
                and sample['response_sha256'] == sha(files[base + '.raw']), 'LIMITS_REQUEST')
        after = trace_counts(json.loads(files[f'device/survey-after-{i}.json']), identity)
        require(set(sample['steps']) == set(map(str, counts)), 'LIMITS_RANKS')
        for rank in counts:
            calls = streams[rank][counts[rank]:after[rank]]
            require(counts[rank] < after[rank] <= len(streams[rank])
                    and calls == sample['steps'][str(rank)], 'LIMITS_STEPS')
            span(calls, n, before['ranks'][rank]['value']['trace']['sites'], False)
            for call in calls:
                for row in call['rows']:
                    pos = row['position']
                    prefix = fingerprint(prefix_at(prompt, tokens, pos))
                    groups[rank, call['site'], pos, prefix].append((i, n, row))
                    if pos >= n:
                        dense = row['key_order'] == fingerprint(list(range(pos + 1)))
                        if dense:
                            require(row['keys'] == pos + 1 and [q for q, _ in row['pages']]
                                    == list(range(pos // row['page_size'] + 1)), 'LIMITS_PAGES')
                        decodes.append(dict(case=i, rank=rank, call=call['call'], position=pos,
                                            keys=row['keys'], pages=len(row['pages']), dense=dense,
                                            path=row['path'], direct=row['direct'], prefix=prefix))
        counts = after
    require(all(counts[r] == len(streams[r]) for r in streams) and compare(samples) == data['pairs'],
            'LIMITS_TRAILING')

    # Existing compare() keeps the original prefill pairs. Add only pairs
    # involving decode, joined by rank, site, position and exact prefix.
    additions = []
    for (rank, site, pos, prefix), rows in sorted(groups.items()):
        for (i, na, a), (j, nb, b) in combinations(rows, 2):
            if pos < min(na, nb):
                continue
            additions.append(dict(cases=[i, j], rank=rank, position=pos, site=site, prefix=prefix,
                                  lengths=[na, nb], paths=[a['path'], b['path']],
                                  dense_pair=a['key_order'] == b['key_order'] ==
                                  fingerprint(list(range(pos + 1))),
                                  **classify(a, b)))
    return dict(prefill_pairs=len(data['pairs']), decode=decodes, extra_pairs=additions,
                same_operands=sum(not p['differing_operands'] for p in additions),
                same_pages_changed_operands=sum(not p['physical_pages_changed']
                                               and bool(p['differing_operands']) for p in additions),
                actual_partition_proven=False, reduction_order_proven=False)


def text_projection(files, survey):
    """Bind qctrl34's measured requests to the raw calls after the initial counter."""
    before = json.loads(files['device/survey-before.json'])
    identity = before['identity']
    start = trace_counts(before, identity)
    require(list(start) == [0, 1] and survey['protocol'] == 'projection-survey-v1'
            and survey['injections'] == 0 and survey['qualified'] is False
            and survey['business'], 'LIMITS_HEAD_HISTORY')
    counts = {}
    streams = {}
    for member in identity:
        r = member['rank']
        path = f'device/projection-{r}.jsonl'
        raw = files[path]
        calls = [json.loads(line) for line in raw.splitlines()]
        require(sha(raw) == survey['jsonl_sha256'][path] and calls
                and all(c['rank'] == r and c['boot'] == member['boot'] and c['tp'] == member['tp']
                        and c['call'] == i and c['site'] == 'language_model.lm_head'
                        and c['qualified'] is False and c['truncated'] is False
                        and c['applications'] and c['bias'] is False
                        and all(a['bias'] is False and a['truncated'] is False
                                for a in c['applications'])
                        for i, c in enumerate(calls)), 'LIMITS_HEAD')
        counts[str(r)] = dict(calls=len(calls), biased_calls=0, sha256=sha(raw))
        streams[r] = [{k: v for k, v in c.items() if k != 'boot'} for c in calls]
    for i, sample in enumerate(survey['business']):
        end = trace_counts(json.loads(files[f'device/survey-after-{i}.json']), identity)
        require(sample['request_sha256'] == sha(files[f'device/survey-{i}.json'])
                and sample['response_sha256'] == sha(files[f'device/survey-{i}.raw'])
                and set(sample['steps']) == set(map(str, start)), 'LIMITS_HEAD_REQUEST')
        for rank in start:
            require(start[rank] < end[rank] <= len(streams[rank])
                    and sample['steps'][str(rank)] == streams[rank][start[rank]:end[rank]],
                    'LIMITS_HEAD_STEPS')
        start = end
    require(all(start[r] == len(rows) for r, rows in streams.items()), 'LIMITS_HEAD_TRAILING')
    return counts


def vision(files, headers):
    # These are independent sources. Do not infer a loaded bias, execution
    # or exact weight identity from model metadata or image token counts.
    require(sha(headers) == HEADER_SHA, 'LIMITS_HEADERS')
    meta = json.loads(headers)
    fc1 = [item for item in meta['groups'] if item['role'].startswith('model.visual.merger.linear_fc1.')]
    log = files['device/trial.log']
    lines = [s for s in log.splitlines() if b'visual.merger.{linear_fc1,linear_fc2}' in s]
    require(len(lines) == 1 and b'Worker_TP0' in lines[0]
            and b'unquantized [w=bfloat16]' in lines[0], 'LIMITS_MERGER')
    replies = {sha(b): json.loads(b) for n, b in files.items()
               if n.startswith('device/image-wave-') and n.endswith('.raw')}
    wires = [w for n, b in files.items() if n.startswith('device/image-wave-')
             and n.endswith('.json') for w in json.loads(b)['wire']]
    require(len(replies) == len(wires) > 0 and set(replies) == {w['reply_sha256'] for w in wires}
            and all(replies[w['reply_sha256']]['id'] == w['id']
                    and replies[w['reply_sha256']]['usage'] == w['usage'] for w in wires),
            'LIMITS_VISION_WIRE')
    counts = Counter(str(w['usage']['prompt_tokens_details']['multimodal_tokens']['image']) for w in wires)
    return dict(headers=sha(headers), header_model=meta['meta'], source_fields=fc1,
                tp0_inventory_line=sha(lines[0]), log=sha(log),
                image_token_histogram=counts, distinct_images=len({w['image'] for w in wires}),
                calls_observed=json.loads(files['device/discovery-final.json'])['calls_observed'],
                fusion_proven=False)


def dispatch_replay(sources):
    """Use only the pinned planner and dispatcher. Stubs record API extents, never kernels."""
    import ast
    from dataclasses import dataclass, replace
    from types import SimpleNamespace

    expected = 'ae41a90fb1837993d0393d99c59d0eb2ca44e512b94b767892f92e46de7b39a0'
    require(sources and all(sha(src) == expected for src in sources.values()), 'LIMITS_QSA_SOURCE')
    tree = ast.parse(next(iter(sources.values())))
    selected = {'build_qsa_request_plan', 'build_qsa_union_group_row_map', 'dispatch_qsa_attention'}
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)
                 or (isinstance(node, ast.FunctionDef) and node.name in selected)]
    ns = dict(dataclass=dataclass, torch=SimpleNamespace(Tensor=list), _union_inputs_available=True)
    exec(compile(tree, 'attention_dispatch.py', 'exec'), ns)
    records = []

    def reader(path):
        def capture(rows, *args, **kwargs):
            records.append([path, rows[0], rows[-1]])
        return capture

    def schedule(starts, phases, n):
        def cpu(items):
            return SimpleNamespace(device=SimpleNamespace(type='cpu'), tolist=lambda: items)
        plan = ns['build_qsa_request_plan'](cpu(starts), n, cpu(phases))
        require(plan.covered_rows == n, 'LIMITS_QSA_COVERAGE')
        return replace(plan, prepared_union_batches=(None,) * len(plan.union_batches))

    def dispatch(plan, n):
        records.clear()
        rows = list(range(n))
        ns['dispatch_qsa_attention'](rows, None, None, rows, None, rows, rows, None, rows, plan)
        return records.copy()

    ns.update(qsa_gbsa_attention=reader('standard'), qsa_union_gbsa_attention=reader('single'),
              qsa_union_gbsa_attention_batch=reader('multi'))
    # Same physical lengths. Row 11 is outside the actual request extent.
    starts = [0, 3, 10, 11, 12]
    mixed = schedule(starts, [True, True, False, False], 11)
    batch, = mixed.union_batches
    lanes = ns['build_qsa_union_group_row_map'](batch.query_starts)
    first = dispatch(mixed, 11)
    separate_starts = [0, 3, 4, 11, 12]
    separate = dispatch(schedule(separate_starts, [True, False, True, False], 11), 11)

    def missing(*args, **kwargs):
        raise RuntimeError('aclnnQsaUnionInputs or aclnnQsaUnionInputsGetWorkspaceSize not in provider')

    ns['qsa_union_gbsa_attention_batch'] = missing
    fallback = dispatch(mixed, 11)
    ns['qsa_union_gbsa_attention_batch'] = reader('multi')
    following = dispatch(mixed, 11)
    return dict(source=expected, references=sorted(sources), devices_used=False,
                operator_calls_stubbed=True, starts=starts, actual_rows=11, lanes=lanes,
                adjacent_prefills=first, separated_starts=separate_starts, separated_prefills=separate,
                missing_union_symbol=fallback, after_fallback=following)


def replay(ledger, vault, headers):
    history = {}
    for name in ARCHIVES:
        review, files, history[name] = read_run(ledger, vault, name)
        if name == 'qatt39':
            attention = replay_attention(review, files)
        elif name == 'qctrl34':
            text = text_projection(files, review['survey'])
        else:
            visual = vision(files, headers.read_bytes())
    mechanisms = (ledger / 'mechanisms-dev179.json').read_bytes()
    index = json.loads(mechanisms)
    scope = [entry for entry in index['models']['q4'] if entry['row'] in (33, 34, 35)]
    require([entry['row'] for entry in scope] == [33, 34, 35] and
            all(entry['status'] == 'no_catalogue_variant' and not entry['variants'] for entry in scope),
            'LIMITS_SCOPE_DRIFT')
    sources, mirrors = {}, {}
    visual_sources = json.loads((ledger / 'matmul-source34.json').read_bytes())['images']
    for q in ('q2', 'q3'):
        root = vault / 'review21' / q
        model = root / 'vllm_ascend/models/qwen4_exp'
        sources[q] = (model / 'attention_dispatch.py').read_bytes()
        files = [root / name for name in visual_sources[q]]
        files += [model / name for name in ('qsa.py', 'gbsa.py', 'gbsa_union.py')]
        files += [root / 'vllm_ascend/ops/gbsa.py', root / 'vllm/models/qwen4_exp/amd/model.py']
        native = root.with_name(q + 'native')
        files += [native / 'vllm-workspace/vllm-ascend/csrc/torch_binding.cpp',
                  native / 'usr/local/Ascend/cann-9.3.0.P253/python/site-packages/cann_ops_transformer'
                  / 'csrc/attention/generic_block_sparse_attention.cpp']
        mirrors[q] = {p.relative_to(root.parent).as_posix(): sha(p.read_bytes()) for p in files}
        require(all(mirrors[q][q + '/' + name] == spec['sha256']
                    for name, spec in visual_sources[q].items()), 'LIMITS_SOURCE_DRIFT')
    return dict(schema='paired-limits-1', history=history, wheel=index['wheel'],
                cpu_dispatch=dispatch_replay(sources), reference_sources=mirrors,
                index_sha256=sha(mechanisms), unimplemented=[s['row'] for s in scope],
                qatt39=attention, qctrl34=text, qvis43=visual, qualification_granted=False)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('headers', type=Path)
    parser.add_argument('--vault', default=Path('.codex-tmp'), type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.ledger, args.vault, args.headers), indent=2, sort_keys=True))
