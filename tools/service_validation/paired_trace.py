"""Offline free-generation trace audit for blue paired attention archives.

Use the matching installed wheel and three independently pinned archive digests.
Only the active queries contain worker rows. Never join them to OFF via position.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

from . import paired_native_control as native
from .dedicated_review import require
from .visual_cases import text_waves


def _sha(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _identity(item):
    r = item['response']
    choice, = r['choices']
    cached = r['usage']['prompt_tokens_details']['cached_tokens']
    require(type(cached) is int and cached >= 0 and type(choice['index']) is int
            and choice['index'] == 0 and item['tokens'] == choice['token_ids']
            and all(type(x) is int and x >= 0 for x in item['tokens'] + r['prompt_token_ids']),
            'TRACE_CHOICE')
    return (item['index'], item['input_sha256'], _sha(r['prompt_token_ids']), cached)


def _scores(item):
    scores = item['response']['choices'][0]['logprobs']
    require(scores and len(scores['content']) == len(item['tokens']), 'TRACE_SCORES')
    for step in range(len(item['tokens'])):
        require('selected_logprob' in native._point(item, step), 'TRACE_TOP5')
    return scores


def signature(items):
    """Include ordered choice IDs and every returned API score/label. Exclude per-call metadata."""
    return _sha([(_identity(x), x['tokens'], _scores(x)) for x in items])


def first_difference(before, after):
    require(_identity(before) == _identity(after), 'TRACE_PROMPT_OR_CACHE')
    left, right = (_scores(x)['content'] for x in (before, after))
    step = next((i for i, (a, b) in enumerate(zip(before['tokens'], after['tokens'], strict=True))
                 if a != b), None)
    if step is None:
        return None
    # Compare the same *selected* token only before the first differing ID.
    # Do not use the runner-up's display text to recover an unselected ID.
    first = next((i for i in range(step) if left[i]['logprob'] != right[i]['logprob']), None)
    points = []
    for item in (before, after):
        point = native._point(item, step)
        top = sorted(item['response']['choices'][0]['logprobs']['content'][step]['top_logprobs'],
                     key=lambda p: -p['logprob'])
        points.append(dict(point, response_id=item['response']['id'],
                           selected_prefix_logprobs=[x['logprob'] for x in _scores(item)['content'][:step]],
                           two_top_labels_equal=top[0]['token'] == top[1]['token'],
                           second_logprob=top[1]['logprob']))
    require(points[0]['prefix_sha256'] == points[1]['prefix_sha256'], 'TRACE_PREFIX')
    return dict(step=step, prefix=before['tokens'][:step], earlier_selected_score_delta=first,
                before=points[0], restored=points[1], unselected_token_id_proven=False)


def active_spans(query, prior):
    """After paired_text_archive audit. Preserve internal IDs and per-engine order."""
    tracks = {}
    for identity, result in zip(query['identity'], query['ranks'], strict=True):
        rank = identity['rank']
        axis = result['value']['report']['replica_axis']
        replica = identity['replica']
        require(result['rank'] == rank and replica['tp'] == [rank] and
                replica['engine'] == axis['engine'] and axis['omitted'] == 0, 'TRACE_BLUE_AXIS')
        old = prior.get(rank, [])
        steps = axis['steps']
        require(steps[:len(old)] == old, 'TRACE_REWRITTEN')
        prior[rank] = steps
        for i, step in enumerate(steps[len(old):], len(old)):
            ext = step['extent']
            offset = 0
            for key, slot, begin, count in zip(*(step[k] for k in ('requests','slots','first','counts')),
                                                strict=True):
                track = tracks.setdefault(key, dict(rank=rank, engine=axis['engine'], boot=identity['boot'],
                                                     slot=slot, begin=begin, end=begin, spans=[]))
                require((track['rank'], track['slot'], track['end']) == (rank, slot, begin)
                        and count > 0, 'TRACE_GAP')
                track['spans'].append(dict(local_step=i, offset=offset, count=count, first=begin,
                                           valid=ext['valid'], physical=ext['physical'],
                                           reader=step['receipt']['reader']))
                track['end'] += count
                offset += count
            require(ext['valid'] == offset and ext['padding'] == ext['physical'] - offset >= 0,
                    'TRACE_EXTENT')
    return tracks


def candidates(active, tracks):
    """A unique length is a lead only, never a request ID or a sampling-row witness."""
    result = []
    for item in active:
        prompt = item['response']['prompt_token_ids']
        cached = _identity(item)[-1]
        expected = len(prompt) + len(item['tokens']) - 1
        keys = [key for key, row in tracks.items() if row['begin'] == cached and row['end'] == expected]
        result.append(dict(index=item['index'], response_id=item['response']['id'], start=cached,
                           prompt_length=len(prompt), end=expected, candidates=keys))
    return result


def _control(comparison, label, items, slot, step, before, restored):
    sample = items[slot]
    record = dict(label=label, response_id=sample['response']['id'])
    if _identity(sample) != _identity(before[slot]):
        return dict(record, excluded='CACHE')
    if sample['tokens'][:step] != before[slot]['tokens'][:step]:
        return dict(record, excluded='EARLIER_DIVERGENCE')
    point = native._point(sample, step)
    require(point['prefix_sha256'] == comparison['before']['prefix_sha256'], 'TRACE_CONTROL_PREFIX')
    return dict(record, **point, same_sequence=sample['tokens'] == restored[slot]['tokens'],
                same_choice_scores_and_ids=signature([sample]) == signature([restored[slot]]),
                same_wave_scores_and_ids=signature(items) == signature(restored))


def review(active, installed, payload, checksum):
    # Reuse all identity, boot, cycle, query, reader, release and original SHA checks.
    audited = native.compare(active, installed, payload, checksum)
    cases, waves, records = [], [], {}
    with ExitStack() as stack:
        plain = native._Native(payload, checksum)
        stack.callback(plain.tar.close)

        def read(window, label):
            body = window.raw('device/' + label + '.json')
            records.setdefault(window.checksum, {})[label] = sha256(body).hexdigest()
            return json.loads(body)

        for cycle, row in enumerate(active.done['results']):
            label = ('dcat-' if row['entry'] == 'dcat' else 'cfe-') + row['public'].split('.')[-1]
            prior = {}
            for w, indices in enumerate(text_waves(row['name'])):
                base, off = [read(active, label + (f'-paired-{p}-{w}' if w else '-' + p))
                             for p in ('base','restored')]
                on = read(active, f'{label}-wave-{w}')
                query = f'{label}-query-{w}'
                tracks = active_spans(read(active, query), prior)
                waves.append(dict(query=query, tracks=tracks, length_only=candidates(on, tracks),
                                  baseline=signature(base), restored=signature(off)))
                for slot, index in enumerate(indices):
                    proof = first_difference(base[slot], off[slot])
                    if proof is None:
                        continue
                    controls = {}
                    for mode, source in (('unarmed', installed), ('native', plain)):
                        findings = []
                        for g in range(len(active.done['results'])):
                            for phase in range(3):
                                key = f'plain-{g}-{phase}-{w}'
                                items = read(source, key)
                                hit = _control(proof, key, items, slot, proof['step'], base, off)
                                findings.append(dict(hit, same_cycle=g == cycle, same_phase=phase == 2))
                        controls[mode] = findings
                    cases.append(dict(proof, cycle=cycle, entry=row['entry'], public=row['public'],
                                      wave=w, slot=slot, index=index, input_sha256=base[slot]['input_sha256'],
                                      controls=controls))
    require([(c['cycle'], c['wave'], c['slot'], c['step']) for c in cases] ==
            [(c['cycle'], c['wave'], c['slot'], c['comparison']['step']) for c in audited['differences']],
            'TRACE_REVIEW_DISAGREES')
    return dict(schema='paired-attention-trace.1', active=active.evidence(), unarmed=installed.evidence(),
                native=checksum, record_sha256=records, differences=cases, active_waves=waves,
                submissions=sum(len(w['length_only']) for w in waves), positions_zero_based=True,
                on_request_identity_proven=False, off_worker_schedule_proven=False,
                sampling_mask_proven=False, causation_established=False, qualification_granted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('active','unarmed','native'):
        parser.add_argument('--'+name, nargs=2, required=True, metavar=('ARCHIVE','SHA256'))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    with ExitStack() as stack:
        def window(data):
            win = native.text.Window(Path(data[0]).read_bytes(), data[1])
            stack.callback(win.tar.close)
            return win
        report = review(window(args.active), window(args.unarmed),
                        Path(args.native[0]).read_bytes(), args.native[1])
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n',
                        encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
