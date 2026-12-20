"""Paired attention control with no installed package or Worker audit channel."""

from collections import Counter
from hashlib import sha256
import gzip
import io
import json
import math
import re
import tarfile

from . import paired_text_archive as text
from .dedicated_review import require
from .visual_cases import choice, text_request, text_waves


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def alignment(baseline, observations):
    """Keep wave-local identity, then compare only at the first differing OFF position."""
    result = text.controls_for(baseline, observations)
    step = baseline['off_first']
    if step is None:
        return result
    before, _, after = baseline['tokens']
    require(type(step) is int and 0 <= step < len(before) == len(after) and
            before[:step] == after[:step] and before[step] != after[step], 'PLAIN_FIRST')
    ready = result['pass_numbers']
    keep = [i for i in ready if observations[i]['tokens'][:step] == before[:step]]
    result.update(step=step, prefix=before[:step], prefix_aligned=keep,
                  earlier_divergence=[i for i in ready if i not in keep],
                  baseline_id_passes=[i for i in keep if observations[i]['tokens'][step] == before[step]],
                  restored_id_passes=[i for i in keep if observations[i]['tokens'][step] == after[step]])
    return result


def _answer(item, index, seen):
    r = item['response']
    request = text_request(index)
    identity = r['id']
    require(type(item['index']) is int and item['index'] == index and
            r['model'] == request['model'] and r['object'] == 'chat.completion' and
            type(identity) is str and identity and identity not in seen and
            type(r['choices'][0]['index']) is int and r['usage']['completion_tokens'] == 4 and
            choice(r, 4) == (item['tokens'], item['text'], item['reasoning']), 'PLAIN_RESPONSE')
    parsed = text.pt.effects.parse_request(r, request, index, item['input_sha256'], sorted_body=True)
    require(text.pt.natural(parsed['cached']) and parsed['cached'] <= len(r['prompt_token_ids']),
            'PLAIN_CACHE')
    seen.add(identity)
    return parsed


def _point(item, step):
    """Describe the selected ID and gap. Display labels may be ambiguous."""
    r = item['response']
    prefix = r['prompt_token_ids'] + item['tokens'][:step]
    out = dict(prefix_sha256=digest(prefix), position=len(prefix), token=item['tokens'][step])
    scores = (r['choices'][0].get('logprobs') or {}).get('content')
    if not scores:
        return dict(out, reason='NO_SCORES')
    item = scores[step]
    ranked = [p.get('logprob') for p in item.get('top_logprobs') or []]
    if len(ranked) != 5 or not all(type(x) in (float, int) and math.isfinite(x) and
                                   -9999 < x <= 0 for x in ranked + [item.get('logprob')]):
        return dict(out, reason='INCOMPLETE_OR_NONFINITE')
    ranked.sort(reverse=True)
    require(ranked[0] == item['logprob'], 'PLAIN_GREEDY')
    return dict(out, selected_logprob=ranked[0], top_gap=ranked[0] - ranked[1])


def _check_trial(main, native):
    start = native.doc('starting')
    pre = native.read('check/precheck.json')
    status = native.doc('state')
    pc = native.read('check/state.json')
    argv = main.pre['argv']
    cycles = len(main.done['results'])
    require(main.profile['protocol'] == 'q4-dp-attention' and
            native.read('in/profile.json') == dict(model='q4', operation='dedicated-visual',
                api_count=1, protocol='q4-dp-attention-plain') and
            argv[-4:] == ['--worker-extension-cls','dcatpfi_tools.service_dedicated_worker.DedicatedWorker',
                          '--middleware','dcatpfi_tools.service_dedicated.Middleware'] and
            start['argv'] == argv[:-4] and not {'--worker-extension-cls','--middleware'} & set(start['argv'])
            and start['protocol'] == 'q4-dp-attention-plain' and cycles == start['cycles'] == 4 and
            all(start[k] is False for k in ('installed','plugin','qualification_granted',
                                             'worker_extension','middleware')) and
            type(start['injections']) is int and start['injections'] == 0, 'PLAIN_SCOPE')
    require(pre == dict(start, devices_used=False, requests=[digest(text_request(i)) for i in range(7)])
            and native.doc('completed') == dict(start, completed=cycles) and
            status['phase'] == pc['phase'] == 'FINISHED' and status['scan']['status'] == 'OK' and
            pc['devices_used'] is False and status['devices_used'] is True and
            status['qualification_granted'] is False and status['model'] == main.state['model'] and
            status['image'] == pc['image'] == main.state['image'] and
            pc['inputs'] == status['inputs'] == sha256(native.raw('in/inputs.json')).hexdigest()
            and native.raw('in/visual_cases.py') == main.raw('in/visual_cases.py'), 'PLAIN_IDENTITY')
    release = native.doc('release')
    guard = [json.loads(v) for v in native.raw('bounded.jsonl').splitlines()]
    require(guard[0]['phase'] == 'begin' and guard[-1]['phase'] == 'guard_ended' and
            0 < guard[-1]['time'] - guard[0]['time'] <= 3600 and release['exit'] == 0 and
            release['removed'] is True and release['completed'] == cycles, 'PLAIN_RELEASE')
    trace = native.raw('device/trial.log').decode('utf-8', 'replace')
    groups = re.findall(r'rank (\d+) in world size 2 is assigned as DP rank (\d+), PP rank 0, '
                        r'PCP rank 0, TP rank 0, ETP rank 0, EP rank (\d+),', trace)
    require(sorted(groups) == [('0','0','0'), ('1','1','1')], 'PLAIN_DP_ASSIGNMENT')
    return dict(archive=native.checksum, model=status['model'], image=status['image'],
                inputs=pc['inputs'], precheck=sha256(native.raw('check/precheck.json')).hexdigest(),
                release=release, ranks_dp_ep=sorted(groups), start=start)


class _Native:
    # Read only the sealed archive. No product startup or idle RPC exists in this protocol.
    raw = text.Window.raw
    read = text.Window.read
    doc = text.Window.doc

    def __init__(self, payload, checksum):
        require(sha256(payload).hexdigest() == checksum, 'PLAIN_ARCHIVE_SHA')
        self.checksum = checksum
        self.tar = tarfile.open(fileobj=io.BytesIO(gzip.decompress(payload)))

    def verify(self):
        names = self.tar.getnames()
        require(len(names) == len(set(names)) and
                all(t.isdir() or t.isfile() for t in self.tar), 'PLAIN_ARCHIVE')
        for folder, field in [('in','inputs'),('check','files'),('device','files')]:
            manifest = self.read(f'{folder}/{field}.json')
            if folder != 'in':
                require(set(manifest) == {t.name.split('/', 1)[1] for t in self.tar
                        if t.isfile() and t.name.startswith(folder + '/') and
                        t.name != f'{folder}/{field}.json'}, 'PLAIN_INVENTORY')
            require(all(sha256(self.raw(f'{folder}/{key}')).hexdigest() == value
                    for key, value in manifest.items()), 'PLAIN_ORIGINAL')
        expected = {f'plain-{g}-{p}-{w}.json' for g in range(4) for p in range(3) for w in range(3)}
        require({k for k in manifest if k.startswith('plain-')} == expected and
                not any(k.startswith(('permit','startup','dcat-','cfe-','initial','ending',
                                      'catalogue','exit-','control')) for k in manifest), 'PLAIN_RECORDS')

def compare(main, unarmed, payload, archive_sha):
    """Match the native and installed controls to the already audited product cycles."""
    primary = text.reference(main, unarmed)
    native = _Native(payload, archive_sha)
    try:
        native.verify()
        facts = _check_trial(main, native)
        require(len({main.checksum, unarmed.checksum, native.checksum}) == 3, 'PLAIN_REPEAT')
        seen = {key for row in primary['rows'] for key in row['requests']['response_ids']}
        for instance in (main, unarmed, native):
            warmup, = instance.doc('warmup')
            _answer(warmup, 6, seen)
        paired, excluded = 0, 0
        responses = []
        changed = []
        interesting = {answer['index'] for row in primary['rows'] for wave in row['waves']
                       for answer in wave['answers'] if answer['off_first'] is not None}
        for cycle, row in enumerate(primary['rows']):
            label = ('dcat-' if row['entry'] == 'dcat' else 'cfe-') + row['public'].split('.')[-1]
            for w, (wave, indices) in enumerate(zip(row['waves'], text_waves(None), strict=True)):
                records = []
                for phase in range(3):
                    key = f'plain-{cycle}-{phase}-{w}'
                    for run in (unarmed, native):
                        batch = run.doc(key)
                        parsed = [_answer(item, i, seen) for item, i in zip(batch, indices, strict=True)]
                    records.append((key, batch, parsed))
                for slot, (answer, index) in enumerate(zip(wave['answers'], indices, strict=True)):
                    require(index == answer['index'], 'PLAIN_SLOT')
                    same = alignment(answer, [v[slot] for _, _, v in records])
                    rowkey = dict(cycle=cycle, entry=row['entry'], public=row['public'], wave=w,
                                  slot=slot, index=index, request=answer['input_sha256'],
                                  prompt=answer['prompt_sha256'])
                    paired += len(same['pass_numbers'])
                    excluded += len(same['cache_excluded'])
                    samples = []
                    for i, (key, batch, _) in enumerate(records):
                        item = batch[slot]
                        samples.append(dict(phase=i, label=key,
                            record_sha256=sha256(native.raw('device/'+key+'.json')).hexdigest(),
                            ids=item['tokens'], cache_aligned=i in same['pass_numbers']))
                    responses.append(dict(rowkey, observations=samples, comparison=same))
                    if answer['off_first'] is None:
                        continue
                    step = same['step']
                    pre = main.doc(label + (f'-paired-base-{w}' if w else '-base'))[slot]
                    off = main.doc(label + (f'-paired-restored-{w}' if w else '-restored'))[slot]
                    before, after = _point(pre, step), _point(off, step)
                    require(before['prefix_sha256'] == after['prefix_sha256'], 'PLAIN_MAIN_PREFIX')
                    matches = [_point(records[i][1][slot], step) for i in same['prefix_aligned']]
                    require(all(m['prefix_sha256'] == before['prefix_sha256'] for m in matches),
                            'PLAIN_OBS_PREFIX')
                    changed.append(dict(rowkey, before=before, restored=after, native=matches,
                                        comparison=same, installed=answer['unarmed']))
        histogram = []
        for idx in sorted(interesting):
            counts = Counter(tuple(s['ids']) for r in responses if r['index'] == idx
                             for s in r['observations'] if s['cache_aligned'])
            histogram.append(dict(index=idx, sequences=[dict(ids=list(k), count=v)
                                                       for k, v in sorted(counts.items())]))
        return dict(schema='paired-native-attention.1', main=main.checksum, unarmed=unarmed.checksum,
                    native=facts, differences=changed, aligned=paired, cache_excluded=excluded,
                    observations=responses, by_index_context_only=histogram, qualification_granted=False,
                    scheduler_identity_proven=False, mask_identity_proven=False,
                    positions_are_free_running=True, causation_established=False, control_operations=0)
    finally:
        native.tar.close()
