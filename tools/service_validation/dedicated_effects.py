"""Offline matched-prefix diagnostics for the dedicated visual trials.

Only score actual returned token IDs under an identical prefix. This is not
teacher forcing. The surviving prefix depends on the free-running outputs.
"""
import hashlib
import json
import math
import tarfile
from pathlib import Path

from .dedicated_review import require
from .visual_cases import request


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parse(answer, image, index, body_sha, *, sorted_body, length=4):
    require(type(length) is int and length in (4,8), 'PROTOCOL_LENGTH')
    return parse_request(answer,request(image,length),index,body_sha,sorted_body=sorted_body,length=length)


def parse_request(answer, payload, index, body_sha, *, sorted_body, length=4):
    """Accept a caller-reconstructed, hashed body, including alternate questions."""
    require(type(length) is int and length in (4,8) and payload['max_tokens']==length,'PROTOCOL_LENGTH')
    require(sha(json.dumps(payload, sort_keys=sorted_body).encode()) == body_sha, 'REQUEST_BYTES')
    canonical = sha(json.dumps(payload, sort_keys=True).encode())
    prompt = answer['prompt_token_ids']
    require(isinstance(prompt, list) and prompt and all(type(i) is int and i >= 0 for i in prompt)
            and len(prompt) == answer['usage']['prompt_tokens'], 'PROMPT')
    choice, = answer['choices']
    ids = choice['token_ids']
    require(choice['index'] == 0 and len(ids) == length and
            all(type(t) is int and t >= 0 for t in ids), 'CHOICE')
    scores = (choice.get('logprobs') or {}).get('content')
    require(not scores or len(scores) == len(ids), 'LOGPROB_SPAN')
    def valid(value):
        return type(value) in (float, int) and math.isfinite(value) and -9999 < value <= 0
    lps = [s.get('logprob') for s in scores] if scores else [None] * len(ids)
    return dict(image=index, request=canonical, prompt=sha(json.dumps(prompt).encode()),
                tokens=ids, cached=(answer['usage'].get('prompt_tokens_details') or {}).get('cached_tokens'),
                logprob=[float(v) if valid(v) else None for v in lps],
                top5_finite=bool(scores) and all(len(s['top_logprobs']) == 5 and
                    all(valid(v.get('logprob')) for v in s['top_logprobs']) for s in scores))


def compare(base, active, restored):
    phases = (base, active, restored)
    for key in ('image', 'request', 'prompt'):
        require(len({x[key] for x in phases}) == 1, 'UNPAIRED_' + key)
    ids = base['tokens']
    def divergence(other):
        require(len(other['tokens']) == len(ids), 'LENGTH')
        return next((i for i,t in enumerate(ids) if t != other['tokens'][i]), None)
    changed, off = divergence(active), divergence(restored)
    n = min(i for i in (changed, off, len(ids)) if i is not None)
    trace = dict(index=base['image'], on_first=changed, off_first=off, common_prefix=n,
                 cached=[r['cached'] for r in phases],
                 top5_finite=all(x['top5_finite'] for x in phases), scored_tokens=0)
    if not n:
        return dict(trace, reason='DIVERGED_AT_FIRST_TOKEN')
    if any(x is None for r in phases for x in r['logprob'][:n]):
        return dict(trace, reason='UNAVAILABLE_OR_NONFINITE')
    nll = [-math.fsum(r['logprob'][:n])/n for r in phases]
    delta = [x - nll[0] for x in nll[1:]]
    def perplexity(x):
        try:
            return math.exp(x)
        except OverflowError:
            return None
    return dict(trace, scored_tokens=n, nll=nll, ppl=list(map(perplexity, nll)),
                delta_nll=delta, ppl_ratio=list(map(perplexity, delta)))


class Archive:
    def __init__(self, directory):
        p = Path(directory)
        raw = p / 'evidence.tar.gz'
        info = json.loads((p/'evidence.json').read_bytes())
        with raw.open('rb') as f:
            h = hashlib.file_digest(f, 'sha256').hexdigest()
        require(info['local_archive_sha256'] == h, 'ARCHIVE')
        self.metadata = dict(archive=h, wheel=info['build']['sha256'])
        self.file = tarfile.open(raw)
        self.manifest = self.doc('files')
        self.inputs = json.loads(self.read('in/inputs.json'))

    def read(self, path):
        return self.file.extractfile(path).read()

    def doc(self, label):
        path = label+'.json'
        b = self.read('device/'+path)
        if label != 'files':
            require(sha(b) == self.manifest[path], 'RESULT_SHA')
        return json.loads(b)

    def wave(self, label, fixtures):
        rows = self.doc(label)
        require([x['index'] for x in rows] in ([0], [0, 1]), 'INDICES')
        parsed = [parse(r['response'], fixtures[r['index']], r['index'],
                        r['input_sha256'], sorted_body=True) for r in rows]
        require([p['tokens'] for p in parsed] == [r['tokens'] for r in rows], 'TOKEN_MISMATCH')
        return parsed


def analyse(window, controls=()):
    src = Archive(window)
    opened = [src.file]
    try:
        raw = src.read('in/images.json')
        require(sha(raw) == src.inputs['images.json'], 'IMAGES')
        images = json.loads(raw)
        rows, independent, previous = [], [], None
        for result in src.doc('completed')['results']:
            prefix = 'dcat' if result['entry']=='dcat' else 'cfe'
            key = prefix+'-'+result['public'].split('.')[-1]
            base, active, restored = [src.wave(key+'-'+suffix, images)
                                      for suffix in ('base','wave-0','restored')]
            comparisons = [compare(*triple) for triple in zip(base, active, restored, strict=True)]
            continuity = None
            if previous is not None:
                continuity = [compare(b, a, a)['off_first'] for b, a in zip(previous, base, strict=True)]
            rows.append(dict(label=key, baseline=base, active=active, restored=restored,
                             previous_off_to_base=continuity, checks=comparisons))
            previous = restored
        require(bool(rows), 'EMPTY')
        for directory in controls:
            old = Archive(directory)
            opened.append(old.file)
            require(old.inputs['images.json']==src.inputs['images.json'], 'CONTROL_IMAGES')
            if 'dcat-input_quant-base.json' in old.manifest:
                # The rejected opening must have happened after this wave.
                require('dcat-input_quant-wave-0.json' not in old.manifest, 'CONTROL_WRITTEN')
                pair = old.wave('dcat-input_quant-base', images)
                shape = 'paired-preparation'
            else:
                pair = []
                for i in (0, 1):
                    k = 'image-wave-'+str(i)
                    row, = old.doc(k)['wire']
                    path = k+'-image-'+str(i)+'.raw'
                    response = old.read('device/'+path)
                    require(sha(response)==old.manifest[path]==row['reply_sha256']
                            and images[i]['sha256']==row['image'], 'CONTROL_RESPONSE')
                    got = parse(json.loads(response), images[i], i, row['request_sha256'], sorted_body=False)
                    require(got['tokens']==row['tokens'], 'CONTROL_TOKENS')
                    pair.append(got)
                shape = 'serial-discovery'
            for b, c in zip(rows[0]['baseline'], pair, strict=True):
                compare(b, c, c)
            independent.append(dict(**old.metadata, protocol=shape, observations=pair))
        checks = [x for row in rows for x in row['checks']]
        return dict(**src.metadata, phase_order=['base','wave-0','restored'],
                    prefix_only=True, teacher_forced=False, samples=len(checks),
                    same_tokens=sum(x['off_first'] is None for x in checks),
                    changed_on=sum(x['on_first'] is not None for x in checks),
                    matched_positions=sum(x['scored_tokens'] for x in checks),
                    controls=independent, rows=rows, qualification_granted=False)
    finally:
        for f in opened:
            f.close()

def paired(reference, control):
    """Compare identical client schedules without assuming the same DP assignment."""
    from contextlib import closing
    from dcatpfi_tools.service_replicas import merge_views
    a = Archive(reference)
    with closing(a.file):
        b = Archive(control)
        with closing(b.file):
            require(a.metadata['wheel'] == b.metadata['wheel'] and
                    a.inputs['images.json'] == b.inputs['images.json'] and
                    a.doc('starting')['argv'] == b.doc('starting')['argv'] and
                    a.doc('state')['model'] == b.doc('state')['model'] and
                    a.doc('state')['image'] == b.doc('state')['image'], 'STACK')
            fixtures = json.loads(a.read('in/images.json'))
            api = b.doc('startup')
            census = merge_views(api)
            require(census['apis'] == [0, 1] and census['tp'] == {0:[0],1:[1]} and
                    census['ep'] == [0,1] and census['prefix'] and census['async_scheduling'],
                    'CONTROL_TOPOLOGY')
            require(b.doc('state')['phase'] == 'FINISHED' and b.doc('release')['removed']
                    and not any(s == 'permit-scope.json' or s.endswith(('-open-command.json',
                                '-clean-command.json')) for s in b.manifest), 'NOT_A_CONTROL')
            def idle(label):
                r = b.doc(label)
                require(r['active_key'] is None and r['exit_code']==0 and r['service']==census['run']
                        and r['identity']==api[0]['identity'] and [x['rank'] for x in r['ranks']]==[0,1]
                        and all(x['ok'] and x['value']['owner'] is None and
                                x['value']['report']==dict(idle=True,pins=0) for x in r['ranks']), 'CONTROL_IDLE')
            idle('initial')
            idle('ending')
            done = b.doc('completed')['results']
            original = a.doc('completed')['results']
            require(len(done)==len(original)==8, 'CONTROL_LENGTH')
            rows = []
            for i, (ref, record) in enumerate(zip(original,done)):
                require(record['cycle']==i and record['authorized'] is False, 'CONTROL_PERMIT')
                label = 'control-'+str(i)
                key = ('dcat-' if ref['entry']=='dcat' else 'cfe-')+ref['public'].split('.')[-1]
                for phase in ('base','wave-0','wave-1','wave-2','restored'):
                    idle(label+'-'+phase+'-idle')
                    def bodies(src, prefix):
                        return [(x['index'], x['input_sha256'], x['response']['prompt_token_ids'])
                                for x in src.doc(prefix+'-'+phase)]
                    require(bodies(a,key)==bodies(b,label), 'DIFFERENT_INPUT')
                base, middle, after = [b.wave(label+'-'+s,fixtures) for s in ('base','wave-0','restored')]
                old = a.wave(key+'-base', fixtures)
                off = a.wave(key+'-restored', fixtures)
                rows.append(dict(index=i, baseline=base, middle=middle, after=after,
                                 checks=[compare(*seq) for seq in zip(base,middle,after,strict=True)],
                                 same_transition=[(x['tokens'],y['tokens'])==(p['tokens'],q['tokens'])
                                     for x,y,p,q in zip(base,after,old,off,strict=True)]))
            return dict(**b.metadata, reference=a.metadata['archive'], rows=rows,
                        samples=sum(len(x['checks']) for x in rows), idle_checks=2+5*len(rows),
                        different=sum(c['off_first'] is not None for x in rows for c in x['checks']),
                        matched_transitions=sum(sum(x['same_transition']) for x in rows),
                        same_engine_assignment_proven=False, qualification_granted=False)
