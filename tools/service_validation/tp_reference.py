"""Independent scalar checks for row 38, using only exact source payload matches.

The two archives need not have the same software. A historical tensor can
supply missing sample words only when its *entire* byte digest agrees, and
never supplies control, consumer, deployment or recovery evidence.
"""
from hashlib import sha256
import math
from pathlib import Path
import re
import struct

from .dedicated_effects import Archive
from .tp_entry_review import check, digest


def f32(x):
    return struct.unpack('>f', struct.pack('>f', x))[0]


def as_float(word):
    return struct.unpack('>f', struct.pack('>h', word) + b'\x00\x00')[0]


def as_word(value):
    bits = struct.unpack('>I', struct.pack('>f', value))[0]
    # Round FP32 to BF16, ties to even, and retain the sign of a zero.
    code = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    return code - 65536 if code >= 32768 else code


def scalar(word, scale):
    value = as_float(word)
    check(math.isfinite(value), 'REFERENCE_SOURCE')
    if not scale:
        check(value == 0, 'REFERENCE_ZERO')
        return word
    check(abs(value) <= as_float(as_word(f32(scale * 127))), 'REFERENCE_MAX')
    quantized = min(127, max(-128, round(f32(value / scale))))
    return as_word(math.copysign(f32(abs(quantized) * scale), value))


def step_value(bits):
    check(type(bits) is str and re.fullmatch('[0-9a-f]{8}', bits), 'REFERENCE_STEP')
    value, = struct.unpack('>f', bytes.fromhex(bits))
    check(0 <= value <= f32(as_float(0x7f7f) / 127) and bits != '80000000', 'REFERENCE_STEP')
    maximum = as_float(as_word(f32(value * 127)))
    check(math.isfinite(maximum) and f32(maximum / 127) == value, 'REFERENCE_GRID')
    return value


def index_key(rank, site, sample, full_hash):
    check(digest(full_hash) and sample['dtype'] == 'torch.bfloat16', 'REFERENCE_INPUT')
    return (rank, site, tuple(sample['shape']), tuple(sample['stride']), full_hash)


def insert(bank, rank, site, source):
    key = index_key(rank, site, source, source['sha256'])
    words = source['words']
    check(len(words) == 64 and bank.setdefault(key, words) == words, 'REFERENCE_CONFLICT')


def verify_sample(bank, rank, site, event):
    scale = step_value(event['scale_bits'])
    send = event['send']
    key = index_key(rank, site, send, event['source'])
    values = bank.get(key)
    if values is None:
        return None
    expected = [scalar(word, scale) for word in values]
    check(expected == send['words'], 'REFERENCE_WORD')
    return dict(step=event['step'], rank=rank, source=event['source'], samples=len(expected),
                changed=sum(x != y for x, y in zip(values, expected, strict=True)),
                zero_signs=sum(x == -32768 for x in expected))


def analyse(observation, trial, old_review, live_review):
    """Restrict reuse to a checked observation and a separately accepted TP2 trial."""
    before = Archive(observation)
    try:
        after = Archive(trial)
        try:
            return compare(before, after, old_review, live_review)
        finally:
            after.file.close()
    finally:
        before.file.close()


def compare(before, after, old, new):
    for a, r in ((before, old), (after, new)):
        check(a.metadata['archive'] == r['archive'] and a.metadata['wheel'] == r['wheel']
              and a.doc('state')['image'] == r['image'] and a.doc('state')['phase'] == 'FINISHED',
              'REFERENCE_ARCHIVE')
    check(old['image'] == new['image'] and old['members'] == new['members'] == [0, 1]
          and not old['injection_tested'] and before.doc('state')['model'] == after.doc('state')['model']
          and new['both_and_persistent'] == 2, 'REFERENCE_IDENTITY')
    bank = {}
    site = old['site']
    for rank, status in zip(old['members'], before.doc('discovery-final')['status'], strict=True):
        report = status['tp_observation']
        check(rank == report['site']['rank'] and report['site']['path'] == site, 'REFERENCE_ROLE')
        for source, route in zip(report['rows'], old['steps'], strict=True):
            if route['branch'] == 'tp_bf16_sum':
                event = source['events'][1]
                check(source['step'] == route['step'] and event['kind'] == 'dist'
                      and event['enter'] and event['sum'], 'REFERENCE_RECEIPT')
                insert(bank, rank, site, event['value'])
    cycles = []
    for cycle in new['cycles']:
        check(cycle['sum']['site'] == site, 'REFERENCE_SITE')
        label = ('dcat' if cycle['program'] == 'dcat' else 'cfe') + '-' + cycle['public'].split('.')[-1]
        rows = after.doc(label + '-query-' + str(len(cycle['waves']) - 1))['ranks']
        matched, unmatched = [], []
        for rank, row in zip(new['members'], rows, strict=True):
            check(row['rank'] == rank, 'REFERENCE_RANK')
            events = row['value']['report']['receipts']
            check(len(events) == cycle['sum']['step_count'], 'REFERENCE_SIZE')
            for e in events:
                hit = verify_sample(bank, rank, site, e)
                if hit is None:
                    unmatched.append([rank, e['step']])
                else:
                    matched.append(hit)
        cycles.append(dict(program=cycle['program'], generation=cycle['generation'],
                           matched=matched, unmatched=unmatched, sampled=sum(x['samples'] for x in matched),
                           changed=sum(x['changed'] for x in matched)))
    return dict(schema=1, reviewer=sha256(Path(__file__).read_bytes()).hexdigest(), site=site,
                reference=before.metadata, trial=after.metadata, distinct_reference_inputs=len(bank),
                reference_kind='full SHA256 match, sampled words, recorded scale', cycles=cycles,
                independent_full_peak_proven=False, native_proven=False, qualification_granted=False)
