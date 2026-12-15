"""Link a separately authored engineering decision to the exact audited run.

No keyword, row or mode predicts a mechanism. A new deployment, altered
contract or changed receipt must have a new review. Evidence is untrusted
until compared with the pinned source document including both rank reports.
"""
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path

from q4_preflight19 import O

ROOT = O / 'service20'
CATALOGUE = '77a250d8313c4d99bd2c3d45f08c0e3d80d7d3ece9cc299e8bfaf19d55803355'
CONTRACTS = '1429ee87c76a56430c2d1f2f1c7fcb2170eb8af3c3a2cc4bd6c2f4c1d7848d1a'
BASELINES = {
    'q4': ('r5-review.json', 'f68778051d60fa51375af8597619f586530e4ab9d5232544e9b18922d82e8dff'),
    'v41': ('v7-review.json', '9bfe4e5ebe1367db1e24f791c8a958397f113ec7149b43510b4f392f1d120f5f'),
}


def pinned(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('REVIEW_SOURCE_CHANGED ' + path.name)
    return json.loads(raw)


def decisions(path):
    result = {}
    with path.open(encoding='utf-8', newline='') as stream:
        reader = DictReader(stream, delimiter='\t')
        for record in reader:
            key = record['model'], record['public']
            if (key in result or None in record or not all(record.values())
                    or record['level'] not in {'原机理一致','部分机理一致','效果代理','证据不足'}
                    or not all(record.get(k) for k in ('basis','counterexample','followup'))):
                raise ValueError('INVALID_MANUAL_REVIEW')
            result[key] = record
    return result


def judgment(model, public, spec, test):
    unknown = dict(level='证据不足', effect='未核实', historical_reproduction=False,
                   basis='尚无相同制品、站点、配置和完整回执的独立机理审查')
    path = ROOT / 'projection-review.tsv'
    decision = decisions(path).get((model, public))
    if not decision or int(decision['row']) != spec['row']:
        return unknown
    filename, digest = BASELINES[model]
    matching = [r for r in test['evidence'] if r['file'] == filename and r['mode'] == 'dcat']
    if len(matching) != 1:
        return unknown
    pinned(ROOT.parent.parent/'fault-contracts-41.json', CONTRACTS)
    published = pinned(ROOT / 'catalogue.json', CATALOGUE)['public'][public]
    doc = pinned(ROOT / filename, digest)
    actual, = [v for v in doc['validated'] if v['public'] == public and v['mode'] == 'dcat']
    record = matching[0]
    expected = dict(file=filename, sha256=digest, profiles=doc['profiles'],
                    image=doc['device']['image'], model_identity=doc['model'], **actual)
    if (spec != published['semantic'] or record != expected or
            test['implementation'] != doc['build']['sha256'] or
            record['row'] != spec['row'] or record['semantic'] != spec['semantic_version'] or
            record['primitive'] != spec['mode'] or record['adapter'] != spec['adapter_version'] or
            record['consumer'] != spec['consumer'] or not record['site'] or
            not (record['passed'] and record['recovered'] and record['audit']) or
            sorted(r['rank'] for r in record['ranks']) != [0,1]):
        return unknown
    for rank in record['ranks']:
        if (not rank['idle_audit'] or not rank['metrics'] or len(rank['waves']) < 2 or
                any(not (w['matched'] and w['hits'] and w['consumed'] and not w['failed'])
                    for w in rank['waves']) or
                (rank['physical_writes'] and not rank['physical_recovery']) or
                any(not s['before_sha256'] or s['before_sha256'] != s['restored_sha256']
                    for s in rank['physical_recovery'])):
            return unknown
    return dict(level=decision['level'], basis=decision['basis'], counterexample=decision['counterexample'],
                followup=decision['followup'], site=record['site'], archive=doc['archive'],
                review_sha256=sha256(path.read_bytes()).hexdigest(), evidence=[filename],
                receipt_sha256=digest, historical_reproduction=False, complete_logits_comparison=False,
                effect='回答变化' if record['changed_text'] else
                       'token 变化' if record['changed_tokens'] else '内部偏差')
