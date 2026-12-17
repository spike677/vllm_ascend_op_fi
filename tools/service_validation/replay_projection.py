"""Verify a terminal projection from sealed worker receipts, never from output text."""
import hashlib
import json
from pathlib import Path
import tarfile

TERMINAL = 'language_model.model.layers.3.mlp.shared_experts.down_proj'
SECONDARY = TERMINAL.replace('layers.3.', 'layers.0.')


def require(ok, reason):
    if not ok:
        raise ValueError('PROJECTION_REPLAY_' + reason)


def rank_proof(r):
    require(all(r[k] is True for k in ('restored', 'bytes_verified', 'synchronized',
                                      'idle_audit', 'ok', 'local_cache_isolated')), 'RECOVERY')
    require(all(r[k] == 0 for k in ('bindings', 'hooks', 'pending_outputs', 'owners',
                                    'pending_streams', 'leases', 'active_readers')), 'RESIDUE')
    t = r['final']
    w = t['attempts']
    d = t['nonfinite']
    origins = d['origins']
    require(d['member'] == r['rank'] and d['members'] == [0, 1]
            and t['reader'] == 'torch._foreach_add' and not t['first_failure']
            and not t['missing'] and not t['rejected'] and not w['failed'] and not w['skips']
            and w['consumed'] == w['attempts'] == w['hits'] == t['steps'] == d['joined']
            == sum(x['steps'] for x in origins.values()) > 0
            and sum(x['rows'] for x in origins.values()) == d['changed']
            == d['received_rows'] == t['readers'], 'COUNTERS')
    for path, sample in origins.items():
        site, axis = path.rsplit('/', 1)
        a, b = sample['logical'], sample['selected']
        require(sample['reduction_input_verified'] is True and sample['add_feature_exact'] is True
                and sample['rows'] >= sample['steps'] > 0
                and len(a) == len(b) > 0 and sorted(set(a)) == a and sorted(set(b)) == b
                and all(x >= y >= 0 for x, y in zip(a, b))
                and a[-1]+1 == sample['scheduled'] and b[-1]+1 == sample['valid']
                and sample['shape'][0] >= sample['valid'] and sample['shape'][1] == 5120,
                'SPAN')
        require((axis == 'full' and site == TERMINAL and a == b) or
                (axis == 'compact' and site in (TERMINAL, SECONDARY) and b[-1] < a[-1]), 'ORIGIN')
    return dict(rank=r['rank'], generation=r['generation'], steps=w, origins=origins,
                trace=t['membership_sha256'])


def verify(archive, review, mode):
    require(review['guard_ended'] and review['release']['removed']
            and review['no_process_after'] == [2, 5] and review['release']['exit'] == 0, 'GUARD')
    with Path(archive).open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == review['archive'], 'SHA')
    paths = {'roles': ['output_inf-dcat', 'output_inf-cfe'], 'roles-measure': ['output_inf-dcat'],
             'roles-load': ['load-0']}[mode]
    routes = {}
    with tarfile.open(archive) as a:
        files = [x.name for x in a if x.isfile()]
        require(len(set(files)) == len(files), 'DUPLICATE')
        for name in paths:
            root = 'attempt-0/' + name + '/'
            def load(label):
                return json.load(a.extractfile('device/' + root + label + '.json'))
            start, stop, end = load('open'), load('close'), load('idle')
            key, stamp = start['active_key'], stop['evidence']['stamp']
            require(key['site'] == TERMINAL and key['name'] == 'b3.row23.nonfinite_projection'
                    and start['exit_code'] == stop['exit_code'] == end['exit_code'] == 0
                    and stop['recovery_proven'] and key['owner'] == stamp['owner']
                    and key['key'][2] == stamp['generation'] and not end['active_key']
                    and end['inflight'] == 0 and len(end['ranks']) == 2
                    and all(row['value']['report']['idle'] and not row['value']['report']['pins']
                            and row['value']['owner'] is None for row in end['ranks']), 'SESSION')
            rows = [rank_proof(r) for r in stop['ranks']]
            require(len(rows) == 2 and {r['rank'] for r in rows} == {0, 1}
                    and rows[0]['generation'] == rows[1]['generation'] == stamp['generation']
                    and rows[0]['trace'] == rows[1]['trace'] and rows[0]['origins'] == rows[1]['origins'],
                    'MEMBERSHIP')
            if mode == 'roles-load':
                require(any(k.endswith('/compact') for k in rows[0]['origins'])
                        and TERMINAL+'/full' in rows[0]['origins'], 'NO_LONG_CONTROL')
            routes[root] = rows
    return dict(archive=review['archive'], wheel=review['build']['sha256'], routes=routes, qualified=False)
