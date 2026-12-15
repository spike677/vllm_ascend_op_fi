"""Compare reviewed sources and deployment receipts. This does not infer support."""
import argparse
from pathlib import Path

from q4_compare19 import REVIEWED_QSA, pack
from q4_preflight19 import check, read, sha, O
from service_trial21 import WHEEL

U = O / 'service20'
INDEX = U / 'source-index21.json'
QSA = 'vllm_ascend/models/qwen4_exp/qsa.py'


def changes(left, right):
    a, b = set(left), set(right)
    edited = {n: [left[n], right[n]] for n in sorted(a & b) if left[n] != right[n]}
    return dict(a2=len(a), a3=len(b), same=len(a & b)-len(edited),
                a2_only=sorted(a-b), a3_only=sorted(b-a), changed=edited)


def manifests(root, images):
    expected = {s['manifest']: key for key, s in images.items()}
    check(len(expected) == len(images) == 4, 'FOUR_IMAGE_IDENTITIES')
    result = {}
    for p in root.rglob('manifest.json'):
        if p.parent.name != 'capture':
            continue
        digest = sha(p.read_bytes())
        if digest not in expected:
            continue
        tag = expected[digest]
        files = read(p)['files']
        result[tag] = {n: f['sha256'] for n, f in files.items()}
        check(images[tag]['references'].items() <= result[tag].items(), 'STALE_REFERENCES')
    check(result.keys() == images.keys(), 'CAPTURE_MISSING')
    return result


def preflight(key, src):
    if key == 'v2':
        path = U / 'vad2-review.json'
        info = read(path)
        check(info['check']['image'] == src['image'] == info['device']['image']
              and info['build']['sha256'] == WHEEL and info['check']['result'] == 'FINISHED'
              and info['native_preflight']['plugin'] and not info['qualification_granted'],
              'V41_SAMPLE_SCOPE')
        return dict(receipt=path.name, sha256=sha(path.read_bytes()), check=info['check'],
                    scope='A2 sample TP2/EP2', archive=info['archive'], field=False)
    path = U / ('tp8-'+key+'-dev5.json')
    x = read(path)
    check(x['wheel'] == WHEEL and x['image'] == src['image'] and x['plugin']
          and not any(x[k] for k in ('devices_used', 'actual_field_parameters_verified',
                                      'qualified', 'trial', 'loaded_model'))
          and x['cfe'] == len(x['sites']) == 9
          and all(v['reason'] == 'SERVICE_READ_ONLY' for v in x['sites'].values()), 'TP8_SCOPE')
    return dict(receipt=path.name, sha256=sha(path.read_bytes()), profile=x['profile'],
                parsed=x['parsed'], versions=x['versions'], operators=x['operators'],
                scope='TP8 configuration only, no model or accelerator', field=False)


def report(root):
    images = read(INDEX)['images']
    files = manifests(root, images)
    receipts, refs, comparisons = {}, {}, {}
    for key, src in images.items():
        extra = src['additional']
        check(extra['device_use'] is False and not (src['references'].keys() & extra['references'].keys()),
              'SOURCE_OVERLAP_OR_DEVICE')
        refs[key] = src['references'] | extra['references']
        receipts[key] = dict(image=src['image'], manifest=src['manifest'], extra=extra['inventory_sha256'],
                             review=preflight(key, src))
    for model, a, b in [('q4', 'q2', 'q3'), ('v41', 'v2', 'v3')]:
        comparisons[model] = dict(inventory=changes(files[a], files[b]), reviewed=changes(refs[a], refs[b]))
    check(tuple(refs[k][QSA] for k in ('q2', 'q3')) == REVIEWED_QSA, 'UNREVIEWED_QSA')
    first, second = (receipts[k]['review'] for k in ('q2', 'q3'))
    check(first['parsed'] == second['parsed'] and first['operators'] == second['operators'],
          'Q4_CONFIG_OR_SCHEMA_CHANGE')
    native = O/'review19/image-diff.json'
    abi = O/'abi-v41.json'
    libs = read(native)['dynamic_libraries']
    digest = {k: {env: v[env] and v[env]['sha256'] for env in ('a2', 'a3')} for k, v in libs.items()}
    return dict(wheel=WHEEL, index=sha(INDEX.read_bytes()), images=receipts, comparisons=comparisons,
                q4_native_source=sha(native.read_bytes()), q4_library_hashes=digest,
                v41_native_source=sha(abi.read_bytes()), v41_symbol_only=read(abi)['hccl']['nm_only'],
                a3_executed=False, field_verified=False, qualification_granted=False)


def checked():
    x = read(U/'dispatch22.json')
    check(x['wheel'] == WHEEL and x['index'] == sha(INDEX.read_bytes())
          and not any(x[k] for k in ('a3_executed','field_verified','qualification_granted')), 'STALE_SCOPE')
    images = read(INDEX)['images']
    check(images.keys() == x['images'].keys(), 'IMAGE_SET')
    for key, meta in images.items():
        d = x['images'][key]
        check(d['image'] == meta['image'] and d['manifest'] == meta['manifest']
              and d['review'] == preflight(key, meta), 'STALE_RECEIPT')
    check(x['q4_native_source'] == sha((O/'review19/image-diff.json').read_bytes())
          and x['v41_native_source'] == sha((O/'abi-v41.json').read_bytes()), 'STALE_NATIVE')
    return x


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('archive', type=Path)
    obj = report(cli.parse_args().archive)
    (U/'dispatch22.json').write_bytes(pack(obj))
    for m, sections in checked()['comparisons'].items():
        for name, v in sections.items():
            print(m, name, v['same'], len(v['a2_only']), len(v['a3_only']), list(v['changed'])[:6])
