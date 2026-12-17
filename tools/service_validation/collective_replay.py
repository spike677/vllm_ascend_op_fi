"""Offline replay of the isolated native arithmetic builds. No runtime registration."""
from hashlib import sha256
import json
from pathlib import Path
import struct

import torch
import collective_abi as abi
from fault_injection.engines import collective_quant_error as int8
from fault_injection.b3 import collective_reference as ternary

SYMBOLS = {'libhccl.so': 'HcclAllReduce', 'libascendcl.so': 'aclrtSynchronizeStream'}


def require(ok, reason):
    if not ok:
        raise ValueError('ARITHMETIC_' + reason)


def words(x):
    return x.contiguous().view(torch.int16).to(torch.int32).bitwise_and(65535).tolist()


def vector(name):
    return torch.tensor(abi.CASES[name], dtype=torch.int32).to(torch.int16).view(torch.bfloat16)


def expected(family, name):
    x = vector(name)
    if family == 'blue':
        y, metrics = int8.quantize_dequantize(x)
        step = metrics['step']
    else:
        require(family == 'b3', 'FAMILY')
        y = ternary.reference(x, 'signed_zero')
        step = x.float().abs().amax().item()
    require(words(x) == abi.CASES[name] and y.dtype == torch.bfloat16, 'INPUT')
    return dict(output=words(y), step_f32=struct.pack('>f', step).hex(),
                changed_bits_count=sum(a != b for a, b in zip(words(y), words(x), strict=True)))


def compare(document, image):
    require(document['image'] == image and document['probe'] == abi.digest(abi.__file__)
            and all(document[k] is False for k in ('qualification_granted', 'devices_used',
                                                   'collective_invoked', 'control')), 'IDENTITY')
    require(set(document['libraries']) == set(SYMBOLS), 'LIBRARIES')
    for lib, symbol in SYMBOLS.items():
        record = document['libraries'][lib]
        require(record['requested'] == record['nearest'] == symbol and record['called'] is False
                and record['path'].startswith(document['cann'] + '/')
                and record['path'].endswith('/' + lib), 'PROVIDER')
    require(set(document['arithmetic']) == set(abi.SOURCES), 'FAMILIES')
    for family, (digest, divisor) in abi.SOURCES.items():
        record = document['arithmetic'][family]
        require((record['source'], record['divisor'], record['algorithm']) == (digest, divisor, family)
                and record['symbol'] == family + '_quant_bf16' and record['reject_nonfinite'] is True
                and record['transport_compiled'] is False
                and '-D' + family.upper() + '_QUANT_TEST_ONLY' in record['command'], 'SOURCE')
        require(record['samples'] == {k: expected(family, k) for k in abi.CASES}, 'BITS')
    return {name: record['elf'] for name, record in document['arithmetic'].items()}


def mapped(document, live):
    require(live['image'] == document['image'] and live['qualification_granted'] is False, 'IMAGE')
    libraries = {q['path']: q['sha256'] for q in document['libraries'].values()}
    libraries.update({p:h for p,h in document['torch_npu_files'].items() if p.endswith('/libtorch_npu.so')})
    require(len(libraries) == 3 and len(live['ranks']) > 1
            and len({w['rank'] for w in live['ranks']}) == len(live['ranks']), 'WORKERS')
    for path, digest in libraries.items():
        require(all(path in row['libraries'] for row in live['ranks']) and
                live['libraries'][path]['sha256'] == digest, 'MAP')
    return dict(workers=[w['rank'] for w in live['ranks']], libraries=libraries,
                wheel=live['wheel'], call_proven=False)


def counterexample():
    x = torch.stack([vector('rank0'), vector('rank1')])
    local = torch.stack([int8.quantize_dequantize(rank)[0] for rank in x])
    shared = int8.quantize_dequantize(x)[0]
    require(not torch.equal(local.sum(0), shared.sum(0)), 'GLOBAL_SCALE')
    return dict(local=words(local), shared=words(shared), per_rank_sum=words(local.sum(0)),
                shared_sum=words(shared.sum(0)), hardware=False)


def audit(folder, images, maps):
    refs = {mod.__name__: abi.digest(mod.__file__) for mod in (int8, ternary)}
    require(refs[int8.__name__] == abi.REFERENCE, 'REFERENCE')
    require(set(images) == {'q2','q3','v2','v3'} and len(set(images.values())) == 4, 'STACKS')
    stacks = {}
    for name, image in sorted(images.items()):
        src = folder / ('comm38-abi-' + name + '.json')
        data = json.loads(src.read_bytes())
        item = dict(image=image, receipt=abi.digest(src), arithmetic=compare(data,image),
                    samples=len(data['arithmetic'])*len(abi.CASES), mapped=None)
        if name in maps:
            live = folder / maps[name]
            item['mapped'] = dict(mapped(data,json.loads(live.read_bytes())),
                                  receipt=abi.digest(live), file=live.name)
        stacks[name] = item
    return dict(references=refs, stacks=stacks, scale_counterexample=counterexample(),
                collective_invoked=False, qualification_granted=False)


def main(folder, wheel):
    import sys
    from zipfile import ZipFile
    manifest = json.loads((folder / 'visual-paths39.json').read_bytes())
    images = {k:r['image'] for k,r in manifest.items()}
    windows = {'q2':'qvis42', 'v2':'vvis42'}
    result = audit(folder, images, {k:v+'-decode-mapped.json' for k,v in windows.items()})
    require(abi.digest(wheel) == json.loads((folder / 'build-dev42.json').read_bytes())['sha256'],
            'BUILD')
    with ZipFile(wheel) as z:
        for name, h in result['references'].items():
            require(sha256(z.read(name.replace('.', '/')+'.py')).hexdigest() == h, 'WHEEL_SOURCE')
    for name, tag in windows.items():
        receipt = json.loads((folder / (tag + '-review.json')).read_bytes())
        live = result['stacks'][name]['mapped']
        live.update(installed_source=receipt['installed']['sha256'], archive=receipt['archive'])
        require(live['wheel'] == abi.digest(wheel) == receipt['build']['sha256']
                and all(r['implementation'] == receipt['installed']['sha256']
                        for r in receipt['image_discovery']['workers'])
                and receipt['device']['image'] == images[name]
                and [r['rank'] for r in receipt['image_discovery']['workers']] == live['workers'],
                'WINDOW')
    result.update(reviewer=abi.digest(__file__), wheel=abi.digest(wheel),
                  scope='CPU bit patterns and ABI only. Worker maps do not identify the actual caller.')
    json.dump(result, sys.stdout, sort_keys=True, indent=2)
    print()


if __name__ == '__main__':
    import sys
    main(*map(Path, sys.argv[1:]))
