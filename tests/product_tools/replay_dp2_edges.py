"""Recheck pinned side observations and installed CPU references without a service.

Use with the reviewed wheel installed and the source checkouts available as
data. Input directories contain the original entry, prepare, route and ABI JSON.
No side script or archived executable is imported.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools/service_validation'), str(Path(__file__).resolve().parent)]
from collective_replay import compare, vector, words
from fault_injection.b3.service_moe_sources import SOURCES
from fault_injection.engines.collective_quant_error import quantize_dequantize
from replica_collective import MAX_ELEMENTS
from replica_native import archive_fanout
from replica_prepare import source_indices, review_prepare, selection_after_prepare
from replica_routes import check, overflow_reference
from test_replica_prepare import Q, V, case, observed


INPUTS = {
    'entry': '5d405f8333c3b747a0eff7e47b60ecdc245e48425cf46f6738a6946bcfec87a0',
    'prepare': 'ad2d43fb2ab48f4bd5f6665e65b3f414edc081d69e7f7b7942c074aae30a53f1',
    'route': '0cc96ba873151a6ee702678535447928941b53826ad4370b0bb06bf04a345e57',
    'native': 'a67e50a4c1e7a148da009fce417e74c4a3bbefccae1f61066b966258d77e1931',
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def slices(data, model, source):
    digest = sha(source / 'vllm_ascend/ops/fused_moe/prepare_finalize.py')
    check(digest == SOURCES[model]['vllm_ascend.ops.fused_moe.prepare_finalize'], 'SOURCE')
    groups = {}
    for row in data['rows']:
        w, sp = row['tp'], row['sp']
        branch = {'All2All': 'AllToAllV', 'MC2': 'MC2'}[row['backend']]
        # Extents are from the archived CPU fixture, never inferred for a live call.
        padded = (3 if sp else 4)*w if branch == 'MC2' else None
        ids = source_indices(branch, w, row['rank'], sp, row['n'], padded)
        check(row['out'] == [0 if i is None else row['first_label'] + i for i in ids], 'SPLIT')
        entry = groups.setdefault(branch + ('/SP' if sp else '/split'), dict(matched=0, same_failed=0))
        entry['matched'] += 1
        entry['same_failed'] += int(not row['same'])
    return dict(source=digest, methods=data['methods'], counts=groups, mask_extra=data['q_mask_extra'])


def synthetic():
    for tp, model in ((Q, 'q4'), (V, 'v41')):
        for branch in ('MC2', 'AllToAllV'):
            for sp in (False, True):
                proof = review_prepare(*case(tp, branch, sp))
                d = proof['domain']
                events, own, order, mapping = observed(proof)
                plan = selection_after_prepare(proof, events, mapping, 1)
                _, m = overflow_reference(d, plan, own, order, torch.ones(17, plan.plan.width))
                check(own[m['expert']] in d.tp[1], 'EMPTY_GROUP_OWNER')
                yield dict(model=model, branch=branch, sp=sp, groups=d.tp,
                           valid_by_rank=[sum(o is not None for o in proof['origins'][r])
                                          for r in d.tp[0] + d.tp[1]], valid_total=len(d.origins),
                           active_extras=sum(map(len, proof['active_nonbusiness'].values())),
                           expert=m['expert'], owner=own[m['expert']], assigned=m['assigned'],
                           deltas=m['effective_weight_deltas'], actual_consumption=False)


def communication(stack, abi_path):
    doc = json.loads(abi_path.read_bytes())
    elfs = compare(doc, stack['image'])
    check(all(doc[k] == stack['ABI'][k] for k in
              ('cann', 'torch_npu', 'torch_npu_files', 'libraries', 'headers')), 'ABI')
    for name, data in stack['arithmetic'].items():
        row = doc['arithmetic'][name]
        check(data == dict(source=row['source'], divisor=row['divisor'], cpu_elf=elfs[name],
                           sample_count=len(row['samples'])), 'TEST_ONLY')
    return dict(abi_sha256=sha(abi_path), providers=doc['libraries'], cpu_builds=stack['arithmetic'],
                worker_invocation_proven=False)


def boundaries(native):
    for row in native['boundaries']:
        w = row['width']
        fit = MAX_ELEMENTS//w
        check(row == dict(width=w, max_rows=fit, last_valid=w*fit, first_invalid=w*(fit+1),
                          at_8192=w*8192), 'ELEMENT_BOUNDARY')
    a, b = vector('rank0'), vector('rank1')
    def apply(x):
        return quantize_dequantize(x)[0]
    split = dict(whole=words(apply(torch.cat((a, b)))),
                 independent_chunks=words(torch.cat((apply(a), apply(b)))))
    check(split == native['split_counterexample'] and split['whole'] != split['independent_chunks'],
          'LOCAL_SCALE')
    return dict(physical_limits=native['boundaries'], counterexample=split)


def replay(args):
    inputs = {}
    for name, digest in INPUTS.items():
        p = (args.native if name == 'native' else args.dispatch) / (name + '.json')
        check(sha(p) == digest, 'SOURCE_' + name)
        inputs[name] = json.loads(p.read_bytes())
    historic = json.loads((args.reports/'build-dev49.json').read_bytes())['sha256']
    current = json.loads((args.reports/'build-dev50.json').read_bytes())['sha256']
    check(all(inputs[k]['wheel'] == historic for k in ('entry', 'route', 'prepare')), 'INPUT_WHEEL')
    check(sha(args.wheel) == current, 'VALIDATOR_WHEEL')
    stacks = {}
    for key in ('q2', 'q3', 'v2', 'v3'):
        model = 'q4' if key[0] == 'q' else 'v41'
        entry, prepare, choice, native = (inputs[k]['stacks'][key] for k in
                                          ('entry', 'prepare', 'route', 'native'))
        check(len({(s['image'], s['archive']) for s in (entry, prepare, choice, native)}) == 1,
              'STACK_IDENTITY')
        stacks[key] = dict(ingress=archive_fanout(model, entry),
                           prepare=slices(prepare, model, args.sources/key),
                           decisions=choice['choices'], communication=communication(
                               native, args.reports/('comm38-abi-' + key + '.json')))
    installed = {}
    import zipfile
    with zipfile.ZipFile(args.wheel) as archive:
        for name, module in list(sys.modules.items()):
            if name.split('.')[0] not in ('fault_injection', 'dcatpfi_tools'):
                continue
            if not getattr(module, '__file__', None):
                continue
            file = Path(module.__file__).resolve()
            rel = file.relative_to(args.installed.resolve()).as_posix()
            check(file.read_bytes() == archive.read(rel), 'INSTALLED_' + rel)
            installed[rel] = sha(file)
    check('fault_injection/engines/collective_quant_error.py' in installed, 'MISSING_REFERENCE')
    return dict(inputs=INPUTS, archive_wheel=historic, cpu_validation_wheel=current,
                installed=installed, stacks=stacks, synthetic=list(synthetic()),
                frontend={k: v for k, v in inputs['entry']['frontend'].items() if k != 'methods'},
                numerical=boundaries(inputs['native']), devices_used=False, control=False,
                actual_dispatch_proven=False, qualification_granted=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('native', 'dispatch', 'sources', 'reports', 'installed', 'wheel', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    data = replay(args)
    args.output.write_bytes((json.dumps(data, indent=2, sort_keys=True) + '\n').encode())
