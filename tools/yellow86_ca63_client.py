"""External .86 execution client; candidate/Worker files are never modified.

Prepare is offline. Run is a separate, explicitly approved Yellow operation.
Cross-stack comparisons are reported separately from exact local recovery.
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time
import urllib.request

SHA = '5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--candidate', type=pathlib.Path, required=True)
    parser.add_argument('--records', type=pathlib.Path, required=True)
    parser.add_argument('--evidence', type=pathlib.Path, required=True)
    parser.add_argument('--group', choices=('R1', 'R2'), required=True)
    parser.add_argument('--container', required=True)
    parser.add_argument('--port', type=int, default=19374)
    parser.add_argument('--approved-by-owner', action='store_true')
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    manifest = candidate / 'source-manifest.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == SHA
    for name, digest in json.loads(manifest.read_bytes()).items():
        assert hashlib.sha256((candidate / 'source' / name).read_bytes()).hexdigest() == digest, name
    # These are controller imports only. The service is launched separately
    # from installed wheels, without candidate source in its PYTHONPATH.
    sys.path[:0] = [str(candidate / 'source'), str(candidate / 'source/experiments/v11_20261206')]
    import contract_readonly_window as w
    import contract_b_module_window as m
    import contract_b_quant_cases as q
    import contract_b_parameter_cases as p
    from contract_foundation_window import zero
    from fault_injection.b3.entry_contract_catalog import REGISTRY
    from fault_injection.b3.vocabulary_contract import review as review_vocab
    names = tuple(m.NAMES) + tuple(q.NAMES) if args.group == 'R1' else tuple(p.NAMES)
    records = json.loads(args.records.read_bytes())
    assert set(records) == set(names)
    evidence = args.evidence.resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    w.ROOT, w.CANDIDATE, w.CONTAINER, w.PORT = evidence, candidate, args.container, args.port
    first = records[names[0]]['requests'][0]
    assert all(r['requests'][0] == first for r in records.values() if not r['batch'])
    selected = {r['public_name']: n for n, r in REGISTRY['recipes'].items() if r['public_name'] in names}
    profiles = {'text': dict(endpoint='completion', timeout_seconds=120,
                            request={k: v for k, v in first.items() if k != 'return_token_ids'})}
    if args.group == 'R1':
        batch = records['quant.batch_scale_crowding']['requests'][0]
        profiles['b8'] = dict(endpoint='completion', timeout_seconds=120,
                              request={k: v for k, v in batch.items() if k != 'return_token_ids'})
    validation = dict(schema='dcat.inject-validation.v1', profiles=profiles,
        recipes={selected[n]: 'b8' if records[n]['batch'] else 'text' for n in names})
    if args.action == 'prepare':
        assert not (evidence / 'state.json').exists(), 'EXISTING_RUN_NOT_OVERWRITTEN'
        digest = w.save('validation.json', validation)
        w.save('execution-input.json', dict(candidate='ca63', source_manifest_sha256=SHA,
            records_sha256=hashlib.sha256(args.records.read_bytes()).hexdigest(), names=names,
            group=args.group, validation_sha256=digest, qualification_granted=False))
        print(json.dumps(dict(status='PREPARED_NOT_STARTED', validation_sha256=digest)))
        return
    assert args.approved_by_owner, 'OWNER_APPROVAL_REQUIRED'
    assert json.loads((evidence / 'validation.json').read_bytes()) == validation
    assert not (evidence / 'state.json').exists(), 'RUN_ALREADY_EXISTS'
    w.STATE.update(status='STARTING', candidate='ca63', source_manifest_sha256=SHA,
                   completed=[], failed_items=[], fault_active=False, qualification_granted=False)
    w.START = time.monotonic()
    captures = set()

    def start(kind, phase):
        m.rpc(kind + '_contract_start', dict(phase=phase))
        captures.add(kind)

    def stop(kind, label):
        # Stop and save first, then review: a proof refusal cannot leave the
        # observer installed and cannot be mistaken for an active capture.
        rows = m.rpc(kind + '_contract_stop')
        captures.discard(kind)
        w.save(label + '-capture-summary.json', rows)
        for index in range(max(r['value']['page_count'] for r in rows)):
            w.save(label + '-capture-page-%05d.json' % index,
                   m.rpc(kind + '_contract_page', dict(index=index)))
        assert all(r['value']['review']['status'] == 'OBSERVED' for r in rows), 'CONSUMER_PROOF_REFUSED'

    def health():
        with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/health', timeout=10) as response:
            assert response.status == 200

    try:
        w.save('bootstrap.json', m.control('list'))
        q.generate(evidence / 'startup', 'warmup', first)
        foundation = m.control('foundation_check')
        w.save('foundation-check.json', foundation)
        assert foundation['binding_granted']
        for kind in (('module', 'quant') if args.group == 'R1' else ('module', 'quant', 'parameter')):
            start(kind, 'baseline')
            q.generate(evidence / 'startup', kind + '-baseline', first)
            stop(kind, kind + '-baseline')
            if kind == 'parameter':
                w.save('parameter-probe.json', m.control('parameter_contract_probe'))
            w.save(kind + '-bind.json', m.control(kind + '_contract_bind'))
        catalogue = m.cli(evidence, 'list')
        w.save('catalogue-after-binding.json', catalogue)
        allowed = set(m.NAMES) | set(q.NAMES) | (set(p.NAMES) if args.group == 'R2' else set())
        for rank in catalogue['ranks']:
            shared = rank['value']['shared_contracts']
            assert {n for n, v in shared['public_names'].items() if v['allowed']} == allowed
        ownership = None
        if args.group == 'R2':
            probe = json.loads((evidence / 'parameter-probe.json').read_bytes())
            ownership = review_vocab([r['value']['local_vocabulary'] for r in probe['ranks']], [0, 1], [10, 11, 12])
            w.save('vocabulary-proof.json', ownership)
        w.state('BOUND', open_names=len(allowed))
        for name in names:
            folder = evidence / 'items' / name.replace('.', '_')
            folder.mkdir(parents=True)
            record = records[name]
            kind = 'parameter' if args.group == 'R2' else 'module' if name in m.NAMES else 'quant'
            stages, snapshots = {}, None
            m.cli(folder, 'show', name)
            w.state('ITEM_RUNNING', item=name, phase='baseline')
            stages['baseline'] = [v for i, body in enumerate(record['requests'])
                                  for v in q.generate(folder / 'baseline', str(i), body)]
            first_error = None
            try:
                w.state('ITEM_RUNNING', item=name, phase='inject')
                enabled = m.cli(folder, 'inject', name)
                w.STATE['fault_active'] = True
                assert enabled['verification']['status'] == 'HIT_AND_CONSUMER_PROVEN'
                stages['fault'] = q.flatten_output(enabled['verification']['fault']['output'])
                if kind == 'parameter':
                    snapshots = m.rpc('parameter_snapshot_state')
                    w.save(str(folder.relative_to(evidence)) + '/physical-fault-snapshots.json', snapshots)
                start(kind, 'fault')
                stages['fault'] += q.generate(folder / 'fault', '1', record['requests'][1])
                stop(kind, name.replace('.', '_') + '-fault')
                for i, body in enumerate(record['requests'][2:], 2):
                    w.state('ITEM_RUNNING', item=name, phase='fault', case=i)
                    stages['fault'] += q.generate(folder / 'fault', str(i), body)
                status = m.cli(folder, 'query', name)
                for rank in status['ranks']:
                    value = rank['value']
                    assert rank['ok'] and not value['failure'] and value['targets']
                    for target in value['targets']:
                        assert target['consumed'] > 0 and target['failed'] == 0
                        if kind != 'parameter':
                            assert target['applied'] == target['consumed']
                        elif target['applied'] == 0:
                            assert name == 'lm_head.vocabulary_collapse'
                            assert ownership['by_rank'][str(rank['rank'])]['zero_write_proven']
                        else:
                            assert target['applied'] > 0
            except Exception as error:
                first_error = repr(error)
                w.save(str(folder.relative_to(evidence)) + '/first-failure.json', dict(reason=first_error))
            # Even an inject refusal is audited before any new request. Do not
            # infer "unmodified" from a nonzero CLI exit alone.
            for active in tuple(captures):
                w.save(name.replace('.', '_') + '-failure-stop.json', m.rpc(active + '_contract_stop'))
                captures.discard(active)
            ranks = m.rpc('status')
            assert not any(r['value'].get('recovery_required') for r in ranks), 'RECOVERY_REQUIRED'
            if w.STATE['fault_active']:
                cleaned = m.cli(folder, 'clean', name)
                if snapshots is not None:
                    p.recovery(snapshots, cleaned)
                w.STATE['fault_active'] = False
            zero(m.rpc('audit'))
            health()
            w.state('ITEM_RUNNING', item=name, phase='restored')
            stages['restored'] = [v for i, body in enumerate(record['requests'])
                                  for v in q.generate(folder / 'restored', str(i), body)]
            assert stages['restored'] == stages['baseline'], 'LOCAL_RESTORATION_NOT_BITWISE'
            audit = m.rpc('audit'); zero(audit)
            w.save(str(folder.relative_to(evidence)) + '/audit.json', audit)
            if not first_error and not any(a != b for a, b in zip(stages['baseline'], stages['fault'])):
                first_error = 'NO_EFFECT'
            result = dict(status='FAILED' if first_error else 'EXECUTED_PENDING_INDEPENDENT_REVIEW',
                          first_reason=first_error, local_exact_recovery=True, stages=stages,
                          c22_equal={s: v == record['stages'][s] for s, v in stages.items()},
                          qualification_granted=False, source_manifest_sha256=SHA)
            w.save(str(folder.relative_to(evidence)) + '/review.json', result)
            w.STATE['failed_items' if first_error else 'completed'].append(name)
            w.state('ITEM_FINISHED', item=name)
        audit = m.rpc('audit'); zero(audit); w.save('audit-final.json', audit)
        health(); w.state('EXECUTED_PENDING_INDEPENDENT_REVIEW', open_names=len(allowed))
    except BaseException as error:
        # Preserve the first cause. Standard recovery is attempted only for
        # this dedicated client's active operation; uncertainty never permits
        # continuation and no manual byte restore is used.
        w.save('window-first-failure.json', dict(reason=repr(error)))
        try:
            for active in tuple(captures):
                w.save('window-failure-' + active + '-stop.json', m.rpc(active + '_contract_stop'))
                captures.discard(active)
            if w.STATE['fault_active']:
                w.save('window-failure-clean.json', m.control('clean'))
            audit = m.rpc('audit'); zero(audit)
            w.save('window-failure-audit.json', audit)
        except Exception as cleanup_error:
            w.save('window-failure-cleanup-error.json', dict(reason=repr(cleanup_error)))
        w.state('STOPPED_REQUIRES_REVIEW', error=repr(error), recovery_required=True)
        raise
    finally:
        w.save('CLIENT-SHA256SUMS.json', {str(p.relative_to(evidence)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in evidence.rglob('*') if p.is_file() and p.name != 'CLIENT-SHA256SUMS.json'})


if __name__ == '__main__':
    main()
