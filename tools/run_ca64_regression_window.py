"""External controller only: reuse sealed ca64 cases; never edit/install new code.

R1 combines module and quant cases in one process. Failure handling preserves
the first error and continues only after standard clean, zero audit and a full
fresh restored comparison. A failed clean or unknown rank state stops the window.
"""
import argparse
import hashlib
import importlib
import json
import pathlib
import sys
import urllib.request

SHA = 'c09c40d50962cf0a627edba21f6a967eea2615a7dcf4ab551c523763b74b6b68'
GROUPS = {
    'R1': 'contract_b_quant_window', 'R2': 'contract_b_parameter_window',
    'logits': 'contract_b_logits_window', 'vision': 'contract_b_vision_window',
    'rope': 'contract_b_rope_window', 'sampling': 'contract_b_sampling_window',
    'collective': 'contract_b_collective_window', 'attention': 'contract_c_attention_window',
    'kv': 'contract_c_kv_window', 'pre_rope': 'contract_c_pre_rope_window',
    'native_hccl': 'contract_c_native_collective_window',
    'native26': 'contract_c_native_row26_window', 'native20': 'contract_c_native_input_window',
    'native41': 'contract_c_native_tail_window',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('candidate', type=pathlib.Path)
    parser.add_argument('group', choices=GROUPS)
    parser.add_argument('window')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    root = args.candidate.resolve()
    assert root.name == 'ca64'
    manifest = root / 'source-manifest.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == SHA
    for name, digest in json.loads(manifest.read_bytes()).items():
        assert hashlib.sha256((root / 'source' / name).read_bytes()).hexdigest() == digest, name
    preflight = json.loads((root.parent / 'ca64-regression-preflight/no-device.json').read_bytes())
    assert preflight['status'] == 'PASSED' and preflight['tests'] == 668 and preflight['skipped'] == 0
    assert preflight['source_manifest_sha256'] == SHA
    sys.path[:0] = [str(root / 'source/experiments/v11_20261206'), str(root / 'source')]
    module = importlib.import_module(GROUPS[args.group])
    m = importlib.import_module('contract_b_module_window')
    q = importlib.import_module('contract_b_quant_cases')
    w = importlib.import_module('contract_readonly_window')
    zero = importlib.import_module('contract_foundation_window').zero
    raw_rpc, raw_state = m.rpc, w.state
    active_captures = set()

    def rpc(action, payload=None, timeout=180):
        value = raw_rpc(action, payload, timeout)
        if action.endswith('_contract_start'):
            active_captures.add(action.removesuffix('_start'))
        elif action.endswith('_contract_stop'):
            active_captures.discard(action.removesuffix('_stop'))
        return value

    # Replace only RPC references in the controller modules, never Worker code.
    for loaded in list(sys.modules.values()):
        if getattr(loaded, '__name__', '').startswith('contract_') and getattr(loaded, 'rpc', None) is raw_rpc:
            loaded.rpc = rpc

    def state(status, **details):
        if status == 'PASSED' and w.STATE.get('failed_items'):
            status = 'COMPLETED_WITH_ITEM_FAILURES'
        return raw_state(status, **details)

    w.state = state
    w.STATE.update(regression_group=args.group, fixed_candidate='ca64', failed_items=[],
                   controller_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest())
    original_checks = module.checks
    if args.group == 'R1':
        names = tuple(m.NAMES) + tuple(q.NAMES)
        a19 = (set(m.NAMES) - {'activation.precision'}) | q.A19
        module.NAMES = names
        module.originals = lambda: q.originals(names, a19)
        original_checks = lambda name, record: (m.checks if name in m.NAMES else q.checks)(name, record)

    if args.plan_only:
        print(json.dumps(dict(group=args.group, names=list(module.NAMES), source_manifest_sha256=SHA,
                              candidate_files=len(json.loads(manifest.read_bytes())), code_changed=False)))
        return

    def checks(name, record):
        before = len(w.STATE.get('failed_items', []))
        try:
            result = original_checks(name, record)
            if result is False or len(w.STATE.get('failed_items', [])) != before:
                raise RuntimeError('ITEM_COMPARISON_FAILED_RECOVERED:' + name)
            return result
        except Exception as first:
            folder = w.ROOT / 'items' / name.replace('.', '_')
            folder.mkdir(parents=True, exist_ok=True)
            failure = dict(name=name, reason=type(first).__name__ + ':' + str(first),
                           phase=w.STATE.get('phase'), candidate=SHA, continued=False)
            w.save(str(folder.relative_to(w.ROOT)) + '/first-failure.json', failure)
            try:
                clean = folder / 'clean.json'
                if clean.exists():
                    packet = m.load(clean)
                    assert packet['returncode'] == packet['response']['exit_code'] == 0, 'STANDARD_CLEAN_FAILED'
                # Stop only captures successfully started by this controller.
                for capture in sorted(active_captures.copy()):
                    w.save(name.replace('.', '_') + '-failure-' + capture + '.json', rpc(capture + '_stop'))
                audit = rpc('audit')
                w.save(str(folder.relative_to(w.ROOT)) + '/failure-audit-before.json', audit)
                values = [row['value'].get('audit', row['value']) for row in audit]
                assert not any(v['recovery_required'] for v in values), 'RECOVERY_REQUIRED'
                owners = {v['owner'] for v in values}
                assert len(owners) == 1, 'RANK_OWNER_STATE_UNKNOWN'
                if owners != {None}:
                    w.save(str(folder.relative_to(w.ROOT)) + '/failure-standard-clean.json', m.control('clean'))
                audit = rpc('audit'); zero(audit)
                w.save(str(folder.relative_to(w.ROOT)) + '/failure-audit-after.json', audit)
                w.STATE['fault_active'] = False
                with urllib.request.urlopen('http://127.0.0.1:%s/health' % w.PORT, timeout=15) as response:
                    assert response.status == 200
                # Full c22 recovery check before any next item; same prompts/order.
                restored = []
                for i, body in enumerate(record['requests']):
                    value = module.generate(folder / 'failure-restored', str(i), body)
                    restored.extend(value if isinstance(value, list) else [value])
                assert restored == record['stages']['restored'], 'FAILURE_RECOVERY_LOGITS_DIFFER'
                audit = rpc('audit'); zero(audit)
                w.save(str(folder.relative_to(w.ROOT)) + '/failure-audit-final.json', audit)
                failure.update(continued=True, recovery_proven=True)
                if name not in w.STATE['failed_items']:
                    w.STATE['failed_items'].append(name)
                w.save(str(folder.relative_to(w.ROOT)) + '/first-failure.json', failure)
                state('ITEM_FAILED_RECOVERED', item=name, fault_active=False)
            except Exception as cleanup:
                failure.update(recovery_required=True, cleanup_error=repr(cleanup))
                w.save(str(folder.relative_to(w.ROOT)) + '/first-failure.json', failure)
                state('RECOVERY_REQUIRED', recovery_required=True, first_error=failure['reason'])
                raise RuntimeError('SHARED_RECOVERY_STOP:' + repr(failure)) from first

    module.checks = checks
    module.main('ca64', args.window)


if __name__ == '__main__':
    main()
