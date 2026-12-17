"""Recheck one archived read-only run using its installed implementation."""
import json
from pathlib import Path
from zipfile import ZipFile

from dcatpfi_tools.service_install import installed_files
from fault_injection.b3.service_worker import RECIPES
from ep_observation_review import review
from ep_permutation import signed_review, permutation_diagnostic
from ep_return import return_review
from ep_schedule import schedule_review
from replica_archive import audit, check, digest, read


def verify_sources(staged, installed, observed):
    check(installed['version'] == observed['version'] and
          installed['sha256'] == observed['sha256'], 'EP_INSTALL_SCOPE')
    expected = {'dcatpfi_tools/service_ep_observer.py',
                'fault_injection/b3/service_dispatch_ops.py',
                'fault_injection/b3/service_worker.py',
                'dcatpfi_tools/service_replicas.py'}
    loaded = installed['loaded']
    check(expected <= loaded.keys() and all(staged.get(k) == v for k, v in loaded.items()),
          'EP_LOADED_PRODUCT')
    return {name:loaded[name] for name in sorted(expected)}


def replay(folder, expected):
    """expected supplies separately recorded input identities and guard digests."""
    report = audit(folder, expected['archive'], wheel=expected['wheel'], image=expected['image'],
                   model=expected['model'], names=RECIPES, guards=expected['guards'],
                   worker_timeout=expected['worker_timeout'])
    check(report['business_verified'] and report['inputs'] == expected['inputs'] and
          report['shutdown']['clean_shutdown_proven'], 'EP_REPLAY_SCOPE')
    files, _, _ = read(folder, expected['archive'])
    before = json.loads(files['check/precheck.json'])['software']
    build = json.loads(files['in/build.json'])
    with ZipFile(folder/'in'/build['wheel']) as wh:
        staged = {name:digest(wh.read(name)) for name in wh.namelist() if name.endswith('.py')}
    check_sources = verify_sources(staged, installed_files(), before)
    observed = review(files, report)
    groups = schedule_review(files, report)
    try:
        signed_review(files, report)
        strict_error = None
    except ValueError as error:
        if str(error) != 'COLD_EP_PROBS_CHANGE':
            raise
        strict_error = str(error)
    detail = permutation_diagnostic(files, report)
    rows = return_review(files, report)
    check(strict_error == detail['first_error'] == rows['original_whole_batch_error'],
          'EP_STRICT_DISAGREEMENT')
    results = dict(cold=report, ep=observed, schedule=groups, permutation=detail,
                   reader=rows)
    identity = installed_files()
    check(check_sources == verify_sources(staged, identity, before), 'EP_IMPL_CHANGED')
    return results, dict(installed=identity['sha256'], version=identity['version'],
                         archive=report['archive'], wheel=report['wheel'],
                         loaded=check_sources, loaded_count=len(identity['loaded']),
                         strict_error=strict_error, strict_passed=strict_error is None,
                         injected=False, control=False, qualification_granted=False)

def verify_replay(folder, spec, scope):
    """Verify a sealed run without modifying the archive or contacting the service."""
    from ep_order import order_review
    from ep_scope import manifest
    raw = scope.read_bytes()
    check(digest(raw)==spec['baseline'], 'EP_SCOPE_HASH')
    results, receipt = replay(folder,spec)
    files, _, _ = read(folder,spec['archive'])
    results['sites'] = manifest(files,results['cold'],json.loads(raw)['rows'])
    results['order'] = order_review(files,results['cold'])
    output = {k:digest((json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode())
              for k,v in results.items()}
    check(output==spec['results'], 'EP_RESULT_DIGESTS')
    check(receipt['installed']==spec['installed'], 'EP_INSTALL_DIGEST')
    return dict(receipt, reproduced=True, results=output)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,help='sealed directory with in/ and evidence.tar.gz')
    parser.add_argument('spec',type=Path,help='approved input identities and report digests')
    parser.add_argument('scope',type=Path,help='reviewed row-to-recipe map')
    args = parser.parse_args(argv)
    result = verify_replay(args.folder, json.loads(args.spec.read_bytes()), args.scope)
    print(json.dumps(result,sort_keys=True))
    # Reproducing a strict failure is still a failed strict test.
    return 0 if result['strict_passed'] else 4


if __name__ == '__main__':
    raise SystemExit(main())
