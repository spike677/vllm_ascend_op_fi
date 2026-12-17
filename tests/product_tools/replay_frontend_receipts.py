"""Review simulated transactions bound to a real multi-process CPU census.

Run a copied file in the isolated installation used by run_replica_frontends.
The engine operations below are synthetic. No service or device is contacted.
"""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_readonly_dp2 import ROOT, check, digest, installation
from dcatpfi_tools.service_replicas import merge_views
from replica_cycle import cycle
from test_replica_frontends import dual
from test_replica_encoder import visual_sample, check as check_visual
from test_replica_cycle import sample


def review(folder):
    result = installation()
    path = folder/'frontends.json'
    captured = json.loads(path.read_bytes())
    check(captured['wheel'] == result['wheel'], 'WHEEL')
    check(Path(sys.modules['dcatpfi_tools.service_transition_evidence'].__file__).resolve()
          .is_relative_to(ROOT/'installed'), 'WRONG_INSTALLATION')
    cases = []
    for case in captured['cases']:
        sources = {key:folder/key for key in case['snapshots']}
        check(len(sources) == 4 and all(p.resolve().is_relative_to(folder) and
              digest(p) == case['snapshots'][key] for key, p in sources.items()), 'RAW')
        startup, last = [[json.loads(p.read_bytes()) for p in sources.values() if p.name == name]
                         for name in ('discovery-startup.json', 'discovery-final.json')]
        observed = merge_views(startup)
        terminal = merge_views(last, startup=startup)
        check(observed['api_roster'] == terminal['api_roster'] and
              observed['run'] == case['run'] and observed['port'] == case['port']
              and observed['profile'] == case['profile'], 'SCOPE')
        tp = tuple(tuple(observed['tp'][i]) for i in (0, 1))
        check({i for cols in tp for i in cols} == set(observed['ep']), 'MEMBERSHIP')
        checked, refusals = [], {}
        for action, outcome in [('enable','applied'), ('enable','no_write'),
                                ('enable','rolled_back'), ('disable','applied')]:
            base = sample(tp, action, outcome)
            if not observed['prefix'] and outcome != 'no_write':
                for event in base[3][outcome]:
                    del event['prefix_reset']
            args = dual(base, outcome, startup=observed)
            result_check = cycle(*args, outcome=outcome)
            check(not result_check['resume_allowed'] and not result_check['qualification_granted']
                  and result_check['apis'] == 2, 'UNEXPECTED_RELEASE')
            checked.append([action, outcome])
            args[3]['reopen']['receipts'][1]['boot'] = 'retired'
            try:
                cycle(*args, outcome=outcome)
            except ValueError as err:
                check(str(err) == 'REOPEN_RECEIPT', str(err))
                refusals[action+'-'+outcome] = str(err)
            else:
                raise AssertionError('stale API accepted')
        # Reuse only the cache structure. Recreate the worker records in the
        # observed TP order to avoid treating local ranks as world ranks.
        visual = visual_sample(case['profile'], prefix=observed['prefix'])
        from dataclasses import replace
        data = visual[3]
        for stage in ('drained', 'applied'):
            for e in data[stage]:
                for w, rank in zip(e['workers'], reversed(tp[e['engine']]), strict=True):
                    w['rank'] = rank
        args = dual((replace(visual[0], ranks=tp[0]+tp[1]), *visual[1:]), startup=observed)
        reviewed = check_visual(case['profile'], args)
        check(reviewed['renderer_invalidations'] == [0,1] and
              not reviewed['device_execution_proven'], 'RENDERERS')
        args[3]['applied'][0]['mm_resets'] += 1
        try:
            check_visual(case['profile'], args)
        except ValueError as err:
            check(str(err) == 'GLOBAL_CACHE_CALLS', str(err))
            refusals['repeat_engine_reset'] = str(err)
        else:
            raise AssertionError('duplicate reset')
        cases.append(dict(profile=observed['profile'], port=observed['port'], run=observed['run'],
                          tp=tp, ep=observed['ep'], prefix=observed['prefix'],
                          async_scheduling=observed['async_scheduling'], workers=len(observed['boots']),
                          census_operation=observed['operation'], checks=checked,
                          synthetic_encoder_workers=reviewed['encoder_workers'], rejected=refusals))
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ['test_replica_cycle', 'test_replica_encoder', 'test_replica_frontends', 'test_service_replicas'])
    tests = unittest.TextTestRunner().run(suite)
    check(tests.wasSuccessful() and not tests.skipped, 'OFFLINE_TESTS')
    result.update(cases=cases, tests=tests.testsRun, census_sha256=digest(path),
                  devices_used=False, synthetic_transitions=True, controller_started=False,
                  qualification_granted=False, resume_allowed=False,
                  review_sources={p.name:digest(p) for p in ROOT.glob('*.py')})
    target = folder/'receipts.json'
    with target.open('xb') as output:
        output.write((json.dumps(result, sort_keys=True, indent=2)+'\n').encode())
    print(target.name, folder.name, digest(target))


if __name__ == '__main__':
    folder = (ROOT/sys.argv[1]).resolve()
    check(folder.parent==ROOT and folder.is_dir(), 'PATH')
    review(folder)
