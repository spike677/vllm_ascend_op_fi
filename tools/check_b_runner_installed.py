"""B CPU completion: installed wheel bytes, real runner source, ASGI tests."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import unittest


def main(candidate, protocol, output):
    root = Path(candidate).resolve()
    manifest = json.loads((root/'source-manifest.json').read_bytes())
    installed = {}
    for name, digest in manifest.items():
        if not name.endswith('.py') or not name.startswith(('fault_injection/', 'dcatpfi_tools/', 'src/')):
            continue
        module = name.removeprefix('src/').removesuffix('.py').replace('/', '.')
        if module.endswith('.__init__'):
            module = module[:-9]
        loaded = importlib.import_module(module)
        path = Path(loaded.__file__).resolve()
        assert root not in path.parents, ('SOURCE_IMPORT', module)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, ('INSTALLED_SHA', module)
        installed[module] = dict(path=str(path), sha256=digest)
    from fault_injection.b3.runner_source_contracts import verify_runner
    runner_module = 'vllm_ascend.worker.v2.model_runner' if protocol == 'prepared_batch' else 'vllm_ascend.worker.model_runner_v1'
    if protocol == 'stored_batch':
        # Follow the real Worker module's import order. Importing its runner
        # directly enters DeviceOperator before the ops package is initialized.
        importlib.import_module('vllm_ascend.worker.worker')
    cls = importlib.import_module(runner_module).NPUModelRunner
    # No __init__, model, device allocation or inference.
    proof = verify_runner(object.__new__(cls), protocol)
    sys.path[:0] = [str(root/'source/experiments/v11_20261206'), str(root/'source/experiments/b3_full_20261205')]
    names = ['test_contract_survey_server.ServerTests.test_routes_with_real_fastapi_annotation_resolution',
             'test_contract_survey_server.ServerTests.test_prebuilt_vllm_middleware_stack_and_streaming_rejection',
             'test_serving_routes.ServingRouteTests']
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    report = dict(status='PASSED' if result.wasSuccessful() and not result.skipped else 'FAILED',
                  tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                  skipped=len(result.skipped), seconds=time.monotonic()-started,
                  runner_source=proof, installed=installed, no_devices=True, model_loaded=False,
                  qualification_granted=False)
    Path(output).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('installed','runner_source')}))
    raise SystemExit(report['status'] != 'PASSED')


if __name__ == '__main__':
    main(*sys.argv[1:])
