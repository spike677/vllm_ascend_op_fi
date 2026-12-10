"""Installed-byte identity and image-dependent tests only (owner 2026-12-10)."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import traceback
import unittest

TESTS = (
    'test_serving_routes.ServingRouteTests',
    'test_contract_survey_server.ServerTests.test_routes_with_real_fastapi_annotation_resolution',
    'test_contract_survey_server.ServerTests.test_prebuilt_vllm_middleware_stack_and_streaming_rejection',
    'test_catalogue_device_guards',
)


def main(root):
    root=Path(root).resolve();started=time.monotonic()
    manifest=json.loads((root/'source-manifest.json').read_bytes())
    report=dict(status='FAILED',scope='image-dependent-only',tests=0,failures=0,errors=0,skipped=0,
        no_devices=True,source_imports={},installed={},test_selection=list(TESTS),
        source_manifest_sha256=hashlib.sha256((root/'source-manifest.json').read_bytes()).hexdigest())
    try:
        for name,expected in manifest.items():
            if not name.endswith('.py') or not name.startswith(('fault_injection/','dcatpfi_tools/','src/')):
                continue
            module=name.removeprefix('src/').removesuffix('.py').replace('/','.')
            if module.endswith('.__init__'):module=module[:-9]
            loaded=importlib.import_module(module);path=Path(loaded.__file__).resolve()
            assert root not in path.parents and '/site-packages/' in path.as_posix(),('SOURCE_TREE_IMPORT',module,str(path))
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            assert actual==expected,('INSTALLED_SHA',module)
            report['installed'][module]=dict(path=str(path),sha256=actual)
        sys.path[:0]=[str(root/'source/experiments/v11_20261206'),str(root/'source/experiments/b3_full_20261205')]
        suite=unittest.defaultTestLoader.loadTestsFromNames(TESTS)
        assert suite.countTestCases()==17,('IMAGE_TEST_SET_CHANGED',suite.countTestCases())
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        report.update(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
            skip_reasons=[reason for _,reason in result.skipped])
        report['source_imports']={name:getattr(m,'__file__',None) for name,m in sys.modules.items()
            if name.startswith(('fault_injection.','dcatpfi_tools.','demoncat.')) and getattr(m,'__file__',None)
            and root in Path(m.__file__).resolve().parents}
        assert not report['source_imports'],'SOURCE_IMPORTS'
        assert result.wasSuccessful() and not result.skipped,'IMAGE_TESTS_NOT_COMPLETE'
        report['status']='PASSED'
    except BaseException as error:
        report.update(error=repr(error),traceback=traceback.format_exc())
    report['seconds']=time.monotonic()-started
    (root/'no-device.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='installed'}))
    raise SystemExit(report['status']!='PASSED')


if __name__=='__main__':main(sys.argv[1])
