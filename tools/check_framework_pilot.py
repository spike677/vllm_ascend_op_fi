"""CPU regressions plus independent regeneration of the developer trial."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from build_framework_pilot import build, sha, read, write, ROOT


PATTERNS=('test_framework_analysis.py','test_profile_review.py','test_p3_static_registry.py',
          'test_p3_architecture_wiring.py','test_p3_version_support.py')


def check(graphs, product, output):
    output=Path(output)
    suite=unittest.TestSuite()
    for pattern in PATTERNS:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tools'),pattern=pattern))
    buffer=io.StringIO(); result=unittest.TextTestRunner(stream=buffer,verbosity=2).run(suite)
    log=output/'unit-tests.txt'; log.write_bytes(buffer.getvalue().encode())
    receipt=dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),passed=result.wasSuccessful(),log_sha256=sha(log),
        test_sources={name:sha(ROOT/'tools'/name) for name in PATTERNS})
    write(output/'cpu.json',receipt)
    if not result.wasSuccessful():
        print(buffer.getvalue());raise SystemExit('CPU_FAILED')
    manifest=read(output/'manifest.json')
    for path,expected in manifest.items():
        if sha(output/path)!=expected:raise ValueError('PILOT_MANIFEST:'+path)
    with tempfile.TemporaryDirectory(prefix='framework-pilot-',dir=ROOT/'.codex-tmp') as directory:
        with contextlib.redirect_stdout(io.StringIO()):build(graphs,product,directory)
        if read(Path(directory)/'manifest.json') != manifest:
            raise ValueError('PILOT_REGENERATION_CHANGED')
    with zipfile.ZipFile(output/'component-graphs.zip') as archive:
        if archive.testzip() is not None:raise ValueError('GRAPH_ARCHIVE_CRC')
        for name in archive.namelist():
            data=json.loads(archive.read(name))
            for path,expected in data.get('analyzer_source_sha256',{}).items():
                if sha(ROOT/'tools'/path)!=expected:raise ValueError('GRAPH_GENERATOR_CHANGED:'+path)
    report=dict(status='PASSED',generated_files_verified=len(manifest),deterministic_regeneration=True,
        cpu=receipt,graph_archive_sha256=sha(output/'component-graphs.zip'),
        scope='CPU and source artifacts only; no runtime qualification',qualification_granted=False)
    write(output/'verification.json',report);print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--graphs',required=True);p.add_argument('--product',required=True)
    p.add_argument('--output',required=True);a=p.parse_args();check(a.graphs,a.product,a.output)
