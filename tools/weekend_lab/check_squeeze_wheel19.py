"""Offline rebuild and import check for the D032 source tree, never a release step."""
import hashlib
import importlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

TESTS = ('test_quant_squeeze19', 'test_squeeze_join19', 'test_squeeze_v1_rows19',
         'test_squeeze_v1_19', 'test_squeeze_v2_19')
PACKAGES = ('dcatpfi_tools', 'fault_injection', 'setup.py',
            'src/demoncat/runtime/vllm_ascend/worker_extension/qwen38')
NAMES = ('catalogue', 'primitives', 'quant', 'readonly_v2_rows', 'quant_squeeze',
         'quant_squeeze_v1_rows', 'quant_squeeze_join', 'quant_squeeze_evidence',
         'quant_squeeze_v2', 'quant_squeeze_v1')


def check(condition, why):
    if not condition:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def installed(root):
    # Run as a separate isolated interpreter with only the staged package and tests first.
    check(sys.flags.isolated and sys.flags.dont_write_bytecode, 'ISOLATION')
    dest = root/'installed'
    sys.path[:0] = [str(dest), str(root/'tests')]
    # An isolated Windows interpreter may not find the C++ runtime used
    # by the installed CPU Torch. Select the dependency directory explicitly.
    dll = os.environ.get('DCAT_TORCH_DLL_DIR')
    if sys.platform == 'win32' and dll:
        with os.add_dll_directory(dll):
            import torch
    else:
        import torch
    loaded = {}
    for module in ['fault_injection.b3.'+n for n in NAMES]+['dcatpfi_tools.product']:
        path = Path(importlib.import_module(module).__file__).resolve()
        key = path.relative_to(dest).as_posix()
        loaded[key] = sha(path.read_bytes())
    from fault_injection.b3.catalogue import LIBRARY
    from fault_injection.b3.quant_squeeze_v1 import SqueezeV1
    from fault_injection.b3.quant_squeeze_v2 import SqueezeV2
    check(SqueezeV1._paired.__module__.endswith('quant_squeeze_v1') and SqueezeV1.qmm is SqueezeV2.qmm,
          'SPLIT_CONSUMER')
    routes = {k:v['handler'] for k,v in LIBRARY.items() if v['row']==10}
    check(routes == {'b3.row10.batch_scale_crowding':'batch', 'b3.row10.scale_overestimate':'scale_over'},
          'FORMAL_ROUTES_CHANGED')
    check(importlib.util.find_spec('dcatpfi_trial19') is None, 'TRIAL_ENTRY_PRESENT')
    suite = unittest.defaultTestLoader.loadTestsFromNames(TESTS)
    result = unittest.TextTestRunner().run(suite)
    check(result.wasSuccessful() and not result.skipped and result.testsRun>=33, 'TESTS')
    for key,module in tuple(sys.modules.items()):
        if key.split('.')[0] in PACKAGES and getattr(module,'__file__',None):
            Path(module.__file__).resolve().relative_to(dest)
    report = dict(loaded=loaded, formal_handlers=routes, version=importlib.metadata.version('demoncatpfi'),
                  torch=torch.__version__, tests=result.testsRun, trial_driver_installed=False,
                  new_variants_formally_enabled=False, devices_used=False, qualification_granted=False)
    (root/'checked.json').write_text(json.dumps(report), encoding='utf-8')


def run(args,cwd):
    process = subprocess.run(args, cwd=cwd, capture_output=True,
                             env=dict(os.environ, SOURCE_DATE_EPOCH='1704067200',PYTHONHASHSEED='0',
                                      PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_INDEX='1'))
    if process.returncode:
        raise RuntimeError((process.stdout+process.stderr).decode(errors='replace')[-1800:])
    return process.stdout


def review(commit, output):
    repo=Path(__file__).resolve().parents[2]
    git=['git','--work-tree=.','-c','core.bare=false']
    ref=run(git+['rev-parse','--verify','--end-of-options',commit+'^{commit}'],repo).decode().strip()
    check(len(ref)==40,'FULL_COMMIT')
    testfiles=['tools/weekend_lab/'+s+'.py' for s in TESTS]
    tar=run(git+['archive','--format=tar',ref,'pyproject.toml',*PACKAGES,*testfiles],repo)
    work=repo/'.codex-tmp'
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as wd:
        root=Path(wd).resolve()
        wheels=[]
        py=[sys.executable,'-I','-B']
        for label in ('first','second'):
            tree=root/label
            with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
                check(all(p.isfile() or p.isdir() for p in archive),'REGULAR_FILES')
                archive.extractall(tree, filter='data')
            run(py+['-m','pip','wheel','--no-deps','--no-build-isolation','--no-index',
                    '--no-cache-dir','--wheel-dir',str(tree/'dist'),'.'],tree)
            target,=(tree/'dist').glob('*.whl')
            wheels.append(target)
        check(wheels[0].read_bytes()==wheels[1].read_bytes(),'REBUILD')
        run(py+['-m','pip','install','--no-index','--no-deps','--no-compile',
                '--target',str(root/'installed'),str(wheels[0])],root)
        (root/'tests').mkdir()
        for name in testfiles:
            (root/'tests'/Path(name).name).write_bytes((tree/name).read_bytes())
        run(py+[str(Path(__file__).resolve()),'--installed',str(root)],root)
        report=json.loads((root/'checked.json').read_bytes())
        with zipfile.ZipFile(wheels[0]) as z:
            names=z.namelist()
            check(len(names)==len(set(names)) and 'dcatpfi_trial19.py' not in names,'CONTENTS')
            for path,h in report['loaded'].items():
                check(sha((tree/path).read_bytes())==sha(z.read(path))==h,'MODULE_DRIFT_'+path)
        report.update(commit=ref, source_archive_sha256=sha(tar), wheel=wheels[0].name,
                      checker_sha256=sha(Path(__file__).read_bytes()),
                      wheel_sha256=sha(wheels[0].read_bytes()), clean_builds=2,
                      python=sys.version.split()[0], pip=importlib.metadata.version('pip'),
                      setuptools=importlib.metadata.version('setuptools'))
        data=(json.dumps(report,sort_keys=True,indent=2)+'\n').encode()
        check(not output.exists() or output.read_bytes()==data,'REPORT_EXISTS')
        output.write_bytes(data)
        print(ref,report['tests'],report['wheel_sha256'])


if __name__=='__main__':
    if sys.argv[1]=='--installed':
        installed(Path(sys.argv[2]))
    else:
        review(sys.argv[1],Path(sys.argv[2]))
