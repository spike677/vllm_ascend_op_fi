"""Test only installed imports in a no-device container; model is not mounted."""
import hashlib,importlib,json,pathlib,sys,time,unittest


def main(root):
    root=pathlib.Path(root).resolve();manifest=json.loads((root/'source-manifest.json').read_bytes())
    installed={}
    for name,sha in manifest.items():
        if not name.endswith('.py') or not name.startswith(('fault_injection/','dcatpfi_tools/','src/')):continue
        module=name.removeprefix('src/').removesuffix('.py').replace('/','.')
        if module.endswith('.__init__'):module=module[:-9]
        loaded=importlib.import_module(module);path=pathlib.Path(loaded.__file__).resolve()
        if root in path.parents:raise RuntimeError('SOURCE_TREE_IMPORT:'+module)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise RuntimeError('INSTALLED_SHA:'+module)
        installed[module]=dict(path=str(path),sha256=sha)
    new=root/'source/experiments/v11_20261206';old=root/'source/experiments/b3_full_20261205'
    sys.path[:0]=[str(new),str(old)]
    suites=unittest.TestSuite([unittest.TestLoader().discover(str(new),'test_*.py'),unittest.TestLoader().discover(str(old),'test_*.py')])
    start=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(suites)
    source_imports={name:getattr(module,'__file__',None) for name,module in sys.modules.items()
                    if name.startswith(('fault_injection.','dcatpfi_tools.','demoncat.')) and
                    getattr(module,'__file__',None) and root in pathlib.Path(module.__file__).resolve().parents}
    if source_imports:raise RuntimeError('SOURCE_IMPORTS:'+str(source_imports))
    report=dict(status='PASSED' if result.wasSuccessful() else 'FAILED',tests=result.testsRun,errors=len(result.errors),failures=len(result.failures),
                skipped=len(result.skipped),skip_reasons=[reason for _,reason in result.skipped],
                seconds=time.monotonic()-start,installed=installed,source_imports=source_imports,no_devices=True,
                source_manifest_sha256=hashlib.sha256((root/'source-manifest.json').read_bytes()).hexdigest(),qualification_granted=False)
    (root/'no-device.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='installed'}))
    raise SystemExit(not result.wasSuccessful())


if __name__=='__main__':main(sys.argv[1])
