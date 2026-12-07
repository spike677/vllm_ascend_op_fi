"""Run new adapter tests alongside the unchanged B.3 regression suite."""
import hashlib,json,os,pathlib,sys,time,unittest
ROOT=pathlib.Path(__file__).resolve().parents[2]
HERE=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'experiments/b3_full_20261205'),str(HERE)]
if os.name=='nt':
    p=pathlib.Path(r'C:\Users\admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\jxrlib\jxrlib\bin')
    dll_handle=os.add_dll_directory(str(p)) if p.exists() else None
started=time.monotonic()
suite=unittest.TestSuite()
suite.addTests(unittest.TestLoader().discover(str(HERE),pattern='test_*.py'))
suite.addTests(unittest.TestLoader().discover(str(ROOT/'experiments/b3_full_20261205'),pattern='test_*.py'))
result=unittest.TextTestRunner(verbosity=2).run(suite)
files={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
       for folder in (ROOT/'fault_injection/b3',HERE) for p in sorted(folder.glob('*.py'))}
receipt=dict(status='PASSED' if result.wasSuccessful() else 'FAILED',tests=result.testsRun,
             failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
             skip_reasons=[reason for _,reason in result.skipped],seconds=time.monotonic()-started,
             files=files,npu_verified=False,qualification_granted=False)
if len(sys.argv)>1:pathlib.Path(sys.argv[1]).write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))
raise SystemExit(not result.wasSuccessful())
