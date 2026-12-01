"""Legacy-four-file overlay in an isolated CPU image; never edits the worktree runtime."""
import base64,io,json,subprocess,hashlib,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
files={}
for folder in ('src','fault_injection','tools','tests/worker_extension','experiments/worker_core_v11_20261118','experiments/row31_delivery_20261201'):
    for p in (REPO/folder).rglob('*'):
        if p.is_file() and p.suffix in ('.py','.json') and '__pycache__' not in p.parts and 'evidence' not in p.parts:
            files[p.relative_to(REPO).as_posix()]=p.read_bytes()
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as t:
    for n,b in files.items():
        i=tarfile.TarInfo(n);i.size=len(b);t.addfile(i,io.BytesIO(b))
modules=['test_delivery', 'test_quant_rows_review.RankReview', 'test_quant_rows31_34.Arithmetic.test_scales_substitute_without_parameter_writes', 'test_quant_rows31_34.Arithmetic.test_scale_missing_or_wrong_donor', 'test_quant_rows31_34.Arithmetic.test_requant_mse_saturation_and_off_bytes', 'test_quant_rows31_34.Arithmetic.test_requant_unknown_or_invalid_scale', 'test_quant_rows31_34.Arithmetic.test_zero_scale_refuses', 'test_quant_rows31_34.Boundaries.test_full_region_consumer_and_exact_restore', 'test_quant_rows31_34.Boundaries.test_partial_region_read_is_not_complete_consumption', 'test_quant_rows31_34.Boundaries.test_inplace_consumer_rejected_before_write', 'test_quant_rows31_34.ReceiptBudget']
code='''import base64,pathlib,sys,unittest,tarfile,io,json
root=pathlib.Path('/tmp/row31-delivery');root.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as t:t.extractall(root)
for name in ['', 'src','tests/worker_extension','experiments/worker_core_v11_20261118','experiments/row31_delivery_20261201']:sys.path.insert(0,str(root/name))
r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(MODULES))
print('CPU_RESULT='+json.dumps(dict(tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),skipped=len(r.skipped))))
raise SystemExit(not r.wasSuccessful())
'''.replace('PAYLOAD',repr(base64.b64encode(buf.getvalue()).decode())).replace('MODULES',repr(modules))
args=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','3g','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-']
remote='import base64,subprocess\nraise SystemExit(subprocess.run('+repr(args)+',input=base64.b64decode('+repr(base64.b64encode(code.encode()).decode())+')).returncode)'
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
(HERE/'cpu.json').write_bytes((json.dumps(dict(exit_code=r.returncode,modules=modules,output=r.stdout+r.stderr,scope='row31-only CPU imports math consumers review',files={p:hashlib.sha256(b).hexdigest() for p,b in files.items()}),indent=2)+'\n').encode())
print(r.stdout+r.stderr);raise SystemExit(r.returncode)
