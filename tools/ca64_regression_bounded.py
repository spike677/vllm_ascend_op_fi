import pathlib,subprocess,json,datetime,hashlib,sys,urllib.request
p=pathlib.Path(__file__).resolve().parent.parent;o=pathlib.Path(__file__).parent;group,window=sys.argv[1:];r=p/window;container='dcat-contract-'+window
cmd=['python3',str(o/'run_ca64_regression_window.py'),str(p/'ca64'),group,window]
try:
 code=subprocess.run(cmd,timeout=7080).returncode
except subprocess.TimeoutExpired:
 code=124
 try:
  req=urllib.request.Request('http://127.0.0.1:18974/b3/control',data=json.dumps(dict(action='clean',payload={})).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=30) as response:data=response.read()
  (r/'deadline-clean.json').write_bytes(data)
 except Exception as error:(r/'deadline-clean-error.json').write_text(json.dumps(dict(error=repr(error))))
finally:
 subprocess.run(['docker','stop','--time','30',container],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=45)
 if r.exists():
  if code==124:
   state=json.loads((r/'state.json').read_text());state.update(status='DEADLINE_STOP',recovery_required=True,window_closed=True);(r/'state.json').write_text(json.dumps(state))
  (r/'external-controller.py').write_bytes((o/'run_ca64_regression_window.py').read_bytes());(r/'bounded-controller.py').write_bytes(pathlib.Path(__file__).read_bytes())
  (r/'bounded-result.json').write_text(json.dumps(dict(exit_code=code,finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat())))
  (r/'SHA256SUMS.json').write_text(json.dumps({str(f.relative_to(r)):hashlib.sha256(f.read_bytes()).hexdigest() for f in r.rglob('*') if f.is_file() and f.name!='SHA256SUMS.json'},sort_keys=True))
