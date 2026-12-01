"""Verify local byte-preserving evidence and the experiment-only change scope."""
import hashlib,json,pathlib,subprocess
P=pathlib.Path(__file__).resolve().parent
rows=[]
for manifest in sorted((P/'evidence').glob('*/fetch-manifest.json')):
 data=json.loads(manifest.read_text(encoding='utf-8'))
 for name,identity in data.items():
  f=manifest.parent/name
  rows.append({'path':str(f.relative_to(P)).replace('\\','/'),'passed':f.is_file() and f.stat().st_size==identity['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==identity['sha256']})
expected={'native_backend.cpp':'895e635d4674dae95c03869bb9da4d66617519ea056f5e2b4c671bf7e3c9675c','backend_control.py':'5ce739c4272840f110044cfe898827fe403b5730273258e8ba0eda437685b38c'}
native={n:hashlib.sha256((P/'native_20261027'/n).read_bytes()).hexdigest()==h for n,h in expected.items()}
diff=subprocess.check_output(['git','diff','--name-only','6e2de1eb','--',str(P/'evidence')],text=True).splitlines()
old=[x for x in diff if any(('/'+n+'/') in x or ('/'+n+'-msprobe.') in x for n in ('a1','a2','a3','c1','c2'))]
all_diff=subprocess.check_output(['git','diff','--name-only','8c5b9b93'],text=True).splitlines()
outside=[x for x in all_diff if not x.startswith('experiments/historical_three_qwen38_20261130/')]
out={'passed':all(x['passed'] for x in rows) and all(native.values()) and not old and not outside,'files':len(rows),'failed':[x for x in rows if not x['passed']],'historical_native_byte_identity':native,'changed_old_raw_files':old,'changes_outside_experiment':outside,'verification_scope':'tracked worktree changes and fetched per-file SHA/size; does not claim a GitHub push'}
(P/'evidence/archive-integrity.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8',newline='\n');print(json.dumps(out,indent=2))
assert out['passed']
