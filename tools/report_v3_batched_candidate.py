"""Gate V3 launch on installed source/signature results; dynamic proof remains unknown."""
import ast,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools.report_runtime_guard_audit import required
from fault_injection.b3.recipes import RECIPES
from fault_injection.b3.entry_contract_catalog import REGISTRY

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def names(file):
 tree=ast.parse((ROOT/'experiments/v11_20261206'/file).read_bytes())
 return ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='NAMES' for t in n.targets)))

def main(revision):
 candidate=ROOT/'.codex-tmp/contracts-candidates'/revision
 manifest=json.loads((candidate/'source-manifest.json').read_bytes())
 for name,digest in manifest.items():assert sha(ROOT/name)==digest,('CANDIDATE_CHANGED',name)
 r1=set(names('contract_b_module_window.py')+names('contract_b_quant_cases.py'));assert len(r1)==21
 output={}
 for profile in ('026','qwen4'):
  folder=candidate/('guard-audit-'+profile)
  for name,digest in json.loads((folder/'SHA256SUMS.json').read_bytes()).items():assert sha(folder/name)==digest
  check=json.loads((folder/'check.json').read_bytes())
  assert check['status']=='SOURCE_CHECKS_COMPLETE' and check['tests']['failures']==check['tests']['errors']==check['tests']['skipped']==0
  assert check['source_manifest_sha256']==sha(candidate/'source-manifest.json')
  keys={r['key']:r['observation']['admissible'] for r in check['source_checks']}
  keys['legacy.lm_head']=all(r['admissible'] for r in check['legacy_lm_head'])
  rows=[]
  for public in sorted({v['public_name'] for v in REGISTRY['recipes'].values()}):
   internal=[n for n,v in REGISTRY['recipes'].items() if v['public_name']==public]
   required_keys=sorted({k for n in internal for k in required(RECIPES[n])})
   blockers=[k for k in required_keys if not keys[k]]
   if any(k.startswith('gdn.') for k in required_keys) and not check['gdn_signature']['admissible']:blockers+=['gdn.signature']
   if not check['tp_dependency']['admissible']:blockers+=['tp.ubatching_dependency']
   rows.append(dict(public_name=public,internal_names=internal,R1=public in r1,source_signature_blockers=blockers,
     state='unavailable' if blockers else 'unknown',allowed=False,foundation_reason='FOUNDATION_UNPROVEN',
     pending='Live target, per-call paths, all-rank bindings, actual consumption and exact recovery'))
  chosen=[r for r in rows if r['R1']];assert len(chosen)==21
  blocked=[r['public_name'] for r in chosen if r['source_signature_blockers']]
  output[profile]=dict(rows=rows,R1_source_signature_clear=21-len(blocked),R1_blocked=blocked,
    source_check_receipt_sha256=sha(folder/'SHA256SUMS.json'),tests=check['tests'],catalogue_exception_isolation_cpu_tested=True,
    actual_runtime_catalogue=False,live_injection_allowed=False)
 assert not output['qwen4']['R1_blocked'],output['qwen4']['R1_blocked']
 report=dict(candidate=revision,source_manifest_sha256=sha(candidate/'source-manifest.json'),profiles=output,
   device_launch_gate='PASSED',scope='Source/signature/known catalogue-exception gate only; never runtime binding or injection proof',qualification_granted=False)
 path=candidate/'v3-offline-gate.json';path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps(dict(candidate=revision,gate=report['device_launch_gate'],R1={k:v['R1_source_signature_clear'] for k,v in output.items()},tests={k:v['tests'] for k,v in output.items()})))
if __name__=='__main__':main(sys.argv[1])
