"""Stage the five immutable source archives for offline per-row review."""
from pathlib import Path
import hashlib,json
def j(p):return json.loads(p.read_bytes())
A=Path('D:/CodexArchives/framework-images')
dirs={m:(A/d/'s0-r1/output/capture') for m,d in [('v4','v0.30.0-a3-fae1284bda31'),('v41','v0.32.0rc1-a3-ceeb43a7cc17'),('b4','v0.30.0-61584d790fa3'),('b41','v0.32.0rc1-2bb711fb505c')]}
dirs['q4']=Path('.codex-tmp/p3-static-source-20261210/qwen4')
import tarfile
def stage():
 for m,p in dirs.items():
  t=j(p/'manifest.json')
  arc=p/('source.tar.gz' if m=='q4' else 'sources.tar.gz')
  print(m,t.get('image_id',str(t.get('scope',''))[:60]),len(t['files']))
  assert hashlib.sha256(arc.read_bytes()).hexdigest()==(t.get('source_archive_sha256') or t['archive_sha256'])
  n=0
  with tarfile.open(arc,'r|gz') as tf:
   for f in tf:
    k=f.name.removeprefix('./')
    if not f.isfile() or not k.endswith('.py') or not (k.startswith('vllm_ascend/') or k.startswith(('vllm/distributed','vllm/models/qwen4_exp/','vllm/models/deepseek_v41/','vllm/model_executor/layers','vllm/v1/sample','vllm/v1/worker/gpu','vllm/model_executor/models/registry','vllm/v1/worker/gpu_model_runner','vllm/v1/core/sched'))):continue
    if '/_cann_' in k:continue
    assert k in t['files'] and '..' not in k and '\\' not in k and ':' not in k
    b=tf.extractfile(f).read()
    assert hashlib.sha256(b).hexdigest()==t['files'][k]['sha256']
    dst=Path('.codex-tmp/review18')/m/k
    dst.parent.mkdir(exist_ok=True,parents=True)
    dst.write_bytes(b);n+=1
  print(n,flush=True)
if __name__=='__main__':stage()
