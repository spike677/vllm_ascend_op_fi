"""Sequential bounded windows; stop on any incomplete review, never parallel NPU."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
from review_kv import review
watched=[HERE/n for n in ['kv_rows_product.py','kv_rows_provider.py','kv_pre_rope.py']]
watched+=[HERE.parents[1]/'fault_injection/engines/kv_quant_loss.py']
identity={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in watched}
results=[]
for attempt,variant in [('h12','row14_int8_token_post'),('h13','row14_int8_head_post'),('h14','row14_fp8_token_post'),('h15','row14_fp8_head_post')]:
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in identity.items()),'SERIES_IMPLEMENTATION_CHANGED'
    cmd=[sys.executable,str(HERE/'run_window.py'),'--case','row14','--attempt',attempt,'--variant',variant]
    if attempt=='h12':cmd+=['--pre-diagnostic']
    subprocess.run(cmd,check=True)
    while True:
        code="from pathlib import Path\np=Path('/home/dcat-blue-rows14-40-38-20261201/"+attempt+"/exit.json')\nprint(p.read_text() if p.exists() else 'RUNNING')"
        r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code,text=True,capture_output=True,check=True)
        if r.stdout.strip()!='RUNNING':break
        time.sleep(20)
    subprocess.run([sys.executable,str(HERE/'collect.py'),attempt],check=True)
    result=review(HERE/'evidence'/attempt)
    (HERE/(attempt+'-review.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    results.append(dict(attempt=attempt,**result));(HERE/'row14-series.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    print(attempt,result['status'],result['issues'],flush=True)
    if result['status']!='PASSED':raise SystemExit(1)
