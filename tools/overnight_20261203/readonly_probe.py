"""Dedicated read-only census: no bootstrap, permits, sites or inference calls."""
import json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from product_http_probe import HTTPExecutor

def run():
    root=Path('/evidence');report=dict(status='STARTING',authority_installed=False,injection_performed=False);server=None
    def save():(root/'service.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    try:
        cmd=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance',
            '--host','127.0.0.1','--port','18937','--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2',
            '--distributed-executor-backend','mp','--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling',
            '--enable-chunked-prefill','--max-num-batched-tokens','1024','--max-model-len','8192','--max-num-seqs','1',
            '--block-size','128','--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code',
            '--worker-extension-cls','readonly_survey.ReadonlySurveyExtension']
        if os.environ['NIGHT_KIND']=='qwen-readonly':
            cmd+=['--limit-mm-per-prompt','{"image":1,"video":0}','--mm-processor-cache-gb','0','--mm-encoder-tp-mode','weights',
                '--mm-processor-kwargs','{"min_pixels":4096,"max_pixels":16384}']
        report['command']=cmd;save()
        server=subprocess.Popen(cmd,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for _ in range(600):
            if server.poll() is not None:raise ValueError('READONLY_MODEL_START_EXITED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise TimeoutError('READONLY_MODEL_READY_TIMEOUT')
        rows=ex.collective_rpc('dcat_readonly_survey',args=())
        (root/'readonly-survey.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
        if sorted(r.get('rank') for r in rows)!=[0,1] or any(r.get('status')=='REFUSED' for r in rows):raise ValueError('READONLY_SURVEY_REFUSED')
        report['counts']={str(r['rank']):{s:sum(x['status']==s for x in r['items']) for s in ('DIRECTLY_APPLICABLE','NEEDS_ADAPTATION','NOT_APPLICABLE_CURRENT_PROFILE')} for r in rows}
        report['status']='PASSED';save()
    except Exception:report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if server:
            server.terminate()
            try:server.wait(timeout=45)
            except subprocess.TimeoutExpired:server.kill();server.wait()
if __name__=='__main__':run()
