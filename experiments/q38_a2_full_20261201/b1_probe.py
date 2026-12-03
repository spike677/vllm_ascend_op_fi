"""Installed-only A2 normal/unverified trial; run after P5-B closes."""
import argparse,hashlib,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from product_http_probe import HTTPExecutor
from environment_review_capture import compile_document


def run(scenario,socket_root):
    root=Path('/evidence')/scenario;root.mkdir();socket_root=Path(socket_root)/scenario;socket_root.mkdir(mode=0o700)
    server=None;report=dict(scenario=scenario,status='STARTED',qualification_granted=False)
    def save():(root/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    try:
        plugin=root/'owned-plugin';metadata=plugin/'dcat_page_probe-0.0.0.dist-info';metadata.mkdir(parents=True)
        (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: dcat-page-probe\nVersion: 0.0.0\n')
        (metadata/'entry_points.txt').write_text('[vllm.general_plugins]\ndcat_page_probe = demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_engine:register\n')
        env=dict(os.environ,PYTHONPATH=str(plugin)+os.pathsep+os.environ.get('PYTHONPATH',''),DCAT_V2_KV_PAGE_PROBE='1',DCAT_V2_KV_PRODUCT='1',DCAT_B1_TEST_WINDOW='1')
        command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance','--host','127.0.0.1','--port','18937',
            '--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp','--enforce-eager',
            '--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill','--max-num-batched-tokens','8192','--max-model-len','8192','--max-num-seqs','1',
            '--block-size','128','--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code','--worker-extension-cls','b1_extension.B1Extension','--limit-mm-per-prompt','{"image":0,"video":0}']
        report['command']=command;save()
        server=subprocess.Popen(command,env=env,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for _ in range(420):
            if server.poll() is not None:raise RuntimeError('B1_MODEL_START_EXITED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise TimeoutError('B1_MODEL_START_TIMEOUT')
        def suite(action,**options):return ex.collective_rpc('suite_control',args=(action,options))
        def boot(action,**options):return ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,options))
        def persistent(action,options=None):return ex.collective_rpc('demoncat_persistent_example',args=(action,options or {}))
        report['initialization']=suite('initialize')
        captures=ex.collective_rpc('b1_review_control',args=('capture',{}));report['captures']=captures;save()
        if any(row.get('errors') for row in captures):raise ValueError('B1_TECHNICAL_CAPTURE_INCOMPLETE:'+json.dumps([dict(rank=r['rank'],count=len(r.get('errors',[])),first=r.get('errors',[])[:1]) for r in captures]))
        if len({r['runtime_sha256'] for r in captures})!=1:raise ValueError('B1_RUNTIME_RANK_MISMATCH')
        reference=json.loads(Path('/source/b1/reference.json').read_bytes());provenance=json.loads(Path('/source/release-provenance.json').read_bytes())
        impact_sha=hashlib.sha256(Path('/source/b1/impact-review.json').read_bytes()).hexdigest()
        transition=dict(reviewed=True,source_implementation_sha256=reference['transition']['source_implementation_sha256'],target_implementation_sha256=provenance['implementation_sha256'],review_sha256=impact_sha)
        document=compile_document(reference,captures,runtime_sha256=captures[0]['runtime_sha256'],implementation_sha256=provenance['implementation_sha256'],transition=transition)
        if document['runtime_sha256']!=provenance['runtime_sha256']:raise ValueError('B1_INSTALLED_RUNTIME_CHANGED')
        if scenario=='unverified':
            # TEST-ONLY expected identity; live hardware is always queried.
            # This file can never be delivered as a qualified Yellow record.
            for row in document['records']:row['environment']['hardware_device_name']='Ascend910B3'
        raw=(json.dumps(document,indent=2)+'\n').encode();(root/'formal-registry.json').write_bytes(raw)
        report['registry_install']=ex.collective_rpc('b1_review_control',args=('install',dict(scenario=scenario,sha256=hashlib.sha256(raw).hexdigest())))
        report['formal_before']=suite('formal_audit')
        if any(r['permit_present'] for r in report['formal_before']):raise ValueError('B1_PERMIT_PRESENT')
        state=dict(pending=0,uncertain=0)
        def send(prompt,sampling=None):
            settings=dict(temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True)
            if sampling is not None:
                settings.update(sampling,return_token_ids=True,return_tokens_as_token_ids=True)
                if settings['max_tokens']>4:settings.pop('min_tokens',None);settings['ignore_eos']=False
            state['pending']+=1
            try:return ex.post('/v1/completions',dict(model='acceptance',prompt=prompt,**settings))
            except BaseException:state['uncertain']+=1;raise
            finally:state['pending']-=1
        canary='Explain briefly why the sky appears blue.'
        boot('capture_start');send(canary);captured=boot('capture_stop')
        if len(captured)!=2 or [r['tokens'] for r in captured[0]]!=[r['tokens'] for r in captured[1]]:raise ValueError('B1_CANARY_RANK_MISMATCH')
        ex.collective_rpc('demoncat_persistent_census',args=('start',));send(canary)
        census=ex.collective_rpc('demoncat_persistent_census',args=('stop',))
        names=['18.api_half','external.row14_int8_token_post','external.module_input_gain','18.variance_under4'] if scenario=='normal' else ['18.api_half','external.row14_int8_token_post']
        report['configuration']=suite('configure',mechanisms=names,censuses=census,canary_tokens=captured[0][0]['tokens'],native_library=None,native_sha256=None)
        from installed_wheel_probe import observe
        report['installed_host']=observe();report['installed_workers']=ex.collective_rpc('installed_wheel_origins')
        save()
        from b1_service import serve
        report['host_result']=serve(ex=ex,suite=suite,persistent=persistent,send=send,canary=canary,state=state,root=root,socket_root=socket_root,scenario=scenario,document=document,implementation=provenance['implementation_sha256'])
        report['persistent_finish']=persistent('finish');report['formal_after']=suite('formal_audit')
        report['status']='PASSED';save()
    except BaseException:report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if server is not None:
            server.terminate()
            try:server.wait(timeout=45)
            except subprocess.TimeoutExpired:server.kill();server.wait()
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--socket-root',required=True)
    parser.add_argument('--scenarios',nargs='+',choices=('normal','unverified'),default=['normal','unverified']);args=parser.parse_args()
    for scenario in args.scenarios:run(scenario,args.socket_root)
