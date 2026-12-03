"""Night range probe using unchanged released Worker and reference clients."""
import hashlib, json, os, shutil, subprocess, sys, time, traceback, urllib.request, threading
from pathlib import Path
from product_http_probe import HTTPExecutor
from range_plan import representatives,profile


def visual_payload(prompt,image,settings):
    settings=dict(settings)
    if 'logprobs' in settings:
        settings['top_logprobs']=settings.pop('logprobs')
        settings['logprobs']=True
    return dict(model='acceptance',**settings,messages=[dict(role='user',content=[
        dict(type='image_url',image_url={'url':image}),dict(type='text',text=prompt)])])


def run():
    task_profile=os.environ['NIGHT_PROFILE']
    root=Path('/evidence');socket_root=Path(os.environ['KIT_SOCKET_ROOT']);socket_root.mkdir(parents=True,exist_ok=True)
    report=dict(status='STARTING',qualification_granted=False)
    save=lambda:(root/'service.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    server=None
    try:
        plugin=root/'owned-plugin';meta=plugin/'dcat_page_probe-0.0.0.dist-info';meta.mkdir(parents=True)
        (meta/'METADATA').write_text('Metadata-Version: 2.1\nName: dcat-page-probe\nVersion: 0.0.0\n')
        (meta/'entry_points.txt').write_text('[vllm.general_plugins]\ndcat_page_probe = demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_engine:register\n')
        env=dict(os.environ,PYTHONPATH=str(plugin)+os.pathsep+os.environ['PYTHONPATH'],DCAT_V2_KV_PAGE_PROBE='1',DCAT_V2_KV_PRODUCT='1')
        command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance',
            '--host','127.0.0.1','--port',os.environ['KIT_PORT'],'--dtype','bfloat16','--quantization','ascend',
            '--tensor-parallel-size',str(len(json.loads(os.environ['KIT_PHYSICAL_CARDS']))),'--distributed-executor-backend','mp',
            '--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill',
            '--max-num-batched-tokens',os.environ['KIT_MAX_BATCHED_TOKENS'],'--max-model-len',os.environ['KIT_MAX_MODEL_LEN'],
            '--max-num-seqs',os.environ['KIT_MAX_NUM_SEQS'],'--block-size','128','--gpu-memory-utilization',os.environ['KIT_MEMORY_UTILIZATION'],
            '--seed','42','--trust-remote-code','--worker-extension-cls','range_extension.RangeExtension' if task_profile=='b8' else 'kit_extension.KitExtension','--limit-mm-per-prompt','{"image":0,"video":0}']
        if task_profile=='vision':
            command[-1]='{"image":1,"video":0}'
            command+=['--mm-processor-cache-gb','0','--mm-encoder-tp-mode','weights','--mm-processor-kwargs','{"min_pixels":4096,"max_pixels":16384}']
        report['command']=command;save()
        server=subprocess.Popen(command,env=env,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:'+os.environ['KIT_PORT'])
        for _ in range(540):
            if server.poll() is not None:raise RuntimeError('KIT_MODEL_START_EXITED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise TimeoutError('KIT_MODEL_READY_TIMEOUT')
        def kit(action,options=None):
            rows=ex.collective_rpc('kit_control',args=(action,options or {}))
            (root/(action+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
            if any(r.get('status')=='REFUSED' for r in rows):raise ValueError('KIT_STRUCTURED_REFUSAL:'+json.dumps(rows))
            return rows
        def suite(action,**options):return ex.collective_rpc('suite_control',args=(action,options))
        def boot(action,**options):return ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,options))
        def persistent(action,options=None):return ex.collective_rpc('demoncat_persistent_example',args=(action,options or {}))
        report['initialization']=kit('initialize');assessment=kit('assess');save()
        document=json.loads(Path('/release/registration/formal-registry.json').read_bytes())
        shutil.copyfile('/release/registration/formal-registry.json',root/'formal-registry.json')
        names=[];unavailable={}
        plan=[r for r in representatives(document) if r['profile']==task_profile]
        configured=[r['l3']['mechanism'] for r in document['records'] if profile(r)==task_profile]
        for name in configured:
            reasons=[]
            for rank in assessment:reasons.extend(rank['items'][name]['technical']['reasons'])
            if reasons:unavailable[name]=sorted(set(reasons))
            else:names.append(name)
        report['range_plan']=plan;report['configured_names']=names;save()
        if not names:raise ValueError('NIGHT_NO_APPLICABLE_MECHANISM')
        images=None
        if task_profile=='vision':
            from tools.effect_visual_runner import fixture_images
            images,image_ids=fixture_images();report['image_identities']=image_ids
        state=dict(pending=0,uncertain=0);request_lock=threading.Lock()
        def send(prompt,sampling=None):
            settings=dict(temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True)
            if sampling is not None:
                settings.update(sampling,return_token_ids=True,return_tokens_as_token_ids=True)
                settings['ignore_eos']=True
            with request_lock:state['pending']+=1
            try:
                if images:
                    return ex.post('/v1/chat/completions',visual_payload(prompt,images[0],settings))
                return ex.post('/v1/completions',dict(model='acceptance',prompt=prompt,**settings))
            except BaseException:
                with request_lock:state['uncertain']+=1
                raise
            finally:
                with request_lock:state['pending']-=1
        canary='Describe this image briefly.' if images else 'Explain briefly why the sky appears blue.'
        boot('capture_start')
        if task_profile=='b8':
            from range_batch_bootstrap import run_canaries
            run_canaries(send,canary)
        else:send(canary)
        captured=boot('capture_stop')
        if len(captured)!=2 or [r['tokens'] for r in captured[0]]!=[r['tokens'] for r in captured[1]]:
            raise ValueError('KIT_CANARY_RANK_MAPPING')
        ex.collective_rpc('demoncat_persistent_census',args=('start',));send(canary)
        census=ex.collective_rpc('demoncat_persistent_census',args=('stop',))
        (root/'census.json').write_text(json.dumps(census,ensure_ascii=False,indent=2)+'\n')
        native=Path('/source/native/libdcat_postwrite.so')
        actual_canaries=[r['tokens'] for r in captured[0]] if task_profile=='b8' else captured[0][0]['tokens']
        report['configuration']=kit('configure',dict(mechanisms=names,censuses=census,canary_tokens=actual_canaries,
            native_library=str(native),native_sha256=hashlib.sha256(native.read_bytes()).hexdigest()))
        report['unavailable']=unavailable;report['formal_before']=suite('formal_audit')
        if any(r['permit_present'] for r in report['formal_before']):raise ValueError('KIT_PERMIT_PRESENT')
        report['installed_workers']=ex.collective_rpc('installed_wheel_origins')
        if sorted(r.get('rank',-1) for r in report['installed_workers'])!=[0,1] or any(r.get('status')!='INSTALLED_WHEEL_IMPORTS_PROVEN' for r in report['installed_workers']):
            raise ValueError('KIT_INSTALLED_ORIGIN_PROOF_REFUSED:'+json.dumps(report['installed_workers']))
        report['status']='SERVING';save()
        from range_cases import run as observe_range
        report['range_result']=observe_range(ex=ex,suite=suite,persistent=persistent,send=send,canary=canary,state=state,root=root,names=names,plan=plan)
        from shared_profile_control import persistent_factories
        if any(n in persistent_factories() for n in names):report['persistent_finish']=persistent('finish')
        report['formal_after']=suite('formal_audit');report['status']='PASSED';save()
    except BaseException:
        report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if server is not None:
            server.terminate()
            try:server.wait(timeout=45)
            except subprocess.TimeoutExpired:server.kill();server.wait()


if __name__=='__main__':run()
