"""Isolated localhost HTTP acceptance, never a production bootstrap endpoint."""
import argparse,base64,hashlib,io,json,os,subprocess,sys,time,traceback,urllib.request,urllib.error
from pathlib import Path
from demoncat.runtime.vllm_ascend.controller import DemoncatWorkerExtension


def completion_exit_code(status):
    # Collection completion is not registration or cross-process qualification.
    # Incomplete frozen collection must not be mistaken for a successful job.
    if status in ('HTTP_FROZEN_BATCH_THREE_CYCLES_COMPLETE',
                  'HTTP_FROZEN_BATCH_CROSS_PENDING_PAIR'):
        return 0
    return 0 if status.startswith('HTTP_PRODUCT') else 2


class AcceptanceExtension(DemoncatWorkerExtension):
    def public_quarantine_test_authority(self):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for
        authority=authority_for(self)
        allowed=(authority is not None and authority is getattr(self,'_public_quarantine_test_authority',None)
            and authority.source=='BLUE_COMBINATION'
            and authority.authorize_operator('product-acceptance','public_quarantine_test') is True)
        return dict(rank=self.rank,authorized=allowed,source=authority.source if authority else None)

    def installed_wheel_origins(self):
        from installed_wheel_probe import observe
        return observe(self.rank)

    def entry_census_audit(self):
        from entry_census import worker_audit
        return worker_audit(self)
    def demoncat_acceptance_bootstrap(self,action,options):
        if action.startswith('effect_raw_'):
            from effect_raw_control import control
            return control(self,action,options)
        from product_mode_probe import trusted_bootstrap
        if action=='actual_deployment':
            from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
            return dict(rank=self.rank,deployment=observe_deployment(self,self.model_runner.model))
        if action=='quant31_options':
            from public_quant31 import configure
            return configure(self,options)
        if action=='alias_diagnostics':
            from alias15_finiteness_probe import install
            return install(self)
        if action=='capture_start':
            runner=self.model_runner
            assert 'execute_model' not in vars(runner)
            original=runner.execute_model;self._http_canary=[]
            def execute(scheduler,*args,**kwargs):
                for r in scheduler.scheduled_new_reqs:self._http_canary.append(dict(id=r.req_id,tokens=r.prompt_token_ids))
                return original(scheduler,*args,**kwargs)
            runner.execute_model=execute;self._http_capture=execute
            return dict(status='CAPTURE_ARMED')
        if action=='capture_stop':
            assert self.model_runner.execute_model is self._http_capture
            del self.model_runner.execute_model
            assert 1<=len(self._http_canary)<=8
            return self._http_canary
        formal_active=bool(os.environ.get('DCAT_FORMAL_REGISTRY_SHA'))
        if formal_active:
            if action in ('formal_audit','formal_negatives'):
                from formal_probe import audit,negatives
                return audit(self) if action=='formal_audit' else negatives(self)
            if action=='permit':raise ValueError('FORMAL_TEST_MUST_NOT_INSTALL_PERMIT')
            if action=='configure':
                from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for,configure_deployment_acceptance
                authority=authority_for(self)
                if authority is None:
                    authority=configure_deployment_acceptance(self,source='BLUE_COMBINATION',authorize_operator=lambda p,a:p=='product-acceptance')
                from formal_probe import install
                install(self,authority)
        result=trusted_bootstrap(self,action,options)
        if action=='configure':
            from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for
            self._public_quarantine_test_authority=authority_for(self)
        return result


def effect_payload(prompts,sampling):
    # Distinct tokens can decode to the same text (including an empty string).
    # The pinned vLLM API supports unique token-ID keys without changing sampling.
    return dict(sampling,model='acceptance',prompt=prompts,
                min_tokens=sampling['max_tokens'],ignore_eos=True,return_tokens_as_token_ids=True)


def visual_effect_payload(prompt,image,sampling):
    payload=effect_payload(None,sampling)
    payload.pop('prompt')
    payload.update(return_token_ids=True,messages=[
        dict(role='user',content=[dict(type='image_url',image_url={'url':image}),
                                  dict(type='text',text=prompt)])])
    if 'logprobs' in sampling:payload.update(logprobs=True,top_logprobs=sampling['logprobs'])
    return payload


def visual_effect_reply(ex,prompts,sampling,images,image_identities=None):
    # Preserve each real API reply. The aggregate index only records request order.
    replies=[];choices=[];timings=[]
    for index,prompt in enumerate(prompts):
        started=time.monotonic()
        reply=ex.post('/v1/chat/completions',visual_effect_payload(prompt,images[1+index%2],sampling))
        if len(reply.get('choices',[]))!=1:raise ValueError('VISUAL_SINGLE_CHOICE_REQUIRED')
        replies.append(reply)
        choices.append(dict(reply['choices'][0],index=index,api_request_id=reply.get('id'),prompt_token_ids=reply.get('prompt_token_ids')))
        if image_identities is not None:choices[-1]['image_identity']=image_identities[1+index%2]
        timings.append(dict(index=index,seconds=time.monotonic()-started,api_request_id=reply.get('id'),includes_queue_time=True))
    return dict(choices=choices,raw_api_replies=replies,request_timings=timings,aggregation='SERIAL_IMAGE_REQUEST_ORDER')


class HTTPExecutor:
    def __init__(self,base):self.base=base
    def post(self,path,payload,timeout=900):
        raw=json.dumps(payload).encode()
        req=urllib.request.Request(self.base+path,data=raw,headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)
        except urllib.error.HTTPError as error:
            # Preserve the actual server refusal. A bare HTTP 400 cannot
            # distinguish numeric-effect serialization from a contract refusal.
            body=error.read(65537)
            raise RuntimeError('HTTP_REQUEST_FAILED:'+json.dumps(dict(path=path,status=error.code,
                body=body[:65536].decode('utf-8',errors='replace'),body_truncated=len(body)>65536))) from error
    def collective_rpc(self,method,*,args=(),kwargs=None,timeout=120):
        reply=self.post('/collective_rpc',dict(method=method,args=args,kwargs=kwargs or {},timeout=timeout),timeout=timeout+30)
        return reply['results'] if isinstance(reply,dict) and 'results' in reply else reply


def main():
    p=argparse.ArgumentParser();p.add_argument('--mechanism',nargs='+',choices=['15','18','39','22','28','17','batch','39mr','33','41','26fia','20','31s','31r'],required=True)
    p.add_argument('--negative-regression',action='store_true')
    p.add_argument('--batch-canary-negative',action='store_true')
    p.add_argument('--batch-no-injection-contrast',action='store_true')
    p.add_argument('--entry-census',action='store_true')
    p.add_argument('--effect-probe',action='store_true')
    p.add_argument('--effect-raw',action='store_true',help='Collect complete Worker scalar statistics on fixed questions; text deployments only')
    p.add_argument('--external-example',action='store_true')
    p.add_argument('--external-sampling',action='store_true')
    p.add_argument('--external-vision',action='store_true')
    p.add_argument('--external-input',choices=['module','dispatch'])
    p.add_argument('--variance18',nargs='?',const='over4',choices=('over4','under4'))
    p.add_argument('--status-diagnostics',action='store_true')
    p.add_argument('--drain-stress',action='store_true')
    p.add_argument('--alias-diagnostics',action='store_true')
    p.add_argument('--image')
    p.add_argument('--native-library');p.add_argument('--native-sha256')
    p.add_argument('--full-recovery-trace',action='store_true',help='Observe separate full OFF and health requests; test harness only')
    a=p.parse_args();visual=a.mechanism==['17'];batch=a.mechanism==['batch'];paged=a.mechanism==['33'];root=Path('/evidence')
    if a.external_vision and not visual:p.error('External vision uses the isolated image scheduler: --mechanism 17')
    if a.external_input and a.mechanism!=['18']:p.error('Input examples require --mechanism 18')
    if a.variance18 and a.mechanism!=['18']:p.error('Variance proxy requires --mechanism 18')
    if sum((a.external_example,a.external_sampling,a.external_vision,bool(a.external_input),bool(a.variance18)))>1:p.error('Choose one adapter variant')
    if a.batch_canary_negative and not batch:p.error('Nonserial canary negative requires Batch')
    if a.batch_no_injection_contrast and (not batch or not a.full_recovery_trace):p.error('B8 contrast requires real row observations')
    if ('batch' in a.mechanism or '33' in a.mechanism) and len(a.mechanism)!=1:p.error('Batch/33 use their own scheduler profile')
    report=dict(status='STARTED',entry='VLLM_HTTP_API',host_per_request_hooks=False,scopes=[])
    target=root/'product_http.json'
    def save():target.write_text(json.dumps(report,indent=2)+'\n')
    server=None
    try:
        cmd=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance',
            '--host','127.0.0.1','--port','18937','--dtype','bfloat16','--quantization','ascend',
            '--tensor-parallel-size','2','--distributed-executor-backend','mp','--enforce-eager',
            '--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill',
            '--max-num-batched-tokens','8192' if batch else '4096' if paged else '1024','--max-model-len','4096' if paged else '1024','--max-num-seqs','8' if batch else '1',
            '--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code',
            '--worker-extension-cls','row38_product.RowsExtension' if a.full_recovery_trace else 'product_http_probe.AcceptanceExtension',
            '--limit-mm-per-prompt',json.dumps(dict(image=1 if visual else 0,video=0))]
        if visual:cmd += ['--mm-processor-cache-gb','0','--mm-encoder-tp-mode','weights',
            '--mm-processor-kwargs',json.dumps(dict(min_pixels=4096,max_pixels=16384))]
        server=subprocess.Popen(cmd,env=dict(os.environ,VLLM_WORKER_MULTIPROC_METHOD='spawn'),stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for _ in range(360):
            if server.poll() is not None:raise RuntimeError('HTTP_SERVER_START_FAILED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise RuntimeError('HTTP_SERVER_READY_TIMEOUT')
        from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
        if a.status_diagnostics:
            from demoncat.runtime.vllm_ascend.worker_extension.product_diagnostics import DiagnosticProductClient as ProductClient
        mechanisms={'15':'15.alias_detach','18':'18.api_half','39':'39.output_proxy','22':'22.wrong_row','28':'28.fia.denominator_replay','17':'17.spatial_padding','batch':'quant.batch_shared_scale','39mr':'39.matmul_range','33':'33.paged_decode','41':'41.tail_column','26fia':'26.fia_destination','20':'20.buffer_substitute'}
        mechanisms.update({'31s':'31.scale_transfer_break','31r':'31.dequant_requant_path'})
        if a.external_example:mechanisms['18']='external.gain_three_quarters'
        if a.external_sampling:mechanisms['18']='external.exponential_perturb'
        if a.external_vision:mechanisms['17']='external.conv3d_output_gain'
        if a.variance18:mechanisms['18']='18.variance_'+a.variance18
        if a.external_input:mechanisms['18']='external.'+a.external_input+'_input_gain'
        images=[]
        if visual:
            from PIL import Image
            for shift in (0,23,47):
                image=Image.new('RGB',(64,64));image.putdata([((x*4+shift)%256,(y*4+shift)%256,((x+y)*3+shift)%256) for y in range(64) for x in range(64)])
                if shift==0:
                    from fault_injection.vision_input import deterministic_image,load_fixed_image
                    image,visual_identity=load_fixed_image(a.image) if a.image else deterministic_image()
                buf=io.BytesIO();image.save(buf,format='PNG');images.append('data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode())
                if shift==0:image.save(root/'canary.png')
        def inference(text,*,image=0,max_tokens=4,temperature=0):
            common=dict(model='acceptance',temperature=temperature,seed=42,max_tokens=max_tokens,min_tokens=max_tokens,ignore_eos=True)
            if visual:
                payload=dict(common,messages=[dict(role='user',content=[dict(type='image_url',image_url={'url':images[image]}),dict(type='text',text=text)])])
                endpoint='/v1/chat/completions'
            else:payload=dict(common,prompt=text);endpoint='/v1/completions'
            start=time.monotonic();reply=ex.post(endpoint,payload)
            return dict(seconds=time.monotonic()-start,api_id=reply.get('id'),choices=reply['choices'],usage=reply.get('usage'))
        if a.alias_diagnostics:
            ex.collective_rpc('demoncat_acceptance_bootstrap',args=('alias_diagnostics',{}))
        if a.batch_no_injection_contrast:
            from batch_no_injection import run as contrast
            contrast(ex,inference,root)
            return
        canary_text='Describe this image briefly.' if visual else 'Explain briefly why the sky appears blue.'
        if batch:canary_text=['Explain briefly this subject: '+t for t in ['rain','rivers','clouds','wind','bicycles','forests','mountains','ocean']]
        if paged:
            from transformers import AutoTokenizer
            tokenizer=AutoTokenizer.from_pretrained('/model',local_files_only=True,trust_remote_code=True)
            def long_prompt(seed):
                ids=tokenizer.encode((seed+' ')*3000,add_special_tokens=False)[:2304]
                text=tokenizer.decode(ids,skip_special_tokens=False)
                assert len(tokenizer.encode(text,add_special_tokens=False))==2304
                return text
            canary_text=long_prompt('Explain rivers and mountains.')
        ex.collective_rpc('demoncat_acceptance_bootstrap',args=('capture_start',{}))
        if batch:
            for prompt in canary_text:inference(prompt)
        else:inference(canary_text)
        captures=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('capture_stop',{}))
        assert len(captures)==2 and [r['tokens'] for r in captures[0]]==[r['tokens'] for r in captures[1]]
        canary=[r['tokens'] for r in captures[0]] if batch else captures[0][0]['tokens'];paths={}
        source_sha=hashlib.sha256(Path('/source/source_manifest.json').read_bytes()).hexdigest()
        quant31={}
        for key in a.mechanism:
            if key in ('31s','31r'):
                quant31[key]=ex.collective_rpc('demoncat_acceptance_bootstrap',args=(
                    'quant31_options',dict(mechanism=mechanisms[key])))
        for key in a.mechanism:
            number,variant=mechanisms[key].split('.',1)
            config=dict(schema='demoncat.product.deployment.v1',profile=mechanisms[key],
                fault=dict(fault_id=number if number in ("quant","external") else int(number),variant=variant,implementation_version='1'),model='/model',tp=2,
                mode='PRODUCT_REGISTERED' if os.environ.get('DCAT_FORMAL_REGISTRY_SHA') else 'PRODUCT_ACCEPTANCE_ONLY',source='BLUE_COMBINATION',source_manifest='/source/source_manifest.json',
                source_manifest_sha256=source_sha,native_library=a.native_library,native_sha256=a.native_sha256,
                canary=dict(prompt=canary_text,image=a.image if visual else None,max_tokens=4),evidence_directory='/evidence')
            path=root/('deployment-'+key+'.json');path.write_text(json.dumps(config));paths[key]=str(path)
        if a.external_example or a.external_sampling or a.external_vision or a.external_input:
            ex.collective_rpc('demoncat_acceptance_bootstrap',args=('external_configure',dict(canary_tokens=canary,sampling=a.external_sampling,vision=a.external_vision,input_site=a.external_input)))
        else:ex.collective_rpc('demoncat_acceptance_bootstrap',args=('configure',dict(paths=list(paths.values()),canary_tokens={mechanisms[k]:canary for k in a.mechanism})))
        if a.entry_census:
            if a.mechanism!=['batch']:raise ValueError('ENTRY_BATCH_PROFILE_REQUIRED')
            from entry_census import census
            def forbidden(*args,**kwargs):raise AssertionError('ENTRY_CENSUS_NO_ENABLE_OR_CANARY')
            factories={mechanisms[k]:lambda k=k:ProductClient.from_deployment(ex,paths[k],operator='product-acceptance',
                run_canary=forbidden,drain=forbidden,timeout=120) for k in a.mechanism}
            report['entry_census']=census(ex,root,'text_1024_batch8_tokens4',factories,
                lambda:ex.collective_rpc('entry_census_audit'))
            report['status']='ENTRY_CENSUS_COMPLETE';save();return 0
        for key in a.mechanism:
            mechanism=mechanisms[key];target=root/('product_http_'+key+'.json')
            report=dict(status='STARTED',entry='VLLM_HTTP_API',host_per_request_hooks=False,mechanism=mechanism,scopes=[],source_manifest_sha256=source_sha)
            if key in quant31:report['trusted_quant_options']=quant31[key]
            if visual:
                report['visual_input']=visual_identity
                report['image_pixel_sha256']=[hashlib.sha256(Image.open(io.BytesIO(base64.b64decode(data.split(',',1)[1]))).convert('RGB').tobytes()).hexdigest() for data in images]
            if a.negative_regression:
                from demoncat.runtime.vllm_ascend.worker_extension.product_errors import ProductContractRefused,product_control_reply
                negative = dict(mechanism=mechanism, expected_exit=4)
                target_negative = root/'product_control_negative.json'
                unknown=ex.collective_rpc('demoncat_product_binding',args=('capabilities',dict(operator='product-acceptance',profile='unknown-profile')))
                assert all(r['status']=='PRODUCT_BINDING_REFUSED' and r['reason']=='PRODUCT_PROFILE_UNKNOWN' for r in unknown)
                negative['unknown_profile']=unknown
                unknown_client=ProductClient(ex,__import__('demoncat.runtime.vllm_ascend.worker_extension.config',fromlist=['FaultConfig']).FaultConfig(18,'api_half'),profile='unknown-profile',operator='product-acceptance',run_canary=lambda:None,drain=lambda:None)
                negative['unknown_profile_cli']=product_control_reply(unknown_client.capabilities)
                assert negative['unknown_profile_cli']['exit_code']==4 and 'PRODUCT_PROFILE_UNKNOWN' in negative['unknown_profile_cli']['refusal_codes']
                # capabilities census acquired no Runtime attachment or lease.
                assert not unknown_client.bound
                from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
                negative['cli_99']=product_control_reply(lambda:FaultConfig(99,'unknown'))
                assert negative['cli_99']['exit_code']==4
                negative['healthy_after_unknown']=inference(canary_text)
                rejected=ProductClient.from_deployment(ex,paths[key],operator='product-acceptance',
                    run_canary=lambda spec:inference(spec['prompt']),drain=lambda:None,timeout=120)
                negative['attach']=rejected.attach()
                negative['missing_permit_cli']=product_control_reply(rejected.enable)
                assert negative['missing_permit_cli']['exit_code']==4 and negative['missing_permit_cli']['error_type']=='ProductContractRefused'
                assert 'ORDINARY_ROUTE_NOT_ACCEPTED_FOR_DEPLOYMENT' in negative['missing_permit_cli']['refusal_codes']
                negative['missing_permit']=negative['missing_permit_cli']['reason']
                assert not rejected.bound and rejected.recovery['resources_zero']
                negative['rollback']=rejected.cleanup_evidence
                negative['disable_after_rollback']=rejected.disable()
                negative['detach_after_rollback']=rejected.detach()
                negative['healthy_after_rejection']=inference(canary_text)
                negative['resources']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('audit',{}))
                assert all(r['leases']==r['owners']==r['bindings']==r['wrappers']==0 for r in negative['resources'])
                target_negative.write_text(json.dumps(negative,indent=2)+'\n')
            if a.batch_canary_negative:
                from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
                negative=dict(mechanism=mechanism,expected_exit=4)
                rejected=ProductClient.from_deployment(ex,paths[key],operator='product-acceptance',run_canary=lambda spec:inference(spec['prompt']),drain=lambda:None,timeout=120)
                negative['attach']=rejected.attach()
                negative['nonserial_canary']=product_control_reply(rejected.enable)
                assert negative['nonserial_canary']['exit_code']==4 and 'PRODUCT_BATCH_CANARY_REQUIRES_SERIAL_B1' in negative['nonserial_canary']['refusal_codes']
                negative['rollback']=rejected.cleanup_evidence
                assert not rejected.bound and rejected.recovery['resources_zero']
                negative['healthy_inference_after_refusal']=inference(canary_text[0])
                with urllib.request.urlopen(ex.base+'/health',timeout=10) as response:negative['health_http']=response.status
                negative['resources']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('audit',{}))
                assert negative['health_http']==200 and all(r['leases']==r['owners']==r['bindings']==r['wrappers']==0 for r in negative['resources'])
                if Path('/source/implementation_manifest.json').is_file() and not os.environ.get('DCAT_FORMAL_REGISTRY_SHA'):
                    from batch_service import missing_permit
                    negative['serial_missing_permit']=missing_permit(
                        lambda:ProductClient.from_deployment(ex,paths[key],operator='product-acceptance',
                            run_canary=lambda spec:[inference(p) for p in spec['prompt']],drain=lambda:None,timeout=120),
                        lambda:ex.collective_rpc('demoncat_acceptance_bootstrap',args=('audit',{})),
                        lambda:inference(canary_text[0]))
                (root/'product_batch_canary_negative.json').write_text(json.dumps(negative,indent=2)+'\n')
                rejected.run_canary=lambda:[inference(p) for p in canary_text]
            frozen_batch=batch and Path('/source/implementation_manifest.json').is_file()
            for index in range(0 if frozen_batch else 2):
                recovery_trace=None
                batch_recovery_trace=None
                if a.full_recovery_trace:
                    from public_trace import stable_baseline
                    recovery_trace=stable_baseline(ex,inference,canary_text)
                    if batch:batch_recovery_trace=stable_baseline(ex,inference,canary_text,batched=True)
                ex.collective_rpc('demoncat_acceptance_bootstrap',args=('permit',dict(mechanisms=[mechanism],attempt='http-'+str(index),source_manifest_sha256=source_sha)))
                if a.external_example or a.external_sampling or a.external_vision or a.external_input:
                    from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalFaultConfig
                    client=ProductClient(ex,ExternalFaultConfig('external',mechanism.split('.',1)[1]),profile=mechanism,operator='product-acceptance',run_canary=lambda:inference(canary_text),drain=lambda:None,timeout=120)
                else:
                    client=ProductClient.from_deployment(ex,paths[key],operator='product-acceptance',
                        run_canary=lambda spec:[inference(p) for p in spec['prompt']] if batch else inference(spec['prompt']),drain=lambda:None,timeout=120)
                if (a.negative_regression or a.batch_canary_negative) and index==0:client=rejected
                scope=dict(scope=index,requests=[]);report['scopes'].append(scope)
                if recovery_trace is not None:scope['recovery_trace']=recovery_trace
                if batch_recovery_trace is not None:scope['batch_recovery_trace']=batch_recovery_trace
                scope['attach']=negative['attach'] if (a.negative_regression or a.batch_canary_negative) and index==0 else client.attach();scope['workers']=client.members;scope['capabilities']=client.capabilities();scope['enable']=client.enable();save()
                if a.negative_regression and index==0:
                    scope['duplicate_enable']=product_control_reply(client.enable)
                    assert scope['duplicate_enable']['exit_code']==4 and client.enabled and client.bound
                if batch:
                    from concurrent.futures import ThreadPoolExecutor
                    from threading import Barrier
                    seen=0
                    for count in (2,4,8):
                        barrier=Barrier(count)
                        def concurrent_call(n):
                            barrier.wait()
                            return inference('Explain briefly '+['weather','cities','plants','rivers','physics','music','bikes','oceans'][n]+' using simple words.')
                        with ThreadPoolExecutor(max_workers=count) as pool:timings=list(pool.map(concurrent_call,range(count)))
                        status=client.status();new=status['requests'][seen:];assert len(new)==count
                        for result in new:
                            scope['requests'].append(dict(result=result,scenario='concurrent',submitted_concurrency=count,api_group_timings=timings,expected_injection=True))
                        seen+=count;save()
                    for text,max_tokens in [('One standalone request should remain unmodified.',4),('This request exceeds the generation scope.',5)]:
                        timing=inference(text,max_tokens=max_tokens);status=client.status();assert len(status['requests'])==seen+1
                        scope['requests'].append(dict(result=status['requests'][-1],scenario='single' if max_tokens==4 else 'range_negative',expected_injection=False,**timing));seen+=1;save()
                for n,text in ([] if batch else enumerate([long_prompt(t) for t in ['Rivers and cities.','Bicycles and gears.','Numbers and arithmetic.','Outside validated generation.']] if paged else (['Name a city with a river.','Explain how a bicycle moves.','What is seven plus six?','This request exceeds the validated generation budget.']+(['Greedy sampling should not enter exponential noise.'] if a.external_sampling else [])))):
                    timing=inference(text,image=1+n%2,max_tokens=5 if n==3 else 4,temperature=0.7 if a.external_sampling and n<4 else 0)
                    status=client.status();result=status['requests'][-1]
                    assert len(status['requests'])==n+1
                    for r in result['ranks']:
                        c=r['coverage']
                        if n>=3:assert r['status']=='NOT_INJECTED' and c['applied']==0 and r['reasons']
                        else:assert c['eligible']>0 and c['eligible']==c['applied']==c['consumed']==c['restored'] and c['failed']==0
                    scope['requests'].append(dict(result=result,**timing));save()
                if a.drain_stress:
                    from concurrent.futures import ThreadPoolExecutor
                    pool=ThreadPoolExecutor(max_workers=2)
                    pending=[pool.submit(inference,t) for t in ('Explain a river briefly.','Explain the gears of a bicycle briefly.')]
                    scope['drain_stress']=dict(submitted=2,pending_at_disable=sum(not f.done() for f in pending))
                    def drain_pending():
                        scope['drain_stress']['http_results']=[f.result(timeout=900) for f in pending]
                    client.drain=drain_pending
                scope['disable']=client.disable();scope['detach']=client.detach()
                if a.drain_stress:
                    pool.shutdown(wait=True)
                    scope['drain_stress']['completed_requests']=client.requests[-2:]
                    scope['drain_stress']['status_failures']=getattr(client,'status_failures',[])
                    assert len(client.requests)==6 and not scope['drain_stress']['status_failures']
                    assert all(len(r['ranks'])==2 and len({p['request_id'] for p in r['ranks']})==1
                               for r in client.requests)
                    assert scope['drain_stress']['pending_at_disable']>0
                if a.negative_regression and index==0:
                    scope['repeat_disable']=product_control_reply(client.disable)
                    assert scope['repeat_disable']['exit_code'] in (0,4) and client.recovery['restored'] and not client.enabled
                scope['cleanup']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('formal_audit' if os.environ.get('DCAT_FORMAL_REGISTRY_SHA') else 'remove_permit',{}));save()
                assert all(r['leases']==r['owners']==0 for r in scope['cleanup'])
                scope['negative_controls']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('negative',dict(mechanism=mechanism)));save()
                if a.full_recovery_trace:
                    from public_trace import finish_recovery
                    finish_recovery(scope['recovery_trace'],ex,inference,canary_text)
                    if batch_recovery_trace is not None:
                        finish_recovery(scope['batch_recovery_trace'],ex,inference,canary_text)
                    save()
            report['status']='HTTP_PRODUCT_TWO_SCOPES_PENDING_REVIEW';save()
            if a.effect_probe:
                from tools.product_effect_probe import run as effect_run,summarize,canonical,verify
                from tools.product_effect_adapter import ProductAdapter
                assert not a.external_sampling,'Use the trusted sampling adapter for that site'
                if not os.environ.get('DCAT_FORMAL_REGISTRY_SHA'):ex.collective_rpc('demoncat_acceptance_bootstrap',args=('permit',dict(mechanisms=[mechanism],attempt='effect',source_manifest_sha256=source_sha)))
                else:
                    report['formal_negatives']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('formal_negatives',{}))
                    report['formal_before']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('formal_audit',{}))
                if frozen_batch:
                    from batch_service import actual_deployment
                    from frozen_snapshot import verify_source
                    report.update(verify_source('/source'))
                    report.update(profile='text_1024_batch8_tokens4',configured_mechanisms=[mechanism])
                    report['actual_deployment_by_rank']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('actual_deployment',{}))
                    actual=actual_deployment(report['actual_deployment_by_rank'])
                else:actual=report['scopes'][-1]['disable']['cleanup']['unregister'][0]['response']['provider_state']['deployment_acceptance_use']['actual']
                from tools.extract_registration_record import DEPLOYMENT
                identity={k:actual.get(k) for k in DEPLOYMENT}
                identity.update(mechanism=mechanism,source_manifest_sha256=source_sha,api_logprob_keys='token_id')
                if visual:identity['effect_image_pixel_sha256']=report['image_pixel_sha256'][1:]
                def factory():
                    return ProductClient.from_deployment(ex,paths[key],operator='product-acceptance',
                        run_canary=lambda spec:[inference(p) for p in spec['prompt']] if batch else inference(spec['prompt']),drain=lambda:None,timeout=120)
                def send_effect(prompts,sampling):
                    if visual:return visual_effect_reply(ex,prompts,sampling,images,
                        [dict(pixel_sha256=pixel,encoded_sha256=hashlib.sha256(base64.b64decode(data.split(',',1)[1])).hexdigest())
                         for pixel,data in zip(report['image_pixel_sha256'],images)])
                    if a.effect_raw:
                        def send_one(item):
                            i,prompt=item;start=time.monotonic()
                            payload=effect_payload(prompt,sampling);payload['return_token_ids']=True
                            reply=ex.post('/v1/completions',payload);elapsed=time.monotonic()-start
                            assert len(reply['choices'])==1
                            return dict(reply['choices'][0],index=i),dict(index=i,seconds=elapsed,api_request_id=reply.get('id'),includes_queue_time=True)
                        if batch:
                            # One prompt-list HTTP submission still creates eight
                            # real engine requests. Avoid client-thread arrival
                            # races changing the shared-scale partners between
                            # cycles; record and validate the actual schedule.
                            payload=effect_payload(prompts,sampling);payload['return_token_ids']=True
                            reply=ex.post('/v1/completions',payload)
                            if len(reply.get('choices',[]))!=8 or sorted(c['index'] for c in reply['choices'])!=list(range(8)):
                                raise ValueError('B8_EIGHT_REAL_HTTP_PROMPT_REPLIES_REQUIRED')
                            return dict(reply,submission='ONE_HTTP_PROMPT_LIST_EIGHT_ENGINE_REQUESTS')
                        else:results=[send_one(item) for item in enumerate(prompts)]
                        return dict(choices=[r[0] for r in results],request_timings=[r[1] for r in results])
                    payload=effect_payload(prompts,sampling)
                    if a.effect_raw:payload['return_token_ids']=True
                    return ex.post('/v1/completions',payload)
                def phase_effect(prompts,sampling,phase):
                    # Only the approved 39op fault omits probability serialization.
                    # Worker observation records the actual full logits instead.
                    if phase!='fault':return send_effect(prompts,sampling)
                    ex.collective_rpc('rows_control',args=('trace_start',dict(phase='fault',hash_only=True,nonfinite_evidence=True)))
                    choices=[]
                    try:
                        for i,prompt in enumerate(prompts):
                            payload=effect_payload(prompt,sampling);payload.pop('logprobs',None)
                            if a.effect_raw:payload['return_token_ids']=True
                            started=time.monotonic()
                            reply=ex.post('/v1/completions',payload)
                            assert len(reply['choices'])==1
                            choices.append(dict(reply['choices'][0],index=i,request_seconds=time.monotonic()-started,api_request_id=reply.get('id')))
                    finally:
                        trace=ex.collective_rpc('rows_control',args=('trace_stop',{}))
                    from tools.nonfinite_effect import validate
                    validate(trace,ranks=identity['tp'],steps=len(prompts)*sampling['max_tokens'])
                    return dict(choices=choices,nonfinite_logits=dict(tp=identity['tp'],max_tokens=sampling['max_tokens'],ranks=trace),probabilities='UNAVAILABLE_NONFINITE_LOGITS',
                        request_timings=[dict(index=c['index'],seconds=c['request_seconds'],api_request_id=c['api_request_id'],includes_queue_time=True) for c in choices])
                prompts=['Name a city with a river.','Explain how a bicycle moves.','What is seven plus six?']
                if batch:prompts=['Explain briefly '+t for t in ['weather','cities','plants','rivers','physics','music','bikes','oceans']]
                collector_factory=None
                if a.effect_raw:
                    from tools.effect_raw_questions import manifest as question_manifest
                    from tools.effect_raw_adapter import ScalarCollector
                    questions=question_manifest(True)
                    prompts=[q['prompt'] for q in questions['questions']]
                    prompt_limitation=None
                    if mechanism in ('18.api_half','18.variance_over4','18.variance_under4'):
                        from demoncat.runtime.vllm_ascend.worker_extension import product_request
                        runtime_sha=hashlib.sha256(Path(product_request.__file__).read_bytes()).hexdigest()
                        if runtime_sha=='83b06c3809ac9312796c60aedbbe082c21b7de7e61758bb87eea82b58322b805':
                            prompt_limitation=dict(reason='PRODUCT_NORM_FINAL_LOGITS_CONSUMER_PENDING_ON_SECOND_COMPUTE_LOGITS',
                                evidence_sha256='77b9f10f0260676688f9debf9837fbf6fea02a6af91bec5467e888201f7015dd',
                                runtime_source_sha256=runtime_sha,
                                evidence_scope='18.api_half observed; same explicit norm branch covers variance variants')
                    def collector_factory(session):
                        target=root/('EFFECT-RAW-'+key+'-'+session.owner+'-cycle'+str(session.effect_cycle)+'.json')
                        return ScalarCollector(lambda action,**options:ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,options)),
                            session,mechanism=mechanism,implementation_sha256=source_sha,questions=questions,output=target,batch=batch,
                            prompt_sender=None if visual or mechanism=='39.output_proxy' else lambda payload:ex.post('/v1/completions',payload),fault_prompt_limitation=prompt_limitation,visual=visual)
                if (mechanism=='18.api_half' and os.environ.get('DCAT_JOB_CASE')=='public_core') or (batch and os.environ.get('DCAT_INSTALLED_SMOKE')=='1'):
                    from dcat_smoke import run as dcat_run
                    other=ProductClient.from_deployment(ex,paths['22'],operator='product-acceptance',run_canary=lambda spec:inference(spec['prompt']),drain=lambda:None,timeout=120) if '22' in paths else None
                    sender=(lambda:send_effect(prompts,dict(temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True,logprobs=5))) if batch else (lambda:inference('What is seven plus six?'))
                    report['dcat_smoke']=dcat_run(root/'dcat-public',factory(),sender,lambda:ex.collective_rpc('demoncat_acceptance_bootstrap',args=('audit',{})),other_client=other)
                    if os.environ.get('DCAT_INSTALLED_SMOKE')=='1':
                        report['installed_wheel_workers']=ex.collective_rpc('installed_wheel_origins')
                        if sorted(r['rank'] for r in report['installed_wheel_workers'])!=[0,1]:raise ValueError('INSTALLED_WHEEL_ALL_RANKS_REQUIRED')
                    save()
                target_effect=root/('effect_'+key+'.json')
                service_capture=None
                if frozen_batch:
                    from batch_service import prepare
                    service_capture,report['batch_single_negative']=prepare(ex,root,factory,inference,send_effect,questions)
                    report['service_baseline']=service_capture.reference;save()
                effect=effect_run(ProductAdapter(factory,send_effect,identity,phase_sender=phase_effect if mechanism=='39.output_proxy' else None,scalar_collector_factory=collector_factory,consistency_contract=a.effect_raw),prompts,
                    checkpoint=lambda raw:target_effect.write_bytes(canonical(raw)+b'\n'))
                if service_capture is not None:
                    service_capture.defer(effect,target_effect)
                    report['service_closing']=service_capture.close();save()
                    if any(r['status']!='PASSED' for r in report['service_closing']['results']) and not service_capture.cross:
                        raise ValueError('FROZEN_BATCH_CONSISTENCY_NOT_PASSED')
                elif a.effect_raw:
                    from tools.effect_consistency import review_files
                    effect['consistency_review']=review_files(effect)
                if service_capture is None:
                    raw=canonical(effect)+b'\n';target_effect.write_bytes(raw)
                    page=summarize(effect,raw);verify(page)
                    (root/('effect_'+key+'_page.json')).write_bytes(canonical(page)+b'\n')
                report['effect_cleanup']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('formal_audit' if os.environ.get('DCAT_FORMAL_REGISTRY_SHA') else 'remove_permit',{}))
                if service_capture is not None:
                    report['status']='HTTP_FROZEN_BATCH_CROSS_PENDING_PAIR' if service_capture.cross else 'HTTP_FROZEN_BATCH_THREE_CYCLES_COMPLETE'
                    save()
                    if batch and not service_capture.cross:
                        from forced_public_quarantine import run as public_c_probe
                        report['forced_public_quarantine']=public_c_probe(factory(),
                            lambda:inference('What is seven plus six?'),
                            lambda:ex.collective_rpc('demoncat_acceptance_bootstrap',args=('audit',{})),
                            root/'forced-public-quarantine-after.json',
                            authority=ex.collective_rpc('public_quarantine_test_authority'))
                        save()
    except BaseException as error:
        report.update(status='FAILED',error=repr(error),traceback=traceback.format_exc(),
                      status_diagnostic=getattr(error,'status_diagnostic',None));save()
        if getattr(error,'recovery_trace_diagnostic',None) is not None:
            report['recovery_trace_diagnostic']=error.recovery_trace_diagnostic;save()
        if server is not None and server.poll() is None:
            try:
                report['failure_audit']=ex.collective_rpc('demoncat_acceptance_bootstrap',args=('audit',{}))
                with urllib.request.urlopen(ex.base+'/health',timeout=10) as response:
                    report['failure_health_http']=response.status
            except Exception as audit_error:report['failure_audit_error']=repr(audit_error)
            save()
    finally:
        if server is not None and server.poll() is None:
            from tools.effect_service_session import ACTIVE
            if ACTIVE is not None:
                try:report['service_cache_cleanup']=ACTIVE.abort();save()
                except Exception as cleanup_error:report['service_cache_cleanup_error']=repr(cleanup_error);save()
        if server is not None:
            server.terminate()
            try:server.wait(timeout=60)
            except subprocess.TimeoutExpired:server.kill();server.wait(timeout=30)
    print(json.dumps(dict(status=report['status'],error=report.get('error'))),flush=True)
    return completion_exit_code(report['status'])

if __name__=='__main__':raise SystemExit(main())
