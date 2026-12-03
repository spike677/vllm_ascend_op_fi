"""Development proof of shared public/persistent service, not final regression.

One API server and one Worker group for 18, 22 and persistent 21, each A/B/B.
No simulated Popen, authority reset, profile replacement, or Runtime migration.
"""
import argparse,hashlib,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from product_http_probe import HTTPExecutor


def main():
    from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
    from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime import PersistentFaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
    root=Path('/evidence');server=None;service_capture=None
    source_sha=hashlib.sha256(Path('/source/source_manifest.json').read_bytes()).hexdigest()
    parser=argparse.ArgumentParser()
    parser.add_argument('--profile',choices=['text_1024_tokens4','vision_deterministic_64_tokens4','text_1024_tokens16'],default='text_1024_tokens4')
    parser.add_argument('--mechanisms',nargs='+',default=['18.api_half','22.wrong_row','external.row21_param_perturb'])
    parser.add_argument('--run-only',nargs='+')
    parser.add_argument('--dcat-smoke',action='store_true')
    parser.add_argument('--formal-large-smoke',action='store_true')
    parser.add_argument('--entry-census',action='store_true')
    parser.add_argument('--sampler-diagnostic',action='store_true')
    parser.add_argument('--forced-recovery-before',choices=['external.row2_faulty_requant','external.row14_int8_token_post','both_persistent'])
    parser.add_argument('--native-library');parser.add_argument('--native-sha256')
    args=parser.parse_args();names=args.mechanisms
    from formal_probe import enabled as formal_enabled
    formal=formal_enabled()
    from forced_recovery_check import selected_cases
    forced_cases=selected_cases(args.forced_recovery_before)
    if any(name not in names for name in forced_cases):
        parser.error('Forced recovery mechanism must already be configured in this service')
    from shared_profile_control import persistent_factories
    from shared_profile_sites import serial_descriptors,config_for,selected_run
    run_names=selected_run(names,args.run_only)
    if args.formal_large_smoke and not formal:parser.error('FORMAL_LARGE_REQUIRES_REGISTRATION')
    descriptors=serial_descriptors(names,persistent_factories(),args.profile)
    visual=args.profile=='vision_deterministic_64_tokens4'
    native=any(d[0]=='native' for d in descriptors.values())
    if native and (not args.native_library or not args.native_sha256):parser.error('Native profile requires the reviewed library and SHA')
    if not native and (args.native_library or args.native_sha256):parser.error('Native options are not applicable')
    report=dict(status='STARTED',source_manifest_sha256=source_sha,mechanisms=[],profile=args.profile,configured_mechanisms=names,run_mechanisms=run_names,
        scope='DEVELOPMENT_SHARED_SERVICE_ONLY_FINAL_IDENTITY_PENDING')
    def save():(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        if any(n.startswith(('external.row14_','external.row40_')) for n in names):
            plugin=root/'owned-plugin';metadata=plugin/'dcat_page_probe-0.0.0.dist-info';metadata.mkdir(parents=True)
            (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: dcat-page-probe\nVersion: 0.0.0\n')
            (metadata/'entry_points.txt').write_text('[vllm.general_plugins]\ndcat_page_probe = demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_engine:register\n')
            os.environ['PYTHONPATH']=str(plugin)+os.pathsep+os.environ.get('PYTHONPATH','')
            os.environ['DCAT_V2_KV_PAGE_PROBE']='1';os.environ['DCAT_V2_KV_PRODUCT']='1'
        command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model',
            '--served-model-name','acceptance','--host','127.0.0.1','--port','18937','--dtype','bfloat16',
            '--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp',
            '--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill',
            '--max-num-batched-tokens','1024','--max-model-len','1024','--max-num-seqs','1','--block-size','128',
            '--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code',
            '--worker-extension-cls','shared_profile_control.SharedProfileExtension',
            '--limit-mm-per-prompt','{"image":0,"video":0}']
        if args.formal_large_smoke:
            command[command.index('--max-model-len')+1]='8192'
            command[command.index('--max-num-seqs')+1]='4'
        images=None
        if visual:
            command[-1]='{"image":1,"video":0}'
            command+=['--mm-processor-cache-gb','0','--mm-encoder-tp-mode','weights',
                '--mm-processor-kwargs','{"min_pixels":4096,"max_pixels":16384}']
            from tools.effect_visual_runner import fixture_images
            images,image_ids=fixture_images();report['image_identities']=image_ids
        server=subprocess.Popen(command,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for unused in range(420):
            if server.poll() is not None:raise RuntimeError('SHARED_PROFILE_SERVER_EXITED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise RuntimeError('SHARED_PROFILE_SERVER_START_TIMEOUT')
        def suite(action,**options):return ex.collective_rpc('suite_control',args=(action,options))
        def boot(action,**options):return ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,options))
        def persistent(action,options=None):return ex.collective_rpc('demoncat_persistent_example',args=(action,options or {}))
        report['initialization']=suite('initialize')
        if formal:
            report['formal_negatives']=suite('formal_negatives')
            report['formal_before']=suite('formal_audit')
            if any(r['permit_present'] or r['mode']!='PRODUCT_REGISTERED' for r in report['formal_before']):raise ValueError('FORMAL_NO_PERMIT_REQUIRED')
        save()
        state=dict(pending=0,uncertain=0)
        def send(prompt,sampling=None):
            settings=dict(temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True)
            if sampling is not None:settings.update(sampling,return_token_ids=True,return_tokens_as_token_ids=True)
            state['pending']+=1
            try:
                if visual:return ex.post('/v1/chat/completions',dict(model='acceptance',**settings,
                    messages=[dict(role='user',content=[dict(type='image_url',image_url={'url':images[0]}),dict(type='text',text=prompt)])]))
                return ex.post('/v1/completions',dict(model='acceptance',prompt=prompt,**settings))
            except BaseException:state['uncertain']+=1;raise
            finally:state['pending']-=1
        canary='Describe this image briefly.' if visual else 'Explain briefly why the sky appears blue.'
        boot('capture_start');send(canary);captured=boot('capture_stop')
        if len(captured)!=2 or [r['tokens'] for r in captured[0]]!=[r['tokens'] for r in captured[1]]:
            raise ValueError('SHARED_PROFILE_REAL_CANARY_RANK_MISMATCH')
        ex.collective_rpc('demoncat_persistent_census',args=('start',));send(canary)
        censuses=ex.collective_rpc('demoncat_persistent_census',args=('stop',))
        (root/'persistent_census.json').write_text(json.dumps(censuses,indent=2)+'\n')
        report['configuration']=suite('configure',mechanisms=names,censuses=censuses,
            canary_tokens=captured[0][0]['tokens'],native_library=args.native_library,native_sha256=args.native_sha256);save()
        if args.formal_large_smoke:
            from formal_large import run as large_run
            report['formal_large']=large_run(ex=ex,suite=suite,persistent=persistent,send=send,canary=canary,state=state,root=root)
            report['status']='FORMAL_LARGE_COMPLETE';save();return
        if args.entry_census:
            if args.sampler_diagnostic:
                ex.collective_rpc('sampler_read_diagnostic',args=('start',))
                send(canary,dict(logprobs=5))
                send(canary)
                diagnostic=ex.collective_rpc('sampler_read_diagnostic',args=('stop',))
                (root/'sampler-read-diagnostic.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
            from entry_census import shared
            report['entry_census']=shared(ex,root,args.profile,names,descriptors,suite)
            report['status']='ENTRY_CENSUS_COMPLETE';save();return
        actual=report['configuration'][0]['deployment'];worker_group=None
        if Path('/source/implementation_manifest.json').is_file():
            from frozen_snapshot import verify_source
            from service_profile_plan import plans
            from tools.effect_service_session import ServiceCapture
            from demoncat.runtime.vllm_ascend.worker_extension.host import HostAdapter
            identities=verify_source('/source');report.update(identities)
            members=sorted([r['worker'] for r in HostAdapter(ex,timeout=120).discover_workers()],key=lambda r:r['rank'])
            service_capture=ServiceCapture(boot,root=root,identities=identities,worker_identity=members,
                profile=args.profile,cross_process_only=os.environ.get('DCAT_JOB_CASE','').startswith('cross_'))
            service_capture.failure_containment=True
            from tools.effect_failure_guard import canary_capture
            canary_reference=canary_capture(boot,lambda:send(canary))
            from tools.effect_service_session import original
            report['failure_guard_canary']=original(root/'failure-guard-canary.json',canary_reference)
            report['service_baseline']=service_capture.prepare(plans(ex,args.profile,run_names));save()
        if forced_cases:
            from forced_recovery_check import run as forced_recovery
            report['forced_recoveries']=[]
            for forced_case in forced_cases:
                points=('before_kv_write','after_consumer') if forced_case=='external.row14_int8_token_post' else ('after_consumer',)
                for point in points:
                    record=forced_recovery(mechanism=forced_case,ex=ex,suite=suite,point=point,
                        boot=boot,persistent=persistent,send=send,canary=canary,http_state=state,source_sha=source_sha,
                        output=root/('forced-recovery-before-'+forced_case+'-'+point+'.json'))
                    report['forced_recoveries'].append(record);save()
        for mechanism in run_names:
            started=time.monotonic();item=dict(mechanism=mechanism,status='STARTED')
            report['mechanisms'].append(item);save()
            try:
                item['selection']=suite('select',mechanism=mechanism);save()
                is_persistent=descriptors[mechanism][0]=='persistent'
                config=config_for(mechanism,descriptors[mechanism])
                if is_persistent:
                    gate=PersistentIngress(validate_request=lambda request:None if request=={'tokens':4} else 'SUITE_REQUEST_OUTSIDE_RANGE',
                        drain_backend=lambda **unused:dict(inflight=state['pending']+state['uncertain'],
                            pending_submissions=state['pending'],aborts_completed=state['uncertain']==0))
                    def canary_run():
                        persistent('canary_start');send(canary);return persistent('canary_end')
                    def create():return PersistentProductClient(ex,config,
                        operator='v2-example',ingress=gate,run_canary=canary_run,canary_request={'tokens':4},
                        control_boundary=lambda owner,snapshot:persistent('boundary',dict(owner=owner,snapshot=snapshot)),timeout=120)
                else:
                    def create():return ProductClient(ex,config,profile=mechanism,
                        operator='product-acceptance',run_canary=lambda:send(canary,dict(temperature=.8))
                            if mechanism=='external.row24_exponential_noise' else send(canary),drain=lambda:None,timeout=120)
                if formal:
                    from demoncat.runtime.vllm_ascend.worker_extension.host import HostAdapter
                    current=sorted([r['worker'] for r in HostAdapter(ex,timeout=120).discover_workers()],key=lambda r:r['rank'])
                    item['formal_no_permit']=suite('formal_audit')
                else:
                    negative=create();item['negative_attach']=negative.attach()
                    item['missing_permit']=product_control_reply(negative.enable)
                    if item['missing_permit']['exit_code']!=4:raise ValueError('SHARED_PROFILE_MISSING_PERMIT_NOT_REJECTED')
                    item['negative_audit']=suite('audit')
                    current=negative.members
                if any(current!=r['workers'] for r in report.get('forced_recoveries',[])):
                    raise ValueError('FORCED_RECOVERY_NEXT_ITEM_WORKERS_CHANGED')
                if worker_group is None:worker_group=current
                if current!=worker_group:raise ValueError('SHARED_PROFILE_ACTUAL_WORKERS_CHANGED')
                item['worker_group']=current;save()
                if not formal:boot('permit',mechanisms=[mechanism],attempt='shared-profile-'+mechanism,source_manifest_sha256=source_sha)
                if is_persistent:
                    from tools.effect_persistent_runner import collect
                    item['effect']=collect(create=create,rpc=persistent,send=send,actual=actual,
                        source_sha=source_sha,root=root,variant=mechanism.removeprefix('external.'),
                        trace=lambda action,**options:ex.collective_rpc('rows_control',args=(action,options)))
                elif visual:
                    from tools.effect_visual_runner import run
                    item['effect']=run(ex,create,boot,mechanism=mechanism,actual=actual,source_sha=source_sha,root=root)
                elif args.profile=='text_1024_tokens16':
                    from tools.effect_communication_runner import collect
                    item['effect']=collect(ex=ex,client_factory=create,boot=boot,actual=actual,mechanism=mechanism,
                        source_sha=source_sha,root=root)
                else:
                    from tools.effect_text_runner import run
                    from tools.effect_long_questions import query_prefill
                    item['effect']=run(ex,create,boot,mechanism=mechanism,actual=actual,source_sha=source_sha,root=root,
                        sampler=mechanism=='external.row24_exponential_noise',
                        questions=query_prefill() if mechanism=='28.fia.query_partition_proxy' else None)
                if args.dcat_smoke:
                    from dcat_smoke import run as dcat_run
                    dcat_client=create();dcat_client.attach()
                    from tools.effect_long_questions import query_prefill
                    prompt=query_prefill()['questions'][0]['prompt'] if mechanism=='28.fia.query_partition_proxy' else canary
                    item['dcat']=dcat_run(root/('dcat-'+mechanism),dcat_client,lambda:send(prompt),lambda:suite('audit'),formal_l3_path='/source/formal/candidate-frontend-l3.json' if formal else None)
                    if os.environ.get('DCAT_INSTALLED_SMOKE')=='1':
                        item['installed_wheel_workers']=ex.collective_rpc('installed_wheel_origins')
                        if sorted(r['rank'] for r in item['installed_wheel_workers'])!=[0,1]:raise ValueError('INSTALLED_WHEEL_ALL_RANKS_REQUIRED')
                if formal:
                    item['formal_after']=suite('formal_audit')
                    if any(r['permit_present'] for r in item['formal_after']):raise ValueError('FORMAL_UNEXPECTED_PERMIT')
                else:item['remove_permit']=boot('remove_permit')
                item['final_audit']=suite('audit')
                expected=('PENDING_SERVICE_CLOSING' if service_capture.cross else 'ITEM_CLOSED') if service_capture is not None else 'PASSED'
                if item['effect']['status']!=expected:raise ValueError('SHARED_PROFILE_EFFECT_REVIEW_FAILED')
                item['status']=expected if service_capture is not None else 'DEVELOPMENT_THREE_CYCLE_PASSED';save()

            except Exception:
                item.update(status='FAILED',error=traceback.format_exc());save()
                if service_capture is None:raise
                try:
                    from tools.effect_failure_guard import recover
                    item['safe_continuation']=recover(suite=suite,boot=boot,service=service_capture,
                        send_canary=lambda:send(canary),canary_reference=canary_reference,root=root,
                        index=len(report['mechanisms'])-1,formal=formal)
                    item['status']='FAILED_SAFE_TO_CONTINUE';save()
                except Exception:
                    item['unsafe_continuation']=traceback.format_exc();save();raise
            finally:
                item['wall_seconds']=time.monotonic()-started;save()
            if report.get('forced_recoveries') and len(report['mechanisms'])==1:
                from forced_recovery_check import finish
                for record in report['forced_recoveries']:
                    finish(record,item,root/('forced-recovery-before-'+record['mechanism']+'-'+record['point']+'.json'))
                save()
            if service_capture is not None and service_capture.checkpoint_due():
                report.setdefault('segment_checkpoints',[]).append(
                    service_capture.segment_checkpoint(suite('audit')))
                save()
        if service_capture is not None:
            report['service_closing']=service_capture.close()
            for item in report['mechanisms']:
                if item['status']=='FAILED_SAFE_TO_CONTINUE':continue
                item['effect']=next(r for r in report['service_closing']['results'] if r['mechanism']==item['mechanism'])
                item['status']=item['effect']['status']
            save()
        if 'external.row2_faulty_requant' in forced_cases:
            # Deliberately quarantine only AFTER the planned acceptance items
            # and service closing. Never reuse this service for another item.
            from forced_quarantine_check import run as quarantine
            report['forced_quarantine']=quarantine(ex=ex,suite=suite,boot=boot,persistent=persistent,
                send=send,canary=canary,http_state=state,source_sha=source_sha,
                output=root/'forced-quarantine-after.json')
            save()
        if any(d[0]=='persistent' for d in descriptors.values()):report['persistent_observer_cleanup']=persistent('finish')
        report['status']='SHARED_SERVICE_COMPLETE_WITH_FAILED_ITEMS' if any(i.get('status') in ('FAILED_SAFE_TO_CONTINUE','NOT_PASSED') for i in report['mechanisms']) else 'SHARED_SERVICE_COMPLETE_PENDING_INDEPENDENT_REVIEW';save()
    except BaseException:report.update(status='FAILED',error=traceback.format_exc());save();raise
    finally:
        if service_capture is not None:
            try:report['service_cache_final_cleanup']=service_capture.abort();save()
            except Exception as error:report['service_cache_cleanup_error']=repr(error);save()
        if server is not None:
            server.terminate()
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:server.kill();server.wait()


if __name__=='__main__':main()
