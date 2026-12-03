"""Private BLUE development single cycles; never installs the Qwen registry."""
import hashlib,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from product_http_probe import HTTPExecutor,AcceptanceExtension

NAMES={'18.api_half':(18,'api_half'),'22.wrong_row':(22,'wrong_row'),'39.output_proxy':(39,'output_proxy')}


def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


class V2DevelopmentExtension(AcceptanceExtension):
    def installed_wheel_origins(self):
        try:
            from kit_installed_probe import observe
            return observe(self.rank)
        except Exception as error:
            return dict(rank=self.rank,status='REFUSED',error_type=type(error).__name__,reason=str(error))

    def v2_development_prepare(self,options):
        try:
            if os.environ.get('DCAT_NIGHT_V2_DEVELOPMENT')!='1':
                raise PermissionError('DEDICATED_V2_DEVELOPMENT_ONLY')
            if set(options)!={'mechanisms','canary_tokens'}:raise ValueError('V2_PREPARE_FIELDS')
            names=options['mechanisms'];tokens=options['canary_tokens']
            if (type(names) is not list or not names or len(set(names))!=len(names)
                or any(n not in NAMES for n in names)):raise ValueError('V2_EXPLICIT_REVIEWED_NAMES_REQUIRED')
            if type(tokens) is not list or len(tokens)<2 or any(type(t) is not int or t<0 for t in tokens):
                raise ValueError('V2_ACTUAL_CANARY_REQUIRED')
            parallel=self.model_runner.vllm_config.parallel_config
            if parallel.tensor_parallel_size!=2 or parallel.enable_expert_parallel is not False:
                raise ValueError('V2_TP2_EP_OFF_REQUIRED')
            from demoncat.runtime.vllm_ascend.worker_extension.continuous_model import validate_continuous_model
            if validate_continuous_model(self.model_runner,[tokens])!='deepseek_v2':
                raise ValueError('V2_ACTUAL_MODEL_REQUIRED')
            from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for,configure_deployment_acceptance
            if authority_for(self) is not None:raise ValueError('V2_PREPARE_EXACTLY_ONCE')
            authority=configure_deployment_acceptance(self,source='BLUE_COMBINATION',
                authorize_operator=lambda principal,action:principal=='product-acceptance')
            from demoncat.runtime.vllm_ascend.worker_extension.product_binding import configure_product_profiles
            configure_product_profiles(self,profiles={n:dict(mechanism=n,mode='PRODUCT_ACCEPTANCE_ONLY',canary_prompts=[tokens]) for n in names},
                authority=authority,operator='product-acceptance')
            from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
            return dict(rank=self.rank,status='V2_DEVELOPMENT_CONFIGURED',mechanisms=names,ep=False,
                deployment=observe_deployment(self,self.model_runner.model),qualification_granted=False)
        except Exception as error:
            return dict(rank=self.rank,status='REFUSED',error_type=type(error).__name__,reason=str(error))


def request_choices(reply):
    return [{k:c.get(k) for k in ('text','token_ids','logprobs','finish_reason')} for c in reply['choices']]


def run():
    root=Path('/evidence');server=None;record=dict(status='STARTING',qualification_granted=False,registration_created=False,cases=[])
    def report():save(root/'service.json',record)
    try:
        plan_path=Path('/night-approval/plan.json');survey_path=Path('/night-approval/readonly-survey.json')
        plan=json.loads(plan_path.read_bytes())
        if hashlib.sha256(survey_path.read_bytes()).hexdigest()!=plan['survey_sha256']:
            raise ValueError('V2_SURVEY_APPROVAL_SHA_MISMATCH')
        from v2_development_plan import plan as review_plan
        expected=review_plan(json.loads(survey_path.read_bytes()),plan.get('requested_development_mechanisms'))
        if any(plan.get(k)!=v for k,v in expected.items()):raise ValueError('V2_DEVELOPMENT_PLAN_REPLAY_CHANGED')
        names=plan['approved_development_mechanisms']
        if not names:raise ValueError('NO_REVIEWED_V2_DEVELOPMENT_CANDIDATE')
        record.update(approval=plan,source_manifest_sha256=hashlib.sha256(Path('/release/manifest.json').read_bytes()).hexdigest())
        command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/model','--served-model-name','acceptance',
            '--host','127.0.0.1','--port','18937','--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2',
            '--distributed-executor-backend','mp','--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling',
            '--enable-chunked-prefill','--max-num-batched-tokens','1024','--max-model-len','1024','--max-num-seqs','1',
            '--block-size','128','--gpu-memory-utilization','0.8','--seed','42','--trust-remote-code',
            '--worker-extension-cls','v2_development_probe.V2DevelopmentExtension']
        record['command']=command;report()
        server=subprocess.Popen(command,stdout=(root/'http-server.log').open('w'),stderr=subprocess.STDOUT)
        ex=HTTPExecutor('http://127.0.0.1:18937')
        for _ in range(600):
            if server.poll() is not None:raise ValueError('V2_DEVELOPMENT_MODEL_EXITED')
            try:
                with urllib.request.urlopen(ex.base+'/health',timeout=2):break
            except Exception:time.sleep(1)
        else:raise TimeoutError('V2_DEVELOPMENT_MODEL_READY_TIMEOUT')
        def boot(action,**options):return ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,options))
        def send(prompt,logs=False):
            settings=dict(model='acceptance',prompt=prompt,temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True,
                return_token_ids=True,return_tokens_as_token_ids=True)
            if logs:settings['logprobs']=5
            return ex.post('/v1/completions',settings)
        canary='Explain briefly why the sky appears blue.'
        boot('capture_start');send(canary);captured=boot('capture_stop')
        if len(captured)!=2 or len(captured[0])!=1 or [r['tokens'] for r in captured[0]]!=[r['tokens'] for r in captured[1]]:
            raise ValueError('V2_ACTUAL_CANARY_RANK_MISMATCH')
        record['configuration']=ex.collective_rpc('v2_development_prepare',args=(dict(mechanisms=names,canary_tokens=captured[0][0]['tokens']),))
        if sorted(r.get('rank') for r in record['configuration'])!=[0,1] or any(r['status']!='V2_DEVELOPMENT_CONFIGURED' for r in record['configuration']):
            raise ValueError('V2_PREPARE_REFUSED')
        record['installed_workers']=ex.collective_rpc('installed_wheel_origins')
        if (sorted(r.get('rank',-1) for r in record['installed_workers']) != [0,1]
                or any(r.get('status')!='INSTALLED_WHEEL_IMPORTS_PROVEN' for r in record['installed_workers'])):
            raise ValueError('V2_INSTALLED_IMPORTS_UNPROVEN')
        record['status']='SERVING';report()
        from dcatpfi_reference_host.clients import ReferenceProductClient
        from dcatpfi_reference_host.session import ReferenceSession
        from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
        for name in names:
            folder=root/('v2-'+name);folder.mkdir()
            item=dict(mechanism=name,status='RUNNING',qualification_granted=False);record['cases'].append(item);report()
            # +Inf is the 39op stimulus. It may make logprob JSON nonserializable;
            # use the same text/token-only API schema for all its three phases.
            logs=name!='39.output_proxy';prompt='What is seven plus six?'
            baseline=send(prompt,logs);health=send(canary)
            item.update(baseline=baseline,baseline_health=health,logprobs_requested=logs)
            item['permit']=boot('permit',mechanisms=[name],attempt='night-v2-'+name,source_manifest_sha256=record['source_manifest_sha256'])
            client=ReferenceProductClient(ex,FaultConfig(*NAMES[name]),profile=name,operator='product-acceptance',
                run_canary=lambda:send(canary),drain=lambda:None,evidence_root=folder/'reference-evidence')
            session=ReferenceSession({name:client},authorize_operator=lambda uid,action:uid==0)
            try:
                item['capabilities']=client.capabilities()
                item['enable']=session.dispatch(dict(schema='demoncat.product.cli.v1',action='enable',mechanism=name),principal=0)
                save(folder/'result.json',item)
                if item['enable'].get('exit_code')!=0:raise ValueError('V2_ENABLE_REFUSED')
                with client.request():item['fault']=send(prompt,logs)
                client.poll();item['query']=session.dispatch(dict(schema='demoncat.product.cli.v1',action='status'),principal=0)
            except Exception:
                item.update(status='FAILED',error=traceback.format_exc())
            finally:
                if session.active is not None:item['clean']=session.dispatch(dict(schema='demoncat.product.cli.v1',action='disable'),principal=0)
                item['audit']=boot('audit');item['readiness']=client.readiness()
                clean=item.get('clean',{});recovery=clean.get('detach',{}).get('recovery',{})
                zero=len(item['audit'])==2 and all(all(r[k]==0 for k in ('leases','owners','bindings','wrappers')) for r in item['audit'])
                if not zero or item['readiness'].get('recovery_required') or clean.get('exit_code',0)!=0:
                    item['status']='RECOVERY_UNPROVEN';save(folder/'result.json',item);report()
                    raise ValueError('V2_STOP_AFTER_UNPROVEN_RECOVERY')
                item['permit_removed']=boot('remove_permit')
                item['off']=send(prompt,logs);item['health']=send(canary)
                item['off_exact']=request_choices(item['off'])==request_choices(baseline)
                item['health_exact']=request_choices(item['health'])==request_choices(health)
                if 'fault' in item:item['interface_changed']=request_choices(item['fault'])!=request_choices(baseline)
                if item['status']=='RUNNING':
                    passed=item['off_exact'] and item['health_exact'] and all(recovery.get(k)is True for k in ('bytes_restored','resources_zero','canary_exact','restored'))
                    item['status']='DEVELOPMENT_COLLECTED' if passed else 'RECOVERY_UNPROVEN'
                save(folder/'result.json',item);report()
                if client.control is not None:client.control.store.suspend()
                if item['status']=='RECOVERY_UNPROVEN':raise ValueError('V2_OFF_HEALTH_OR_RECOVERY_NOT_EXACT')
        record['status']='DEVELOPMENT_COMPLETE_PENDING_REVIEW';report()
    except Exception:
        record.update(status='FAILED',error=traceback.format_exc());report();raise
    finally:
        if server:
            server.terminate()
            try:server.wait(timeout=45)
            except subprocess.TimeoutExpired:server.kill();server.wait()


if __name__=='__main__':run()
