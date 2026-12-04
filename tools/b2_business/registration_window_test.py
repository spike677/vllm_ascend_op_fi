"""One fresh B.2 cycle, existing collectors, exact profile, no qualification grant."""
import argparse,hashlib,json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'validation'))
from dcatpfi_tools.serving_start import HTTPExecutor


def run(entry,python,row,output,mechanism,profile):
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    job=json.loads((root.parent/'source/job.json').read_bytes())
    configured=json.loads((root.parent/'service/configured.json').read_bytes())
    actual=configured[0]['deployment'];capture=None;permit=False
    report=dict(status='STARTED',mechanism=mechanism,implementation_sha256=job['implementation_sha256'],qualification_granted=False)
    def save(): (root/'run.json').write_text(json.dumps(report,indent=2)+'\n')
    ex=HTTPExecutor('http://127.0.0.1:18947')
    def rpc(method,*args):
        result=ex.collective_rpc(method,args=args)
        if not isinstance(result,list) or len(result)!=2:raise ValueError('REGISTRATION_ALL_RANKS_REQUIRED')
        if any(r.get('status')=='REFUSED' for r in result):raise ValueError('REGISTRATION_RPC_REFUSED:'+str(result))
        return result
    def suite(action,**payload):return rpc('demoncat_deployment_control',action,payload,'v2-example')
    def audit():
        rows=suite('audit')
        if sorted(r.get('rank',-1) for r in rows)!=[0,1] or any(any(r.get(k)!=0 for k in ('leases','owners','bindings','wrappers')) for r in rows):
            raise ValueError('REGISTRATION_ALL_RANK_AUDIT_NOT_ZERO')
        return rows
    def boot(action,**options):return rpc('b2_effect',action,options)
    def persistent(action,payload=None):
        if action.startswith('effect_raw_'):return boot(action,**(payload or {}))
        return suite(action,**(payload or {}))
    state=dict(pending=0,uncertain=0)
    def send(prompt,sampling=None):
        settings=dict(temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True)
        if sampling:settings.update(sampling,return_token_ids=True,return_tokens_as_token_ids=True)
        state['pending']+=1
        try:return ex.post('/v1/completions',dict(model='acceptance',prompt=prompt,**settings))
        except BaseException:state['uncertain']+=1;raise
        finally:state['pending']-=1
    try:
        from dcatpfi_tools.serving_config import config_for,descriptors_for,persistent_names
        from demoncat.runtime.vllm_ascend.worker_extension.host import HostAdapter
        from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
        from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient
        from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
        from tools.effect_service_session import ServiceCapture
        from service_profile_plan import plans
        ids=rpc('b2_installed_identity');report['installed']=ids
        if any(r['implementation_runtime_sha256']!=job['runtime_sha256'] for r in ids):raise ValueError('REGISTRATION_INSTALLED_IDENTITY_MISMATCH')
        expected=job['deployment_parameters']
        for key in ('max_model_len','max_num_batched_tokens','max_num_seqs','tp'):
            if actual[key]!=expected[key]:raise ValueError('REGISTRATION_EXACT_PROFILE_REQUIRED:'+key)
        report['selection']=suite('select',mechanism=mechanism)
        config=config_for(mechanism,descriptors_for([mechanism],profile)[mechanism])
        members=sorted([r['worker'] for r in HostAdapter(ex,timeout=120).discover_workers()],key=lambda r:r['rank'])
        report['worker_identity']=members
        if mechanism in persistent_names():
            gate=PersistentIngress(validate_request=lambda request:None if request=={'tokens':4} else 'TEST_RANGE_INVALID',
                drain_backend=lambda **kw:dict(inflight=state['pending']+state['uncertain'],pending_submissions=state['pending'],aborts_completed=state['uncertain']==0))
            def create():return PersistentProductClient(ex,config,operator='v2-example',ingress=gate,
                run_canary=lambda:(_ for _ in ()).throw(AssertionError('AUTOMATIC_CANARY_UNEXPECTED')),
                canary_request={'tokens':4},control_boundary=lambda owner,snapshot:persistent('boundary',dict(owner=owner,snapshot=snapshot)),timeout=120)
        else:
            def create():return ProductClient(ex,config,profile=mechanism,operator='product-acceptance',
                run_canary=lambda:(_ for _ in ()).throw(AssertionError('AUTOMATIC_CANARY_UNEXPECTED')),drain=lambda:None,timeout=120)
        # Keep the negative in this process; no binding may remain before permit.
        from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
        negative=create();report['negative_attach']=negative.attach();report['negative']=product_control_reply(negative.enable)
        if report['negative']['exit_code']!=4:raise ValueError('MISSING_PERMIT_NOT_REJECTED')
        refusals=report['negative'].get('refusals',[])
        codes={r.get('code') for r in refusals}
        if (sorted(r.get('rank',-1) for r in refusals)!=[0,1] or len(codes)!=1
            or not codes<={'ORDINARY_ROUTE_NOT_ACCEPTED_FOR_DEPLOYMENT','EXTERNAL_CURRENT_ACCEPTANCE_PERMIT_REQUIRED','EXTERNAL_V2_CURRENT_ACCEPTANCE_PERMIT_REQUIRED'}):
            raise ValueError('MISSING_PERMIT_REFUSAL_MASKED')
        if negative.bound or negative.enabled or not (negative.recovery or {}).get('resources_zero'):
            raise ValueError('MISSING_PERMIT_ROLLBACK_NOT_PROVEN')
        report['negative_audit']=audit()
        report['permit']=rpc('b2_acceptance_permit',mechanism,'b2-final-'+mechanism,job['implementation_sha256']);permit=True
        if profile=='text_1024_batch8_tokens4':
            from batch_service import validate_single
            prompt='What is seven plus six?';normal=send(prompt);single=create();single.attach();single.enable()
            try:fault=send(prompt);observed=single.status()
            finally:disabled=single.disable();single.detach()
            exclusion=dict(normal=normal,fault=fault,status=observed,disable=disabled,audit=audit())
            validate_single(exclusion)
            (root/'product_batch_canary_negative.json').write_text(json.dumps(exclusion,indent=2)+'\n')
            report['batch_single_negative']=exclusion
        identities=dict(implementation_sha256=job['implementation_sha256'],tool_manifest_sha256=job['tool_manifest_sha256'])
        capture=ServiceCapture(boot,root=root,identities=identities,worker_identity=members,profile=profile,cross_process_only=True)
        # Exact accepted fixed workloads; profile-specific B8/8K plans are
        # supplied by the preparer, not inferred from shortened smoke prompts.
        special=None
        if profile in ('text_1024_batch8_tokens4','text_8192_tokens4'):
            from tools.b2_business.registration_profiles import plan
            special=plan(ex,profile,root.parent/'source')
        report['baseline']=capture.prepare([special] if special else plans(ex,profile,[mechanism]));save()
        if profile=='text_1024_batch8_tokens4':
            from tools.b2_business.registration_profiles import collect_batch
            report['effect']=collect_batch(ex,create,boot,actual=actual,source_sha=job['implementation_sha256'],root=root,questions=special['questions'])
        elif mechanism in persistent_names():
            from tools.effect_persistent_runner import collect
            report['effect']=collect(create=create,rpc=persistent,send=send,actual=actual,source_sha=job['implementation_sha256'],root=root,
                variant=mechanism.removeprefix('external.'),trace=lambda action,**options:rpc('rows_control',action,options))
        elif profile=='vision_deterministic_64_tokens4':
            from tools.effect_visual_runner import run as collect
            report['effect']=collect(ex,create,boot,mechanism=mechanism,actual=actual,source_sha=job['implementation_sha256'],root=root)
        elif profile=='text_1024_tokens16':
            from tools.effect_communication_runner import collect
            report['effect']=collect(ex=ex,client_factory=create,boot=boot,actual=actual,mechanism=mechanism,source_sha=job['implementation_sha256'],root=root)
        else:
            from tools.effect_text_runner import run as collect
            from tools.effect_long_questions import query_prefill
            report['effect']=collect(ex,create,boot,mechanism=mechanism,actual=actual,source_sha=job['implementation_sha256'],root=root,
                sampler=mechanism=='external.row24_exponential_noise',
                questions=special['questions'] if special else query_prefill() if mechanism=='28.fia.query_partition_proxy' else None,
                api_prompt_policy=special.get('api_prompt_scoring') if special else None)
        report['closing']=capture.close();capture=None
        if any(r['status']!='PENDING_CROSS_PROCESS_COMPARISON' for r in report['closing']['results']):raise ValueError('FINAL_MEASUREMENT_REVIEW_FAILED')
        report['final_audit']=audit();report['remove_permit']=suite('cleanup');permit=False
        from control_observation import health
        report['final_health']=health(ex.base)
        report['status']='COLLECTED_AWAIT_FINAL_CHAIN_REVIEW';save()
    except Exception:report.update(status='FAILED',error=traceback.format_exc())
    finally:
        if capture:
            try:report['observer_cleanup']=capture.abort()
            except Exception:report['observer_cleanup_error']=traceback.format_exc()
        if permit:
            try:report['remove_permit']=suite('cleanup')
            except Exception:report['permit_cleanup_error']=traceback.format_exc()
        save()
        (root/'SHA256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()},indent=2)+'\n')
    return 0 if report['status']=='COLLECTED_AWAIT_FINAL_CHAIN_REVIEW' else 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('row',type=int)
    for name in ('entry','python','output','mechanism','profile'):p.add_argument('--'+name,required=True)
    raise SystemExit(run(**vars(p.parse_args())))
