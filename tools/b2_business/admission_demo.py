"""Formal entry checks plus representative real CLI/HTTP, never installs permits."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path

REPRESENTATIVES={'18.api_half','external.row14_int8_token_post','quant.batch_shared_scale',
    'external.row6_rope_clip4096','external.conv3d_compute_downcast','external.row38_entry_int8'}

def validate_show(value,mechanism):
    if value.get('exit_code',0)!=0 or value.get('mechanism')!=mechanism:
        raise ValueError('FORMAL_SHOW_BODY_REFUSED')
    session=value.get('session') or {};record=value.get('registration') or {}
    if session.get('mode')!='PRODUCT_REGISTERED' or record.get('implementation_status')!='FORMAL_PASS' or value.get('applicability')!='AVAILABLE':
        raise ValueError('FORMAL_CURRENT_RECORD_REQUIRED')
    candidates=[r for r in session.get('candidates',[]) if r.get('mechanism')==mechanism]
    if len(candidates)!=1 or candidates[0].get('product_qualified') is not True:
        raise ValueError('FORMAL_LIVE_CAPABILITY_REQUIRED')


def _run(entry,python,row,output,mechanism,profile):
    output=Path(output);service=output.parent/'service';ready=json.loads((service/'ready.json').read_bytes())
    if mechanism in ready.get('unavailable',{}):raise ValueError('REGISTERED_MECHANISM_UNAVAILABLE:'+mechanism)
    if mechanism not in ready['product_sockets'] or ready.get('inference_transport')!='DIRECT_VLLM_HTTP':raise ValueError('FORMAL_SINGLE_BUSINESS_ROUTE_MISSING')
    if mechanism in REPRESENTATIVES:
        if (Path(__file__).parent/'equivalence-expected.json').exists():
            from formal_equivalence_demo import run as demo
            return demo(entry,python,row,output,mechanism=mechanism,profile=profile)
        if profile in ('text_1024_batch8_tokens4','text_8192_tokens4','text_1024_tokens16'):
            from profile_demo import run as demo
        else:from ordinary_demo import run as demo
        # Row 0 keeps the smoke request at the qualified four-token size.
        return demo(entry,python,0,output,mechanism=mechanism,profile=profile,ready=service/'ready.json')
    output.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ);env.pop('PYTHONPATH',None)
    env['PATH']=str(Path(entry).parent)+os.pathsep+str(Path(python).parent)+os.pathsep+env.get('PATH','')
    p=subprocess.run([entry,'show '+mechanism],env=env,capture_output=True,timeout=180)
    (output/'show.stdout').write_bytes(p.stdout);(output/'show.stderr').write_bytes(p.stderr)
    if p.returncode:raise ValueError('FORMAL_SHOW_FAILED:'+mechanism)
    from dcatpfi_tools.presentation import read_saved_output
    value=read_saved_output(p.stdout.decode());(output/'show.json').write_text(json.dumps(value,indent=2)+'\n')
    if value.get('exit_code',0)!=0:raise ValueError('FORMAL_SHOW_BODY_REFUSED')
    result=dict(status='PASSED_FORMAL_ENTRY_ONLY',mechanism=mechanism,profile=profile,qualification_source='CURRENT_49_FINAL_CHAINS',
        injected=False,permit_installed=False,business_route=dict(transport=ready['inference_transport'],endpoint=ready['business_api']),
        show_sha256=hashlib.sha256(p.stdout).hexdigest())
    (output/'run.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(entry,python,row,output,mechanism,profile):
    output=Path(output)
    result=_run(entry,python,row,output,mechanism,profile)
    from dcatpfi_tools.presentation import read_saved_output
    show=read_saved_output((output/'show.stdout').read_text())
    validate_show(show,mechanism)
    (output/'show.json').write_text(json.dumps(show,indent=2)+'\n')
    from dcatpfi_tools.service_index import resolve
    control=resolve(mechanism,endpoint='control_status')['socket']
    p=subprocess.run(['curl','--silent','--show-error','--fail','--unix-socket',control,'http://localhost/audit'],capture_output=True,timeout=90)
    (output/'formal-audit.stdout').write_bytes(p.stdout);(output/'formal-audit.stderr').write_bytes(p.stderr)
    if p.returncode:raise ValueError('FORMAL_FINAL_AUDIT_HTTP')
    audit=json.loads(p.stdout)
    if sorted(r['rank'] for r in audit['ranks'])!=[0,1] or any(r[k]!=0 for r in audit['ranks'] for k in ('leases','owners','bindings','wrappers')):raise ValueError('FORMAL_FINAL_RESOURCES')
    if sorted(r['rank'] for r in audit['formal'])!=[0,1] or any(r['permit_present'] for r in audit['formal']):raise ValueError('FORMAL_PERMIT_PRESENT')
    job=json.loads((output.parent/'source/job.json').read_bytes())
    if any(r.get('mode')!='PRODUCT_REGISTERED' or r.get('registry_sha256')!=job['formal_registry_sha256'] for r in audit['formal']):
        raise ValueError('FORMAL_INSTALLED_REGISTRY_CHANGED')
    (output/'formal-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    if mechanism in REPRESENTATIVES and 'equivalence' in result:
        result['audit_zero']=True
        (output/'run.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'SHA256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file() and p.name!='SHA256.json'},indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('row',type=int)
    for n in ('entry','python','output','mechanism','profile'):p.add_argument('--'+n,required=True)
    print(json.dumps(run(**vars(p.parse_args()))))
