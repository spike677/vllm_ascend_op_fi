"""Formal entry checks plus representative real CLI/HTTP, never installs permits."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path

REPRESENTATIVES={'18.api_half','external.row14_int8_token_post','quant.batch_shared_scale',
    'external.row6_rope_clip4096','external.conv3d_compute_downcast','external.row38_entry_int8'}


def run(entry,python,row,output,mechanism,profile):
    output=Path(output);service=output.parent/'service';ready=json.loads((service/'ready.json').read_bytes())
    if mechanism in ready.get('unavailable',{}):raise ValueError('REGISTERED_MECHANISM_UNAVAILABLE:'+mechanism)
    if mechanism not in ready['business_routes']:raise ValueError('FORMAL_BUSINESS_ROUTE_MISSING')
    if mechanism in REPRESENTATIVES:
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
        injected=False,permit_installed=False,business_route=ready['business_routes'][mechanism],
        show_sha256=hashlib.sha256(p.stdout).hexdigest())
    (output/'run.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('row',type=int)
    for n in ('entry','python','output','mechanism','profile'):p.add_argument('--'+n,required=True)
    print(json.dumps(run(**vars(p.parse_args()))))
