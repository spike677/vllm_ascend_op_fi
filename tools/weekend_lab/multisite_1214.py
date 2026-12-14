"""Rebuild a candidate wheel in memory. The released kit stays immutable."""
import base64, csv, io, hashlib, zipfile
from discovery_1214 import make, launch, pack, sys, json
from freeze_v5 import predict, ROOT, OUT, sha, D

RUN="""    from position_admin import run as administer
    administer(call,rpc,save,generate,json.loads(Path('plan.json').read_bytes()),
               json.loads(Path('recipes.json').read_bytes()),facts,before,trial=True)
"""

def wheel(raw, additions):
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src:
        data = {path:src.read(path) for path in src.namelist()}
    record, = [k for k in data if k.endswith('.dist-info/RECORD')]
    del data[record]
    data.update(additions)
    lines = io.StringIO()
    writer = csv.writer(lines, lineterminator='\n')
    for k,v in sorted(data.items()):
        h = base64.urlsafe_b64encode(hashlib.sha256(v).digest()).rstrip(b'=').decode()
        writer.writerow([k,'sha256='+h,len(v)])
    writer.writerow([record,'',''])
    data[record] = lines.getvalue().encode()
    with zipfile.ZipFile(buf,'w') as dest:
        for k,v in sorted(data.items()):
            dest.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def prepare(model,rev,stage=1):
    if '--start' in sys.argv:
        raise RuntimeError('HISTORICAL_V5_REPLAY_ONLY_USE_PINNED_CHECKOUT_b2957d81c')
    plan,recipes = predict(model,stage)
    assert pack(plan)==(OUT/('prediction-v5-'+str(stage))/(model+'.json')).read_bytes()
    name,files = make(model,rev,RUN,'dcatpfi_tools.position_worker.Experiment')
    del files['discover_worker.py']
    modules = ('position_admin','position_matcher','discover_worker','position_worker','position_dynamic','address_ranges','position_groups','position_products','position_paths')
    additions = {}
    for module in modules:
        path = 'dcatpfi_tools/'+module+'.py'
        additions[path] = (D/'replay_matcher_v51.py' if module=='position_matcher' else ROOT/path).read_bytes()
        compile(additions[path],path,'exec')
        if module in ('position_admin','position_matcher'):
            files[module+'.py'] = additions[path]
    target, = [k for k in files if k.startswith('dcatpfi_b3_candidate-')]
    files[target] = wheel(files[target],additions)
    files['plan.json'] = pack(plan)
    files['recipes.json'] = pack(recipes)
    cmd = json.loads(files['launch.json'])
    image = cmd[cmd.index('--entrypoint')+2]
    assert image.startswith('sha256:') and len(image)==71
    opts = ('export DCAT_IMAGE_DIGEST='+image+' DCAT_POSITION_ADMIN=dummy-tp2 DCAT_POSITION_PLAN=/evidence/plan.json\n')
    files['launch.sh'] = opts.encode()+files['launch.sh']
    compile(files['run_window.py'],'run_window.py','exec')
    return name,files

if __name__=='__main__':
    launch(*prepare(*sys.argv[1:3]))
