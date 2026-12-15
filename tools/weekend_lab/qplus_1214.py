"""Run the extracted 7/26 field profile on the exact installed Qwen4 candidate."""
from fieldtrial_1214 import build as previous,launch,controller,RUN,json,pack,sys,OUT,sha,PIN
from pack_qplus17 import build as archive,GROUP,ROOT,io,zipfile

def build(model,rev):
    assert model=='q4' and rev.startswith('qplus-r')
    prior,old=previous('q4','fieldtrial-r2')
    name=prior.replace('fieldtrial-r2',rev)
    z=archive()
    h=sha(z)
    assert (ROOT/'.codex-tmp'/('q4-plus-dev-'+h[:12]+'.zip')).read_bytes()==z
    check=json.loads((OUT/'q4-plus17-install.json').read_bytes())
    assert check['zip_sha256']==h and check['image']==PIN and not check['device']
    prefix='profiles/'+GROUP+'/'
    with zipfile.ZipFile(io.BytesIO(z)) as kit:
        files={k[len(prefix):]:kit.read(k) for k in kit.namelist() if k.startswith(prefix)}
    cmd=json.loads(old['launch.json'])
    path=next(k[:-8] for k in cmd if k.endswith(':/kit:ro'))
    new='/home/dcat-q38-full-20261201/dcat-blue-1214-field-'+h[:16]
    cmd=[k.replace(prior,name).replace(path,new) for k in cmd[:cmd.index('--model')]]
    files.update({'launch.json':pack(cmd+json.loads(files['arguments.json'])),'launch.sh':old['launch.sh'],
        'package.json':pack(dict(sha256=h,profile=GROUP)),'run_window.py':controller(RUN.replace('ROWS','[7,26]'))})
    return name,files
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
