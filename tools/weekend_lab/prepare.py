import sys,json,hashlib,subprocess as sp,shutil,base64,tarfile,io
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from prepare_ca66_v1_no_device import remote,ROOT
def upload(name,files,*,stage=False):
    assert name.startswith('dcat-blue-') and name.replace('-','').isalnum()
    path='/home/dcat-q38-full-20261201/'+name
    files['input.json']=json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in files.items()}).encode()
    buf=io.BytesIO()
    with tarfile.open(mode='w:gz',fileobj=buf) as t:
        for f,raw in files.items():
            assert Path(f).name==f
            m=tarfile.TarInfo(f);m.size=len(raw);t.addfile(m,io.BytesIO(raw))
    print(remote("""import os,subprocess,tarfile,io,base64,shutil
assert shutil.disk_usage('/home').free>=10*1024**3
os.mkdir(%r,0o700)
os.chdir(%r)
with tarfile.open(mode='r:gz',fileobj=io.BytesIO(base64.b64decode(%r))) as t:
 for m in t:
  assert m.name==os.path.basename(m.name) and m.isfile()
  open(m.name,'xb').write(t.extractfile(m).read())
if %r:print('staged')
else:print(subprocess.Popen(['python3','run_window.py'],stdin=subprocess.DEVNULL,stdout=open('controller.log','wb'),stderr=subprocess.STDOUT,start_new_session=True).pid)
"""%(path,path,base64.b64encode(buf.getvalue()).decode(),stage)))
def plan(name,w):
    original=ROOT/f'.codex-tmp/p3-live-20261210/{w}/originals/{w}'
    files={k:(original/k).read_bytes() for k in ('validation.json','launch.sh')}
    files['p3_live_checks.py']=(D.parent/'p3_live_checks.py').read_bytes()
    files.update({k:(D/k).read_bytes() for k in ('blue_server.py','blue_worker.py','role_trials.py','run_window.py','lab_registry.py','lab_sampler.py')})
    cmd=json.loads((original/'launch.json').read_bytes())
    path='/home/dcat-q38-full-20261201/'+name
    cmd[cmd.index('--name')+1]=name
    cmd[2:2]=['--cidfile',path+'/container.id']
    cmd[next(i for i,v in enumerate(cmd) if v.endswith(':/evidence'))]=path+':/evidence'
    cmd[next(i for i,v in enumerate(cmd) if v.endswith(':/candidate:ro'))]='/home/dcat-q38-full-20261201/p3-core-misdirect-effect-20261212-daily-install-r3/candidate:/candidate:ro'
    port={'dcat-blue-glm-1212-g3':'19642','dcat-blue-q4-1212-router':'19641','dcat-blue-q4-1212-s2':'19633','dcat-blue-glm-1212-g2':'19634'}.get(name,'19632')
    cmd[cmd.index('--port')+1]=port
    files['launch.sh']=files['launch.sh'].replace(b'DCAT_B3_PORT=19596',b'DCAT_B3_PORT='+port.encode()).replace(b'exec python -P -m dcatpfi_tools.b3_serve',b'export PYTHONPATH=/evidence:${PYTHONPATH:-}\nexec python -P -m blue_server --blue-state-trial')
    files['launch.json']=json.dumps(cmd,indent=2).encode()
    return files
def sample(name):
    files=plan(name,'w94')
    files['launch.sh']=files['launch.sh'].replace(b'--blue-state-trial',b'--blue-glm-sampling')
    orig=ROOT/'.codex-tmp/p3-live-20261210/w94/originals/w94'
    for f in ('model-selection.json','rope8k-tokenize-request.json'):
        files[f]=(orig/f).read_bytes()
    files['validation.json']=(orig/'validation-before-model-tokenizer.json').read_bytes()
    files['plan.json']=json.dumps(dict(rows=[dict(internal_name='generic.logits.'+n,role='decoder.logits') for n in ('random','inf','nan')])).encode()
    return files

if __name__=='__main__':
    if sys.argv[1:]==['--blue-glm-sampling','g2']:
        name='dcat-blue-glm-1212-g2'
        upload(name,sample(name))
        sys.exit(0)
    assert sys.argv[1:] in (['--blue-state-trial','s1'],['--blue-state-trial','s2'])
    name='dcat-blue-q4-1212-'+sys.argv[2]
    upload(name,plan(name,'w69'))
