"""Host helpers for a single explicitly selected offline validation instance."""
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.request

def sha(b):return hashlib.sha256(b).hexdigest()
def read(path):return json.loads(path.read_bytes())
def write(path,obj):
    with path.open('x',encoding='utf8',newline='\n') as f: json.dump(obj,f,sort_keys=True,indent=2,ensure_ascii=False)
def ensure(ok,msg):
    if not ok:raise ValueError(msg)

def verify(root):
    entries={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split()
        p=root/n
        ensure(root.resolve() in p.resolve().parents and not p.is_symlink() and p.is_file() and
               sha(p.read_bytes())==h and n not in entries,'KIT_INTEGRITY:'+n)
        entries[n]=h
    ensure(entries,'EMPTY_KIT')
    ensure(set(entries)=={p.relative_to(root).as_posix() for p in root.rglob('*')
                           if p.is_file() and p!=root/'SHA256SUMS'},'UNLISTED_FILE')
    return sha((root/'SHA256SUMS').read_bytes())

def args_for(src,tp,port,ep):
    argv=read(src/'arguments.json')
    ensure(type(tp)==int and tp>=1 and type(port)==int and 1024<=port<=65535 and type(ep)==bool,'LAUNCH_OPTIONS')
    argv[argv.index('--port')+1]=str(port)
    argv[argv.index('--tensor-parallel-size')+1]=str(tp)
    if ep and '--enable-expert-parallel' not in argv:argv.append('--enable-expert-parallel')
    ensure(('--enable-expert-parallel' in argv)==ep,'EP')
    return argv

def profile(kit,root):
    conf=read(root/'checksums.json')
    matches=[d for d in kit.joinpath('profiles').iterdir() if
         {k:v for k,v in read(d/'checksums.json').items() if k!='arguments.json'}==
         {k:v for k,v in conf.items() if k!='arguments.json'}]
    ensure(len(matches)==1,'PROFILE_NOT_PINNED')
    src=matches[0]
    for n,h in conf.items():
        ensure(Path(n).name==n and not (root/n).is_symlink() and sha((root/n).read_bytes())==h,'DRIFT:'+n)
    argv=read(root/'arguments.json')
    tp=int(argv[argv.index('--tensor-parallel-size')+1])
    port=int(argv[argv.index('--port')+1])
    ensure('arguments.json' in conf and argv==args_for(src,tp,port,'--enable-expert-parallel' in argv),'ARGUMENT_DRIFT')
    return src,port

def mounts(kit,model,evidence,cards,name,existing=False):
    ensure(re.fullmatch('dcat-(q4|v41|v4)-[a-z0-9-]+',name),'NAME')
    ensure(cards and len(set(cards))==len(cards) and min(cards)>=0,'CARDS')
    ensure(model.is_dir() and evidence.exists()==existing and evidence.parent.is_dir(),'FRESH_DIRECTORY_REQUIRED')
    paths=[kit,model,evidence]
    ensure(len(set(paths))==3 and all(a not in b.parents and ':' not in str(a)[len(a.drive):]
           for a in paths for b in paths),'MOUNT_LAYOUT')
    cmd=['--runtime','runc','--name',name,'--network','host','--label','dcat.field18='+name,'--shm-size','8g']
    for d in ['davinci'+str(i) for i in cards]+['davinci_manager','devmm_svm','hisi_hdc']:
        cmd+=['--device','/dev/'+d]
    for m in [str(evidence)+':/evidence',str(kit)+':/kit:ro',str(model)+':/model:ro',
              '/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','/usr/local/dcmi:/usr/local/dcmi:ro',
              '/usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro','/dev/null:/etc/ld.so.preload:ro']:
        cmd+=['-v',m]
    return cmd

def image(ref):
    ensure(ref and not ref.startswith('-'),'IMAGE_REF')
    return subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',ref],text=True).strip()

def free(port):
    with socket.socket() as s:s.bind(('127.0.0.1',port))

def container(root,live=True):
    c=read(root/'field-container.json')
    ensure(re.fullmatch('[0-9a-f]{64}',c['id']),'ID')
    value,=json.loads(subprocess.check_output(['docker','container','inspect',c['id']]))
    ensure(value['Config']['Labels'].get('dcat.field18')==c['name'] and value['Id']==c['id'] and
           value['Image']==c['image'] and any(m['Destination']=='/evidence' and
           m['Source']==str(root.resolve()) for m in value['Mounts']),'WRONG_CONTAINER')
    if live:ensure(value['State']['Running'],'STOPPED')
    return c

def ready(root,port):
    until=time.monotonic()+1800
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic()<until:
        container(root)
        try:
            with opener.open('http://127.0.0.1:'+str(port)+'/health',timeout=5) as r:
                if r.status==200:return
        except OSError:pass
        time.sleep(5)
    raise TimeoutError('NO_HEALTH')
