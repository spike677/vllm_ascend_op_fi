"""Launch, run or shut down exactly one private Qwen4 verification instance."""
from field_host18 import args_for,container,ensure,free,image,mounts,profile,read,ready,sha,verify,write
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

IMAGE='quay.io/ascend/vllm-ascend:qwen4-35b-a3b'

def prepare(src,root,argv):
    shutil.copytree(src,root)
    if argv!=read(src/'arguments.json'):
        params=(json.dumps(argv,indent=2)+'\n').encode()
        sums=read(src/'checksums.json')
        write(root/'launch-diff.json',dict(original=read(src/'arguments.json'),actual=argv))
        (root/'arguments.json').write_bytes(params)
        sums['arguments.json']=sha(params)
        (root/'checksums.json').write_bytes(json.dumps(sums,sort_keys=True).encode())

def plan(a):
    kit,model,root=a.kit.resolve(),a.model.resolve(),a.evidence.resolve()
    ensure(a.profile in ('text18','qvision-r1','qbatch-r2','qhccl-r1'),'PROFILE')
    cmd=['docker','run','--pull=never','-d']+mounts(kit,model,root,a.cards,a.name)
    src=kit/'profiles'/a.profile
    pin=verify(kit)
    orig=read(src/'arguments.json')
    port=a.port or int(orig[orig.index('--port')+1])
    args=args_for(src,len(a.cards),port,a.ep)
    cmd+=['-v',str(kit/'native')+':/native:ro','--entrypoint','bash',a.image,'/kit/q4_service17.sh',*args]
    print('PLAN',a.profile,'TP',len(a.cards),'EP',a.ep,'PORT',port,'ROWS',read(src/'qkv-site.json')['rows'],flush=True)
    if not a.start:return
    ref=image(a.image)
    free(port)
    prepare(src,root,args)
    profile(kit,root)
    cid=subprocess.check_output(cmd,text=True).strip()
    write(root/'field-container.json',dict(id=cid,name=a.name,image=ref,ref=a.image,kit=pin))
    print('STARTED',cid,flush=True)
    ready(root,port)
    print('READY',port)

def run(a):
    root,kit=a.evidence.resolve(),a.kit.resolve()
    c=container(root)
    ensure(verify(kit)==c['kit'],'KIT_DRIFT')
    src,port=profile(kit,root)
    ids=read(src/'qkv-site.json')['rows']
    rows=a.row or ids
    ensure(set(rows)<=set(ids) and len(rows)==len(set(rows)),'ROWS')
    call=[sys.executable,'-B','q4_driver17.py',c['id'],str(port)]
    if not (root/'field.json').exists():subprocess.run(call,cwd=root,check=True)
    ensure((root/'inventory.json').exists(),'INVENTORY')
    if a.discover:return
    blocked=[]
    for i in rows:
        d=root/('row-'+str(i))
        ensure(not d.exists(),'FRESH_ROW_REQUIRED:'+str(i))
        profile(kit,root)
        ensure(c==container(root),'CONTAINER')
        subprocess.run(call+['--row',str(i)],cwd=root,check=True)
        if (d/'blocked.json').exists():
            blocked.append(i)
            continue
        ensure(read(d/'result.json')['complete'] is True,'ISOLATE')
    print('FINISHED',rows,'BLOCKED',blocked)

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='action',required=True)
    for action in ['launch','run','stop']:
        s=sub.add_parser(action)
        s.add_argument('evidence',type=Path)
        if action!='stop':s.add_argument('kit',type=Path)
        if action=='launch':
            s.add_argument('model',type=Path)
            s.add_argument('profile')
            s.add_argument('name')
            s.add_argument('cards',nargs='+',type=int)
            s.add_argument('--port',type=int)
            s.add_argument('--image',default=IMAGE)
            s.add_argument('--ep',action='store_true')
            s.add_argument('--start',action='store_true')
        elif action=='run':
            s.add_argument('--row',type=int,action='append')
            s.add_argument('--discover',action='store_true')
    a=p.parse_args()
    if a.action=='launch':plan(a)
    elif a.action=='run':run(a)
    else:
        c=container(a.evidence,live=False)
        subprocess.run(['docker','stop','-t','75',c['id']],check=True)
        print('STOPPED',c['id'])

if __name__=='__main__':main()
