"""Official-container runner for the full A3 reference configuration; each stage is a fresh process."""
import argparse
from pathlib import Path
import subprocess
from field_host18 import ensure,free,image,mounts,read,sha,verify,write

IMAGE='quay.io/ascend/vllm-ascend:v0.32.0rc1-a3'
MODEL='/AIdata/JW/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8'

def plan(a):
    kit,model,root=a.kit.resolve(),a.model.resolve(),a.evidence.resolve()
    base=verify(kit/'yellow-kit')
    inc=verify(kit/'increment')
    ensure(a.session.isidentifier() and a.session not in ('offline','plain','tools'),'SESSION')
    step=a.session if a.stage=='rows' else a.stage
    ensure(not (root/step).exists(),'FRESH_STAGE_REQUIRED')
    ensure(a.stage=='rows' or (a.row is None and not a.discover),'OPTIONS')
    ensure(a.row is None or str(a.row) in read(kit/'increment'/'manifest18.json'),'ROW')
    if a.stage!='offline':
        ensure(root.is_dir(),'START_WITH_OFFLINE')
        for prior in ['offline','plain','tools'][:['offline','plain','tools','rows'].index(a.stage)]:
            ensure((root/prior/'PASS').read_text()=='v41','CHECK_'+prior)
    else:ensure(not root.exists(),'NEW_DIRECTORY')
    name=a.name+'-'+step.replace('_','-')
    args=mounts(kit,model,root,list(range(8)),name,existing=a.stage!='offline')
    args[args.index(str(model)+':/model:ro')]=str(model)+':'+MODEL+':ro'
    if a.stage=='offline':
        while '--device' in args:
            i=args.index('--device')
            del args[i:i+2]
    cmd=['docker','run','--pull=never']+args+['-e','PYTHONDONTWRITEBYTECODE=1','-e','HF_HUB_OFFLINE=1',
        '-e','TRANSFORMERS_OFFLINE=1','-e','IMAGE_REF='+a.image,'-e','IMAGE_ID=FIELD_IMAGE',
        '--entrypoint','python',a.image,'-B']
    if a.stage=='rows':
        cmd+=['/kit/increment/site17.py','v41','/evidence',step]
        if a.row is not None:cmd+=['--row',str(a.row)]
        if a.discover:cmd+=['--discover']
    else:cmd+=['/kit/yellow-kit/stage.py','v41',step,'/evidence']
    print('PLAN',name,step,'NO_DEVICE' if a.stage=='offline' else 'TP8 EP8 devices 0-7 port 8020',flush=True)
    if not a.start:return
    ref=image(a.image)
    cmd[cmd.index('IMAGE_ID=FIELD_IMAGE')]='IMAGE_ID='+ref
    if a.stage!='offline':
        free(8020)
        prev=read(root/'field-offline.json')
        ensure((base,inc,ref,str(model))==(prev['kit'],prev['increment'],prev['image'],prev['model']),'NEW_DEPLOYMENT_REQUIRED')
    else:root.mkdir()
    write(root/('field-'+step+'.json'),dict(name=name,kit=base,increment=inc,image=ref,ref=a.image,model=str(model)))
    subprocess.run(cmd,check=True)
    if a.stage=='rows':
        ensure(not (root/step/'STOP_REQUIRED').exists() and not (root/step/'failure.json').exists(),'ISOLATE')
        print('FINISHED',step,sorted(p.name for p in (root/step).glob('row*-result.json')))
    else:ensure((root/step/'PASS').read_text()=='v41','STAGE_FAILED')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['offline','plain','tools','rows'])
    p.add_argument('kit',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('evidence',type=Path)
    p.add_argument('name')
    p.add_argument('--image',default=IMAGE)
    p.add_argument('--session',default='series')
    p.add_argument('--row',type=int)
    p.add_argument('--discover',action='store_true')
    p.add_argument('--start',action='store_true')
    plan(p.parse_args())
