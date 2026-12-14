from micro_1214 import prepare,launch,pack,json,sys
from bundle17 import I
def build(model,rev):
    run="""def run():
    from run17 import run as series
    series(call,save,'MODEL','micro41',2)
""".replace('MODEL',model)
    name,files=prepare(model,rev,run)
    for worker in ['trial_worker.py','trial_worker41.py']:
        files[worker]=(I.parent/'yellow-kit'/worker).read_bytes()
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--port')+1]=str((19760 if model=='v41' else 19770)+int(rev.split('-r')[-1]))
    cmd[cmd.index('--worker-extension-cls')+1]='increment_worker.Extension'
    files['launch.json']=pack(cmd)
    files['launch.sh']=b'export DCAT_INCREMENT=development\n'+files['launch.sh']
    if model=='v41' and rev in ('increment-r1','increment-r2'):
        files['nz17.py']=(__import__('pathlib').Path(__file__).with_name('nz17.py')).read_bytes()
        assert files['launch.sh'].count(b'exec python -P')==1
        files['launch.sh']=files['launch.sh'].replace(b'exec python -P',b'python -B /evidence/nz17.py\nexec python -P')
    if (model,rev) in (('v4','increment-r1'),('v41','increment-r3'),('v41','increment-r4')):
        files['layout17.py']=__import__('pathlib').Path(__file__).with_name('layout17.py').read_bytes()
        files['launch.sh']=files['launch.sh'].replace(b'exec python -P',b'python -B /evidence/layout17.py\nexec python -P')
    for f in I.iterdir():
        if f.suffix in ('.py','.json'):files[f.name]=f.read_bytes()
    return name,files
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
