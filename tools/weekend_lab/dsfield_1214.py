"""Install and run the candidate Yellow V4.1 rows on the original blue micro layout."""
from micro_1214 import prepare,launch,pack,json,sys
from pack_ds17 import prepare as fields,build as archive
from v4_1214 import sha
def build(model,rev):
    assert model=='v41' and rev.startswith('dsfield-r')
    payload="""def run():
    from run17 import run as series
    series(call,save,'v41','micro41',2)
"""
    name,files=prepare(model,rev,payload)
    first,next_set=fields()
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--port')+1]='19784'
    cmd[cmd.index('--worker-extension-cls')+1]='increment_worker.Extension'
    files['launch.json']=pack(cmd)
    files['launch.sh']=b'export DCAT_INCREMENT=development\n'+files['launch.sh']
    for k,v in first.items():
        if k.endswith('.whl') or k in ('control.py','geometry.py','trial_worker.py','trial_worker41.py'):
            assert files.get(k,v)==v
            files[k]=v
    for k,v in next_set.items():
        if k.endswith(('.py','.json')):files[k]=v
    files['package.json']=pack(dict(package_sha256=sha(archive()),files={k:sha(b) for k,b in files.items() if k.endswith(('.whl','.py'))}))
    return name,files
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
