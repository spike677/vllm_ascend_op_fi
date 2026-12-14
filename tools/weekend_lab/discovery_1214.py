from micro_1214 import prepare,launch,pack,D
from trial_1214 import RUN
import sys,json

DISCOVERY="""    before=generate('base')
    def paused(method,*args):
        assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
        result=rpc(method,*args)
        save(method+'-'+args[0],result)
        assert not any('error' in x for x in result),str([x.get('error') for x in result])
        assert call('/resume',{})['status']=='resumed'
        return result
    ids=paused('census14','start')
    same=generate('observed')
    facts=paused('census14','end')
    assert {r['pid'] for r in ids}=={r['pid'] for r in facts}
    assert all(r['detached'] and r['events'] and r['params'] for r in facts)
    assert before==same==generate('unbound')
    call('/health')
"""
def make(model,rev,extra='',cls='discover_worker.Discovery'):
    name,files=prepare(model,rev,RUN.split('    for mode in')[0]+DISCOVERY+extra)
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--worker-extension-cls')+1]=cls
    files['launch.json']=pack(cmd)
    files['discover_worker.py']=(D/'discover_worker.py').read_bytes()
    return name,files
if __name__=='__main__':launch(*make(sys.argv[1],sys.argv[2]))
