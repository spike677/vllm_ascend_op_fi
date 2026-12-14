"""Three transient paths, one service, same explicit audit protocol."""
from more_1214 import RUN,original,launch,D,pack,controller,json,sys

def build(model,rev):
    name,files=original(model,rev)
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--worker-extension-cls')+1]='routing_probe.Paths'
    run=RUN.replace('more_probe.py','routing_probe.py').replace("'more14'","'paths14'")
    run=run.replace('{24:0,2:1,21:2}', '{22:0,3:0,13:0}').replace('(24,2,21)','(22,3,13)')
    files.update({'routing_probe.py':(D/'routing_probe.py').read_bytes(),'launch.json':pack(cmd),
                  'run_window.py':controller(run)})
    compile(files['routing_probe.py'],'worker','exec')
    return name,files

if __name__=='__main__':launch(*build(*sys.argv[1:3]))
