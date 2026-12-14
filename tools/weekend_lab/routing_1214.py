"""Three transient paths, one service, same explicit audit protocol."""
from more_1214 import RUN,original,launch,D,pack,controller,json,sys

def build(model,rev):
    name,files=original(model,rev)
    if rev=='routing-r3':
        # Distinct BF16 operator-path experiment. Keep the compressed/routed
        # expert geometry, vocabulary, input and all four source layer mappings.
        q=json.loads(files['quant_model_description.json'])
        prefixes=['layers.0.attn.wq_b.']+['layers.3.ffn.shared_experts.w'+str(i)+'.' for i in (1,2,3)]
        for prefix in prefixes:
            assert q[prefix+'weight']=='W8A8_DYNAMIC'
            q[prefix+'weight']='FLOAT'
            for suffix in ('weight_offset','weight_scale'):
                assert q.pop(prefix+suffix)=='W8A8_DYNAMIC'
        files['quant_model_description.json']=pack(q)
        files['path-scope.json']=pack(dict(profile='dummy-bf16-query-and-shared',only=prefixes,
                                           inherits_previous_qualification=False))
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--port')+1]=str((19720 if model=='v41' else 19730)+int(rev.rsplit('-r',1)[1]))
    cmd[cmd.index('--worker-extension-cls')+1]='routing_probe.Paths'
    run=RUN.replace('more_probe.py','routing_probe.py').replace("'more14'","'paths14'")
    run=run.replace('{24:0,2:1,21:2}', '{22:0,3:0,13:0}').replace('(24,2,21)','(22,3,13)')
    if rev=='routing-r3':run=run.replace('for mode in (22,3,13):','for mode in (22,3):')
    files.update({'routing_probe.py':(D/'routing_probe.py').read_bytes(),'launch.json':pack(cmd),
                  'run_window.py':controller(run)})
    compile(files['routing_probe.py'],'worker','exec')
    return name,files

if __name__=='__main__':launch(*build(*sys.argv[1:3]))
