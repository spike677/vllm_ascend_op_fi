"""Isolated B8. The API request is not evidence of a co-scheduled batch."""
from qkv_1214 import build as initial,launch,sys,json,pack,D
def build(model,rev):
    assert rev.startswith('qbatch-')
    old,files,pin=initial(model,'qroles-r5')
    name=old.replace('qroles-r5',rev)
    command=json.loads(files['launch.json'].replace(old.encode(),name.encode()))
    key=command.index('--max-num-seqs')+1
    assert command[key]=='1'
    command[key]='8'
    if rev!='qbatch-r1':command[command.index('--port')+1]='19668'
    files['launch.json']=pack(command)
    plan=json.loads(files['qkv-site.json'])
    plan['rows']=[10]
    files['qkv-site.json']=pack(plan)
    files['qbatch17.py']=(D/'qbatch17.py').read_bytes()
    request=json.loads(files['request.json'])
    inputs=['4, 9, 2','6, 3, 8','7, 2, 1','5, 3, 9','8, 3, 1','9, 6, 4','4, 3, 2','91, 17, 63, 4, 28']
    request['prompt']=['Sort these integers in ascending order: '+v+'. Answer:' for v in inputs]
    files['request.json']=pack(request)
    s=files['run_window.py'].decode()
    start=s.index("        x,=r['choices']")
    end=s.index("    req=json.loads",start)
    s=s[:start]+"""        xs=sorted(r['choices'],key=lambda v:v['index'])
        assert [v['index'] for v in xs]==list(range(8))
        assert all(len(v['logprobs']['tokens'])==4 for v in xs)
        return dict(text=[v['text'] for v in xs],choices=xs)
"""+s[end:]
    compile(s,'run_window.py','exec')
    files['run_window.py']=s.encode()
    return name,files,pin
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
