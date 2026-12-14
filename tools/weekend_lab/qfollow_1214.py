"""Use only named outstanding rows and the same byte-pinned input at each attempt."""
from qkv_1214 import build as initial,launch,sys,json,pack,D
ALLOWED={2,3,6,9,11,12,13,14,15,18,19,20,21,22,26,30,31,37,39,40,41}

def build(model,rev,rows):
    assert rev.startswith('qfollow-') and set(rows)<=ALLOWED and rows and len(rows)==len(set(rows))
    assert 6 not in rows or rows[-1]==6
    old,files,pin=initial(model,'qroles-r5')
    name=old.replace('qroles-r5',rev)
    files['launch.json']=files['launch.json'].replace(old.encode(),name.encode())
    plan=json.loads(files['qkv-site.json'])
    plan['rows']=rows
    files['qkv-site.json']=pack(plan)
    files['qstorage17.py']=(D/'qstorage17.py').read_bytes()
    if rev=='qfollow-r3':
        # Keep a single question. Change the context, not the fault recipe.
        packet=json.loads(files['request.json'])
        packet['prompt']='A blue notebook, a red pencil and a small map. '*4+'Sort integers 91, 17, 63, 4, 28. Answer:'
        files['request.json']=pack(packet)
        single='A blue notebook, a red pencil and a small map. '*420+'Sort integers 91, 17, 63, 4, 28. Answer:'
        files['long-prompt.json']=pack(single)
        old_line=b"req['prompt']=req['prompt']*2"
        assert files['run_window.py'].count(old_line)==1
        files['run_window.py']=files['run_window.py'].replace(old_line,b"req['prompt']=json.loads(Path('long-prompt.json').read_bytes())")
    return name,files,pin

if __name__=='__main__':
    launch(*build(*sys.argv[1:3],[int(i) for i in sys.argv[3].split(',')]))
