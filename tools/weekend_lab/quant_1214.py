"""Single W8A8 dev representative, real DeepSeek V2 Lite, stock 0.30, V1."""
from v4_1214 import D,norm,pack,launch,PIN
import json,hashlib

TEST="""def run():
    def invoke(op):
        x=call('/collective_rpc',dict(method='quant_trial',args=[op],timeout=120))
        save(op,x)
        rows=sorted(x['results'],key=lambda row:row['rank'])
        assert [r['rank'] for r in rows]==[0,1]
        return rows
    def generate(key):
        response=call('/v1/completions',dict(model='acceptance',prompt='Sort 91, 17, 63, 4, 28. Reply with the sorted list.',
                      temperature=0,seed=42,max_tokens=4,ignore_eos=True,logprobs=5))
        save(key,response)
        assert response['usage']['completion_tokens']==4
        return hashlib.sha256(json.dumps(response['choices'],sort_keys=True,allow_nan=False).encode()).hexdigest()
    checked=invoke('check')
    before=generate('base')
    try:
        assert all(r['pins']==2 for r in invoke('arm'))
        faulty=generate('fault')
    finally:
        removed=invoke('remove')
    after=generate('restored')
    call('/health')
    assert checked==invoke('check')
    save('comparison',dict(before=before,fault=faulty,after=after,qualification_granted=False))
    assert before==after and all(a['pid']==b['pid'] for a,b in zip(checked,removed))
    for r in removed:
        assert r['pins']==0 and r['counts']==[4,4,0] and not r['failed']
        assert len(r['events'])==4 and all(e['qmm']==1 for e in r['events'])
        assert all(any(all(t['hits']) and not t['alias'] and t['operator'].endswith('::npu_quant_matmul')
                       for t in e['overlaps']) for e in r['events'])
        assert len({e['request'] for e in r['events']})==1
        assert any(e['changed_elements']>0 for e in r['effects'])
    assert removed[0]['events']==removed[1]['events']
"""
def prepare(rev):
    assert rev.isdigit() and int(rev)>3
    from v4_1214 import controller
    old,files=norm()
    name='dcat-blue-1214-quant-isolated-r'+rev
    cmd=json.loads(files['launch.json'])
    cmd=[v.replace(old,name).replace('19701','19702').replace('/home/chenjt/Qwen2.5-7B-Instruct','/home/haoran/models/DeepSeek-V2-Lite-W8A8') for v in cmd]
    cmd[cmd.index('--worker-extension-cls')+1]='quant_worker.Probe'
    cmd+=['--quantization','ascend']
    s=files['launch.sh'].decode()
    s=s[:s.index('export DCAT_B3_AUTHORITY')]+s[s.index('export LD_LIBRARY_PATH'):s.index('python -P /candidate/')]
    s+='''export DCAT_BLUE_TEST=1214-w8a8 PYTHONPATH=/evidence:${PYTHONPATH:-}
cd /tmp
echo "229913ea2a346ccdb571bb3cb23414ca3a0ee1a9455fe88a15a5788bc837cb75  /model/config.json" | sha256sum -c -
exec python -P -m vllm.entrypoints.openai.api_server "$@"
'''
    return name,dict({'launch.json':pack(cmd),'launch.sh':s.encode(),'run_window.py':controller(TEST),
                      'address_ranges.py':(D/'address_ranges.py').read_bytes(),
                      'quant_worker.py':(D/'quant_worker.py').read_bytes()})
if __name__=='__main__':
    import sys
    launch(*prepare(sys.argv[1]),pin=PIN)
