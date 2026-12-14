"""V41 small Engram CPU-offload test. Artificial tokenizer and reduced hash space."""
import json,math,sys
from micro_1214 import prepare,launch,pack,D
from trial_1214 import RUN
from v4_1214 import P,sha

def fixture(rev):
    run=RUN.split('    for mode in')[0]+"""    before=generate('base')
    assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
    results=rpc('component_trial')
    save('components',results)
    assert all(not r['errors'] and r['weights'] and r['cache'] and r['layers'] and r['embedding'] and
               r['embedding'][0][1]['changed']>0 for r in results)
    assert call('/resume',{})['status']=='resumed'
    assert before==generate('restored')
    call('/health')
"""
    name,files=prepare('v41',rev,run)
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--worker-extension-cls')+1]='component_worker.ComponentProbe'
    cmd[cmd.index('--port')+1]=str(19710+int(rev.rsplit('r',1)[-1]))
    cmd.extend(['--engram-config','{"cpu_offload":true,"dp_shared_memory":false}'])
    files['launch.json']=pack(cmd)
    cfg=json.loads(files['config.json'])
    c=cfg['text_config']
    n=4096
    primes=[]
    while len(primes)<24:
        if all(n%d for d in range(2,math.isqrt(n)+1)):primes.append(n)
        n+=1
    c.update(engram_layer_ids=[0],engram_num_embeddings=[sum(primes)],engram_vocab_size=4096,
             engram_compressed_vocab_size=c['vocab_size'])
    q=json.loads(files['quant_model_description.json'])
    item=json.loads((P.parent/'composition-predictions-v3-20261212/deepseek_v41-026.json').read_bytes())['identity']['artifact_metadata']['w4a8']
    e=next(x for x in item['evidence'] if x['path'].endswith('quant_model_description.json'))
    from pathlib import Path
    b=Path(e['path']).read_bytes()
    assert sha(b)==e['sha256']
    # Source layers 1, 2, 20, 21. Layer 1 includes a real Engram slot.
    q={k:v for k,v in q.items() if not k.startswith('layers.0.')}
    for k,v in json.loads(b).items():
        if k.startswith('layers.1.'):q['layers.0.'+k[9:]]=v
    assert q['layers.0.engram.embed.quant_type']=='INT8_SYM'
    files.update({'config.json':pack(cfg),'quant_model_description.json':pack(q),
        'tokenizer_config.json':pack({'tokenizer_class':'PreTrainedTokenizerFast','model_max_length':2048}),
        'tokenizer.json':pack(dict(version='1.0',truncation=None,padding=None,added_tokens=[],normalizer=None,pre_tokenizer=None,post_processor=None,decoder=None,model=dict(type='WordLevel',vocab={'word'+str(i):i for i in range(c['vocab_size'])},unk_token='word0')))})
    for f in ('packed_1214.py','component_worker.py'):files[f]=(D/f).read_bytes()
    return name,files

if __name__=='__main__':launch(*fixture(sys.argv[1]))
