"""One local, non-streamed inference. No control, extension or retry."""
import argparse
import json
import hashlib
import urllib.request
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('family',choices=('v41','v4'))
    ap.add_argument('output',type=Path)
    ap.add_argument('--port',type=int)
    a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    base='http://127.0.0.1:'+str(a.port or (8020 if a.family=='v41' else 19350))
    name='dsv41-w4a8-1017' if a.family=='v41' else 'acceptance'
    hashes={}
    def save(key,b):
        (a.output/key).write_bytes(b)
        hashes[key]=hashlib.sha256(b).hexdigest()
    def call(label,path,payload=None):
        if payload is not None:
            payload=json.dumps(payload).encode()
            save('request.json',payload)
        req=urllib.request.Request(base+path,data=payload,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=300) as res:
            data=res.read()
            save(label+'.raw',data)
            if res.status!=200:raise RuntimeError(label)
            return data
    try:
        call('health','/health')
        models=json.loads(call('models','/v1/models'))['data']
        if name not in {r['id'] for r in models}:raise ValueError('WRONG_SERVED_MODEL')
        resp=json.loads(call('inference','/v1/completions',dict(model=name,prompt='2 + 2 =',seed=42,
            temperature=0,stream=False,max_tokens=4)))
        if not resp.get('choices') or not resp['choices'][0].get('text') or resp['usage']['completion_tokens']<=0:
            raise ValueError('NO_GENERATED_TEXT')
        call('after','/health')
        print('PLAIN_INFERENCE_COMPLETED',name,resp['usage'])
    finally:
        (a.output/'hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')

if __name__=='__main__':main()
