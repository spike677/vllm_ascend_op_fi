"""Replay checked text, image, B8 and long requests in 4-then-8 order."""
import argparse,hashlib,json,time,urllib.request,uuid
from pathlib import Path


def run(kit,name,url,output,stage):
    kit,output=Path(kit),Path(output);output.mkdir(parents=True,exist_ok=True)
    entry=next(r for r in json.loads((kit/'screenshot-ready.json').read_bytes())['items'] if r['name']==name)
    if entry['status']!='PASSED':raise ValueError('ITEM_NOT_SCREENSHOT_READY')
    if any(output.glob(stage+'*.json')):
        raise FileExistsError('Use a new output directory; originals already exist')
    requests={}
    for tokens in (4,8):
        raw=(kit/'requests'/(name+'-'+str(tokens)+'.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=entry['sequence_sha256'][str(tokens)]:raise ValueError('REQUEST_SHA_MISMATCH')
        body=json.loads(raw)
        if body['max_tokens']!=tokens or body['seed']!=42:raise ValueError('REQUEST_ORDER_OR_SEED_CHANGED')
        requests[tokens]=body
    endpoint=entry.get('endpoint','/v1/completions')
    if endpoint not in ('/v1/completions','/v1/chat/completions'):raise ValueError('UNREVIEWED_ENDPOINT')
    replies={}
    for tokens,body in requests.items():
        body['request_id']='screen-'+uuid.uuid4().hex
        if endpoint=='/v1/chat/completions':
            reset=urllib.request.Request(url.rstrip('/')+'/reset_encoder_cache',data=b'{}',headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(reset,timeout=30) as response:
                reset_raw=response.read();reset_status=response.status
            if reset_status!=200:raise RuntimeError('ENCODER_CACHE_RESET_FAILED')
            with (output/(stage+'-'+str(tokens)+'-cache.json')).open('x',encoding='utf8') as f:
                json.dump(dict(status=reset_status,response=reset_raw.decode()),f)
        with (output/(stage+'-'+str(tokens)+'.request.json')).open('x',encoding='utf8') as f:json.dump(body,f,ensure_ascii=False)
        request=urllib.request.Request(url.rstrip('/')+endpoint,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        started=time.monotonic()
        with urllib.request.urlopen(request,timeout=320) as response:raw=response.read()
        with (output/(stage+'-'+str(tokens)+'.json')).open('xb') as f:f.write(raw)
        with (output/(stage+'-'+str(tokens)+'.receipt.json')).open('x',encoding='utf8') as f:
            json.dump(dict(seconds=time.monotonic()-started,sha256=hashlib.sha256(raw).hexdigest(),endpoint=endpoint),f)
        replies[tokens]=(raw,json.loads(raw))
    raw,result=replies[entry['screenshot_max_tokens']]
    with (output/(stage+'.json')).open('xb') as f:f.write(raw)
    choices=sorted(result.get('choices',[]),key=lambda c:c['index'])
    return dict(status=result.get('status','OK'),choices=[dict(index=c['index'],text=c.get('text',c.get('message',{}).get('content')),finish_reason=c.get('finish_reason')) for c in choices])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--kit',required=True);p.add_argument('--url',required=True)
    p.add_argument('--output',required=True);p.add_argument('--stage',choices=('baseline','fault','restored'),required=True);a=p.parse_args()
    print(json.dumps(run(a.kit,a.name,a.url,a.output,a.stage),ensure_ascii=False,indent=2))
