"""Replay the reviewed 4-then-8 request order and retain both original responses."""
import argparse,json,urllib.request
from pathlib import Path


def run(kit,name,url,output,stage):
    kit,output=Path(kit),Path(output);output.mkdir(parents=True,exist_ok=True)
    entry=next(r for r in json.loads((kit/'screenshot-ready.json').read_bytes())['items'] if r['name']==name)
    for suffix in ('-4','-8',''):
        if (output/(stage+suffix+'.json')).exists():raise FileExistsError('Choose a new output directory; originals already exist')
    replies={}
    for tokens in (4,8):
        body=(kit/'requests'/(name+'-'+str(tokens)+'.json')).read_bytes()
        request=urllib.request.Request(url.rstrip('/')+'/v1/completions',data=body,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=320) as response:raw=response.read()
        # Never overwrite an earlier screenshot's originals.
        with (output/(stage+'-'+str(tokens)+'.json')).open('xb') as f:f.write(raw)
        replies[tokens]=(raw,json.loads(raw))
    raw,result=replies[entry['screenshot_max_tokens']]
    with (output/(stage+'.json')).open('xb') as f:f.write(raw)
    return dict(status=result.get('status','OK'),choices=[{k:c.get(k) for k in ('index','text','finish_reason')} for c in result.get('choices',[])])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--kit',required=True);p.add_argument('--url',default='http://127.0.0.1:18949');p.add_argument('--output',required=True);p.add_argument('--stage',choices=('baseline','fault','restored'),required=True);a=p.parse_args()
    print(json.dumps(run(a.kit,a.name,a.url,a.output,a.stage),ensure_ascii=False,indent=2))
