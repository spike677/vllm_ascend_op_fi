"""Download a pinned public COPY layer locally; extract regular Python sources only.

This is source-layer evidence, not a reconstructed or executed image filesystem.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import urllib.error
import urllib.parse
import urllib.request

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('metadata',type=Path)
    parser.add_argument('index',type=int)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    manifest=json.loads((args.metadata/'manifest.json').read_bytes())
    layer=manifest['layers'][args.index]
    assert 0 < layer['size'] < 2*1024**3
    args.output.mkdir(exist_ok=False,parents=True)
    url='https://quay.io/v2/ascend/vllm-ascend/blobs/'+layer['digest']
    try:
        response=urllib.request.urlopen(url,timeout=60)
    except urllib.error.HTTPError as error:
        if error.code!=401:raise
        auth=dict(re.findall(r'(\w+)="([^"]+)"',error.headers['WWW-Authenticate']))
        query=urllib.parse.urlencode({k:v for k,v in auth.items() if k!='realm'})
        with urllib.request.urlopen(auth['realm']+'?'+query,timeout=30) as r:token=json.load(r)['token']
        response=urllib.request.urlopen(urllib.request.Request(url,headers={'Authorization':'Bearer '+token}),timeout=60)
    digest=hashlib.sha256();size=0
    part=args.output/'layer.tar.gz.part'
    with response,part.open('xb') as file:
        while data:=response.read(4*1024**2):
            size+=len(data);assert size<=layer['size']
            digest.update(data);file.write(data)
    assert size==layer['size'] and 'sha256:'+digest.hexdigest()==layer['digest']
    archive=args.output/'layer.tar.gz';part.rename(archive)
    files={};source=args.output/'source';source.mkdir()
    with tarfile.open(archive) as tar:
        for item in tar:
            path=PurePosixPath(item.name)
            if path.is_absolute() or '..' in path.parts or not item.isfile():continue
            if not (item.name.startswith('vllm-workspace/') and path.suffix=='.py' and '.git' not in path.parts):continue
            assert item.size < 8*1024**2
            data=tar.extractfile(item).read();target=source.joinpath(*path.parts)
            if os.name == 'nt':
                target = Path('\\\\?\\' + str(target.resolve()))
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
            files[item.name]=hashlib.sha256(data).hexdigest()
    receipt=dict(layer_index=args.index,layer_digest=layer['digest'],bytes=size,
        python_files=files,image_executed=False,overlay_completeness_proven=False,
        caution='COPY layer only; later image layers may modify these files')
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(layer_index=args.index,bytes=size,python_files=len(files))))

if __name__=='__main__':main()
