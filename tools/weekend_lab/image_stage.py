"""Pin official manifests, verify the transport mirror and stage one no-device image."""
import sys,json,hashlib,subprocess as sp
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_ca66_v1_no_device import ROOT,remote
P=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
TAGS={'v4':'v0.30.0-a3','v1a':'v0.30.0','v1b':'v0.32.0rc1','v41':'v0.32.0rc1-a3','a5':'v0.30.0.post2-a5'}

def identity(key):
    tag=TAGS[key]
    path=ROOT/'.codex-tmp/framework-image-metadata'/(tag+'-20261212')
    raw=[(path/(n+'.json')).read_bytes() for n in ('index','manifest','config')]
    index,manifest,config=map(json.loads,raw)
    did,arm,cid=['sha256:'+hashlib.sha256(b).hexdigest() for b in raw]
    assert [x['digest'] for x in index['manifests'] if x['platform'].get('os')=='linux' and x['platform'].get('architecture')=='arm64']==[arm]
    assert manifest['config']['digest']==cid and config['architecture']=='arm64' and config['os']=='linux'
    m=json.loads((path/'summary.json').read_bytes())
    assert [m[x] for x in ('index_digest','arm64_manifest_digest','config_id')]==[did,arm,cid]
    assert m['image']=='quay.io/ascend/vllm-ascend:'+tag
    assert m['compressed_layer_bytes']==sum(x['size'] for x in manifest['layers'])
    return m

def start(key):
    m=identity(key)
    base='/home/dcat-q38-full-20261201/weekend-20261211/image-'+key+'-1212'
    mirror='quay.nju.edu.cn'
    digest=m['arm64_manifest_digest']
    remote(f"""import pathlib,shutil,subprocess,urllib.request,hashlib
assert shutil.disk_usage('/home').free>=79*1024**3
assert not any(n.startswith('dcat-') for n in subprocess.check_output(['docker','ps','--format','{{{{.Names}}}}']).decode().splitlines())
url='https://{mirror}/v2/ascend/vllm-ascend/manifests/{digest}'
with urllib.request.urlopen(urllib.request.Request(url,headers={{'Accept':'application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json'}}),timeout=35) as r:
 assert 'sha256:'+hashlib.sha256(r.read()).hexdigest()=='{digest}'
pathlib.Path('{base}').mkdir(exist_ok=False)
""")
    path=P/('image-'+key+'-1212.json')
    path.write_bytes((json.dumps(m,indent=2)+'\n').encode())
    files={'metadata.json':path,'pull.py':ROOT/'tools/weekend_image_pull.py'}
    hashes={n:hashlib.sha256(f.read_bytes()).hexdigest() for n,f in files.items()}
    for n,f in files.items():sp.run(['scp',str(f),'npu-dual:'+base+'/'+n],check=True)
    print(remote(f"""import pathlib,subprocess,hashlib,json
p=pathlib.Path('{base}')
for n,h in {hashes!r}.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h
cmd=['python3',str(p/'pull.py'),str(p/'metadata.json'),str(p),'--registry','{mirror}']
with (p/'controller.log').open('xb') as log:
 child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
(p/'launch.json').write_text(json.dumps(dict(pid=child.pid,cmd=cmd,inputs={hashes!r})))
print(child.pid)
"""))
if __name__=='__main__':start(sys.argv[1])

