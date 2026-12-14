"""Read-only field preflight. No launch, qualification or mutation of a running worker."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path

IMAGE='quay.io/ascend/vllm-ascend:qwen4-35b-a3b'
PIN='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
BLUE_MODEL='cac49aa8fbd2fbfb520a6346bba150b469100e5261bd783b82bff72afeae3e3d'

def require(condition,reason):
    if not condition:raise ValueError(reason)

def digest(data):return hashlib.sha256(data).hexdigest()
def canonical(data):return json.dumps(data,sort_keys=True).encode()

def artifacts(root):
    files={}
    require(root.is_dir() and not root.is_symlink(),'MODEL_DIRECTORY')
    for p in sorted(root.rglob('*')):
        require(not p.is_symlink(),'LINKED_ARTIFACT')
        if not p.is_file():continue
        h=hashlib.sha256()
        before=p.stat()
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
        after=p.stat()
        require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
                (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'MODEL_CHANGED_DURING_HASH')
        files[p.relative_to(root).as_posix()]=dict(bytes=before.st_size,sha256=h.hexdigest())
    require('config.json' in files and any(f.endswith('.safetensors') and files[f]['bytes'] for f in files),'MODEL_INCOMPLETE')
    return digest(canonical(files))

def options(argv):
    def one(names,default=None):
        hits=[]
        for i,x in enumerate(argv):
            key,eq,val=x.partition('=')
            if key not in names:continue
            if not eq:require(i+1<len(argv),'OPTION_MISSING')
            hits.append(val if eq else argv[i+1])
        require(len(hits)<=1,'DUPLICATE_OPTION')
        return hits[0] if hits else default
    tp=int(one(('--tensor-parallel-size','-tp'),'1'))
    require(tp>0,'INVALID_TP')
    require(not any(x.startswith(('--enable-expert-parallel=','--no-enable-expert-parallel=')) for x in argv),'EP_SYNTAX')
    ep=[x for x in argv if x in ('--enable-expert-parallel','--no-enable-expert-parallel')]
    require(len(ep)<=1,'DUPLICATE_EP')
    return dict(tp=tp,ep=ep==['--enable-expert-parallel'],model=one(('--model',)),
        port=one(('--port',)),host=one(('--host',)),eager='--enforce-eager' in argv,quantization=one(('--quantization','-q')),
        max_len=one(('--max-model-len',)),max_seqs=one(('--max-num-seqs',)),
        extension=one(('--worker-extension-cls',)),argv_sha256=digest(canonical(argv)))

def inspect_state(container,tag,argv,devices,model_sha):
    require(container['State']['Running'],'NOT_RUNNING')
    opts=options(argv)
    require(container['Image']==tag['Id']==PIN,'IMAGE_ID_MISMATCH')
    require(container['Config']['Image'] in (IMAGE,PIN),'IMAGE_REFERENCE')
    require(opts['model'] and opts['model'].startswith('/'),'MODEL_ARG')
    require(len(devices)>=opts['tp'] and len(set(devices))==len(devices),'DEVICES')
    require(re.fullmatch('[0-9a-f]{64}',model_sha),'MODEL_DIGEST')
    return dict(container_id=container['Id'],started=container['State']['StartedAt'],
        expected_tag=IMAGE,launch_ref=container['Config']['Image'],image=PIN,devices=sorted(devices),launch=opts,model_artifact_manifest_sha256=model_sha,
        matches_blue_artifacts=model_sha==BLUE_MODEL,qualification_granted=False)

def crosscheck(host,workers,approved):
    require(host==approved['host'],'DEPLOYMENT_CHANGED')
    opts=host['launch']
    ranks=sorted(workers,key=lambda w:w['rank'])
    require([x['rank'] for x in ranks]==list(range(opts['tp'])),'RANKS')
    require(len({x['pid'] for x in ranks})==len(ranks),'WORKER_PID')
    for w in ranks:
        require(w['tp']==list(range(opts['tp'])) and w['tp_rank']==w['rank'] and
                w['ep_enabled'] is opts['ep'] and w['ep']==(w['tp'] if opts['ep'] else [w['rank']]),'GROUPS')
        require(w['model_artifact_manifest_sha256']==host['model_artifact_manifest_sha256'],'MODEL_ID')
        require(w['hardware'] and w['device'] in host['devices'] and w['idle'] is True,'NOT_IDLE_OR_DEVICE')
    require(len(set(w['device'] for w in ranks))==len(ranks),'DUPLICATE_DEVICE')
    require(ranks==approved['workers'],'WORKER_CHANGED')
    return dict(identity_verified=True,qualification_granted=False)

def associate(rows,pids,smi):
    table={}
    for line in smi.splitlines():
        parts=[x.strip() for x in line.split('|')]
        if len(parts)<5 or not parts[2].isdigit():continue
        fields=parts[1].split()
        if len(fields)!=2 or not all(x.isdigit() for x in fields):continue
        table.setdefault(int(parts[2]),[]).append('/dev/davinci'+fields[0])
    resolved=[]
    for row in rows:
        hosts=[p for p,v in pids.items() if v==row['pid']]
        require(len(hosts)==1 and len(table.get(hosts[0],[]))==1,'AMBIGUOUS_DEVICE')
        resolved.append(dict(row,host_pid=hosts[0],device=table[hosts[0]][0]))
    return sorted(resolved,key=lambda x:x['rank'])

def resolve_workers(host,rows):
    container_id=host['container_id']
    require(re.fullmatch('[0-9a-f]{64}',container_id),'CONTAINER_ID')
    ps=subprocess.check_output(['docker','top',container_id,'-eo','pid'],timeout=30)
    pids={}
    for line in ps.splitlines()[1:]:
        pid=int(line.strip())
        try:status=Path('/proc',str(pid),'status').read_text()
        except FileNotFoundError:continue
        for item in status.splitlines():
            if item.startswith('NSpid:'):pids[pid]=int(item.split()[-1])
    smi=subprocess.check_output(['npu-smi','info'],timeout=30).decode()
    return associate(rows,pids,smi)

def collect(name):
    require(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*',name),'CONTAINER_NAME')
    def inspect(kind,arg):
        item,=json.loads(subprocess.check_output(['docker',kind,'inspect',arg],timeout=30))
        return item
    c=inspect('container',name)
    # Blue launch pins an image ID directly. Resolve the tag only for a named launch.
    ref=c['Config']['Image']
    require(ref in (IMAGE,PIN),'IMAGE_REFERENCE')
    tag=inspect('image',ref)
    require(c['State']['Running'] and c['Image']==tag['Id']==PIN,'IMAGE_OR_STATE')
    dev=[x['PathOnHost'] for x in c['HostConfig']['Devices'] or [] if re.fullmatch('/dev/davinci[0-9]+',x['PathOnHost'])]
    def launch():
        # Read only the API server's arguments. Return a digest and allowlisted flags.
        rows=subprocess.check_output(['docker','top',c['Id'],'-eo','pid'],timeout=30).splitlines()[1:]
        found=[]
        for row in rows:
            pid=int(row.strip())
            try:data=Path('/proc',str(pid),'cmdline').read_bytes()
            except FileNotFoundError:continue
            args=[x.decode() for x in data.rstrip(b'\x00').split(b'\x00')]
            if 'vllm.entrypoints.openai.api_server' in args and '-m' in args and 'python' in Path(args[0]).name:
                found.append((pid,args))
        require(len(found)==1,'API_PROCESS_AMBIGUOUS')
        return found[0]
    pid,args=launch()
    model=options(args)['model']
    mounts=[m for m in c['Mounts'] if m['Destination']==model and m['Type']=='bind' and not m['RW']]
    require(len(mounts)==1,'READ_ONLY_MODEL_MOUNT_REQUIRED')
    h=artifacts(Path(mounts[0]['Source']))
    after=inspect('container',name)
    require((pid,args)==launch() and c['Id']==after['Id'] and c['State']['StartedAt']==after['State']['StartedAt'],'RESTARTED')
    return dict(inspect_state(after,tag,args,dev,h),api_pid=pid)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('container')
    args=parser.parse_args()
    print(json.dumps(dict(host=collect(args.container),worker_check='PENDING',qualification_granted=False),indent=2))
