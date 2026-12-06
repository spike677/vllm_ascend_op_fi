"""Read the actual deployment identity at an idle acceptance boundary."""
import hashlib,json,pathlib,re,subprocess,urllib.request


def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def group_rows(document,members):
    rows=document.get('results',[])
    if len(rows)!=len(members) or sorted(r.get('rank') for r in rows)!=sorted(members):
        raise ValueError('ENVIRONMENT_GROUP_RANK_SET')
    for r in rows:
        v=r.get('value',{})
        local=v.get('local_rank')
        if r.get('ok') is not True or v.get('members')!=members or type(local) is not int or not 0<=local<len(members) or members[local]!=r['rank']:
            raise ValueError('ENVIRONMENT_ACTUAL_GROUP_MISMATCH')
    return rows


def collect(root):
    root=pathlib.Path(root);config=json.loads((root/'window-config.json').read_bytes());plan=json.loads((root/'plan.json').read_bytes())
    def post(path,body):
        req=urllib.request.Request('http://127.0.0.1:'+str(config['port'])+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=40) as response:return json.load(response)
    from rc1_acceptance_review import audit_zero
    audit=post('/b3/control',dict(action='audit'))
    if not audit_zero(audit,plan['members']):raise ValueError('ENVIRONMENT_REQUIRES_IDLE_CLEAN_BOUNDARY')
    group=post('/collective_rpc',dict(method='demoncat_b3',args=['group',{}],timeout=30))
    actual_group=group_rows(group,plan['members'])
    def command(args):
        p=subprocess.run(args,capture_output=True,text=True,timeout=30)
        return dict(args=args,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
    inspection=command(['docker','inspect',config['container']])
    if inspection['returncode']:raise ValueError('ENVIRONMENT_CONTAINER_MISSING')
    container=json.loads(inspection['stdout'])[0]
    image=container['Image'];launch=json.loads((root/'launch.json').read_bytes())
    if image not in launch:raise ValueError('ENVIRONMENT_IMAGE_CHANGED')
    devices=container['HostConfig']['Devices'];cards=sorted(d['PathOnHost'] for d in devices if pathlib.Path(d['PathOnHost']).name.removeprefix('davinci').isdigit())
    if cards!=['/dev/davinci2','/dev/davinci5']:raise ValueError('ENVIRONMENT_CARDS_CHANGED')
    mounts=[]
    for m in container['Mounts']:
        r={k:m.get(k) for k in ('Source','Destination','RW')}
        path=pathlib.Path(m['Source'])
        if path.is_file() and path.name.endswith('.so'):r['sha256']=sha(path)
        if m['Destination'] in ('/model','/candidate','/baseline','/usr/local/Ascend/driver') and m['RW']:
            raise ValueError('ENVIRONMENT_READONLY_MOUNT_CHANGED')
        mounts.append(r)
    versions={}
    for p in ('/usr/local/Ascend/driver/version.info','/usr/local/Ascend/firmware/version.info'):
        path=pathlib.Path(p)
        versions[p]=dict(sha256=sha(path),text=path.read_text()) if path.is_file() else dict(status='NOT_PRESENT')
    npu=command(['npu-smi','info'])
    if npu['returncode']:raise ValueError('ENVIRONMENT_NPU_IDENTITY_UNAVAILABLE')
    board=[command(['npu-smi','info','-t','board','-i',str(card),'-c','0']) for card in (2,5)]
    native={};shell=(root/'launch.sh').read_text()
    for kind in ('NATIVE','HCCL'):
        target=re.search(r'^export DCAT_B3_'+kind+r'_LIBRARY=(\S+)$',shell,re.M).group(1)
        expected=re.search(r'^export DCAT_B3_'+kind+r'_SHA256=([0-9a-f]{64})$',shell,re.M).group(1)
        mount=next(m for m in mounts if target.startswith(m['Destination'].rstrip('/')+'/'))
        host=pathlib.Path(mount['Source'])/target[len(mount['Destination'])+1:]
        actual=sha(host)
        if actual!=expected:raise ValueError('ENVIRONMENT_NATIVE_BYTES_CHANGED:'+kind)
        native[kind]=dict(container_path=target,host_path=str(host),sha256=actual)
    return dict(schema='dcat.b3.actual-environment.v1',source_manifest_sha256=config['source_manifest_sha256'],image=image,
                container=config['container'],mounts=mounts,devices=devices,versions=versions,npu_info=npu,board=board,
                actual_group=actual_group,group_rpc=group,idle_audit=audit,native=native,qualification_granted=False)


if __name__=='__main__':
    import sys
    result=collect(sys.argv[1]);pathlib.Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status='ENVIRONMENT_CAPTURED',image=result['image'],members=result['actual_group'][0]['value']['members'])))
