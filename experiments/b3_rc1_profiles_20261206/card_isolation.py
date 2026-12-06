"""Bounded card2/5 isolation; container churn must not stop the test service."""
import datetime,json,pathlib,re,stat,subprocess


def inspect_one(container_id,run=subprocess.run):
    result=run(['docker','inspect',container_id],capture_output=True,text=True,timeout=15)
    if result.returncode==0:
        rows=json.loads(result.stdout)
        if len(rows)!=1 or not rows[0]['Id'].startswith(container_id):
            raise RuntimeError('DOCKER_INSPECTION_IDENTITY_MISMATCH')
        return rows[0]
    if 'No such object: '+container_id not in result.stderr:
        raise RuntimeError('DOCKER_INSPECTION_FAILED:'+result.stderr)
    current=run(['docker','ps','-aq','--no-trunc'],capture_output=True,text=True,timeout=15)
    if current.returncode or any(x.startswith(container_id) for x in current.stdout.split()):
        raise RuntimeError('DOCKER_MISSING_CONTAINER_UNCONFIRMED:'+container_id)
    return None


def isolate(root,own_name):
    def log(**fields):
        with (root/'isolation.jsonl').open('a') as f:
            f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**fields))+'\n')
    listed=subprocess.run(['docker','ps','-q','--no-trunc'],capture_output=True,text=True,timeout=15)
    if listed.returncode:raise RuntimeError('DOCKER_LIST_FAILED:'+listed.stderr)
    for container_id in listed.stdout.split():
        c=inspect_one(container_id)
        if c is None:
            log(event='DISAPPEARED_BEFORE_INSPECTION',container_id=container_id);continue
        if c['Name']=='/'+own_name or not c['State']['Running']:continue
        cards={int(m.group(1)) for d in c['HostConfig'].get('Devices') or []
               if (m:=re.fullmatch('/dev/davinci([0-9]+)',d['PathOnHost']))}
        if not cards.intersection({2,5}):continue
        allowed=bool(cards and cards<={2,5} and re.search(r'(?i)(atk|ttk|^/pt-)',c['Name']))
        if not allowed:
            p=subprocess.run(['docker','top',c['Id'],'-eo','pid'],capture_output=True,text=True,timeout=15)
            if p.returncode:
                current=inspect_one(c['Id'])
                if current is None or not current['State']['Running']:
                    log(event='ENDED_BEFORE_FD_CHECK',name=c['Name']);continue
                raise RuntimeError('UNRELATED_CONTAINER_FD_CHECK_FAILED:'+c['Name'])
            devices={pathlib.Path('/dev/davinci'+str(n)).stat().st_rdev for n in (2,5)}
            holders=[]
            for pid in p.stdout.splitlines()[1:]:
                try:
                    for fd in pathlib.Path('/proc',pid.strip(),'fd').iterdir():
                        try:
                            metadata=fd.stat()
                            if stat.S_ISCHR(metadata.st_mode) and metadata.st_rdev in devices:holders.append(pid.strip())
                        except (FileNotFoundError,ProcessLookupError):pass
                except (FileNotFoundError,ProcessLookupError):pass
            if holders:raise RuntimeError('UNRELATED_CARD_HOLDER_PRESERVED:'+c['Name']+':'+','.join(holders))
            continue
        stopped=subprocess.run(['docker','stop','--time','10',c['Id']],capture_output=True,text=True,timeout=35)
        log(event='STOP_AUTHORIZED_EXCLUSIVE',name=c['Name'],cards=sorted(cards),returncode=stopped.returncode)
        if stopped.returncode:
            current=inspect_one(c['Id'])
            if current is not None and current['State']['Running']:
                raise RuntimeError('AUTHORIZED_CONTAINER_STOP_FAILED:'+c['Name'])
