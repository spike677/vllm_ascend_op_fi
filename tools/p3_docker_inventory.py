"""Read each Docker container independently; tolerate only an observed removal race."""
import json
import subprocess


def inspect_listed(ids,run=subprocess.run):
    found=[];vanished=[]
    for cid in ids:
        if not cid or any(c not in '0123456789abcdef' for c in cid):raise ValueError('INVALID_CONTAINER_ID')
        r=run(['docker','inspect',cid],capture_output=True,text=True,timeout=20)
        if r.returncode:
            lines=[line.strip() for line in r.stderr.splitlines() if line.strip()]
            permitted={f'Error: No such object: {cid}',f'Error: No such container: {cid}',
                f'Error response from daemon: No such container: {cid}',f'Error response from daemon: No such object: {cid}'}
            if lines and all(line in permitted for line in lines) and r.stdout.strip() in ('','[]'):
                vanished.append(cid);continue
            raise RuntimeError('DOCKER_INSPECT_FAILED:'+cid+':'+r.stderr[:500])
        items=json.loads(r.stdout)
        if len(items)!=1 or not items[0].get('Id','').startswith(cid):raise ValueError('DOCKER_INSPECT_IDENTITY')
        found.extend(items)
    return found,vanished
