"""Read-only same-image CANN copies make overlay map/stat identity verifiable.

The host toolkit is never modified. Product mapping/ABI gates stay unchanged.
"""
import json,shlex,subprocess
from pathlib import Path

NAMES=('libascendcl.so','libruntime.so')

def prepare(ctx):
    from kit import sha,save
    c=ctx.c;directory=ctx.root/'mapped-runtime';directory.mkdir(exist_ok=False)
    p,_=ctx.command(['docker','image','inspect','--format','{{.Id}}',c['IMAGE']],label='runtime-image-id')
    image=p.stdout.decode().strip();name=c['SERVICE_NAME']+'-runtime-files'
    code="""import os,json,hashlib,platform
from pathlib import Path
root=Path(os.environ['ASCEND_HOME_PATH']).resolve()
out=[]
for name in ('libascendcl.so','libruntime.so'):
 choices=[root/'lib64'/name,root/(platform.machine()+'-linux')/'lib64'/name]
 path=next((p.resolve() for p in choices if p.is_file()),None)
 assert path is not None and path.is_relative_to('/usr/local/Ascend'), 'CANN_RUNTIME_LIBRARY_MISSING'
 assert path.name==name and path.stat().st_size<1024**3
 out.append(dict(name=name,path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
print(json.dumps(out))
"""
    command='source '+shlex.quote(c['CANN_ENV'])+' && python -c '+shlex.quote(code)
    p,_=ctx.command(['docker','run','--name',name,'--network','none','--label','dcat.task=yellow-kit-runtime-files',
        '--entrypoint','bash',image,'-c',command],label='runtime-image-files')
    rows=json.loads(p.stdout);mounts=[]
    if len(rows)!=2 or sorted(r['name'] for r in rows)!=sorted(NAMES):raise ValueError('KIT_RUNTIME_FILES_REQUIRED')
    for row in rows:
        source=Path(row['path'])
        if not source.is_absolute() or '..' in source.parts or not source.is_relative_to('/usr/local/Ascend') or source.name!=row['name']:
            raise ValueError('KIT_RUNTIME_IMAGE_PATH')
        dest=directory/row['name']
        ctx.command(['docker','cp','-L',name+':'+str(source),dest],label='runtime-copy-'+row['name'])
        if dest.is_symlink() or sha(dest)!=row['sha256'] or dest.stat().st_size!=row['bytes']:raise ValueError('KIT_RUNTIME_IMAGE_COPY_CHANGED')
        row['host_copy']=str(dest);mounts.append((dest,str(source),'ro'))
    save(directory/'manifest.json',dict(image_id=image,files=rows,source_container=name,devices=[],
        purpose='IDENTICAL_BYTES_READ_ONLY_BINDS_FOR_MAP_STAT_IDENTITY',host_toolkit_changed=False))
    return image,mounts
