"""Read a source tree by Git object identity, with a separate working-copy delta."""
import csv
import hashlib
import io
from pathlib import Path
import re
import subprocess


ROOTS=('fault_injection','dcatpfi_tools','src','dcatpfi_field','engineering_closure',
       'native_execution_strategy','profiles','reference_host','tools','experiments',
       'tests','setup.py','pyproject.toml','models')
BUILD_INPUTS=('models','pyproject.toml','setup.py','dcatpfi_tools','fault_injection',
              'src/demoncat/runtime/vllm_ascend/worker_extension/__init__.py',
              'src/demoncat/runtime/vllm_ascend/worker_extension/qwen38')
EXTENSIONS=('.py','.pyi','.in','.j2','.jinja','.tmpl','.template','.sh','.ps1','.cpp','.cc',
            '.c','.h','.hpp','.inc','.toml','.cmake','.bat','.cmd')
FROZEN='保留工具，禁止产品导入'
GIT=['git','--work-tree=.','-c','core.bare=false']


def check(cond,reason):
    if not cond:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(root,*args,stdin=None):
    return subprocess.run([*GIT,*args],cwd=root,check=True,input=stdin,stdout=subprocess.PIPE).stdout


def commit(root,ref='HEAD'):
    revision=git(root,'rev-parse','--verify','--end-of-options',ref+'^{commit}').decode().strip()
    check(re.fullmatch('[0-9a-f]{40,64}',revision),'COMMIT')
    return revision


def product_source(name):
    return any(name==p or name.startswith(p+'/') for p in BUILD_INPUTS)


def source_path(entry):
    return ('src/'+entry) if entry.startswith('demoncat/') else entry


def listed(path):
    return (path.endswith(EXTENSIONS) or path.startswith('profiles/') or
            ((product_source(path) or path.startswith('tools/service_release/')) and path.endswith('.json')))


def snapshot(root,revision,baseline):
    check(re.fullmatch('[0-9a-f]{40,64}',revision),'FULL_COMMIT')
    raw=git(root,'show',revision+':'+baseline)
    prior=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')),delimiter='\t'))
    old={r['path']:r for r in prior}
    check(len(prior)==len(old)>0 and any(r['decision']==FROZEN for r in prior),'OLD_INVENTORY')
    tree=git(root,'ls-tree','-rz',revision,'--',*ROOTS)
    refs={}
    for item in tree.split(b'\0'):
        if not item:
            continue
        meta,name=item.split(b'\t',1)
        path=name.decode()
        if listed(path) or path in old:
            mode,kind,key=meta.split()
            check(kind==b'blob' and mode in (b'100644',b'100755'),'SOURCE_TYPE:'+path)
            refs[path]=key
    check(set(refs).issuperset({'setup.py','pyproject.toml'}),'BUILD_ROOTS')
    # Read only the selected source blobs, deduplicated and in bounded batches.
    hashes={}
    keys=sorted(set(refs.values()))
    for off in range(0,len(keys),96):
        subset=keys[off:off+96]
        stream=io.BytesIO(git(root,'cat-file','--batch',stdin=b'\n'.join(subset)+b'\n'))
        for key in subset:
            oid,kind,size=stream.readline().split()
            check(oid==key and kind==b'blob','GIT_OBJECT')
            body=stream.read(int(size))
            check(len(body)==int(size) and stream.read(1)==b'\n','GIT_BLOB')
            hashes[key]=sha(body)
        check(not stream.read(1),'GIT_TRAILER')
    return {k:hashes[v] for k,v in refs.items()},old,sha(raw)


def changes(root,revision):
    rows=[]
    for kind,cmd in (('changed',('diff','--no-renames','--name-only','-z',revision)),
                     ('untracked',('ls-files','-z','--others','--exclude-standard'))):
        for raw in git(root,*cmd,'--',*ROOTS).split(b'\0'):
            if not raw:
                continue
            name=raw.decode()
            if not listed(name):
                continue
            f=root/name
            check(not f.is_symlink() and f.resolve().is_relative_to(root.resolve()), 'WORKTREE_LINK:'+name)
            rows.append(dict(path=name,status=kind,sha256=sha(f.read_bytes()) if f.is_file() else None,
                             product_tree=product_source(name),in_commit=False))
    return rows


def disposition(name):
    """Engineering ownership only. Installed membership comes from the wheel."""
    folder,_,file=name.rpartition('/')
    if name.startswith('tests/'):
        return 'tests'
    if name.startswith('tools/service_release/') or name in ('setup.py','pyproject.toml'):
        return 'build'
    if name.startswith(('experiments/','engineering_closure/','reference_host/')):
        return 'historical'
    if name.startswith('tools/'):
        if file.startswith('test_'):
            return 'tests'
        if file in ('pack18.py','pack_pair17.py','pack_qplus17.py','adapt_q18.py'):
            return 'historical_packaging'
        if file in ('guard_service20.py','service_window20.py','d032_window19.py',
                    'check_atk18.py','card_scan.py','p3_docker_inventory.py'):
            return 'device_orchestration'
        if file in ('service_build_gate.py','build_service20.py','check_squeeze_wheel19.py',
                    'build_discovery.py','build_dedicated.py','static_image.py','verify_install20.py'):
            return 'build'
        if file in ('visual_discovery.py','field_readiness.py','replica_cold.py',
                    'replica_resources.py','projection_manifest.py','artifact_comparison.py'):
            return 'discovery'
        if folder=='tools/service_validation' or folder.startswith('tools/service_validation/'):
            return 'validation'
        if folder.partition('/')[2].partition('/')[0].endswith('_lab'):
            return 'legacy_tools'
        return 'development'
    if name.startswith('dcatpfi_field/'):
        return 'separate_distribution'
    return 'outside_wheel'


def inventory(refs,prior,packaged):
    current=set(packaged)
    check(current<=refs.keys(),'WHEEL_SOURCE_MISSING')
    rows=[]
    # Keep tombstones for blocked imports, even when a legacy file has moved.
    for path in sorted(set(prior)|refs.keys()):
        before=prior.get(path,{})
        sha256=refs.get(path)
        deny=before.get('decision')==FROZEN or path.startswith(
             ('tools/','tests/','experiments/','dcatpfi_field/','engineering_closure/','reference_host/'))
        check(not (path in current and deny),'DEVELOPMENT_FILE:'+path)
        rows.append(dict(path=path,source_sha256=sha256 or '',
                         disposition='product' if path in current else disposition(path),
                         change='removed' if not sha256 else 'new' if not before else
                                'same' if before['source_sha256']==sha256 else 'changed',
                         forbidden=deny,previous_dev_reachable=before.get('dev_reachable')=='Y'))
    return rows


def tsv(rows):
    buf=io.StringIO(newline='')
    out=csv.DictWriter(buf,delimiter='\t',fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    return buf.getvalue().encode('utf-8')
