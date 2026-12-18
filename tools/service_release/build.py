"""Rebuild an internal service wheel twice from one commit and check all shipped files.

The developer tree, prior wheels, model payloads and experiment kits are not
build inputs. Keep the working-copy audit separate from the Git source set.
"""
from collections import Counter
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from zipfile import ZipFile

from . import inventory
from .gate import verify
from .inventory import check, sha


def compile_wheel(tree,root):
    with tarfile.open(fileobj=io.BytesIO(tree),mode='r:') as src:
        check(all(member.isfile() or member.isdir() for member in src),'UNEXPECTED_SOURCE')
        src.extractall(root, filter='data')
    env={k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','PIP_'))}
    env.update(SOURCE_DATE_EPOCH='1704067200',PYTHONHASHSEED='0',
               PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_INDEX='1')
    subprocess.run([sys.executable,'-I','-B','-m','pip','wheel','--no-deps','--no-index',
                    '--no-build-isolation','--no-cache-dir','--wheel-dir','dist','.'],
                    cwd=root,env=env,check=True,stdout=subprocess.PIPE)
    path,=(root/'dist').glob('*.whl')
    return path.name,path.read_bytes()


def versions():
    from importlib.metadata import version
    return dict(python=sys.version.split()[0],**{k:version(k) for k in ('pip','wheel','setuptools')})


def json_bytes(payload):
    return (json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()


def wheel(root,ref,dest,baseline):
    commit=inventory.commit(root,ref)
    check(not dest.exists(),'OUTPUT_EXISTS')
    check(versions()==json.loads(inventory.git(root,'show',commit+':tools/service_release/build-dependencies.json')),
          'BUILD_DEPENDENCIES')
    for helper in ('__init__.py','build.py','gate.py','inventory.py'):
        path='tools/service_release/'+helper
        check(Path(__file__).with_name(helper).read_bytes()==inventory.git(root,'show',commit+':'+path),
              'UNCOMMITTED_BUILDER:'+path)
    blobs,prior,old_hash=inventory.snapshot(root,commit,baseline)
    tree=inventory.git(root,'archive','--format=tar',commit,'--',*inventory.BUILD_INPUTS)
    with tempfile.TemporaryDirectory() as tmp:
        first=compile_wheel(tree,Path(tmp)/'a')
        second=compile_wheel(tree,Path(tmp)/'b')
        check(first==second,'BUILD_MISMATCH')
    name,raw=first
    with ZipFile(io.BytesIO(raw)) as archive:
        rows,proof=verify(archive,blobs,prior)
    checkout=inventory.changes(root,commit)
    work=dict(commit=commit,files=checkout,build_input='commit_only',
              scope_counts=dict(Counter(x['disposition'] for x in rows)),
              change_counts=dict(Counter(x['change'] for x in rows)),
              previous_inventory=old_hash,qualification_granted=False)
    result=dict(commit=commit,wheel=name,sha256=sha(raw),clean_builds=2,archive=sha(tree),
                dependencies=proof,build_environment=versions(),verified_sources=proof['scanned'],
                source_inventory=old_hash,working_copy_sha256=sha(json_bytes(work)),
                qualification_granted=False)
    # All checks precede publication into this fresh local output directory.
    dest.mkdir(parents=True,exist_ok=False)
    (dest/name).write_bytes(raw)
    (dest/'modules.tsv').write_bytes(inventory.tsv(rows))
    (dest/'working-copy.json').write_bytes(json_bytes(work))
    (dest/'build.json').write_bytes(json_bytes(result))
    return result


def main():
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--commit',default='HEAD')
    parser.add_argument('--inventory',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    baseline=args.inventory.resolve().relative_to(root).as_posix()
    result=wheel(root,args.commit,args.output,baseline)
    print(result['wheel'],result['sha256'],result['commit'])


if __name__=='__main__':
    main()
