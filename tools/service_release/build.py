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


def check_mechanisms(root,commit,artifact,*,tools_commit=None):
    """Only reviewed, commit-bound provenance inputs. No device or experiment archives."""
    for path in ('tools/service_release/mechanism_check.py','tools/service_validation/implementation_map.py',
                 'tools/service_validation/contract_trace.py'):
        check((root/path).read_bytes()==inventory.git(root,'show',(tools_commit or commit)+':'+path),
              'UNCOMMITTED_AUDIT:'+path)
    folder='docs/v1.1-20261206/entry-audit-20261207/'
    inputs=inventory.git(root,'show',commit+':'+folder+'v4-blue-20261214/service20/causal-inputs.json')
    check(sha(inputs)=='8fdd538133a4e3e3fb534e0ea21885b349ee73864ab5709aa3ea4751a96f5e50','UNREVIEWED_CAUSAL_INPUTS')
    source=inventory.git(root,'show',commit+':'+folder+'fault-contracts-41.source.json')
    tmp=artifact.parent.parent
    (tmp/'audit-inputs.json').write_bytes(inputs)
    (tmp/'source.json').write_bytes(source)
    process=subprocess.run([sys.executable,'-B','-I','-S',str(root/'tools/service_release/mechanism_check.py'),
                            str(artifact),'audit-inputs.json','source.json'],cwd=tmp,
                           stdout=subprocess.PIPE,check=True,timeout=90)
    result=json.loads(process.stdout)
    check(result['wheel']==sha(artifact.read_bytes()) and result['inputs']==sha(inputs)
          and result['qualification_granted'] is False,'MECHANISM_ARCHIVE')
    return result


def tool_revision(root,commit,tools_ref):
    """An acceptance revision may change tools but must see the same product."""
    if tools_ref is None:
        return commit
    tools=inventory.commit(root,tools_ref)
    check(not inventory.git(root,'diff','--no-ext-diff','--no-renames','--name-only',
                            commit,tools,'--',*inventory.BUILD_INPUTS,
                            'tools/service_release/build-dependencies.json'),
          'PRODUCT_INPUT_DRIFT')
    return tools


def wheel(root,ref,dest,baseline,*,tools_ref=None):
    commit=inventory.commit(root,ref)
    tools=tool_revision(root,commit,tools_ref)
    check(not dest.exists(),'OUTPUT_EXISTS')
    check(versions()==json.loads(inventory.git(root,'show',commit+':tools/service_release/build-dependencies.json')),
          'BUILD_DEPENDENCIES')
    for helper in ('__init__.py','build.py','gate.py','inventory.py'):
        path='tools/service_release/'+helper
        check(Path(__file__).with_name(helper).read_bytes()==inventory.git(root,'show',tools+':'+path),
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
        provenance=check_mechanisms(root,commit,Path(tmp)/'a'/'dist'/name,tools_commit=tools)
        proof['mechanisms']=dict(sha256=sha(json_bytes(provenance)),source=provenance['original'],
            inputs=provenance['inputs'],functions=len(provenance['functions']),models={
                model:dict(rows=len(rows_),with_variants=sum(bool(x['variants']) for x in rows_),
                           variants=sum(len(x['variants']) for x in rows_))
                for model,rows_ in provenance['models'].items()})
    checkout=inventory.changes(root,commit)
    work=dict(commit=commit,files=checkout,build_input='commit_only',
              scope_counts=dict(Counter(x['disposition'] for x in rows)),
              change_counts=dict(Counter(x['change'] for x in rows)),
              previous_inventory=old_hash,qualification_granted=False)
    result=dict(commit=commit,tools_commit=tools,wheel=name,sha256=sha(raw),clean_builds=2,archive=sha(tree),
                dependencies=proof,build_environment=versions(),verified_sources=proof['scanned'],
                source_inventory=old_hash,working_copy_sha256=sha(json_bytes(work)),
                qualification_granted=False)
    # All checks precede publication into this fresh local output directory.
    dest.mkdir(parents=True,exist_ok=False)
    (dest/name).write_bytes(raw)
    (dest/'mechanisms.json').write_bytes(json_bytes(provenance))
    (dest/'modules.tsv').write_bytes(inventory.tsv(rows))
    (dest/'working-copy.json').write_bytes(json_bytes(work))
    (dest/'build.json').write_bytes(json_bytes(result))
    return result


def main():
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--commit',default='HEAD')
    parser.add_argument('--tools-commit',help='Reviewed build and evidence tools, defaults to product commit')
    parser.add_argument('--inventory',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    baseline=args.inventory.resolve().relative_to(root).as_posix()
    result=wheel(root,args.commit,args.output,baseline,tools_ref=args.tools_commit)
    print(result['wheel'],result['sha256'],result['commit'])


if __name__=='__main__':
    main()
