"""Rebuild a reviewed acceptance client and reconcile a sealed wheel without changing either."""
import ast
import csv
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import zipfile

from . import build_paired_accept, gate, inventory
from .inventory import check, sha


# W3 -> W4 changes only the rejected development namespaces. Verify BOTH
# builders by exact bytes and still require the rebuilt zipapp to match its receipt.
REPLAY_BUILDERS = {
    ('801c4e465b7c4ab3e455c9cd6973d4109d5ab18f0ea4790c8967b3164bdd66bb',
     'd33f0874d8d54bab99c83405df5e9103312c04bf9caeed9d82afd0e30c3599c8'),
}


def _pinned(path, digest):
    data=path.read_bytes()
    check(sha(data)==digest,'CHECKSUM:'+path.name)
    return data


def _file(root, revision, name):
    check(re.fullmatch(r'[a-zA-Z0-9_/.-]+',name) and
          all(p not in ('','.','..') for p in name.split('/')),'SOURCE_PATH')
    return inventory.git(root,'show',revision+':'+name)


def reproduce(root, revision, receipt):
    """Trust only the supplied receipt digest and commit. Do not import historical modules."""
    expected=receipt['client']
    check(expected['product_included'] is False and not expected['qualification_granted'],'CLIENT_SCOPE')
    builder='tools/service_release/build_paired_accept.py'
    archived=receipt['tools'][builder]
    current=sha(Path(build_paired_accept.__file__).read_bytes())
    check(current==archived or (archived,current) in REPLAY_BUILDERS,'CLIENT_BUILDER')
    for name,digest in receipt['tools'].items():
        check(sha(_file(root,revision,name))==digest,'REVIEW_TOOL:'+name)
    generated={'__main__.py','tools/__init__.py','tools/service_validation/__init__.py'}
    sources=expected['sources']
    check(generated<=sources.keys(),'CLIENT_LAYOUT')
    dynamic={}
    with TemporaryDirectory() as temp:
        src=Path(temp)/'inputs'
        src.mkdir()
        for name in sorted(sources.keys()-generated):
            check(re.fullmatch(r'tools/service_validation/[a-zA-Z0-9_]+\.py',name),'CLIENT_PATH')
            raw=_file(root,revision,name)
            check(sha(raw)==sources[name],'CLIENT_SOURCE:'+name)
            (src/Path(name).name).write_bytes(raw)
            for target,_,late in gate.references(build_paired_accept.PACKAGE,ast.parse(raw)):
                check((target.split('.')[0]=='tools' or not gate.development(target.split('.')[0])) and
                      (not target.startswith('tools.') or target==build_paired_accept.PACKAGE or
                       target.startswith(build_paired_accept.PACKAGE+'.')),'CLIENT_IMPORT:'+target)
                if late:
                    dynamic.setdefault(name,[]).append(target)
        check(not dynamic,'CLIENT_DYNAMIC_REVIEW')
        path=Path(temp)/'review.pyz'
        actual=build_paired_accept.build(src,path)
        check(actual==expected,'CLIENT_CONTENT')
        with zipfile.ZipFile(path) as z:
            check(len(z.namelist())==len(sources)+1 and json.loads(z.read('FILES.json'))==sources
                  and all(sha(z.read(k))==v for k,v in sources.items()),'CLIENT_MANIFEST')
    return dict(commit=revision,sha256=actual['sha256'],files=len(sources),generated=sorted(generated),
                review_tools=len(receipt['tools']),dynamic_imports=dynamic,product_included=False)


def changed_sources(root, build_commit, current):
    """The original build gate already checked the unchanged files."""
    inventory.git(root,'merge-base','--is-ancestor',build_commit,current)
    delta=inventory.git(root,'diff','--no-renames','--name-only','-z',build_commit,current,
                        '--',*inventory.ROOTS)
    return [p.decode('utf8') for p in delta.split(b'\0') if p]


def compare(root, build, module_data, current, client, sealed):
    """Reconcile changes against the old list. Never accept runtime changes by similarity."""
    rows=list(csv.DictReader(io.StringIO(module_data.decode('utf8')),delimiter='\t'))
    prior={r['path']:r for r in rows}
    check(len(prior)==len(rows)==build['dependencies']['inventory'],'SOURCE_ROWS')
    changes=set(changed_sources(root,build['commit'],current))
    visible=set(client['client']['sources'])
    # A file can have changed for the client and then returned to its wheel-era bytes.
    changes.update(visible.intersection(changed_sources(root,sealed,current)))
    out=[]
    for key in sorted(changes):
        prev=prior.get(key,{})
        check(not inventory.product_source(key) and prev.get('disposition')!='product','REBUILD:'+key)
        item=inventory.git(root,'ls-tree','-z',current,'--',key)
        if item:
            check(item.startswith((b'100644 blob ',b'100755 blob ')) and item.count(b'\0')==1,
                  'CHANGE_TYPE:'+key)
        after=sha(_file(root,current,key)) if item else None
        out.append(dict(path=key,before=prev.get('source_sha256'),after=after,
                        owner=inventory.disposition(key),listed=inventory.listed(key),
                        included_in_client=key in visible,
                        sealed_client_sha256=client['client']['sources'].get(key)))
    return out


def review(root,artifact,*,build_sha,client_file,client_sha,client_commit,revision):
    """Verify existing evidence only. No publication, device access or qualification."""
    current=inventory.commit(root,revision)
    sealed=inventory.commit(root,client_commit)
    build=json.loads(_pinned(artifact/'build.json',build_sha))
    check(not build['qualification_granted'] and build['clean_builds']==2 and
          build['commit']==inventory.commit(root,build['commit']),'BUILD_SCOPE')
    check(re.fullmatch(r'[a-zA-Z0-9_.+-]+\.whl',build['wheel']),'WHEEL_PATH')
    wheel=_pinned(artifact/build['wheel'],build['sha256'])
    modules=_pinned(artifact/'modules.tsv',build['dependencies']['inventory_sha256'])
    _pinned(artifact/'mechanisms.json',build['dependencies']['mechanisms']['sha256'])
    work=json.loads(_pinned(artifact/'working-copy.json',build['working_copy_sha256']))
    check(work['commit']==build['commit'] and work['build_input']=='commit_only','UNSEALED_INPUTS')
    receipt=json.loads(_pinned(client_file,client_sha))
    check(not receipt['qualification_granted'] and receipt['windows']['wheel']==build['sha256']
          and receipt['windows']['client']==receipt['client']['sha256'],'CROSS_INSTALLATION')
    rebuilt=reproduce(root,sealed,receipt)
    delta=compare(root,build,modules,current,receipt,sealed)
    with zipfile.ZipFile(io.BytesIO(wheel)) as z:
        packaged={inventory.source_path(k) for k in z.namelist() if '.dist-info/' not in k}
        check(len(packaged)==build['dependencies']['verified_files'],'BUILD_FILES')
    local=inventory.changes(root,current)
    check(not any(item['product_tree'] and (item not in work['files'] or item['path'] in packaged)
                  for item in local),'UNREVIEWED_PRODUCT_WORKTREE')
    return dict(schema='paired-source-review.1',build_commit=build['commit'],reviewed_commit=current,
                build_sha256=build_sha,wheel=build['sha256'],inventory_sha256=sha(modules),
                wheel_files=len(packaged),disallowed=build['dependencies']['denied'],
                source_count=build['dependencies']['inventory'],client=rebuilt,
                client_receipt_sha256=client_sha,changes=delta,
                differs_from_sealed_client=[x['path'] for x in delta if x['included_in_client']
                    and x['sealed_client_sha256']!=x['after']],
                excluded_working_copy=local,same_exclusions=work['files']==local,
                product_changes=False,devices_used=False,field_elf_proven=False,qualification_granted=False)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--artifact',type=Path,required=True)
    parser.add_argument('--build-sha',required=True)
    parser.add_argument('--client-file',type=Path,required=True)
    parser.add_argument('--client-sha',required=True)
    parser.add_argument('--client-commit',required=True)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--output',type=Path,required=True)
    options=vars(parser.parse_args())
    target=options.pop('output')
    result=review(Path(__file__).resolve().parents[2],**options)
    data=(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    with target.open('xb') as stream:
        stream.write(data)
    print(sha(data),target.name)


if __name__=='__main__':
    main()
