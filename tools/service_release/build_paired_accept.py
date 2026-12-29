"""Build the separate review client. Never package the service implementation."""
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

PACKAGE='tools.service_validation'
ENTRY='paired_accept'


def modules(root):
    """Follow local Python imports, including function-scoped review paths."""
    pending=[ENTRY]
    items={}
    while pending:
        name=pending.pop()
        if name in items:
            continue
        p=root/(name+'.py')
        if not name.isidentifier() or p.is_symlink() or p.resolve().parent!=root or not p.is_file():
            raise ValueError('VALIDATION_SOURCE_'+name)
        raw=items[name]=p.read_bytes()
        for node in ast.walk(ast.parse(raw)):
            if isinstance(node,ast.ImportFrom):
                names=[node.module or '']
                if node.level:
                    if node.level!=1:
                        raise ValueError('VALIDATION_RELATIVE_IMPORT')
                    names=[PACKAGE+'.'+n if n else PACKAGE for n in names]
            elif isinstance(node,ast.Import):
                names=[n.name for n in node.names]
            else:
                continue
            for ref in names:
                if ref==PACKAGE:
                    pending.extend(n.name for n in node.names)
                elif ref.startswith(PACKAGE+'.'):
                    pending.append(ref[len(PACKAGE)+1:])
                elif ref.split('.')[0] in ('tools','experiments','tests') or ref.split('.')[0].endswith('_lab'):
                    raise ValueError('VALIDATION_DEVELOPMENT_IMPORT_'+ref)
    return items


def build(root,output):
    """Deterministic Python zipapp. The installation and the claims are external."""
    items=modules(Path(root).resolve())
    contents={'tools/service_validation/'+k+'.py':data for k,data in items.items()}
    contents.update({'tools/__init__.py':b'', 'tools/service_validation/__init__.py':b'',
                     '__main__.py':f'from {PACKAGE}.{ENTRY} import main\nmain()\n'.encode()})
    manifest={k:sha256(data).hexdigest() for k,data in sorted(contents.items())}
    contents['FILES.json']=(json.dumps(manifest,sort_keys=True)+'\n').encode()
    buf=BytesIO()
    with zipfile.ZipFile(buf,'w') as dest:
        for key,data in sorted(contents.items()):
            f=zipfile.ZipInfo(key)
            f.create_system=3
            f.external_attr=0o100644<<16
            dest.writestr(f,data)
    raw=buf.getvalue()
    with Path(output).open('xb') as stream:
        stream.write(raw)
    return dict(sha256=sha256(raw).hexdigest(),sources=manifest,product_included=False,
                qualification_granted=False)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('output',type=Path)
    print(json.dumps(build(Path(__file__).resolve().parents[1]/'service_validation',
                           cli.parse_args().output),sort_keys=True))
