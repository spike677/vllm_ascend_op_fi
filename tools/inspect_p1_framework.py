"""Archive installed Python sources and AST interfaces without constructing a model."""
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import tarfile

METHODS = {'execute_model', 'sample_tokens', 'compute_logits', '_sample',
           '_sample_tokens', 'free', 'free_request', '_free_request', 'step',
           'build_app', 'build_and_serve', 'run_server', 'make_arg_parser'}
TERMS = ('req_id', 'request_id', 'num_scheduled_tokens', 'logits_indices',
         'spec_decode', 'mtp', 'num_sampled_tokens', 'exponential_', 'div_',
         'VLLM_USE_V2_MODEL_RUNNER', 'model_runner_v2', 'free_request')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    output = Path(sys.argv[1]); output.mkdir(exist_ok=True)
    roots = {}
    for package in ('vllm', 'vllm_ascend'):
        spec = importlib.util.find_spec(package)
        assert spec and spec.origin, package
        roots[package] = Path(spec.origin).resolve().parent
    files, declarations, references, errors = {}, [], [], []
    with tarfile.open(output/'framework-python.tar.gz', 'w:gz') as archive:
        for package, root in roots.items():
            for path in sorted(root.rglob('*.py')):
                if path.is_symlink():
                    continue
                relative = package+'/'+path.relative_to(root).as_posix()
                raw = path.read_bytes(); files[relative] = sha(raw)
                archive.add(path, arcname=relative, recursive=False)
                if not any(part in relative for part in ('worker/', 'sample/', 'sampler',
                    'qwen4', 'entrypoints/', 'kv_cache_manager', 'sched/', 'engine/core', 'envs.py')):
                    continue
                try:
                    tree = ast.parse(raw)
                except (SyntaxError, UnicodeError) as error:
                    errors.append(dict(path=relative, error=str(error))); continue
                def visit(node, parent=''):
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                            name = parent+'.'+child.name if parent else child.name
                            if child.name in METHODS or ('qwen4' in relative and isinstance(child,ast.ClassDef)):
                                row = dict(path=relative, source_sha256=files[relative], name=name,
                                           line=child.lineno, end_line=child.end_lineno)
                                if hasattr(child,'args'):
                                    row['signature']=ast.unparse(child.args)
                                if hasattr(child,'bases'):
                                    row['bases']=[ast.unparse(x) for x in child.bases]
                                declarations.append(row)
                            visit(child, name)
                        else:
                            visit(child, parent)
                visit(tree)
                text=raw.decode('utf-8')
                for number,line in enumerate(text.splitlines(),1):
                    terms=[term for term in TERMS if term.lower() in line.lower()]
                    if terms:
                        references.append(dict(path=relative,line=number,terms=terms,text=line[:1000]))
    versions={}
    for name in ('vllm','vllm-ascend','torch','torch-npu','transformers'):
        try:
            versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name]=None
    result=dict(schema='dcat.p1.framework-ast.v1',versions=versions,
        package_roots={k:str(v) for k,v in roots.items()},files=files,
        declarations=declarations,references=references,parse_errors=errors,
        model_loaded=False,devices=False,live_collection_proven=False,
        archive_sha256=sha((output/'framework-python.tar.gz').read_bytes()))
    (output/'framework-ast.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(versions=versions,files=len(files),declarations=len(declarations),parse_errors=len(errors))))

if __name__=='__main__':
    main()
