"""Read actual installed files and read-only model artifacts before acceptance."""
import hashlib
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import platform
import sys


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(8<<20),b''):h.update(data)
    return h.hexdigest()


def main(candidate,model,output):
    candidate=Path(candidate);model=Path(model);output=Path(output)
    manifest=json.loads((candidate/'source-manifest.json').read_bytes());installed={}
    for name,expected in manifest.items():
        if not name.endswith('.py') or not name.startswith(('fault_injection/','dcatpfi_tools/','src/')):continue
        module=name.removeprefix('src/').removesuffix('.py').replace('/','.')
        if module.endswith('.__init__'):module=module[:-9]
        spec=importlib.util.find_spec(module)
        if spec is None or not spec.origin:raise ValueError('INSTALLED_MODULE_MISSING:'+module)
        path=Path(spec.origin).resolve()
        if candidate in path.parents or sha(path)!=expected:raise ValueError('INSTALLED_BYTES_MISMATCH:'+module)
        installed[module]=dict(path=str(path),sha256=expected)
    artifacts={}
    for path in sorted(model.rglob('*')):
        if not path.is_file():continue
        before=path.stat();digest=sha(path);after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('MODEL_CHANGED_DURING_HASH')
        artifacts[str(path.relative_to(model))]=dict(bytes=before.st_size,sha256=digest)
    if not any(name.endswith('.safetensors') for name in artifacts):raise ValueError('MODEL_WEIGHTS_MISSING')
    software={}
    for name in ('torch','torch-npu','vllm','vllm-ascend','transformers'):
        try:software[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:software[name]=None
    from dcatpfi_tools.frozen_identity import installed_content,content_identity
    content=installed_content(software)
    document=dict(package_content=content,software_review=content_identity(content,content,required=software,versions=software),
                  source_manifest_sha256=sha(candidate/'source-manifest.json'),installed=installed,
                  model_artifacts=artifacts,model_artifact_manifest_sha256=hashlib.sha256(json.dumps(artifacts,sort_keys=True).encode()).hexdigest(),
                  software=software,python=sys.version,platform=platform.platform(),qualification_granted=False)
    output.write_text(json.dumps(document,indent=2)+'\n')
    print(json.dumps(dict(status='IDENTITY_COLLECTED',installed_files=len(installed),model_files=len(artifacts))))


if __name__=='__main__':main(*sys.argv[1:])
