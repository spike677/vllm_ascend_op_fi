"""Read-only model manifest and saved Docker image inspection for kit launches."""
import argparse
import hashlib
import json
import pathlib
import re


def digest_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def model_manifest(directory):
    root=pathlib.Path(directory).resolve(strict=True)
    if not root.is_dir():raise ValueError('MODEL_DIRECTORY_REQUIRED')
    files={}
    for path in sorted(root.rglob('*')):
        if not path.is_file():continue
        if not path.resolve().is_relative_to(root):raise ValueError('MODEL_SYMLINK_OUTSIDE_ROOT')
        before=path.stat();digest=digest_file(path);after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('MODEL_FILE_CHANGED_DURING_HASH')
        files[path.relative_to(root).as_posix()]=dict(bytes=after.st_size,sha256=digest)
    if 'config.json' not in files or not any(n.endswith(('.safetensors','.bin','.pt')) for n in files):
        raise ValueError('MODEL_CONFIG_AND_WEIGHT_FILES_REQUIRED')
    return dict(schema='dcat.readonly-model-manifest.v1',root=str(root),files=files,read_only=True)


def identity(image_inspect,manifest,model):
    raw=pathlib.Path(image_inspect).read_bytes();image=json.loads(raw)
    if not isinstance(image,list) or len(image)!=1:raise ValueError('ONE_DOCKER_IMAGE_INSPECTION_REQUIRED')
    image_id=image[0].get('Id')
    if not isinstance(image_id,str) or not re.fullmatch(r'sha256:[0-9a-f]{64}',image_id):raise ValueError('IMAGE_ID_REQUIRED')
    raw_model=pathlib.Path(manifest).read_bytes();m=json.loads(raw_model)
    if (m.get('schema')!='dcat.readonly-model-manifest.v1' or
        pathlib.Path(m.get('root','')).resolve()!=pathlib.Path(model).resolve() or
        not m.get('read_only') or not m.get('files') or 'config.json' not in m['files']):
        raise ValueError('MODEL_MANIFEST_ROOT_OR_FILES_REQUIRED')
    for name,row in m['files'].items():
        path=pathlib.PurePosixPath(name)
        if (path.is_absolute() or '..' in path.parts or type(row.get('bytes')) is not int or row['bytes']<0 or
            not isinstance(row.get('sha256'),str) or not re.fullmatch('[0-9a-f]{64}',row['sha256'])):
            raise ValueError('MODEL_MANIFEST_ENTRY_INVALID')
    return dict(image_digest=image_id,image_repo_digests=image[0].get('RepoDigests',[]),
                image_inspect_sha256=hashlib.sha256(raw).hexdigest(),
                model_artifact_manifest_sha256=hashlib.sha256(raw_model).hexdigest(),
                model_files=len(m['files']),model_root=m['root'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model-dir',required=True);parser.add_argument('--output',required=True)
    a=parser.parse_args();out=pathlib.Path(a.output).resolve();root=pathlib.Path(a.model_dir).resolve()
    if out.is_relative_to(root):raise ValueError('MANIFEST_OUTPUT_MUST_BE_OUTSIDE_READONLY_MODEL')
    data=model_manifest(root);out.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(files=len(data['files']),manifest_sha256=digest_file(out),read_only=True)))
