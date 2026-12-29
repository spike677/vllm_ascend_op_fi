"""Model identity and byte checks for the isolated host bundle."""
import hashlib
import json

PIN='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
BLUE_MODEL='cac49aa8fbd2fbfb520a6346bba150b469100e5261bd783b82bff72afeae3e3d'

def require(condition,reason):
    if not condition:raise ValueError(reason)

def digest(data):return hashlib.sha256(data).hexdigest()
def canonical(data):return json.dumps(data,sort_keys=True).encode()

def artifacts(root):
    files={}
    require(root.is_dir() and not root.is_symlink(),'MODEL_DIRECTORY')
    for p in sorted(root.rglob('*')):
        require(not p.is_symlink(),'LINKED_ARTIFACT')
        if not p.is_file():continue
        h=hashlib.sha256()
        before=p.stat()
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
        after=p.stat()
        require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
                (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'MODEL_CHANGED_DURING_HASH')
        files[p.relative_to(root).as_posix()]=dict(bytes=before.st_size,sha256=h.hexdigest())
    require('config.json' in files and any(f.endswith('.safetensors') and files[f]['bytes'] for f in files),'MODEL_INCOMPLETE')
    return digest(canonical(files))
