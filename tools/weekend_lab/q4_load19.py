"""Import a completed, verified Q4 A3 archive under one task-local tag (no NPU)."""
import json
import shutil
import subprocess as sp
import sys
import tarfile
from pathlib import Path
from q4_ranged19 import BASE,OUT,ARM,G,TAG,check,digest,verify_file

def docker(*args):
    return sp.check_output(['docker',*args],timeout=35).decode()

def main():
    state=json.loads((BASE/'progress.json').read_bytes())
    check(state['status']=='READY_TO_LOAD' and state['verified_layers']==17,'NOT_READY')
    check(shutil.disk_usage('/home').free>=4*state['size']+15*G,'SPACE')
    check(not any(i.startswith('dcat-') for i in docker('ps','--format','{{.Names}}').splitlines()),'ACTIVE_WINDOW')
    check(not docker('image','ls','-q',TAG).strip(),'NAME_CONFLICT')
    verify_file(BASE/'manifest.json',ARM)
    meta=json.loads((BASE/'manifest.json').read_bytes())
    cfg=meta['config']['digest']
    verify_file(BASE/'config.json',cfg)
    check(cfg not in docker('image','ls','--no-trunc','-q').splitlines(),'IMAGE_PRESENT')
    config=json.loads((BASE/'config.json').read_bytes())
    with tarfile.open(OUT/'q4a3.tar') as tar:
        entries=tar.getmembers()
        check(all(i.isfile() for i in entries) and len(entries)==19,'MEMBERS')
        name=cfg[7:]+'.json'
        check(digest(tar.extractfile(name).read())==cfg,'CONFIG')
        expect=[i['digest'][7:]+'/layer.tar' for i in meta['layers']]
        check(json.load(tar.extractfile('manifest.json'))==[dict(Config=name,RepoTags=[TAG],Layers=expect)],'IMPORT_PLAN')
        import hashlib
        for path,s in zip(expect,meta['layers']):
            stream=tar.extractfile(path)
            h=hashlib.sha256()
            for b in iter(lambda:stream.read(4*1024**2),b''):h.update(b)
            check('sha256:'+h.hexdigest()==s['digest'],'CHANGED_LAYER')
    sp.run(['docker','load','-i',str(OUT/'q4a3.tar')],timeout=1600,check=True)
    image,=json.loads(docker('image','inspect',TAG))
    check(image['Id']==cfg and image['Architecture']=='arm64' and image['RootFS']['Layers']==config['rootfs']['diff_ids'],'LOADED_IMAGE')
    proof={k:image[k] for k in ('Id','Architecture','Os','Size','RepoDigests','RootFS')}
    proof.update(checked_manifest=ARM,tag=TAG,verified_compressed_layers=len(expect),
                 devices_used=False,qualification_granted=False)
    with (BASE/'import.json').open('x') as f:json.dump(proof,f,indent=2)
    print('VERIFIED',image['Id'],len(expect),image['Size'])

if __name__=='__main__':main()
