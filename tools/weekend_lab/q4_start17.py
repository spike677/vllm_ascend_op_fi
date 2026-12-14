"""Inside the new isolated validation container only."""
import hashlib,json,os,sys
from pathlib import Path
from q4_field17 import require,digest,PIN

def launch():
    root=Path('/evidence')
    require(__debug__ and Path('/kit').is_dir() and root.is_dir(),'LAYOUT')
    def read(f):return json.loads((root/f).read_bytes())
    sums=read('checksums.json')
    for f,h in sums.items():
        require(Path(f).name==f and digest((root/f).read_bytes())==h,'CHECKSUM:'+f)
    plan=read('qkv-site.json')
    identity=read('installed-identity.json')
    require(all(identity[k]==v for k,v in plan['identity'].items()),'INSTALLED_IDENTITY')
    args=read('arguments.json')
    require(args[args.index('--host')+1]=='127.0.0.1','PRIVATE_ONLY')
    require(args[args.index('--worker-extension-cls')+1]=='q4_worker17.Field','WORKER')
    if plan['rows']==[38]:
        cfg=read('abi.json')
        require(cfg['image']==PIN,'HCCL_IMAGE')
        for f,k in [('hccl','hccl_sha256'),('native','sha256')]:
            require(digest(Path(cfg[f]).read_bytes())==cfg[k],'HCCL_LIBRARY')
        os.environ.update(BLUE_HCCL_AUDIT_DIR='/evidence',BLUE_HCCL_ENTRY_AUDIT='1',
                          LD_PRELOAD=cfg['native']+':'+cfg['hccl'])
    os.execv(sys.executable,[sys.executable,'-P','-m','vllm.entrypoints.openai.api_server',*args])
if __name__=='__main__':launch()
