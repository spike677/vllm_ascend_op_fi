"""Run after the base kit. Requires the same immutable installation and evidence volume."""
from pathlib import Path
import os,sys,subprocess as sp,hashlib,urllib.request,urllib.error,json,socket,time,argparse,traceback
I=Path(__file__).resolve().parent
K=I.parent/'yellow-kit'
sys.path.insert(0,str(K))
from run17 import run
from control import first_failure,require
from receipt import file_sha

def check(root):
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,f=line.split()
        require(Path(f).name==f and file_sha(root/f)==h,'SHA:'+f)
def main(args):
    m=args.model
    base=args.evidence.resolve()
    root=base/args.session
    require(root.parent==base and args.session.isidentifier() and not root.exists(),'NEW_SESSION')
    root.mkdir()
    def save(key,value):
        with (root/(key+'.json')).open('x') as f:json.dump(value,f,indent=2)
    def call(path,data=None,timeout=300):
        req=urllib.request.Request('http://127.0.0.1:'+str(port)+path,
            data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=timeout) as resp:return json.loads(resp.read() or b'{}')
        except urllib.error.HTTPError as exc:
            (root/'first-http-error.txt').write_bytes(exc.read())
            raise
    proc=None
    try:
        require(__debug__ and not os.getenv('PYTHONOPTIMIZE'),'ASSERTIONS_REQUIRED')
        check(I);check(K)
        require(os.environ['IMAGE_ID']=={'v4':'sha256:77aea90962507771cfaf5304c926ee3f3539907eb59d37edb560177e7e7b4033',
            'v41':'sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c'}[m],'IMAGE')
        os.chdir(K)
        cmd=sp.check_output(['bash','start-'+m+'.sh','tools','--print']).decode().strip('\0').split('\0')
        port=int(cmd[cmd.index('--port')+1])
        model=Path(cmd[cmd.index('--model')+1])
        for phase in ['offline','plain','tools']:
            require((base/phase/'PASS').read_text()==m,'BASE_REQUIRED')
            manifest=json.loads((base/phase/'SHA256SUMS.json').read_bytes())
            require(file_sha(base/phase/'metadata.json')==manifest['metadata.json'],'METADATA')
            meta=json.loads((base/phase/'metadata.json').read_bytes())
            require(all(not Path(k).is_absolute() and '..' not in Path(k).parts and file_sha(model/k)==h for k,h in meta.items()),'MODEL_DRIFT')
        with socket.socket() as sock:sock.bind(('127.0.0.1',port))
        with (root/'install.log').open('wb') as log:
            for key in ['demoncat','dcatpfi']:
                sp.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile','--force-reinstall',
                   *map(str,sorted(K.glob(key+'*.whl')))],check=True,stdout=log,stderr=sp.STDOUT)
        # Source the reviewed environment in a child bash, then replace only
        # worker class and concurrency in the printed base command.
        text=(K/('start-'+m+'.sh')).read_text()
        prefix=text[:text.index('model=/')]
        cmd[cmd.index('--worker-extension-cls')+1]='increment_worker.Extension'
        cmd[cmd.index('--max-num-seqs')+1]='1'
        save('launch',dict(args=cmd,image=os.environ['IMAGE_ID'],increment=file_sha(I/'SHA256SUMS'),kit=file_sha(K/'SHA256SUMS')))
        with (root/'server.log').open('wb') as log:
            proc=sp.Popen(['bash','-c',prefix+'export VLLM_SERVER_DEV_MODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn\nshift\nexec "$@"','stage','tools',*cmd],
                env=dict(os.environ,DCAT_INCREMENT='development',PYTHONPATH=str(I)+':'+str(K),PYTHONDONTWRITEBYTECODE='1'),
                stdout=log,stderr=sp.STDOUT)
        for _ in range(900):
            require(proc.poll() is None,'SERVER_EXIT')
            try:call('/health',timeout=4);break
            except OSError:time.sleep(4)
        else:raise TimeoutError('START')
        served=cmd[cmd.index('--served-model-name')+1]
        require(proc.poll() is None and call('/v1/models')['data'][0]['id']==served,'SERVER_ID')
        run(call,save,m,served,8,args.row,args.discover)
    except Exception as exc:
        save('failure',first_failure(exc))
        raise
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=120)
            except sp.TimeoutExpired:(root/'STOP_REQUIRED').write_text('terminate this dedicated container')
        save('SHA256SUMS',{p.name:file_sha(p) for p in sorted(root.iterdir()) if p.is_file()})
        for f in sorted(root.glob('row*-result.json')):
            d=json.loads(f.read_bytes())
            print('ROW',d['row'],d['variant'],d['site']['site'],d['before'],d['fault'],d['after'],
                  [(w['writes'],w['reads'],w['changed']) for w in d['counts']])
        print('EVIDENCE_SHA256='+file_sha(root/'SHA256SUMS.json'))
        require(not (root/'STOP_REQUIRED').exists(),'STOP_REQUIRED')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['v4','v41'])
    p.add_argument('evidence',type=Path)
    p.add_argument('session')
    p.add_argument('--row',type=int)
    p.add_argument('--discover',action='store_true')
    main(p.parse_args())
