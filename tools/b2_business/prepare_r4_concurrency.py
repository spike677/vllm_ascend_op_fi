"""Build a separate short observation window from the exact r4 tested archive."""
import argparse,hashlib,io,json,tarfile
from pathlib import Path

def prepare(source,output):
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=False)
    with tarfile.open(source/'input.tar.gz') as tf:
        files={m.name:tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    original=json.loads(files.pop('manifest.json'))
    for n,v in original.items():
        assert hashlib.sha256(files[n]).hexdigest()==v['sha256'] and len(files[n])==v['bytes']
    job=json.loads(files['job.json']);job.update(kind='text3',mechanisms=['18.api_half'],demos=[dict(row=18,mechanism='18.api_half')],purpose='R4_DIRECT_CONCURRENCY_BASELINE')
    files['job.json']=(json.dumps(job,indent=2)+'\n').encode()
    controller=files['window.py'].decode()
    controller=controller.replace('time.monotonic()+6900','time.monotonic()+3000').replace("str(root),'7000'","str(root),'3100'")
    controller=controller.replace("<15*1024**3","<10*1024**3").replace('HOME_FREE_BELOW_15_GIB','HOME_FREE_BELOW_10_GIB')
    # Keep max_num_seqs and every model parameter identical to r4. Client overlap
    # does not imply a multi-request model frame; the report must distinguish it.
    assert "'--max-num-seqs','8' if job['profile']=='text_1024_batch8_tokens4' else '1'" in controller
    files['window.py']=controller.encode()
    files['demo.py']=Path(__file__).with_name('concurrency_baseline.py').read_bytes()
    for n,v in original.items():
        if n.startswith(('wheels/','native/')):assert hashlib.sha256(files[n]).hexdigest()==v['sha256']
    manifest={n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in sorted(files.items())}
    files['manifest.json']=(json.dumps(manifest,indent=2)+'\n').encode()
    for n in ('window.py','demo.py'):compile(files[n],n,'exec')
    with tarfile.open(output/'input.tar.gz','w:gz') as tf:
        for n,b in files.items():
            i=tarfile.TarInfo(n);i.size=len(b);tf.addfile(i,io.BytesIO(b))
    result=dict(json.loads((source/'prepare.json').read_bytes()),status='PREPARED_NOT_RUN',kind='concurrent18',
        archive_sha256=hashlib.sha256((output/'input.tar.gz').read_bytes()).hexdigest(),
        original_r4_input_sha256=hashlib.sha256((source/'input.tar.gz').read_bytes()).hexdigest(),
        identical_wheels={n:v for n,v in original.items() if n.startswith('wheels/')},
        max_window_seconds=3000,home_min_gib=10,model_parameters_unchanged=True)
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    prepare(**vars(p.parse_args()))
