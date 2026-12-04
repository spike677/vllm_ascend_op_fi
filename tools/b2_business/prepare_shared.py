"""Build profile-specific test inputs from an already checked B.2 window kit."""
import argparse,base64,hashlib,io,json,sys,tarfile
from pathlib import Path
from prepare_row14 import ROOT,launch

CASES={
    'text':('text_1024_tokens4',[(18,'18.api_half'),(26,'26.fia_destination'),(41,'41.tail_column')]),
    'batch':('text_1024_batch8_tokens4',[(10,'quant.batch_shared_scale')]),
    '8k':('text_8192_tokens4',[(6,'external.row6_rope_clip4096')]),
    'visual':('vision_deterministic_64_tokens4',[(17,'17.spatial_padding'),(17,'external.conv3d_compute_downcast')]),
    'communication':('text_1024_tokens16',[(38,'external.row38_entry_int8')]),
}


def prepare(base,kind,output):
    base,output=Path(base),Path(output)
    prior=json.loads((base/'prepare.json').read_bytes());archive=(base/'input.tar.gz').read_bytes()
    assert hashlib.sha256(archive).hexdigest()==prior['archive_sha256']
    with tarfile.open(fileobj=io.BytesIO(archive),mode='r:gz') as tf:
        files={m.name:tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    previous=json.loads(files.pop('manifest.json'))
    assert all(hashlib.sha256(raw).hexdigest()==previous[name]['sha256'] for name,raw in files.items())
    profile,cases=CASES[kind];job=json.loads(files['job.json'])
    job.update(kind=kind,profile=profile,mechanisms=[n for _,n in cases],demos=[dict(row=r,mechanism=n) for r,n in cases])
    files['job.json']=(json.dumps(job,indent=2)+'\n').encode()
    test=Path(__file__).with_name('shared_window_test.py').read_bytes()
    files['demo.py']=files['special_demo.py']=test
    files['validation/b2_fixture.py']=Path(__file__).with_name('b2_fixture.py').read_bytes()
    if kind=='visual':
        sys.path[:0]=[str(ROOT)]
        from tools.effect_visual_runner import fixture_images
        images,identity=fixture_images();files['image.png']=base64.b64decode(images[0].split(',',1)[1])
        files['image-identity.json']=(json.dumps(identity[0],indent=2)+'\n').encode()
    if kind=='8k':
        raw=(ROOT/'releases/blue-q38-a2-v1-p5-b1-20261204-r3/demo/long-prompt.json').read_bytes();ids=json.loads(raw)
        assert len(ids)==4608 and all(type(x)is int for x in ids)
        files['long-prompt.json']=raw
    for name,raw in files.items():
        if name.endswith('.py'):compile(raw,name,'exec')
    manifest={n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in files.items()}
    files['manifest.json']=(json.dumps(manifest,indent=2)+'\n').encode()
    output.mkdir(parents=True,exist_ok=False)
    with tarfile.open(output/'input.tar.gz','w:gz') as tf:
        for name,raw in files.items():
            item=tarfile.TarInfo(name);item.size=len(raw);tf.addfile(item,io.BytesIO(raw))
    result=dict(prior,status='PREPARED_NOT_RUN',kind=kind,profile=profile,
        archive_sha256=hashlib.sha256((output/'input.tar.gz').read_bytes()).hexdigest(),
        source_input_sha256=prior['archive_sha256'],wheels_unchanged=True)
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'provenance.json').write_bytes(files['provenance.json'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base');p.add_argument('--kind',choices=CASES)
    p.add_argument('--output',required=True);p.add_argument('--launch',action='store_true')
    a=p.parse_args();print(json.dumps(launch(a.output) if a.launch else prepare(a.base,a.kind,a.output)))
