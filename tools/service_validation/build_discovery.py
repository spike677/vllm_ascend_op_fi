"""Seal a non-injecting image check. The regular trial launcher is deliberately absent."""
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
ROOT = TOOLS.parent


def write(path, data):
    with path.open('xb') as out:
        out.write(data)


def pack(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode()


def digest(data):
    return sha256(data).hexdigest()


def fixture_images():
    # The test pack may carry these exact deterministic fixtures so the
    # lightweight host collector needs no Pillow or device dependencies.
    packed=TOOLS / 'visual-fixtures.json'
    if packed.exists():
        data=json.loads(packed.read_bytes());images=data['images'];identities=data['identities']
        if len(images)!=3 or len(identities)!=3:raise ValueError('VISUAL_FIXTURE_COUNT')
        for image,identity in zip(images,identities):
            raw=base64.b64decode(image.split(',',1)[1],validate=True)
            if not image.startswith('data:image/png;base64,') or sha256(raw).hexdigest()!=identity['encoded_sha256']:
                raise ValueError('VISUAL_FIXTURE_SHA')
        return images,identities
    from PIL import Image
    from fault_injection.vision_input import deterministic_image
    images=[];identities=[]
    for shift in (0,23,47):
        if shift==0:image,_=deterministic_image()
        else:
            image=Image.new('RGB',(64,64))
            image.putdata([((x*4+shift)%256,(y*4+shift)%256,((x+y)*3+shift)%256)
                           for y in range(64) for x in range(64)])
        buf=BytesIO();image.save(buf,format='PNG');raw=buf.getvalue()
        images.append('data:image/png;base64,'+base64.b64encode(raw).decode())
        identities.append(dict(pixel_sha256=sha256(image.tobytes()).hexdigest(),
                               encoded_sha256=sha256(raw).hexdigest()))
    return images,identities


def fixtures():
    from PIL import Image
    imgs, ids = fixture_images()
    out = [dict(base64=x.split(',',1)[1], sha256=i['encoded_sha256'], pixels=i['pixel_sha256'])
           for x,i in zip(imgs,ids,strict=True)]
    for shift in (67,97,131,227):
        im = Image.new('RGB',(64,64))
        im.putdata([((x*4+shift)%256,(y*4+shift)%256,((x+y)*3+shift)%256)
                    for y in range(64) for x in range(64)])
        buf = BytesIO()
        im.save(buf,format='PNG')
        out.append(dict(base64=base64.b64encode(buf.getvalue()).decode(),
                        sha256=digest(buf.getvalue()),pixels=digest(im.tobytes())))
    if len(out)!=7 or len({x['pixels'] for x in out})!=7:
        raise ValueError('DISTINCT_FIXTURES')
    return out


TOKENS = {"tokenizer.json":"c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b","tokenizer_config.json":"6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547"}


def tokenizer(source):
    meta=json.loads((source/'metadata-manifest.json').read_bytes())
    records={x['path']:x['sha256'] for x in meta['files']}
    files={}
    for name,sha in TOKENS.items():
        file=source/name
        data=file.read_bytes()
        if file.is_symlink() or records.get(name)!=sha or digest(data)!=sha:
            raise ValueError('TOKENIZER_SOURCE')
        files[name]=data
    return files


def window_sources():
    """The host scripts are staged flat. Do not add a development tree to sys.path."""
    return tuple(HERE/name for name in ('service_window20.py','d032_window19.py','q4_field17.py'))


def stage(dest, artifact, tokenizer_root=None, *, replica=False, observe_ep=False, observe_tp=False, scale_preflight=False, code_preflight=False):
    if code_preflight and (not replica or scale_preflight or observe_ep or observe_tp):
        raise ValueError('CODE_PROBE_ONLY')
    if scale_preflight and (not replica or observe_tp or observe_ep):
        raise ValueError('SCALE_PROBE_ONLY')
    if observe_tp and (replica or observe_ep):
        raise ValueError('TP_ONLY')
    if observe_ep and not replica:
        raise ValueError('EP_NEEDS_REPLICA')
    if replica and tokenizer_root is not None:
        raise ValueError('Q4_TP1_ONLY')
    build = json.loads((artifact/'build.json').read_bytes())
    wheel = artifact/build['wheel']
    if wheel.parent!=artifact or build['clean_builds']!=2 or build['qualification_granted'] or (
            digest(wheel.read_bytes())!=build['sha256']):
        raise ValueError('DISCOVERY_BUILD')
    with ZipFile(wheel) as z:
        if 'dcatpfi_tools/service_discovery.py' not in z.namelist():
            raise ValueError('NO_DISCOVERY')
    images = fixtures()
    dest.mkdir(parents=True,exist_ok=False)
    for source in (*window_sources(),
                   TOOLS/'card_scan.py',TOOLS/'p3_docker_inventory.py',HERE/'visual_cases.py',
                   HERE/'discovery_entry.sh',HERE/'visual_discovery.py',wheel,artifact/'build.json'):
        data = source.read_bytes()
        if source.suffix=='.py':
            compile(data,source.name,'exec')
        if source.suffix=='.sh' and b'\r' in data:
            raise ValueError('SHELL_FORMAT')
        write(dest/source.name,data)
    if observe_tp:
        with ZipFile(wheel) as z:
            if 'dcatpfi_tools/service_tp_observer.py' not in z.namelist():
                raise ValueError('MISSING_TP_OBSERVER')
        write(dest/'tp-observation', b'tp2-attention-sum')
    if code_preflight:
        with ZipFile(wheel) as z:
            if 'dcatpfi_tools/service_ep_code_preflight.py' not in z.namelist():
                raise ValueError('MISSING_CODE_PROBE')
        write(dest/'ep-codes', b'q4-ep-code-preflight')
    if scale_preflight:
        with ZipFile(wheel) as z:
            if 'dcatpfi_tools/service_ep_scale_preflight.py' not in z.namelist():
                raise ValueError('MISSING_SCALE_PROBE')
        write(dest/'ep-scales', b'q4-ep-scale-preflight')
    if observe_ep:
        with ZipFile(wheel) as z:
            if 'dcatpfi_tools/service_ep_observer.py' not in z.namelist():
                raise ValueError('MISSING_OBSERVER')
        write(dest/'ep-observation', b'q4-dp2-tp1-ep2')
    if replica:
        for source in (HERE/'replica_cold.py', HERE/'replica_resources.py'):
            data = source.read_bytes()
            compile(data, source.name, 'exec')
            write(dest/source.name, data)
    if tokenizer_root:
        for name,data in tokenizer(tokenizer_root).items():
            write(dest/name,data)
    write(dest/'profile.json',pack(dict(model='v41' if tokenizer_root else 'q4',operation='image-discovery')))
    write(dest/'images.json',pack(images))
    files={x.name:digest(x.read_bytes()) for x in sorted(dest.iterdir())}
    raw=pack(files)
    write(dest/'inputs.json',raw)
    files['inputs.json']=digest(raw)
    write(dest/'SHA256SUMS',''.join(h+'  '+f+'\n' for f,h in sorted(files.items())).encode())
    print(build['sha256'],digest(raw))


if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
    stage(*map(Path,sys.argv[1:]))
