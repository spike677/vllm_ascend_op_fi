"""Capture fixed images without devices and verify every downloaded source file."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
from prepare_ca66_v1_no_device import remote, ROOT
from generate_p3_framework_read_rules import IMAGES

REMOTE = '/home/dcat-q38-full-20261201/p3-static-source-20261210'
LOCAL = ROOT / '.codex-tmp/p3-static-source-20261210'
SOURCE = ROOT.parents[1] / '.codex-tmp/p3-static-src-20261210'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(local, profile, receipt):
    assert sha(local / 'source.tar.gz') == receipt['archive_sha256']
    assert sha(local / 'manifest.json') == receipt['manifest_sha256']
    root = SOURCE / profile
    root.mkdir(parents=True, exist_ok=True)
    destination = ('\\\\?\\' + str(root.resolve())) if os.name == 'nt' else str(root.resolve())
    manifest = json.loads((local / 'manifest.json').read_bytes())['files']
    with tarfile.open(local / 'source.tar.gz') as archive:
        assert set(archive.getnames()) == set(manifest), 'ARCHIVE_FILE_SET'
        # Source names come from the verified manifest, never model-supplied paths.
        for member in archive:
            assert member.isfile() and not member.name.startswith('/') and '..' not in Path(member.name).parts
            data = archive.extractfile(member).read()
            assert hashlib.sha256(data).hexdigest() == manifest[member.name]['sha256']
            target = Path(destination) / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert target.read_bytes() == data, 'LOCAL_SOURCE_DRIFT:' + member.name
            else:
                target.write_bytes(data)
    return root


def main():
    script = ROOT / 'tools/capture_p3_static_source.py'
    digest = sha(script)
    remote('from pathlib import Path;p=Path(' + repr(REMOTE) + ');p.mkdir(exist_ok=True)')
    subprocess.run(['scp', str(script), 'npu-dual:' + REMOTE + '/capture.py'], check=True, capture_output=True)
    summaries = {}
    for profile, image in IMAGES.items():
        local = LOCAL / profile
        local.mkdir(parents=True, exist_ok=True)
        code = 'from pathlib import Path\nimport subprocess,json,hashlib,shutil\np=Path(' + repr(REMOTE) + ');out=p/' + repr(profile) + '\n'
        code += 'assert hashlib.sha256((p/"capture.py").read_bytes()).hexdigest()==' + repr(digest) + '\n'
        code += 'assert shutil.disk_usage("/home").free>=10*1024**3\nout.mkdir(exist_ok=True)\n'
        command = ['docker', 'run', '--runtime', 'runc', '--network', 'none', '--read-only',
                   '--name', 'dcat-p3-static-source-' + profile, '-v', REMOTE + '/capture.py:/capture.py:ro',
                   '-v', REMOTE + '/' + profile + ':/output', '-v', '/dev/null:/etc/ld.so.preload:ro',
                   '--entrypoint', 'python', image, '-B', '-P', '/capture.py', '/output']
        code += '''if not (out/'receipt.json').exists():
 r=subprocess.run(COMMAND,capture_output=True,text=True,timeout=120)
 (out/'extract.log').write_text(r.stdout+r.stderr)
 assert r.returncode==0,r.stderr[-1500:]
 receipt=json.loads(r.stdout);receipt.update(image=IMAGE,extractor_sha256=DIGEST)
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\\n')
receipt=json.loads((out/'receipt.json').read_bytes())
assert receipt['image']==IMAGE and receipt['extractor_sha256']==DIGEST
for name,key in [('source.tar.gz','archive_sha256'),('manifest.json','manifest_sha256')]:
 assert hashlib.sha256((out/name).read_bytes()).hexdigest()==receipt[key],name
print(json.dumps(receipt))
'''.replace('COMMAND', repr(command)).replace('IMAGE', repr(image)).replace('DIGEST', repr(digest))
        receipt = json.loads(remote(code))
        for name in ('source.tar.gz', 'manifest.json', 'receipt.json'):
            subprocess.run(['scp', 'npu-dual:' + REMOTE + '/' + profile + '/' + name, str(local / name)],
                           check=True, capture_output=True)
        source = extract(local, profile, receipt)
        summaries[profile] = dict(receipt, local_source=str(source), model_weights_loaded=False, devices=False)
        print(profile, json.dumps(summaries[profile]), flush=True)
    path = ROOT / 'docs/v1.1-20261206/entry-audit-20261207/p3-static-source-receipts-20261210.json'
    path.write_text(json.dumps(summaries, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
