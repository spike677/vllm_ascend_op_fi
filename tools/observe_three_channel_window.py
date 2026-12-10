"""Observe/archive this task's sealed readonly window without service changes."""
import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from prepare_ca66_v1_no_device import remote

ROOT = Path(__file__).resolve().parents[1]
BASE = '/home/dcat-q38-full-20261201/p3-three-channel-readonly-r1-20261210'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('window', choices=('qwen4-w02', 'qwen4-w03', 'qwen4-w04'))
    parser.add_argument('--archive', action='store_true')
    args = parser.parse_args()
    code = 'from pathlib import Path;import json,hashlib,tarfile,shutil\np=Path(' + repr(BASE+'/'+args.window) + ')\n'
    code += '''state=json.loads((p/'state.json').read_bytes())
result=dict(state={k:v for k,v in state.items() if k!='container'})
if 'completed_requests' in result['state']:
 result['state']['completed_requests_count']=len(result['state'].pop('completed_requests'))
'''
    if args.archive:
        code += '''assert state['window_closed'] and state['isolation_removed']
manifest=json.loads((p/'SHA256SUMS.json').read_bytes())
if state['status']=='COLLECTED':assert 'three-channel-check.json' in manifest,'WRAPPER_NOT_SEALED'
for n,h in manifest.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
archive=p.with_suffix('.tar.gz')
if not archive.exists():
 assert shutil.disk_usage('/home').free>=sum((p/n).stat().st_size for n in manifest)+10*1024**3
 with tarfile.open(archive,'x:gz') as t:t.add(p,arcname=p.name)
result['archive']=dict(path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(manifest),manifest_sha256=hashlib.sha256((p/'SHA256SUMS.json').read_bytes()).hexdigest())
'''
    code += 'print(json.dumps(result))'
    result = json.loads(remote(code))
    out = ROOT/'.codex-tmp/three-channel-readonly-r1'/args.window
    out.mkdir(parents=True, exist_ok=True)
    (out/'observed-state.json').write_text(json.dumps(result['state'], indent=2)+'\n')
    if args.archive:
        archive = out/'originals.tar.gz'
        subprocess.run(['scp', 'npu-dual:'+result['archive']['path'], str(archive)], check=True, capture_output=True)
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == result['archive']['sha256']
        with tarfile.open(archive) as stream:
            stream.extractall(out/'originals', filter='data')
        root = out/'originals'/args.window
        for name, digest in json.loads((root/'SHA256SUMS.json').read_bytes()).items():
            assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name
        (out/'download-receipt.json').write_text(json.dumps(result['archive'], indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
