"""Install and import the unpacked tools in the exact Qwen4 image with no NPU devices."""
from pack_field17 import build,sha,pack,OUT,json
from q4_field17 import PIN
import subprocess
import sys

def stage(builder=build):
    b=builder()
    h=sha(b)
    p='/home/dcat-q38-full-20261201/dcat-blue-1214-field-'+h[:16]
    code="""import io,pathlib,sys,hashlib,zipfile,shutil
root=pathlib.Path(sys.argv[1])
assert shutil.disk_usage('/home').free>=10*1024**3
b=sys.stdin.buffer.read()
assert hashlib.sha256(b).hexdigest()==sys.argv[2]
if not root.exists():root.mkdir()
with zipfile.ZipFile(io.BytesIO(b)) as z:
 for n in z.namelist():
  assert not n.startswith('/') and '..' not in pathlib.Path(n).parts
  f=root/n
  assert root.resolve() in f.resolve().parents
  raw=z.read(n)
  if not f.exists():
   f.parent.mkdir(parents=True,exist_ok=True)
   with f.open('xb') as out:out.write(raw)
  assert f.read_bytes()==raw
"""
    import shlex
    subprocess.run(['ssh','npu-dual','python3 -c '+shlex.quote(code)+' '+p+' '+h],input=b,check=True)
    return p,h

if __name__=='__main__':
    plus='--qplus' in sys.argv
    if plus:from pack_qplus17 import build
    p,h=stage(build)
    if '--stage-only' in sys.argv:print(p,h);sys.exit()
    script="""set -euo pipefail
cd /kit
sha256sum --quiet -c SHA256SUMS
bash -n q4_service17.sh
test ! -e /dev/davinci2
test ! -e /dev/davinci5
test -z "$(find /dev -name 'davinci*' -print -quit)"
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
cd /tmp
python -m pip install --no-index --no-deps --no-compile /kit/wheels/demoncat*.whl >/tmp/install.log
python -m pip install --no-index --no-deps --no-compile /kit/wheels/dcatpfi*.whl >>/tmp/install.log
for group in /kit/profiles/*; do
  PYTHONPATH=$group python -P -B -c 'import q4_worker17,q4_driver17,series;print(q4_worker17.__file__)'
done
"""
    args=['docker','run','--rm','--network=none','--runtime','runc','--cap-drop=ALL','--cpus=4','--memory=12g',
          '-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','-v',p+':/kit:ro','--entrypoint','bash','-i',PIN,'-s']
    import shlex
    result=subprocess.run(['ssh','npu-dual',shlex.join(args)],input=script.encode(),capture_output=True,timeout=550)
    if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace')[-1200:])
    lines=[l for l in result.stdout.decode().splitlines() if l.startswith('/kit/profiles/')]
    assert len(lines)==len(set(lines))==(8 if plus else 7)
    print(h,lines)
    (OUT/('q4-plus17-install.json' if plus else 'q4-field17-install.json')).write_bytes(pack(dict(zip_sha256=h,device=False,
        image=PIN,imports=lines,qualification_granted=False)))
