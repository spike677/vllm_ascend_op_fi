"""Generate expected hashes from the image recorded in the immutable rc1 release."""
from v4_1214 import *
import io,zipfile
code=ROOT.parent/'blue-b3-docs-20261206/releases/demoncat-pfi-rc1-20261207/demoncat-pfi-rc1-code-20261207.zip'
assert sha(code.read_bytes())=='f756c6814466f71d33c95472ffd460370d5282f607f2253462c26350669ce102'
image=json.loads(zipfile.ZipFile(code).read('runtime-requirements.json'))['image_id_verified']
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    for f in ['__init__.py','records.py','deployment_metadata.py','frozen_identity.py']:
        z.write(ROOT/'dcatpfi_tools'/f,'dcatpfi_tools/'+f)
py="""import sys,base64,json
open('/tmp/preflight.zip','xb').write(base64.b64decode(sys.stdin.read()))
sys.path.insert(0,'/tmp/preflight.zip')
from dcatpfi_tools.frozen_identity import installed_content
print(json.dumps(installed_content(('torch','torch_npu','vllm','vllm_ascend'))))"""
data=remote("""import subprocess,shutil
assert shutil.disk_usage('/home').free>10*2**30
print(subprocess.check_output(['docker','run','-i','--rm','--network','none','--entrypoint','python',%r,'-I','-B','-c',%r],input=%r,timeout=300).decode())
"""%(image,py,base64.b64encode(buf.getvalue())))
result=json.loads(data)
print(result)
assert len(result)==4 and all(result.values())
(OUT/'rc1-content.json').write_bytes(pack(dict(image=image,package_content=result,
    source=sha((ROOT/'dcatpfi_tools/frozen_identity.py').read_bytes()))))
