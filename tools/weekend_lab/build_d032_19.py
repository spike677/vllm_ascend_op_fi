"""Build a private D032 development wheel and an immutable input manifest. No code rewriting."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

from q4_compare19 import D,KIT,R,sha,pack,check,read,digest

ROOT=D.parents[1]
NAME='dcatpfi_d032_trial'
VER='0.1.0.dev1'
WHEEL=NAME+'-'+VER+'-py3-none-any.whl'
BASE='__init__ capabilities catalog core coverage delivery_scope environment lifecycle providers'
B3=('__init__ model_profile primitives quant quant_squeeze quant_squeeze_evidence quant_squeeze_join '
    'quant_squeeze_v2 readonly_v2_rows stack storage service_projection service_catalogue catalogue')
MODULES=tuple('fault_injection/'+m+'.py' for m in BASE.split())+tuple('fault_injection/b3/'+m+'.py' for m in B3.split())


def build(root=ROOT):
    dist=NAME+'-'+VER+'.dist-info/'
    entries={n:(root/n).read_bytes() for n in MODULES}
    entries['dcatpfi_trial19.py']=(root/'tools/weekend_lab/dcatpfi_trial19.py').read_bytes()
    modules={k:sha(v) for k,v in entries.items()}
    entries[dist+'METADATA']=('Metadata-Version: 2.1\nName: dcatpfi-d032-trial\nVersion: '+VER+'\nRequires-Python: >=3.10\n\n').encode()
    entries[dist+'WHEEL']=b'Wheel-Version: 1.0\nGenerator: dcatpfi-d032-trial\nRoot-Is-Purelib: true\nTag: py3-none-any\n\n'
    record=io.StringIO()
    w=csv.writer(record,lineterminator='\n')
    for n,b in sorted(entries.items()):
        h=base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b'=').decode()
        w.writerow((n,'sha256='+h,len(b)))
    w.writerow((dist+'RECORD','',''))
    entries[dist+'RECORD']=record.getvalue().encode()
    raw=io.BytesIO()
    with zipfile.ZipFile(raw,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for n,b in sorted(entries.items()):
            item=zipfile.ZipInfo(n)
            item.create_system=3
            item.external_attr=0o644<<16
            z.writestr(item,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    return raw.getvalue(),modules


def inputs(out):
    wheel,modules=build()
    check(build()==(wheel,modules),'REPRODUCE')
    check(digest(KIT)==read(R/'a2-check.json')['zip_sha256'],'REFERENCE_SAMPLE')
    with zipfile.ZipFile(KIT) as z:
        prompts=z.read('profiles/qbatch-r2/request.json')
    check(len(json.loads(prompts)['prompt'])==8,'SAMPLE')
    files={WHEEL:wheel,'prompts.json':prompts,'modules.json':pack(modules)}
    for p in (D/'d032_window19.py',D/'d032_trial19.sh',D/'q4_field17.py',D.parent/'card_scan.py',D.parent/'p3_docker_inventory.py'):
        files[p.name]=p.read_bytes()
    hashes={n:sha(data) for n,data in files.items()}
    files['inputs.json']=pack(hashes)
    files['SHA256SUMS']=''.join(sha(data)+'  '+n+'\n' for n,data in sorted(files.items())).encode()
    out.mkdir(parents=True,exist_ok=False)
    for n,b in files.items():(out/n).write_bytes(b)
    print(sha(wheel),len(modules),sha(files['inputs.json']))


if __name__=='__main__':inputs(Path(sys.argv[1]))
