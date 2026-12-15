"""Assemble the optional read-only wheel using verbatim, reviewed source modules."""
import base64
import csv
import hashlib
import io
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/upgrade19'
NAME='dcatpfi_field'
VER='0.1.0.dev1'
WHEEL=OUT/(NAME+'-'+VER+'-py3-none-any.whl')
SOURCES=['__init__.py','worker.py','contract.py','__main__.py']

def build(root=ROOT,catalog=OUT/'discovery-catalog.json'):
    dist=NAME+'-'+VER+'.dist-info/'
    entries={NAME+'/'+s:(root/NAME/s).read_bytes() for s in SOURCES}
    entries[NAME+'/discovery-catalog.json']=catalog.read_bytes()
    entries[dist+'METADATA']=('Metadata-Version: 2.1\nName: dcatpfi-field\nVersion: '+VER+'\nRequires-Python: >=3.10\n\n').encode()
    entries[dist+'WHEEL']=b'Wheel-Version: 1.0\nGenerator: dcatpfi-field\nRoot-Is-Purelib: true\nTag: py3-none-any\n\n'
    record=io.StringIO()
    w=csv.writer(record,lineterminator='\n')
    for n,b in sorted(entries.items()):
        h=base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b'=').decode()
        w.writerow((n,'sha256='+h,len(b)))
    w.writerow((dist+'RECORD','',''))
    entries[dist+'RECORD']=record.getvalue().encode()
    raw=io.BytesIO()
    with zipfile.ZipFile(raw,'w') as z:
        for n,b in sorted(entries.items()):
            item=zipfile.ZipInfo(n)
            item.create_system=3
            item.external_attr=0o644<<16
            z.writestr(item,b)
    return raw.getvalue()

if __name__=='__main__':
    b=build()
    if b!=build():raise ValueError('REBUILD_DRIFT')
    WHEEL.write_bytes(b)
    print(WHEEL.name,len(b),hashlib.sha256(b).hexdigest())
