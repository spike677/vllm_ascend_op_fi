"""Import pinned DCAT2 text into a previously identified deployment. No admission."""
import argparse,sys,json,hashlib,ctypes
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
KIT=ROOT/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/yellow-kit'
sys.path[:0]=[str(ROOT),str(KIT)]
from dcatpfi_tools.records import CapabilityRecords,load,Refusal,sha_file,hexsha
from receipt import parse
from control import LOGITS,TP

def native_check(file,sha,symbols):
    if not hexsha(sha) or not symbols or not file.is_absolute() or sha_file(file)!=sha:
        raise Refusal('NATIVE_TRUST_BOUNDARY')
    try:lib=ctypes.CDLL(str(file))
    except OSError as exc:return dict(loaded=False,symbols={},reason=str(exc))
    return dict(loaded=True,symbols={s:hasattr(lib,s) for s in symbols},sha256=sha)

def import_yellow(db,text,link):
    # The frozen kit carries control and geometry but no model/package digest.
    # Require a separately obtained and reviewed deployment/evidence binding.
    verdict=parse(text)
    if (verdict['stage']!='tools' or db.size!=8 or verdict['model']!=link['model'] or
        db.key!=link['deployment_sha256'] or verdict['evidence']!=link['evidence_sha256'] or
        db.identity['launch'].get('ep')!=8 or link.get('verified') is not True):
        raise Refusal('DEPLOYMENT_JOIN_REQUIRED')
    fields=dict(line.split('=',1) for line in text.strip().splitlines())
    for key,name in [('LOGITS',LOGITS),('TP',TP)]:
        items=[]
        test=verdict['checks'].get(key,{})
        for rank in range(8):
            w=json.loads(fields[f'WORKER_{rank}'])
            if w.get('status')=='NOT_OBSERVED':continue
            c=w.get(key,{})
            items.append(dict(rank=rank,opened=w.get('status')=='PASS',read=c.get('reads',0)>0,
                restored=not verdict['differences'] and test.get('after')==test.get('before'),
                writes=c.get('writes',0),reads=c.get('reads',0),changed=c.get('changed',0),
                failed=c.get('failures',1),reason=' '.join(verdict['differences']),
                effect=test.get('fault')!=test.get('before')))
        db.validate(name,items,evidence=verdict['evidence'],origin='YELLOW')
    return verdict

def main():
    p=argparse.ArgumentParser()
    p.add_argument('config',type=Path)
    s=p.add_subparsers(dest='action',required=True)
    s.add_parser('list')
    for k in ('show','propose'):s.add_parser(k).add_argument('mechanism')
    y=s.add_parser('import-yellow')
    y.add_argument('text',type=Path)
    y.add_argument('link',type=Path)
    a=p.parse_args()
    c=load(a.config)
    db=CapabilityRecords(c['path'],c['slot'],c['deployment_identity'])
    if a.action=='import-yellow':
        print(json.dumps(import_yellow(db,a.text.read_text(encoding='utf-8-sig'),load(a.link)),indent=2))
    elif a.action=='propose':print(json.dumps(db.proposal(a.mechanism),indent=2))
    else:print('\n'.join(db.display(name=getattr(a,'mechanism',None))))
if __name__=='__main__':main()
