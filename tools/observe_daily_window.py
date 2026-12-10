"""Read window state, optionally download sealed evidence; never control service."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from prepare_ca66_v1_no_device import remote

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('window');p.add_argument('--tail',action='store_true');p.add_argument('--archive',action='store_true');p.add_argument('--items',action='store_true');p.add_argument('--brief',action='store_true');a=p.parse_args()
    assert a.window.startswith('w') and a.window[1:].isdigit()
    base='/home/dcat-q38-full-20261201/daily-20261209/'+a.window
    code='import pathlib,json,hashlib,tarfile; p=pathlib.Path('+repr(base)+')\n'
    code+='s=json.loads((p/"state.json").read_bytes());result=dict(state=s)\n'
    if a.tail:
        code+='result["server_tail"]=(p/"server.log").read_text(errors="replace")[-3500:] if (p/"server.log").exists() else ""\n'
    if a.items:
        code+='''result['items']=[]
for name in s.get('completed',[]):
 folder=p/'items'/name.replace('.','_');review=json.loads((folder/'review.json').read_bytes())
 metric=review.get('effect_validation4',{})
 row=dict(name=name,status='CONTROLLER_PASSED_PENDING_INDEPENDENT_REVIEW',answer_changed=review['answer_changed'],restored=review['same_instance_bitwise_restored'],audit_zero=review['all_rank_audit_zero'],delta_nll=metric.get('delta_nll'),ppl_ratio=metric.get('ppl_ratio'),measurement_status=metric.get('status','PENDING_VALIDATION4'))
 for verb in ('inject','clean'):row[verb+'_seconds']=json.loads((folder/(verb+'.json')).read_bytes())['seconds']
 result['items'].append(row)
'''
    if a.archive:
        code+='''assert s['window_closed'] and s['isolation_removed'],'WINDOW_STILL_ACTIVE'
hashes=json.loads((p/'SHA256SUMS.json').read_bytes())
for n,h in hashes.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
out=p.with_name(p.name+'-originals.tar.gz')
if not out.exists():
 with tarfile.open(out,'w:gz') as t:t.add(p,arcname=p.name)
result['archive']=dict(path=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),files=len(hashes))
'''
    code+='print(json.dumps(result))'
    r=json.loads(remote(code));folder=ROOT/'.codex-tmp/daily-20261209'/a.window;folder.mkdir(parents=True,exist_ok=True)
    (folder/'observed-state.json').write_text(json.dumps(r['state'],indent=2)+'\n')
    if a.items:(folder/'items-progress.json').write_text(json.dumps(r['items'],indent=2)+'\n')
    if a.archive:
        archive=folder/'originals.tar.gz'
        subprocess.run(['scp','npu-dual:'+r['archive']['path'],str(archive)],check=True,capture_output=True)
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==r['archive']['sha256']
        target=folder/'originals';target.mkdir(exist_ok=True)
        with tarfile.open(archive) as t:t.extractall(target,filter='data')
        manifest=json.loads((target/a.window/'SHA256SUMS.json').read_bytes())
        for n,h in manifest.items():assert hashlib.sha256((target/a.window/n).read_bytes()).hexdigest()==h,n
        (folder/'download-receipt.json').write_text(json.dumps(r['archive'],indent=2)+'\n')
    import contextlib,io
    from generate_daily_progress import main as progress
    from generate_current_evidence_state import main as current
    with contextlib.redirect_stdout(io.StringIO()):
        progress()
        docs=ROOT/'docs/v1.1-20261206/entry-audit-20261207';index_path=docs/'current-evidence-index.json'
        index=json.loads(index_path.read_bytes())
        index['sources']['daily-capability-state-20261209.json']=hashlib.sha256((docs/'daily-capability-state-20261209.json').read_bytes()).hexdigest()
        index_path.write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        arguments=__import__('sys').argv;__import__('sys').argv=['generate_current_evidence_state.py']
        try:current()
        finally:__import__('sys').argv=arguments
    if a.brief and 'items' in r:r['items']=r['items'][-1:]
    print(json.dumps(r,ensure_ascii=False))


if __name__=='__main__':main()
