"""Reuse the sealed V2 readonly window with the checked three-channel kit."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def main():
    base=Path(__file__).resolve().parent
    manifest=json.loads((base/'upload-sha256.json').read_bytes())
    for name,expected in manifest.items():
        path=(base/name).resolve()
        assert path.is_relative_to(base) and hashlib.sha256(path.read_bytes()).hexdigest()==expected,name
    spec=importlib.util.spec_from_file_location('readonly_window_base',base/'run_window_base.py')
    window=importlib.util.module_from_spec(spec);spec.loader.exec_module(window)
    window.BASE=base;window.PORT=19594
    original_http=window.http
    def http(path,body=None,timeout=300):
        if path=='/v11/contracts/capture/start':
            body=dict(body,channels='three_channel')
        return original_http(path,body,timeout)
    window.http=http
    assert len(sys.argv)==2 and sys.argv[1] in ('w02','w03','w04')
    number=sys.argv[1]
    ok=window.run('qwen4',number)
    root=base/('qwen4-'+number)
    # Collection and verification stay separate. No injection capability is
    # installed or inferred from a wrapped-but-unobserved API.
    if not ok:return False
    rows=json.loads((root/'capture-stop.json').read_bytes())['ranks']
    post=json.loads((root/'post-survey-comparison.json').read_bytes())
    restoration=json.loads((root/'isolation-restoration.json').read_bytes())
    complete=(sorted(r['rank'] for r in rows)==[0,1] and all(r['complete'] for r in rows))
    channels=all(all(r.get('channels',{}).get(k,0)>0 for k in
                     ('dispatch','python_api_wrapper','module_hook')) for r in rows)
    report=dict(capture_complete=complete,three_channels_observed=channels,
        post_survey_logits_equal=post['equal'],service_restore_complete=all(x['exit_code']==0 for x in restoration),
        ranks=[dict(rank=r['rank'],channels=r.get('channels'),coverage_limits=r.get('coverage_limits'),
                    api_inventory=r.get('api_inventory')) for r in rows],
        injection_available=False,qualification_granted=False)
    report['status']='COLLECTED_FOR_INDEPENDENT_REVIEW' if all((complete,channels,post['equal'],report['service_restore_complete'])) else 'READONLY_CHECK_FAILED'
    window.write(root/'three-channel-check.json',report)
    window.write(root/'SHA256SUMS.json',{str(p.relative_to(root)):window.sha(p) for p in root.rglob('*')
                                       if p.is_file() and p.name!='SHA256SUMS.json'})
    print(json.dumps({k:v for k,v in report.items() if k!='ranks'}),flush=True)
    return report['status']=='COLLECTED_FOR_INDEPENDENT_REVIEW'


if __name__=='__main__':raise SystemExit(not main())
