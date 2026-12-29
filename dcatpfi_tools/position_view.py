"""Deployment-local report access. No provider calls and no ledger updates."""
import json
import hashlib
from pathlib import Path
from .records import CapabilityRecords, load, Refusal, dummy_model
from .b3_public_names import PUBLIC


def label(row):
    state=row['prediction']['state']
    if state=='NOT_APPLICABLE':return '不适用'
    if state in ('NO_MATCHER','INCOMPATIBLE') or row['implementation_status']=='EVIDENCE_SUPPLEMENT':
        return '需要适配'
    if (row['implementation_status']=='FORMAL_PASS' and not dummy_model(row['deployment_identity'])
            and row['prediction'].get('open')):
        return '可用'
    return '未验证'


def view(path,public=None,library_row=None):
    cfg=load(path)
    db=CapabilityRecords(cfg['path'],cfg['slot'],cfg['deployment_identity'])
    records=db.rows()
    if not records:raise Refusal('DEPLOYMENT_IDENTITY_MISMATCH')
    items={}
    for p,meta in PUBLIC.items():
        if public and public!=p:continue
        if library_row is not None and library_row not in meta['source_rows']:continue
        for name in meta['internal_names']:
            if name in records:
                r=records[name]
                items[name]=dict(public=p,state=label(r),reason=r['prediction']['reason'])
    lines=[x['public']+' · '+x['state']+' · '+k for k,x in items.items()]
    if not items:raise Refusal('RECOGNITION_REQUIRED')
    result=dict(exit_code=0,deployment_sha256=db.key,ledger_view=lines,variants=items)
    if public and cfg.get('diagnostics'):
        from .position_diagnostics import render
        raw=Path(cfg['diagnostics']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=cfg['diagnostics_sha256']:
            raise Refusal('REPORT_DRIFT')
        obj=json.loads(raw)
        if obj['deployment_sha256']!=db.key or obj['slot']!=db.slot:
            raise Refusal('REPORT_DEPLOYMENT_DRIFT')
        for k,v in items.items():
            from .records import digest
            report=obj['reports'][k]
            if report['record_sha256']!=digest(records[k]):
                raise Refusal('REPORT_LEDGER_DRIFT')
            v['diagnostic']=report
            lines.extend(render(report))
    return result
