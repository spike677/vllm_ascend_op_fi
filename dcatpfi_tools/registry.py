"""Registry commands for the written DemonCAT contract; no runtime authority grants."""
import argparse,json,os,sys
from pathlib import Path
from .records import Refusal,load,validate_metadata,verify_l3,resolve,generate,export_cfe,digest,canonical
from . import sessions
from .deployment_metadata import effect_absent,deployment_view

from contextvars import ContextVar
_DISPLAY=ContextVar("registry_display",default=None)
def output(value):
    display=_DISPLAY.get()
    if display:display.emit(value)
    else:print(json.dumps(value,ensure_ascii=False,indent=2))
def session_line(s):return '会话='+str(s.get('session_name','无'))+' 部署='+str(s.get('deployment_identity','未连接'))+' 模式='+str(s.get('mode','STATIC'))
def environment_lines(info,mechanism=None):
    for row in info.get('candidates',[]):
        if mechanism is not None and row.get('mechanism')!=mechanism:continue
        env=row.get('environment_admission')
        if not env:continue
        output(dict(mechanism=row['mechanism'],environment=env,
                    message=env['environment_message'],qualification_granted=env['qualification_granted']))
def parser():
    p=argparse.ArgumentParser(prog='dcatpfi-registry');p.add_argument('--metadata',default=str(Path(__file__).with_name('metadata.json')));p.add_argument('--l3-registry')
    commands=p.add_subparsers(dest='action',required=True)
    for action in ('list','show','enable','status','disable','session-write'):
        q=commands.add_parser(action)
        if action in ('show','enable','disable'):q.add_argument('mechanism')
        if action=='status':q.add_argument('mechanism',nargs='?')
        q.add_argument('--socket');q.add_argument('--session');q.add_argument('--product-cli',default='dcatpfi-product');q.add_argument('--json',action='store_true')
        if action=='list':q.add_argument('--class',dest='class_id');q.add_argument('--row',type=int);q.add_argument('--all',action='store_true')
        if action=='enable':q.add_argument('--param',action='append',default=[]);q.add_argument('--check',action='store_true')
        if action=='session-write':q.add_argument('--output')
    q=commands.add_parser('export-cfe');g=q.add_mutually_exclusive_group(required=True);g.add_argument('--output');g.add_argument('--output-dir');q.add_argument('--l3-registry',dest='export_l3')
    q=commands.add_parser('generate-l3');q.add_argument('--output',required=True);q.add_argument('--inputs',required=True);q.add_argument('--admission-records',required=True)
    commands.add_parser('validate')
    return p

def _run(argv=None):
    a=parser().parse_args(argv)
    try:
        if a.action=='enable' and a.param:
            output(dict(error='PARAMETERS_NOT_SUPPORTED_V1',hint='请使用命名变体',exit_code=2));return 2
        metadata=load(a.metadata)['mechanisms'];validate_metadata(metadata)
        indexed=None
        if a.action in ('list','show','enable','status','disable') and not (a.socket or a.session or a.l3_registry):
            from .service_index import resolve as index_resolve
            name=resolve(a.mechanism,metadata)['mechanism'] if getattr(a,'mechanism',None) else None
            if a.action=='status' and name is None:
                value=query_all();output(value);return value['exit_code']
            indexed=index_resolve(name)
            if _DISPLAY.get():
                _DISPLAY.get().mechanism=name
                _DISPLAY.get().log_path=Path(indexed['socket']).parent.parent/'vllm-host.log'
            a.socket=indexed['socket'];a.l3_registry=indexed['l3_registry'];a.product_cli=None
            # Bounded control transport: routing does not query provider state.
            # The authenticated host checks the exact active mechanism itself.
            if a.action in ('status','disable'):
                from .product import invoke as direct
                response=direct(a.socket,a.action,name)
                output(response);return response['exit_code']
        l3path=getattr(a,'export_l3',None) or a.l3_registry
        l3=load(l3path) if l3path else dict(records=[]);records=l3['records'];verify_l3(records)
        if a.action=='generate-l3':
            result=generate(metadata,load(a.inputs),load(a.admission_records),Path(a.inputs).resolve().parent)
            with Path(a.output).open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
            output(dict(records=len(result['records']),registry_sha256=digest(result)));return 0
        if a.action=='export-cfe':
            modes=('PRODUCT_REGISTERED','PRODUCT_ACCEPTANCE_ONLY') if a.output_dir else ('PRODUCT_REGISTERED',)
            results=[]
            for mode in modes:
                text,names=export_cfe(metadata,records,mode)
                target=Path(a.output_dir)/('cfe-product.cnf' if mode=='PRODUCT_REGISTERED' else 'cfe-acceptance.cnf') if a.output_dir else Path(a.output)
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('x',encoding='utf8') as f:f.write(text)
                results.append(dict(mode=mode,mechanisms=names,path=str(target),not_exported=[m['mechanism'] for m in metadata if m['mechanism'] not in names]))
            output(dict(schema='demoncat.cfe.export.v1',files=results));return 0
        if a.action=='validate':
            formal={r['mechanism'] for r in records if r['implementation_status']=='FORMAL_PASS'}
            output(dict(mechanisms=len(metadata),records=len(records),nonformal=[m['mechanism'] for m in metadata if m['mechanism'] not in formal]));return 0
        if a.action=='session-write':
            if not a.socket:raise Refusal('SOCKET_REQUIRED',2)
            s=sessions.write_session(a.socket,a.session or 'default',a.product_cli,records,a.output);print(session_line(s));output(s);return 0
        if indexed is not None and a.action=='list':
            views=[]
            for name in indexed['service']['mechanisms']:
                route=index_resolve(name)
                if route['service']['service_id']!=indexed['service']['service_id']:raise Refusal('SERVICE_INDEX_GENERATION_CHANGED',5)
                views.append(sessions.select(route['socket'],None,None))
            modes={v['mode'] for v in views}
            if len(modes)!=1:raise Refusal('SERVICE_INDEX_MIXED_MODE',5)
            s=dict(session_name=indexed['service']['service_id'],mode=modes.pop(),
                deployment_identity='PER_MECHANISM',deployment_sha256=None,
                candidates=[c for v in views for c in v['candidates']])
        else:s=sessions.select(a.socket,a.session,a.product_cli,required=a.action not in ('list','show'))
        info=s or {};available={r['mechanism'] for r in info.get('candidates',[])}
        current=sessions.match_records(records,info)
        if a.action in ('list','show'):
            # Closed/E0 records may be absent from runtime candidates. Display
            # them only for an exact current deployment, never for enable.
            current += [r for r in records if r['mechanism'] not in available
                        and r.get('mode')==info.get('mode')
                        and r.get('deployment_sha256') is not None
                        and r.get('deployment_sha256')==info.get('deployment_sha256')]
        by={r['mechanism']:r for r in current}
        if a.action=='list':
            groups={}
            for m in metadata:
                record=by.get(m['mechanism']);app=(record or {}).get('applicability','PENDING_REVIEW')
                if not a.all and record is None:continue
                if a.class_id and m['class_id']!=a.class_id:continue
                if a.row and a.row not in [r['row'] for r in m['coverage']]:continue
                groups.setdefault(m['class_id'],[]).append(dict(m,record=record,**deployment_view(record)))
            output(dict(session=s,groups=groups,deployment_profile=l3.get('deployment_profile'),exit_code=0))
            return 0
        meta=resolve(a.mechanism,metadata,available if s else None) if a.mechanism else None
        if a.action=='show':
            record=by.get(meta['mechanism'])
            from demoncat.runtime.vllm_ascend.worker_extension.product_policy import notices
            data=dict(meta,session=s,registration=record,warnings=notices(meta['mechanism']),**deployment_view(record))
            output(data)
            return 0
        if a.action=='enable':
            if a.check:raise Refusal('CHECK_REQUIRES_PHASE_B')
            record=by.get(meta['mechanism'])
            if record and effect_absent(record):raise Refusal('EFFECT_NOT_ESTABLISHED_E0')
            allowed={'FORMAL_PASS'} if info['mode']=='PRODUCT_REGISTERED' else {'FORMAL_PASS','CPU_PASSED','DEV_VERIFIED'}
            if (record or {}).get('live_projection_only') is True:allowed={'UNVERIFIED_ENVIRONMENT'}
            if not record or record['implementation_status'] not in allowed or record.get('applicability') not in ('AVAILABLE','ACCEPTANCE_REQUIRED') or meta['mechanism'] not in available:raise Refusal('PRODUCT_NOT_REGISTERED_OR_NOT_APPLICABLE')
            if _DISPLAY.get():_DISPLAY.get().context['target_record']={'resolved_targets':record.get('resolved_targets')}
        if a.action=='disable' and meta:
            # Never close an unrelated active mechanism by passing a display-only name.
            active=sessions.invoke(a.product_cli,info['socket_path'],'status')
            name=active.get('mechanism')
            if name!=meta['mechanism']:raise Refusal('ACTIVE_MECHANISM_UNPROVEN_OR_MISMATCH')
        if a.product_cli is None:
            from .product import invoke as direct
            response=direct(info['socket_path'],a.action,meta['mechanism'] if a.action=='enable' else None)
        else:response=sessions.invoke(a.product_cli,info['socket_path'],a.action,meta['mechanism'] if a.action=='enable' else None)
        from demoncat.runtime.vllm_ascend.worker_extension.product_policy import notices
        output(dict(response,session=s,mechanism=meta['mechanism'] if meta else None,
            warnings=notices(meta['mechanism']) if meta and a.action=='enable' else []));return response.get('exit_code',0)
    except Refusal as e:output(dict(error=str(e),exit_code=e.code));return e.code
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as e:output(dict(error=str(e),exit_code=5));return 5
def query_all():
    from .service_index import read,resolve as route
    from .product import invoke
    service=read(); rows=[]
    for name in service['mechanisms']:
        try:
            resolved=route(name)
            if resolved['service']['service_id']!=service['service_id']:raise Refusal('SERVICE_INDEX_GENERATION_CHANGED',5)
            reply=invoke(resolved['socket'],'status',name)
            value=reply.get('result') or {}
            if reply.get('exit_code')==4 and reply.get('error')=='PRODUCT_SESSION_NOT_ACTIVE':state='INACTIVE';reason=None
            elif reply.get('exit_code') or not value.get('counts',{}).get('complete'):
                state='UNKNOWN';reason=reply.get('error') or 'RANK_UNREACHABLE_OR_UNOBSERVED'
            else:state='ACTIVE' if value.get('enabled') is True else 'INACTIVE';reason=None
            rows.append(dict(mechanism=name,state=state,reason=reason,owner=value.get('owner'),
                             generation=(reply.get('presentation') or {}).get('generation'),response=reply))
        except (OSError,ValueError,RuntimeError,Refusal) as error:
            rows.append(dict(mechanism=name,state='UNKNOWN',reason=str(error)))
    return dict(schema='dcat.sessions.query.v1',exit_code=5 if any(r['state']=='UNKNOWN' for r in rows) else 0,sessions=rows)

def main(argv=None):
    a=parser().parse_args(argv)
    if a.action not in ('list','show','enable','status','disable'):return _run(argv)
    from .presentation import Presentation
    try:display=Presentation(a.action,as_json=a.json)
    except (OSError,ValueError) as error:
        print('操作未执行：无法保留完整原件 '+str(error));return 5
    token=_DISPLAY.set(display);display.mechanism=getattr(a,'mechanism',None);display.progress()
    try:
        code=_run(argv)
        if not display.finished:display.emit(dict(exit_code=code,error='OPERATION_RESULT_MISSING'))
        return code
    finally:
        _DISPLAY.reset(token);display.stop.set()
        if not display.stream.closed:display.stream.close()

if __name__=='__main__':raise SystemExit(main())
