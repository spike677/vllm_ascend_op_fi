"""One local reply for four Workers, with bounded evidence pages.

The small envelope retains service state and every raw layer hash. Only the
base64 layer data or joined route samples can follow it. No repeat call, shared
file or mutable server cursor. A legacy reader sees a non-success envelope.
"""
from hashlib import sha256
import json

from fault_injection.b3.service_expert_pages import MAX_PAGES, MAX_WIRE, PAGE_BYTES, partition

CODE = 'SERVICE_EP_PAGES_V1'
ROUTE_CODE = 'SERVICE_EP_ROUTE_PAGES_V1'


def _check(ok):
    if not ok:
        raise ValueError('SERVICE_INCOMPLETE_REPLY_CHECK_STATUS')


def _combined_reports(action, result, summary):
    """Only page the expert frames of one already reconciled activation."""
    from .service_combined import DECLARED
    key = summary['key']
    # Old summaries only supported the full pair. A reduced plan is fixed
    # by the controller before enable, never inferred from returned frames.
    roles = summary.get('planned_roles', ['qsa','expert'])
    reduced = roles == ['expert']
    _check(roles == ['qsa','expert'] or reduced and any(
        g.get('role')=='qsa' and g.get('reason')=='FUSED_PAIR_READER_UNBOUND'
        and g.get('layers') and len(g['layers'])==len(g.get('paths',[]))
        for g in summary.get('missing',[])))
    # The CLI may be running outside the serving environment. Validate the
    # returned activation rather than reselecting a task in the client.
    _check(type(key) is list and len(key)==4 and key[3] in DECLARED
           and type(key[2]) is int and key[2]>0 and key[1]
           and summary['operation'] and summary['binding'] and summary['qualification_granted'] is False)
    if action=='status':
        rows=result['ranks']
        events=[x['value']['report'] for x in rows]
        _check(result['active_key']['key']==key)
        identities=result['identity']
    else:
        _check(action=='clean' and result['outcome']=='applied' and result['recovery_proven'] is True)
        rows=result['evidence']['applied']
        events=[x['final'] for x in rows]
        identities=result['evidence']['prepared_workers']
        for old, row in zip(identities, rows, strict=True):
            _check(old['binding']==key and old['report']['operation']==summary['operation']
                   and set(old['report']['branches'])==set(roles)
                   and old['report']['branches']['expert']['frame_source']=='applied.final.prefix.v1'
                   and row['binding'] is None and row['boot']==old['boot']
                   and [row[k] for k in ('service','owner','generation','name')]==key)
    _check(len(rows)==len({x['rank'] for x in rows})==len({x['boot'] for x in identities})
           and len(rows) in (2,4))
    reports=[]
    for row, event, identity, item in zip(rows,events,identities,summary['members'],strict=True):
        ep=event['branches']['expert']
        totals=event['expert_totals']
        _check(row['rank']==identity['rank']==event['rank']==item['rank'] and row['ok'] is True
               and event['boot']==identity['boot'] and event['key']==key
               and event['operation']==summary['operation'] and set(event['branches'])==set(roles)
               and ep['pending_join'] is True and totals['pending_join'] is False
               and not ep['first_failure'] and not ep['recovery_required']
               and totals['readers']==item['expert_reads']
               and (item['qsa_reads']==item['qsa_changed_reads']==0 if reduced else
                    event['branches']['qsa']['readers']==item['qsa_reads'])
               and len(ep['paths'])==len(ep['frames'])>1
               and (not reports or ep['epoch']==reports[0]['epoch'] and ep['paths']==reports[0]['paths']))
        reports.append(ep)
    return reports


def _layered_route(action,result):
    from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
    header=result.get('active_key') if action=='status' else result.get('evidence')
    if not isinstance(header,dict) or header.get('name') not in (OVERFLOW_NAME,ROUTING_NAME):
        return False
    first=(result['ranks'][0]['value']['report'] if action=='status'
           else header['prepared_workers'][0]['report'])
    return 'frames' in first


def _validate_layers(action,result):
    from fault_injection.b3.service_expert_layers import decode_layers
    for report,identity,service,name in _routes(action,result,layered=True):
        for visits in decode_layers(report,identity['rank'],report['paths']):
            _check(all(row['operation']==report['epoch'] and row['name']==name
                       and row['run']==service and row['rank']==identity['rank']
                       and row['boot']==identity['boot'] for row in visits))


def _page_ends(report,route):
    field='route_pages' if route else 'column_pages'
    _check(('column_pages' if route else 'route_pages') not in report)
    return report.get(field,[len(report['frames'])])


def _reports(action, result):
    _check(result['exit_code']==0 and not result.get('status_unknown') and
           not result.get('recovery_required'))
    if _layered_route(action,result):
        return [report for report,*_ in _routes(action,result,layered=True)]
    summary = result.get('combined') if action=='status' else result.get('evidence',{}).get('combined')
    if summary is not None:
        return _combined_reports(action,result,summary)
    if 'resident_reads' in result:
        _check(action=='status' and 'resident_reads_unavailable' not in result)
        return _resident_reports(result)
    if action=='status':
        rows=result['ranks']
        records=[row['value']['report'] for row in rows]
        _check([row['rank'] for row in rows]==[x['rank'] for x in result['identity']])
    else:
        _check(action=='clean' and result['outcome']=='applied' and result['recovery_proven'] is True)
        rows=result['evidence']['applied']
        records=[row['final'] for row in rows]
        prefix=result['evidence']['prepared_workers']
        _check(len(prefix)==4 and all(item['report'].get('frame_source')=='applied.final.prefix.v1'
                and (item['rank'],item['boot'])==(row['rank'],row['boot'])
                for item,row in zip(prefix,rows,strict=True)))
    _check(len(rows)==len({row['rank'] for row in rows})==4 and all(row['ok'] is True for row in rows))
    for report in records:
        _check(report['pending_join'] is False and not report['first_failure']
               and not report['recovery_required'] and report['epoch']==records[0]['epoch']
               and report['paths']==records[0]['paths'] and len(report['paths'])==len(report['frames'])>1
               and set(report['column_returns'])==set(report['paths']))
    return records


def _resident_reports(result):
    """Transport only four already reconciled reports for the active held scope."""
    key=result['active_key']['key']
    data=result['resident_reads']
    workers=data['workers']
    _check(data['schema']==1 and key[0]==result['service'] and len(workers)==4
           and key[3]==result['active_key']['name'] and len({w['worker']['rank'] for w in workers})==4)
    for part,identity,row in zip(workers,result['identity'],result['ranks'],strict=True):
        worker=part['worker']
        report=row['value']['report']
        _check(worker['rank']==identity['rank']==row['rank'] and worker['boot']==identity['boot']
               and worker['stage']=='status' and worker['run']==key[0] and worker['binding']==key
               and worker['ok'] is worker['synchronized'] is row['ok'] is True
               and row['value']['recipe']['name']==key[3] and report['joined'] is True
               and report['recovery']=='RESTART_REQUIRED' and report['scope']=='all_routed_w4_only'
               and report['observations']==data['observations'] and report['readback']==data['readbacks']
               and report['steps']==worker['report']['steps']>0
               and len(report['layer_reads'])==len(part['frames'])>1)
    return workers


def _json(value):
    return json.dumps(value,allow_nan=False,separators=(',',':')).encode()+b'\n'


def _routes(action, result, *, layered=False):
    """Only the samples from a complete, joined routing transaction may be paged.

    Keep both observations of a clean. Traffic can finish between the initial
    status and detach, so the two sets of records need not be identical.
    """
    from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
    _check(result['exit_code']==0 and not result.get('status_unknown')
           and not result.get('recovery_required') and not result.get('restart_required'))
    rows=result['ranks']
    ranks=[r['rank'] for r in rows]
    _check(len(ranks)==len(set(ranks)) and (len(ranks)==4 or layered and len(ranks)==2)
           and all(r['ok'] is True for r in rows))
    if action=='status':
        active=result['active_key']
        key=active['key']
        service,owner,generation,name=key
        identities=result['identity']
        _check([r['rank'] for r in identities]==ranks and service==result['service']
               and owner==active['owner'] and name==active['name']
               and all(r['value']['recipe']['name']==name and r['value']['owner']==owner for r in rows))
        groups=[[r['value']['report'] for r in rows]]
    else:
        _check(action=='clean' and result['active_key'] is None and result['outcome']=='applied'
               and result['recovery_proven'] is True)
        ev=result['evidence']
        stamp=ev['stamp']
        service,owner,generation,name=stamp['service'],stamp['owner'],stamp['generation'],ev['name']
        key=[service,owner,generation,name]
        identities=ev['prepared_workers']
        applied=ev['applied']
        _check(stamp['action']=='disable' and ev['profile']=='exclusive-q4'
               and [r['rank'] for r in identities]==[r['rank'] for r in applied]==ranks)
        for before,after,verified in zip(identities,applied,rows,strict=True):
            _check(before['binding']==key and before['ok'] is after['ok'] is True
                   and before['boot']==after['boot']==verified['boot']
                   and after['stage']=='applied' and verified['stage']=='verify'
                   and after['operation']==ev['operation']==verified['operation']
                   and after['name']==verified['name']==name
                   and all(after[k]==verified[k]==v for k,v in stamp.items())
                   and before['report']['ticket']==after['final']['ticket'])
        groups=[[r['report'] for r in identities],[r['final'] for r in applied]]
    _check(name in (OVERFLOW_NAME,ROUTING_NAME) and type(generation) is int and generation>0
           and len({r['boot'] for r in identities})==len(ranks))
    for group in groups:
        for identity,report in zip(identities,group,strict=True):
            state=report['stream']
            if layered:
                paths=report['paths']
                _check(paths==groups[0][0]['paths'] and type(state) is list
                       and len(state)==len(paths)==len(set(paths))==len(report['frames'])>1
                       and 'column_pages' not in report and set(report['by_path'])==set(paths)
                       and report['first_failure'] is None and report.get('first_step',1)==1)
            else:
                state=[state]
            _check(report['pending_join'] is report['open_step'] is report['recovery_required'] is False
                   and not report['first_failure'] and report['domain_sha256']==group[0]['domain_sha256']
                   and report['epoch']==groups[0][0]['epoch']
                   and report['steps']==report['completed_steps']==group[0]['steps']
                   and all(s['generation']==report['epoch'] and s['rank']==identity['rank']
                           and s['retained']==report['retained_steps']
                           and s['completed']==report['steps'] for s in state))
            yield report,identity,service,name


def _samples(report, identity, service, name):
    records=report['records']
    _check(type(records) is list and len(records)==report['retained_steps'] and
           all(row['operation']==report['epoch'] and row['name']==name and row['run']==service
               and row['rank']==identity['rank'] and row['boot']==identity['boot'] and row['step']==step
               for step,row in enumerate(records,1)))
    return records


def segments(action, wire, limit, *, routing=False):
    """Only used after the controller has completed the original transaction."""
    result=json.loads(wire)
    if _layered_route(action,result):
        _check(routing)
        _validate_layers(action,result)
    elif routing:
        pages=[]
        for entry in _routes(action,result):
            data=_json(_samples(*entry))
            _check(len(data)<=min(limit,PAGE_BYTES))
            pages.append(data)
            entry[0]['records']=None
        _check(sum(map(len,pages))<=MAX_WIRE)
        header=_json(dict(code=ROUTE_CODE,exit_code=5,status_unknown=True,action=action,
                          receipt=result,lengths=list(map(len,pages)),sha256=sha256(wire).hexdigest()))
        _check(len(header)<=limit)
        return [header,*pages]
    reports=_reports(action,result)
    pages=[]
    sizes=[]
    for rep in reports:
        frames=rep['frames']
        ends=partition(frames)
        _check(_page_ends(rep,_layered_route(action,result))==ends)
        begin=0
        for end in ends:
            lengths=[]
            chunks=[]
            for frame in frames[begin:end]:
                chunk=frame['data'].encode('ascii')
                frame['data']=None
                lengths.append(len(chunk))
                chunks.append(chunk)
            data=b''.join(chunks)
            _check(0<len(data)<=min(PAGE_BYTES,limit))
            sizes.append(lengths)
            pages.append(data)
            begin=end
    header=_json(dict(code=CODE,exit_code=5,status_unknown=True,action=action,
                      receipt=result,lengths=sizes,sha256=sha256(wire).hexdigest()))
    _check(len(header)<=limit)
    return [header,*pages]


def read_pages(stream, action, header, limit):
    """Reconstruct exactly one reply or return no result, including on a short read."""
    try:
        _check(header['code'] in (CODE,ROUTE_CODE) and header['action']==action and header['exit_code']==5
               and header['status_unknown'] is True)
        result=header['receipt']
        if header['code']==ROUTE_CODE:
            entries=list(_routes(action,result))
            lengths=header['lengths']
            _check(type(lengths) is list and len(lengths)==len(entries)
                   and all(type(n) is int and 0<n<=min(limit,PAGE_BYTES) for n in lengths)
                   and sum(lengths)<=MAX_WIRE)
            for entry,n in zip(entries,lengths,strict=True):
                _check(entry[0]['records'] is None)
                data=stream.read(n)
                _check(len(data)==n)
                entry[0]['records']=json.loads(data)
                _check(_json(_samples(*entry))==data)
            _check(sha256(_json(result)).hexdigest()==header['sha256'])
            return result
        reports=_reports(action,result)
        sizes=header['lengths']
        _check(isinstance(sizes,list) and len(reports)<=len(sizes)<=len(reports)*MAX_PAGES)
        page=0
        for report in reports:
            frames=report['frames']
            ends=_page_ends(report,_layered_route(action,result))
            _check(type(ends) is list and 0<len(ends)<=MAX_PAGES and ends[-1]==len(frames))
            begin=total=0
            for end in ends:
                lengths=sizes[page]
                page+=1
                _check(type(end) is int and begin<end<=len(frames) and type(lengths) is list
                       and len(lengths)==end-begin and all(type(x) is int and x>0 for x in lengths)
                       and sum(lengths)<=min(limit,PAGE_BYTES))
                total+=sum(lengths)
                _check(total<=MAX_WIRE)
                data=stream.read(sum(lengths))
                _check(len(data)==sum(lengths))
                offset=0
                for frame,n in zip(frames[begin:end],lengths,strict=True):
                    _check(set(frame)=={'size','sha256','data'} and frame['data'] is None)
                    frame['data']=data[offset:offset+n].decode('ascii')
                    offset+=n
                begin=end
            _check(ends==partition(frames))
        _check(page==len(sizes) and sha256(_json(result)).hexdigest()==header['sha256'])
        if _layered_route(action,result):
            _validate_layers(action,result)
        return result
    except (IndexError,KeyError,TypeError,ValueError,OverflowError,RecursionError) as exc:
        raise ValueError('SERVICE_INCOMPLETE_REPLY_CHECK_STATUS') from exc
