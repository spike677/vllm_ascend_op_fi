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


def _reports(action, result):
    _check(result['exit_code']==0 and not result.get('status_unknown') and
           not result.get('recovery_required'))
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


def _routes(action, result):
    """Only the samples from a complete, joined routing transaction may be paged.

    Keep both observations of a clean. Traffic can finish between the initial
    status and detach, so the two sets of records need not be identical.
    """
    from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
    _check(result['exit_code']==0 and not result.get('status_unknown')
           and not result.get('recovery_required') and not result.get('restart_required'))
    rows=result['ranks']
    ranks=[r['rank'] for r in rows]
    _check(len(ranks)==len(set(ranks))==4 and all(r['ok'] is True for r in rows))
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
           and len({r['boot'] for r in identities})==4)
    for group in groups:
        for identity,report in zip(identities,group,strict=True):
            state=report['stream']
            _check(report['pending_join'] is report['open_step'] is report['recovery_required'] is False
                   and not report['first_failure'] and report['domain_sha256']==group[0]['domain_sha256']
                   and state['generation']==report['epoch']==groups[0][0]['epoch']
                   and state['rank']==identity['rank'] and state['retained']==report['retained_steps']
                   and state['completed']==report['steps']==report['completed_steps']==group[0]['steps'])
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
    if routing:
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
        _check(rep.get('column_pages',[len(frames)])==ends)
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
        _check(isinstance(sizes,list) and 4<=len(sizes)<=4*MAX_PAGES)
        page=0
        for report in reports:
            frames=report['frames']
            ends=report.get('column_pages',[len(frames)])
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
        return result
    except (IndexError,KeyError,TypeError,ValueError,OverflowError,RecursionError) as exc:
        raise ValueError('SERVICE_INCOMPLETE_REPLY_CHECK_STATUS') from exc
