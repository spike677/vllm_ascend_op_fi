"""One local reply for a four-Worker stack, with bounded binary evidence pages.

The small envelope retains service state and every raw layer hash. Only the
base64 data of already joined reports can follow it. No repeat call, shared
file or mutable server cursor. A legacy reader sees a non-success envelope.
"""
from hashlib import sha256
import json

from fault_injection.b3.service_expert_pages import MAX_PAGES, MAX_WIRE, PAGE_BYTES, partition

CODE = 'SERVICE_EP_PAGES_V1'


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


def segments(action, wire, limit):
    """Only used after the controller has completed the original transaction."""
    result=json.loads(wire)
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
        _check(header['code']==CODE and header['action']==action and header['exit_code']==5
               and header['status_unknown'] is True)
        result=header['receipt']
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
    except (IndexError,KeyError,TypeError,ValueError,OverflowError) as exc:
        raise ValueError('SERVICE_INCOMPLETE_REPLY_CHECK_STATUS') from exc
