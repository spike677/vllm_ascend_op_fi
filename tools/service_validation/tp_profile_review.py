"""Tie an optional TP profiler interval to its exact Worker, generation and send."""
from hashlib import sha256
import json
import math
from pathlib import Path

from .dedicated_effects import Archive
from .tp_entry_review import check


def correlation(profile, identity, opened, first):
    key=tuple(opened['active_key']['key'])
    site=opened['evidence']['site']
    check(profile['attempt']==1 and profile['error'] is None and profile['measurement_only'] is True
          and not profile['actual_symbol_proven'] and profile['stopped'] is True
          and profile['returned'] is True, 'CAPTURE_STOP')
    check(all(profile[k]==identity[k] for k in ('boot','pid','tp','rank'))
          and profile['generation']==key[2] and profile['operation']==sha256(repr((key,site)).encode()).hexdigest(),
          'CAPTURE_IDENTITY')
    source=first['send']
    check(first['step']==1 and all(profile[k]==source[k] for k in ('device','ptr','dtype','shape'))
          and math.prod(source['shape'])==profile['elements']
          and first['reader']==first['published'], 'CAPTURE_SEND')
    check(profile['before']==profile['after'] and profile['before']['communication_group']
          and type(profile['before']['collective_stream_id']) is int
          and profile['before']['collective_stream_id']>=0, 'CAPTURE_GROUP')
    check(0<profile['begin_ns']<=profile['return_ns']<=profile['synchronized_ns']
          and type(profile['thread']) is int and profile['thread']>0, 'CAPTURE_TIME')
    return profile['before']['communication_group']


def raw_profile(a, profile):
    rank=profile['rank']
    prefix='tp-g%d-r%d/'%(profile['generation'],rank)
    files={n:digest for n,digest in a.manifest.items() if n.startswith(prefix)}
    dirs={n.split('/')[1] for n in files}
    check(len(dirs)==1 and next(iter(dirs)).startswith(prefix[:-1]+'_'+str(profile['pid'])+'_'),
          'CAPTURE_FOLDER')
    base=prefix+next(iter(dirs))+'/'
    info=a.doc(base+'profiler_info_'+str(rank))
    check(info['rank_id']==rank and info['start_info']['start_monotonic']<=profile['begin_ns']
          and info['end_info']['MonotonicTimeEnd']>=profile['synchronized_ns'],'CAPTURE_CLOCK')
    traces={x[len(base):].split('/')[0] for x in files if x.startswith(base+'PROF_')}
    check(len(traces)==1,'CAPTURE_INTERVAL')
    sub=base+next(iter(traces))+'/'
    for suffix in ('aging.compact.hccl_op_info.slice_0','unaging.additional.hccl_info.slice_0'):
        key=sub+'host/data/'+suffix
        check(key in files and a.file.getmember('device/'+key).size>0, 'CAPTURE_HCCL_FILES')
    return dict(root=sub,files=len(files),manifest=sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
                profile_info=files[base+'profiler_info_'+str(rank)+'.json'])


def review(directory, receipt):
    archive=Archive(directory)
    try:
        check(receipt.get('measurement_only') is True and receipt['members']==[0,1]
              and receipt['archive']==archive.metadata['archive'] and receipt['wheel']==archive.metadata['wheel']
              and not receipt['native_proven'] and not receipt['qualification_granted'],'CAPTURE_SCOPE')
        identities=archive.doc('startup')[0]['identity']
        check([i['rank'] for i in identities]==[0,1], 'CAPTURE_RANKS')
        records=[]
        for cycle in receipt['cycles']:
            label={'dcat':'dcat-entry','dcatpfi-registry':'cfe-entry'}[cycle['program']]
            opened=archive.doc(label+'-open')
            check(all(x['measurement_only'] is True for x in opened['evidence']['applied'])
                  and opened['active_key']['key'][2]==cycle['generation'],'CAPTURE_INSTALL')
            group=set()
            first_profiles=[]
            for i,wave in enumerate(cycle['waves']):
                rows=archive.doc(label+'-query-'+str(i))['ranks']
                check([r['rank'] for r in rows]==[0,1],'CAPTURE_DISPATCH')
                for ident,r in zip(identities,rows,strict=True):
                    report=r['value']['report']
                    profile=report['tp_profile']
                    if i:
                        check(first_profiles[ident['rank']]==profile,'CAPTURE_REPLACED')
                        continue
                    first=report['receipts'][0]
                    group.add(correlation(profile,ident,opened,first))
                    files=raw_profile(archive,profile)
                    records.append(dict(label=label,rank=ident['rank'],profile=profile,files=files,
                                        site=cycle['sum']['site'],request=first['request'],
                                        sent=first['send']['sha256'],returned=first['received']['sha256']))
                    first_profiles.append(profile)
            check(len(group)==1,'CAPTURE_GROUP_DIVERGED')
        check(len(records)==4 and len({x['files']['root'] for x in records})==4,'CAPTURE_DUPLICATE')
        return dict(**archive.metadata,records=records,reviewer=sha256(Path(__file__).read_bytes()).hexdigest(),
                    raw_trace_present=True,decoded=False,native_proven=False,qualification_granted=False)
    finally:
        archive.file.close()
