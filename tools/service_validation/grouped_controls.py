"""Replay short Qwen4 controls against the exact grouped-operator requests.

This is a free generation comparison. A no-extension service performs no
cache resets. Matching a returned sequence does not identify the cause of
a difference and cannot fill missing evidence in another service.
"""
from collections import Counter
import json
import tarfile

from .dedicated_effects import compare, parse, sha
from .dedicated_review import require
from .visual_cases import cases


def observations(folder):
    archive=folder/'evidence.tar.gz'
    record=json.loads((folder/'evidence.json').read_bytes())
    require(sha(archive.read_bytes())==record['local_archive_sha256'] and
            record['phase']=='FINISHED' and record['guard_ended'] and
            record['qualification_granted'] is False,'SHORT_ARCHIVE')
    raw={}
    with tarfile.open(archive, 'r|gz') as tg:
        for member in tg:
            if member.isdir():
                continue
            require(member.isfile() and member.name not in raw,'SHORT_ARCHIVE_FILE')
            raw[member.name]=tg.extractfile(member).read()
    for prefix,table in (('check','files'),('device','files'),('in','inputs')):
        root=prefix+'/'
        manifest=root+table+'.json'
        ref=json.loads(raw[manifest])
        if prefix=='in':
            require(sha(raw[manifest])==record['inputs'],'SHORT_INPUT')
        else:
            require({p[len(root):] for p in raw if p.startswith(root) and p!=manifest}
                    ==set(ref),'SHORT_FILES')
        require(all(sha(raw[root+k])==v for k,v in ref.items()),'SHORT_MANIFEST')
    def doc(name):
        return json.loads(raw['device/'+name+'.json'])
    cfg=doc('state')
    boot=doc('starting')
    profile=json.loads(raw['in/profile.json'])
    release=doc('release')
    done=doc('completed')
    protocol=profile['protocol']
    plain=protocol in ('q4-grouped-plain','q4-address-plain')
    address=protocol in ('kv-address','q4-address-plain')
    require(cfg['image']==record['image'] and cfg['inputs']==record['inputs']
            and cfg['phase']=='FINISHED' and cfg['devices_used'] is True and
            cfg['qualification_granted'] is False and cfg['exit']==release['exit']==0
            and release['removed'] is True and profile['model']=='q4' and profile['api_count']==1
            and boot['plugin'] is done['plugin'] is done['qualification_granted'] is False,
            'SHORT_DEPLOYMENT')
    argv=boot['argv']
    if plain:
        pre=json.loads(raw['check/precheck.json'])
        require(all(x['injections']==0 and all(x[k] is False for k in
                    ('worker_extension','middleware','installed','plugin','qualification_granted'))
                    and x['argv']==argv and x['protocol']==protocol for x in (pre,boot,done))
                and not {'--middleware','--worker-extension-cls'}.intersection(argv)
                and pre['devices_used'] is False and
                release['completed']==done['completed']==boot['cycles']==14,'SHORT_PLAIN')
        labels=['pair-'+str(i) for i in range(14)]
    else:
        require(protocol in ('q4-grouped-scale','q4-grouped-activation','kv-address',
                             'qsa-snapshots','q4-w13-snapshots') and
                argv[-4:]==['--worker-extension-cls','dcatpfi_tools.service_dedicated_worker.DedicatedWorker',
                            '--middleware','dcatpfi_tools.service_dedicated.Middleware'],
                'SHORT_GROUPED')
        argv=argv[:-4]
        require(all(x['entry'] in ('dcat','dcatpfi-registry') for x in done['results']),'SHORT_ENTRY')
        labels=[('dcat-' if x['entry']=='dcat' else 'cfe-')+x['public'].split('.')[-1]
                for x in done['results']]
        require(len(set(labels))==len(labels)==release['completed'],'SHORT_COUNT')
        if address:
            require(labels==['dcat-in_block','cfe-in_block'] and all(
                x['name']=='b3.row40.kv_misdirect.in_block' and x['public']=='kv.misdirect.in_block'
                for x in done['results']),'ADDRESS_ENTRIES')
    images=json.loads(raw['in/images.json'])
    inputs={}
    def read(name,indices):
        data=doc(name)
        require([x['index'] for x in data]==indices,'SHORT_ORDER')
        rows=[]
        for i,item in zip(indices,data,strict=True):
            response=item['response']
            row=parse(response,images[i],i,item['input_sha256'],sorted_body=True,length=8 if address else 4)
            require(item['tokens']==row['tokens'] and response['usage']['prompt_tokens']==101,
                    'SHORT_REPLY')
            key=(row['request'],row['prompt'])
            require(inputs.setdefault(i,key)==key,'SHORT_MISMATCH')
            choice=response['choices'][0]
            scores=(choice.get('logprobs') or {}).get('content')
            if scores and row['top5_finite']:
                row['tokens_text']=[x['token'] for x in scores]
                row['top']=[[(p['token'],p['logprob']) for p in x['top_logprobs']] for x in scores]
            entry='device/'+name+'.json'
            row.update(response_sha=sha(raw[entry]),file=entry)
            rows.append(row)
        return rows
    read('warmup',[6])
    samples=cases(False)
    loops=[]
    for label in labels:
        base,=read(label+'-base',samples[0])
        waves=[read(label+'-wave-'+str(i),seq) for i,seq in enumerate(samples)]
        after,=read(label+('-after' if plain else '-restored'),samples[0])
        loops.append(dict(label=label,base=base,repeat=waves[0][0],after=after))
    require(len(inputs)==7,'SHORT_SET')
    if plain:
        require([inputs[i][0] for i in range(7)]==pre['requests'],'SHORT_PRECHECK')
    return dict(service=folder.name,archive=record['local_archive_sha256'],model=cfg['model'],
                image=cfg['image'],argv=argv,requests=inputs,loops=loops,release=release,
                protocol=protocol)


def difference(before,after):
    require(all(before[k]==after[k] for k in ('image','request','prompt')),'SHORT_ALIGNMENT')
    first=next((i for i,(b,c) in enumerate(zip(before['tokens'],after['tokens'],strict=True))
                if b!=c),None)
    out=dict(first=first,matched_cache=before['cached']==after['cached'] and
             type(before['cached']) is int,base=before['tokens'],after=after['tokens'],
             sha=[before['response_sha'],after['response_sha']])
    if first is not None:
        out['common_generated_prefix']=before['tokens'][:first]
        for key,row in (('before_top',before),('after_top',after)):
            out[key]=row['top'][first] if 'top' in row else None
    return out


def summarize(control,*studies):
    require(control['protocol']=='q4-grouped-plain' and len(control['loops'])==14
            and [s['protocol'] for s in studies]==['q4-grouped-scale','q4-grouped-activation']
            and [len(s['loops']) for s in studies]==[2,12],'SHORT_STUDIES')
    counts=Counter()
    pairs=[]
    for triplet in control['loops']:
        for key in ('base','repeat','after'):
            row=triplet[key]
            counts[row['cached'],tuple(row['tokens'])]+=1
        pairs.append(difference(triplet['base'],triplet['after']))
    groups=[]
    for study in studies:
        require(all(study[k]==control[k] for k in ('image','model','requests','argv')),'SHORT_SCOPE')
        for case in study['loops']:
            base,after=case['base'],case['after']
            pair=difference(base,after)
            pair.update(label=case['label'],archive=study['archive'],
                        plain_same_cache=[counts[row['cached'],tuple(row['tokens'])]
                                          if type(row['cached']) is int else None for row in (base,after)],
                        prefix_score=compare(base,case['repeat'],after))
            groups.append(pair)
    return dict(archive=control['archive'],plain=control,pairs=pairs,grouped=groups,
                no_reset=True,paired_same_input=True,full_logits_available=False,
                matched_runtime_step=False,causal_attribution=False,qualification_granted=False)

def address_controls(control,study):
    """Use only the same request, generated prefix and reported cache length.

    A coincident token in a plain run establishes a precedent only. Neither
    physical scheduling nor the effect of a cache flush is held constant.
    """
    require(control['protocol']=='q4-address-plain' and len(control['loops'])==14
            and study['protocol']=='kv-address' and len(study['loops'])==2
            and all(study[k]==control[k] for k in ('image','model','requests','argv')),
            'ADDRESS_SCOPE')
    anchor=study['loops'][0]['base']
    keys=('base','repeat','after')
    for case in control['loops']+study['loops']:
        for key in keys:
            row=case[key]
            require(len(row['tokens'])==8 and all(anchor[k]==row[k] for k in
                    ('image','request','prompt')), 'ADDRESS_ALIGNMENT')
    pairs=[difference(item['base'],item['after']) for item in control['loops']]
    observations=[]
    for case in study['loops']:
        base,active,after=(case[k] for k in keys)
        pair=difference(base,after)
        pair.update(label=case['label'],matched_prefix_score=compare(base,active,after))
        pos=pair['first']
        if pair['matched_cache'] and pos is not None:
            def same(row):
                return (type(row['cached']) is int and row['cached']==after['cached']
                        and row['tokens'][:pos]==after['tokens'][:pos])
            def counts(rows):
                prefix=[row['tokens'] for row in rows if same(row)]
                return dict(same_prefix=len(prefix),
                            same_first=sum(t[pos]==after['tokens'][pos] for t in prefix),
                            same_sequence=prefix.count(after['tokens']))
            by_phase={key:counts(item[key] for item in control['loops']) for key in keys}
            like=[item for item in control['loops'] if same(item['base']) and same(item['after'])]
            pair.update(position_one_based=pos+1,by_phase=by_phase,
                        aligned_pairs=len(like),same_transition=sum(
                            item['base']['tokens'][pos]==base['tokens'][pos] and
                            item['after']['tokens'][pos]==after['tokens'][pos] for item in like))
        observations.append(pair)
    return dict(archive=control['archive'],study_archive=study['archive'],plain=control,
                study=study,pairs=pairs,entries=observations,position_base=0,
                same_schedule_proven=False,plain_cache_reset=False,
                causal_attribution=False,qualification_granted=False)

def resident_controls(control, study):
    """Use all seven request bodies and actual prompt IDs as the protocol key.

    These are observational pairs, not a probability calibration or a proof of
    state restoration. Compare a change only at the first differing position.
    """
    require(control['protocol']=='q4-grouped-plain' and len(control['loops'])==14
            and study['protocol'] in ('qsa-snapshots','q4-w13-snapshots')
            and all(study[k]==control[k] for k in ('image','model','requests','argv'))
            and len(study['requests'])==7,'RESIDENT_REFERENCE')
    tags=[p+'-scale_corruption' for p in ('dcat','cfe')]
    if study['protocol']=='qsa-snapshots':
        tags=[p+'-requant_bias' for p in ('dcat','cfe')]+tags
    require([x['label'] for x in study['loops']]==tags,'RESIDENT_LABELS')
    anchor=control['loops'][0]['base']
    for case in control['loops']+study['loops']:
        for key in ('base','repeat','after'):
            row=case[key]
            require(len(row['tokens'])==4 and all(row[k]==anchor[k] for k in ('image','request','prompt')),
                    'RESIDENT_ALIGNMENT')
    rows=[]
    for case in study['loops']:
        base,after=case['base'],case['after']
        pair=difference(base,after)
        pair.update(label=case['label'],cached=[base['cached'],after['cached']])
        pos=pair['first']
        if pos is not None and pair['matched_cache']:
            prefix=base['tokens'][:pos]
            want=[base['tokens'][pos],after['tokens'][pos]]
            controls=[]
            for sample in control['loops']:
                left,right=(sample[k] for k in ('base','after'))
                if all(type(v['cached']) is int and v['cached']==base['cached']
                       and v['tokens'][:pos]==prefix for v in (left,right)):
                    controls.append([left['tokens'][pos],right['tokens'][pos]])
            pair.update(aligned=len(controls),same_transition=controls.count(want),
                        opposite_transition=controls.count(want[::-1]))
        rows.append(pair)
    return dict(archive=study['archive'],reference=control['archive'],protocol=study['protocol'],
                entries=rows,position_base=0,matched_runtime_step=False,plain_cache_reset=False,
                full_logits_available=False,causal_attribution=False,qualification_granted=False)
