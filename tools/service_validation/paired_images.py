"""Field capture for the prebound QSA and visual tasks, without issuing grants."""
from dataclasses import dataclass

from dcatpfi_tools.records import section
from dcatpfi_tools.service_replica_target import visual_target
from fault_injection.b3 import service_qsa_replicas as qsa
from fault_injection.b3.service_catalogue import CONTRACTS,PATCH_NAMES
from . import paired_q4,paired_routes,paired_text,visual_cases
from .dedicated_review import check_members,require


SCOPES={'q4-dp-persistent':qsa.local.PERSISTENT,'q4-dp-scales':qsa.SCALES,
        'q4-dp-queries':qsa.TRANSIENT,'visual':PATCH_NAMES}


def handles(task):
    # Keep the original single-site archive protocol separate.
    return task in SCOPES or task=='q4-combined'


def waves(task,name=None):
    require(handles(task),'PAIRED_IMAGE_TASK')
    if task=='q4-combined' and CONTRACTS[name].mode=='previous':
        return visual_cases.previous_samples()
    # The deployed visual exercise uses seven distinct images in three
    # waves. QSA is a language path even when the request includes images.
    return [[0,1],[2,3],[4,5,6]] if task=='visual' else visual_cases.ep_shared_samples()


def references(name,samples):
    if CONTRACTS[name].mode!='shared_int8':
        return []
    return visual_cases.shared_references(lambda *args:None,'',samples,'base')


def _names(task):
    if task=='q4-combined':
        from dcatpfi_tools.service_combined import names
        return names()
    return SCOPES.get(task,())


def selection(row):
    from .paired_accept import collection_row
    row=collection_row(row)
    name=row['internal']
    task=row['task']
    require(name in _names(task),'PAIRED_IMAGE_VARIANT')
    target=row['target_filter']
    layers=qsa.weight_subset(target['layers']) if name in qsa.WEIGHTS else None
    require(target==({} if task in ('visual','q4-combined') else qsa.weight_filter(layers) if layers else qsa.FILTER)
            and row['recovery']==('BOUNDED_SNAPSHOT' if name in qsa.local.PERSISTENT
                                  else 'ONLINE_CHECK_REQUIRED'),'PAIRED_IMAGE_FILTER')
    return layers


def bind(view,census,owners,row,grant,*,wire=None):
    from .paired_accept import collection_row
    row=collection_row(row)
    name,task=row['internal'],row['task']
    layers=selection(row)
    from dcatpfi_tools import service_dedicated_worker as worker
    allowed=worker.scope() if worker.selected_service() else _names(task)
    require(set(grant)=={'scope','boots','targets','expires','sha256'} and
            grant['scope']=='isolated-development' and type(grant['expires']) is int
            and grant['boots']==dict(zip(map(str,owners.members),owners.boots,strict=True))
            and name in grant['targets'] and set(grant['targets'])<=set(allowed),
            'PAIRED_IMAGE_GRANT')
    paired_q4.verify_grant(grant,wire,'PAIRED_IMAGE_GRANT_SHA')
    digest=grant['sha256']
    check_members(view['sites'],owners.members,owners.boots,worker=True)
    if task=='q4-combined':
        from . import paired_combined
        return paired_combined.bind(view,owners,row,grant)
    records={s['rank']:s['sites'][name] for s in view['sites']}
    require(grant['targets'][name]=={str(r):s['witness'] for r,s in records.items()}
            and all('permit' not in s for s in records.values()),'PAIRED_IMAGE_WITNESS')
    ids=view['identity']
    if task=='visual':
        require(all(s['reason']=='DP2_READ_ONLY' and s['candidate_only'] is True
                    for s in records.values()),'PAIRED_IMAGE_DISCOVERY')
        target=visual_target(census,{x['rank']:x for x in ids},records,name,
                             software=ids[0]['software']['sha256'])
        target.validate(census)
        sites={str(r):s for r,s in records.items()}
        ticket=target.digest
    else:
        require(all(s.get('reason')=='ValueError SERVICE_READ_ONLY'
                    and s['method']==qsa.METHOD for s in records.values()),'PAIRED_QSA_DISCOVERY')
        sites={str(r):dict({k:v for k,v in s.items() if k!='reason'},permit=digest)
               for r,s in records.items()}
        ticket=qsa.verify_sites(list(sites.values()),owners,ids,name,weight_layers=layers)
    return Binding(row,view,sites,ticket,grant,layers)


@dataclass(frozen=True)
class Binding:
    row:dict
    view:dict
    sites:dict
    ticket:str
    grant:dict
    layers:tuple|None

    @property
    def visual(self):
        return self.row['task']=='visual'

    @property
    def combined(self):
        return self.row['task']=='q4-combined'

    def commands(self,program):
        registry=program=='dcatpfi-registry'
        public=self.row['public']
        selector=section(public) if registry else public
        label=paired_routes.route_label(public,program)
        actions=self.row['registry' if registry else 'dcat']
        return label,dict(show=[program,'show',selector],open=actions['enable'],
                          query=actions['status'],clean=actions['disable'])

    def listing(self,record,mode,active=None):
        public,name=self.row['public'],self.row['internal']
        require(record['public_name']==(None if mode=='list' else public)
                and (mode=='query')==(active is not None),'PAIRED_IMAGE_SELECTION')
        if mode=='list':
            require(record['public_catalogue'][public]['internal_name']==name,'PAIRED_IMAGE_PUBLIC')
        if mode!='query':
            require(record['sites'][name]['target']==self.ticket,'PAIRED_IMAGE_TICKET')
        paired_text.listing(record,self.view,name,self.sites,self.grant,mode=mode,active=active,
                            combined=self.readers if self.combined else None)

    def replay(self,doc,program,result,owners):
        label,_=self.commands(program)
        active=doc(label+'-open')['active_key']
        for phase in ('before','after-base'):
            paired_q4.audit(doc(label+'-'+phase),[self.view])
        paired_routes.check_active(doc(label+'-before-clean'),self.view,active,
                                   visual=self.visual,combined=self.combined,
                                   plan=self.plan if self.combined else None)
        self.verify_commands(doc,program,result)
        name=self.row['internal']
        result['requests']=paired_routes.check_requests(doc,label,name=name,task=self.row['task'])
        if self.visual:
            result['image_delivery']=image_reads(doc,label,waves(self.row['task']),owners,name)
        elif CONTRACTS[name].mode=='shared_int8':
            if self.combined:
                from .paired_combined import _roles
                join_branches(doc,label,result,_roles(self.plan))
            else:
                join_shared(doc,label,result)

    def verify_commands(self,doc,program,result):
        label,argv=self.commands(program)
        name=self.row['internal']
        samples=waves(self.row['task'],name)
        require(doc('catalogue-command')==dict(argv=['dcat','list'],exit=0),'PAIRED_IMAGE_LIST')
        self.listing(doc('catalogue'),'list')
        active=doc(label+'-open')['active_key']
        require(active['key']==[self.view['frontend']['run'],active['owner'],result['generation'],name]
                and active['name']==name and doc(label+'-open')['evidence']['discovery']==self.sites,
                'PAIRED_IMAGE_OPEN_SCOPE')
        for suffix in ('show','open',*(f'query-{i}' for i in range(len(samples))),'clean'):
            tag=label+'-'+suffix
            action=suffix.split('-')[0]
            require(doc(tag+'-command')==dict(argv=argv[action],exit=0),'PAIRED_IMAGE_COMMAND')
            reply=doc(tag)
            if action in ('show','query'):
                self.listing(reply,action,active if action=='query' else None)
            else:
                opening=action=='open'
                target=self.row['target_filter'] if opening else {}
                cmd=reply['command']
                require(reply['public_name']==cmd['name']==self.row['public']
                        and cmd['verb']==('inject' if opening else 'clean')
                        and all(cmd[k]==target.get(k) for k in ('module_glob','layers'))
                        and reply['exit_code']==0 and not reply.get('status_unknown')
                        and (opening or reply['recovery_proven'] is True)
                        and reply['active_key']==(active if opening else None),'PAIRED_IMAGE_ACTION')
        result['commands']=dict(label=label,argv=argv,queries=len(samples),verified_members=self.view['members'])


def _previous_segments(rep):
    """Verify actual source/destination offsets when exact image examples were retained."""
    verified={}
    for label,sample in rep.get('examples',{}).items():
        read=sample['read']
        ends=0
        expected=[]
        for start,end in read['spans']:
            require(type(start) is int and type(end) is int and start==ends and end>start,
                    'PAIRED_VISUAL_SPANS')
            if end-start>=2:
                expected.append([end-2,end-1])
            ends=end
        require(read['images']==len(read['spans'])>0 and read['patches']==ends and
                read['pairs']==len(expected) and read['swaps']==expected, 'PAIRED_VISUAL_SPANS')
        verified[label]=(len(expected),read['images']-len(expected),ends,tuple(map(tuple,read['spans'])))
    return verified


def _pair_bounds(images, patches, pairs):
    # Every non-singleton uses exactly one donor and at least one extra patch.
    if images == 0:
        return patches == pairs == 0
    extra = patches - images
    return images > 0 and extra >= 0 and int(extra > 0) <= pairs <= min(images, extra)


def image_reads(doc,label,samples,owners,name):
    """One image per request, one counted copy per TP group. No inferred per-choice hits."""
    spec=CONTRACTS[name]
    prior=[(0,0,0,0,0) for _ in owners.tp]
    retained=[{} for _ in owners.tp]
    previous=spec.mode=='image_previous'
    evidence=[]
    for i,submitted in enumerate(samples):
        ranks=doc(f'{label}-query-{i}')['ranks']
        require([r['rank'] for r in ranks]==list(owners.members),'PAIRED_VISUAL_ORDER')
        reports={r['rank']:r['value']['report'] for r in ranks}
        delta=[]
        for group,tp in enumerate(owners.tp):
            rep=reports[tp[0]]
            for key in ('membership_sha256','batches','steps','visual','readers','reader','role'):
                require(all(reports[r][key]==rep[key] for r in tp),'PAIRED_VISUAL_REPLICA')
            images,patches,pairs=(rep['visual'].get(k,0) for k in ('images','patches','pairs'))
            counts=(images,patches,pairs,rep['steps'],rep['readers'])
            require(all(type(x) is int and x>=y for x,y in zip(counts,prior[group],strict=True))
                    and rep['reader']==spec.role.reader('q4') and rep['role']==spec.role.key
                    and not rep['visual'].get('bypassed_image_encoder')
                    and rep['readers']==images and patches>=images>=rep['steps']
                    and all(not reports[r]['missing'] and
                            reports[r]['attempts']['consumed']==rep['steps'] for r in tp),
                    'PAIRED_VISUAL_CONSUMER')
            diff=[x-y for x,y in zip(counts,prior[group],strict=True)]
            # One pair per non-singleton image. A previous wave cannot lend
            # unused patches to this one, even if every TP member agrees.
            extra=diff[1]-diff[0]
            require((not diff[0] and not any(diff)) or
                    extra>=0 and diff[0]>=diff[3]>0 and
                    (_pair_bounds(*diff[:3]) if previous else diff[2]==0),
                    'PAIRED_VISUAL_BOUNDS')
            item=dict(tp=list(tp),images=diff[0],patches=diff[1],pairs=diff[2],steps=diff[3])
            if previous:
                current=_previous_segments(rep)
                old=retained[group]
                require(all(current.get(k)==v for k,v in old.items()) and
                        all(_previous_segments(reports[r])==current for r in tp[1:]),
                        'PAIRED_VISUAL_SAMPLE')
                fresh=[v for k,v in current.items() if k not in old]
                paired=sum(v[0] for v in fresh)
                singles=sum(v[1] for v in fresh)
                patches_seen=sum(v[2] for v in fresh)
                # Samples retained from previous queries have already been charged.
                unseen = diff[0] - paired - singles
                require(_pair_bounds(unseen, diff[1]-patches_seen, diff[2]-paired),
                        'PAIRED_VISUAL_SAMPLE')
                item.update(pair_upper_bound=min(diff[0],extra),no_donor_from_counts=diff[0]-diff[2],
                            sampled_pairs=paired,sampled_singletons=singles)
                retained[group]=current
            delta.append(item)
            prior[group]=counts
        require(sum(x['images'] for x in delta)==len(submitted),'PAIRED_VISUAL_DELIVERY')
        evidence.append(delta)
    # Each TP copy sees the same input. A single call may consume several images.
    result=dict(waves=evidence,each_engine_read=all(x[0]>0 for x in prior),per_request_attribution=False,
                operand_mode=spec.mode,gain=spec.gain,images_read=sum(x[0] for x in prior),
                projection_calls=sum(x[3] for x in prior))
    if spec.mode=='patch_truncate_fp16':
        result['kernel_accumulator_proven']=False
    if spec.mode=='patch_asymmetric':
        result['transposed_convolution_proven']=False
    if previous:
        result['each_engine_paired']=all(x[2]>0 for x in prior)
        result['same_image_pairs']=sum(x[2] for x in prior)
        result['retained_pairs']=sum(x['sampled_pairs'] for wave in evidence for x in wave)
    return result


def join_shared(doc,label,result):
    """Each new shared_fields triple is a physically consumed path, not a client batch."""
    prior=None
    first=None
    for i,wave in enumerate(result['waves']):
        rows=doc(f'{label}-query-{i}')['ranks']
        steps=[r['value']['report']['replica_axis']['steps'] for r in rows]
        if prior is None:
            prior=[[] for _ in rows]
        counts=[]
        for old,live in zip(prior,steps,strict=True):
            require(live[:len(old)]==old,'PAIRED_QSA_STEP_PREFIX')
            counts.append(sum(fields[2] for s in live[len(old):] for fields in s.get('shared_fields',{}).values()))
        prior=steps
        wave.update(joint_by_owner=counts,joint_slots=sum(counts))
        if first is None and any(counts):
            first=i
    result['first_joint_wave']=first
    result['matched_effect']=paired_routes.shared_result(doc,label,result)

def join_branches(doc,label,result,roles):
    """Require a real shared production and use controls from the matching wave per branch."""
    require(roles and all(set(w['shared'])==roles for w in result['waves']),
            'PAIRED_SHARED_BRANCHES')
    effects={}
    for role in sorted(roles):
        waves=[w['shared'][role] for w in result['waves']]
        first=next((i for i,w in enumerate(waves) if w['joint_slots']),None)
        view=dict(waves=waves,first_joint_wave=first,requests=result['requests'])
        evidence=paired_routes.shared_result(doc,label,view)
        require(first in result['requests']['shared_reference_waves']
                and evidence['status']=='MATCHED_INPUTS','PAIRED_SHARED_JOINT')
        effects[role]=evidence
    result['shared_by_branch']=effects
