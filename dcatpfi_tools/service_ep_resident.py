"""Pinned owner scope for the dedicated Q4 W4 restart-required path.

A read-only roster is not a grant. A sealed target must be rechecked under
the gate before proposal, before preparation and immediately before commit.
"""
from copy import deepcopy
from dataclasses import asdict

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_admission import location_identity, permit
from fault_injection.b3.service_expert_binding import FILTER, Inventory
from fault_injection.b3.service_expert_domain import inspect_owner, W4_CODE
from fault_injection.b3.service_expert_ownership import require
from fault_injection.b3.service_expert_scale_write import OwnerWrites, SCALE_NAME
from fault_injection.b3.service_persistent_spec import RESTART_POLICY as POLICY
from fault_injection.b3.service_quant_roles import semantics, signed_offset
from fault_injection.b3.service_reader_bindings import grouped_readers
from .service_ep_gather_step import ColumnReaders
from .service_replica_target import ExpertWriteGroup, expert_inventory
from .service_transition_evidence import Transition


METHOD='w4.gmm.allgather.columns.1'
NAMES=(W4_CODE,SCALE_NAME)
LIMIT=65536


def packed_recipe(site):
    """Describe the isolated storage variant without borrowing W8 metadata."""
    spec,bits=signed_offset(W4_CODE)
    primitive=semantics(W4_CODE)
    return dict(name=W4_CODE,row=2,handler='expert_i4_code_offset',kind='persistent',
                role=spec.role.key,scope=site,semantic_version=spec.version,mode=spec.mode,
                gain=spec.gain,encoding_bits=bits,primitive_id=primitive['primitive'],
                relation=spec.relation,invariant=spec.invariant,metric=spec.metric,
                adapter_version=spec.role.version,consumer_role=spec.role.consumer,
                timing='全组排空后一次写入',dedicated_only=True,qualification_granted=False)


def description(identity,report,name):
    require(name in NAMES,'EP_RESIDENT_VARIANT')
    facts=report['expert_slots']
    paths=[r['path'] for r in report['records'] if r['role']=='experts']
    layers=facts['layers']
    require(identity['profile']=='q4' and facts['encoding']=='W4A8_DYNAMIC' and
            len(identity['tp'])==2 and len(identity['ep'])==4 and
            identity['rank']==facts['rank'] and identity['boot']==facts['boot'] and
            facts['ep']==identity['ep'] and facts['binding']==report['binding'] and
            paths and len(set(paths))==len(paths)==len(layers) and
            all(x['storage_form']=='packed_w4' and x['sp'] is False and
                set(x['operands'])=={'w13','w2'} for x in layers),'EP_RESIDENT_LAYOUT')
    prefix=paths[0].rsplit('.',4)[0]
    module=FILTER['module_glob']
    require(paths==[prefix+'.'+module.replace('*',str(r['layer'])) for r in layers],
            'EP_RESIDENT_PATHS')
    site=prefix+'.'+module
    dispatch=dict(paths=paths,manifest=report['manifest'],encoding=facts['encoding'],
                  method=METHOD,readers=grouped_readers([True]*len(paths)),
                  physical=facts['sha256'],binding=report['binding'],primitive=semantics(name),
                  scope='all_routed_w4_only',restart_authorization_required=True,
                  recovery=POLICY,counts_as_online_clean=False)
    ownership=dict(replica=identity['replica'],layers=[r['layer'] for r in layers],
                   slots=fingerprint([r['physical_ids'] for r in layers]))
    witness=location_identity(identity,site,METHOD,ownership,dict(name=name,dispatch=dispatch))
    return dict(rank=identity['rank'],name=name,site=site,dispatch=dispatch,
                witness=witness,reason='EXPLICIT_RESTART_SCOPE_REQUIRED')


def review_sites(census,identities,rows,name):
    evidence=expert_inventory(census,identities,rows)
    require(evidence['complete'] and evidence['operands']['complete']
            and len(rows)==4 and census['apis']==[0] and census['prefix'] is True,
            'EP_RESIDENT_INCOMPLETE')
    bound={}
    sites=set()
    for identity,row in zip(identities,rows,strict=True):
        item=description(identity,row['projection_inventory'],name)
        require(fingerprint(item)==fingerprint(row['sites'][name]),'EP_RESIDENT_CHANGED')
        sites.add(item['site'])
        bound[str(item['rank'])]=item
    require(len(sites)==1 and len(bound)==4,'EP_RESIDENT_GROUP')
    return dict(site=sites.pop(),discovery=bound,target=fingerprint(evidence))


def as_group(group):
    # Convert only the reviewed immutable fields, never send live objects.
    return dict(digest=group.digest,body=asdict(group))


def from_group(record,ctx,name,operation):
    def freeze(value):
        if type(value) in (list,tuple):
            return tuple(map(freeze,value))
        require(value is None or type(value) in (int,str,bool),'EP_RESIDENT_GROUP_VALUE')
        return value
    group=ExpertWriteGroup(**{k:freeze(v) for k,v in record['body'].items()})
    require(group.digest==record['digest'] and group.name==name and group.operation==operation
            and group.service==ctx.service and ctx.action=='enable' and ctx.invalidate and not ctx.external
            and group.restart_key==(ctx.service,ctx.owner,ctx.generation,name,True)
            and tuple(r[0] for r in group.bindings)==ctx.ranks,'EP_RESIDENT_GENERATION')
    group.column_placement()
    return group

class Resident:
    """No RPC or traffic control. Called only inside the checked Worker hold."""
    def __init__(self, cache, runner, identity, ops, report, *, names):
        require(type(names) is tuple and len(names)==1 and names[0] in NAMES,
                'EP_RESIDENT_VARIANT')
        self.names=names
        self.args=(cache,runner,identity,identity['boot'])
        self.rank=identity['rank']
        self.expected=report['expert_slots']
        self.records={name:description(identity,report,name) for name in self.names}
        self.inventory=Inventory(runner,identity,cache,ops,names=(),ep_reader=ColumnReaders,ep_layers=True)
        require(self.inventory.columns and tuple(s.path for s in self.inventory.layers)==
                tuple(self.records[names[0]]['dispatch']['paths']),'EP_RESIDENT_TARGET')
        self.phase='idle'
        self.binding=self.reader=self.stop_id=None
        self.report=report
        self.origin=fingerprint((self.records,self.expected))

    def check(self):
        require(self.origin==fingerprint((self.records,self.expected)),'EP_RESIDENT_INVENTORY')
        self.inventory.check_observer()

    def sites(self,names):
        require(self.phase=='idle' and names and set(names)<=set(self.names),'EP_RESIDENT_NAMES')
        self.check()
        return {k:deepcopy(self.records[k]) for k in names}

    def guard(self,ctx,name,operation,data,*,joint=None):
        self.check()
        identity=self.args[2]
        group=identity['replica']
        require(type(ctx) is Transition and ctx.service==group['run'] and ctx.invalidate
                and not ctx.external and ctx.action=='enable' and name in self.records
                and type(operation) is str and operation and len(ctx.ranks)==4
                and set(ctx.ranks)==set(group['ep']) and
                ctx.ranks[group['engine']*2:group['engine']*2+2]==tuple(group['tp'])
                and ctx.ranks[group['tp'].index(self.rank)::2]==tuple(group['dp']),
                'EP_RESIDENT_MEMBERS')
        local=self.records[name]
        keys=set(map(str,ctx.ranks))
        require(data['boots'][str(self.rank)]==identity['boot']
                and set(data['witnesses'])==set(data['boots'])==keys, 'EP_RESIDENT_GRANT')
        if joint is None:
            require(data['witnesses'][str(self.rank)]==local['witness'] and data['site']==local['site']
                    and permit(name,local['witness'],self.rank,ctx.ranks,data['boots'])==data['permit'],
                    'EP_RESIDENT_GRANT')
        else:
            # Only a local policy holding this exact resident may select the joint target.
            from fault_injection.b3.service_scale_plan import RestartScales
            require(type(joint) is RestartScales, 'EP_RESIDENT_POLICY')
            joint.check_grant(self,ctx,name,operation,data)
        digest=fingerprint((operation,ctx.stamp(),name,ctx.ranks,data['witnesses'],data['boots'],
                            data['permit'],data['site'],POLICY))
        if self.phase=='idle':
            self.selection=digest
        require(self.selection==digest,'EP_RESIDENT_OPERATION')

    def enable(self,stage,ctx,name,op,data,*,joint=None):
        """All four owners finish each phase before the controller sends the next."""
        prior={'proposal':'idle','prepared':'proposal','applied':'prepared','attached':'applied'}
        require(stage in prior and self.phase==prior[stage],'EP_RESIDENT_PHASE')
        try:
            self.guard(ctx,name,op,data,joint=joint)
            if stage=='proposal':
                self.proposal=inspect_owner(*self.args,expected=self.expected,name=name,operation=op,
                                            payload_limit=LIMIT)
                result=self.proposal
            elif stage=='prepared':
                group=from_group(data['review'],ctx,name,op)
                owner=OwnerWrites(*self.args,expected=self.expected,proposal=self.proposal,group=group,
                                  name=name,operation=op,payload_limit=LIMIT)
                self.reader=ColumnReaders(owner,self.inventory.ops,inventory=self.inventory)
                result=owner.precommit()
            elif stage=='applied':
                result=self.reader.owner.install(data['votes'])
            else:
                result=self.reader.activate(data['readbacks'])
                self.binding=[ctx.service,ctx.owner,ctx.generation,name]
            self.phase=stage
            return result
        except BaseException:
            self.phase='uncertain' if stage in ('applied','attached') else 'rejected'
            raise

    def observe(self):
        require(self.phase=='attached' and self.binding and self.reader is not None,
                'EP_RESIDENT_INACTIVE')
        self.check()
        session=self.reader.session
        if session.first_failure:
            raise ValueError(f'EP_LINK_INCOMPLETE rank={self.rank} {session.first_failure}')
        return session.report()

    def stop(self,ctx,name,op):
        """Only the live generation may stop. Expiration of the grant cannot block cleanup."""
        require(self.phase=='attached' and self.binding==[ctx.service,ctx.owner,ctx.generation,name]
                and ctx.action=='disable','EP_RESIDENT_STOP')
        self.reader.owner._review.check_stop(ctx,op)
        self.phase='uncertain'
        proof=self.reader.stop(ctx,op)
        self.phase='restart_pending'
        self.binding=None
        return proof

    def status(self):
        if self.phase=='idle':
            return None,dict(idle=True,pins=0)
        records=self.observe()
        return list(self.binding),dict(idle=False,pins=len(self.reader.session.pins),
                steps=records[0]['steps'],scope='all_routed_w4_only',recovery=POLICY,columns=records)

    def step(self,stage,data,hold):
        """Called after the standard Worker ownership, drain, permit and device checks."""
        name,op=data['name'],data['operation']
        stamp=data['stamp']
        ranks=tuple(data['ordered'])
        ctx=Transition(ranks=ranks,prefix=True,affects_cache=True,external=False,**stamp)
        require(name in self.records and self.records[name]['site']==data['site']
                and data['witnesses'][str(self.rank)]==self.records[name]['witness']
                and self.args[2]['prefix'] is True
                and (data['column'] is None and 'column_commitment' not in hold
                     or fingerprint((ranks,data['column']))==hold.get('column_commitment')),
                'EP_RESIDENT_HOLD')
        enable=ctx.action=='enable'
        key=[ctx.service,ctx.owner,ctx.generation,name]
        if enable and stage in ('drained','prepared','applied','attached'):
            phase='proposal' if stage=='drained' else stage
            field={'proposal':None,'prepared':'review','applied':'votes','attached':'readbacks'}[phase]
            extra={} if field is None else {field:data['column']}
            receipt=self.enable(phase,ctx,name,op,dict(data,**extra))
            return dict(permit=data['permit'],witness=self.records[name]['witness'],
                        ready=True,column=receipt,binding=self.binding,
                        armed=phase=='attached',binding_verified=phase=='attached')
        require(self.binding==key and self.phase=='attached','EP_RESIDENT_ACTIVE')
        if enable:
            require(stage=='verify' and data['outcome']=='applied' and
                    all(row['steps']==0 for row in self.observe()),'EP_RESIDENT_VERIFY')
            return dict(binding_verified=True,binding=key)
        if stage=='drained':
            self.reader.owner._review.check_stop(ctx,op)
            self.reader.session.report()
            require(self.stop_id is None,'EP_RESIDENT_STOP_REPEAT')
            self.stop_id=op
            return dict(binding=key,ready=True)
        require(stage=='applied' and op==self.stop_id,'EP_RESIDENT_STOP_ORDER')
        stopped=self.stop(ctx,name,op)
        return dict(binding=None,column_stop=stopped,restart_required=True,recovery_required=True,
                    release_allowed=False,recovery_proven=False)

async def commit_columns(controller,ctx,name,op,proposed,work,evidence):
    """No new RPC entry. Execute each phase once through the held controller."""
    from .service_ep_commit import ColumnCommit
    require(controller.column_commit is None and controller.current is None
            and ctx.action=='enable' and controller.pair==('q4',2)
            and controller.census['apis']==[0] and controller.prefix,'EP_RESIDENT_STATE')
    group=ExpertWriteGroup.review(controller.census,controller.identity,controller._resident_sites,
                  [r['column'] for r in proposed],operation=op,name=name)
    tx=ColumnCommit(group,ctx,groups=controller.groups,boots=controller.boots)
    controller.column_commit=tx
    async def phase(stage,body):
        rows=await work(stage,column=body)
        require(all(r['ok'] and controller.cache_ready(r) and
                    (r['binding'] is None if stage!='attached' else r['binding_verified'] is True)
                    for r in rows),'EP_RESIDENT_PHASE')
        return rows,[r['column'] for r in rows]
    _,votes=await phase('prepared',as_group(tx.group))
    evidence['column_prepared']=tx.prepare(votes)
    _,writes=await phase('applied',votes)
    evidence['column_writes']=tx.wrote(writes)
    rows,receipts=await phase('attached',writes)
    evidence['column_observers']=tx.attached(receipts)
    return rows


def summarize(tx,rows):
    """Only joined steps prove use. An attached idle service has no measured hit."""
    require(tx is not None and tx.phase=='attached' and len(rows)==len(tx.members),
            'EP_RESIDENT_STATUS')
    reports=[row['report'] for row in rows]
    records=[report.pop('columns') for report in reports]
    layers=tuple(entry[0] for entry in tx.group.bindings[0][-1])
    placement=tx.group.column_placement().identity
    for row,report,track,(rank,boot) in zip(rows,reports,records,tx.members,strict=True):
        n=report['steps']
        require(report['recovery']==POLICY and report['idle'] is False and type(n) is int and n>=0
                and row['rank']==rank and row['boot']==boot and row['synchronized'] is True
                and type(report['pins']) is int and report['pins']>0
                and len(track)==len(layers) and all(
                record['rank']==rank and record['boot']==boot and record['layer']==layer
                and record['group']==tx.digest and record['decision']==tx.ready
                and record['placement']==placement and record['open_step'] is False
                and record['pending_join'] is True and record['first_failure'] is None
                and n==record['steps']==record['completed_steps']
                and (len(record['records'])==n if 'stream' not in record else
                     len(record['records'])<=n and record['stream']['completed']==n and
                     record['stream']['retained']==len(record['records']))
                for layer,record in zip(layers,track,strict=True)),'EP_RESIDENT_STATUS')
    steps=[r['steps'] for r in reports]
    complete=len(set(steps))==1
    proof=tx.consumed(records) if complete and steps[0] else None
    for i,report in enumerate(reports):
        report.update(readback=tx.readbacks,ballot=tx.ready,joined=False,
                      actual_consumption=None,qualification_granted=False)
        if proof is None:
            report.update(reason='NO_DISPATCH' if complete else 'UNALIGNED_STEPS')
            continue
        # Keep service totals once. Per-role slot observations and final
        # numerical influence are separate. Do not multiply by the TP width.
        samples=proof['by_layer_step']
        rank=rows[i]['rank']
        held=[]
        by_layer={layer:[] for layer in layers}
        for event in samples:
            who,=(r for r in event['owners'] if r['rank']==rank)
            held.append(who)
            by_layer[event['layer']].append(who)
        def counts(values):
            return {role:{key:sum(r['operands'][role][key] for r in values)
                          for key in ('changed','unchanged','unresolved')} for role in ('w13','w2')}
        current=held
        if 'owner_layers' in proof:
            current=proof['owner_layers'][i]
            detail=proof['sample_complete']
            report.update(retained_steps=proof['retained_steps'],sample_complete=detail,
                          hits_lower_bound=not detail,
                          unobserved_hit_checks=(proof['steps']-proof['retained_steps'])*len(layers))
            report['layer_reads']=[dict(layer=r['layer'],operands=r['operands'],calls=proof['steps'],
                    dispatch_steps=r['dispatch_steps'],orders=r['ordered_pairs']) for r in current]
            calls=sum(r['dispatch_steps'] for r in current)
        else:
            report['layer_reads']=[dict(layer=k,operands=counts(v),calls=len(v),
                    orders=fingerprint([r['ordered_pairs'] for r in v])) for k,v in by_layer.items()]
            calls=sum(r['actual_pairs']>0 for r in held)
        totals={k:sum(r[k] for r in current) for k in ('actual_pairs','remote','remote_idle','excluded')}
        operands=counts(current)
        # Aggregate slot counts identify changed pairs but not the number
        # of distinct steps that touched one. Count only replayed hit steps.
        changed=sum(any(r['operands'][k]['changed'] for k in operands) for r in held)
        # One layer in one dispatch counts at most once, even if both products
        # read changed fields. A read does not establish a changed final output.
        report.update(joined=True,observations=proof['observations'],owner_pairs=totals,
                      actual_consumption=bool(calls),
                      changed_operand_read=any(v['changed'] for v in operands.values()),
                      operand_pairs=operands,readback_owner=tx.applied[i]['applied_binding'],
                      attempts=dict(attempts=proof['steps']*len(layers),consumed=calls,hits=changed,
                                    skips=len(held)-changed,failed=0),
                      unit='owner_layer_step',final_contribution_proven=False)
        if i==0:
            report['service_totals']={k:proof[k] for k in ('steps','tokens','layer_pairs',
                    'remote_pairs','remote_to_idle','operand_pairs','final_contribution_proven')}
            if 'owner_layers' in proof:
                report['service_totals'].update({k:proof[k] for k in (
                    'retained_steps','sample_complete','sampled_tokens')})


def capture_resident(tx, rows, reports):
    """Only a reconciled, idle-at-query instant is suitable for independent replay.

    Preserve the original four Worker envelopes. Their per-layer records carry
    no weights. Split only the evidence, never reissue a Worker call.
    """
    from fault_injection.b3.service_expert_layers import encode_frame, bounds
    from fault_injection.b3.service_expert_pages import partition
    import json
    require(len(rows)==len(reports)==len(tx.members)==4,'EP_RECEIPT_MEMBERS')
    pages=[]
    for row,report,(rank,boot) in zip(rows,reports,tx.members,strict=True):
        require(report['joined'] is True and (row['rank'],row['boot'])==(rank,boot)
                and row['run']==tx.group.service and row['stage']=='status','EP_RECEIPT_OWNER')
        details=dict(row['report'])
        columns=details.pop('columns')
        header=dict(row,report=details)
        frames=[]
        for block in columns:
            raw=json.dumps(block,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
            frames.append(encode_frame(raw))
        ends=partition(frames)
        options=dict(column_pages=ends) if len(ends)>1 else {}
        bounds(frames,**options)
        pages.append(dict(worker=header,frames=frames,**options))
    return dict(schema=1,group=tx.digest,readbacks=tx.readbacks,
                observations=reports[0]['observations'],workers=pages)
