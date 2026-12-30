"""Join independent storage proofs using a verified dedicated DP census.

This module never selects a target or authorizes a write. TP coverage is
verified by the projection adapter. EP storage uses actual local slots,
never the ordinal of the rank or a local request count.
"""
from dataclasses import dataclass

from .environment import fingerprint
from .service_expert_ownership import natural
from .service_projection import require


@dataclass(frozen=True)
class Owners:
    service: str
    tp: tuple
    ep: tuple | None
    boots: tuple
    world: tuple = ()
    workers: tuple = ()

    @property
    def members(self):
        return tuple(r for group in self.tp for r in group)

    @classmethod
    def bind(cls, census, identities):
        """Use the output of merge_views. A boot or group change needs a new binding."""
        from .bindings.config import settings
        count = census['api_count']
        require(type(count) is int and (1 <= count if settings() else count == 1)
                and census['apis']==[0] and natural(census['apis'][0])
                and census['phase']=='startup'
                and census['lb']=='internal' and census['tp'] and set(census['tp'])==set(range(len(census['tp'])))
                and all(map(natural,census['tp'])) and all(map(natural,census['boots'])),'SNAPSHOT_CENSUS')
        run=census['run']
        tp=tuple(tuple(census['tp'][e]) for e in range(len(census['tp'])))
        ep=tuple(census['ep']) if census['ep'] is not None else None
        members=tuple(r for group in tp for r in group)
        width=census['width']
        require(type(run) is str and run and natural(width) and width>0 and all(len(g)==width for g in tp)
                and all(map(natural,members)) and len(set(members))==len(tp)*width
                and (ep is None or (len(ep)==len(members) and set(ep)==set(members) and all(map(natural,ep))))
                and set(census['boots'])==set(members)
                and len(identities)==len(members),'SNAPSHOT_GROUPS')
        boots=tuple(census['boots'][r] for r in members)
        require(all(type(b) is str and b for b in boots) and len(set(boots))==len(boots),
                'SNAPSHOT_BOOT')
        # The executor label is local. The world and EP orders may both differ
        # from the ordering by engine and TP ordinal used for service receipts.
        world=tuple(identities[0]['replica']['world'])
        workers=tuple(x['replica']['worker_rank'] for x in identities)
        require(len(world)==len(members) and set(world)==set(members)
                and all(map(natural,world+workers))
                and all(len(set(workers[i:i+width]))==width for i in range(0,len(workers),width)),
                'SNAPSHOT_EXECUTORS')
        owners=cls(run,tp,ep,boots,world,workers)
        owners.verify_identities(identities)
        return owners

    def verify_identities(self,identities):
        from .service_model_manifest import check_members
        check_members(identities)
        width=len(self.tp[0])
        require(len(identities)==len(self.members)==len(self.boots)==len(self.workers)==len(self.world),
                'SNAPSHOT_IDENTITY_COUNT')
        for i,(x,rank,boot) in enumerate(zip(identities,self.members,self.boots,strict=True)):
            engine,shard=divmod(i,width)
            r=x['replica']
            from dcatpfi_tools.service_replicas import check_grid
            check_grid(x,self.tp[engine],x.get('runtime',{}).get('pcp',1))
            require(natural(x['rank']) and natural(r['rank']) and natural(r['engine'])
                    and all(natural(v) for g in ('tp','dp','world') for v in r[g])
                    and all(natural(v) for v in x['tp'])
                    and tuple(r['world'])==self.world and natural(r['worker_rank'])
                    and r['worker_rank']==self.workers[i]
                    and x['boot']==boot and r['run']==self.service and x['rank']==r['rank']==rank
                    and r['engine']==engine and tuple(r['dp'])==tuple(g[shard] for g in self.tp)
                    and ((r['ep'] is x['ep'] is None) if self.ep is None else
                         (r['ep'] is not None and x['ep'] is not None and all(map(natural,(*r['ep'],*x['ep'])))
                          and tuple(r['ep'])==tuple(x['ep'])==self.ep)),'SNAPSHOT_OWNERSHIP')

    def expert_placement(self,sites):
        """Check explicit local tables against the same pre-approved placement.

        Members are ordered by engine then TP in the service protocol.
        Expert placements are reported and checked in the separate EP order.
        """
        from .service_expert_ownership import Placement
        require(len(sites)==len(self.members),'SNAPSHOT_EP_SITES')
        plan=sites[0]['dispatch']['placement']
        epoch=plan['epoch']
        require(epoch and plan['service']==self.service and tuple(plan['ep'])==self.ep
                and len(plan['slots'])==len(self.ep),
                'SNAPSHOT_EP_CONFIG')
        observations={}
        for i,(rank,site,boot) in enumerate(zip(self.members,sites,self.boots,strict=True)):
            obs=site['ownership']
            require(site['rank']==obs['rank']==rank and obs['boot']==boot
                    and tuple(site['tp'])==self.tp[i//len(self.tp[0])]
                    and site['dispatch']['placement']==plan and obs['epoch']==epoch
                    and obs['layout']=='whole_expert' and obs['split_intermediate'] is False
                    and site['dispatch']['experts']==plan['logical_count'],
                    'SNAPSHOT_EP_SLOT')
            observations[rank]=obs
        checked=Placement.verify(epoch=epoch,members=self.ep,
                placements=dict(zip(self.ep,plan['slots'],strict=True)),
                observations=[observations[r] for r in self.ep],
                physical_to_logical=plan['physical_to_logical'],experts=plan['logical_count'])
        require(all(site['ownership']['placement']==checked.identity for site in sites),
                'SNAPSHOT_EP_EPOCH')
        return checked

    def phase(self,rows,*,stage,operation,stamp):
        require(type(operation) is str and operation and self.service==stamp['service'] and stamp['owner']
                and natural(stamp['generation']) and stamp['generation']>0
                and stamp['action'] in ('enable','disable') and len(rows)==len(self.members),
                'SNAPSHOT_TRANSACTION')
        for i,(row,rank,boot) in enumerate(zip(rows,self.members,self.boots,strict=True)):
            require(row['site']==rows[0]['site'] and row['name']==rows[0]['name']
                    and natural(row['rank']) and row['rank']==rank and row['boot']==boot
                    and natural(row['engine']) and row['engine']==i//len(self.tp[0])
                    and row['operation']==operation and row['stage']==stage
                    and row['synchronized'] is True and row['ok'] is True
                    and all(type(row[k]) is type(v) and row[k]==v for k,v in stamp.items()),
                    'SNAPSHOT_RECEIPT')
        return fingerprint(dict(service=self.service,stamp=stamp,boots=self.boots,tp=self.tp,
                                ep=self.ep,operation=operation,stage=stage))

    def routes(self, placement, receipts):
        """Reorder EP evidence only with the observed EP permutation."""
        require(placement.members==self.ep and len(receipts)==len(self.members)
                and all(x['rank']==r for x,r in zip(receipts,self.members,strict=True)),
                'SNAPSHOT_EP_ORDER')
        indexed={row['rank']:row for row in receipts}
        return placement.verify_copies([indexed[r] for r in self.ep])

    def linear(self,sites,rows,mode,*,stage):
        """Apply after the adapter checked disjoint TP ranges and full coverage."""
        from .service_projection_snapshots import snapshot_fields
        require(stage in ('drained','applied') and len(sites)==len(rows)==len(self.members),
                'SNAPSHOT_FIELDS')
        dispatch=sites[0]['dispatch']
        require(dispatch.get('reader_kind') in (None,'shared_a8_tp'),'SNAPSHOT_ROLE')
        _,copies,primary,optional=snapshot_fields(dispatch,mode)
        column={}
        all_ranks={}
        fields=None
        width=len(self.tp[0])
        for i,(r,site,rank) in enumerate(zip(rows,sites,self.members,strict=True)):
            engine,slot=divmod(i,width)
            require(site['rank']==r['rank']==rank and tuple(site['tp'])==self.tp[engine]
                    and site['dispatch']==dispatch and site['site']==r['site']==sites[0]['site']
                    and site['witness']==r['witness'] and site['ownership']
                    and site['ownership']==sites[slot]['ownership'],'SNAPSHOT_SLICE')
            proof=r['undo' if stage=='drained' else 'written']
            values=proof['before' if stage=='drained' else 'modified']
            if fields is None:
                fields=set(values)
            require(proof['scope']==site['ticket'] and primary<=fields<=primary|optional
                    and values.keys()==fields,'SNAPSHOT_COPY_FIELDS')
            for field,record in values.items():
                key=field if field.rsplit('.',1)[0] in copies else (slot,field)
                table=all_ranks if type(key) is str else column
                digest=record['sha256']
                require(type(digest) is str and len(digest)==64 and
                        all(char in '0123456789abcdef' for char in digest)
                        and table.setdefault(key,record)==record,
                        'SNAPSHOT_COPY_MISMATCH')
        return dict(replicated=len(all_ranks),tp_columns=len(column),
                    sha256=fingerprint([sorted(all_ranks.items()), sorted(column.items())]))

    def clean(self,held,cleaned):
        """An idle receipt is separate from byte recovery of each named field."""
        require(len(held)==len(cleaned)==len(self.members),'SNAPSHOT_RECOVERY_MEMBERS')
        for phase,rows in (('drained',held),('applied',cleaned)):
            first=rows[0]
            self.phase(rows,stage=phase,operation=first['operation'],
                       stamp={k:first[k] for k in ('generation','owner','service','action')})
        for rank,boot,prev,row in zip(self.members,self.boots,held,cleaned,strict=True):
            originals=prev['undo']['before']
            proof=row['physical_recovery']
            require(prev['rank']==row['rank']==rank and prev['boot']==row['boot']==boot
                    and prev['action']=='enable' and row['action']=='disable'
                    and prev['service']==row['service']==self.service
                    and all(prev[k]==row[k] for k in ('generation','owner','name','site','engine'))
                    and row['scope']==prev['undo']['scope'] and row['operands']==prev['unmodified']
                    and row['binding'] is None and row['idle_audit'] is row['bytes_verified'] is row['restored'] is True
                    and all(row[k]==0 for k in ('leases','bindings','hooks','owners'))
                    and len(proof)==len(originals)>0 and {p['field'] for p in proof}==originals.keys(),
                    'SNAPSHOT_RECOVERY_OWNER')
            for p in proof:
                original=originals[p['field']]
                require(p['byte_equal'] is True and p['bytes']==original['nbytes']
                        and p['before_sha256']==p['restored_sha256']==original['sha256'],
                        'SNAPSHOT_RECOVERY_BYTES')
