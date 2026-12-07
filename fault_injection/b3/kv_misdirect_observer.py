"""Observe existing C21 locals after its real writer; never replay or mutate."""
import copy
from torch.utils._python_dispatch import _disable_current_modes
from .foundation_binding import require
from .sampling_contract_observer import digest as host_digest
from .kv_misdirect_fragment import destination,postwrite


def digest(value):
    # The common digest consumes host bytes. Capture is observational: transfer
    # a detached snapshot, never call numpy() on a device tensor directly.
    with _disable_current_modes():return host_digest(value.detach().cpu())


def baseline_start(mapping,caches):
    """Private hashes at the actual writer boundary; no fault or cache write."""
    rows={};source=mapping['slots'][-1];allocation=mapping['allocation_block_size']
    stop=mapping['token_start']+mapping['token_count'];kernel=mapping['kernel_block_size']
    prior=[mapping['pages'][p//allocation]*allocation+p%allocation for p in range(stop-1)]
    with _disable_current_modes():
        for relation in ('in_block','cross_block'):
            candidates=[s for s in prior if (s//kernel==source//kernel)==(relation=='in_block')]
            dst=candidates[0] if candidates else None;witness=destination(mapping,[],relation,source,dst)
            rows[relation]=dict(destination_proof=witness,old_source=[digest(t.view(-1,*t.shape[-2:])[source]) for t in caches])
    return rows


def baseline_finish(rows,caches,expected):
    with _disable_current_modes():
        for row in rows.values():
            witness=row['destination_proof'];source=witness['source'];dest=witness['destination']
            actual=[digest(t.view(-1,*t.shape[-2:])[source]) for t in caches]
            require(actual==[digest(t[-1]) for t in expected],'KV_MISDIRECT_BASELINE_REAL_PRODUCER')
            row['intended_source']=actual
            row['correct_destination']=None if dest is None else [digest(t.view(-1,*t.shape[-2:])[dest]) for t in caches]
            row['mutation_performed']=False
    return rows


class MisdirectCalls:
    def __init__(self,observer,runtime):
        from .kv_misdirect import call
        self.o,self.r=observer,runtime;self.code=call.__code__;self.pending={}

    def profile(self,frame,event,arg):
        if frame.f_code is not self.code or event not in ('call','return'):return
        o=self.o
        try:
            require(frame.f_locals.get('runtime') is self.r and o.local.depth>0,'KV_MISDIRECT_RUNTIME_FRAME')
            if event=='call':
                require(id(frame) not in self.pending,'KV_MISDIRECT_NESTED_CALL')
                self.pending[id(frame)]=dict(frame=frame,start=len(o.events),postwrite=None)
            else:self.finish(frame)
        except Exception as error:
            self.pending.pop(id(frame),None);o.capture_error('KV_MISDIRECT:'+str(error))

    def writer_completed(self,site):
        matches=[p for p in self.pending.values() if p['frame'].f_locals.get('site')==site]
        require(len(matches)==1,'KV_MISDIRECT_WRITER_OWNER')
        p=matches[0];v=p['frame'].f_locals
        require(p['postwrite'] is None,'KV_MISDIRECT_WRITER_REPLAYED')
        if v['destination'] is None:p['postwrite']={'skipped':True};return
        with _disable_current_modes():
            p['postwrite']=dict(source=[digest(t.view(-1,*t.shape[-2:])[v['source']]) for t in (v['key'],v['value'])],
                destination=[digest(t.view(-1,*t.shape[-2:])[v['destination']]) for t in (v['key'],v['value'])])

    def finish(self,frame):
        o=self.o;r=self.r;v=frame.f_locals
        pending=self.pending.pop(id(frame));site=v['site'];notice=v['notice']
        events=o.events[pending['start']:]
        begins=[e for e in events if e['kind']=='kv_backend_begin' and e['boundary']=='writer']
        require(len(begins)==1,'KV_MISDIRECT_SINGLE_REAL_WRITER');begin=begins[0]
        ends=[e for e in events if e['kind']=='kv_backend_end' and e['call']==begin['call']]
        require(len(ends)==1 and begin['site']==site and begin['frame']==o.local.frame
            and begin['notice']==notice and begin['slot_values']==v['expected'],'KV_MISDIRECT_WRITER_JOIN')
        witness=destination(begin['mapping'],sorted(v['held']),r.recipe['block_relation'],v['source'],v['destination'])
        record=dict(kind='kv_misdirect_result',frame=o.local.frame,site=site,notice=copy.deepcopy(notice),
            writer_begin=begin['sequence'],writer_end=ends[0]['sequence'],destination_proof=witness,bytes_proof=None)
        if not witness['skipped']:
            require(v.get('allowed') is True and v['pair']==[witness['source'],witness['destination']],
                'KV_MISDIRECT_WRITE_NOT_COMPLETED')
            with _disable_current_modes():
                require(bool(v['valid'].item()),'KV_MISDIRECT_REAL_WRITER_INVALID')
                olds=[];intended=[];after_source=[];after_dest=[];lease_source=[];lease_dest=[]
                for suffix,cache,old,new in (('',v['key'],v['old_k'],v['intended_k']),
                        ('/value',v['value'],v['old_v'],v['intended_v'])):
                    entry=r.kv_ledger.entries[(site+suffix,notice['request_id'])]
                    require(entry['generation']==notice['request_generation'] and entry['cache'] is cache,
                        'KV_MISDIRECT_LEASE_IDENTITY')
                    require(entry['saved_slot_ids'][-1]==v['pair'],'KV_MISDIRECT_LEASE_PAIR')
                    index,saved,valid,_=entry['writes'][-1]
                    require(index.detach().cpu().tolist()==v['pair'] and bool(valid.item()),'KV_MISDIRECT_LEASE_INDEX')
                    flat=cache.view(-1,*cache.shape[-2:]);source,dest=v['pair']
                    olds.append(digest(old));intended.append(digest(new))
                    after_source.append(digest(flat[source]));after_dest.append(digest(flat[dest]))
                    lease_source.append(digest(saved[0]));lease_dest.append(digest(saved[1]))
                real=pending['postwrite'];require(real is not None and real['source']==intended,'KV_MISDIRECT_POSTWRITE_CAPTURE')
                record['bytes_proof']=postwrite(witness,olds,intended,real['destination'],after_source,after_dest,lease_source,lease_dest)
        o.append(record)
