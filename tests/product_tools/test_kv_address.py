"""Same-generation readback and natural propagation for both address layouts."""
import unittest
from types import SimpleNamespace as Obj

import torch

from fault_injection.b3.service_alias import Owner, equal_bits
from fault_injection.b3.service_catalogue import (
    ADDRESS_NAME, PREVIOUS_SEED, CONTRACTS, describe, model_contract)
from fault_injection.b3.service_kv_address import adjacent_write
from fault_injection.b3.service_qsa_pages import Row
from fault_injection.b3.service_qsa_state import MainWrite
from fault_injection.b3.service_swa_write import JointWrite


class AddressProof(unittest.TestCase):
    def setUp(self):
        self.pool=tuple(torch.full((4,128,2,8),-23,dtype=torch.bfloat16) for _ in range(2))
        self.prev={}
        self.rule=CONTRACTS[ADDRESS_NAME]

    def step(self,n,*,seqs=('a','b'),reset=(),mask=None,normal=None,hold=False):
        rows=[]
        for i,name in enumerate(seqs):
            page=1+int(name=='b')
            rows.append(Row(i,i,Owner(name,page,self.pool[0].size(1)*page+n,n),False,self.pool[0].size(1)))
        slots=torch.tensor([r.slot() for r in rows]+[-1])
        data=[normal if normal is not None else n]
        data=[data[0]+20*r.page() for r in rows]+[0]
        k=torch.tensor(data,dtype=torch.bfloat16).view(-1,1,1).expand(-1,2,8).clone()
        v=k.neg()
        before=tuple(x.clone() for x in (k,v,slots))
        w=MainWrite(self.rule,self.pool,rows,k,v,slots,self.prev,set(reset))
        self.assertIs(w.key,k)
        self.assertIs(w.value,v)
        self.assertEqual(w.mapping[-1].item(),-1)
        w.seed()
        for i,r in enumerate(rows):
            page,offset=divmod(w.mapping[i].item(),128)
            for tensor,payload in zip(self.pool,(w.key,w.value)):
                tensor[page,offset].copy_(payload[i])
        self.assertTrue(all(equal_bits(a,b) for a,b in zip(before,(k,v,slots))))
        self.prev=w.writes
        if not hold:
            w.before_read(rows)
            w.consumed(rows,[set(range(n+1)) if mask is None else mask for _ in rows],sample=True)
        return w

    def test_pair_no_value_compensation_no_swap(self):
        self.step(3)
        self.step(4,seqs=('b','a'))
        x=self.step(5)
        self.assertEqual(x.mapping.tolist(),[132,260,-1])
        self.assertEqual(x.counters['address_pairs'],2)
        self.assertEqual(x.counters['read_misdirected'],0)
        for p in (1,2):
            for j,t in enumerate(self.pool):
                self.assertEqual(t[p,3:6,0,0].tolist(),[(-1)**j*(20*p+k) for k in (3,5,3)])
                self.assertTrue((t[p,6:]==-23).all())
        y=self.step(6,seqs=('b','a'))
        self.assertEqual(y.counters['read_address_pairs'],2)
        for e in y.examples:
            self.assertEqual(e['seed']['position']+2,e['position'])
            self.assertEqual(e['seed']['key'],e['key'])
            self.assertEqual(e['value'],e['seed']['value'])
            self.assertEqual(e['destination']['key'],e['source'])
            self.assertEqual(e['destination']['value'],e['value_source'])
            self.assertNotEqual(e['destination']['source'],e['key'])
        self.assertFalse(any(i.anchor or i.displaced for i in self.prev.values()))

    def test_same_request_two_visible_rows_required(self):
        self.step(4)
        self.step(5)
        x=self.step(6,reset=('a',))
        self.assertEqual(x.counters['address_pairs'],1)
        self.assertEqual(x.mapping.tolist(),[134,261,-1])
        y=self.step(7,mask={6,7})
        self.assertEqual(y.counters['read_address_pairs'],0)

    def test_no_seed_on_gap_boundary_or_identical_values(self):
        self.step(10)
        self.step(11,normal=10)
        for i in (12,25,125,126,127):
            self.assertFalse(self.step(i).seeds)

    def test_history_cannot_be_recycled(self):
        self.step(3)
        self.step(4)
        self.pool[1][1,3].zero_()
        with self.assertRaisesRegex(ValueError,'QSA_STORED_ROW_CHANGED'):
            self.step(5)

    def test_reader_observes_both_cache_operands(self):
        self.step(3)
        self.step(4)
        x=self.step(5,hold=True)
        self.pool[1][1,4].zero_()
        with self.assertRaisesRegex(ValueError,'QSA_STORED_ROW_CHANGED'):
            x.before_read(x.decoded)

    def test_joint_all_columns_and_real_next_read(self):
        storage=torch.full((4,2,128,1,512),-31,dtype=torch.bfloat16)
        pool=storage[:,1]
        rule=model_contract(self.rule,'v41')
        for pos in range(7,11):
            state=dict(info=([Obj(sequence='r',start=0,stop=1)],),shape=1,coords=[[1,pos]],
                       proof=dict(lengths=[pos+1],live=[(0,[1])],left=127))
            indices=torch.tensor(state['coords'])
            original=torch.full((1,512),pos,dtype=torch.bfloat16)
            change=JointWrite(rule,pool,indices,original,state,[6],self.prev,set())
            change.seed()
            self.assertIs(change.payload,original)
            pool[change.indices[:,0],change.indices[:,1],0]=change.payload
            self.assertEqual(indices.tolist(),[[1,pos]])
            reads=change.joined(True)
            self.prev=change.records
            self.assertEqual(change.counts['read_address_pairs'],int(pos==10))
            self.assertEqual(change.counts['address_pairs'],int(pos==9))
        self.assertTrue((storage[:,0]==-31).all())
        self.assertTrue((pool[1,7:11,:, :]==torch.tensor([7,9,7,10]).view(-1,1,1)).all())
        self.assertEqual(reads[0]['seed']['written'],reads[0]['written'])
        self.assertNotEqual(reads[0]['destination']['normal'],reads[0]['written'])
        self.assertEqual(reads[0]['destination']['written'],reads[0]['normal'])

    def test_origin_and_address_safeguards(self):
        a,b,c=[(torch.tensor([i]),) for i in range(3)]
        for values in ((a,b,a),(a,b,b),(b,b,c)):
            self.assertIsNone(adjacent_write(*values,seed=8,destination=9,source=10,page_size=128))
        for seed in (6,126,127):
            with self.assertRaisesRegex(ValueError,'GEOMETRY'):
                adjacent_write(a,b,c,seed=seed,destination=128,source=129,page_size=128)

    def test_installed_names_separate_legacy_and_joint(self):
        from dcatpfi_tools.b3_public_names import service_public_names
        names=service_public_names()
        self.assertEqual(names['kv.misdirect.in_block']['internal_name'],ADDRESS_NAME)
        self.assertEqual(names['kv.misdirect.previous_seed']['internal_name'],PREVIOUS_SEED)
        for model,version,old in [('q4','3.0.0','key_only_compensated_value'),
                                  ('v41','3.1.0','joint_pair_swap')]:
            new=describe(ADDRESS_NAME,model)
            self.assertEqual(new['semantic_version'],version)
            self.assertEqual(new['mode'],'misdirect_kv')
            self.assertEqual(describe(PREVIOUS_SEED,model)['address_variant'],old)

class AddressIntegration(unittest.TestCase):
    """Run both QSA stores through the dispatch adapter, not just its planner."""
    def test_both_qsa_writers_and_later_gbsa(self):
        from fault_injection.b3 import service_qsa_cache as qsa
        import sys
        from unittest.mock import patch
        for fused in (False,True):
            with self.subTest(fused=fused):
                cache=tuple(torch.zeros(3,128,1,16,dtype=torch.bfloat16) for _ in range(2))
                layer=Obj(impl=Obj(),kv_cache=cache,indexer=Obj(raw_key_cache=Obj(prefix='side')),layer_name='main')
                ctx={}
                modules={qsa.QSA:Obj(get_forward_context=lambda:Obj(attn_metadata=ctx)),
                         qsa.LI:Obj(),qsa.GBSA:Obj()}
                runner=Obj(model=Obj(get_submodule=lambda _:layer))
                with patch.dict(sys.modules, modules):
                    live=qsa.QsaCache(runner,layer,None,CONTRACTS[ADDRESS_NAME],measure=False)
                calls=[]
                def store(k,v,slots):
                    dest=int(slots[0])%128
                    calls.append((dest,int(k.flatten()[0]),int(v.flatten()[0])))
                    for pool,payload in zip(cache,(k,v)):
                        pool[1,dest].copy_(payload[0].reshape(1,-1))

                def attend():
                    k=torch.full((1,1,16),n,dtype=torch.bfloat16)
                    v=k.neg()
                    if fused:
                        live.packed(lambda **kw:store(kw['key'],kw['value'],kw['slot_mapping']),
                                    key=k.flatten(1),value=v.flatten(1),slot_mapping=mapping,
                                    key_cache=cache[0],value_cache=cache[1])
                    else:
                        live.independent(lambda _,k,v,c,s:store(k,v,s),layer,k,v,cache,mapping)
                    self.assertEqual(int(mapping[0]),128+n)
                    count=(n+1)//4
                    def gbsa(q,key,value,*a,**kw):
                        if n==11:
                            self.assertEqual(key[1,8:12,0,0].tolist(),[8,10,8,11])
                            self.assertEqual(value[1,8:12,0,0].tolist(),[-8,-10,-8,-11])
                        return kw.get('out',q.clone()),None
                    return live.read(gbsa,k,*cache,torch.arange(count).view(1,1,count),
                                     torch.tensor([[count]]),[1,4],layout_q='TND',layout_kv='PA_BBND',
                                     layout_sparse_pattern=4,mask_mode=1,residual_block_mode=1,quant_mode=0,
                                     block_table=block,seqused_kv=length,cu_seqlens_q=torch.tensor([0,1]),
                                     **({'out':torch.empty_like(k)} if fused else {}))
                def run(_):
                    live.frame=({'status':'OBSERVED','token_row_status':'OBSERVED','request_ids':['req'],
                                 'request_to_state_slot':{'req':0},'token_row_ranges':{'req':(0,1)}},{'req':1})
                    live.steps+=1
                    return live.run(attend)
                for n in range(8,12):
                    mapping=torch.tensor([128+n])
                    block=torch.tensor([[1]])
                    length=torch.tensor([n+1])
                    ctx.update(main=Obj(num_actual_tokens=1,block_table=block,slot_mapping=mapping),
                               side=Obj(num_actual_tokens=1,token_to_req=torch.tensor([0]),
                                        logical_positions=torch.tensor([n]),seq_lens=length))
                    live.execute(run,Obj(finished_req_ids=[],scheduled_new_reqs=[]))
                    r=live.report()
                    self.assertIsNone(r['first_failure'])
                    self.assertEqual(r['cache'].get('read_address_pairs',0),int(n==11))
                self.assertEqual(calls,[(8,8,-8),(9,9,-9),(9,10,-10),(11,11,-11)])
                self.assertEqual(r['main_writes'],{'lightning_v2' if fused else 'independent':4})
                self.assertEqual(r['gbsa'],{'out' if fused else 'copy':4})
                live.detach()
                self.assertFalse(live.previous)

class DedicatedAddress(unittest.TestCase):
    def test_bound_scope(self):
        import os
        from unittest.mock import patch
        from dcatpfi_tools.service_dedicated_worker import scope
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='kv-address'):
            for profile in ('isolated-v41-1x2','isolated-q4-1x2'):
                os.environ['DCAT_DEDICATED_DP']=profile
                self.assertEqual(scope(),(ADDRESS_NAME,))
            os.environ['DCAT_DEDICATED_DP']='isolated-q4-2x1'
            with self.assertRaisesRegex(ValueError,'KV_ADDRESS_TP2_ONLY'):
                scope()

    def test_counter_only_or_single_rank_cannot_prove_following_reader(self):
        from tools.service_validation.dedicated_review import address_reads
        for q4 in (True,False):
            def observation(n):
                row=dict(role='main_cache',mode='misdirect_kv',steps=8*n,missing=0,persistent_writes=0,
                         membership_sha256='a'*64,reader='generic_block_sparse_attention' if q4 else 'npu_sparse_flash_mla')
                if q4:
                    row.update(gbsa=dict(copy=7*n),main_writes=dict(independent=7*n))
                else:
                    row.update(swa_band=dict(checked=7*n))
                row['cache' if q4 else 'joint_cache']=dict(writers=7*n,address_pairs=2*n,changed=2*n,
                                                           read_misdirected=n,read_address_pairs=n)
                return dict(value=dict(report=row))
            records={'a-open':dict(evidence=dict(site='target'))}
            for n in (1,2):
                records['a-query-'+str(n-1)]=dict(ranks=[observation(n),observation(n)])
            def replay():
                return address_reads(records.__getitem__,'a',[[0],[1]],q4)
            self.assertEqual(replay()['waves'][1][1]['later_reads'],1)
            v=records['a-query-1']['ranks'][1]['value']['report']
            v['membership_sha256']='b'*64
            with self.assertRaisesRegex(ValueError,'KV_ADDRESS_RANK_DRIFT'):
                replay()
            v['membership_sha256']='a'*64
            c=v['cache' if q4 else 'joint_cache']
            c.update(read_address_pairs=1,read_misdirected=1)
            with self.assertRaisesRegex(ValueError,'KV_ADDRESS_STALLED'):
                replay()
            c['read_address_pairs']=0
            with self.assertRaisesRegex(ValueError,'KV_ADDRESS_READ'):
                replay()
