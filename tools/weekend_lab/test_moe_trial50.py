"""Checks of the recorded per-owner proof, separate from operator unit tests."""
import copy
import unittest

from service_trial21 import (MOE_NAMES, MOE_WHEEL, catalogue, load_targets,
                             moe_wave, reviewed_scope, text_check)


def pair(step=1,*,micro=True,capacity=True,empty=False):
    members={}
    for i in (0,1):
        owner=not micro or i==1
        target=198 if micro else 130
        writes=0 if empty or (capacity and not owner) else step
        local=[192*i,192*(i+1)] if micro else [0,256]
        proof=dict(local=local,calls=step,changed=writes,eligible={str(target):step} if capacity else {},
            owned=step if capacity and owner else 0,already_zero=step if capacity and owner and empty else 0,
            order_sha256=str(step)*64)
        members[i]=dict(role='expert_capacity' if capacity else 'expert_routing',reader='npu_moe_token_unpermute',
            paths={'AllGatherCommImpl':step},routing=proof,first_failure=None,missing=0,rejected=0,
            attempts=dict(attempts=step,hits=writes,skips=step-writes,consumed=step,failed=0))
    return members


class MoEChecks(unittest.TestCase):
    def test_only_blue_tp2_scopes(self):
        self.assertRegex(MOE_WHEEL,r'^[0-9a-f]{64}$')
        self.assertNotEqual(MOE_WHEEL,'0'*64)
        build=dict(sha256=MOE_WHEEL)
        self.assertEqual(len(catalogue(build)),20)
        for model in ('q4','v41'):
            self.assertEqual(load_targets(MOE_WHEEL,model),MOE_NAMES)
            for op in ('roles','roles-measure','roles-load'):
                self.assertEqual(reviewed_scope(build,dict(model=model,operation=op)),set(MOE_NAMES))
        for model in ('v41-tp8-ep8','q4-a3'):
            with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                reviewed_scope(build,dict(model=model,operation='roles'))

    def test_load_review_uses_actual_family_of_the_whole_group(self):
        from service_load_review20 import load_family
        for p,m in [('q4-tp2','q4'),('v41-tp2-ep2','v41')]:
            f=load_family([dict(profile=p),dict(profile=p)])
            self.assertEqual(f,m)
            self.assertEqual(load_targets(MOE_WHEEL,f),MOE_NAMES)
        for profiles in ([],['q4-tp2','v41-tp2-ep2'],['q4-tp8']):
            with self.assertRaisesRegex(ValueError,'LOAD_PROFILE'):
                load_family([dict(profile=p) for p in profiles])

    def test_one_owner_and_continued_consumption(self):
        for micro in (True,False):
            for cap in (True,False):
                kwargs=dict(micro=micro,capacity=cap)
                for n in (1,2):
                    before={0:{},1:{}} if n==1 else pair(1,**kwargs)
                    joined=moe_wave(pair(n,**kwargs),before,**kwargs)
                    self.assertTrue(joined['verified'])
                    self.assertEqual(joined['group_writes'],1 if micro and cap else 2)
        self.assertFalse(moe_wave(pair(empty=True),{0:{},1:{}},micro=True,capacity=True)['verified'])

    def test_partial_or_crossed_group_fails(self):
        for key,value in [('order_sha256','4'*64),('eligible',{'199':1}),('local',[0,192]),
                          ('owned',0),('changed',0),('already_zero',1)]:
            bad=pair()
            bad[1]['routing'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                moe_wave(bad,{0:{},1:{}},micro=True,capacity=True)
        for field,value in [('paths',{'MC2CommImpl':1}),('rejected',1),('missing',1)]:
            bad=pair()
            bad[0][field]=value
            with self.assertRaises(ValueError):
                moe_wave(bad,{0:{},1:{}},micro=True,capacity=True)
        with self.assertRaises(ValueError):
            moe_wave({0:pair()[0]},{0:{},1:{}},micro=True,capacity=True)
        with self.assertRaises(ValueError):
            moe_wave(pair(),pair(),micro=True,capacity=True)

def site_group(micro,mode,fused):
    from fault_injection.b3.service_moe import AMD,UPSTREAM,MODEL,Q4_SOURCES,V41_SOURCES,SOURCES
    model='v41' if micro else 'q4'
    files={m:h for m,h in SOURCES[model].items() if '.w8a8.' not in m and
           (fused or not m.endswith('.fused_topk_router'))}
    files.update({MODEL:V41_SOURCES[MODEL]} if micro else {m:Q4_SOURCES[m] for m in (AMD,UPSTREAM)})
    width,n,k,layer=(5120,384,6,3) if micro else (2048,256,8,0)
    site=f'language_model.model.layers.{layer}.mlp'
    replica=dict(weight=dict(shape=[n,width],dtype='torch.bfloat16',sha256='a'*64))
    if micro:
        replica['e_score_correction_bias']=dict(shape=[n],dtype='torch.float32',sha256='b'*64)
    dispatch=dict(width=width,experts=n,routed=k,shared=0,ep_size=2 if micro else 1,
        selector='AscendFusedTopKRouter' if fused else 'AscendGroupedTopKRouter',
        sources=files,internal=True,quantization='AscendW4A8DynamicFusedMoEMethod',
        required_dispatch='TokenDispatcherWithAllGather',consumer='npu_moe_token_unpermute')
    def make(i):
        return dict(site=site,method='V41MoE' if micro else 'Q4MoE',witness=str(i)*64,
            role='expert_capacity' if mode==MOE_NAMES[0] else 'expert_routing',
            dispatch=copy.deepcopy(dispatch),replica=copy.deepcopy(replica),
            ownership=dict(layout='expert_range',start=192*i if micro else 0,end=192*(i+1) if micro else n))
    return {str(i):make(i) for i in range(2)}


class Sites(unittest.TestCase):
    def test_exact_scope(self):
        for micro in (True,False):
            for name in MOE_NAMES:
                for fused in (True,False):
                    group=site_group(micro,name,fused)
                    text_check(name,group,micro)
                    for key,value in [('site','other'),('witness','wrong'),('role','mlp_output'),
                                      ('method','V1'),('replica',{}),('ownership',{})]:
                        bad=copy.deepcopy(group)
                        bad['1'][key]=value
                        with self.subTest(key=key), self.assertRaises(ValueError):
                            text_check(name,bad,micro)
                    for key,value in [('sources',{}),('required_dispatch','other'),('routed',2),
                                      ('shared',1),('quantization','Other')]:
                        bad=copy.deepcopy(group)
                        for item in bad.values():
                            item['dispatch'][key]=value
                        with self.assertRaisesRegex(ValueError,'MOE_DISPATCH'):
                            text_check(name,bad,micro)

class Review(unittest.TestCase):
    def test_logical_intervals_and_ep_owner(self):
        from moe_review50 import domain_counts
        def interval(num,micro,cap=True):
            return [dict(rank=i,value=dict(report=r)) for i,r in
                    pair(num,micro=micro,capacity=cap).items()]
        for micro in (True,False):
            for cap in (True,False):
                waves=[interval(i,micro,cap) for i in range(1,5)]
                result=domain_counts(waves,'expert_capacity' if cap else 'expert_routing',micro)
                self.assertTrue(result['exact'])
                self.assertEqual((result['calls'],result['changed_min']),(4,4))
                self.assertEqual(result['rank_writes'],4 if cap and micro else 8)
                with self.assertRaisesRegex(ValueError,'MOE_FOUR_WAVES'):
                    domain_counts(waves[:-1],'expert_capacity',micro)
        waves=[interval(i,False) for i in (2,3,4,5)]
        for wave in waves:
            for bank in wave:
                report=bank['value']['report']
                report['routing']['changed']-=1
                report['routing']['already_zero']=1
                report['attempts']['hits']-=1
                report['attempts']['skips']=1
        summary=domain_counts(waves,'expert_capacity',False)
        self.assertFalse(summary['exact'])
        self.assertEqual((summary['changed_min'],summary['changed_max']),(4,5))

    def test_rank_proof_never_credits_a_remote_write(self):
        from moe_review50 import group_wave,cross_check
        reports=pair()
        joined,_=group_wave([dict(rank=i,value=dict(report=r)) for i,r in reports.items()],
                             {0:{},1:{}},'expert_capacity',True)
        wave=[dict(rank=i,consumed=1,hits=i,requests=2,observed_max=2) for i in (0,1)]
        cross_check(wave,joined)
        self.assertTrue(all(x['matched'] for x in wave))
        self.assertFalse(wave[0]['local_write'])
        self.assertTrue(wave[1]['local_write'])
        wave[0]['observed_max']=1
        cross_check(wave,joined)
        self.assertFalse(wave[0]['matched'])
        wave[0]['hits']=1
        with self.assertRaisesRegex(ValueError,'MOE_PROGRESS'):
            cross_check(wave,joined)

    def test_selector_control_requires_equal_input_and_separates_permutations(self):
        from moe_review50 import compare_first
        roles={}
        def make_sample():
            return dict(step=1,valid=32,membership='b'*64,before_scores='a'*64,selector_input='a'*64,
                        logical='d'*64,logical_sets='c'*64,dispatch_ids='b'*64,first_ids=[1,2])
        for label,name in zip(('moe.expert_overflow','moe.router_round'),MOE_NAMES):
            routing={r:dict(first={'1-multi':make_sample()}) for r in ('0','1')}
            roles[label]=dict(inputs='e'*64,recipe=dict(scope='one'),dispatch=site_group(True,name,True),
                              measurement=dict(routing=routing))
        altered=routing['0']['first']['1-multi']
        altered.update(logical='e'*64,first_ids=[2,1],selector_input='b'*64)
        peer=routing['1']['first']['1-multi']
        peer.update(dispatch_ids='c'*64)
        review=compare_first(roles)
        self.assertTrue(review['comparable'])
        self.assertTrue(review['by_rank']['0']['order_only'])
        self.assertFalse(review['by_rank']['0']['sets_changed'])
        self.assertTrue(review['by_rank']['1']['physical_only'])
        altered.update(first_ids=[2,3],logical_sets='f'*64)
        self.assertEqual(compare_first(roles)['by_rank']['0']['first_row_replacements'],1)
        altered['before_scores']='0'*64
        self.assertFalse(compare_first(roles)['comparable'])
        altered['step']=2
        self.assertFalse(compare_first(roles)['by_rank']['0']['matched'])

    def test_mixed_install_report_is_never_relabelled(self):
        import hashlib
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from verify_install20 import archive_report
        with TemporaryDirectory() as d:
            folder=Path(d)/'run'
            folder.mkdir()
            (folder/'test.whl').write_bytes(b'proof')
            source=dict(wheel='test.whl',verified_sources=1,sha256=hashlib.sha256(b'proof').hexdigest())
            (folder/'build.json').write_text(json.dumps(source))
            other=dict(source,fresh=dict(files=1))
            other['sha256']='5'*64
            (folder.parent/'run-tested.json').write_text(json.dumps(other))
            out=folder.parent/'install.json'
            with self.assertRaisesRegex(ValueError,'MIXED_INSTALLATION_REPORT'):
                archive_report(folder,out)
            self.assertFalse(out.exists())

class RecordedSamples(unittest.TestCase):
    def example(self,capacity,remote=False):
        reader='npu_moe_token_unpermute'
        fields=('before_scores selector_input logical logical_sets physical_sha256 permutation '
                'dispatch_ids selected_weights group_list sorted_input expert_result abs_indices '
                'before_weights probs combined finalized')
        m={f:'a'*64 for f in fields.split()}
        n=0 if remote else 1
        m.update(reader=reader,dispatch='TokenDispatcherWithAllGather',producer='_compute_router_logits',
                 shared=0,first_ids=list(range(6)),first_physical=list(range(6)),local=[0,192],
                 changed=n,changed_rows=n,valid_rows=64)
        recipe=dict(consumer=reader,semantic_version='1.0.0')
        if capacity:
            recipe.update(role='expert_capacity',mode='expert_overflow',gain=1)
            target=196 if remote else 1
            m.update(assigned=2,capacity=1,over_capacity=1,owned=not remote,physical=target,expert=target)
            if remote:
                m.update(reason='NONLOCAL')
            else:
                m.update(last_kept=[1,2],first_omitted=[0,2],probs='b'*64)
        else:
            recipe.update(role='expert_routing',mode='router_round',gain=3)
            m.update(levels=3,selector_input='b'*64)
        detail=dict(metrics=m,code='CHANGED' if n else 'NO_OPERAND_CHANGE')
        row=dict(detail=detail,per_request_output=['3'*64,'4'*64],source='a'*64,output='5'*64)
        return recipe,{'2-multi':row}

    def test_distinct_readers_and_ownership(self):
        from moe_review50 import samples
        for cap,remote in [(True,False),(True,True),(False,False)]:
            recipe,records=self.example(cap,remote)
            self.assertEqual(samples(recipe,records)['2-multi']['changed'],int(not remote))
            with self.assertRaisesRegex(ValueError,'MOE_EMPTY_SAMPLES'):
                samples(recipe,{})
            with self.assertRaisesRegex(ValueError,'MOE_BATCH_KEY'):
                samples(recipe,{'2-single':records['2-multi']})
            mutations=[('dispatch','MC2'),('valid_rows',1),('reader','forward'),('physical_sha256',1),
                       ('first_ids',[0]*6)]
            if cap:
                mutations.extend([('owned',remote),('physical',-1),('capacity',2),('selector_input','f'*64)])
                if not remote:
                    mutations.extend([('probs','a'*64),('first_omitted',[1,2])])
            else:
                mutations.extend([('levels',4),('probs','b'*64),('selector_input','a'*64)])
            for name,value in mutations:
                wrong=copy.deepcopy(records)
                wrong['2-multi']['detail']['metrics'][name]=value
                with self.subTest(field=name),self.assertRaises(ValueError):
                    samples(recipe,wrong)
