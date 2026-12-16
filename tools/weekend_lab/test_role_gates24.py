"""Test immutable review inputs without requiring a device or workspace archives."""
import copy
import unittest

from role_gates24 import ROOT, read, matched_routes, expected_argv, reviewed_recovery
from role_native24 import worker_pids


class Window(unittest.TestCase):
    def test_token_delta_without_decoding(self):
        import json
        from service_choice33 import matched
        from role_export24 import development
        def sample(last,prompt=128):
            rec=dict(prompts=[[prompt],[2048]],tokens=[[1],[last]],text=['',''])
            wire=dict(choices=[dict(index=j,text='',token_ids=rec['tokens'][j]) for j in (1,0)])
            return rec,json.dumps(wire).encode()
        answers=matched([sample(2),sample(3),sample(2)],True)
        self.assertEqual([a['token_changed'] for a in answers],[False,True])
        self.assertIsNone(answers[1]['text_changed'])
        x=dict(deployment='one',window='one',public='op',limited=False,
               mechanism='证据不足',text_changed=False,token_changed=True,consumer='qmm',
               recovered=True,qualification_granted=False,routes=['dcat','cfe'])
        matrix={'rows':[dict(row=3,contract22=[x],roles24=[])]}
        linked={'one':(False,{'op':dict(dcat=answers,cfe=answers)})}
        summary=development(matrix,linked)
        self.assertIsNone(summary['observed_changes'])
        self.assertEqual(summary['token_changes'],[3])
        self.assertEqual(summary['text_unavailable'],[3])
        x['token_changed']=False
        with self.assertRaisesRegex(ValueError,'CHOICE_DELTA'):
            development(matrix,linked)
        with self.assertRaisesRegex(ValueError,'CHOICE_PROMPT'):
            matched([sample(2),sample(3,127),sample(2)],True)
        rec,raw=sample(2)
        with self.assertRaisesRegex(ValueError,'CHOICE_INDEX'):
            matched([sample(2),(rec,raw.replace(b'"index": 1',b'"index": 0')),sample(2)],True)

    def test_model_union_is_not_a_qualification(self):
        from role_export24 import development
        x=dict(deployment='A',window='one',public='op',limited=False,
               mechanism='证据不足',text_changed=False,token_changed=False,consumer='qmm',recovered=True,
               qualification_granted=False,routes=['dcat'])
        y=dict(x,deployment='B',window='two',routes=['cfe'])
        row=dict(row=3,contract22=[x,y],roles24=[],work={'status':'snapshot'})
        m=dict(rows=[row])
        self.assertEqual(development(m)['rows'],[])
        x['routes']=['dcat','cfe','reopen']
        y['routes']=['dcat','cfe']
        summary=development(m)
        self.assertEqual(summary['rows'],[3])
        self.assertEqual(summary['variants'],1)
        self.assertEqual(len(row['installed_closures']),2)
        self.assertFalse(summary['qualification_granted'])
        self.assertEqual(row['work'],{'status':'snapshot'})
        y['recovered']=False
        with self.assertRaisesRegex(ValueError,'PROJECTION_CLOSURE'):
            development(m)

    def test_model_union_requires_both_audits(self):
        from role_export24 import observed_routes
        ok=dict(audit=True,recovery='state_verified',text_change=False,token_change=False)
        z=dict(public='alias',reader='conv',formal='device',deployment='B',
               grade='部分机理一致',writes_and_consumption=True,qualification_granted=False,
               routes=dict(cfe=ok,dcat=ok))
        r=dict(roles24=[z],contract22=[])
        self.assertEqual(observed_routes(r)[0]['mechanism'],z['grade'])
        for routes in (dict(cfe=ok),dict(cfe=ok,dcat=dict(ok,audit=False)),
                       dict(cfe=dict(ok,recovery='unknown'),dcat=ok)):
            z['routes']=routes
            with self.assertRaisesRegex(ValueError,'ROLE_CLOSURE'):
                observed_routes(r)

    def test_separate_load_dispatch(self):
        from service_load_review20 import check_role_reader
        for micro,reader in ((True,'dsa_v41_forward'),(False,'rotary_emb.forward')):
            recipe=dict(role='norm',name='test',consumer=reader)
            report=dict(role='norm',reader=reader,readers=2,batches={'2-single':1},attempts=dict(consumed=1))
            if not micro:
                report['fused_steps']=0
            check_role_reader(recipe,report,'test',micro)
            for bad in (dict(reader='other'),dict(readers=1),dict(fused_steps=1)):
                with self.assertRaises(ValueError):
                    check_role_reader(recipe,dict(report,**bad),'test',micro)
            if not micro:
                del report['fused_steps']
                with self.assertRaisesRegex(ValueError,'LOAD_QSA_DISPATCH'):
                    check_role_reader(recipe,report,'test',micro)

    def test_terminal_band_uses_final_inflight_step(self):
        from service_load_review20 import terminal_band
        def report(n):
            return dict(role='rotary',reader='npu_sparse_flash_mla',
                        attempts=dict(failed=0,attempts=n,consumed=n),first_failure=None,
                        swa_band=dict(checked=n,expired_aliases=1,window=128,sample=dict(
                            page=11,block=0,end_exclusive=128,first_read=128,first_query=255,
                            reader=0,writer=[1,0])))
        prior={k:report(2) for k in (0,1)}
        events=[dict(rank=k,final=report(130)) for k in (1,0)]
        self.assertEqual(terminal_band(events,prior)['0']['checked'],130)
        for bad in (events[:1],events[:1]*2,[events[0],dict(rank=0,final=report(2))]):
            with self.assertRaises(ValueError):
                terminal_band(bad,prior)
        events[0]['final']['swa_band']['sample']['page']=12
        with self.assertRaisesRegex(ValueError,'SWA_FINAL_SEQUENCE'):
            terminal_band(events,prior)

    def test_native_mask_witness(self):
        from role_review24 import checked_band
        sample=dict(reader=1,block=0,page=7,writer=[0,1],first_query=255,
                    first_read=128,end_exclusive=128)
        proof=dict(window=128,checked=2,expired_aliases=1,sample=sample)
        report=dict(swa_band=proof,role='rotary',reader='npu_sparse_flash_mla',
                    attempts=dict(failed=0,attempts=2,consumed=2),first_failure=None)
        self.assertEqual(checked_band(report),proof)
        for change in (dict(checked=1),dict(window=256),dict(expired_aliases=0),
                       dict(sample=None),dict(sample=dict(sample,first_read=127)),
                       dict(sample=dict(sample,first_read=127,first_query=254)),
                       dict(sample=dict(sample,writer=[1,0]))):
            with self.assertRaisesRegex(ValueError,'SWA_'):
                checked_band(dict(report,swa_band=dict(proof,**change)))

    def test_effective_deployment(self):
        from review_admission21 import runtime_group
        base=dict(deployment_sha256='base',deployment=dict(model='small'),ranks=[0,1])
        def probe(n,other=None,cli=None):
            argv=['vllm','serve','/model','--max-model-len',str(cli or n),
                  '--max-num-batched-tokens',str(n),'--max-num-seqs','8','--tensor-parallel-size','2']
            members=[dict(rank=i,runtime=dict(max_model_len=k,max_batched_tokens=k,capacity=8,tp_size=2))
                     for i,k in enumerate([n,other or n])]
            return runtime_group(base,dict(native_preflight=dict(launch=argv)),members,argv)
        self.assertNotEqual(probe(2048)['deployment_sha256'],probe(8192)['deployment_sha256'])
        self.assertEqual(probe(2048)['base_deployment_sha256'],'base')
        for changes in (dict(other=8192),dict(cli=8192)):
            with self.assertRaisesRegex(Exception,'ROLE_'):
                probe(2048,**changes)

    def test_log_rank_pairs(self):
        for suffix in ('','_EP{}'):
            lines=['(Worker_TP%d%s pid=%d)'%(i,suffix.format(i),99+i) for i in (1,0)]
            self.assertEqual(worker_pids(' '.join(lines*3)),{0:99,1:100})

    def test_incomplete_ambiguous_and_foreign(self):
        part='(Worker_TP0_EP0 pid=99)'
        for suffix in ('','(Worker_TP1_EP1 pid=99)','(Worker_TP1 pid=100)',
                       '(Worker_TP1_EP2 pid=100)','(Worker_TP1_EP1 pid=100)(Worker_TP0_EP0 pid=102)',
                       '(Worker_TP1_EP1 pid=100)(Worker_TP2_EP2 pid=101)'):
            with self.assertRaisesRegex(RuntimeError,'TP2_LOG'):
                worker_pids(part+suffix)

    def test_actual_user_command(self):
        usage=(ROOT/'native-dev8.md').read_text(encoding='utf8')
        args=expected_argv(usage,'v41',True)
        for opt in ('--max-model-len','--max-num-batched-tokens'):
            self.assertEqual(args[args.index(opt)+1],'8192')
        self.assertEqual(args[args.index('--max-num-seqs')+1],'8')
        with self.assertRaises(ValueError):
            expected_argv(usage,'q4',True)
        with self.assertRaises(ValueError):
            expected_argv(usage.replace('--max-num-seqs 8','--max-num-seqs 1'),'v41',True)


class Evidence(unittest.TestCase):
    def test_missing_and_mixed_routes(self):
        names=read(ROOT/'catalogue-dev8.json')['public']
        doc=read(ROOT/'qt8-review.json')
        proof=read(ROOT/'qt8-join.json')['variants']
        def verify(v):
            return matched_routes('q4',v,names,proof)
        self.assertEqual(verify(doc),11)
        for change in (dict(audit=False),dict(consumer='other'),dict(public='norm.variance_over'),
                       dict(real_elf=True),dict(measured_native=True),dict(mode='dcat')):
            x=copy.deepcopy(doc)
            x['validated'][0].update(change)
            with self.assertRaises(ValueError):
                verify(x)
        x=copy.deepcopy(doc)
        x['validated'][0]['ranks'][1]['waves'][1]['consumed']=0
        with self.assertRaises(ValueError):
            verify(x)

    def test_no_reuse_on_new_drift_or_changed_artifact(self):
        gates=read(ROOT/'qt8-gates.json')
        controls=gates['control']
        stress=gates['load']
        joined=read(ROOT/'qt8-join.json')
        self.assertTrue(reviewed_recovery(controls,stress,joined))
        for changed in (dict(idle_within_control=False),dict(outputs_sha256='0'*64),
                        dict(repeat_after_clean={'mixed':[1]})):
            with self.assertRaises(ValueError):
                reviewed_recovery(dict(controls,**changed),stress,joined)
        with self.assertRaises(ValueError):
            reviewed_recovery(controls,dict(stress,archive='0'*64),joined)

class PoolEvidence(unittest.TestCase):
    def test_no_binding_or_receipt_substitution(self):
        from role_join24 import compare_rotary_capacity
        for tag in ('vt8','vl8'):
            d=read(ROOT/(tag+'-join.json'))
            item,=[v for v in d['variants'].values() if v['recipe']['role']=='rotary']
            other=dict(dispatch=item['comparison']['measurement_dispatch'],sample_by_rank=item['samples'])
            record,=[r for r in read(ROOT/'swa-pool24.json')['pairs'] if r['formal_archive']==d['formal_archive']]
            env=dict(wheel=d['artifact'],image=d['image'],workers=[dict(runtime=dict(
                max_model_len=record['limit'],max_batched_tokens=record['limit'],capacity=8,
                runner='v1',prefix=False,external_kv=False,speculative=False,asynchronous=False)) for _ in range(2)])
            def apply(obj,source=d['measurement_archive']):
                return compare_rotary_capacity(item,obj,env,d['formal_archive'],source)
            self.assertEqual(apply(other),item['comparison'])
            with self.assertRaises(ValueError):
                apply(other,'f'*64)
            for change in ('reader','page','offset','geometry','stream','count'):
                x=copy.deepcopy(other)
                dispatch=x['dispatch']['1']
                sample=x['sample_by_rank']['1']['1-multi']
                if change=='reader':
                    dispatch['method']='unrelated'
                if change=='page':
                    sample['mapping'][0][2]=record['measured_pages']
                if change=='offset':
                    sample['mapping'][0][3]+=1
                if change=='geometry':
                    dispatch['replica']['geometry'][1]=64
                if change=='stream':
                    dispatch['dispatch']['overlap']=not dispatch['dispatch']['overlap']
                if change=='count':
                    dispatch['replica']['geometry'][0]+=1
                with self.subTest(tag=tag,change=change),self.assertRaises(ValueError):
                    apply(x)
