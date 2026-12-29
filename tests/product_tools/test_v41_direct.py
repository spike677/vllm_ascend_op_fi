"""The focused prefill schedule must never turn omissions into coverage."""
import unittest
from copy import deepcopy

from tools.service_validation import visual_cases as cases
from tools.service_validation.v41_batch_review import direct_selection,check_direct


class Tokenizer:
    def __init__(self,size=45):
        self.size=size
        self.prompts=[]

    def apply_chat_template(self,messages,enable_thinking):
        assert enable_thinking is False
        self.prompts.append(messages)
        return [42]*(self.size-1)+[len(self.prompts)]


class Direct(unittest.TestCase):
    def setUp(self):
        self.profile=dict(protocol='v41-batched-shared',model='v41',exercise=cases.DIRECT)
        self.catalogue=[dict(name=n,public='p.'+n.split('.')[-1]) for n in (*cases.DIRECT_NAMES,'another')]
        self.requests=cases.direct_inputs(Tokenizer())
        self.items=direct_selection(self.profile,self.catalogue)

    def test_exact_subset(self):
        self.assertEqual([c['name'] for c in self.items],list(cases.DIRECT_NAMES))
        self.assertEqual(direct_selection({},self.catalogue),self.catalogue)
        for bad in (dict(protocol='v41-batched-routed'),dict(exercise=''),dict(model='q4')):
            with self.assertRaises(ValueError):
                direct_selection({**self.profile,**bad},self.catalogue)
        for bad in (self.catalogue[1:],self.catalogue*2):
            with self.assertRaises(ValueError):
                direct_selection(self.profile,bad)

    def test_routed_limited_to_previous(self):
        from tools.service_validation.visual_cases import ROUTED_DIRECT
        spec=dict(self.profile,protocol='v41-batched-routed',exercise=ROUTED_DIRECT)
        self.assertEqual(direct_selection(spec,self.catalogue),self.items[:1])
        with self.assertRaises(ValueError):
            direct_selection(dict(spec,protocol='v41-batched-shared'),self.catalogue)
        def doc(k):
            i=int(k[-1]) if '-wave-' in k else 0
            return [dict(index=x,input_sha256=self.requests[x]['input_sha256'],
                         response=dict(prompt_token_ids=self.requests[x]['ids'],usage=dict(prompt_tokens=45)))
                    for x in cases.routed_samples()[i]]
        check_direct(doc,self.requests,self.items[:1],routed=True)
        with self.assertRaises(ValueError):
            check_direct(doc,self.requests,self.items[:1])

    def test_tokenizer(self):
        for n in (1,129):
            with self.assertRaises(ValueError):
                cases.direct_inputs(Tokenizer(n))
        self.assertEqual(len(cases.direct_inputs(Tokenizer(128))),7)

    def test_all_waves_and_stages(self):
        def doc(label):
            wave=int(label[-1]) if '-wave-' in label else 0
            out=[]
            for i in cases.ep_shared_samples()[wave]:
                x=self.requests[i]
                out.append(dict(index=i,input_sha256=x['input_sha256'],
                                response=dict(prompt_token_ids=x['ids'],usage=dict(prompt_tokens=45))))
            return deepcopy(out)
        check_direct(doc,self.requests,self.items)
        for phase in ('base','wave-1','wave-3','restored'):
            def changed(k):
                batch=doc(k)
                if k=='cfe-scale_transfer_corruption-'+phase:
                    batch[-1]['response']['prompt_token_ids'][3]+=1
                return batch
            with self.assertRaises(ValueError):
                check_direct(changed,self.requests,self.items)
        swapped=deepcopy(self.requests)
        swapped.reverse()
        with self.assertRaises(ValueError):
            check_direct(doc,swapped,self.items)

class StackSubset(unittest.TestCase):
    def setUp(self):
        from fault_injection.b3.service_expert_binding import EP_ALL
        self.contracts=[dict(name=name) for name in EP_ALL]
        self.spec=dict(model='q4',protocol='q4-ep-stack',exercise=cases.STACK_SHARED)
        self.name='b3.row10.batch_scale_crowding'

    def test_fixed_target_and_original_cases(self):
        self.assertEqual(direct_selection(self.spec,self.contracts),[dict(name=self.name)])
        self.assertEqual(direct_selection({},self.contracts),self.contracts)
        for profile in (dict(self.spec,model='v41'),dict(self.spec,exercise=cases.DIRECT),
                        dict(self.spec,protocol='q4-ep-all')):
            with self.assertRaises(ValueError):
                direct_selection(profile,self.contracts)
        for contracts in (self.contracts*2,[c for c in self.contracts if c['name']!=self.name]):
            with self.assertRaises(ValueError):
                direct_selection(self.spec,contracts)

    def test_qsa_shared_holds_other_six(self):
        from tools.service_validation.build_dedicated import stage
        profile=dict(self.spec,protocol='q4-dp-queries',exercise=cases.QSA_SHARED)
        self.assertEqual([x['name'] for x in direct_selection(profile,self.contracts)],[self.name])
        for invalid in (dict(profile,exercise=cases.STACK_SHARED),dict(profile,model='v41'),
                        dict(profile,protocol='q4-ep-stack'),dict(profile,protocol='q4-dp-persistent')):
            with self.assertRaises(ValueError):
                direct_selection(invalid,self.contracts)
        for options in (dict(),dict(ep_stack=True),dict(dp_scales=True),dict(dp_queries=True,quant_sample=True)):
            with self.assertRaisesRegex(ValueError,'QSA_SHARED_SCOPE'):
                stage(None,None,api_count=1,qsa_shared_only=True,**options)

    def test_individual_scopes_complement_sealed_shared_wave(self):
        from fault_injection.b3.service_qsa_replicas import TRANSIENT
        from fault_injection.b3.service_expert_binding import EP_ALL
        for task,order,trial in [('q4-dp-queries',TRANSIENT,cases.QSA_INDIVIDUAL),
                                 ('q4-ep-stack',EP_ALL,cases.STACK_INDIVIDUAL)]:
            spec=dict(self.spec,protocol=task,exercise=trial)
            full=[dict(name=n) for n in order]
            kept=direct_selection(spec,full)
            self.assertEqual(kept,[c for c in full if c['name']!=self.name])
            self.assertEqual(len(kept),6)
            for wrong in (full[:-1],full+[full[0]],kept,full+[dict(name='new')]):
                with self.assertRaises(ValueError):
                    direct_selection(spec,wrong)
            for task2 in ('q4-dp-persistent','q4-ep-stack' if task=='q4-dp-queries' else 'q4-dp-queries'):
                with self.assertRaises(ValueError):
                    direct_selection(dict(spec,protocol=task2),full)

    def test_individual_seal_rejects_overlapping_requests(self):
        from tools.service_validation.build_dedicated import stage
        for options in ({},dict(ep_stack=True,route_fixed=True),dict(dp_scales=True),
                        dict(dp_queries=True,qsa_shared_only=True),dict(dp_queries=True,quant_sample=True),
                        dict(ep_stack=True,stack_shared_only=True),dict(dp_queries=True,api_count=2)):
            with self.assertRaisesRegex(ValueError,'INDIVIDUAL_PROFILE'):
                stage(None,None,individual_only=True,**dict({'api_count':1},**options))

    def test_interrupted_only_after_six_complete_pairs(self):
        from tools.service_validation.qsa_producer_review import interrupted_stack
        codes='SERVICE_RESPONSE_LIMIT_CHECK_STATUS'
        api=dict(frontend=dict(run='run'),api_boot='boot',api_pid=8,members=[0,1])
        state=dict(phase='FAILED',error='SERVICE_PROBE_FAILED',exit=1)
        contracts=[dict(c,mode='shared_int8' if c['name']==self.name else 'other',
                        public='quant.batch_scale_crowding') for c in self.contracts]
        controls={'exit-open':dict(run='run',generation=13),
                  'exit-ack-0':dict(query=dict(run='run'),run='run',api=0,boot='boot',
                                    pid=8,failed=False,unfinished=0,inflight=0,accepted=12,complete=12),
                  'release':dict(removed=True,completed=12,exit=0),
                  'dcat-batch_scale_crowding-query-4':dict(exit_code=0,service='run',ranks=[
                      dict(rank=i,ok=True) for i in api['members']],
                      active_key=dict(owner='u',key=['run','u',13,self.name])),
                  'dcat-batch_scale_crowding-clean':dict(exit_code=5,code=codes,
                      public_name='quant.batch_scale_crowding',command=dict(verb='clean')),
                  'dcat-batch_scale_crowding-clean-command':dict(
                      argv=['dcat','clean','quant.batch_scale_crowding'],exit=5)}
        def select(data,files=(),profile=None):
            return interrupted_stack(data.__getitem__,files,api,state,
                                     profile or dict(protocol='q4-ep-stack'),contracts)
        selected,failed=select(controls)
        self.assertEqual(len(selected),6)
        self.assertNotIn(self.name,[c['name'] for c in selected])
        self.assertFalse(failed['recovery_proven'])
        for field,k,v in [('release','completed',11),('exit-open','generation',12),
                          ('release','removed',False),('exit-ack-0','unfinished',1),
                          ('dcat-batch_scale_crowding-clean','code','OTHER')]:
            copy=deepcopy(controls)
            copy[field][k]=v
            with self.assertRaises(ValueError):
                select(copy)
        with self.assertRaises(ValueError):
            select(controls,['device/cfe-batch_scale_crowding-open.json'])
        with self.assertRaises(ValueError):
            select(controls,profile=self.spec)
