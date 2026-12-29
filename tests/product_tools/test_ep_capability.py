"""Isolated CPU checks of the proposed EP stack gate, without authorizing attach."""
from contextvars import Context
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import FunctionType, ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import test_combined_session as combined
from test_service_replicas import group
from fault_injection.b3 import service_ep_capability as cap
from fault_injection.b3.service_qsa_replicas import RUNNERS


def native(module, function):
    """Use independent module globals so the actual frame lookup is testable."""
    return FunctionType(function.__code__,vars(module),argdefs=function.__defaults__)


class EPStack(unittest.TestCase):
    def prepare(self, identity=None):
        def execute_model(self,scheduler_output,intermediate_tensors=None,dummy_run=False,is_profile=False):
            input_batch = scheduler_output
            raise AssertionError('native execution is outside this check')

        def prepare_inputs(self,scheduler_output,batch_req_state,batch_desc,num_active_loras):
            raise AssertionError('selection must not issue a request')

        def collective(self,input_,dim=-1):
            raise AssertionError('selection must not issue a collective')

        self.modules = modules = {k:ModuleType(k) for k in (cap._GROUP, *(r[0] for r in RUNNERS))}
        self.enterContext(patch.dict(sys.modules,modules))
        self.dp_module, self.npu, self.base = modules.values()
        cls = object
        for module, (name, kind, _) in zip((self.base,self.npu), reversed(RUNNERS), strict=True):
            cls = type(kind,(cls,),dict(__module__=name,execute_model=native(module,execute_model),
                                         prepare_inputs=native(module,prepare_inputs)))
            setattr(module,kind,cls)
        self.runner = runner = cls()
        runner.req_states=NS(req_id_to_index={})
        if identity is None:
            member=dict(world=[7,11,15,19],tp=[15,7],ep=[19,15,11,7],dp=[15,19],rank=15,engine=0)
            identity=dict(boot='worker',rank=15,tp=member['tp'],ep=member['ep'],replica=member)
        member=identity['replica']
        self.dp_module.GroupCoordinator=type('GroupCoordinator',(),dict(
            all_gather=native(self.dp_module,collective), reduce_scatter=native(self.dp_module,collective)))
        self.groups={}
        for axis in ('world','dp','tp','ep'):
            obj=self.groups[axis]=self.dp_module.GroupCoordinator()
            vars(obj).update(vars(group(member[axis],member['rank'])))
            setattr(self.dp_module,'get_'+axis+'_group',lambda obj=obj:obj)
        self.dp=dp=self.groups['dp']
        self.session=NS(pins=[],runner=runner,dp=dp,group=member,
            site=NS(fused=True,module=NS(moe_config=NS(dp_group=dp))),
            inv=NS(epoch=identity['boot'],identity=identity,runner=runner))

    def test_unavailable_or_changed_source_is_only_an_observation(self):
        self.prepare()
        evidence={}
        self.assertTrue(cap.ep_reader_stack(self.session,evidence=evidence))
        self.assertEqual(evidence['measured'],dict.fromkeys(self.modules))
        with TemporaryDirectory() as tmp:
            before={}
            for text in ('# upstream', '# harmless change'):
                for i,module in enumerate(self.modules.values()):
                    p=Path(tmp)/f'{i}.py'
                    p.write_text(text+str(i),encoding='utf-8')
                    module.__file__=str(p)
                evidence={}
                self.assertTrue(cap.ep_reader_stack(self.session,evidence=evidence))
                self.assertEqual(set(evidence['unverified']),set(self.modules))
                for key in self.modules:
                    self.assertNotEqual(before.get(key),evidence['measured'][key])
                before=evidence['measured']
        with patch.object(cap,'observe_source',side_effect=AssertionError('no source IO')):
            self.assertTrue(cap.ep_reader_stack(self.session))

    def test_actual_frame_and_prepare_contracts(self):
        self.prepare()
        def execute_model(self,scheduler_output,dummy_run=False,is_profile=False):
            raise AssertionError('no input_batch available')
        def malformed(self,scheduler_output,*,metadata=None):
            raise AssertionError('different input contract')
        with patch.object(self.base.GPUModelRunner,'execute_model',native(self.base,execute_model)):
            with self.assertRaisesRegex(ValueError,'EP_RUNNER_FRAME'):
                cap.ep_reader_stack(self.session)
        with patch.object(self.npu.NPUModelRunner,'prepare_inputs',native(self.npu,malformed)):
            with self.assertRaisesRegex(ValueError,'EP_RUNNER_PREPARE'):
                cap.ep_reader_stack(self.session)
        def extra(self,scheduler_output,required,dummy_run=False,is_profile=False):
            raise AssertionError('unavailable extra argument')
        with patch.object(self.npu.NPUModelRunner,'execute_model',native(self.npu,extra)):
            with self.assertRaisesRegex(ValueError,'EP_RUNNER_SCHEDULE'):
                cap.ep_reader_stack(self.session)
        with patch.object(self.runner,'execute_model',self.npu.NPUModelRunner().execute_model):
            with self.assertRaisesRegex(ValueError,'EP_RUNNER_SCHEDULE'):
                cap.ep_reader_stack(self.session)
        with patch.object(self.npu.NPUModelRunner.execute_model,'__defaults__',(None,True,False)):
            with self.assertRaisesRegex(ValueError,'EP_RUNNER_FLAGS'):
                cap.ep_reader_stack(self.session)
        with patch.object(self.runner.req_states,'req_id_to_index',None):
            with self.assertRaisesRegex(ValueError,'EP_RUNNER_REQUESTS'):
                cap.ep_reader_stack(self.session)

    def test_wrong_column_missing_collective_and_stale_ownership(self):
        self.prepare()
        for axis in self.groups:
            g=self.groups[axis]
            with patch.object(g,'ranks',g.ranks[::-1]), self.assertRaises(ValueError):
                cap.ep_reader_stack(self.session)
        with patch.object(self.dp_module,'get_ep_group',None), self.assertRaisesRegex(ValueError,'GROUP_GETTER'):
            cap.ep_reader_stack(self.session)
        with patch.object(self.session.site.module.moe_config,'dp_group',self.groups['tp']):
            with self.assertRaisesRegex(ValueError,'EP_DP_OWNER'):
                cap.ep_reader_stack(self.session)
        for name in ('all_gather','reduce_scatter'):
            with patch.object(self.dp,name,None),self.assertRaisesRegex(ValueError,'DP_COLLECTIVE'):
                cap.ep_reader_stack(self.session)
            with patch.object(type(self.dp),name,lambda self,input_,dim,extra:None):
                with self.assertRaisesRegex(ValueError,'DP_SIGNATURE'):
                    cap.ep_reader_stack(self.session)

    def test_only_current_real_qsa_binding_may_wrap_the_runner(self):
        rig=combined.Combined()
        self.addCleanup(rig.doCleanups)
        rig.build(declared=True)
        q,e=rig.q,rig.e
        qi=q.target.inventory
        runner=rig.runner
        rig.on('drained')
        attach=e.adapter.attach
        checked=[]
        key=tuple(rig.hold['key'])
        def verify(session):
            with self.assertRaisesRegex(ValueError,'EP_RUNNER_OWNER'):
                Context().run(cap.ep_reader_stack,session)
            checked.append(cap.ep_reader_stack(session))
            with self.assertRaisesRegex(ValueError,'EP_PAIR_NESTED'),cap.paired_activation(q,e,key):
                self.fail('nested permit')
            with patch.object(q,'generation',q.generation+1):
                with self.assertRaisesRegex(ValueError,'EP_PAIR_GENERATION'):
                    cap.ep_reader_stack(session)
            with patch.object(runner,'execute_model',qi.execute):
                with self.assertRaisesRegex(ValueError,'EP_PAIR_GENERATION'):
                    cap.ep_reader_stack(session)
            attach(session)
        with patch.object(e.adapter,'attach',verify):
            self.assertTrue(rig.on('applied')['armed'])
        self.assertEqual(checked,[True])
        self.assertIsNone(cap._PAIR.get())
        self.assertTrue(rig.stop()['idle_audit'])
        self.assertEqual(runner.execute_model,qi.execute)
        self.assertEqual(runner.prepare_inputs,qi.prepare)

    def test_fingerprint_only_drift_still_runs_and_unwinds_both_readers(self):
        from dcatpfi_tools.service_ep_observer import MODULES
        rig=combined.Combined()
        self.addCleanup(rig.doCleanups)
        rig.build(declared=True)
        directory=Path(self.enterContext(TemporaryDirectory()))
        measured={}
        for index,name in enumerate((cap._GROUP,*(row[0] for row in RUNNERS))):
            p=directory/f'comment-{index}.py'
            p.write_text(f'# equivalent packaging change {name}',encoding='utf-8')
            sys.modules[name].__file__=str(p)
            measured[name]=sha256(p.read_bytes()).hexdigest()
            self.assertNotEqual(measured[name],MODULES[name])
        before=rig.on('drained')
        self.assertTrue(rig.on('applied')['armed'])
        evidence=rig.e.target.inventory.ep_sources
        self.assertEqual(evidence['measured'],measured)
        self.assertEqual(set(evidence['unverified']),set(measured))
        rig.runner.execute_model(rig.schedule)
        done=rig.stop()
        self.assertTrue(done['idle_audit'])
        for branch,proof in done['branches'].items():
            self.assertEqual(proof['operands'],before['branches'][branch]['unmodified'])
            self.assertFalse(proof['final']['first_failure'])
        self.assertGreater(done['branches']['qsa']['final']['readers'],0)
        self.assertEqual(done['branches']['expert']['final']['completed_steps'],1)
        # The next activation rechecks the methods, without hashing the files again.
        rig.hold['key'][2]=2
        rig.on('drained',generation=2)
        with patch.object(cap,'observe_source',side_effect=AssertionError('repeated source read')):
            with patch.object(type(rig.fixture.dp),'reduce_scatter',lambda self,input_,*,dim:None):
                with self.assertRaisesRegex(ValueError,'EP_DP_SIGNATURE'):
                    rig.on('applied',generation=2)
        self.assertTrue(rig.on('rolled_back',generation=2)['idle_audit'])
        self.assertIs(rig.runner.execute_model,rig.base)

    def test_same_members_but_foreign_group_rolls_back_before_any_forward(self):
        rig=combined.Combined()
        self.addCleanup(rig.doCleanups)
        rig.build(declared=True)
        identity=rig.e.target.inventory.identity
        other=combined.slots.GroupCoordinator(identity,'dp')
        self.assertEqual(other.ranks,rig.fixture.dp.ranks)
        self.assertTrue(rig.on('drained')['ready'])
        with patch.object(sys.modules[cap._GROUP],'get_dp_group',return_value=other):
            with self.assertRaisesRegex(ValueError,'EP_DP_OWNER'):
                rig.on('applied')
        self.assertTrue(rig.on('rolled_back')['idle_audit'])
        self.assertIs(rig.runner.execute_model,rig.base)
        self.assertEqual(rig.fixture.calls,[])
