"""Exercise the paired CLI transport. Simulated four-Worker evidence, no NPU."""
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fault_injection.b3.service_expert_binding import ROUTE_NAMES
from tools.service_validation import paired_text_io as io,paired_q4,paired_routes
from dcatpfi_tools import service_dedicated as dedicated
import test_paired_route_receipts as receipts
import test_paired_commands as cli
import test_paired_execution as fake
import test_paired_text_io as transport
import test_paired_q4


class Capture(unittest.TestCase):
    command=transport.Collect.command

    def setUp(self):
        deployment=test_paired_q4.Deployment('test_paired')
        asyncio.run(deployment.asyncSetUp())
        self.addCleanup(deployment.doCleanups)
        self.view=deployment.apis[0]
        self.census=deployment.check([self.view])
        receipts.attach(self.view,self.census,depth=40)
        self.root=Path(self.enterContext(TemporaryDirectory())).resolve()
        self.out=self.root/'text-checks'
        self.socket=self.root/'control'
        self.socket.touch()
        self.commands=[]
        self.settings=dict(run=deployment.run_id,expected=deployment.expected,installed='b'*64)
        self.enterContext(patch.dict(os.environ,dict(cli.environment('q4-ep-routes'),
            USERPROFILE=str(self.root),HOME=str(self.root),
            DCAT_SERVICE_TRIAL_FILE=str(self.root/'permit.json')),clear=True))
        self.enterContext(patch('fault_injection.b3.service_projection_plan.installed',
                                return_value=(receipts.MANIFEST,{})))
        self.enterContext(patch.object(io.worker,'environment',return_value=self.root))
        self.enterContext(patch.object(io.service_socket,'address',return_value=self.socket))
        self.enterContext(patch.object(io,'installed_files',return_value=dict(sha256='b'*64)))
        self.enterContext(patch.object(io.paired_commands.commands,'installed_files',
                                       return_value=dict(version='test',sha256='b'*64)))
        self.enterContext(patch.object(io,'_script',lambda p:self.root/p))
        self.enterContext(patch.object(io.subprocess,'run',self.command))
        fixture=fake.Field()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.images=fixture.docs['route-images']
        self.enterContext(patch.object(io.visual_cases,'images',return_value=self.images))
        point=cli.point(deployment)
        # Exercise the actual CLI and controller filter checks. Stop before
        # any approval or write, including when the command is well-formed.
        self.calls=[]
        async def stop(ctrl,op,payload):
            self.calls.append((op,payload))
            return dict(exit_code=4,code='STOP_BEFORE_ADMISSION',state_unchanged=True)
        self.enterContext(patch.object(dedicated.Controller,'command',stop))
        self.enterContext(patch.object(io.service_socket,'call',
                                       lambda op,q:asyncio.run(point.command(op,q))))
        self.scope=paired_q4.route_scope([self.view],self.census,ROUTE_NAMES)
        self.public={rec['internal_name']:p for p,rec in io.service_public_names().items()}
        io._write(self.root/'open',dict(run=deployment.run_id))

    def stage(self,expires=None):
        io._write(self.root/'start-0',self.view)
        data=dict(self.scope,scope='isolated-development',expires=expires or int(time.time())+600)
        target=self.root/'permit.json'
        target.write_bytes(json.dumps(data,sort_keys=True).encode())
        if os.name!='nt':
            target.chmod(0o400)

    def local(self,n=0,program='dcat'):
        name=ROUTE_NAMES[n]
        return io._Local(program=program,variant=name,public=self.public[name],**self.settings)

    def test_both_names_and_actions(self):
        self.stage()
        for n,name in enumerate(ROUTE_NAMES):
            for program in ('dcat','dcatpfi-registry'):
                label,argv=paired_routes.commands(name,self.public[name],program,api=self.view)
                with self.local(n,program).collect() as tr:
                    self.assertEqual(tr.frames,dict(enumerate(paired_routes.request_bytes(
                        self.images,name=name))))
                    self.assertEqual(tr.actions['enable'],argv['open'])
                    for bad in (argv['open'][:3],argv['open'][:-1]+['*.self_attn.*'],
                                argv['open']+['--layers','1'],argv['clean']+['--layers','1']):
                        with self.assertRaisesRegex(ValueError,'CFE_ACTION'):
                            tr.command(label+'-open',bad)
                    tr.command(label+'-open',argv['open'])
                    self.assertEqual(tr.doc(label+'-open')['code'],'STOP_BEFORE_ADMISSION')
                    self.assertEqual(tr.doc(label+'-open-command'),dict(argv=argv['open'],exit=4))
                    self.assertEqual(self.calls[-1][0],'enable')
                    self.assertEqual(self.calls[-1][1]['target_filter']['module_glob'],argv['open'][-1])
        self.assertEqual(self.commands.count('export-cfe'),1)
        self.assertEqual(self.commands.count('inject'),2)
        self.assertEqual(self.commands.count('enable'),2)

    def test_old_local_witness_cannot_cover_full_layer_command(self):
        receipts.attach(self.view,self.census)
        self.scope=paired_q4.route_scope([self.view],self.census,ROUTE_NAMES)
        self.stage()
        with self.assertRaisesRegex(ValueError,'PAIRED_EXPERT_EXPORT_SCOPE'),self.local().collect():
            self.fail()
        self.assertFalse(self.calls)

    def test_missing_second_engine(self):
        self.scope['targets'][ROUTE_NAMES[0]].pop(str(self.view['members'][-1]))
        self.stage()
        with self.assertRaisesRegex(ValueError,'PERMIT_TARGETS'),self.local().collect():
            self.fail()
        self.assertFalse(self.calls)

    def test_expired(self):
        self.stage(int(time.time())-5)
        with self.assertRaisesRegex(ValueError,'TRIAL_SCOPE'),self.local().collect():
            self.fail()
        self.assertFalse(self.calls)

    def test_cross_tp(self):
        group=self.view['identity'][0]['tp']
        group[1]=self.view['identity'][-1]['rank']
        self.stage()
        with self.assertRaises(ValueError):
            self.local()
        self.assertFalse(self.calls)

    def test_task_drift(self):
        self.stage()
        tr=self.local()
        os.environ['DCAT_DEDICATED_TASK']='q4-ep-stack'
        with self.assertRaisesRegex(ValueError,'PAIRED_GATE'),tr.collect():
            self.fail()
        self.assertFalse(self.calls)


class Effects(unittest.TestCase):
    def setUp(self):
        from fault_injection.b3.service_expert_binding import EP_SHARED
        self.name,=EP_SHARED
        self.fixture=fake.Field()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.doc=self.fixture.docs.__getitem__
        frames=io._frames(self.name,self.doc('route-images'))
        waves=paired_routes._waves(self.name)
        def infer(tag,items):
            self.fixture.infer(tag,io.visual_cases.ENDPOINT,[(i,frames[i]) for i in items])
        for i,items in enumerate(waves):
            infer('c-wave-'+str(i),items)
        for phase in ('base','restored'):
            infer('c-'+phase,waves[0])
            self.assertEqual(io.visual_cases.shared_references(infer,'c',waves,phase),[2,3,4])
        self.result=dict(first_joint_wave=3,requests=paired_routes.check_requests(self.doc,'c',name=self.name),
                         waves=[dict(hits=[0,0,0,int(i>=2)],calls=[0,0,0,1],readers=[1]*4,
                                 joint_slots=int(i>=3),joint_by_owner=[0,0,0,int(i>=3)]) for i in range(5)])

    def test_only_joint_wave(self):
        result=paired_routes.shared_result(self.doc,'c',self.result)
        self.assertEqual(result['first_consumed_wave'],2)
        self.assertEqual(result['first_joint_wave'],3)
        self.assertEqual(result['status'],'MATCHED_INPUTS')
        self.assertEqual(len(result['comparison']),6)
        self.assertFalse(result['per_request_attribution'])
        self.result['waves'][3]['joint_by_owner']=[1,0,0,0]
        with self.assertRaisesRegex(ValueError,'JOINT_OWNER'):
            paired_routes.shared_result(self.doc,'c',self.result)

    def test_controls_and_raw_ids(self):
        item=self.doc('c-shared-restored-3')[0]
        item['response']['id']=self.doc('c-wave-3')[1]['response']['id']
        with self.assertRaisesRegex(ValueError,'ROUTE_COMPLETION'):
            paired_routes.check_requests(self.doc,'c',name=self.name)
        item['input_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'SHARED_CONTROL_MISMATCH'):
            paired_routes.shared_result(self.doc,'c',self.result)

    def test_no_joint_slot(self):
        self.result['first_joint_wave']=None
        for wave in self.result['waves']:
            wave.update(joint_slots=0,joint_by_owner=[0]*4)
        result=paired_routes.shared_result(self.doc,'c',self.result)
        self.assertIsNone(result['comparison'])
        self.assertEqual(result['status'],'NO_JOINT_CHANGE')
