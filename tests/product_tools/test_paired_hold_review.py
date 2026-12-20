"""Exercise the held reviewer using real product command files on synthetic workers."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from dcatpfi_tools import b3_public_names,service_paired_commands
from tools.service_validation import paired_hold_review as held,paired_resident as resident
import test_ep_resident as fixture
import test_paired_cold_io as cold_test
from test_ep_recheck import fresh,cold
from unittest.mock import patch
from dcatpfi_tools.service_replicas import capture_id


def wire(data):
    return json.dumps(data,sort_keys=True).encode()


class HeldArchive(unittest.TestCase):
    def exercise(self,registry,name):
        root=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        original=fixture.slots.startup
        async def private_boot(width):
            view=await original(width)
            view['frontend']['port']=19419
            view['operation']=capture_id(view['frontend'],'startup')
            return view
        self.enterContext(patch.object(fixture.slots,'startup',private_boot))
        calls=[]
        program='dcatpfi-registry' if registry else 'dcat'
        def capture(args,code,source):
            raw=source.read_bytes()
            (root/source.name).write_bytes(raw)
            calls.append(dict(file=source.name,sha256=sha256(raw).hexdigest(),
                              argv=[program,*args],exit=code))
        case=fixture.ResidentCases()
        try:
            case.setUp()
            prior=case.through_cli(registry,name,capture=capture)
            task=(b3_public_names.RESIDENT_CODES if name==resident.W4_CODE
                  else b3_public_names.RESIDENT_SCALES)
            public,_=b3_public_names.resident_entry(task)
            row,=service_paired_commands.records({public},resident_task=task)
        finally:
            case.doCleanups()
        self.assertEqual([c['exit'] for c in calls],[0,0,0,0,5])
        (root/'start-0').write_bytes(wire(prior['apis'][0]))
        (root/'permit-wire.json').write_bytes(prior['permit_bytes'])
        index=root/'transcript.json'
        transcript=dict(run=prior['run'],program=program,installed=prior['installed'],public=public,
                        task=task,calls=calls)
        index.write_bytes(wire(transcript))
        def run(**extra):
            return held.review(root,row=row,program=program,installed=prior['installed'],
                               run=prior['run'],expected=prior['expected'],**extra)
        proof=run()
        self.assertEqual(proof['sources'],{n:sha256((root/n).read_bytes()).hexdigest()
                                           for n in ('start-0','transcript.json','permit-wire.json')})
        self.assertTrue(proof['stop_proven'] and proof['same_query_verified'])
        self.assertFalse(proof['traffic_released'] or proof['counts_as_online_clean']
                         or proof['recovery_proven'] or proof['qualification_granted'])
        self.assertEqual(proof['reference'],resident.recovery_reference(prior,variant=name))
        other='dcat' if registry else 'dcatpfi-registry'
        for attr,wrong in (('program',other),('run',prior['run']+'-another'),
                           ('task',b3_public_names.RESIDENT_SCALES if name==resident.W4_CODE
                            else b3_public_names.RESIDENT_CODES)):
            with self.subTest(field=attr):
                index.write_bytes(wire(dict(transcript,**{attr:wrong})))
                with self.assertRaisesRegex(ValueError,'HELD_DECLARATION'):
                    run()
        index.write_bytes(wire(transcript))
        self.private_read(name,prior,proof,run)
        self.check_rejections(root,calls,index,transcript,run)

    def private_read(self,name,prior,proof,run):
        child=unittest.TestCase()
        try:
            session=fresh(child,name)
            anchor=proof['reference']
            report=cold(session,anchor)
            folder,images,_,_=cold_test.provision(child,name,session.view,report,anchor)
            cold_test.io.run(prior,variant=name,images=images)
            reread=run(replacement=folder/'replacement-checks')
            self.assertEqual(reread['replacement']['private_inference']['complete'],[3,4])
            self.assertEqual(reread['pending'],['old_service_exit','model_source_and_image',
                                               'cache_generation'])
            self.assertFalse(reread['recovery_proven'])
        finally:
            child.doCleanups()

    def check_rejections(self,root,calls,index,transcript,run):
        for i,change in ((2,dict(argv=calls[2]['argv'][:3])),(4,dict(exit=0)),
                         (3,dict(sha256=calls[1]['sha256'])),(3,dict(file=calls[1]['file']))):
            entries=list(calls)
            entries[i]=dict(calls[i],**change)
            index.write_bytes(wire(dict(transcript,calls=entries)))
            with self.assertRaisesRegex(ValueError,'HELD_COMMAND|HELD_DIGEST'):
                run()
        for i,key,value,error in ((3,'resident_reads',None,'HELD_SAME_QUERY_READS'),
                                  (4,'generation',2,'HELD_STOP'),(4,'stop_proven',False,'HELD_STOP'),
                                  (4,'traffic_released',True,'HELD_STOP')):
            path=root/calls[i]['file']
            original=path.read_bytes()
            raw=wire(dict(json.loads(original),**{key:value}))
            path.write_bytes(raw)
            entries=list(calls)
            entries[i]=dict(calls[i],sha256=sha256(raw).hexdigest())
            index.write_bytes(wire(dict(transcript,calls=entries)))
            with self.assertRaisesRegex(ValueError,error):
                run()
            path.write_bytes(original)

    def test_packed_dcat(self):
        self.exercise(False,resident.W4_CODE)

    def test_packed_registry_and_private_cold_read(self):
        self.exercise(True,resident.W4_CODE)

    def test_scale_dcat_and_private_cold_read(self):
        self.exercise(False,resident.SCALE_NAME)

    def test_scale_registry_and_private_cold_read(self):
        self.exercise(True,resident.SCALE_NAME)
