import unittest
import tempfile
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from p3_instance_recovery import rebuild_after_trial

class RecoveryDirectoryTest(unittest.TestCase):
    def test_first_event_is_preserved_before_restart_creates_any_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'validation.json').write_text(json.dumps({'recipes':{'case':'text'},'profiles':{'text':{}}}))
            def save(name,value): (root/name).write_text(json.dumps(value))
            async def recover(actions,members,boots,record,policy='state_reset_only'):
                self.assertEqual(policy,'rebuild_once')
                await record({'stage':'cleanup','members':list(members)})
                return {'recovered':False,'mode':'UNRECOVERED'}
            with patch('dcatpfi_tools.b3_recovery_ladder.recover',new=recover):
                result=rebuild_after_trial(NS(ROOT=tmp,save=save),None,
                    {'inject':{'verification':{'calibration':{}}}},'case',
                    {'results':[{'rank':2,'value':{'boot_id':'boot2'}}]},None)
            self.assertFalse(result['recovered'])
            self.assertEqual(json.loads((root/'p3-role-trials/case-recovery/events.json').read_text())[0]['members'],[2])
            self.assertEqual(json.loads((root/'p3-role-trials/case-recovery/result.json').read_text()),result)

if __name__=='__main__': unittest.main()
