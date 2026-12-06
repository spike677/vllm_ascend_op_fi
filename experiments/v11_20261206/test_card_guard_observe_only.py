import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from card_guard_observe_only import isolate


class CardGuardTests(unittest.TestCase):
    def check(self, holders, own=False, error=False):
        commands=[]
        cid='a'*64
        def run(command, **kwargs):
            commands.append(command)
            if command[1]=='ps':
                return subprocess.CompletedProcess(command, 0, cid+'\n' if own else '', '')
            self.assertEqual(command, ['docker','inspect',cid])
            return subprocess.CompletedProcess(command,0,json.dumps([dict(Id=cid,Name='/dcat-test')]),'')
        with tempfile.TemporaryDirectory() as temp:
            if error:
                with self.assertRaisesRegex(RuntimeError,'FOREIGN_CARD_HOLDER_PRESERVED'):
                    isolate(Path(temp),'dcat-test',run=run,scan=lambda:holders)
            else:
                isolate(Path(temp),'dcat-test',run=run,scan=lambda:holders)
            receipt=json.loads((Path(temp)/'isolation.jsonl').read_text().splitlines()[-1])
            self.assertEqual(receipt['stopped_containers'],[])
        self.assertTrue(all(c[1] in ('ps','inspect') for c in commands))

    def test_idle_cards(self):self.check([])
    def test_own_workers(self):self.check([dict(pid=12,cards=[2,5],cgroup='docker/'+('a'*64))],own=True)
    def test_gyl_worker_blocks_start(self):self.check([dict(pid=22,cards=[5],cgroup='gyl_test')],error=True)
    def test_atk_worker_is_preserved(self):self.check([dict(pid=33,cards=[2],cgroup='atk')],error=True)
    def test_intrusion_stops_only_caller_progress(self):
        self.check([dict(pid=12,cards=[2],cgroup='docker/'+('a'*64)),dict(pid=99,cards=[5],cgroup='other')],own=True,error=True)


if __name__=='__main__':unittest.main()
