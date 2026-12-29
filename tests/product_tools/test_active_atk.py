"""No Docker invocation. Replay card, runtime and process ownership from fixture data."""
from copy import deepcopy
import unittest

from tools.service_validation.check_atk18 import active_owners


class ActiveOwnerTest(unittest.TestCase):
    smi = '| 5   0 | 712 | atk   | 130 | NA |\n'
    processes = ('PID PPID COMMAND\n700 1 init\n701 700 timeout\n708 701 bash\n'
                 '710 708 atk\n712 710 atk\n713 710 sqlite_web\n')
    item = dict(Id='test', Name='/ptq_job', State=dict(Running=True),
                HostConfig=dict(Privileged=False, AutoRemove=False,
                                Devices=[dict(PathOnHost='/dev/davinci5')]))

    def test_live_process_and_device_agree(self):
        self.assertEqual(active_owners(self.item,self.processes,self.smi),
                         dict(name='ptq_job',id='test',pids=[712],cards=[5]))

    def test_unowned(self):
        for table in ('',self.smi.replace('712','888'),self.smi.replace(' 5 ',' 2 '),
                      self.smi+self.smi.replace(' 5 ',' 6 '),self.smi.replace('atk','python')):
            with self.subTest(table=table):
                self.assertIsNone(active_owners(self.item,self.processes,table))

    def test_mixed(self):
        for table in (self.processes+'716 710 vllm\n',self.processes+'721 710 python3\n',
                      self.processes.replace('713 710','713 708'),self.processes.replace('712 710 atk','712 710 sh')):
            with self.subTest(table=table):
                self.assertIsNone(active_owners(self.item,table,self.smi))

    def test_container_lifecycle(self):
        for prop in (dict(Privileged=True),dict(AutoRemove=True),dict(Devices=[]),
                     dict(Devices=[dict(PathOnHost='/dev/davinci5'),dict(PathOnHost='/dev/davinci1')])):
            item = deepcopy(self.item)
            item['HostConfig'].update(prop)
            self.assertIsNone(active_owners(item,self.processes,self.smi))
        for prop in (dict(Name='/unrelated'),dict(State=dict(Running=False))):
            self.assertIsNone(active_owners(dict(self.item,**prop),self.processes,self.smi))
