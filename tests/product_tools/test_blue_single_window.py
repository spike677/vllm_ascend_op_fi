"""Bounded blue serial guard. No device access."""
from pathlib import Path, PurePosixPath
import sys
import unittest
from unittest.mock import patch

from tools.service_validation import check_atk18
with patch.dict(sys.modules, {'check_atk18':check_atk18}):
    from tools.service_validation import blue_single_window as guard


class Guard(unittest.TestCase):
    def test_window_margin_and_directory(self):
        root = PurePosixPath('/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod205x')
        with patch.object(guard,'Path',PurePosixPath):
            with self.assertRaisesRegex(RuntimeError,'CLEANUP_MARGIN'):
                guard.ready(root,'0'*64,4000,101)
            with self.assertRaisesRegex(RuntimeError,'DIRECTORY'):
                guard.ready(root/'in','0'*64,4000,10)
            with self.assertRaisesRegex(RuntimeError,'CLEANUP_MARGIN'):
                guard.ready(root.with_name('dcat-blue-1215-service-qfx235m'),'0'*64,4000,101)

    def test_slot(self):
        root = Path('my-window')
        target = {'Name':'/my-window-device','HostConfig':{'Devices':[{'PathOnHost':'/dev/davinci5'}]},
                  'Config':{'Labels':{'owner':'demoncat','dcat.task':'my-window-device'}},
                  'Mounts':[{'Destination':'/evidence','Source':str(root/'device')}]}
        def inspect(items):
            guard.mapped(root,[(i,set()) for i in items],lambda item,pids:False)
        inspect([target])
        for foreign in (dict(target,Mounts=[]),dict(target,Name='/ATK'),dict(target,Config={'Labels':{}})):
            with self.assertRaisesRegex(RuntimeError,'CARD_CONFLICT'):
                inspect([target,foreign])

    def test_health(self):
        data='| 2 910B4 | OK |\n| 5 910B4 | OK |'
        guard.health(data)
        for invalid in (data.replace('OK','Alarm'),data.splitlines()[0],data.replace('5','2')):
            with self.assertRaisesRegex(RuntimeError,'HEALTH'):
                guard.health(invalid)
