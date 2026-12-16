"""The host waits before the unchanged mandatory NPU, Docker and open-device preflight."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import card_scan
import service_window20 as host


def inventory(card):
    return [({'Id':'other','HostConfig':{'Devices':[{'PathOnHost':'/dev/davinci'+str(card)}]}},{21})],[]


class Ready(unittest.TestCase):
    def setUp(self):
        self.now=0
        self.state={}

    def wait(self, result):
        def advance(t):
            self.now+=t
        with patch.object(card_scan,'inventory',side_effect=result),patch.object(card_scan,'alert') as alert:
            self.alert=alert
            host.wait_for_cards('.',self.state,budget=5,clock=lambda:self.now,sleep=advance)

    def test_new_mapping_and_release(self):
        self.wait([inventory(2),inventory(5),inventory(3)])
        self.assertEqual(self.state['mapping_wait'],dict(scans=3,seconds=4))
        self.alert.assert_not_called()

    def test_occupied_stops_before_launch(self):
        with self.assertRaisesRegex(RuntimeError,'MAPPING_WAIT_TIMEOUT'):
            self.wait([inventory(2)]*3)
        self.alert.assert_called_once()
        self.assertEqual(self.now,5)

    def test_scan_error_not_idle(self):
        with self.assertRaisesRegex(RuntimeError,'LIVE_TOP_FAILED'):
            self.wait([RuntimeError('LIVE_TOP_FAILED'),([],[])])
        self.alert.assert_called_once()
        self.assertEqual(self.state['mapping_wait']['scans'],1)

    def test_files_changed_while_waiting(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            p=root/'config.json'
            p.write_bytes(b'{}')
            old=host.model_files(root)
            self.assertEqual(old,host.model_files(root))
            p.write_bytes(b'{"size":2}')
            self.assertNotEqual(old,host.model_files(root))
