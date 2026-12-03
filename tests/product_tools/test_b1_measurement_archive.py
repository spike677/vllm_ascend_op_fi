import hashlib,json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from b1_measurement_archive import ArchivedMeasurement

class MeasurementArchive(unittest.TestCase):
    def test_numeric_objects_unchanged_and_original_exact(self):
        value=dict(record=dict(workers=[1,2],number=1.234),summary=dict(delta_nll_mean=.123),control_evidence=dict(data='x'*1000000))
        class Session:
            def command(self,*args,**kwargs):return value
        with TemporaryDirectory() as temp:
            result=ArchivedMeasurement(Session(),temp).command('report','example',principal={'uid':0})
            self.assertIs(result['record'],value['record']);self.assertIs(result['summary'],value['summary'])
            ref=result['control_evidence'];raw=(Path(temp)/ref['path']).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),ref['sha256'])
            self.assertEqual(json.loads(raw),value['control_evidence'])
            self.assertLess(len(json.dumps(result)),1000)
