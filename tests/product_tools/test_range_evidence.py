import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/overnight_20261203'))
from review_range import segmented_lines
class RangeEvidence(unittest.TestCase):
    def test_json_and_utf8_can_cross_segment_boundaries(self):
        expected=[dict(text='长请求',rank=0),dict(rank=1,readers=256)]
        raw=b''.join(json.dumps(r,ensure_ascii=False).encode()+b'\n' for r in expected)
        self.assertEqual([json.loads(x) for x in segmented_lines(raw[i:i+3] for i in range(0,len(raw),3))],expected)
    def test_missing_final_delimiter_is_not_accepted(self):
        with self.assertRaisesRegex(ValueError,'TRUNCATED'):list(segmented_lines([b'{"ok":true}']))
if __name__=='__main__':unittest.main()
