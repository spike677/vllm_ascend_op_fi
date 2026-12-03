import json,sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/overnight_20261203'))
from review_range import segmented_lines,review
class RangeEvidence(unittest.TestCase):
    def test_json_and_utf8_can_cross_segment_boundaries(self):
        expected=[dict(text='长请求',rank=0),dict(rank=1,readers=256)]
        raw=b''.join(json.dumps(r,ensure_ascii=False).encode()+b'\n' for r in expected)
        self.assertEqual([json.loads(x) for x in segmented_lines(raw[i:i+3] for i in range(0,len(raw),3))],expected)
    def test_missing_final_delimiter_is_not_accepted(self):
        with self.assertRaisesRegex(ValueError,'TRUNCATED'):list(segmented_lines([b'{"ok":true}']))
    def test_engine_failure_keeps_unknown_counts_instead_of_crashing_or_filling_zero(self):
        data=dict(mechanism='3.act_fn_output_mantissa3_round',scenario=dict(name='long_prompt'),
            status='REQUEST_ERROR_OBSERVED',ended_at=1,stop_service=True,recovery_error='ENGINE_DEAD',
            enable=dict(exit_code=0),query=dict(result=dict(counts=dict(complete=False),ranks=[
                dict(rank=0,counters=None),dict(rank=1,counters=None)])))
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'result.json';path.write_text(json.dumps(data))
            result=review(path)
        self.assertEqual(result['review'],'ISSUES_RECORDED')
        self.assertIn('COUNTERS_UNKNOWN_RANK:0',result['issues'])
        self.assertIn('COUNTERS_UNKNOWN_RANK:1',result['issues'])
        self.assertIsNone(result['rank_counts'][0]['counters'])
if __name__=='__main__':unittest.main()
