import json
from pathlib import Path
import tempfile
import unittest
from continue_r7_sequence import PLAN,resume_state


class QueueResume(unittest.TestCase):
    def test_batch_report_uses_actual_probe_filename(self):
        self.assertEqual(next(r[2] for r in PLAN if r[0]=='batch'),'product_http_batch.json')

    def test_resume_preserves_completed_windows_and_failed_review_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);review=root/'review.json'
            review.write_text(json.dumps(dict(status='R7_WINDOW_FINAL_CHAINS_VERIFIED',items=[{}])))
            rows=[dict(name='text36',status='VERIFIED',review=str(review),count=1),
                  dict(name='batch',status='REVIEWING',root='/original/batch')]
            state=root/'state.json';state.write_text(json.dumps(dict(status='STOPPED_REVIEW_REQUIRED',windows=rows,error='old filename')))
            result=resume_state(state)
            self.assertEqual(result['windows'],rows)
            self.assertEqual(result['resume_history'][0]['previous_error'],'old filename')
            self.assertEqual(json.loads(state.read_text())['status'],'STOPPED_REVIEW_REQUIRED')
            state.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError,'STOPPED'):resume_state(state)
