import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from prepare_composition_predictions_v3 import reviews_for
from prepare_composition_predictions_v3 import require_coverage


class CoverageTests(unittest.TestCase):
    def test_glm_prefix_does_not_import_glm51_reviews(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('glm-head','glm51-head','v2lite-head'):
                (root/(name+'-semantic-review-v3.json')).write_text(json.dumps({'results':[], 'name':name}))
            with patch('prepare_composition_predictions_v3.REV',root):
                self.assertEqual([data['name'] for _,data in reviews_for('glm')],['glm-head'])

    def test_missing_or_duplicate_rows_are_not_closed_predictions(self):
        with self.assertRaisesRegex(ValueError,'VARIANT_COVERAGE'):
            require_coverage([dict(internal_name='a',state='EXPECTED_CLOSED')],{'a','b'})
        with self.assertRaisesRegex(ValueError,'DUPLICATE'):
            require_coverage([dict(internal_name='a',state='EXPECTED_OPEN')]*2,{'a'})

    def test_fifteen_percent_boundary(self):
        rows=[dict(internal_name=str(i),state='DYNAMIC_BRANCH' if i<3 else 'EXPECTED_OPEN') for i in range(20)]
        self.assertEqual(require_coverage(rows,{str(i) for i in range(20)})['DYNAMIC_BRANCH'],3)
        rows[3]['state']='DYNAMIC_BRANCH'
        with self.assertRaisesRegex(ValueError,'DYNAMIC_THRESHOLD'):
            require_coverage(rows,{str(i) for i in range(20)})


if __name__=='__main__':unittest.main()
