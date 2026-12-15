"""A route count or one successful variant must not fill a missing receipt."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import impact22 as ledger
import dispatch22 as dispatch


class WorkReview(TestCase):
    def test_ledger(self):
        self.assertEqual(len(ledger.decisions()),41)
        lines=ledger.INDEX.read_text(encoding='utf8').splitlines()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'tmp.tsv'
            for data in (lines[:-1], lines[:-1]+lines[1:2]):
                path.write_text('\n'.join(data), encoding='utf8')
                with patch.object(ledger,'INDEX',path), self.assertRaisesRegex(ValueError,'DECISION_ROWS'):
                    ledger.decisions()

    def test_both_entries_and_consumer(self):
        source=dict(source='actual',field_confirmed=False)
        obs=[dict(route=name,consumer='QMM',accepted=True,recovered=True,audit=True)
             for name in ('dcat','cfe')]
        item=dict(public='test',calculation_reuse=True,routes=['dcat','cfe'],observations=obs)
        row=dict(row=2,review21=source,qualification_granted=False,admission21=[item])
        def run():
            return ledger.reviewed_operational(row,ledger.decisions()[1],'q4')
        self.assertFalse(run()['qualification_granted'])
        for key in ('consumer','accepted','recovered','audit','route'):
            with self.subTest(key=key), patch.dict(obs[0],{key:'cfe' if key=='route' else False}):
                with self.assertRaises(ValueError):
                    run()
        with patch.dict(item,observations=obs[:1]), self.assertRaisesRegex(ValueError,'ROUTE_MISMATCH'):
            run()
        row['admission21'].append(item)
        with self.assertRaisesRegex(ValueError,'DUPLICATE_VARIANT'):
            run()

    def test_source_binding(self):
        doc=dispatch.checked()
        self.assertFalse(doc['a3_executed'])
        self.assertFalse(doc['qualification_granted'])
        images=ledger.read(dispatch.INDEX)['images']
        with self.assertRaisesRegex(ValueError,'TP8_SCOPE'):
            dispatch.preflight('q3',images['q2'])
        result=dispatch.changes({'one':'a','common':'y','diff':'k'}, {'common':'y','diff':'m','two':'b'})
        self.assertEqual(result,dict(a2=3,a3=3,same=1,a2_only=['one'],a3_only=['two'],changed={'diff':['k','m']}))
