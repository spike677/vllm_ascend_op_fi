"""Historical wheel differences are evidence for review, never qualifications."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from tools.service_validation.receipt_impact import (
    compare, compare_trace, group_counts, load, receipt_rows, symbols, version_relation, wheels)


def digest(b):
    return hashlib.sha256(b).hexdigest()


MODULE = 'fault_injection/b3/fake.py'
SYMBOL = 'fault_injection.b3.fake.Example.apply'
BODY = b'class Example:\n    @staticmethod\n    def apply(x):\n        return x * 2\n'
POINT = b'[console_scripts]\ndcat = example:cli\n'


def payload(body, point=POINT):
    buf = BytesIO()
    with ZipFile(buf, 'w') as z:
        if body:
            z.writestr(MODULE, body)
        z.writestr('fault_injection/__init__.py', '')
        z.writestr('test.dist-info/entry_points.txt', point)
    return buf.getvalue()


class ReceiptDifferences(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.original = payload(BODY)
        self.archive = self.root / 'current.whl'
        self.archive.write_bytes(self.original)
        self.ref = {SYMBOL:dict(file=MODULE, first=2, last=4, sha256=digest(BODY.split(b'\n',1)[1]))}

    def compare(self, body, point=POINT):
        _, now = load(self.archive, digest(self.original))
        old = self.root / 'old.whl'
        data = payload(body, point)
        old.write_bytes(data)
        stream, files = load(old, digest(data))
        return compare(now,files,self.ref,symbols(stream,files,self.ref))

    def test_decorator_missing_ambiguous_and_context(self):
        for body, expected in (
                (BODY,'same_module'), (BODY + b'LIMIT=4\n','same_function_changed_module'),
                (BODY.replace(b'2',b'1'),'changed'),
                (BODY.replace(b'staticmethod',b'classmethod'),'changed'),
                (BODY*2,'unresolved'), (b'class Example: pass','unresolved'),
                (None,'file_absent')):
            with self.subTest(expected=expected):
                self.assertEqual(self.compare(body)['symbols'][SYMBOL]['status'],expected)
        self.assertIn('.dist-info/entry_points.txt',self.compare(BODY, b'')['files'])

    def test_unknown_version_not_promoted(self):
        desc = dict(internal='a',semantic_version='1.0')
        for prior,state in ((None,'not_recorded'),('0.9','changed'),('1.0','same_label')):
            self.assertEqual(version_relation({'version':prior},desc),state)
        self.assertEqual(version_relation({'version':'1.0','internal':'b'},desc),'renamed')
        self.assertEqual(version_relation({},None),'no_current_binding')
        self.assertEqual(version_relation(dict(version='1.0',primitive_id='repeat_counter'),
            dict(desc,primitive_id='exponential_noise')),'different_primitive')

    def test_do_not_guess_missing_original_or_load_changed_bytes(self):
        d = self.root / 'artifact-dev1'
        d.mkdir()
        with self.assertRaisesRegex(ValueError,'MISSING_WHEEL'):
            wheels([self.root],{digest(self.original)})
        (d/'build.json').write_text(json.dumps(dict(wheel='old.whl',sha256=digest(self.original))))
        (d/'old.whl').write_bytes(payload(BODY+b'a=3'))
        with self.assertRaisesRegex(ValueError,'WHEEL_DIGEST'):
            wheels([self.root],{digest(self.original)})
        with self.assertRaisesRegex(ValueError,'WHEEL_DIGEST'):
            load(self.archive,'0'*64)

    def test_grouped_summary_records_incomplete_scope_separately(self):
        counts=group_counts([dict(anchors={'k':a}) for a in (
            {}, {'f':'unresolved','g':'changed'}, {'f':'same_module','g':'changed'},
            {'f':'same_module'}, {'f':'same_function_changed_module'})], 'k')
        self.assertEqual(counts,dict(not_mapped=1,not_resolved=1,changed=1,
                                    same_functions_other_changes=1,same_modules=1))

    def test_link_only_the_scoped_reader_and_never_guess_a_missing_protocol(self):
        reader=dict(calculation=['f'],common_context=[],model_context=['gate'])
        desc=dict(row=11,public='gain',calculation=['f'],common_context=['unrelated'],
                  model_context=['query'],selection_context={'v41-batched-shared':reader})
        item=dict(source='s',protocol='v41-batched-shared',public='gain')
        rows=[dict(row=i,legacy_installed=[],selection_reviews=[item] if i==11 else [],dedicated=[])
              for i in range(1,42)]
        group=dict(rows=rows,summary=dict(evidence=dict(paired_records=1)))
        empty=dict(rows=[dict(r,selection_reviews=[]) for r in rows],
                   summary=dict(evidence=dict(paired_records=0)))
        doc=dict(files={'s':'e'},implementation=dict(by_model={'v41':[desc],'q4':[]}),
                 scope_by_model={'v41':group,'q4':empty})
        result,=list(receipt_rows(doc))
        self.assertEqual(result[-1]['model_context'],['gate'])
        self.assertEqual(result[-1]['common_context'],[])
        self.assertEqual(desc['model_context'],['query'])
        item['protocol']='v41-batched-routed'
        with self.assertRaisesRegex(ValueError,'SELECTION_CONTEXT'):
            list(receipt_rows(doc))

    def test_linked_sources_and_current_wheel_must_agree(self):
        d=self.root/'artifact-dev1'
        d.mkdir()
        data=payload(BODY+b'test=4')
        (d/'old.whl').write_bytes(data)
        (d/'build.json').write_text(json.dumps(dict(wheel='old.whl',sha256=digest(data))))
        src=self.root/'installed.json'
        src.write_bytes(b'{}')
        item=dict(source=src.name,archive='test',public='case',artifact=digest(data),
                  state_restored=True,version=None)
        rows=[dict(row=i,legacy_installed=[item] if i==1 else [],selection_reviews=[],dedicated=[])
              for i in range(1,42)]
        entry=dict(rows=rows,summary=dict(evidence=dict(paired_records=1)))
        desc=dict(row=1,public='case',internal='internal',semantic_version='1.1',
                  calculation=[SYMBOL],common_context=[],model_context=[])
        doc=dict(candidate_frozen=False,qualification_granted=False,files={src.name:digest(b'{}')},
                 implementation=dict(qualification_granted=False,wheel=digest(self.original),
                    modules={MODULE:digest(BODY)},functions=self.ref,by_model={'q4':[desc],'v41':[desc]}),
                 scope_by_model={'q4':entry,'v41':entry})
        trace=self.root/'trace.json'
        trace.write_text(json.dumps(doc))
        answer=compare_trace(trace,self.archive,[self.root])
        self.assertEqual(len(answer['pairs']),2)
        self.assertFalse(any(r['qualification_granted'] for r in answer['pairs']))
        self.assertEqual(answer['pairs'][0]['anchors']['calculation'][SYMBOL],
                         'same_function_changed_module')
        self.ref[SYMBOL]['first']=3
        trace.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError,'CURRENT_SYMBOL'):
            compare_trace(trace,self.archive,[self.root])
        rows.pop()
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):
            list(receipt_rows(doc))
        src.write_bytes(b'[]')
        with self.assertRaisesRegex(ValueError,'STALE_REFERENCE'):
            compare_trace(trace,self.archive,[self.root])
