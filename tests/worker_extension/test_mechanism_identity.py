import copy
import json
import tempfile
import unittest
from pathlib import Path
from dcatpfi_tools.mechanism_identity import build, binding_identity, verify_reuse, record_projection


class MechanismIdentityTest(unittest.TestCase):
    def fixture(self, root):
        for name in ('core.py', 'a.py', 'b.py'):
            (root/name).write_text('value = 1\n', encoding='utf-8')
        (root/'catalog.py').write_text('def factory():\n values = {"a": make_a, "b": make_b}\n return values\n', encoding='utf-8')
        return dict(schema='dcat.closure.policy.v1', shared_files=['core.py'], mechanisms={
            m: dict(private_files=[m+'.py'], catalogs=[dict(path='catalog.py', record_key=m,
                selector=dict(kind='python_literal_dict', scope=['factory'], name='values'))]) for m in ('a', 'b')})

    def test_private_change_only_invalidates_its_closure_shared_change_invalidates_all(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);policy=self.fixture(root)
            before={m:build(root,m,policy) for m in ('a','b')}
            (root/'a.py').write_text('value = 2\n')
            self.assertNotEqual(build(root,'a',policy),before['a'])
            self.assertEqual(build(root,'b',policy),before['b'])
            (root/'core.py').write_text('value = 3\n')
            for m in ('a','b'):self.assertNotEqual(build(root,m,policy),before[m])

    def test_catalog_record_is_specific_but_common_logic_shared(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);policy=self.fixture(root)
            before={m:build(root,m,policy) for m in ('a','b')}
            p=root/'catalog.py';p.write_text(p.read_text().replace('make_b','new_b'))
            self.assertEqual(build(root,'a',policy),before['a'])
            self.assertNotEqual(build(root,'b',policy),before['b'])
            p.write_text(p.read_text().replace('return values','return dict(values)'))
            self.assertNotEqual(build(root,'a',policy),before['a'])

    def test_release_can_change_without_compatible_evidence_becoming_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);policy=self.fixture(root)
            args=dict(facts={'tp':2,'hardware':'fixture'},mode='product',variant='fixed',parameter_range={'max_tokens':4})
            old=binding_identity(build(root,'a',policy),release_sha256='1'*64,**args)
            new=binding_identity(build(root,'a',policy),release_sha256='2'*64,**args)
            self.assertTrue(verify_reuse(old,new))
            (root/'a.py').write_text('changed\n')
            changed=binding_identity(build(root,'a',policy),release_sha256='2'*64,**args)
            with self.assertRaisesRegex(ValueError,'mechanism_closure'):verify_reuse(old,changed)
            bad=copy.deepcopy(new);bad['deployment_facts_sha256']='0'*64
            with self.assertRaises(ValueError):verify_reuse(old,bad)

    def test_ambiguous_missing_or_computed_records_rejected(self):
        selector=dict(kind='python_literal_dict',scope=[],name='values')
        for raw in (b'values={"a":1,"a":2}',b'values={dynamic:1}',b'values={"b":1}',b'values={"a":1}\nvalues={"a":2}'):
            with self.subTest(raw=raw),self.assertRaises(ValueError):record_projection(raw,selector,'a')
        common,record=record_projection(b'values={"a": "\xe4\xb8\xad", "b":2}\nlogic=1',selector,'a')
        other_common,other_record=record_projection(b'values={"a": "\xe4\xb8\xad", "b":3}\nlogic=1',selector,'a')
        self.assertEqual((common,record),(other_common,other_record))

    def test_missing_or_escaping_member_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);policy=self.fixture(root)
            for name in ('missing.py','../outside.py','/absolute.py','C:/absolute.py'):
                bad=copy.deepcopy(policy);bad['shared_files']=[name]
                with self.subTest(name=name),self.assertRaises(ValueError):build(root,'a',bad)
            bad=copy.deepcopy(policy);bad['shared_files'].append('a.py')
            with self.assertRaisesRegex(ValueError,'DUPLICATE'):build(root,'a',bad)

    def test_json_record_other_entries_do_not_leak_into_selected_identity(self):
        selector=dict(kind='json_map',path=['mechanisms'])
        a={'schema':1,'mechanisms':{'a':{'variant':1},'b':{'variant':1}}}
        before=record_projection(json.dumps(a).encode(),selector,'a')
        a['mechanisms']['b']['variant']=2
        self.assertEqual(record_projection(json.dumps(a).encode(),selector,'a'),before)
        a['schema']=2
        self.assertNotEqual(record_projection(json.dumps(a).encode(),selector,'a')[0],before[0])


if __name__=='__main__':unittest.main()
