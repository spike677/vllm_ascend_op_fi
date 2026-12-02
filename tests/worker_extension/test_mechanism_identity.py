import copy
import json
import tempfile
import unittest
from pathlib import Path
from dcatpfi_tools.mechanism_identity import build, build_from_reader, InstalledSources, binding_identity, verify_reuse, record_projection


class MechanismIdentityTest(unittest.TestCase):
    def test_installed_path_relocation_preserves_identity_and_detects_native_drift(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);roots={}
            for i,prefix in enumerate(InstalledSources.PREFIXES):
                folder=root/str(i);folder.mkdir();roots[prefix]=folder
                (folder/'core.py').write_bytes(b'value=1\n')
            lib=root/'lib.so';lib.write_bytes(b'\x7fELFfixture')
            reader=InstalledSources(roots,{'native/lib.so':lib})
            files=[p+'core.py' for p in InstalledSources.PREFIXES]+['native/lib.so']
            policy=dict(schema='dcat.closure.policy.v1',shared_files=files,
                mechanisms={'a':dict(private_files=[],catalogs=[])})
            first=build_from_reader('a',policy,reader)
            snapshot={p:reader(p) for p in files}
            self.assertEqual(first,build_from_reader('a',policy,snapshot.__getitem__))
            lib.write_bytes(b'\x7fELFchanged')
            self.assertNotEqual(first['mechanism_closure_sha256'],build_from_reader('a',policy,reader)['mechanism_closure_sha256'])
            with self.assertRaisesRegex(ValueError,'UNMAPPED'):
                reader('experiments/hidden.py')
            with self.assertRaises(ValueError):reader('src/demoncat/../../outside.py')
            lib.write_bytes(b'not ELF')
            with self.assertRaisesRegex(ValueError,'ELF_REQUIRED'):reader('native/lib.so')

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

    def test_json_record_list_projects_one_mechanism_and_rejects_duplicates(self):
        selector=dict(kind='json_records',path=['mechanisms'],key_field='mechanism')
        a={'schema':1,'mechanisms':[{'mechanism':'a','variant':1},{'mechanism':'b','variant':1}]}
        before=record_projection(json.dumps(a).encode(),selector,'a')
        a['mechanisms'][1]['variant']=2
        self.assertEqual(record_projection(json.dumps(a).encode(),selector,'a'),before)
        a['mechanisms'][0]['variant']=3
        self.assertNotEqual(record_projection(json.dumps(a).encode(),selector,'a')[1],before[1])
        a['mechanisms'].append(a['mechanisms'][0])
        with self.assertRaisesRegex(ValueError,'KEY_INVALID'):
            record_projection(json.dumps(a).encode(),selector,'a')

    def test_python_names_and_constructor_records_keep_common_semantics(self):
        names=dict(kind='python_string_sequence',name='NAMES',allow_absent=True)
        a=record_projection(b'NAMES=frozenset(("a","b"))',names,'a')
        self.assertEqual(a,record_projection(b'NAMES=frozenset(("a","c"))',names,'a'))
        self.assertNotEqual(a[0],record_projection(b'NAMES=("a","b")',names,'a')[0])
        missing=record_projection(b'NAMES=("b",)',names,'a')
        self.assertNotEqual(missing[1],record_projection(b'NAMES=("a","b")',names,'a')[1])
        records=dict(kind='python_call_sequence',name='VALUES',record_type='Capability')
        a=record_projection(b'VALUES=(Capability("a",1),Capability("b",2))',records,'a')
        self.assertEqual(a,record_projection(b'VALUES=(Capability("a",1),Capability("b",3))',records,'a'))
        with self.assertRaisesRegex(ValueError,'CONSTRUCTOR'):
            record_projection(b'VALUES=(other("a",1),)',records,'a')
        with self.assertRaisesRegex(ValueError,'SYNTAX'):
            record_projection(b'NAMES=load_names()',names,'a')

    def test_alias_projection_includes_every_alias_for_this_mechanism(self):
        selector=dict(kind='python_literal_dict',name='ALIASES',match='value',allow_absent=True)
        initial=record_projection(b'ALIASES={"old_a":"a","old_b":"b"}',selector,'a')
        unrelated=record_projection(b'ALIASES={"old_a":"a","new_b":"b"}',selector,'a')
        self.assertEqual(initial,unrelated)
        extra=record_projection(b'ALIASES={"old_a":"a","new_a":"a","old_b":"b"}',selector,'a')
        self.assertEqual(initial[0],extra[0])
        self.assertNotEqual(initial[1],extra[1])
        with self.assertRaisesRegex(ValueError,'EXECUTABLE_EXPRESSION'):
            record_projection(b'ALIASES={"old_a":computed()}',selector,'a')

    def test_two_catalog_maps_project_together_without_hiding_executable_code(self):
        raw=b'def one():\n values={"a": factory_a,"b": factory_b}\n return values\ndef two():\n values={"c": factory_c}\n return values\n'
        selector=dict(kind='python_literal_dict',scope=['one'],name='values',
                      other_literal_dicts=[dict(scope=['two'],name='values')])
        before=record_projection(raw,selector,'a')
        self.assertEqual(before,record_projection(raw.replace(b'factory_c',b'new_factory_c'),selector,'a'))
        with self.assertRaisesRegex(ValueError,'UNREVIEWED'):
            record_projection(raw.replace(b'factory_c',b'factory_c()'),selector,'a')
        with self.assertRaisesRegex(ValueError,'DUPLICATE_KEY'):
            record_projection(raw.replace(b'"c": factory_c',b'"c": factory_c,"c": factory_other'),selector,'a')
        after=record_projection(raw.replace(b'return values',b'return dict(values)'),selector,'a')
        self.assertNotEqual(before[0],after[0])


if __name__=='__main__':unittest.main()
