import copy
import io
import json
import pathlib
import tarfile
import tempfile
import unittest
import importlib.util

# Load the offline tool itself by path. Do not add the source checkout to
# sys.path: no-device tests must keep all product imports in site-packages.
_path=pathlib.Path(__file__).resolve().parents[2]/'tools/assess_contract_survey.py'
_spec=importlib.util.spec_from_file_location('offline_contract_assessor_test_tool',_path)
_tool=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_tool)
assess,checked_root,sha,unpack=(_tool.assess,_tool.checked_root,_tool.sha,_tool.unpack)
from fault_injection.b3.entry_contract_catalog import REGISTRY
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.contract_dataflow import DataflowIndex
from test_contract_dataflow import pages, op, RELU, RULES


def sample():
    packet=pages([op(RELU,'original','read')])
    packet[0]['events'][0]['scheduler_notices']=[{'request1':2}]
    packet[0]['sha256']=fingerprint({k:v for k,v in packet[0].items() if k!='sha256'})
    index=DataflowIndex(packet,RULES)
    names={r['public_name'] for r in REGISTRY['recipes'].values()}
    ranks=[dict(rank=r,model_capabilities=dict(actual_forward_observed=False,
              modules=[dict(path='actual.module',type='model.Layer')]),
              deployment=dict(public_names={n:dict(state='unknown',reason='not bound') for n in names})) for r in (0,1)]
    for row in ranks:row['sha256']=fingerprint(row)
    return dict(indices={0:index,1:copy.deepcopy(index)},survey=dict(members=[0,1],ranks=ranks),manifests={}),packet


class OfflineAssessorTests(unittest.TestCase):
    def test_same_observation_never_grants_binding_and_type_change_is_difference(self):
        data,_=sample();roles={'swiglu':['actual.module']}
        result=assess(data,data,roles)
        self.assertEqual(result['contracts']['C01']['observation'],'一致')
        self.assertEqual(result['contracts']['C02']['observation'],'一致')
        self.assertFalse(result['injection_allowed'])
        self.assertTrue(all(not x['allowed'] for x in result['public_names'].values()))
        changed=copy.deepcopy(data)
        changed['survey']['ranks'][1]['model_capabilities']['modules'][0]['type']='proxy.Other'
        result=assess(data,changed,roles)
        self.assertEqual(result['contracts']['C01']['observation'],'有差异')
        self.assertFalse(any(x['assessment']=='可进入现场绑定验证' for x in result['public_names'].values()))

    def test_missing_target_and_unknown_numeric_consumer_are_not_consistent(self):
        data,_=sample()
        result=assess(data,data,{'swiglu':['actual.module','not.executed']})
        self.assertEqual(result['contracts']['C02']['observation'],'有差异')
        changed=copy.deepcopy(data)
        changed['indices'][1].rules={}
        result=assess(data,changed,{'swiglu':['actual.module']})
        self.assertEqual(result['contracts']['C02']['observation'],'有差异')

    def test_raw_sha_missing_rank_and_unsealed_page_are_rejected(self):
        data,packet=sample()
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp)
            def write(name,value):(root/name).write_text(json.dumps(value),encoding='utf8')
            def seal():write('SHA256SUMS.json',{p.name:sha(p) for p in root.iterdir() if p.name!='SHA256SUMS.json'})
            second=copy.deepcopy(packet[0]);second['rank']=1
            second['sha256']=fingerprint({k:v for k,v in second.items() if k!='sha256'})
            write('capture-page-000000.json',dict(ranks=[packet[0],second]))
            write('survey.json',data['survey']);seal()
            self.assertEqual(set(checked_root(root)['indices']),{0,1})
            write('capture-page-000000.json',dict(ranks=[packet[0]]))
            with self.assertRaisesRegex(ValueError,'RAW_SHA'):checked_root(root)
            seal()
            with self.assertRaisesRegex(ValueError,'RANK_SET'):checked_root(root)
            write('capture-page-000001.json',dict(ranks=[second]))
            with self.assertRaisesRegex(ValueError,'UNSEALED_CAPTURE'):checked_root(root)

    def test_archive_digest_and_traversal_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);archive=root/'bad.tar.gz'
            with tarfile.open(archive,'w:gz') as f:
                item=tarfile.TarInfo('../escape');item.size=1;f.addfile(item,io.BytesIO(b'x'))
            with self.assertRaisesRegex(ValueError,'ARCHIVE_SHA'):unpack(archive,'0'*64,root/'out')
            with self.assertRaisesRegex(ValueError,'PATH_OR_TYPE'):unpack(archive,sha(archive),root/'out')


if __name__=='__main__':unittest.main()
