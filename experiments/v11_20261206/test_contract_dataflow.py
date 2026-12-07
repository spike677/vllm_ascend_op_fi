import copy
import unittest
import torch
from fault_injection.b3.contract_dataflow import DataflowIndex, SchemaRule
from fault_injection.b3.environment import fingerprint

CLONE=str(torch.ops.aten.clone.default._schema)
RELU=str(torch.ops.aten.relu.default._schema)
EMPTY=str(torch.ops.aten.empty_like.default._schema)
RULES=[SchemaRule(CLONE,'copy',('self',)),SchemaRule(RELU,'numeric',('self',)),SchemaRule(EMPTY,'metadata',('self',))]
def tensor(storage):return dict(storage_id=storage,shape=[2,4],stride=[4,1],offset=0,dtype='torch.float32',device='cpu',version=0)
def op(schema,source,target):
    s=torch._C.parse_schema(schema)
    return dict(kind='operator',frame=1,schema=schema,name=s.name,namespace=s.name.split('::')[0],
                overload=s.overload_name,call_id=12,inputs={'self':[tensor(source)]},outputs=[tensor(target)])
def pages(events):
    rows=[dict(kind='frame_begin',frame=1,request_ids=['request1']),
          dict(kind='module_output',frame=1,site='actual.module',outputs=[tensor('original')]),
          *events,dict(kind='frame_end',frame=1)]
    for i,row in enumerate(rows):row['sequence']=i
    p=dict(capture_id='capture',rank=0,cursor=0,next_cursor=len(rows),total_events=len(rows),
           complete=True,truncated=False,errors=[],active_frames=0,events=rows)
    p['sha256']=fingerprint(p)
    return [p]

class DataflowTests(unittest.TestCase):
    def test_real_numeric_consumer_after_copy_and_metadata(self):
        p=pages([op(EMPTY,'original','empty'),op(CLONE,'original','copied'),op(RELU,'copied','read')])
        result=DataflowIndex(p,RULES).consumers(1)
        self.assertEqual(result['status'],'OBSERVED')
        self.assertEqual(len(result['consumers'][0]['copy_alias_chain']),1)
        self.assertFalse(result['injection_allowed'])

    def test_copy_or_metadata_alone_is_not_consumption(self):
        for schema in (CLONE,EMPTY):
            self.assertEqual(DataflowIndex(pages([op(schema,'original','out')]),RULES).consumers(1)['status'],'UNKNOWN')

    def test_other_namespace_overload_or_shape_is_not_a_valid_join(self):
        wrong=op('unreviewed::relu(Tensor self) -> Tensor','original','out')
        result=DataflowIndex(pages([wrong]),RULES).consumers(1)
        self.assertEqual(result['blockers'][0]['reason'],'FULL_SCHEMA_NOT_REVIEWED')
        wrong=op(RELU,'original','out');wrong['inputs']['self'][0]['shape']=[4,2]
        self.assertEqual(DataflowIndex(pages([wrong]),RULES).consumers(1)['status'],'UNKNOWN')
        wrong=op(RELU,'original','out');wrong['overload']='other'
        with self.assertRaisesRegex(ValueError,'SCHEMA_IDENTITY'):
            DataflowIndex(pages([wrong]),RULES).consumers(1)

    def test_different_storage_and_different_frame_are_not_joined(self):
        self.assertEqual(DataflowIndex(pages([op(RELU,'another','out')]),RULES).consumers(1)['status'],'UNKNOWN')
        wrong=op(RELU,'original','out');wrong['frame']=2
        with self.assertRaisesRegex(ValueError,'OUTSIDE_FRAME'):
            DataflowIndex(pages([wrong]),RULES)

    def test_inplace_unknown_alias_incomplete_and_tampered_capture_refuse(self):
        with self.assertRaisesRegex(ValueError,'MUTATING'):
            SchemaRule(str(torch.ops.aten.relu_.default._schema),'numeric',('self',))
        p=pages([op(RELU,'original','out')]);p[0]['events'][1]['site']='tampered'
        with self.assertRaisesRegex(ValueError,'PAGE_SHA'):DataflowIndex(p,RULES)
        p=pages([]);p[0]['total_events']+=1;p[0]['sha256']=fingerprint({k:v for k,v in p[0].items() if k!='sha256'})
        with self.assertRaisesRegex(ValueError,'MISSING_PAGE'):DataflowIndex(p,RULES)

if __name__=='__main__':unittest.main()
