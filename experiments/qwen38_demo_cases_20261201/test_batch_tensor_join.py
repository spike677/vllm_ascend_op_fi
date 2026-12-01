import hashlib,struct,unittest
from analyze_tensor_evidence import request_slices

class BatchTensorJoin(unittest.TestCase):
 def split(self,name,values,counts,rows):
  raw=struct.pack('<'+'f'*len(values),*values)
  meta=dict(tensor=name,shape=[rows,2],dtype='torch.float32',sha256=hashlib.sha256(raw).hexdigest())
  return request_slices(meta,raw,dict(ids=['b','a'],counts=counts),[dict(request_id='a'),dict(request_id='b')])
 def test_actual_ids_not_output_order(self):
  p=self.split('logits',[10,11,20,21],[3,2],2)
  self.assertEqual([x[0] for x in p],[1,0])
  self.assertEqual(struct.unpack('<2f',p[1][2]),(20,21))
 def test_full_prompt_rows(self):
  p=self.split('full_hidden',list(range(10)),[3,2],5)
  self.assertEqual([x[1]['shape'] for x in p],[[3,2],[2,2]])
  self.assertEqual(struct.unpack('<4f',p[1][2]),(6,7,8,9))
 def test_missing_request_rejected(self):
  with self.assertRaises(AssertionError):
   request_slices(dict(shape=[2,2],tensor='logits',dtype='torch.float32'),b'0'*16,dict(ids=['a','x'],counts=[1,1]),[dict(request_id='a'),dict(request_id='b')])
 def test_verified_internal_id_format(self):
  raw=struct.pack('<2f',2,1);meta=dict(shape=[2,1],tensor='logits',dtype='torch.float32',sha256=hashlib.sha256(raw).hexdigest())
  p=request_slices(meta,raw,dict(ids=['2-0123abcd','1-0123abcd'],counts=[1,1]),[dict(request_id='1'),dict(request_id='2')])
  self.assertEqual([x[0] for x in p],[1,0])
  with self.assertRaises(AssertionError):request_slices(meta,raw,dict(ids=['2-forged','1-0123abcd'],counts=[1,1]),[dict(request_id='1'),dict(request_id='2')])

if __name__=='__main__':unittest.main()
