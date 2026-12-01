import types,unittest
from alias_mix_statistics import DecodeGate,CpuStatistics

class AliasObserver(unittest.TestCase):
 def test_three_forward_gate(self):
  g=DecodeGate(3);seen=set();decoded=set()
  self.assertEqual(g(['a'],[5],[0],[5],seen,decoded),'prefill');seen.add('a')
  self.assertEqual(g(['a'],[1],[5],[5],seen,decoded),'decode1')
  self.assertEqual(g(['a'],[1],[6],[5],seen,decoded),'decode2')
  self.assertIsNone(g(['a'],[1],[7],[5],seen,decoded))
  with self.assertRaises(RuntimeError):g(['a'],[1],[6],[5],seen,decoded)
 def test_cpu_copy_does_not_modify_source(self):
  class Processor:
   def get_stat_info(self,t,*args):return t
  class Fake:
   device=types.SimpleNamespace(type='npu')
   def detach(self):return self
   def to(self,**kwargs):self.options=kwargs;return 'cpu-copy'
  t=Fake();p=CpuStatistics(Processor,lambda t:False)
  self.assertEqual(Processor().get_stat_info(t),'cpu-copy');self.assertEqual(t.options,dict(device='cpu',non_blocking=False))
  p.close();self.assertIs(Processor().get_stat_info(t),t)
 def test_private_skip_and_foreign_owner(self):
  class Processor:
   def get_stat_info(self,t):return t
  t=types.SimpleNamespace(device=types.SimpleNamespace(type='npu'))
  p=CpuStatistics(Processor,lambda t:True);self.assertIs(Processor().get_stat_info(t),t)
  original=p.original;Processor.get_stat_info=lambda self,t:None
  with self.assertRaises(AssertionError):p.close()
  Processor.get_stat_info=original

if __name__=='__main__':unittest.main()
