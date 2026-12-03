import unittest
import torch
from fault_injection.sites.fia28_query_partition import query_partitions


class PartitionTests(unittest.TestCase):
    def test_coverage_no_holes_or_duplicates(self):
        for length in (2,31,32,33,192,384,768,1024):
            for tile in (32,64,128,256):
                parts=query_partitions(length,tile)
                self.assertEqual([q for start,end in parts for q in range(start,end)],list(range(length)))

    def test_same_global_causal_keys(self):
        for length in (192,384,768):
            for start,end in query_partitions(length,32):
                qlen=end-start;klen=end
                for local_q in range(qlen):
                    bottom_right_keys=range(local_q+klen-qlen+1)
                    self.assertEqual(list(bottom_right_keys),list(range(start+local_q+1)))

    def test_fp64_reference_equivalence(self):
        torch.manual_seed(42)
        q=torch.randn(99,4,8,dtype=torch.float64)
        k=torch.randn(99,2,8,dtype=torch.float64).repeat_interleave(2,dim=1)
        v=torch.randn(99,2,8,dtype=torch.float64).repeat_interleave(2,dim=1)
        score=torch.einsum('qhd,khd->hqk',q,k)/8**.5
        masked=score.masked_fill(torch.ones(99,99,dtype=torch.bool).triu(1),float('-inf'))
        reference=torch.einsum('hqk,khd->qhd',masked.softmax(-1),v)
        for tile in (32,64,128,256):
            parts=[]
            for start,end in query_partitions(99,tile):
                local=score[:,start:end,:end]
                invalid=torch.arange(end)[None,:]>torch.arange(start,end)[:,None]
                parts.append(torch.einsum('hqk,khd->qhd',local.masked_fill(invalid,float('-inf')).softmax(-1),v[:end]))
            torch.testing.assert_close(torch.cat(parts),reference,rtol=1e-12,atol=1e-12)

    def test_decode_and_invalid_geometry_rejected(self):
        for length,tile in ((1,32),(0,32),(-1,32),(True,32),(3,17),(3,True),(3,32.0)):
            with self.assertRaises(RuntimeError):query_partitions(length,tile)


if __name__=='__main__':unittest.main()
