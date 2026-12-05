import copy
import unittest
from tools.b2_business.phase_equivalence import compare,fingerprint


def phase():
    return dict(logits=[dict(logical_request='q',position=0,prefix_sha256='a'*64,sha256='b'*64)],
        hidden_calls=[dict(requests=[dict(logical_request='q',generation_position=0)],
            tensors=[dict(shape=[1,2],dtype='torch.bfloat16',sha256='c'*64)])])


class FormalPhaseEquivalence(unittest.TestCase):
 def test_actual_both_ranks_and_full_hashes(self):
    p=phase();expected={str(i):fingerprint(p) for i in (0,1)}
    assert compare([dict(rank=i,phase=p) for i in (1,0)],expected)==expected
    wrong=copy.deepcopy(p);wrong['hidden_calls'][0]['tensors'][0]['sha256']='d'*64
    with self.assertRaisesRegex(ValueError,'BITWISE_MISMATCH'):
        compare([dict(rank=0,phase=p),dict(rank=1,phase=wrong)],expected)
    wrong=copy.deepcopy(p);wrong['logits'][0]['sha256']='e'*64
    with self.assertRaisesRegex(ValueError,'BITWISE_MISMATCH'):
        compare([dict(rank=0,phase=wrong),dict(rank=1,phase=p)],expected)
    with self.assertRaisesRegex(ValueError,'RANKS'):
        compare([dict(rank=0,phase=p)],expected)


 def test_statistics_and_raw_hash_views_match(self):
    p=phase();q=copy.deepcopy(p);q['logits'][0]['statistics']={'fault_sha256':q['logits'][0].pop('sha256')}
    assert fingerprint(p)==fingerprint(q)
    q['logits'].append(copy.deepcopy(q['logits'][0]))
    with self.assertRaisesRegex(ValueError,'POSITIONS'):fingerprint(q)
    p['observation_errors']=['missing association']
    with self.assertRaisesRegex(ValueError,'OBSERVATION_ERRORS'):fingerprint(p)
