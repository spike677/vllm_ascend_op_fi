import copy
import unittest
from fault_injection.b3.vocabulary_contract import review


def rows(members,org=1010,total=1026,opad=1024,tpad=1088):
    result=[];n=len(members)
    for local,rank in enumerate(members):
        po=opad//n;pa=(tpad-opad)//n
        result.append(dict(rank=rank,members=list(members),local_rank=local,tp_size=n,
            org_vocab_size=org,vocab_size=total,org_vocab_size_padded=opad,vocab_size_padded=tpad,
            weight_rows=po+pa,shard=dict(padded_org_vocab_start_index=local*po,padded_org_vocab_end_index=(local+1)*po,
                padded_added_vocab_start_index=org+local*pa,padded_added_vocab_end_index=org+(local+1)*pa,
                org_vocab_start_index=min(local*po,org),org_vocab_end_index=min((local+1)*po,org),
                added_vocab_start_index=min(org+local*pa,total),added_vocab_end_index=min(org+(local+1)*pa,total))))
    return result


class VocabularyContractTests(unittest.TestCase):
    def test_actual_noncontiguous_global_members_one_two_four_eight(self):
        for n in (1,2,4,8):
            members=[2+3*i for i in range(n)];data=rows(members)
            result=review(list(reversed(data)),members,[10,11,12])
            self.assertEqual(result['token_owners'],{t:[2] for t in (10,11,12)})
            self.assertEqual(result['by_rank']['2']['local_rows'],[10,11,12])
            self.assertEqual(sum(v['org_padding'] for v in result['by_rank'].values()),14)
            self.assertEqual(sum(v['added_padding'] for v in result['by_rank'].values()),48)
            self.assertTrue(all(result['by_rank'][str(r)]['zero_write_proven'] for r in members[1:]))

    def test_tokens_cross_rank_boundary_are_owned_once_and_zero_write_is_explicit(self):
        members=[9,2,11,4];result=review(rows(members),members,[254,255,256])
        self.assertEqual(result['by_rank']['9']['local_rows'],[254,255])
        self.assertEqual(result['by_rank']['2']['local_rows'],[0])
        self.assertEqual(result['token_owners'][256],[2])

    def test_missing_rank_overlap_wrong_local_role_and_padding_are_refused(self):
        members=[0,1,2,3];original=rows(members)
        with self.assertRaisesRegex(ValueError,'ALL_RANKS'):review(original[:-1],members,[10])
        for field,value in [('local_rank',1),('weight_rows',999)]:
            bad=copy.deepcopy(original);bad[0][field]=value
            with self.assertRaises(ValueError):review(bad,members,[10])
        bad=copy.deepcopy(original);bad[1]['shard']['org_vocab_start_index']=0
        with self.assertRaisesRegex(ValueError,'PARTITION_MISMATCH'):review(bad,members,[10])
        with self.assertRaisesRegex(ValueError,'OUTSIDE_TARGET'):review(original,members,[1010])
        with self.assertRaisesRegex(ValueError,'NONCONTIGUOUS'):review(original,members,[10,12])


if __name__=='__main__':unittest.main()
