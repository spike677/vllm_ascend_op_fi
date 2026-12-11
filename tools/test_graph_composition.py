import copy
import unittest
from framework_analysis.graph_composition import compose


def graph(root,call):
    return dict(root=root,image_digest='image',source_files={root+'.py':root*64},
        classes=[dict(symbol=root)],calls=[dict(id=call)],data_flow=[])


class Tests(unittest.TestCase):
    def test_union_retains_primary_identity_without_inventing_edges(self):
        a=graph('a','call_a');b=graph('b','call_b');before=copy.deepcopy(a)
        result=compose(a,[b]);self.assertEqual(a,before)
        self.assertEqual(result['root'],'a');self.assertEqual(len(result['calls']),2)
        self.assertEqual(result['data_flow'],[]);self.assertTrue(result['runtime_join_required'])
        self.assertFalse(result['qualification_granted'])
    def test_image_and_source_conflicts_refused(self):
        a=graph('a','one');b=graph('b','two');b['image_digest']='other'
        with self.assertRaisesRegex(ValueError,'IMAGE_CHANGED'):compose(a,[b])
        b['image_digest']='image';b['source_files']['a.py']='b'*64
        with self.assertRaisesRegex(ValueError,'SOURCE_CHANGED'):compose(a,[b])
    def test_shared_call_conflict_not_silently_replaced(self):
        a=graph('a','one');b=graph('b','one');b['calls'][0]['callee']='different'
        with self.assertRaisesRegex(ValueError,'RECORD_CONFLICT'):compose(a,[b])


if __name__=='__main__':unittest.main()
