"""Offline regression for mixed-deployment and cross-rank review failures."""
import copy
import unittest
import source_review21 as review


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.doc=review.read(review.U/'vn2-review.json')
        self.group=review.group_identity(self.doc)

    def test_routes(self):
        self.assertEqual(len(review.validate_routes(self.doc,self.group)),len(self.doc['validated']))

    def test_member_missing_or_repeated(self):
        for k in ('workers','profiles'):
            for mutate in ('drop','repeat'):
                doc=copy.deepcopy(self.doc)
                if mutate=='drop':
                    doc[k].pop()
                else:
                    doc[k][1]=doc[k][0]
                with self.assertRaises(ValueError):
                    review.group_identity(doc)

    def test_non_contiguous_order(self):
        remap={0:6,1:3}
        for p in self.doc['profiles']:
            p.update(rank=remap[p['rank']],tp=[6,3],ep=[3,6])
        for p in self.doc['workers']:
            p['rank']=str(remap[int(p['rank'])])
        for a in self.doc['validated']:
            for r in a['ranks']:
                r['rank']=remap[int(r['rank'])]
        group=review.group_identity(self.doc)
        self.assertEqual(group['ranks'],[6,3])
        review.validate_routes(self.doc,group)
        with self.assertRaisesRegex(ValueError,'WRONG_DEPLOYMENT'):
            review.validate_routes(self.doc,self.group)

    def test_changed_installation_or_boot(self):
        for key in ('boot_sha256','loaded'):
            doc=copy.deepcopy(self.doc)
            doc['workers'][0][key]='different'
            with self.assertRaises(ValueError):
                review.validate_routes(doc,self.group)

    def test_route_requires_all_workers_and_audit(self):
        for mutation in ('missing','idle','recovery','duplicate'):
            doc=copy.deepcopy(self.doc)
            step=doc['validated'][0]
            if mutation=='missing':
                step['ranks'].pop()
            elif mutation=='idle':
                step['ranks'][0]['idle_audit']=False
            elif mutation=='duplicate':
                doc['validated'].append(step)
            else:
                step['recovered']=False
            with self.assertRaises(ValueError):
                review.validate_routes(doc,self.group)

    def test_missing_or_changed_manual_basis(self):
        rows=review.read(review.U/'q4-41.json')['rows']
        row=next(x for x in rows if x['product'])
        entry=row['product'][0]
        for field in ('basis','level','counterexample','followup'):
            old=entry['mechanism'][field]
            entry['mechanism'][field]='changed'
            with self.assertRaisesRegex(ValueError,'MANUAL_EVIDENCE'):
                review.associate('q4',rows)
            entry['mechanism'][field]=old

    def test_closure(self):
        for m in ('q4','v41'):
            data=review.read(review.U/(m+'-41.json'))
            previous=review.pack(data)
            self.assertEqual(review.associate(m,data['rows']),data['source_review21'])
            self.assertEqual(previous,review.pack(data))
            self.assertEqual(sum(data['source_review21']['counts'].values()),41)


if __name__=='__main__':
    unittest.main()
