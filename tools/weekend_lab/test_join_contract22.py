"""Independent checks on replayed dev1507 receipts."""
from copy import deepcopy
from unittest import TestCase
from join_contract22 import ROOT, read, routes_by_variant, index


class Receipts(TestCase):
    def test_frozen_deployment(self):
        name='q4-dev7.json'
        doc=read(ROOT/name)
        def rows(data):
            return routes_by_variant('q4',name,data)
        self.assertEqual(len(rows(doc)),9)
        for key,value in [('model','v41'),('build','another'),('a3_hardware',True),
                          ('qualification_granted',True),('records',doc['records'][:-1]),
                          ('limits',{'quant.batch_scale_crowding':'single'})]:
            with self.assertRaises(ValueError):
                rows(dict(doc,**{key:value}))
        for field,wrong in [('consumer','alias'),('route','unlisted'),('recovered',False),('site','other')]:
            copy=deepcopy(doc)
            copy['records'][0]['observations'][0][field]=wrong
            with self.assertRaises(ValueError):
                rows(copy)

    def test_combined_index(self):
        entries=index()
        self.assertTrue(entries)
        self.assertEqual(len(entries),len({k['deployment'] for k in entries}))
        for item in entries:
            self.assertFalse(item['qualification_granted'])
            self.assertEqual(item['routes'][0],sum(item['variants'].values()))
