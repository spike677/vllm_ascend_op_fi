"""Deployment links cannot upgrade a previous wheel or stand in for field runs."""
from copy import deepcopy
import os
import unittest
from unittest.mock import patch

from tools.service_validation.paired_binding import minimum, references, starts
from test_paired_commands import TASKS, bound, environment


class Binding(unittest.TestCase):
    def setUp(self):
        self.docs={}
        for task in TASKS:
            with patch.dict(os.environ,environment(task),clear=True):
                self.docs[task]=dict(task=task,commands=bound(task))

    def test_cover(self):
        result=starts(self.docs.values())
        for name,n,k in (('rows',30,10),('public',35,11),('combinations',44,14)):
            self.assertEqual((result[name]['items'],result[name]['minimum_profiles']),(n,k))
        self.assertEqual(len(result['repeated']),8)
        self.assertEqual(len(result['restart_profiles']),2)
        self.assertIsNone(result['actual_starts'])
        self.assertIsNone(result['restarts_observed'])
        self.assertEqual(minimum(dict(a={1,2},b={2,3},c={3,1}))['minimum_profiles'],2)

    def test_mixed_sources(self):
        for mutate in ('task','alias','repeat','empty'):
            docs=deepcopy(self.docs)
            rows=docs['q4-dp-cache']['commands']
            if mutate=='task':
                rows[0]['task']='visual'
            if mutate=='alias':
                rows[0]['alias']=rows[1]['alias'].upper()
            if mutate=='repeat':
                rows.append(rows[0])
            if mutate=='empty':
                rows.clear()
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):
                starts(docs.values())

    def test_physical_scopes(self):
        table={(t,r['public']):references(r) for t,d in self.docs.items() for r in d['commands']}
        self.assertEqual(len(table),44)
        self.assertIn('Inventory._after_decode',table['q4-dp-cache','attention.alias_write_loss'])
        self.assertNotIn('Inventory._after_decode',table['q4-dp-cache','kv.misdirect.in_block'])
        self.assertIn('ReplicaSum.committed_reader',table['q4-dp-sum','comm.allreduce_quant.entry'])
        for t in ('q4-dp-persistent','q4-dp-scales'):
            self.assertIn('SnapshotSet.restore',table[t,'weight.scale_corruption'])
        self.assertIn('Resident.stop',table['q4-ep-resident-scales','weight.scale_corruption'])
        self.assertNotIn('SnapshotSet.restore',table['q4-ep-resident-scales','weight.scale_corruption'])
        self.assertIn('Resident.observe',table['q4-ep-resident-codes','weight.expert_i4_code_offset'])
