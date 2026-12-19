"""Reconcile complete metadata, including both noncontiguous replica groups."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from dcatpfi_tools.service_discovery_report import summarize, lines
from dcatpfi_tools.service_replicas import inventory_receipt
from fault_injection.b3.service_projection_binding import BoundInventory
from fault_injection.b3.service_persistent_plan import positions, coverage
from test_discovery_report import startup, CAT, SHA, NAME
from test_projection_manifest import model_fixture, release


def inventory(raw, model, fused=False):
    runner, _, digest, spec = model_fixture(model, fused=fused)
    for row, ident in zip(raw['sites'],raw['identity'],strict=True):
        cache = BoundInventory(runner,ident,ident['boot'],digest,spec)
        rec = cache.view(runner,ident,ident['boot'])
        row['projection_inventory'] = rec
        links = {k:rec[k] for k in ('selection','manifest','binding','declared','referenced')}
        row['sites'][NAME] = dict(**links,candidate_only=False,reason='READ_ONLY_PROJECTION_INVENTORY')


class ScopeTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_scope_not_rank_or_writer_count(self):
        for width,model,fused,logical,physical in (
                (1,'q4',False,30760,60),(2,'q4',True,30760,50),(8,'v41',False,46248,168)):
            raw = await startup(width)
            inventory(raw,model,fused)
            with patch('fault_injection.b3.service_projection_plan.installed',return_value=release()):
                r = summarize(raw,CAT,SHA)
            a = r['persistent_scope']
            self.assertNotIn('reason',a)
            self.assertEqual(a['logical_weights'],logical)
            self.assertEqual([i['rank'] for i in a['workers']],raw['members'])
            self.assertTrue(all(i['modules']==physical for i in a['workers']))
            self.assertTrue(a['references_complete'])
            self.assertFalse(a['control_enabled'] or a['qualification_granted'])
            self.assertTrue(all(a[k] is None for k in ('physical_writes','consumed','restored')))
            self.assertIn(f'{logical:,}', '\n'.join(lines(r,True)))
            if model=='q4':
                self.assertEqual(a['by_encoding'],{'W4A8_DYNAMIC':30720,'W8A8_DYNAMIC':40})
                self.assertEqual(a['workers'][-1]['joint_projections'],10 if fused else 0)
            else:
                self.assertEqual(a['by_encoding'],{'W8A8_DYNAMIC':46248})
                self.assertEqual(a['mtp_separate'],1164)
                src=next(x for x in a['families'] if x['role']=='index_query')
                self.assertEqual(src['layers'],[2,8,14,20,24,28,32,36])
                self.assertEqual(a['reference'],'public_candidate_not_field')

    async def test_mismatch_missing_and_duplicate_owner(self):
        raw=await startup(2)
        inventory(raw,'q4',True)
        sig,doc=release()
        members=raw['members']
        local={x['rank']:inventory_receipt(x,r['projection_inventory'])
               for x,r in zip(raw['identity'],raw['sites'],strict=True)}
        def verify(inventories):
            return coverage('q4',members,inventories,sig,doc)
        for fault in ('missing','stale','binding','fusion','duplicate','truncated'):
            data=deepcopy(local)
            end=data[members[-1]]
            if fault=='missing':
                del data[members[-1]]
            if fault=='stale':
                end['manifest']='0'*64
            if fault=='binding':
                end['binding']=data[members[0]]['binding']
            if fault=='fusion':
                next(i for i in end['records'] if i['role']=='qkv')['fused_widths']=[1,2]
            if fault=='duplicate':
                end['records'][1]=end['records'][0]
            if fault=='truncated':
                end['records'].pop()
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                verify(data)
        with patch('fault_injection.b3.service_projection_plan.installed',return_value=('0'*64,doc)):
            old=summarize(raw,CAT,SHA)
        self.assertIn('PERSISTENT_IDENTITY',old['persistent_scope']['reason'])
        self.assertFalse(old['control_enabled'])
        self.assertEqual(len(old['inventory']),len(members))

    def test_declared_coverage_and_missed_expert(self):
        runner,ident,sig,spec=model_fixture('v41',dummy=True)
        del runner.model.language_model.model.layers[2].mlp.experts.routed_experts
        cache=BoundInventory(runner,ident,ident['boot'],sig,spec)
        rec=inventory_receipt(ident,cache.view(runner,ident,ident['boot']))
        r=coverage('v41',[ident['rank']],{ident['rank']:rec},sig,release()[1])
        self.assertFalse(r['references_complete'])
        self.assertEqual(r['by_encoding'],{'W4A8_DYNAMIC':4608,'W8A8_DYNAMIC':18})
        self.assertEqual(r['workers'][0]['missing'][0]['layer'],2)
        spec['families'][-1]['weights']-=1
        with self.assertRaisesRegex(ValueError,'COMPONENTS'):
            positions(spec)
