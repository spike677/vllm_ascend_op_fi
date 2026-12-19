"""DP2 startup, using real declared layer sets and CPU tensors with a narrow FFN."""
import asyncio
from copy import deepcopy
import json
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from dcatpfi_tools.service_discovery import projection_sites
from dcatpfi_tools.service_discovery_report import summarize, lines
from dcatpfi_tools.service_replicas import merge_views
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_projection_binding import BoundInventory
from test_discovery_report import startup, CAT, NAME, SHA
from test_projection_manifest import model_fixture, release


def attach(layer, profile, cfg, ep_size):
    packed = profile=='q4'
    count = cfg.num_experts if packed else cfg.n_routed_experts
    n = count//ep_size
    h, m = cfg.hidden_size, cfg.moe_intermediate_size
    obj = layer.mlp.experts.routed_experts
    obj.global_redundant_expert_num=0
    obj.moe_config=NS(num_experts=count,num_local_experts=n,tp_size=1,tp_rank=0,
                      dp_size=2,ep_size=ep_size,is_sequence_parallel=True)
    obj.ascend_expert_map=torch.full((count,),-1,dtype=torch.int32)
    obj.w13_weight=torch.empty(n,h,m//4 if packed else 2*m,dtype=torch.int32 if packed else torch.int8)
    obj.w2_weight=torch.empty(n,m,h//8 if packed else h,dtype=torch.int32 if packed else torch.int8)
    if packed:
        for side,width in [('w13',2*m),('w2',h)]:
            setattr(obj,side+'_weight_offset',torch.empty(n,width,1))
            setattr(obj,side+'_scale_bias',torch.empty(n,width))
        obj.w13_weight_scale=torch.empty(n,2*m,dtype=torch.int64)
        obj.w2_weight_scale=torch.empty(n,1,h,dtype=torch.int64)
    else:
        obj.w13_weight_scale=torch.empty(n,2*m,dtype=torch.bfloat16)
        obj.w13_weight_scale_fp32=torch.empty(n,2*m)
        obj.w2_weight_scale=torch.empty(n,h,dtype=torch.bfloat16)
    return obj


def capture(width, change=None):
    profile='v41' if width==8 else 'q4'
    view=asyncio.run(startup(width))
    runner,_,digest,spec=model_fixture(profile)
    cfg=runner.vllm_config.model_config.hf_text_config
    cfg.moe_intermediate_size=4
    layers=runner.model.language_model.model.layers
    experts=[attach(l,profile,cfg,2*width) for l in layers]
    def fmt(t):
        return 29 if t.dtype==torch.int32 and t.ndim==3 else 2
    with patch.dict(sys.modules,torch_npu=NS(get_npu_format=fmt)), \
            patch.object(torch.Tensor,'cpu',side_effect=AssertionError), \
            patch.object(torch.Tensor,'clone',side_effect=AssertionError):
        for identity,row in zip(view['identity'], view['sites'],strict=True):
            group=identity['replica']
            for obj in experts:
                c=obj.moe_config
                c.ep_rank=group['ep'].index(group['rank'])
                c.dp_rank=group['engine']
                n=c.num_local_experts
                obj.ascend_expert_map.fill_(-1)[c.ep_rank*n:(c.ep_rank+1)*n]=torch.arange(n)
            if change:
                change(experts,group)
            cache=BoundInventory(runner,identity,identity['boot'],digest,spec)
            worker=NS(model_runner=runner,_dcat_service_identity=identity,
                      _dcat_projection_cache=(cache,None),_dcat_projection_attention=(None,'CPU'))
            projection_sites(worker,[NAME],row)
    return json.loads(json.dumps(view))


class ExpertSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original=capture(8)

    def setUp(self):
        lookup=patch('fault_injection.b3.service_projection_plan.installed',return_value=release())
        lookup.start()
        self.addCleanup(lookup.stop)

    def read(self, view):
        data=summarize(view,CAT,SHA)
        report=data['expert_inventory']
        self.assertFalse(report['qualification_granted'] or report['control_enabled']
                         or report['consumption_proven'] or report['recovery_proven'])
        return report

    def test_group_order_and_layout(self):
        for width,tag in ((1,'packed_w4'),(2,'packed_w4'),(8,'stacked')):
            view=self.original if width==8 else capture(width)
            result=self.read(view)
            self.assertTrue(result['complete'],str(result)[:480])
            self.assertEqual(len(result['checked']),40)
            self.assertEqual({x['storage_form'] for x in result['checked']},{tag})
            self.assertIsNone(result['actual_dispatch'])
            group=view['identity'][0]['ep']
            fields=result['operands']
            self.assertTrue(fields['complete'])
            self.assertEqual(fields['logical_projections'],46080 if width==8 else 30720)
            self.assertEqual([w['rank'] for w in fields['by_owner']],group)
            for item in fields['by_owner']:
                self.assertEqual(item['weight_objects'],80)
                self.assertEqual(item['scale_objects'],120 if width==8 else 80)
                self.assertGreater(item['weight_bytes'],0)
                self.assertGreater(item['scale_bytes'],0)
            self.assertNotEqual(group,view['members'])
            self.assertEqual([x['rank'] for x in result['physical_slots']],group)
            self.assertEqual([i for r in result['physical_slots'] for i in r['physical_ids']],
                             list(range(384 if width==8 else 256)))
            self.assertIn('40/40 层','\n'.join(lines(summarize(view,CAT,SHA),True)))

    def test_bad_slot_or_dynamic_owner_confined_to_layer(self):
        def change(objs,g):
            if g['engine']==1:
                objs[5].dynamic_eplb=True
                objs[6].ascend_expert_map.fill_(-1)
                objs[7].moe_config.dp_rank=0
                objs[8].w2_weight_offset=objs[8].w2_weight_offset[:,:2]
                objs[9]._static_logical_to_local_slot={0:3}
        result=self.read(capture(2,change))
        self.assertEqual(set(result['unresolved']),set(map(str,range(5,10))))
        self.assertEqual(len(result['checked']),35)

    def test_equal_count_wrong_order(self):
        bad=deepcopy(self.original)
        item=bad['sites'][-1]['projection_inventory']['expert_slots']
        item['layers'][20]['physical_ids'].reverse()
        item['sha256']=fingerprint({k:v for k,v in item.items() if k!='sha256'})
        result=self.read(bad)
        self.assertFalse(result['complete'])
        self.assertEqual(result['unresolved'],{'20':[dict(rank=bad['members'][-1],reason='EP_OWNER_LOCATION')]})
        self.assertEqual(len(result['checked']),39)

    def test_missing_stale_and_incomplete_evidence(self):
        for key in ('rank','ep','boot','binding','layers','sha256','missing'):
            bad=deepcopy(self.original)
            part=bad['sites'][-1]['projection_inventory']
            data=part['expert_slots']
            if key=='missing':
                del part['expert_slots']
            elif key=='sha256':
                data['sha256']='0'*64
            else:
                if key=='layers':
                    data['layers'].pop()
                elif key=='ep':
                    data['ep'].reverse()
                else:
                    data[key]=bad['members'][0]
                data['sha256']=fingerprint({k:v for k,v in data.items() if k!='sha256'})
            result=self.read(bad)
            self.assertFalse(result['complete'])
            self.assertIn('reason',result)
            self.assertNotIn('physical_slots',result)

    def test_gap_in_operands_never_erases_valid_owner_proof(self):
        for reason in ('missing','size','drift'):
            view=deepcopy(self.original)
            packet=view['sites'][-1]['projection_inventory']['expert_slots']
            row=packet['layers'][5]
            if reason=='missing':
                del row['operands']
            elif reason=='size':
                row['operands']['w2']['weight_bytes']+=1
            else:
                for field,c in (('w13',2*row['intermediate']),('w2',row['hidden'])):
                    copy=row['operands'][field]
                    copy['fused']=True
                    copy['scale_bytes']+=8*row['slots']*c
                    copy['scale_objects']+=1
            packet['sha256']=fingerprint({k:v for k,v in packet.items() if k!='sha256'})
            result=self.read(view)
            self.assertTrue(result['complete'])
            proof=result['operands']
            self.assertFalse(proof['complete'])
            self.assertEqual(len(proof['layers']),39)
            self.assertEqual(set(proof['unresolved']),{'5'})
            self.assertEqual(proof['logical_projections'],39*384*3)
            self.assertIsNone(proof['actual_writes'])
            self.assertIsNone(proof['actual_consumption'])
            self.assertIn(dict(missing='EP_NO_FIELDS',size='EP_FIELD_SIZE',drift='EP_FIELD_LAYOUT_DRIFT')[reason],
                          proof['unresolved']['5'][0]['reason'])

    def test_shutdown_does_not_inherit_stale_placement(self):
        from dcatpfi_tools.service_replicas import capture_id
        from hashlib import sha256
        before=self.original
        after=deepcopy(before)
        after.update(phase='before_stop',operation=capture_id(after['frontend'],'before_stop'),
                     startup_sha256=sha256(json.dumps(before,sort_keys=True,ensure_ascii=False).encode()).hexdigest())
        self.assertTrue(merge_views([after],startup=[before])['expert_inventory']['complete'])
        item=after['sites'][-1]['projection_inventory']['expert_slots']
        item['layers'][2]['physical_ids'].reverse()
        item['sha256']=fingerprint({k:v for k,v in item.items() if k!='sha256'})
        result=merge_views([after],startup=[before])['expert_inventory']
        self.assertIn('PLACEMENT_DRIFT',result['reason'])
