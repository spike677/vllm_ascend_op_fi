"""Read-only surface checks for service positions and per-rank consumption."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from dcatpfi_tools.b3_cli import render
from dcatpfi_tools.b3_display import bound_locations, location
from dcatpfi_tools.service_control import Controller
from dcatpfi_tools.service_dedicated import PairedControl
from fault_injection.b3.service_catalogue import describe


WEIGHT = 'b3.row2.weight_requant'
NAME = 'weight.requant_bias'
SITE = 'model.layers.*.self_attn.*'


def reader(layer):
    base = 'model.layers.%d.self_attn.' % layer
    return dict(qkv=base+'qkv_proj',index=base+'indexer.index_qk_proj',layer=layer)


def selection(readers,site=SITE,**extra):
    row = dict(rank=3,site=site,dispatch=dict(readers=readers,**extra))
    return dict(site=site,discovery={'3':row})


class ServiceScope(IsolatedAsyncioTestCase):
    def test_unresolved(self):
        d = describe(WEIGHT,'q4')
        self.assertIsNone(d['scope'])
        self.assertEqual(d['legacy_scope'],'attention.output_projection')
        self.assertEqual(d['role'],'projection')
        self.assertIn('未核实',location(d,[dict(targets=[dict(name=SITE)])]))
        self.assertEqual(bound_locations({},3),[])
        self.assertEqual(bound_locations(dict(site='lm_head'),3),[dict(name='lm_head')])

    def test_tp_local_sum_is_not_a_projection_or_int8_transport(self):
        from fault_injection.b3.service_catalogue import TP_NAME
        desc = describe(TP_NAME,'q4')
        view = location(desc,[dict(targets=[dict(name='model.layers.3.self_attn.o_proj')])])
        self.assertIn('TP 数据求和前的本秩量化',view)
        self.assertIn('1 层',view)
        self.assertNotIn('INT8 传输',view)

    def test_qsa_partial(self):
        picked = [reader(layer) for layer in (3,11,19,27,39)]
        selected = selection(picked)
        paths = [p[k] for p in picked for k in ('qkv','index')]
        selected['bound_paths'] = tuple(paths)
        identity = dict(rank=3,runtime=dict(model_role='qkv'))
        service = NS(current=None,members=(3,),environment=lambda *args:dict(state='available_unvalidated',environment_sha256='d'*64))
        before = deepcopy(selected)
        value = Controller.metadata(service,identity,WEIGHT,selected)
        self.assertEqual(selected,before)
        self.assertEqual([t['name'] for t in value['targets']],paths)
        self.assertIn('5 层，10 个位置',location(value['recipe'],[value,value]))
        self.assertEqual(bound_locations(selected,7),[])
        self.assertEqual(bound_locations(dict(selected,bound_paths=paths[:-1]),3),[])
        self.assertEqual(bound_locations(selection([picked[0]]*2),3),[])
        self.assertEqual(bound_locations(selection([dict(picked[0],index='other')]),3),[])
        self.assertEqual(bound_locations(selection([dict(picked[0],index=SITE)]),3),[])

    def test_layer_filtered_expert_module_and_field(self):
        p = 'model.layers.7.mlp.experts.routed_experts'
        def pick(field='', **kwargs):
            pattern = '*.7.mlp.experts.routed_experts'+field
            options = dict(paths=[p], filter=dict(module_glob=pattern),
                           adapter='w4a8_grouped.4',unit='producer')
            if field:
                options.update(field=field[1:],reader_kind='w13_channel_pair',unit='persistent_scale')
            options.update(kwargs)
            return bound_locations(selection({},'model.layers.'+pattern,**options),3)

        self.assertEqual(pick(),[dict(name=p)])
        field = '.w13_weight_scale'
        self.assertEqual(pick(field),[dict(name=p+field)])
        for bad in (dict(paths=[p,p]),dict(paths=[p.replace('.7.','.47.')]),
                    dict(paths=[p.replace('model.','other.')]),dict(filter=None),
                    dict(layer_axis='ep_stack.1'),dict(filter={'module_glob':'*'})):
            self.assertFalse(pick(**bad))
        self.assertFalse(pick('.w2_weight_scale'))
        self.assertFalse(pick(field,unit='producer'))
        self.assertFalse(pick(field,reader_kind=None))
        self.assertFalse(pick(field,paths=[p+field]))
        glob = '*.mlp.experts.routed_experts'
        self.assertEqual(bound_locations(selection({},'model.layers.'+glob,adapter='w4a8_grouped.4',
                         filter=dict(module_glob=glob),paths=[p]),3),[dict(name=p)])

    def test_other_bindings(self):
        r = [dict(weight='model.layers.%d.self_attn.wq_b'%i,is_index_source=i==1) for i in range(4)]
        r[1]['index_weight'] = 'model.layers.1.self_attn.indexer.wq_b'
        self.assertEqual(len(bound_locations(selection(r),3)),5)
        r[1]['is_index_source'] = False
        self.assertFalse(bound_locations(selection(r),3))
        site = 'model.layers.*.mlp.*'
        args = dict(gate='model.layers.3.mlp.gate_up',down='model.layers.3.mlp.down')
        self.assertEqual(len(bound_locations(selection([args],site,reader_kind='shared_a8_tp'),3)),2)
        self.assertEqual(len(bound_locations(selection({},site,paths=[args['gate'],args['down']]),3)),2)
        self.assertEqual(bound_locations(selection({},site,paths=['bad']),3),[])

    async def status(self,origin=22,completed=37):
        ranks = (7,1)
        key = ['instance','owner',5,WEIGHT]
        rows = []
        for rank,hits,readers,failed,rejected in [(7,400,400,1,0),(1,340,339,0,2)]:
            counts = dict(hits=hits,consumed=readers,failed=failed)
            report = dict(steps=hits//20,attempts=counts,rejected=rejected)
            rows.append(dict(rank=rank,binding=key,trace=None,report=report,ok=True))
        controller = NS(current=dict(name=WEIGHT,site=SITE,key=key,owner=key[1]),
                        members=ranks,service=key[0],gate=NS(completed=completed,inflight=0),
                        identity=[dict(rank=r,runtime=dict(model_role='qkv'),plugin=False) for r in ranks],
                        completed=0,completed_at_enable=origin,rpc=AsyncMock(return_value=rows),
                        environment=lambda *a:dict(state='available_unvalidated'))
        result = await PairedControl.inspect(controller,'status',{})
        controller.rpc.assert_awaited_once_with('status')
        return result

    async def test_counts_not_duplicated(self):
        result = await self.status()
        self.assertEqual([r['value']['request_count'] for r in result['ranks']],[15,15])
        lines = render(NS(verb='query',name=NAME),result)
        self.assertIn('请求 15',lines[1])
        self.assertIn('rank 7  调度帧 20，命中 400，消费 400，失败 1',lines)
        self.assertIn('rank 1  调度帧 17，命中 340，消费 339，失败 2',lines)
        self.assertNotIn('请求 30',' '.join(lines))

    async def test_missing_or_inconsistent(self):
        def show(result):
            return render(NS(verb='query',name=NAME),result)
        for origin, completed in ((None,40),(11,10),(False,1),(13,None)):
            self.assertIn('未记录',show(await self.status(origin,completed))[1])
        record = await self.status()
        record['ranks'][0]['value'].pop('request_count_source')
        self.assertIn('未记录',show(record)[1])
        record['ranks'][1]['value']['owner']='foreign'
        self.assertIn('状态不一致',show(record)[0])
