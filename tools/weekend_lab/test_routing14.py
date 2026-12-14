import torch,unittest,hashlib,json
from test_more14 import extract
from routing_1214 import build
from types import SimpleNamespace as NS
from dcatpfi_tools.address_ranges import overlap

class Routing(unittest.TestCase):
    def setUp(self):
        self.env=dict(torch=torch,hashlib=hashlib,overlap=overlap)
        extract('projection_probe.py','def same','class Projection',self.env)
        extract('routing_probe.py','def digest','class Paths',self.env)

    def test_plans(self):
        for slot in ('v4','v41'):
            _,files=build(slot,'routing-r1')
            self.assertIn('routing_probe.Paths',json.loads(files['launch.json']))
            self.assertIn(b'(22,3,13)',files['run_window.py'])

    def test_float_isolated(self):
        for slot in ('v4','v41'):
            _,src=build(slot,'routing-r2')
            _,alt=build(slot,'routing-r3')
            self.assertEqual(src['config.json'],alt['config.json'])
            base=json.loads(src['quant_model_description.json'])
            new=json.loads(alt['quant_model_description.json'])
            self.assertEqual(len([k for k,v in base.items() if new.get(k)!=v]),12)
            self.assertEqual(new['layers.3.ffn.experts.0.w1.weight'],base['layers.3.ffn.experts.0.w1.weight'])
            self.assertIn(b'for mode in (22,3):',alt['run_window.py'])

    def test_operands(self):
        x=torch.arange(64).view(-1,1)
        wrong=self.env['wrong'](x)
        self.assertTrue(torch.equal(x[:63],wrong[:63]))
        self.assertEqual(wrong[63],62)
        q=torch.tensor([[-15,9,0,1],[0,0,0,0]],dtype=torch.int8)
        y=self.env['clipped_codes'](q,torch.tensor([.5,0.]))
        self.assertEqual(y.tolist(),[[-8,8,0,1],[0,0,0,0]])

    def test_bf16_shared_only(self):
        class Layer:
            def forward(self,x):return x
        shared=NS(gate_up_proj=NS(),act_fn=Layer(),down_proj=Layer())
        layer=NS(hash=False,gate=NS(tid2eid=None),shared_experts=shared)
        model=NS(named_modules=lambda:[('model.layers.11.mlp',layer)])
        ev=dict(writes=0,reads=0,calls=0,consumers=[])
        pins=self.env['Pins']()
        x=torch.tensor([1.75],dtype=torch.bfloat16)
        try:
            self.env['install'](ev,pins,model,None,3,True)
            y=shared.act_fn.forward(x)
            shared.down_proj.forward(y)
            self.assertEqual((ev['writes'],ev['reads']),(1,1))
        finally:pins.remove()
        self.assertIs(shared.act_fn.forward(x),x)

    def test_external_router(self):
        class Quant:
            def apply(self,**kw):return kw['topk_ids']
        class Expert:
            def _select_experts(self,router_logits):return router_logits.topk(2)
        expert=Expert()
        expert.quant_method=Quant()
        layer=NS(hash=False,gate=NS(weight=torch.eye(4),tid2eid=None),shared_experts=True,
                 experts=NS(routed_experts=expert,is_internal_router=False))
        model=NS(named_modules=lambda:[('model.layers.7.mlp',layer)])
        for clone in (True,False):
            pins=self.env['Pins']()
            ev=dict(writes=0,reads=0,calls=0,consumers=[])
            original=torch.nn.functional.linear
            try:
                self.env['install'](ev,pins,model,NS(n_routed_experts=4,num_experts_per_tok=2),13,True)
                x=torch.nn.functional.linear(torch.tensor([[1.,2.25,3.,7.1]]),layer.gate.weight)
                w,i=expert._select_experts(router_logits=x)
                expert.quant_method.apply(layer=expert,topk_ids=i.clone() if clone else i,topk_weights=w)
            finally:pins.remove()
            self.assertIs(torch.nn.functional.linear,original)
            self.assertEqual((ev['writes'],ev['reads']),(1,int(not clone)))
        layer.hash=True
        with self.assertRaises(ValueError):self.env['install']({},pins,model,None,13,True)
