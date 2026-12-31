"""CPU contracts. The synthetic wrapper is not a device profiler receipt."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from dcatpfi_tools.records import selector
from dcatpfi_tools.service_paired_commands import standard_names
from fault_injection.b3 import service_catalogue as cat
from fault_injection.b3.bindings import registry
from fault_injection.b3.bindings.execution import LinearBinding
from fault_injection.b3.bindings.linear import Target, pointers
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_visual_ops import patch_operands, symmetric_quant
from fault_injection.b3.service_visual_read import PatchCall
from fault_injection.b3.service_visual_site import declared_patch
from tools.model_manifest.draft import patch_rule
from tools.model_manifest.metadata import patch_headers


class PatchContract(unittest.TestCase):
    def test_e4m3fn_finite_saturation_and_in_range_bytes(self):
        from fault_injection.b3.service_visual_ops import e4m3fn_inputs
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            peak = torch.finfo(dtype).max
            x = torch.tensor([[-peak, -1024, -448, -1.0625, -0., 0., 1.0625, 448, 1024, peak]], dtype=dtype)
            original = x.clone()
            w = torch.ones_like(x)
            b = torch.zeros(1, dtype=dtype)
            actual = e4m3fn_inputs(x)
            self.assertTrue(torch.isfinite(actual).all())
            self.assertEqual(actual[0, [0, 1, 8, 9]].tolist(), [-448., -448., 448., 448.])
            ref = x[:, 2:8].float().to(torch.float8_e4m3fn).float().to(dtype)
            self.assertTrue(torch.equal(actual[:, 2:8].view(torch.uint8), ref.view(torch.uint8)))
            op = patch_operands(x, w, b, mode='patch_input_e4m3fn', strength=3, spans=[Span('image', 0, 1)])
            self.assertTrue(torch.equal(op.inputs, actual))
            self.assertIs(op.weight, w)
            self.assertIs(op.bias, b)
            self.assertTrue(torch.equal(x, original))

    def test_e4m3fn_nonfinite_is_not_a_saturation_candidate(self):
        from fault_injection.b3.service_visual_ops import e4m3fn_inputs
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaisesRegex(ValueError, 'PATCH_NONFINITE'):
                e4m3fn_inputs(torch.tensor([value]))

    def setUp(self):
        torch.manual_seed(71)

    @torch.inference_mode()
    def test_wrapped_functional_all_operands(self):
        cases = [(nn.Linear(6,8), (5,6), 'linear'),
                 (nn.Linear(6,8), (1,5,6), 'linear'),
                 (nn.Conv2d(4,6,3,stride=2,padding=1,groups=2), (2,4,9,10), 'conv2d'),
                 (nn.Conv3d(2,5,(3,4,6),stride=(3,4,6)), (4,2,3,4,6), 'conv3d')]
        for m,shape,key in cases:
            x = torch.randn(shape)
            m.eval()
            baseline = m(x)
            src = (x,m.weight,m.bias)
            before = [(p.data_ptr(),p.clone()) for p in src]
            native = getattr(F,key)
            for mode,gain,want in [('patch_input_e4m3fn',3,[True,False,False]),
                                   ('patch_truncate_fp16',10,[True]*3),
                                   *(('operand_quant',bits,[True]*3) for bits in (2,4,8))]:
                seen = []
                class Wrapper(nn.Module):
                    def forward(self,*args,**kwargs):
                        seen.append(args)
                        return native(*args,**kwargs)
                spans = [Span('one',0,x.shape[-2] if key=='linear' else len(x))]
                call = PatchCall(m,spans,mode,gain,convolution=key!='linear',measure=True)
                with patch.object(F,key,Wrapper()):
                    y = call.execute(x)
                self.assertEqual(len(seen),1)
                self.assertEqual([not torch.equal(a.float(),b.float()) for a,b in zip(src,seen[0],strict=True)],want)
                self.assertEqual((y.shape,y.dtype),(baseline.shape,x.dtype))
                self.assertFalse(torch.equal(baseline,y))
                if mode=='operand_quant':
                    for p,actual in zip(src,seen[0]):
                        limit = 2**(gain-1)-1
                        scale = p.abs().max()/limit
                        self.assertTrue(torch.equal(actual,(p/scale).round().clamp(-limit,limit)*scale))
                for p,(ptr,value) in zip(src,before):
                    self.assertEqual(p.data_ptr(),ptr)
                    self.assertTrue(torch.equal(p,value))
        self.assertTrue(torch.equal(symmetric_quant(torch.zeros(3),4),torch.zeros(3)))
        for bits in (1,3,6,16,True):
            with self.assertRaisesRegex(ValueError,'QUANT_BITS'):
                symmetric_quant(x,bits)

    @torch.inference_mode()
    def test_padding_preserves_actual_grid(self):
        for m,shape in [(nn.Conv2d(2,5,3,2,1,bias=False),(2,2,13,16)),
                        (nn.Conv2d(2,5,(4,6),(4,6)),(1,2,8,12)),
                        (nn.Conv2d(2,5,3,1,2,dilation=2),(1,2,9,9)),
                        (nn.Conv3d(2,5,(2,5,3),(2,4,2),(0,1,1)),(1,2,4,9,11)),
                        (nn.Conv3d(2,5,(1,8,12),(1,8,12)),(3,2,1,8,12))]:
            x = torch.ones(shape)
            m.eval()
            y = m(x)
            op = patch_operands(x,m.weight,m.bias,mode='patch_asymmetric',strength=1,
                                spans=[Span('image',0,len(x))],stride=m.stride,padding=m.padding,
                                dilation=m.dilation)
            self.assertEqual(op.inputs.shape[:-2],shape[:-2])
            self.assertEqual(m(op.inputs).shape,y.shape)
            self.assertFalse(op.inputs[...,0,:].any() or op.inputs[...,:,0].any())
            self.assertIs(op.weight,m.weight)
            self.assertIs(op.bias,m.bias)

    def test_previous_never_crosses_samples(self):
        x = torch.arange(2*4*6,dtype=torch.float32).view(2,1,4,6)
        op = patch_operands(x,torch.ones(1,1,2,2),None,mode='image_previous',strength=1,
                            spans=[Span('a',0,1),Span('b',1,2)],stride=2)
        expected = x.clone()
        expected[...,2:,4:] = x[...,2:,2:4]
        self.assertTrue(torch.equal(op.inputs,expected))
        self.assertEqual(op.pairs,((4,5),(10,11)))
        one = patch_operands(x,torch.ones(1,1,2,2),None,mode='image_previous',strength=1,
                             spans=[Span('b',1,2)],stride=2)
        self.assertTrue(torch.equal(one.inputs[0],x[0]))
        self.assertEqual(one.pairs,((10,11),))

    @torch.inference_mode()
    def test_compatibility_observer(self):
        from fault_injection.b3.vision import _project
        for module,shape in ((nn.Linear(6,3),(1,5,6)),(nn.Conv2d(2,4,3,2,1),(1,2,9,10)),
                             (nn.Conv3d(1,4,(3,5,7)),(3,1,3,5,7))):
            x = torch.randn(shape)
            owner = SimpleNamespace(indices={'proj':0},counts=torch.zeros(1,3),pending={},
                                    recipe={'handler':'operand_quant','bits':4})
            before = module(x)
            got = _project(owner,'proj',module.eval(),x)
            self.assertEqual(owner.counts.tolist(),[[1,0,0]])
            self.assertFalse(torch.equal(got,before))
            self.assertTrue(torch.equal(before,module(x)))
            self.assertIn(got.untyped_storage().data_ptr(),owner.pending)


    @torch.inference_mode()
    def test_vit_module_and_first_reader(self):
        class Tower(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = nn.Module()
                self.patch_embed.proj = nn.Conv2d(3,6,4,4)
                self.norm1 = nn.LayerNorm(6)

            def forward(self,x):
                y = self.patch_embed.proj(x).flatten(2).transpose(1,2)
                return self.norm1(y+torch.ones_like(y))

        tower = Tower().eval()
        path = 'patch_embed.proj'
        m = tower.get_submodule(path)
        x = torch.randn(2,3,8,12)
        baseline = tower(x)
        w,b = m.weight.clone(),m.bias.clone()
        items = ((path,m),)
        for reader in ('position_add','norm1'):
            declared_patch(tower,path,m,'conv2d_patch',reader)
            target = Target(items,cat.PATCH_OPERAND,(0,),0,{},False,pointers(items),'conv2d_patch',reader)
            cache = {'stale':baseline}
            runner = SimpleNamespace(model=tower,encoder_cache=cache,reset_encoder_cache=cache.clear)
            handle = LinearBinding(runner,target,None,cat.CONTRACTS[cat.PATCH_OPERAND])
            modules,ops = [],[]
            native = F.conv2d
            def wrapped(*args,**kwargs):
                y = native(*args,**kwargs)
                ops.append((args,y))
                return y
            hook = m.register_forward_hook(lambda obj,args,y:modules.append((args,y)))
            handle.attach()
            try:
                with patch.object(F,'conv2d',wrapped):
                    sample = tower(x)
                self.assertEqual(handle.details['projection']['reader'],reader)
                self.assertEqual(handle.details['projection']['changed'],3)
            finally:
                handle.detach()
                hook.remove()
            self.assertEqual(cache,{})
            self.assertEqual(len(modules),1)
            self.assertEqual(len(ops),1)
            self.assertIs(modules[0][0][0],x)
            self.assertIs(modules[0][1],ops[0][1])
            self.assertFalse(torch.equal(ops[0][0][0],x))
            self.assertFalse(torch.equal(sample,baseline))
            self.assertTrue(torch.equal(m.weight,w) and torch.equal(m.bias,b))
            self.assertTrue(torch.equal(tower(x),baseline))
            self.assertTrue(handle.report()['idle'])

    @torch.inference_mode()
    def test_profiler_installed_before_or_inside_session(self):
        from fault_injection.b3.service_visual import forward_owner
        from fault_injection.b3.service_visual_site import _call

        def wrap_forward_with_hook_safety(module):
            original_forward = module.forward
            def wrapped_forward(*a,**kw):
                assert module is not None
                return original_forward(*a,**kw)
            module.forward = wrapped_forward

        fake = SimpleNamespace(wrap_forward_with_hook_safety=wrap_forward_with_hook_safety)
        key = 'msprobe.pytorch.dump.module_dump.module_processor'

        class Tower(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1_linear = nn.Linear(6,9)
                self.ln_pre = nn.LayerNorm(9)

            def forward(self,x):
                return self.ln_pre(self.conv1_linear(x))

        for first in (True,False):
            with patch.dict(sys.modules,{key:fake}):
                tower = Tower().eval()
                x = torch.randn(1,8,6)
                original = tower(x)
                m = tower.conv1_linear
                def hooks():
                    for instance in tower.modules():
                        wrap_forward_with_hook_safety(instance)
                        _call(instance,'forward')
                if first:
                    hooks()
                items = (('conv1_linear',m),)
                target = Target(items,cat.PATCH_PRECISION,(0,),0,{},False,pointers(items),'patch_linear','ln_pre')
                binding = LinearBinding(SimpleNamespace(model=tower),target,None,cat.CONTRACTS[cat.PATCH_PRECISION])
                binding.attach()
                try:
                    if not first:
                        hooks()
                    wrapped = m.forward
                    observed = []
                    hook = m.register_forward_hook(lambda _,args,y:observed.append((args[0],y)))
                    try:
                        y = tower(x)
                    finally:
                        hook.remove()
                    self.assertEqual(len(observed),1)
                    self.assertIs(observed[0][0],x)
                    self.assertFalse(torch.equal(original,y))
                    self.assertEqual(binding.report()['attempts']['hits'],1)
                finally:
                    binding.detach()
                self.assertIs(m.forward,wrapped)
                self.assertIs(forward_owner(m).__self__,m)
                self.assertTrue(torch.equal(tower(x),original))
                with patch.object(m,'forward',lambda value:wrapped(value)):
                    with self.assertRaisesRegex(ValueError,'TEXT_METHOD_DRIFT'):
                        _call(m,'forward')

    def test_headers_and_inventory(self):
        self.assertIsNone(patch_rule({},None,[],None,[]))
        for rank,branch in [(2,'patch_linear'),(4,'conv2d_patch'),(5,'conv3d_patch')]:
            path = 'vision_encoder.conv1_linear' if rank==2 else 'visual.patch_embed.proj'
            cfg = {'vision_config':{'patch_size':8}}
            with TemporaryDirectory() as root:
                filename = 'shard.safetensors'
                key = path+'.weight'
                header = json.dumps({key:dict(shape=[5]*rank)}).encode()
                (Path(root)/filename).write_bytes(len(header).to_bytes(8,'little')+header)
                rule = patch_rule(cfg,None,patch_headers(Path(root),{key:filename}),None,[])
                self.assertEqual(rule['adapters'],[branch])
                self.assertIn(branch,registry.registered('image_patches',rule))
            cfg['vision_config'].update(patch_weight_ndim=rank,patch_path=path)
            self.assertEqual(patch_rule(cfg,None,[],None,[])['adapters'],[branch])

    def test_compat_does_not_add_sections(self):
        names = standard_names()
        self.assertEqual(len(names),54)
        self.assertEqual(names['pfi_sampling_exp_noise'][0],'sampling.exponential_noise')
        self.assertEqual(names['pfi_vision_operand_quant'][0],'vision.operand_quant')
        self.assertEqual(cat.CONTRACTS[cat.PATCH_OPERAND].gain,4)
        for old,new in [('op_input_precision','vision.operand_quant'),
                        ('act_fake_requant','quant.activation_requant'),
                        ('act_faulty_requant','quant.activation_requant'),
                        ('w_faulty_requant','weight.requant_bias'),
                        ('kv_rope_quant_loss','kv.key_quant.int4.token_post'),
                        ('kv_update_misdirect','kv.misdirect.in_block'),
                        ('op_exponential','sampling.exponential_noise')]:
            self.assertNotIn('pfi_'+old,names)
            self.assertEqual(selector('pfi_'+old),new)
            self.assertIn(new,{v[0] for v in names.values()})
        self.assertEqual(selector('pfi_not_known'),'pfi_not_known')
