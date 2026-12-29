"""Small host witnesses. No device access or simulated control permission."""
from copy import deepcopy
import unittest
import torch

from fault_injection.b3.service_expert_domain import owner_domains, storage_proof, verify_sizes
from fault_injection.b3.service_expert_w8 import describe
from fault_injection.b3.service_projection_binding import tensors
from fault_injection.b3.service_expert_encoding import scale_words, scale_floats
from fault_injection.b3.service_catalogue import CONTRACTS
from test_expert_w8 import pin, fixture

GAIN=CONTRACTS['b3.row21.weight_scale_corruption'].gain


class ResidentDomains(unittest.TestCase):
    def packed(self):
        fields={}
        for key,k,c in (('w13',8,8),('w2',4,8)):
            fields[key+'_weight']=torch.zeros((2,k,c//8),dtype=torch.int32)
            fields[key+'_scale_bias']=torch.zeros((2,c))
            fields[key+'_weight_offset']=torch.zeros((2,c,1))
            values=torch.arange(1,17,dtype=torch.float32).view(2,c)
            fields[key+'_weight_scale']=scale_words(values if key=='w13' else values[:,None,:])
        return owner_domains('packed_w4',2,8,4), fields

    def test_w4_split_domains_bias_and_reader(self):
        domains,fields=self.packed()
        old={k:v.clone() for k,v in fields.items()}
        proof=storage_proof(domains,fields)
        totals=verify_sizes(dict(storage_form='packed_w4',slots=2,hidden=8,intermediate=4,operands=proof))
        self.assertEqual(totals,dict(weight_bytes=96,scale_bytes=256,weight_objects=2,scale_objects=2,views=0))
        for role,expected in zip(domains,([4,8,12,16],[8,16]),strict=True):
            key,=role.scales
            actual=role.scale_targets(fields,gain=GAIN)
            self.assertEqual([key],list(actual))
            self.assertEqual(scale_floats(actual[key]).flatten().tolist(),
                             [x*GAIN for x in expected for _ in range(16//len(expected))])
            self.assertEqual(actual[key].shape,fields[key].shape)
            args=[[fields[r]] for r in (role.weights[0],key,role.projection+'_scale_bias')]
            def call():
                role.check_call(fields,args[0],args[1],bias=args[2],fused=False)
            call()
            for entry in args:
                orig,=entry
                entry[0]=orig.clone()
                with self.assertRaisesRegex(ValueError,'W4_ARGUMENT'):
                    call()
                entry[0]=orig
            with self.assertRaisesRegex(ValueError,'W4_READER'):
                role.check_call(fields,args[0],args[1],bias=args[2],fused=True)
        self.assertTrue(all(torch.equal(old[k],v) for k,v in fields.items()))

    def test_w4_bad_domain_alias_and_size(self):
        domains,fields=self.packed()
        proof=storage_proof(domains,fields)
        bad=deepcopy(proof)
        bad['w2']['scale_bytes']-=8
        with self.assertRaisesRegex(ValueError,'FIELD_SIZE'):
            verify_sizes(dict(storage_form='packed_w4',slots=2,hidden=8,intermediate=4,operands=bad))
        with self.assertRaisesRegex(ValueError,'EP_AUXILIARY'):
            storage_proof(domains,dict(fields,w2_scale_bias=fields['w13_weight_scale'].view(torch.float32)))
        with self.assertRaisesRegex(ValueError,'EP_WRITER_ALIAS'):
            storage_proof(domains,dict(fields,w2_weight_scale=fields['w13_weight_scale'][:,None,:]))
        with self.assertRaisesRegex(ValueError,'EP_WORD_LAYOUT'):
            domains[1].scale_targets(dict(fields,w2_weight_scale=fields['w2_weight_scale'][:,0]),gain=GAIN)

    def test_independent_storage_headers_must_not_overlap(self):
        obj=fixture('stack')
        wide=owner_domains('stacked',2,8,3,describe(pin(obj))),dict(tensors(obj,True))
        for domains,fields in (self.packed(),wide):
            for first,second in (('w13_weight','w2_weight'),('w13_weight_scale','w2_weight_scale'),
                                 ('w13_weight','w2_weight_offset')):
                a,b=fields[first],fields[second]
                size=a.numel()*a.element_size()
                data=bytearray(size+b.numel()*b.element_size())
                def at(t,offset):
                    return torch.frombuffer(data,dtype=t.dtype,count=t.numel(),offset=offset).view_as(t)
                views=dict(fields)
                views[first]=at(a,0)
                views[second]=at(b,size)
                self.assertEqual(storage_proof(domains,views),storage_proof(domains,fields))
                views[second]=at(b,8)
                self.assertEqual(views[second].data_ptr()-views[first].data_ptr(),8)
                self.assertEqual(views[second].storage_offset(),0)
                with self.subTest(first=first,second=second,dtype=a.dtype), \
                     self.assertRaisesRegex(ValueError,'PERSISTENT_RANGE_ALIAS'):
                    storage_proof(domains,views)

    def test_full_and_local_owner_must_check_unselected_backings(self):
        import sys
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from test_expert_slots import owner_fixture
        from fault_injection.b3.service_expert_domain import W4_CODE,inspect_owner
        def fmt(t):
            return 29 if t.dtype==torch.int32 and t.ndim==3 else 2
        def overlap(_,modules):
            for field in ('w13_weight','w13_weight_scale'):
                old=getattr(modules[0],field)
                data=bytearray((old.numel()+1)*old.element_size())
                for j in (0,1):
                    value=torch.frombuffer(data,dtype=old.dtype,count=old.numel(),
                                           offset=j*old.element_size()).view_as(old)
                    setattr(modules[j],field,value.copy_(old))
        with patch.dict(sys.modules,torch_npu=NS(get_npu_format=fmt)):
            for width,code in ((2,W4_CODE),(8,'b3.row2.weight_requant')):
                args,facts,_=owner_fixture(width,initialize=overlap)
                for name in (code,'b3.row21.weight_scale_corruption'):
                    def inspect(layers):
                        return inspect_owner(*args,expected=facts,name=name,operation='scope',
                                             payload_limit=65536,layers=layers)
                    for selection in (None,[0],[1]):
                        with self.subTest(width=width,name=name,selection=selection), \
                             self.assertRaisesRegex(ValueError,'PERSISTENT_RANGE_ALIAS'):
                            inspect(selection)
                    result=inspect([2])
                    self.assertEqual([r['layer'] for r in result['records']],[2])
                    self.assertFalse(result['all_expert_layers'] or result['write_authorized'])

    def test_w8_independent_stores_and_mega_views(self):
        for style,form in (('list','listed'),('stack','stacked'),('mega','mega_views')):
            obj=fixture(style)
            fields=dict(tensors(obj,True))
            pair=owner_domains(form,2,8,3,describe(pin(obj)))
            proof=storage_proof(pair,fields)
            totals=verify_sizes(dict(storage_form=form,slots=2,hidden=8,intermediate=3,operands=proof))
            self.assertEqual(totals['weight_bytes'],2*(8*6+3*8))
            self.assertEqual(totals['views'],8 if style=='mega' else 0)
            self.assertEqual(totals['scale_objects'],dict(stack=5,mega=4,list=8)[style])
            for group in pair:
                self.assertTrue(set(group.views).isdisjoint(group.weights+group.scales))
                changed=group.scale_targets(fields,gain=GAIN)
                self.assertEqual(set(changed),set(group.scales))
                keys=group.group.readers(fused=True,mega=style=='mega')
                weights,scales=[[fields[k] for k in names] for names in keys]
                group.check_call(fields,weights,scales,fused=True,mega=style=='mega')
                scales[0]=scales[0].clone()
                with self.assertRaisesRegex(ValueError,'OPERAND'):
                    group.check_call(fields,weights,scales,fused=True,mega=style=='mega')

    def test_w4_and_w8_use_distinct_code_types_and_gains(self):
        from fault_injection.b3.service_persistent_write import Offset
        import hashlib
        packed,fields=self.packed()
        for group in packed:
            key,=group.weights
            data=group.inspect_weights(fields,Offset(4,5),maximum_bytes=64)[key]
            self.assertEqual(data.changed,data.eligible)
            self.assertEqual(data.eligible,2*data.nbytes)
            self.assertEqual(data.target,hashlib.sha256(bytes([0x55])*data.nbytes).hexdigest())
            with self.assertRaisesRegex(ValueError,'EP_WEIGHT_ENCODING'):
                group.inspect_weights(fields,Offset(8,96),maximum_bytes=64)
        for style,form in (('stack','stacked'),('mega','mega_views'),('list','listed')):
            obj=fixture(style)
            fields=dict(tensors(obj,True))
            groups=owner_domains(form,2,8,3,describe(pin(obj)))
            offset=Offset(8,CONTRACTS['b3.row2.weight_requant'].gain)
            for group in groups:
                proofs=group.inspect_weights(fields,offset,maximum_bytes=96)
                self.assertEqual(len(proofs),2 if style=='list' else 1)
                for key,item in proofs.items():
                    gold=(fields[key].int()+96).clamp(-128,127).char()
                    self.assertEqual(item.target,hashlib.sha256(gold.numpy()).hexdigest())
                    self.assertEqual(item.eligible,item.nbytes)
                    self.assertEqual(item.changed,int((gold!=fields[key]).sum()))
                with self.assertRaisesRegex(ValueError,'EP_WEIGHT_ENCODING'):
                    group.inspect_weights(fields,Offset(4,5),maximum_bytes=96)

    def test_partial_or_padded_storage_and_truncated_read(self):
        from fault_injection.b3.service_persistent_write import Offset, inspect_allocation, _commitment
        op=Offset(8,96)
        t=torch.zeros((101,1000),dtype=torch.int8)
        self.assertEqual(inspect_allocation(t,op,maximum_bytes=t.numel()).largest_block,65536)
        for part in (t[1:],t[:-1],t.t(),t.to(torch.int32)):
            with self.assertRaises(ValueError):
                inspect_allocation(part,op,maximum_bytes=t.numel())
        for limit in (-1, True, t.numel()-1):
            with self.assertRaisesRegex(ValueError,'EXTENT'):
                inspect_allocation(t,op,maximum_bytes=limit)
        for chunks in ([t[0]], [t.flatten()], [t[0],t[1],t[2]], [t[0].view(torch.uint8)]):
            with self.assertRaises(ValueError):
                _commitment(chunks,op,2000)

    def test_per_slot_projection_reuses_complete_scale_relation(self):
        import hashlib
        def digest(t):
            return hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest()
        packed=self.packed()
        examples=[packed]
        for style,form in (('list','listed'),('mega','mega_views'),('stack','stacked')):
            for fused in ((True,) if style=='mega' else (False,True)):
                obj=fixture(style,fused)
                groups=owner_domains(form,2,8,3,describe(pin(obj)))
                examples.append((groups,dict(tensors(obj,True))))
        for domains,fields in examples:
            storage_proof(domains,fields)
            old={key:t.clone() for key,t in fields.items()}
            changed=set()
            for domain in domains:
                gold=domain.scale_targets(fields,gain=GAIN)
                ledger=domain.inspect_scales(fields,gain=GAIN,payload_limit=112)
                self.assertEqual(set(ledger),set(gold))
                for key,target in gold.items():
                    self.assertEqual(digest(old[key]),ledger[key]['before'])
                    self.assertEqual(digest(target),ledger[key]['target'])
                    self.assertEqual(ledger[key]['elements'],target.numel())
                touched=set()
                for i,views,before,after in domain.scale_parts(fields,gain=GAIN,payload_limit=112):
                    self.assertNotIn(i,touched)
                    touched.add(i)
                    for key,view in views.items():
                        self.assertEqual(view.untyped_storage().data_ptr(),fields[key].untyped_storage().data_ptr())
                        self.assertTrue(torch.equal(before[key],view))
                        view.copy_(after[key])
                        changed.add(key)
                self.assertEqual(len(touched),domain.slots)
                for key in gold:
                    self.assertTrue(torch.equal(gold[key],fields[key]))
            for key,t in fields.items():
                if key.startswith('cann_mega_moe_fused_'):
                    section='w13' if '_w1_' in key else 'w2'
                    name='fused_'+('w1' if section=='w13' else 'w2')+'_scale'
                    self.assertTrue(torch.equal(t,fields[name].view(2,-1)[int(key[-1])]))
                elif key not in changed:
                    self.assertTrue(torch.equal(old[key],t))

    def test_last_slot_stale_and_payload_preflight_are_read_only(self):
        for style in ('stack','list','mega'):
            obj=fixture(style)
            gate,down=describe(pin(obj))
            domain=owner_domains(dict(stack='stacked',list='listed',mega='mega_views')[style],
                                 2,8,3,(gate,down))[0]
            fields=dict(tensors(obj,True))
            with self.assertRaisesRegex(ValueError,'EP_SCALE_PAYLOAD'):
                domain.inspect_scales(fields,gain=GAIN,payload_limit=1)
            fields[gate.fused[-1]].view(-1)[-1]+=1
            before={k:v.clone() for k,v in fields.items()}
            with self.assertRaisesRegex(ValueError,'W8_DERIVED_WORDS'):
                domain.inspect_scales(fields,gain=GAIN,payload_limit=112)
            self.assertTrue(all(torch.equal(before[k],v) for k,v in fields.items()))
        domains,fields=self.packed()
        fields['w2_weight_scale']=fields['w2_weight_scale'].view(2,-1)
        with self.assertRaisesRegex(ValueError,'EP_SCALE_SHAPE'):
            domains[1].inspect_scales(fields,gain=GAIN,payload_limit=112)

    def write_fixture(self, form, fused=True, *, codes=False):
        from fault_injection.b3.service_projection_binding import Pinned,slot_layout
        from fault_injection.b3.service_expert_scale_write import ScaleWrite
        if form=='packed_w4':
            domains,active=self.packed()
            encoding,inner='W4A8_DYNAMIC',4
        else:
            x=fixture({'stacked':'stack','listed':'list','mega_views':'mega'}[form],fused)
            domains=owner_domains(form,2,8,3,describe(pin(x)))
            active=dict(tensors(x,True))
            encoding,inner='W8A8_DYNAMIC',3
        slot=dict(layer=9,slots=2,hidden=8,intermediate=inner,physical_ids=[4,2],
                  storage_form=form,operands=storage_proof(domains,active))
        proposal=dict(layer=9,physical_ids=[4,2],fields={
            d.projection:d.inspect_scales(active,gain=GAIN,payload_limit=112) for d in domains})
        obj=Pinned('experts',9,'experts',None,(),tuple(
            (k,t,slot_layout(k,t)) for k,t in active.items()))
        if codes:
            from dataclasses import asdict
            from fault_injection.b3.service_expert_scale_write import CodeWrite
            from fault_injection.b3.service_expert_domain import W4_CODE,proposal_spec
            from fault_injection.b3.service_persistent_write import Offset
            name=W4_CODE if form=='packed_w4' else 'b3.row2.weight_requant'
            spec,bits=proposal_spec(name,encoding)
            proposal['fields']={d.projection:{k:asdict(v) for k,v in
                d.inspect_weights(active,Offset(bits,spec.gain),maximum_bytes=512).items()}
                for d in domains}
            op=CodeWrite(obj,slot,name=name,encoding=encoding,payload_limit=65536,proposal=proposal)
        else:
            op=ScaleWrite(obj,slot,encoding=encoding,payload_limit=112,proposal=proposal)
        return op,active,domains

    def test_offset_blocks_touch_only_unique_base_weights_and_their_views(self):
        for form,flag in [('packed_w4',False),('stacked',False),('stacked',True),
                          ('listed',False),('listed',True),('mega_views',True)]:
            with self.subTest(form=form,fused=flag):
                op,fields,domains=self.write_fixture(form,flag,codes=True)
                before={k:v.clone() for k,v in fields.items()}
                writers={k for d in domains for k in d.weights}
                proof=op.install()
                self.assertEqual(proof,op.verify())
                self.assertEqual(proof['slot_copies'],len(writers))
                self.assertEqual(proof['bytes_verified'],sum(
                    fields[k].numel()*fields[k].element_size() for k in writers))
                changed=0
                for key,x in fields.items():
                    old=before[key]
                    if key in writers:
                        if form=='packed_w4':
                            expected=torch.full_like(x,0x66666666)
                            changed+=8*x.numel()
                        else:
                            expected=(old.int()+96).clamp(-128,127).to(torch.int8)
                            changed+=int((expected!=old).sum())
                    elif key.startswith('cann_mega_moe_') and '_weight_list.' in key:
                        expected=(old.int()+96).clamp(-128,127).to(torch.int8)
                    else:
                        expected=old
                    self.assertTrue(torch.equal(x,expected),key)
                self.assertEqual(proof['changed_codes'],changed)
                self.assertFalse(proof['recovery_proven'])
                self.assertIsNone(proof['actual_consumption'])

    def test_separate_writers_real_derived_bytes_and_no_scale_replay(self):
        for form,flag in [('packed_w4',False),('stacked',False),('stacked',True),
                          ('listed',False),('listed',True),('mega_views',True)]:
            with self.subTest(form=form,fused=flag):
                op,fields,domains=self.write_fixture(form,flag)
                old={k:v.clone() for k,v in fields.items()}
                gold={k:v for d in domains for k,v in d.scale_targets(fields,gain=GAIN).items()}
                self.assertFalse(op.attempted)
                report=op.install()
                self.assertEqual(report,op.verify())
                self.assertEqual(report['bytes_verified'],sum(t.numel()*t.element_size() for t in gold.values()))
                self.assertFalse(report['recovery_proven'])
                self.assertIsNone(report['actual_consumption'])
                for k,t in fields.items():
                    if k.startswith('cann_mega_moe_fused_'):
                        base,slot=k.removeprefix('cann_mega_moe_').split('_list.')
                        expected=gold[base].view(2,-1)[int(slot)]
                    else:
                        expected=gold.get(k,old[k])
                    self.assertTrue(torch.equal(expected,t),k)
                with self.assertRaisesRegex(ValueError,'EP_SCALE_STATE'):
                    op.install()

    def test_no_version_counter_stale_sources_are_not_trusted(self):
        with torch.inference_mode():
            for field in ('w2_weight','w2_scale_bias','w2_weight_scale'):
                op,fields,_=self.write_fixture('packed_w4')
                fields[field].flatten()[-1]+=1
                before={k:t.clone() for k,t in fields.items()}
                with self.assertRaisesRegex(ValueError,'EP_SCALE_(PROTECTED|STALE)'):
                    op.install()
                self.assertEqual(op.attempted,0)
                self.assertTrue(all(torch.equal(t,before[k]) for k,t in fields.items()))

    def test_partial_copy_and_late_corruption_are_terminal(self):
        from unittest.mock import patch
        op,fields,_=self.write_fixture('packed_w4')
        real=torch.Tensor.copy_
        def fail(t,value):
            real(t,value)
            if op.attempted==3:
                raise RuntimeError('TRANSFER_FAILED')
        with patch.object(torch.Tensor,'copy_',fail):
            with self.assertRaisesRegex(RuntimeError,'TRANSFER_FAILED'):
                op.install()
        self.assertEqual((op.phase,op.attempted,op.written),('uncertain',3,2))
        for fn in (op.install,op.verify):
            with self.assertRaisesRegex(ValueError,'EP_SCALE_STATE'):
                fn()
        with torch.inference_mode():
            op,fields,_=self.write_fixture('mega_views')
            op.install()
            fields['cann_mega_moe_fused_w2_scale_list.1'][-1]+=1
            with self.assertRaisesRegex(ValueError,'EP_SCALE_READBACK'):
                op.verify()
            self.assertEqual(op.phase,'uncertain')
