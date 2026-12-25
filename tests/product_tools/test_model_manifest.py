"""Installed single-model profiles and the non-authorizing CPU lifecycle."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from dcatpfi_tools import service_install

from fault_injection.b3 import service_model_manifest as manifest
from fault_injection.b3 import service_projection_binding as binding
from fault_injection.b3 import service_projection_plan as plans
from fault_injection.b3.service_reader_bindings import reader_for
from fault_injection.b3.service_snapshot_ownership import Owners
from fault_injection.b3.service_composite import CompositePlan, CompositeSession
from fault_injection.b3.service_combined_scope import physical_branches
from test_service_composite import Binding, Policy
from test_projection_manifest import release, selected_fixture


def lab(folder,single=False):
    """A new model with different axes and named roles using known linear adapters."""
    source=manifest.builtin('v41')
    roles=[('entry','query',[0,2],'input.project')]
    if not single:
        roles.extend([('expand','shared_gate_up',[1],'mlp.expand'),
                      ('exit','shared_down',[1],'mlp.reduce')])
    keys={}
    for name in ('config.json','quant_model_description.json'):
        raw=manifest.encode({'family':'lab','file':name})
        (folder/name).write_bytes(raw)
        keys[name]=sha256(raw).hexdigest()
    geometry={k:2 for k in plans.COMMON}
    geometry['num_hidden_layers']=3
    families={f['role']:f for f in source['projection']['families']}
    plan=dict(model='lab',scope='reference',geometry=geometry,metadata=keys,sharing=None,
              families=[],binding_groups=[])
    paths=dict(roots=['body.blocks'],capabilities={},suffixes={})
    for alias,cap,layers,path in roles:
        f=families[cap]
        plan['families'].append(dict(role=alias,layers=layers,**{k:f[k] for k in ('format','partition','readers')}))
        plan['binding_groups'].append(dict(adapter=cap,roles=[alias],formats=[f['format']]))
        paths['capabilities'][alias]=cap
        paths['suffixes'][alias]=path
    if not single:
        # Two logical consumers refer to a single physical input projection.
        plan['families'].insert(1,dict(plan['families'][0],role='reference'))
        plan['binding_groups'][0]['roles'].append('reference')
        plan['sharing']=dict(same_writer=[['entry','reference']])
        paths['capabilities']['reference']='query'
        paths['suffixes']['reference']=paths['suffixes']['entry']
    return dict(source,profile='lab',projection=plan,layer_roles=None,paths=paths,
                identity=[dict(outer='lab',text='lab_text',architecture='LabModel',config_class=None)],
                readers=dict(quantized_product='npu_quant_matmul'))



def roster(profile,width=2):
    teams=tuple(tuple(range(i,4*width,4)) for i in (3,1))
    ranks=sum(teams,())
    ep=tuple(reversed(ranks))
    boots=tuple('worker-'+str(r) for r in ranks)
    workers=tuple(range(width))*len(teams)
    owners=Owners('cpu',teams,ep,boots,ep,workers)
    software=service_install.installed_files()['sha256']
    identities=[]
    for i,rank in enumerate(ranks):
        engine,local=divmod(i,width)
        replica=dict(engine=engine,rank=rank,worker_rank=local,world=list(ep),ep=list(ep),run=owners.service,
                     dp=[t[local] for t in teams],tp=list(teams[engine]))
        identities.append(dict(rank=rank,boot=boots[i],tp=replica['tp'],ep=replica['ep'],replica=replica,
                               profile=profile,software=dict(sha256=software)))
    owners.verify_identities(identities)
    return owners,identities


def read(path,doc):
    data=manifest.encode(doc)
    path.write_bytes(data)
    return manifest.load_external(path,profile=doc['profile'],expected_sha256=sha256(data).hexdigest())


class Profiles(unittest.TestCase):
    def setUp(self):
        work=TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base=Path(work.name)
        self.model=self.base/'model'
        self.model.mkdir()
        self.file=self.base/'one.json'
        if Path(plans.__file__).resolve().parents[2]==Path(__file__).resolve().parents[2]:
            from test_projection_manifest_cli import resource
            self.enterContext(patch.object(service_install,'installed_files',return_value=dict(sha256='f'*64)))
            self.enterContext(patch.object(plans,'checked_resource',side_effect=resource))
            self.enterContext(patch.object(plans,'installed',side_effect=release))

    def test_builtin_external_equivalence(self):
        for profile,width in (('q4',2),('v41',8)):
            default=manifest.load_builtin(profile)
            external=read(self.file,manifest.builtin(profile))
            self.assertEqual(default.digest,external.digest)
            self.assertNotEqual(default.source,external.source)
            owners,ids=roster(profile,width)
            runner,_=selected_fixture(default,self.model)
            records=[]
            # The actual small checkpoint files are absent from the CPU model.
            # Test the real digest check separately below with the lab model.
            with patch.object(binding,'artifacts') as files:
                for who in ids:
                    a=binding.bind_selected(runner,who,who['boot'],default)
                    b=binding.bind(runner,who,who['boot'],selection=external)
                    left=manifest.inventory(a,runner,who,default)
                    right=manifest.inventory(b,runner,who,external)
                    self.assertEqual(left['inventory']['binding'],right['inventory']['binding'])
                    self.assertEqual(left['inventory']['records'],right['inventory']['records'])
                    self.assertEqual(right['inventory']['declared'],60 if profile=='q4' else 168)
                    records.append(right)
                self.assertEqual(files.call_count,len(ids)*2)
            group=manifest.review(external,owners,records,identities=ids)
            self.assertEqual(len(group.roles),2 if profile=='q4' else 5)
            with self.assertRaisesRegex(ValueError,'RELEASE_MISMATCH'):
                manifest.review(default,owners,records,identities=ids)
            self.assertEqual(reader_for('read_normalized_query',profile,selection=external),
                             reader_for('read_normalized_query',profile))
            with self.assertRaisesRegex(ValueError,'MODEL_FOR_READER'):
                reader_for('read_normalized_query','other',selection=external)

    def test_explicit_release_is_not_optional(self):
        doc=lab(self.model)
        missing='2'*64
        with self.assertRaisesRegex(ValueError,'FILE'):
            manifest.load_external(self.file,profile='lab',expected_sha256=missing)
        selection=read(self.file,doc)
        for profile,digest in [('lab',missing),('q4',selection.digest),('lab',None)]:
            with self.assertRaises(ValueError):
                manifest.load_external(self.file,profile=profile,expected_sha256=digest)
        raw=self.file.read_bytes().replace(b'"revision":1',b'"revision":1,"revision":1')
        self.file.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'DUPLICATE_KEY'):
            manifest.load_external(self.file,profile='lab',expected_sha256=sha256(raw).hexdigest())
        for path,value in (
            (('access',),'enabled'),(('handler',),'math.sin'),(('requires','min_api'),2),
            (('recovery',),'skip'),(('contracts',0,'version'),'0'),
            (('paths','roots'),['..']), (('paths','suffixes','entry'),'__class__.foo'),
            (('projection','binding_groups',0,'adapter'),'other'),
            (('paths','capabilities','entry'),'experts'),
            (('projection','families',0,'readers'),['unknown']),
            (('identity',),doc['identity']*2),(('identity',),manifest.builtin('q4')['identity'])):
            with self.subTest(path=path):
                bad=deepcopy(doc)
                ptr=bad
                for key in path[:-1]:
                    ptr=ptr[key]
                ptr[path[-1]]=value
                with self.assertRaises(ValueError):
                    read(self.file,bad)

    def test_rejected_binding_cannot_be_hidden_by_summary_counts(self):
        selected=read(self.file,lab(self.model))
        owners,ids=roster('lab')
        runner,_=selected_fixture(selected,self.model)
        del runner.model.body.blocks[1].mlp.expand
        records=[]
        for who in ids:
            cache=binding.bind_selected(runner,who,who['boot'],selected)
            row=manifest.inventory(cache,runner,who,selected)
            inv=row['inventory']
            self.assertEqual(inv['referenced'],inv['declared']-1)
            inv['referenced']=inv['declared']
            records.append(row)
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):
            manifest.review(selected,owners,records,identities=ids)

    def test_release_change_and_group_drift(self):
        doc=lab(self.model)
        selection=read(self.file,doc)
        owners,ids=roster('lab')
        runner,_=selected_fixture(selection,self.model)
        def collect(s,who):
            cache=binding.bind_selected(runner,who,who['boot'],s)
            return manifest.inventory(cache,runner,who,s)
        cache=binding.bind_selected(runner,ids[0],ids[0]['boot'],selection)
        records=[collect(selection,who) for who in ids]
        mismatch=deepcopy(ids)
        mismatch[-1]['software']['sha256']='1'*64
        with self.assertRaisesRegex(ValueError,'SOFTWARE'):
            manifest.review(selection,owners,records[:3]+[collect(selection,mismatch[-1])],identities=mismatch)
        new=read(self.file,dict(doc,revision=2))
        # No file access on a live generation. The new selection cannot
        # replace its owner even if all the local objects are the same.
        self.assertEqual(records[0]['inventory']['binding'],
                         manifest.inventory(cache,runner,ids[0],selection)['inventory']['binding'])
        with self.assertRaisesRegex(ValueError,'SELECTION_DRIFT'):
            manifest.inventory(cache,runner,ids[0],new)
        self.assertTrue(cache.revoked)
        for mutated in (records[:-1],records[::-1],records[:3]+[collect(new,ids[3])],
                        records[:3]+[dict(records[3],boot='old')],records[:3]+[dict(records[3],run='other')],
                        records[:3]+[dict(records[3],inventory=records[0]['inventory'])]):
            with self.assertRaises(ValueError):
                manifest.review(selection,owners,mutated,identities=ids)
        with patch.object(runner.vllm_config.model_config.hf_text_config,'model_type','other'):
            with self.assertRaisesRegex(ValueError,'MODEL_IDENTITY'):
                collect(selection,ids[0])
        (self.model/'config.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'METADATA_DRIFT'):
            collect(selection,ids[0])


    def test_third_model_from_file_to_composite_and_clean(self):
        from fault_injection.b3.service_projection_events import Edge, ProductionStep
        from fault_injection.b3.service_worker import RECIPES
        from fault_injection.b3.quant_squeeze import Span
        from test_projection_events import dq,qmm
        name='b3.row9.quant_saturation'
        spec=RECIPES[name]

        class LinearFixture(Binding):
            """CPU shim at the call boundary. The installed primitive handles the operands."""
            def run(self,modules,x):
                if self.key is None:
                    codes,factors=dq(x)
                    return [qmm(codes,m.weight,m.weight_scale,pertoken_scale=factors)
                            for m in modules.values()]
                assert self.key[-1]==name
                production=ProductionStep(spec,modules)
                outputs=[]
                for path,module in modules.items():
                    codes,factors=production.produce(x,dq(x),(Span('seq',0,len(x)),),
                                                      (Edge(path,module,len(x)),),1)
                    outputs.append(production.consume(path,1,qmm,codes,module.weight,
                                                       module.weight_scale,pertoken_scale=factors))
                self.report=production.finish()
                return outputs

            def snapshot(self):
                return dict(super().audit(),events=self.report['events'])

        for single in (True,False):
            with self.subTest(single=single):
                doc=lab(self.model,single)
                selection=read(self.file,doc)
                owners,identities=roster('lab')
                records=[]
                workers=[]
                for who in identities:
                    runner,_=selected_fixture(selection,self.model)
                    cache=binding.bind(runner,who,who['boot'],selection=selection)
                    records.append(manifest.inventory(cache,runner,who,selection))
                    workers.append(cache)
                service=manifest.review(selection,owners,records,identities=identities)
                self.assertEqual(len(service.roles),1 if single else 3)
                data=torch.tensor([[1.,-.21],[2.,.19]])
                reports=[]
                for cache,who in zip(workers,identities,strict=True):
                    calls=[]
                    agents={k:LinearFixture(k,calls,False) for k in service.roles}
                    branches=physical_branches(cache,agents)
                    self.assertEqual(len(branches[0].writers),2)
                    self.assertEqual(len(branches[0].readers),4 if single else 8)
                    policy=Policy()
                    policy.roles=service.roles
                    # Fixture policy only. The review plan cannot grant real writes.
                    self.assertEqual(service.policy,'read_only')
                    session=CompositeSession(CompositePlan.resolve(name,who,branches,policy),calls)
                    def run():
                        return [y for s in branches for y in s.binding.run(
                            {path:cache.model.get_submodule(path) for _,path in s.writers},data)]
                    before=run()
                    stamp=dict(service=owners.service,owner='cpu-fixture',generation=1)
                    for action in ('enable','disable'):
                        for stage in ('drained','applied'):
                            session.step(stage,dict(stamp,action=action),name,operation=action)
                        if action=='enable':
                            during=run()
                            self.assertEqual(len(during),2 if single else 4)
                            self.assertTrue(all(not torch.equal(a,b) for a,b in zip(before,during,strict=True)))
                            record=session.status()
                            self.assertEqual(sum(b['events']['readers'] for b in record['branches'].values()),
                                             len(before))
                            reports.append(record)
                    self.assertTrue(session.audit()['restored'])
                    self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,run(),strict=True)))
                service.check(reports,'LAB_BRANCHES')
                self.assertEqual(service,manifest.review(selection,owners,deepcopy(records),identities=identities))
                reports[-1]['branches'].pop(service.roles[0])
                with self.assertRaisesRegex(ValueError,'LAB_BRANCHES'):
                    service.check(reports,'LAB_BRANCHES')

    def test_reference_norm_and_projection_share_one_read_only_manifest(self):
        from fault_injection.b3.service_composite import BranchSpec
        from fault_injection.b3.service_position_ops import normalized_operand
        from fault_injection.b3.quant_squeeze import Span

        class Norm(torch.nn.Module):
            def forward(self,x):
                return x*.5

        class Rotary(torch.nn.Module):
            def forward(self,positions,query,key):
                return query.clone(),key

        doc=lab(self.model)
        axis=['attn','unused','attn']
        doc['readers']['read_normalized_query']='rotary_emb.forward'
        doc['layer_roles']=dict(root='body.blocks',axis=axis,layer_types=dict(attn='attention',unused='skip'),
                roles=dict(norm=dict(path='att.q_norm',family='attention',reader='rotary_emb.forward')))
        bad=deepcopy(doc)
        bad['layer_roles']['roles']['norm']['reader']='arbitrary.forward'
        with self.assertRaisesRegex(ValueError,'LAYER_READER'):
            read(self.file,bad)
        selection=read(self.file,doc)
        owners,ids=roster('lab')
        workers=[]
        records=[]
        for who in ids:
            runner,_=selected_fixture(selection,self.model)
            runner.vllm_config.model_config.hf_text_config.layer_types=axis.copy()
            rotary=Rotary()
            for index in (0,2):
                att=runner.model.body.blocks[index].att=torch.nn.Module()
                att.q_norm,att.rotary_emb=Norm(),rotary
            cache=binding.bind_selected(runner,who,who['boot'],selection)
            records.append(manifest.inventory(cache,runner,who,selection))
            self.assertFalse(records[-1]['inventory']['executable'])
            self.assertEqual([p.split('.')[2] for p,r in cache.reference_points],['0','2'])
            workers.append((runner,cache))
        service=manifest.review(selection,owners,records,identities=ids)
        self.assertEqual((service.policy,len(service.roles),service.roles[-1]),('read_only',4,'norm'))
        partial=deepcopy(records)
        partial[2]['inventory']['norm_candidates'].pop()
        with self.assertRaisesRegex(ValueError,'LAYER_POINT'):
            manifest.review(selection,owners,partial,identities=ids)

        name='b3.row18.norm_output'
        x=torch.tensor([[1.,-2.],[7.,8.]],dtype=torch.bfloat16)
        key=torch.ones_like(x)
        for who,(_,cache) in zip(ids,workers,strict=True):
            calls=[]
            points=cache.reference_points
            state=Binding('norm',calls,False)
            branch=BranchSpec('norm',state,tuple(id(p) for p,r,_,_ in points.values()),tuple(points))
            session=CompositeSession(CompositePlan.resolve(name,who,[branch],Policy()),calls)
            stamp=dict(service=owners.service,owner='cpu-fixture',generation=1)
            for action in ('enable','disable'):
                for stage in ('drained','applied'):
                    session.step(stage,dict(stamp,action=action),name,operation=action)
                for producer,reader,_,_ in points.values():
                    y=producer(x)
                    delivered=normalized_operand(y,(Span('seq',0,1),),'norm_output') if state.matches() else y
                    q,k=reader(torch.arange(2),delivered,key)
                    self.assertTrue(torch.equal(q[0],y[0]*(256 if action=='enable' else 1)))
                    self.assertTrue(torch.equal(q[1],y[1]))
                    self.assertTrue(torch.equal(y,x*.5))
                    self.assertIs(k,key)
            self.assertTrue(session.audit()['restored'])

        r,c=workers[0]
        r.model.body.blocks[0].att.rotary_emb=Rotary()
        with self.assertRaisesRegex(ValueError,'LAYER_POINT_DRIFT'):
            manifest.inventory(c,r,ids[0],selection)
        self.assertTrue(c.revoked)
        r,c=workers[1]
        r.vllm_config.model_config.hf_text_config.layer_types=['unused','attn','attn']
        with self.assertRaisesRegex(ValueError,'LAYER_AXIS_UNVERIFIED'):
            manifest.inventory(c,r,ids[1],selection)
        self.assertTrue(c.revoked)
        r,c=workers[2]
        r.model.body.blocks[2].att.q_norm=r.model.body.blocks[0].att.q_norm
        with self.assertRaisesRegex(ValueError,'LAYER_POINT_ALIAS'):
            binding.bind_selected(r,ids[2],ids[2]['boot'],selection)
