"""External model.1, two ordered TP groups, eight cycles, original CLI/registry replay.

Mock the transport and device. The sender from each real CPU fixture is the
other member's input. No synthetic witness for a different role or native ELF.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys
import threading
import unittest

import torch

# Keep the installed class shared across Worker calls in isolated sys.modules.
from fault_injection.b3 import service_text_plan
from tools.service_validation import paired_head,paired_accept
import test_head_replica as head
import test_head_execution as fx
import test_declared_service
from test_paired_text_io import cli
import test_paired_text_io as transport
from test_text_replica import MockCore
from dcatpfi_tools import service_dedicated_worker as worker


def instance():
    class Unified(fx.TestHeadExecution):
        def setUp(self):
            fixture=test_declared_service.Declared()
            self.addCleanup(fixture.doCleanups)
            fixture.setUp()
            original=MockCore.worker
            def pinned(*args):
                record=original(*args)
                if 'identity' in record:
                    record['identity']['model_release']=self.release
                return record
            self.release=fixture.select(fixture.doc).receipt
            self.state=threading.local()
            self.pool=self.enterContext(ThreadPoolExecutor(max_workers=2))
            def gather(processor,logits):
                context=self.state
                self.assertEqual(processor.i,context.member)
                context.sent[processor.i]=logits
                context.gate.wait(timeout=12)
                return torch.cat(context.sent,dim=1)
            self.enterContext(patch.object(head.Processor,'_gather_logits',gather))
            self.enterContext(patch.dict(os.environ,DCAT_HEAD_DELIVERY_SAMPLE='1'))
            with patch.object(MockCore,'worker',pinned):
                super().setUp()

        def configure(self,c):
            names=super().configure(c,declared=True)
            self.view['model_release']=self.release
            return names

        def local(self,rank,method,stage,data):
            host=self.hosts[rank]
            if not hasattr(host,'_dcat_head'):
                host._dcat_combined_mode=True
                host._dcat_combined_names=worker.scope()
                host._dcat_head=host._dcat_text
                del host._dcat_text
            # Only supply tensor fixtures for these four paths. The other 29
            # keep their names in the catalogue but have no fake write witness.
            if stage=='resolve':
                names=set(self.names)
                subset=[n for n in data['names'] if n in names]
                if subset:
                    row=super().local(rank,method,stage,dict(data,names=subset))
                else:
                    row=dict(rank=rank,boot=host._dcat_service_identity['boot'],sites={})
                row['sites'].update({n:dict(reason='FIXTURE_NO_BINDING') for n in data['names'] if n not in names})
                return row
            return super().local(rank,method,stage,data)

        def drive(self,i,key,data):
            e=self.answers%len(self.groups)
            ranks=self.groups[e]
            runners=[self.hosts[r].model_runner for r in ranks]
            modules=dict(runners[0].loaded)
            axis='vllm.distributed.parallel_state'
            groups=[r.loaded[axis].get_tp_group() for r in runners]
            modules[axis]=SimpleNamespace(get_tp_group=lambda:groups[self.state.member])
            def sample(k):
                self.state.member=k
                self.state.gate=gate
                self.state.sent=sent
                b=head.batch(e,slots=(31,),sequence=key)
                if step:
                    b.num_computed_prefill_tokens_np=[3]
                    b.num_scheduled_tokens=[1]
                    b.query_start_loc_np=[0,1]
                    b.logits_indices=torch.tensor([0])
                    b.positions=torch.tensor([2+step])
                with torch.inference_mode():
                    runners[k].sample(torch.ones(1,512,dtype=torch.bfloat16),b)
            with patch.dict(sys.modules,modules):
                for step in range(data['max_tokens']):
                    gate=threading.Barrier(len(ranks))
                    sent=[None]*len(ranks)
                    list(self.pool.map(sample,range(len(ranks))))
            return 3
    return Unified()


class DeclaredHead(unittest.TestCase):
    install=transport.Collect.install
    command=transport.Collect.command
    answer=transport.Collect.answer
    collect=transport.Collect.collect

    def test_dual_entry(self):
        self.install(instance)
        self.assertNotIn('DCAT_DEDICATED_TASK',os.environ)
        self.assertEqual(len(worker.scope()),33)
        self.assertEqual(self.case.release['source'],'external')
        generations=[]
        for name in self.case.names:
            self.cfg=self.case.variant(name)
            for program in ('dcat','dcatpfi-registry'):
                cycle=self.collect(program)
                self.assertTrue(cycle['state_restored'] and cycle['triggered'])
                self.assertEqual(cycle['sampled_peer_delivery'],'matched')
                self.assertEqual(cycle['changed_all_workers'],name!=head.h.VOCAB_NAME)
                generations.append(cycle['generation'])
                for host in self.case.hosts.values():
                    self.assertIsInstance(host._dcat_binding,service_text_plan.TextSession)
                    self.assertIsNone(host._dcat_binding.key)
                self.assertTrue(all(torch.equal(v,r.head.weight)
                                    for v,r in zip(self.case.before,self.case.case.runners,strict=True)))
            records=cli.paired_commands.commands.records(set(cli.service_public_names()))
            both=cli.replay(self.out,records=records,**self.cfg)
            proof=both['vocabulary']
            self.assertTrue(both['raw_verified'] and proof['required_entries_observed'])
            self.assertFalse(proof['missing'] or proof['kernel_overflow_proven']
                             or both['field_elf_proven'] or both['qualification_granted'])
            self.assertEqual([g['members'] for g in proof['groups']],list(map(list,self.case.case.owners.tp)))
            for g in proof['groups']:
                left,right=g['shards']
                self.assertEqual(left['columns'][1],right['columns'][0])
                if name==head.h.VOCAB_NAME:
                    self.assertEqual([left['undo_bytes'],right['undo_bytes']],[3*512*2,0])
                if name==head.h.NONFINITE_NAME:
                    self.assertEqual(right['inf_column'],right['columns'][0])
                if name==head.h.RANGE_NAME:
                    self.assertEqual(right['weight_backing_bytes'],16*512*2)
            # Successful execution by itself cannot close either peer's gap.
            def verdict(change):
                first,last=both['cycles']
                return paired_head.dual_evidence(name,[first,dict(last,**change)],self.case.case.owners.tp)
            for change in (dict(sampled_peer_delivery='unobserved'),dict(both_groups_consumed=False),
                           dict(continued=False),dict(state_restored=False)):
                result=verdict(change)
                self.assertFalse(result['required_entries_observed'])
                self.assertEqual(list(result['missing']),['dcatpfi-registry'])
            if name==head.h.ORDER_NAME:
                self.assertFalse(verdict(dict(order_demonstrated=False))['required_entries_observed'])
            with self.assertRaisesRegex(ValueError,'HEAD_ENTRY_TEAMS'):
                groups=deepcopy(both['cycles'][1]['vocabulary_groups'])
                groups[1]['members'].reverse()
                verdict(dict(vocabulary_groups=groups))
            def damaged(suffix,mutate):
                def source(tag):
                    receipt=cli.read_record(self.out/(tag+'.json'))
                    if tag=='cfe-'+self.cfg['public'].split('.')[-1]+suffix:
                        mutate(receipt)
                    return receipt
                cli.paired_q4.review(source,**self.cfg)
            def corrupt_peer(receipt):
                packet=next(r['value']['report']['replica_axis']['delivery_sample']
                            for r in receipt['ranks'] if 'delivery_sample' in r['value']['report']['replica_axis'])
                col=1-packet['members'].index(packet['rank'])
                packet['received'][col]='0'*64
            with self.assertRaisesRegex(ValueError,'HEAD_PEER_DELIVERY'):
                damaged('-query-0',corrupt_peer)
            with self.assertRaises(ValueError):
                damaged('-clean',lambda r:r['evidence']['applied'].pop())
            with self.assertRaises(ValueError):
                damaged('-clean',lambda r:r['evidence']['applied'][-1].update(bytes_verified=False))
            with self.assertRaises(ValueError):
                damaged('-query-0',lambda r:r['ranks'][0].update(boot='f'*32))
        self.assertEqual(generations,sorted(set(generations)))
        self.assertEqual(len(generations),8)
        self.assertEqual(self.commands.count('export-cfe'),1)
        self.assertFalse((self.root/'isolated').exists())

    def test_public_failure_detail(self):
        message='HEAD_PEER_DELIVERY:15->7'
        report=lambda label:paired_accept.failure('audit',ValueError(label))['reason']
        self.assertEqual(report(message),message)
        self.assertIsNone(report(message+' sensitive detail'))
