"""Snapshot byte budgets are independent of placement and activation grants."""
from dataclasses import replace
import unittest

from fault_injection.b3.service_snapshot_budget import Region, inventory, fleet


M=1 << 20
W=(32*M,128*M)
S=(M,4*M)


def weight(size=9*M):
    return Region('w',17,size,'int8','bias',backing=size)


def trace(rank,device,inv=None):
    return dict(rank=rank,boot=f'b-{rank}',operation='transaction-7',host='h',
                device=str(device),inventory=inv or inventory([weight()],'weight',W),
                available=dict(host=20*M,device=10*M),
                temporary=dict(host=M,device=M))


class SnapshotBudget(unittest.TestCase):
    def test_declined_large_and_unreviewed_selected_scope(self):
        scopes=[(10,9*M,1_310_720,102.5),(10,18*M,1_310_720,192.5),
                (40,5*M,5*M,240)]
        for n,a,b,expected in scopes:
            sizes=[a]*n+[b]*(8 if n==40 else n)
            regions=[replace(weight(v),storage=i,label=str(i)) for i,v in enumerate(sizes)]
            p=inventory(regions,'weight',W)
            self.assertEqual(p['resident_bytes'],int(expected*M))
            self.assertEqual(p['logical'],len(sizes))
            self.assertEqual(p['within_scope'],expected<=128)
            if expected>128:
                self.assertEqual(p['gaps'],[dict(reason='SET_LIMIT',excess=int((expected-128)*M))])
        p=inventory([weight(32*M+1)],'weight',W)
        self.assertEqual(p['gaps'][0]['reason'],'OBJECT_LIMIT')
        self.assertTrue(inventory([weight(32*M)],'weight',W)['within_scope'])

    def test_encoding(self):
        for mode,dtype,limit in [('weight','int32',W),('weight','packed_w4',W),
                                 ('weight_scale','int64',S),('weight_scale','int8',S)]:
            p=inventory([replace(weight(M),encoding=dtype)],mode,limit)
            self.assertEqual(p['gaps'][0]['reason'],'ENCODING')

    def test_storage_union_never_authorizes_alias(self):
        a=weight()
        b=replace(a,label='replica')
        p=inventory([a,b],'weight',W)
        self.assertEqual(p['resident_bytes'],a.size)
        self.assertEqual(p['gaps'][0]['reason'],'ALIAS_NEEDS_READER_CLOSURE')
        p=inventory([replace(a,size=6*M),replace(b,offset=4*M,size=5*M)],'weight',W)
        self.assertEqual(p['resident_bytes'],9*M)
        self.assertEqual(p['gaps'][-1]['reason'],'DISTINCT_PHYSICAL_VIEWS')
        with self.assertRaisesRegex(ValueError,'BUDGET_REGION'):
            inventory([replace(a,offset=1)],'weight',W)

    def test_two_placements_never_dedup_across_workers(self):
        rows=[trace(7,2),trace(3,5)]
        p=fleet([7,3],rows)
        self.assertTrue(p['capacity_checked'])
        self.assertEqual(p['pools'][0]['resident'],18*M)
        rows[1]['available']['host']-=1
        self.assertEqual(fleet([7,3],rows)['gaps'][0]['excess'],1)
        rows[1]['host']='second'
        self.assertTrue(fleet([7,3],rows)['capacity_checked'])

    def test_derived_chip_snapshots_and_transient(self):
        s=replace(weight(M),encoding='float32',operation='gain')
        fields=[s,replace(s,storage=45,label='base',size=M//2,backing=M//2,encoding='bfloat16')]
        p=inventory(fields,'weight_scale',S)
        self.assertEqual(p['resident_bytes'],3*M//2)
        rows=[trace(0,0,p),trace(1,0,p)]
        rows[1]['available']['device']=5*M-1
        result=fleet([0,1],rows)
        self.assertEqual(result['gaps'][0],dict(reason='CAPACITY_EXCEEDED',pool='device',
                                               members=[0,1],excess=1))
        rows[1]['device']='1'
        self.assertTrue(fleet([0,1],rows)['capacity_checked'])
        rows[1]['available']['host']=None
        self.assertEqual(fleet([0,1],rows)['gaps'][0]['reason'],'CAPACITY_UNKNOWN')
        rows[1]['temporary']['device']=-1
        self.assertEqual(len(fleet([0,1],rows)['gaps']),2)

    def test_missing_or_stale_receipt(self):
        rows=[trace(1,2),trace(3,5)]
        for members in ([3,1],[1,3,4],[1,1]):
            with self.assertRaisesRegex(ValueError,'ROSTER'):
                fleet(members,rows)
        for key,value in [('boot','b-1'),('operation','yesterday')]:
            with self.assertRaises(ValueError):
                fleet([1,3],[rows[0],dict(rows[1],**{key:value})])

class CapacityInputs(unittest.TestCase):
    def test_cgroup_v1_v2_and_malformed(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from fault_injection.b3.service_snapshot_budget import host_available
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            info=root/'meminfo'
            info.write_text('MemAvailable: 30 kB')
            self.assertEqual(host_available(info,root),30*1024)
            (root/'memory.max').write_text('max')
            self.assertEqual(host_available(info,root),30*1024)
            (root/'memory.max').write_text('40960')
            self.assertIsNone(host_available(info,root))
            (root/'memory.current').write_text('20480')
            self.assertEqual(host_available(info,root),20*1024)
            v1=root/'memory'
            v1.mkdir()
            (v1/'memory.limit_in_bytes').write_text('10000')
            (v1/'memory.usage_in_bytes').write_text('6000')
            self.assertEqual(host_available(info,root),4000)
            (v1/'memory.usage_in_bytes').write_text('11000')
            self.assertEqual(host_available(info,root),0)
            info.write_text('MemAvailable: 30 MB')
            self.assertIsNone(host_available(info,root))

    def test_rank_scratch_is_never_shared(self):
        from fault_injection.b3.service_snapshot_budget import transient
        rows=[trace(1,0),trace(2,1)]
        for row in rows:
            row['temporary']=transient('weight',9*M)
            row['available']['host']=300*M
        self.assertEqual(fleet([1,2],rows)['gaps'][0]['excess'],6*M)
        self.assertGreater(transient('weight_scale',M)['device'],M)

    def test_device_sample_rejects_unknown_capacity_and_foreign_devices(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import torch
        from fault_injection.b3 import service_snapshot_budget as b
        class Npu:
            type='npu'
            index=2

            def __str__(self):
                return 'npu:2'

        device=Npu()
        mock=SimpleNamespace(current_device=lambda:2,mem_get_info=lambda:(10*M,80*M))
        inv=inventory([weight()],'weight',W)
        with patch.object(torch,'npu',mock,create=True),patch.object(b,'host_available',return_value=512*M) as host:
            with self.assertRaisesRegex(ValueError,'QMM_READBACK_SIZES'):
                b.sample(inv,device)
            inv['readback_bytes']={'p.weight':inv['largest_bytes']}
            receipt=b.sample(inv,device)
            self.assertEqual(receipt['device'],'npu:2')
            self.assertEqual(receipt['available'],dict(host=512*M,device=10*M))
            host.return_value=None
            with self.assertRaisesRegex(ValueError,'HOST'):
                b.sample(inv,device)
            mock.mem_get_info=lambda:(81*M,80*M)
            with self.assertRaisesRegex(ValueError,'HBM'):
                b.sample(inv,device)
            mock.current_device=lambda:5
            with self.assertRaisesRegex(ValueError,'DEVICE'):
                b.sample(inv,device)
