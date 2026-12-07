import ctypes
import sys
import threading
import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.engines.native_regions import NativeRegions
from fault_injection.engines.region_lease import identity
from fault_injection.b3.native_lease_observer import NativeLeaseCalls
from fault_injection.b3.contract_observer import ReadonlyObserver
from fault_injection.b3.native import owned_copy,complete_copy


class Event:
    def record(self,stream):self.stream=stream
    def synchronize(self):pass


def native():
    n=NativeRegions.__new__(NativeRegions)
    n.owner_text='owner';n.owner=17;n.generation=1;n.thread=threading.get_ident();n.active={};n.serial=0
    n._failure_state=None;n._validate=identity
    stream=types.SimpleNamespace(npu_stream=42);n._stream=lambda:stream
    regions={}
    def call(name,*args):
        if name=='dcat_pw_open_stream_v2':
            address,size=args[:2];handle=len(regions)+1
            regions[handle]=(address,size,ctypes.string_at(address,size));args[-1]._obj.value=handle
        elif name=='dcat_pw_copy_region_v2':
            dst,src=regions[args[0]],regions[args[1]];ctypes.memmove(dst[0],src[0],dst[1]);args[-1]._obj.value=dst[1]//2
        elif name=='dcat_pw_apply':
            assert args[3]==5
            address,size,_=regions[args[0]]
            for i in args[4]:
                assert 0<=i<size//2;ctypes.memset(address+i*2,0,2)
            args[-1]._obj.value=args[5]
        elif name=='dcat_pw_restore':
            address,size,saved=regions[args[0]];ctypes.memmove(address,saved,size)
        elif name=='dcat_pw_release':del regions[args[0]]
        else:raise AssertionError(name)
    n._call=call;return n


class LeaseObserverTests(unittest.TestCase):
    def exercise(self,mutate=False,missing=False):
        n=native();r=types.SimpleNamespace(native=n,in_step=True,owner='owner',generation=1,sequence=3,request_ids=['p'])
        o=ReadonlyObserver(torch.nn.Module(),types.SimpleNamespace(),rank=0)
        o.local.depth=1;o.local.frame=4
        calls=NativeLeaseCalls(o,r,NativeRegions)
        value=torch.ones(2,8,dtype=torch.bfloat16);source=torch.full_like(value,2);before=value.clone()
        with patch.object(torch,'npu',types.SimpleNamespace(Event=Event),create=True):
            self.assertIsNone(sys.getprofile());sys.setprofile(calls.profile)
            try:
                pairs=owned_copy(n,value,source)
                read=value.clone()
                if mutate:ctypes.memset(value.data_ptr(),0,2)
                if not missing:complete_copy(n,pairs)
            finally:sys.setprofile(None)
        calls.close_frame()
        return o,calls,value,before,read
    def test_real_region_methods_copy_consume_restore_observed(self):
        o,c,value,before,read=self.exercise()
        self.assertEqual(o.errors,[]);self.assertFalse(c.leases)
        self.assertTrue(torch.equal(value,before));self.assertTrue(torch.equal(read,torch.full_like(read,2)))
        self.assertEqual([e['method'] for e in o.events],['acquire','acquire','copy','consumed','restore','restore'])
        self.assertTrue(all(e['runtime_sequence']==3 and e['frame']==4 for e in o.events))
    def test_intervening_bytes_fail_even_without_torch_version_increment(self):
        # The underlying ABI itself writes without incrementing a Tensor version;
        # the observer must also verify bytes, not infer safety from a version.
        o,*_=self.exercise(mutate=True)
        self.assertTrue(any('INTERVENING_BYTES' in s for s in o.errors))
    def test_missing_consumer_and_restore_remain_incomplete(self):
        o,c,*_=self.exercise(missing=True)
        self.assertIn('NATIVE_LEASE:INCOMPLETE_FRAME',o.errors);self.assertTrue(c.leases)


if __name__=='__main__':unittest.main()
