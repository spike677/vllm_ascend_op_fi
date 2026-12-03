import ctypes,subprocess,tempfile,unittest
from pathlib import Path
import torch
from fault_injection.engines.collective_quant_error import quantize_dequantize

class NativeQuantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();p=Path(cls.temp.name)/'quant.so'
        subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O2','-fno-fast-math','-DBLUE_QUANT_TEST_ONLY',str(Path(__file__).with_name('hccl_quant.cpp')),'-o',str(p)],check=True,capture_output=True)
        cls.lib=ctypes.CDLL(str(p));cls.fn=cls.lib.blue_quant_bf16
        cls.fn.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_float)]
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_bf16_exact_reference_and_count(self):
        generator=torch.Generator().manual_seed(42)
        for x in [torch.zeros(32,dtype=torch.bfloat16),torch.linspace(-127,127,1025).to(torch.bfloat16),torch.randn(512,13,generator=generator).to(torch.bfloat16)]:
            expected,m=quantize_dequantize(x);actual=x.clone();changed=ctypes.c_uint64();scale=ctypes.c_float()
            self.assertEqual(self.fn(actual.data_ptr(),actual.numel(),ctypes.byref(changed),ctypes.byref(scale)),0)
            self.assertTrue(torch.equal(actual.view(torch.uint8),expected.view(torch.uint8)))
            self.assertEqual(changed.value,m['changed_elements'])
    def test_nonfinite_refused_before_any_write(self):
        x=torch.tensor([1.,2.,float('inf')],dtype=torch.bfloat16);before=x.clone();c=ctypes.c_uint64();s=ctypes.c_float()
        self.assertEqual(self.fn(x.data_ptr(),x.numel(),ctypes.byref(c),ctypes.byref(s)),2)
        self.assertTrue(torch.equal(x,before))

    def test_full_cann91_interposer_build_without_devices(self):
        from build_native import build
        record=build(Path(self.temp.name)/'full',Path('/usr/local/Ascend/cann-9.1.0'))
        self.assertEqual(record['architecture'],'aarch64')
        self.assertGreater(record['library']['bytes'],0)
        self.assertEqual(set(record['dependencies']),{'libhccl.so','libascendcl.so'})

if __name__=='__main__':unittest.main()
