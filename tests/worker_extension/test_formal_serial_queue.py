"""Host queue tests exercise complete submission contexts, without request IDs."""
import threading,unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock
from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig

class SerialQueue(unittest.TestCase):
    def client(self,batch=False):
        c=ProductClient(Mock(),FaultConfig('quant','batch_shared_scale') if batch else FaultConfig(18,'api_half'),profile='test',operator='trusted',run_canary=Mock(),drain=Mock())
        c.enabled=True
        return c

    def pair(self,c,concurrent):
        entered=threading.Event();release=threading.Event();second=threading.Event();order=[];errors=[]
        def run(name):
            try:
                with c.request():
                    order.append(name+'-start')
                    if name=='first':
                        entered.set()
                        if not release.wait(2):raise TimeoutError('test release')
                    else:second.set()
                    order.append(name+'-end')
            except BaseException as e:errors.append(e)
        a=threading.Thread(target=run,args=('first',));b=threading.Thread(target=run,args=('second',))
        a.start();self.assertTrue(entered.wait(2));b.start()
        try:self.assertEqual(second.wait(.1),concurrent)
        finally:release.set();a.join(2);b.join(2)
        self.assertFalse(a.is_alive() or b.is_alive());self.assertFalse(errors)
        return order

    def test_two_requests_queue_and_clean_sees_completed_readers(self):
        c=self.client();order=self.pair(c,False)
        self.assertEqual(order,['first-start','first-end','second-start','second-end'])
        self.assertIsNone(c.model_failure);self.assertTrue(c.readiness()['ready'])
        def clean():
            self.assertEqual(len(order),4)
            return {'recovery':{'restored':True,'resources_zero':True,'canary_exact':True}}
        c._disable=clean
        self.assertTrue(c.disable()['recovery']['restored'])
        c.executor.collective_rpc.assert_not_called()

    def test_batch_keeps_real_concurrent_submission(self):
        c=self.client(True);order=self.pair(c,True)
        self.assertLess(order.index('second-start'),order.index('first-end'))
        self.assertIsNone(c.model_failure)

    def test_failed_first_request_refuses_queued_reader_after_quarantine(self):
        c=self.client()
        with self.assertRaises(RuntimeError):
            with c.request():raise RuntimeError('backend failed')
        with self.assertRaisesRegex(ValueError,'RECOVERY_REQUIRED'):
            with c.request():self.fail('second backend must not run')
