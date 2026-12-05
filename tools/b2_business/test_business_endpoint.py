import unittest
from tools.b2_business.business_endpoint import endpoint


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.ready=dict(product_sockets={'ordinary':'/ctl/o','persistent':'/ctl/p'},business_routes={
            'ordinary':dict(transport='DIRECT_VLLM_HTTP',endpoint='http://127.0.0.1:18947'),
            'persistent':dict(transport='HOST_UNIX_PROXY',endpoint='/run/inference.sock')})
    def resolve(self,name,endpoint=None):
        return dict(socket=('/run/'+endpoint+'.sock' if endpoint else self.ready['product_sockets'][name]),service=dict(endpoints={'inference':{}}))
    def test_mixed_service_ordinary_does_not_use_persistent_ingress(self):
        r=endpoint(self.ready,'ordinary',self.resolve)
        self.assertEqual(r['curl'],[]);self.assertEqual(r['audit'],'/run/inference.sock')
        self.assertEqual(r['url'],'http://127.0.0.1:18947/v1/completions')
    def test_persistent_uses_trusted_ingress(self):
        r=endpoint(self.ready,'persistent',self.resolve)
        self.assertEqual(r['curl'],['--unix-socket','/run/inference.sock'])
    def test_single_ingress_persistent_is_direct(self):
        self.ready.pop('business_routes')
        self.ready.update(inference_transport='DIRECT_VLLM_HTTP',business_api='http://127.0.0.1:18947')
        r=endpoint(self.ready,'persistent',self.resolve)
        self.assertEqual(r['curl'],[])
        self.assertEqual(r['transport'],'DIRECT_VLLM_HTTP')
    def test_stale_ready_and_unknown_routes_refuse(self):
        with self.assertRaisesRegex(ValueError,'GENERATION_MISMATCH'):
            endpoint(self.ready,'ordinary',lambda *a,**kw:dict(socket='/stale'))
        self.ready['business_routes']['ordinary']['transport']='guess'
        with self.assertRaisesRegex(ValueError,'UNKNOWN_BUSINESS'):
            endpoint(self.ready,'ordinary',self.resolve)


if __name__=='__main__':unittest.main()
