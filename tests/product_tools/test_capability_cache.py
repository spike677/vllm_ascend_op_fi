import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from dcatpfi_tools.capability_cache import CapabilityCache,DisplayExecutor,live_identity
from dcatpfi_tools.reference_host.session import ReferenceSession


class Executor:
    def __init__(self):self.calls=[]
    def collective_rpc(self,method,**kw):
        self.calls.append((method,kw))
        return [dict(status='CAPABILITIES',quarantined=False,worker={'rank':i}) for i in (0,1)]


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.raw=Executor();self.ex=DisplayExecutor(self.raw)
        self.identity=dict(worker='generation1',registry='a'*64,model='b'*64)
        self.cache=CapabilityCache(self.ex,lambda:copy.deepcopy(self.identity));self.loads=0
    def load(self):
        self.loads+=1;self.ex.collective_rpc('demoncat_capabilities')
        return [dict(status='PRODUCT_CANDIDATE',mechanism='x',mode='PRODUCT_REGISTERED',product_qualified=True,range={},registration_sha256='c'*64)]
    def test_startup_shares_only_directory_rpc(self):
        self.cache.warm({'a':SimpleNamespace(capabilities=self.load),'b':SimpleNamespace(capabilities=self.load)})
        self.assertEqual(self.loads,2);self.assertEqual(len(self.raw.calls),1)
        self.ex.collective_rpc('demoncat_capabilities');self.ex.collective_rpc('demoncat_capabilities')
        self.assertEqual(len(self.raw.calls),3)
    def test_static_cache_returns_independent_copies(self):
        first=self.cache.get('x',self.load);first[0]['range']['max_tokens']=999
        self.assertEqual(self.cache.get('x',self.load)[0]['range'],{});self.assertEqual(self.loads,1)
    def test_restart_registry_and_identity_drift_invalidate(self):
        for field in ('worker','registry','model'):
            self.cache.get('x',self.load);prior=self.loads
            self.identity[field]+='changed';self.cache.get('x',self.load)
            self.assertEqual(self.loads,prior+1)
        self.assertEqual(self.cache.invalidations,3)
    def test_unavailable_identity_never_serves_old_result(self):
        self.cache.get('x',self.load)
        self.cache.identity=lambda:(_ for _ in ()).throw(ValueError('RANK_MISSING'))
        with self.assertRaisesRegex(ValueError,'RANK_MISSING'):self.cache.get('x',self.load)
        self.assertEqual(self.cache.rows,{})
    def test_drift_during_validation_discards_result(self):
        def drifting():self.identity['worker']='generation2';return self.load()
        with self.assertRaisesRegex(ValueError,'CHANGED_DURING'):self.cache.get('x',drifting)
        self.assertEqual(self.cache.rows,{})
    def test_inject_never_uses_display_cache(self):
        client=SimpleNamespace(capabilities=self.load,bound=False,recovery=None,
            enable=lambda:(_ for _ in ()).throw(ValueError('LIVE_ADMISSION_REFUSED')))
        session=ReferenceSession({'x':client},authorize_operator=lambda p,a:p==0,capability_cache=self.cache)
        request=dict(schema='demoncat.product.cli.v1',action='list')
        self.assertEqual(session.dispatch(request,principal=0)['exit_code'],0)
        self.assertEqual(session.dispatch(request,principal=0)['exit_code'],0);self.assertEqual(self.loads,1)
        result=session.dispatch(dict(request,action='enable',mechanism='x'),principal=0)
        self.assertEqual(result['exit_code'],4);self.assertIn('LIVE_ADMISSION_REFUSED',result['error'])
        self.assertEqual(self.loads,2);self.assertEqual(len(self.raw.calls),2)
    def test_list_authorization_and_schema_preserved(self):
        session=ReferenceSession({'x':SimpleNamespace(capabilities=self.load)},authorize_operator=lambda p,a:p==0,capability_cache=self.cache)
        request=dict(schema='demoncat.product.cli.v1',action='list')
        self.assertEqual(session.dispatch(request,principal=1)['exit_code'],4)
        self.assertEqual(session.dispatch(dict(request,mechanism='x'),principal=0)['exit_code'],4)
        self.assertEqual(self.loads,0)
    def test_failed_directory_is_not_memoized(self):
        self.raw.collective_rpc=lambda *a,**kw:[dict(status='REFUSED')]
        with self.assertRaisesRegex(ValueError,'NOT_READY'):
            with self.ex.static_reads():self.ex.collective_rpc('demoncat_capabilities')
        self.assertIsNone(self.ex.local.memo)
    def test_live_identity_missing_rank_and_registry_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'registry.json';path.write_text('{}');digest=hashlib.sha256(path.read_bytes()).hexdigest()
            rows={'demoncat_worker_identity':[dict(status='WORKER_IDENTIFIED',quarantined=False,worker=dict(rank=i,process_start_identity='p'+str(i),worker_start_identity='w'+str(i),model_instance_id='m')) for i in (0,1)],
                'demoncat_deployment_control':[dict(rank=i,mode='PRODUCT_REGISTERED',registry_sha256=digest,permit_present=False) for i in (0,1)],
                'demoncat_inspect_readonly':[dict(rank=i,status='READ_ONLY_INSPECTION',actual={'model_config_sha256':'d'*64}) for i in (0,1)]}
            ex=SimpleNamespace(collective_rpc=lambda method,**kw:copy.deepcopy(rows[method]))
            first=live_identity(ex,path,'product-acceptance',2)
            rows['demoncat_inspect_readonly'][1]['actual']['model_config_sha256']='e'*64
            self.assertNotEqual(first,live_identity(ex,path,'product-acceptance',2))
            path.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'REGISTRY_CHANGED'):live_identity(ex,path,'product-acceptance',2)
            rows['demoncat_worker_identity'].pop()
            with self.assertRaisesRegex(ValueError,'IDENTITY_UNAVAILABLE'):live_identity(ex,path,'product-acceptance',2)
