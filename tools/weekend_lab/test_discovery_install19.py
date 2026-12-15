"""Run only against the installed wheel. No dependencies on a model, Torch or vLLM."""
from pathlib import Path
from types import SimpleNamespace as NS
import ast
import hashlib
import json
import sys
import unittest

if __name__!='__main__':
    raise unittest.SkipTest('Run this installation check with an isolated wheel target')
installed=Path(sys.argv.pop(1)).resolve()
sys.path.insert(0,str(installed))
from dcatpfi_field import contract as c, worker as w
from dcatpfi_field.__main__ import prerequisite

class Layer:
    def forward(self):raise AssertionError('NO_FORWARD')

class Model:
    def __init__(self):
        self.layer=Layer()
        self.layer._parameters={'weight':NS(shape=(8,2),dtype='int8')}
        self.layer.quant_method=NS(quant_method=NS())
        self.layer.fuse_indexer_projection=True
    def named_modules(self,remove_duplicate=True):
        assert remove_duplicate is False
        return iter([('language_model.model.layers.3.self_attn.qkv_proj',self.layer),
                     ('language_model.model.layers.3.self_attn',self.layer)])

IMAGE='sha256:'+'f'*64
def rank(n,k='q4'):
    model=Model()
    f=w.match_inventory(model,c.catalog(k)['rows'])
    return dict(rank=n,model='fake',topology={'tp':[2,5],'ep':None},config={'tp':2,'eager':True,
      'capacity':64,'prefix':True,'existing_preload':True,'ep':False},probe_sha256='a'*64,qsa_hotpath=True,**f)

class Discovery(unittest.TestCase):
    def setUp(self):self.items=[rank(2),rank(5)]
    def check(self):return c.aggregate('q4-a3',IMAGE,self.items,[2,5])
    def test_installed(self):
        for m in (w,c):self.assertIn(installed,Path(m.__file__).resolve().parents)
        self.assertEqual([n for n in vars(w.ReadOnly) if not n.startswith('_')],['dcat_inventory_v1'])
    def test_row_set(self):
        for model,n in [('q4',28),('v41',25)]:
            t=c.catalog(model)
            self.assertEqual(sum(x['experimental_entry'] for x in t['rows']),n)
            self.assertEqual(len(t['rows']),41)
    def test_device_scope(self):
        d=self.check()
        self.assertEqual(len(d['rows']),41)
        self.assertFalse(d['qualification_granted'] or d['injected'] or d['inference_requested'])
        for r in d['rows']:
            self.assertIsNone(r['call_observed'])
            self.assertIsNone(r['trial'])
            self.assertIsNone(r['recovery'])
        self.assertEqual(d['rows'][9]['binding_ranks'],[2,5])
        self.assertIn('INDEXER_COLUMNS_NEED_VERIFICATION',d['rows'][9]['review'])
        self.assertIn('PRESERVE_SITE_PRELOAD',d['rows'][37]['review'])
        self.assertNotIn('CACHE_OWNERSHIP_REQUIRED',d['rows'][11]['review'])
        self.assertIn('CACHE_OWNERSHIP_REQUIRED',d['rows'][13]['review'])
        self.assertEqual({r['row'] for r in d['rows'] if 'R1_QSA_FAST_PATH_UNSUPPORTED' in r['review']},{14,26,28,40})
    def test_no_reconfiguration(self):
        x=self.items[0]['config'].copy()
        d=self.check()
        self.assertEqual(x,self.items[0]['config'])
        self.assertEqual(d['rows'][9]['differences'][2]['capacity']['actual'],64)
        self.assertEqual(d['rows'][9]['differences'][2]['capacity']['reference'],8)
        self.assertNotIn('eager',d['rows'][9]['differences'][2])
        self.assertEqual(prerequisite(NS(enforce_eager=False)),'EAGER_REQUIRED')
        self.assertEqual(prerequisite(NS(enforce_eager=True,worker_extension_cls='site.F')),'KEEP_EXISTING_WORKER_EXTENSION')
        self.assertEqual(prerequisite(NS(enforce_eager=True)),'READY_TO_DISCOVER')
    def test_ds_no_tools(self):
        d=c.aggregate('v41-a3',IMAGE,[rank(2,'v41'),rank(5,'v41')],[5,2])
        self.assertEqual(len(d['rows']),41)
        self.assertFalse(d['injected'])
        self.assertIn('tp',d['rows'][9]['differences'][2])
        self.assertNotIn('R1_QSA_FAST_PATH_UNSUPPORTED',d['rows'][13]['review'])
    def test_unknown_groups(self):
        self.items[0]['config']['ep']=True
        with self.assertRaisesRegex(ValueError,'EP_GROUP'):self.check()
    def test_mixed(self):
        self.items[0]['topology']['tp'].reverse()
        with self.assertRaisesRegex(ValueError,'GROUP_MISMATCH'):self.check()
    def test_missing(self):
        self.items.pop()
        with self.assertRaisesRegex(ValueError,'RANK_SET'):self.check()
    def test_conflicting(self):
        self.items[0]['rows']['14']['version']='f'
        with self.assertRaisesRegex(ValueError,'CATALOG_DRIFT'):self.check()
    def test_missing_probe(self):
        self.items[1]['probe_sha256']=None
        with self.assertRaisesRegex(ValueError,'PROBE_ID'):self.check()
    def test_refusal(self):
        self.items[0]['error']='test'
        with self.assertRaisesRegex(ValueError,'WORKER_REFUSED'):self.check()
    def test_probe_static(self):
        path=Path(w.__file__)
        root=ast.parse(path.read_bytes())
        for n in ast.walk(root):
            if isinstance(n,ast.ImportFrom):self.assertNotIn((n.module or '').split('.')[0],{'fault_injection','dcatpfi_tools','tools'})
            if isinstance(n,ast.Call):
                self.assertNotIn(getattr(n.func,'attr',''),{'generate','copy_','register_forward_hook','forward','load_state_dict'})
        self.assertEqual(w.file_hash(str(path)),hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=='__main__':unittest.main()
