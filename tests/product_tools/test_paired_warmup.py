import ast
import tempfile
from pathlib import Path
from unittest import TestCase


class Warmup(TestCase):
    def test_unarmed_decode_order(self):
        # Execute only the authorization function. Stop at the first read-only RPC.
        # No engine, signing operation, network or model needed.
        from unittest.mock import patch
        from dcatpfi_tools import service_replicas
        from tools.service_validation import dedicated_review
        source=Path(__file__).resolve().parents[2]/'tools/service_validation/dedicated_trial.py'
        tree=ast.parse(source.read_bytes())
        authorize,=(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='authorize')
        code=compile(ast.Module(body=[authorize],type_ignores=[]),str(source),'exec')
        ledger=[('startup',),('warmup',(6,)),('cache-warmup-idle',),
                ('cache-decode',tuple(range(7))),('cache-decode-idle',),('list',)]
        for end in ('warmup','cache-decode','list'):
            with self.subTest(end=end),tempfile.TemporaryDirectory() as temp:
                events=[]
                root=Path(temp)
                def record(key,*args):
                    self.assertFalse((root/'permit.json').exists())
                    events.append((key,*args))
                    if key==end:
                        raise TimeoutError(key)
                namespace=dict(ROOT=root,DP_CACHE=True,CACHE_DELTA=False,RELEASE=None,
                    V41=False,TP_HEAD=False,TP_SUM=False,ADDRESS=False,
                    PRODUCERS=False,READ_EDGES=False,RUN='fixture',EXERCISES=(),
                    startup_views=lambda:[{}],require=dedicated_review.require,
                    save=lambda key,obj:record(key),idle=record,call=lambda op,args:record(op),
                    infer=lambda key,ids:record(key,tuple(ids)))
                with patch.object(service_replicas,'merge_views',return_value=dict(
                        run='fixture',tp={0:[0],1:[1]},ep=[0,1])):
                    exec(code,namespace)
                    with self.assertRaisesRegex(TimeoutError,end):
                        namespace['authorize']()
                self.assertEqual(events,ledger[:next(i+1 for i,e in enumerate(ledger) if e[0]==end)])
                self.assertFalse(list(root.iterdir()))
