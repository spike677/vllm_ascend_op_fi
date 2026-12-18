"""Control-plane API and group identity checks for the two TP2 deployments."""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_dedicated as service
from dcatpfi_tools import service_dedicated_single as single


def example(q4, count):
    args=NS(port=19729 if q4 else 19731,tensor_parallel_size=2,data_parallel_size=1,
            api_server_count=count,load_format='auto' if q4 else 'dummy',host='127.0.0.1',
            enforce_eager=True,worker_extension_cls='dcatpfi_tools.service_dedicated_worker.DedicatedWorker',
            middleware=['dcatpfi_tools.service_dedicated.Middleware'],enable_expert_parallel=not q4)
    pc=NS(data_parallel_size=1,pipeline_parallel_size=1,tensor_parallel_size=2,
          enable_expert_parallel=not q4,data_parallel_external_lb=False,data_parallel_hybrid_lb=False)
    client=NS(client_count=1,client_index=0,engine_ranks_managed=[0],core_engines=[bytes(2)],
              call_utility_all_async=lambda:None)
    return NS(vllm_config=NS(parallel_config=pc),engine_core=client),args


class SingleApi(unittest.TestCase):
    @patch.object(single,'launch',lambda:'trial')
    @patch.object(service,'verified_stack',lambda:{})
    def test_declared_and_effective(self):
        for q4 in (True,False):
            kind='isolated-q4-1x2' if q4 else 'isolated-v41-1x2'
            with self.subTest(model=kind),patch.dict(os.environ,DCAT_DEDICATED_DP=kind,DCAT_DEDICATED_TASK='tp-sum'):
                engine,args=example(q4,1)
                self.assertEqual(service.validate(args),{})
                before=single.frontend(engine,args)
                args.api_server_count=None
                self.assertEqual(service.validate(args),{})
                after=single.frontend(engine,args)
                self.assertEqual(after,before)
                self.assertEqual((after['api_count'],after['engines'],after['width']),(1,(0,),2))
                for invalid in (0,2,True,'1'):
                    args.api_server_count=invalid
                    with self.assertRaises((ValueError,RuntimeError)):
                        service.validate(args)
                    with self.assertRaises((ValueError,RuntimeError)):
                        single.frontend(engine,args)

    @patch.object(single,'launch',lambda:'trial')
    @patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-1x2')
    def test_normalized_field_is_not_a_roster(self):
        for key,bad in [('client_count',2),('client_count',True),('client_count',None),
                        ('client_index',1),('engine_ranks_managed',[0,1]),
                        ('core_engines',[]),('call_utility_all_async',None)]:
            engine,args=example(True,None)
            setattr(engine.engine_core,key,bad)
            with self.subTest(key=key),self.assertRaises((ValueError,RuntimeError)):
                single.frontend(engine,args)
        engine,args=example(True,None)
        engine.vllm_config.parallel_config.tensor_parallel_size=1
        with self.assertRaises((ValueError,RuntimeError)):
            single.frontend(engine,args)
