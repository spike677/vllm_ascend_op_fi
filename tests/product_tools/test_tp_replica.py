"""Exercise TP census and actual candidate paths with simulated stack and groups."""
from contextlib import ExitStack
from copy import deepcopy
import json
import os
import sys
from types import SimpleNamespace as NS
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import torch.distributed as dist

from dcatpfi_tools.service_discovery import snapshot
from dcatpfi_tools.service_replicas import ReplicaDiscovery, merge_views
from fault_injection.b3 import service_tp_site as site
from fault_injection.b3 import service_worker as worker
from fault_injection.b3.service_catalogue import TP_NAME, CONTRACTS
from test_service_replicas import MockCore


class Linear:
    input_is_parallel = reduce_results = True
    quant_method = NS()
    bias = custom_op = None

    def forward(self,input_): raise AssertionError("unexpected forward")


class Base:
    def all_reduce(self,input_): raise AssertionError("unexpected transport")


class QComm(Base):
    def all_reduce(self,input_): raise AssertionError("unexpected Q4 transport")


class Projection:
    def forward(self,positions,hidden_states): pass
    def _forward_o_proj(self): pass


class Reader:
    def combine_and_mix(self,prev_block_output): pass
    def hc_post(self,x): pass


class TPGroup:
    def all_reduce(self,input_): raise AssertionError("unexpected SUM")


def resolve(identity, *, sequence_parallel=False, quantized=False, custom_op=None, changed=False):
    q4 = identity["profile"] == "q4"
    profile = "q4" if q4 else "v41"
    tp = identity["tp"]
    rank = identity["rank"]
    ordinal = tp.index(rank)
    comm = type("NPUCommunicator", (QComm if q4 else Base,), {})()
    comm.quantized_ar = object() if quantized else None
    group = TPGroup()
    group.ranks, group.rank_in_group, group.world_size = tp, ordinal, len(tp)
    group.cpu_group, group.device_group = "gloo","hccl"
    comm.device_group = group.device_group
    group.device_communicator = comm
    group.use_custom_op_call = True
    group.unique_name = "tp:0"  # separate engines can have identical group labels
    hidden = 2048 if q4 else 5120
    proj, layer, linear = Projection(), Reader(), Linear()
    linear.input_size_per_partition = 1024
    linear.input_size = 1024 * len(tp)
    linear.output_size, linear.tp_size, linear.tp_rank = hidden, len(tp), ordinal
    linear.custom_op = custom_op
    layer.use_hc_sequence_parallel = layer.use_sequence_parallel = sequence_parallel
    layer.layer_idx = 3 if q4 else 0
    if q4:
        proj.impl, proj.o_proj = object(), linear
        layer.self_attn, layer.mlp_hyper_connection = proj, layer
        arch, model, version = "Qwen4MoeForConditionalGeneration", "qwen4_moe", "v2"
    else:
        proj.wo_b = linear
        layer.self_attn = NS(v41_impl=object(), wo_b=linear, dsa_attn=NS(dsa_attn=NS(impl=proj)))
        arch, model, version = "DeepseekV41ForCausalLM", "deepseek_v41", "v1"
    path = "language_model.model.layers." + str(layer.layer_idx)
    modules = {path:layer, path+".self_attn."+("o_proj" if q4 else "wo_b"):linear}
    runner = type("Runner", (), dict(__module__="vllm_ascend.worker."+version+".model_runner"))()
    runner.prepare_inputs = runner._prepare_inputs = lambda:None
    runner.model = NS(get_submodule=modules.__getitem__, named_modules=lambda **kw:modules.items())
    runner.vllm_config = NS(model_config=NS(hf_config=NS(model_type=model, architectures=[arch]),
                              hf_text_config=NS(model_type=model+"_text", hidden_size=hidden)))
    if q4:
        modules["language_model.model.layers"]=[None]*3+[layer]
        cfg=runner.vllm_config.model_config.hf_text_config
        cfg.layer_types,cfg.num_hidden_layers=["linear_attention"]*3+["indexed_attention"],4
    env = {"vllm.distributed.parallel_state":NS(get_tp_group=lambda:group),
           "vllm.distributed.device_communicators.base_device_communicator":
               NS(DeviceCommunicatorBase=Base)}
    paths = site.SOURCES[profile]
    hashes = {Base.all_reduce:paths["base"],QComm.all_reduce:paths["transport"],
              TPGroup.all_reduce:paths["group"], Linear.forward:paths["linear"],
              Reader.combine_and_mix:paths["reader"], Reader.hc_post:paths["reader"],
              Projection.forward:paths["projection"], Projection._forward_o_proj:paths["projection"],
              dist.all_reduce:site.DIST}
    if changed:
        hashes[type(comm).all_reduce] = "1"*64
    with ExitStack() as ctx:
        ctx.enter_context(patch.dict(sys.modules, env))
        ctx.enter_context(patch.object(dist,"get_rank",return_value=rank))
        ctx.enter_context(patch.object(dist,"get_backend",side_effect=lambda k:k))
        ctx.enter_context(patch.object(dist,"get_process_group_ranks",return_value=tp))
        ctx.enter_context(patch.object(site,"source",side_effect=lambda f:hashes[getattr(f,"__func__",f)]))
        facts = worker.resolve_sites(runner, worker.PROFILES[profile], [TP_NAME], identity, {})
        if facts[TP_NAME].get("candidate_only"):
            _, _, adapter = site.candidate(runner, identity, CONTRACTS[TP_NAME])
            if adapter is not None:
                raise AssertionError("discovery returned a live adapter")
        return facts


class Survey(MockCore):
    def __init__(self, width, **last_worker):
        super().__init__(width)
        self.last_worker = last_worker

    def worker(self, engine, local, stage, data):
        row = super().worker(engine, local, stage, data)
        if stage == "identity" and self.width<=2:
            row["identity"]["runtime"]["text_type"]="qwen4_moe_text"
        if stage == "resolve":
            identity = self.worker(engine, local, "identity", {})["identity"]
            overrides = self.last_worker if (engine, local) == (1,self.width-1) else {}
            row["sites"] = resolve(identity, **overrides)
        return row


class OrderedPair(IsolatedAsyncioTestCase):
    async def test_unrelated_byte_change(self):
        for width in (2,8):
            inv=merge_views([await self.collect(width,changed=True)])["tp_inventory"]
            self.assertTrue(inv["candidate_only"],inv)
            self.assertFalse(inv["calls_observed"])

    async def collect(self, width, **kw):
        from fault_injection.b3 import service_layer_roles as roles
        from pathlib import Path
        if Path(roles.__file__).resolve()==Path(__file__).resolve().parents[2]/'fault_injection/b3/service_layer_roles.py':
            doc=json.loads(Path(roles.__file__).with_name('layer_roles.json').read_bytes())
            self.enterContext(patch.object(roles,'rules',return_value=('b'*64,doc['models'])))
        expected=dict(num_hidden_layers=4,layer_types=["linear_attention"]*3+["indexed_attention"])
        self.enterContext(patch("fault_injection.b3.service_layer_roles.reference",return_value=("a"*64,expected)))


        profile = "v41" if width==8 else "q4"
        engine = Survey(width, **kw)
        with patch.dict(os.environ,DCAT_SERVICE_PROFILE=profile,DCAT_DISCOVERY_RUN_ID="a"*32), \
                patch.object(worker, "software", return_value=dict(sha256="digest")):
            ctl = ReplicaDiscovery(engine, engine.args)
            await ctl.start()
            view = await snapshot(ctl, [TP_NAME], phase="startup")
        self.assertEqual(engine.log, ["identity","resolve","status"])
        return json.loads(json.dumps(view))

    async def test_same_group_label_and_distinct_ordered_groups(self):
        for width in (2,8):
            view = await self.collect(width)
            result = merge_views([view])
            inventory = result["tp_inventory"]
            self.assertTrue(inventory["candidate_only"], inventory)
            self.assertFalse(inventory["control_enabled"] or inventory["calls_observed"]
                             or result["qualification_granted"])
            self.assertEqual([x["members"] for x in inventory["engines"]],
                             [result["tp"][0], result["tp"][1]])
            self.assertTrue(set(result["tp"][0]).isdisjoint(result["tp"][1]))
            self.assertEqual(result["apis"], [0])

    async def test_not_an_ordinary_allreduce(self):
        for width, options, reason in ((1, {}, "TP1_NO_BUSINESS_SUM"),
            (2, {"sequence_parallel":True}, "TP_SEQUENCE_PARALLEL"),
            (8, {"sequence_parallel":None}, "TP_SEQUENCE_PARALLEL"),
            (2, {"quantized":True}, "TP_QUANTIZED"),
            (8, {"custom_op":True}, "TP_NOT_ORDINARY")):
            inv = merge_views([await self.collect(width, **options)])["tp_inventory"]
            self.assertFalse(inv["candidate_only"])
            self.assertIn(reason, inv["rejected"][-1]["reason"])
            self.assertEqual(len(inv["rejected"]), 2 if width==1 else 1)

    async def test_cross_engine_reuse_and_false_partitions(self):
        original = await self.collect(8)
        for mutation in ("shard", "wrong_engine", "missing", "witness", "order", "stale_boot"):
            data = deepcopy(original)
            r = data["sites"][-1]["sites"][TP_NAME]
            if mutation == "shard":
                r["ownership"]["input_columns"] = [0,1024]
            elif mutation == "wrong_engine":
                data["sites"][-1]["sites"] = data["sites"][7]["sites"]
            elif mutation == "missing":
                data["sites"][-1]["sites"] = {"other":{"reason":"outside"}}
            elif mutation == "witness":
                r["witness"] = "f"*64
            elif mutation == "order":
                r["dispatch"]["group"].reverse()
            else:
                data["identity"][-1]["boot"]="new"
                data["sites"][-1]["boot"]=data["status"][-1]["boot"]="new"
            inv = merge_views([data])["tp_inventory"]
            self.assertFalse(inv["candidate_only"], mutation)
            self.assertFalse(inv["control_enabled"])
