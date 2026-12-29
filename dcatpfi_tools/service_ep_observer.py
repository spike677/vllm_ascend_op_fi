"""Optional local CPython call observations for the dedicated two-chip Q4 lab.

No model replacements, communication, control RPCs, or imports of new device
operators. Only look at the first routed layer. A report is diagnostic only.
"""
from hashlib import sha256
import inspect
import os
from pathlib import Path
import sys

from .service_discovery import ReadOnlyWorker, check
from fault_injection.b3.service_moe_sources import SOURCES

MODE = 'q4-dp2-tp1-ep2'
PREFIX = 'vllm_ascend.ops.fused_moe.'
RUNNER = 'vllm_ascend.worker.v2.model_runner'
QUANT = 'vllm_ascend.quantization.methods.w4a8.w4a8'
GROUP = 'vllm.distributed.parallel_state'
MODULES = {
    GROUP: '1d963c4d94126e4e1ecb42585af20f320650b8692a0c491a426e683f3e2f192e',
    'vllm.v1.worker.gpu.model_runner': '50b8ca4107a579fcf9a889c55325624ea7a5c9c120b0bb9f85e37941a854bc72',
    RUNNER: 'd19e22ad00e55a8769d2837c9be8e7ec668b4dce35e552d21b0c767213dbf066',
    PREFIX+'moe_mlp': 'b47a886e5c22fc6dcf9db539056a9874b68735a215dbb91a04fc8b690b0f10ca',
}
DEVICE = 'vllm_ascend.device.device_op'
ROWS = 1024
STEPS = 64


def compact(tensor, limit):
    check(tensor.numel() <= limit, 'EP_SAMPLE_SIZE')
    return tensor.detach().cpu().tolist()


def fingerprint(cpu):
    import torch
    check(cpu.device.type=='cpu' and cpu.ndim==2 and 0 < cpu.shape[0] <= ROWS
          and cpu.shape[1] in (8,256), 'EP_MATRIX')
    raw = cpu.contiguous().view(torch.uint8).numpy().tobytes()
    return dict(sha256=sha256(raw).hexdigest(), shape=list(cpu.shape), dtype=str(cpu.dtype))


def floating(cpu):
    """Use CPU classifications. An unordered compare is not a nonzero witness."""
    import torch
    result=fingerprint(cpu)
    check(cpu.dtype in (torch.bfloat16,torch.float16,torch.float32),'EP_DTYPE')
    values=cpu.float()
    return dict(result, nan=torch.isnan(values).sum(dim=1).tolist(),
                posinf=torch.isposinf(values).sum(dim=1).tolist(),
                neginf=torch.isneginf(values).sum(dim=1).tolist())


def observe_rows(tensor, width):
    check(tensor.ndim==2 and 0<tensor.shape[0]<=ROWS and tensor.shape[1]==width, 'EP_MATRIX')
    return tensor.detach().cpu()


def row_evidence(cpu, width):
    """Bounded CPU-only witnesses. Preserve signed zero and NaN payload bits."""
    import torch
    check(width in (8, 2048) and cpu.device.type == 'cpu' and cpu.ndim == 2
          and 0 < cpu.shape[0] <= ROWS and cpu.shape[1] == width
          and cpu.dtype in (torch.float16, torch.bfloat16, torch.float32), 'EP_ROW_MATRIX')
    raw = cpu.contiguous().view(torch.uint8).numpy()
    result = dict(dtype=str(cpu.dtype), shape=list(cpu.shape),
                  sha256=sha256(raw).hexdigest(),
                  digests=[sha256(row).hexdigest() for row in raw],
                  nonfinite=(~torch.isfinite(cpu.float())).sum(dim=1).tolist())
    if width == 8:
        check(cpu.dtype == torch.bfloat16, 'EP_EXPECTED_BF16')
        # Only report the encodings of NaNs, never the business values.
        nan = torch.isnan(cpu.float())
        codes = cpu.contiguous().view(torch.int16)[nan].tolist()
        result['nan_bits'] = sorted({format(v & 65535, '04x') for v in codes})
    return result


def output_rows(value):
    return row_evidence(observe_rows(value, 2048), 2048)


def observed_dispatch(item, inputs, result):
    """Read both sides of the owner mask without reexecuting a device operation."""
    import torch
    weights=observe_rows(inputs.topk_weights,8)
    before=observe_rows(inputs.topk_ids,8)
    md=result.combine_metadata
    local=observe_rows(md.topk_weights,8)
    check(md.expanded_row_idx.numel()==before.numel(), 'EP_PERMUTATION')
    reference = local.to(torch.bfloat16)
    item.update(physical=fingerprint(before),weights=floating(weights),
                masked=floating(local),converted=floating(reference),
                reference_rows=row_evidence(reference, 8),
                shared_input=bool(inputs.routing.apply_router_weight_on_input),
                expanded_digest=fingerprint(md.expanded_row_idx.detach().cpu().reshape(-1,8)))


def observed_combine(item, probs, positions):
    import torch
    values=observe_rows(probs,8)
    check(positions.numel()==values.numel() and positions.ndim==1
          and positions.dtype in (torch.int32,torch.int64), 'EP_PERMUTATION')
    raw=positions.detach().cpu()
    # Retain original signed indices, prior to DeviceOperator's abs().
    item.update(dtype=str(values.dtype), effective=(values!=0).tolist(),
                received_rows=row_evidence(values, 8),
                weights=floating(values), expanded_digest=fingerprint(raw.reshape(-1,8)),
                expanded=raw.tolist(),
                finite=torch.isfinite(values.float()).tolist())


def widths(frame, runner):
    # The local forward may be a DP placeholder, even with a nonempty tensor.
    for _ in range(176):
        if frame is None:
            break
        if frame.f_code.co_name == 'execute_model' and frame.f_locals.get('self') is runner:
            local = frame.f_locals
            if 'dummy_run' in local and 'is_profile' in local:
                schedule = local['scheduler_output']
                counts = schedule.num_scheduled_tokens
                check(len(counts) <= 8, 'EP_REQUEST_LIMIT')
                return dict(dummy=bool(local['dummy_run']), profile=bool(local['is_profile']),
                            runner=frame.f_globals.get('__name__'),
                            total=int(schedule.total_num_scheduled_tokens),
                            counts=[int(n) for n in counts.values()],
                            requests=[sha256(str(k).encode()).hexdigest() for k in counts])
        frame = frame.f_back
    return None


class Calls:
    """Observe returns of the verified functions, without changing their results."""
    def __init__(self, runner, expert):
        self.runner = runner
        self.expert = expert
        self.records = []
        self.events = []
        self.errors = []
        self.total = 0
        self.codes = {}
        self.sources = {}
        self.monitor = getattr(sys, 'monitoring', None)
        self.slot = None
        self.callback = self.returned

    def watch(self, module, cls, methods):
        mod = sys.modules[module]
        path = Path(mod.__file__).resolve(strict=True)
        digest = sha256(path.read_bytes()).hexdigest()
        check(digest == MODULES.get(module, SOURCES['q4'].get(module)), 'EP_SOURCE_' + module)
        self.sources[module] = digest
        owner = getattr(mod, cls) if cls else mod
        for name in methods:
            fn = inspect.unwrap(getattr(owner, name))
            code = fn.__code__
            check(Path(code.co_filename).resolve(strict=True) == path, 'EP_CODE_'+name)
            self.codes[code] = name

    def select(self):
        self.watch(RUNNER, 'NPUModelRunner', ())
        self.watch('vllm.v1.worker.gpu.model_runner', None, ())
        self.watch(PREFIX+'routed_experts','AscendRoutedExperts', ('_select_experts','forward_impl'))
        self.watch(PREFIX+'moe_comm_method','MoECommMethod',('prepare','fused_experts','finalize'))
        self.watch(PREFIX+'moe_mlp',None,('apply_moe_mlp',))
        self.watch(PREFIX+'prepare_finalize','PrepareAndFinalizeWithAllGather',
                   ('_prepare_with_dp_group','_finalize_with_dp_group'))
        for cls in ('TokenDispatcherWithAllGather','TokenDispatcherWithAll2AllV','TokenDispatcherWithMC2'):
            self.watch(PREFIX+'token_dispatcher',cls,('token_dispatch','token_combine'))
        self.watch(QUANT,'AscendW4A8DynamicFusedMoEMethod',('apply_gmm1','apply_gmm1_act_quant','apply_gmm2'))
        self.watch(DEVICE,'BaseDeviceAdaptor',('npu_moe_token_unpermute',))
        self.watch(GROUP,'GroupCoordinator',('all_gather','reduce_scatter'))

    def start(self):
        m = self.monitor
        check(m is not None and self.slot is None and self.codes, 'EP_MONITOR')
        # 3 and 4 are the general-purpose slots. Never reclaim another tool.
        free = next((i for i in (3,4) if m.get_tool(i) is None), None)
        check(free is not None, 'EP_NO_SLOT')
        m.use_tool_id(free, 'demoncat-ep-survey')
        self.slot = free
        try:
            m.register_callback(free, m.events.PY_RETURN, self.callback)
            for code in self.codes:
                m.set_local_events(free, code, m.events.PY_RETURN)
        except BaseException:
            self.stop()
            raise

    def stop(self):
        m, slot = self.monitor, self.slot
        if slot is None:
            return
        check(m.get_tool(slot)=='demoncat-ep-survey', 'EP_LOST_SLOT')
        for code in self.codes:
            m.set_local_events(slot, code, 0)
        old = m.register_callback(slot, m.events.PY_RETURN, None)
        if old is not self.callback:
            m.register_callback(slot, m.events.PY_RETURN, old)
            raise ValueError('EP_CALLBACK_CHANGED')
        check(m.get_events(slot) == 0 and all(m.get_local_events(slot,c)==0 for c in self.codes),
              'EP_MONITOR_ACTIVE')
        m.free_tool_id(slot)
        self.slot = None
        self.runner = self.expert = None

    def returned(self, code, offset, value):
        # Errors only invalidate the measurement. Do not strand a peer rank.
        if self.total >= STEPS:
            return
        try:
            frame = sys._getframe(1)
            if frame.f_code is not code:
                raise ValueError('EP_FRAME')
            root = frame
            for _ in range(42):
                if root is None:
                    return
                if self.codes.get(root.f_code) == 'forward_impl':
                    break
                root = root.f_back
            else:
                return
            if root.f_locals.get('self') is not self.expert:
                return
            name = self.codes[code]
            if name == 'forward_impl':
                events, self.events = self.events, []
                self.total += 1
                owner = root.f_locals
                comm = owner['moe_comm_method']
                self.records.append(dict(sequence=self.total, events=events,
                    scheduler=widths(root,self.runner), method=type(comm).__name__,
                    dispatcher=type(getattr(comm,'token_dispatcher',None)).__name__,
                    profile=bool(owner.get('enable_force_load_balance')),
                    sequence_parallel=getattr(getattr(self.expert, 'moe_config', None),
                                              'is_sequence_parallel', None),
                    local=int(owner['num_source_tokens']), ready=int(owner['hidden_states'].shape[0]),
                    returned=int(owner['routed_out'].shape[0])))
                return
            check(len(self.events)<30, 'EP_EVENTS')
            item = dict(call=name)
            self.events.append(item)
            local = frame.f_locals
            if name in ('all_gather', 'reduce_scatter'):
                item.update(group=list(local['self'].ranks), dim=local['dim'],
                            before=list(local['input_'].shape), after=list(value.shape))
                if name=='all_gather' and item['before'][-1]==256:
                    item['source']=floating(observe_rows(local['input_'],256))
                    gathered=observe_rows(value,256)
                    item['gathered']=floating(gathered)
                    item['parts']=[fingerprint(x) for x in gathered.chunk(2,dim=0)]
                if name=='reduce_scatter':
                    item.update(scatter_input=output_rows(local['input_']),
                                scatter_output=output_rows(value))
            elif name=='_select_experts' and 'router_logits' in local:
                weights,logical=value
                choices=observe_rows(logical,8)
                item.update(scores=floating(observe_rows(local['router_logits'],256)),
                            weights=floating(observe_rows(weights,8)),
                            logical=fingerprint(choices),selected=choices.tolist(),
                            router=type(self.expert.router).__name__,
                            input_ids=local.get('input_ids') is not None)
            elif name in ('token_dispatch','token_combine'):
                item['method'] = type(local['self']).__name__
                if name == 'token_dispatch':
                    item['shape'] = list(local['token_dispatch_input'].topk_ids.shape)
                    observed_dispatch(item,local['token_dispatch_input'],value)
                else:
                    item['shape'] = list(value.shape)
                    item['combined'] = output_rows(value)
            elif name == 'npu_moe_token_unpermute':
                item['unpermuted'] = output_rows(value)
                observed_combine(item,local['probs'],local['sorted_indices'])
            elif name == 'finalize':
                item['returned'] = output_rows(value)
            elif name == 'fused_experts':
                inp, out = local['token_dispatch_input'], local['token_dispatch_output']
                item.update(ids=compact(inp.topk_ids, ROWS*8),
                            counts=compact(out.group_list, 256), count_type=int(out.group_list_type),
                            layout=list(local['mlp_output'].shape),
                            combine_shape=list(local['routed_out'].shape),
                            same_counts=value.expert_tokens is out.group_list,
                            same_combine=value.routed_out is local['routed_out'])
        except Exception as exc:
            if len(self.errors)<6:
                self.errors.append(dict(call=self.codes.get(code), reason=type(exc).__name__+' '+str(exc)[:120]))

    def report(self):
        return dict(finished=self.slot is None, sources=self.sources, steps=self.total,
                    rows=self.records if self.slot is None else [], errors=self.errors,
                    limited=self.total>=STEPS, pending=len(self.events), schema=3,
                    qualification_granted=False)


class ObserverWorker:
    """Separate extension for an explicitly selected, non-injecting diagnostic."""
    def dcat_service(self, stage, data):
        check(os.environ.get('DCAT_DISCOVERY_EP')==MODE and
              os.environ.get('DCAT_DISCOVERY_FINAL')=='before_stop' and
              os.environ.get('DCAT_DISCOVERY_DIR')=='/evidence', 'EP_SCOPE')
        row = ReadOnlyWorker.dcat_service(self, stage, data)
        identity = self._dcat_service_identity
        group = identity['replica']
        check(identity['profile']=='q4' and len(group['ep'])==len(group['dp'])==2
              and len(group['tp'])==1 and identity['eager'], 'EP_SHAPE')
        if stage == 'identity' and not hasattr(self,'_dcat_ep_calls'):
            from fault_injection.b3.service_moe import target_layer
            path, mlp = target_layer(self.model_runner,True)
            calls = Calls(self.model_runner, mlp.experts.routed_experts)
            calls.select()
            calls.start()
            self._dcat_ep_calls = calls
            self._dcat_ep_site = path
        if stage == 'status':
            calls = self._dcat_ep_calls
            # Only the driver can place a same-launch final marker in this
            # isolated job. A marker never enables observation or mutation.
            from .service_discovery import final_request
            for api in (0,1):
                folder = Path('/evidence')/(group['run']+'-api-'+str(api))
                if (folder/'discovery-startup.json').is_file() and final_request(folder).is_file():
                    calls.stop()
                    break
            row['ep_observation'] = dict(calls.report(), site=self._dcat_ep_site)
        return row
