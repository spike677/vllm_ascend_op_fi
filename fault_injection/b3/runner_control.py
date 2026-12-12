"""One shared control implementation, extracted from Runtime."""
import contextlib
import torch
from torch.utils._python_dispatch import _disable_current_modes
from . import generic
from .idle_control import idle, local_step, passthrough

def bind_daily_control(self, adapter):
    from .runtime import Consumption, require, pointer
    raw_execute = self.runner.execute_model
    original = adapter.execute(raw_execute)

    def execute(scheduler, *args, **kwargs):
        if passthrough(self):
            return raw_execute(scheduler, *args, **kwargs)
        # The hybrid scheduler may emit empty housekeeping steps. They do
        # not execute the model and must not add TP observation collectives.
        if not scheduler.num_scheduled_tokens:
            return original(scheduler, *args, **kwargs)
        if idle(self):
            return local_step(self, original, scheduler, *args, **kwargs)
        # Fixed boundaries run on both ranks, including while quarantined.
        self.sequence += 1
        ids = list(scheduler.num_scheduled_tokens)
        binding=dict(mode=self.mode,generation=self.generation if self.owner is not None else 0,
                     recipe_sha256=self.recipe_sha256 if self.owner is not None else None)
        was_quarantined=self.quarantined
        try:
            rows = self.exchange(dict(rank=self.rank, sequence=self.sequence, ids=ids,
                                      members=self.group.members, quarantined=self.quarantined, owner=self.owner,**binding))
            rows = self._checked_step_replies(rows,binding)
            if (any(r['quarantined'] for r in rows) or
                    any(r['sequence'] != self.sequence or r['ids'] != ids or r['owner'] != self.owner for r in rows)):
                self.quarantined = True
                raise RuntimeError('B3_RECOVERY_REQUIRED_WORKER_BLOCKED')
        except (ValueError, RuntimeError) as error:
            from .daily_recovery import defer
            if was_quarantined or not defer(self,error):raise
            self.quarantined=False
            self.request_ids=ids
            rows=[]
        self.request_ids = ids
        if self.foundation_protocol is not None:
            self.foundation_protocol.append('execute_begin', scheduled=dict(scheduler.num_scheduled_tokens),
                metadata_replies=rows)
        new=[i for i in ids if i not in self.requests]
        self.request_count+=len(new);self.requests.extend(new);self.requests=self.requests[-256:]
        if self.owner is not None:self.frame_count+=1
        frame_record=None
        if self.owner is not None and self.measurement:
            frame_record=self.frame_evidence.begin(rank=self.rank,sequence=self.sequence,owner=self.owner,
                generation=self.generation,recipe_sha256=self.recipe_sha256,scheduled=scheduler.num_scheduled_tokens,
                counts=self.counts,skipped=getattr(self,'skipped_batch_frames',0))
        if self.owner is not None and self.recipe.get('kind')=='q4_state':
            self.state_scheduled=dict(scheduler.num_scheduled_tokens)
        self.in_step = True
        try:
            with (self.module_contracts.scope(scheduler) if self.module_contracts is not None else contextlib.nullcontext()), \
                    (self.quant_contracts.scope(scheduler) if self.quant_contracts is not None else contextlib.nullcontext()), \
                    (self.parameter_contracts.scope(scheduler) if self.parameter_contracts is not None else contextlib.nullcontext()), \
                    (self.logits_contracts.scope(scheduler) if self.logits_contracts is not None else contextlib.nullcontext()), \
                    (self.vision_contracts.scope(scheduler) if self.vision_contracts is not None else contextlib.nullcontext()), \
                    (self.rope_contracts.scope(scheduler) if self.rope_contracts is not None else contextlib.nullcontext()), \
                    (self.sampling_contracts.scope(scheduler) if self.sampling_contracts is not None else contextlib.nullcontext()), \
                    (self.collective_contracts.scope(scheduler) if self.collective_contracts is not None else contextlib.nullcontext()), \
                    (self.attention_contracts.scope(scheduler) if self.attention_contracts is not None else contextlib.nullcontext()), \
                    (self.alias_contracts.scope(scheduler) if self.alias_contracts is not None else contextlib.nullcontext()), \
                    (self.kv_backend_contracts.scope(scheduler) if self.kv_backend_contracts is not None else contextlib.nullcontext()), \
                    (Consumption(self) if self.owner is not None else contextlib.nullcontext()):
                value = original(scheduler, *args, **kwargs)
            from .prepared_runtime import end_frame
            end_frame(self)
            if self.pending and not (self.owner is not None and not getattr(self,'daily_suspended',False) and self.recipe['kind'] == 'logits'):
                from .daily_recovery import unproven
                if not unproven(self,'B3_CONSUMER_UNPROVEN'):self.failure = self.failure or 'B3_CONSUMER_UNPROVEN'
                self._record_unconsumed()
                self._trace_unconsumed()
                self.pending.clear()
                self.pending_origins.clear()
        except BaseException as exc:
            # No legal result to return: never replay an operator or fake output.
            self.quarantined = True
            self.failure = self.failure or type(exc).__name__ + ':' + str(exc)
            raise
        finally:
            self.__dict__.pop('state_scheduled',None)
            self.in_step = False
            if frame_record is not None:
                self.frame_evidence.finish(frame_record,self.counts,getattr(self,'skipped_batch_frames',0),failure=self.failure)
                if (self.recipe['kind'] in ('logits','sampling') or
                        (self.recipe['kind']=='weight' and callable(getattr(self.runner,'sample_tokens',None)))) and not self.quarantined:
                    self.frame_evidence.expect_sample(frame_record)
        try:
            rows = self.exchange(dict(rank=self.rank, members=self.group.members,sequence=self.sequence,owner=self.owner,
                                      failure=self.failure, quarantined=self.quarantined,**binding))
            rows = self._checked_step_replies(rows,binding)
            if any(r['quarantined'] for r in rows):
                self.quarantined = True
            if any(r['failure'] for r in rows):
                self.failure = self.failure or 'B3_PEER_FAILURE'
            if self.foundation_protocol is not None:
                self.foundation_protocol.append('execute_end', metadata_replies=rows, failure=self.failure)
        except (ValueError, RuntimeError) as error:
            from .daily_recovery import defer
            if not defer(self,error):raise
            self.quarantined=False
        if self.failure:
            from .daily_recovery import defer
            defer(self,self.failure)
        return value

    self._pin(self.runner, 'execute_model', execute, permanent=True)
    if callable(getattr(self.runner, 'sample_tokens', None)):
        sample_original = self.runner.sample_tokens
        def sample_body(*args, **kwargs):
            # New runners compute the head inside sample_tokens. Observe actual
            # weight reads here too; execute-time reads are not replayed.
            if self.owner is None or self.recipe['kind'] not in ('logits','weight'):
                if self.foundation_protocol is not None:self.foundation_protocol.append('sample_begin')
                result = sample_original(*args, **kwargs)
                if self.foundation_protocol is not None:self.foundation_protocol.append('sample_end')
                return result
            with Consumption(self):
                result = sample_original(*args, **kwargs)
            if self.pending:
                from .daily_recovery import unproven
                if not unproven(self,'B3_SAMPLER_CONSUMER_UNPROVEN'):self.failure = self.failure or 'B3_SAMPLER_CONSUMER_UNPROVEN'
                self._record_unconsumed()
                self._trace_unconsumed()
                self.pending.clear()
                self.pending_origins.clear()
            return result
        def sample(*args, **kwargs):
            before=self.counts.clone() if self.frame_evidence is not None and self.frame_evidence.pending_sample is not None else None
            failed=False
            try:
                with (self.logits_contracts.sample_scope(args,kwargs) if self.logits_contracts is not None else contextlib.nullcontext()), \
                     (self.sampling_contracts.sample_scope(args,kwargs) if self.sampling_contracts is not None else contextlib.nullcontext()):
                    return sample_body(*args,**kwargs)
            except BaseException:
                failed=True
                raise
            finally:
                if before is not None and not failed:
                    self.frame_evidence.finish_sample(rank=self.rank,sequence=self.sequence,owner=self.owner,
                        generation=self.generation,counts_before=before,counts=self.counts,failure=self.failure)
        checked_sample = adapter.sample(sample)
        def dispatch_sample(*args, **kwargs):
            call = sample_original if passthrough(self) else checked_sample
            return call(*args, **kwargs)
        self._pin(self.runner, 'sample_tokens', dispatch_sample, permanent=True)
    logits_original = self.model.compute_logits

    def logits(*args, **kwargs):
        if self.owner is not None and not self.daily_suspended and self.recipe['kind']=='matmul':
            from .matmul import HeadMode
            site,module=self.target_cache[self.recipe['name']][0]
            mode=HeadMode(self,site,module)
            with mode:out=logits_original(*args,**kwargs)
            if mode.calls!=1:
                self.failure=self.failure or 'B3_HEAD_REAL_LINEAR_UNPROVEN'
                self.counts[0,2].add_(1)
        else:
            out = logits_original(*args, **kwargs)
        if self.foundation_protocol is not None:self.foundation_protocol.logits(adapter.observed_logits(out))
        if out is not None and self.request_ids:
            if self.owner is not None and not getattr(self,'daily_suspended',False) and self.recipe['kind'] == 'logits':
                # compute_logits returns the gathered vocabulary. An
                # adapter must prove the real vocabulary boundary first.
                vocabulary = getattr(getattr(self.model, 'config', None), 'vocab_size', None)
                if vocabulary is None:
                    vocabulary = getattr(getattr(getattr(self.model, 'config', None), 'text_config', None), 'vocab_size', None)
                require(type(vocabulary) is int and 0 < vocabulary <= out.shape[-1], 'B3_LOGITS_VOCABULARY_UNPROVEN')
                original_logits=out
                out = generic.logits_transform(out, generic.RECIPES[self.recipe['name']],
                    site='model.compute_logits', valid_columns=vocabulary, call_index=self.call_ordinals[0])
                out=self._trace_replacement(self.targets[0],original_logits,out,
                    lambda:generic.logits_transform(original_logits.detach().cpu(),generic.RECIPES[self.recipe['name']],
                        site='model.compute_logits',valid_columns=vocabulary,call_index=self.call_ordinals[0]))
                self.call_ordinals[0] += 1
                if out is not original_logits:
                    self.counts[0, 0].add_(1)
                    self.pending[pointer(out)] = (0, out)
            # Observation must not count as the sampler or downstream consumer.
            with _disable_current_modes():
                # Collect device evidence; copy only when queried at a control boundary.
                if self.measurement or self.owner is not None or self.row is None:
                    actual_ids=adapter.logits_ids(out)
                    evidence_out=adapter.observed_logits(out)
                    joined=(evidence_out.ndim==2 and evidence_out.shape[0]==len(actual_ids) and
                            len(set(actual_ids))==len(actual_ids) and set(actual_ids)==set(self.request_ids))
                    row_ids=actual_ids if joined else self.request_ids
                    for offset,rid in enumerate(row_ids):
                        selected=evidence_out[offset:offset+1] if joined else evidence_out
                        flags = torch.stack((torch.isnan(selected).sum(), torch.isposinf(selected).sum(), torch.isneginf(selected).sum()))
                        entry = self.logits.setdefault(rid, [])
                        if len(entry)>=32:
                            self.failure=self.failure or 'B3_LOGITS_EVIDENCE_STEP_BUDGET'
                            continue
                        retained=sum(step['full'].numel()*step['full'].element_size()
                                     for steps in self.logits.values() for step in steps if step['full'] is not None)
                        full=None
                        if self.measurement:
                            if retained+selected.numel()*selected.element_size()<=32*1024*1024:
                                full=selected.detach().clone()
                            else:self.failure=self.failure or 'B3_MEASUREMENT_32MIB_BUDGET'
                        entry.append(dict(flags=flags, request_row_join=joined,full=full))
                    while len(self.logits)>256:self.logits.pop(next(iter(self.logits)))
        if self.logits_contracts is not None:self.logits_contracts.capture_logits(out)
        return out
    checked_logits = adapter.logits(logits, logits_original)
    def dispatch_logits(*args, **kwargs):
        call = logits_original if passthrough(self) else checked_logits
        return call(*args, **kwargs)
    self._pin(self.model, 'compute_logits', dispatch_logits, permanent=True)



def bind_control(runtime, adapter):
    from .daily_policy import enabled
    if enabled(runtime):return bind_daily_control(runtime, adapter)
    from .runner_control_strict import bind_control as strict
    return strict(runtime, adapter)
