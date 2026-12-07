"""v1.1 candidate entry: shared contracts are mandatory, not RPC-selectable."""
import os
from .b3_extension import B3Extension


class V11ContractExtension(B3Extension):
    def _v11_release_monitor(self):
        runtime=self._b3_runtime()
        if not hasattr(runtime,'kv_release_monitor'):
            from fault_injection.b3.kv_release_contract_monitor import KVReleaseMonitor
            from .v11_kv_release import verify_worker_sources
            runtime.kv_release_monitor=KVReleaseMonitor(runtime.rank,runtime.group.members,runtime.boot_id,verify_worker_sources)
            from fault_injection.b3.kv_release_contracts import ReleaseContracts
            runtime.kv_release_contracts=ReleaseContracts(runtime)
        return runtime.kv_release_monitor

    def demoncat_v11_kv_release(self,action,packet):
        runtime=self._b3_runtime()
        if os.environ.get('DCAT_B3_KV_ENGINE')!='1':raise ValueError('V11_KV_ENGINE_AUTHORITY_REQUIRED')
        monitor=self._v11_release_monitor()
        try:
            payload=monitor.receive(action,packet)
            if action=='after_free':
                return dict(rank=runtime.rank,engine_ordinal=monitor.ordinal,observed=True)
            return monitor.acknowledged(action,payload,runtime.page_notice(action,payload))
        except Exception:
            runtime.quarantined=True
            raise

    def demoncat_b3(self, action, payload=None):
        if action.endswith('_contract_start'):
            runtime=self._b3_runtime()
            for name in ('attention_contracts','alias_contracts','kv_backend_contracts'):
                p=getattr(runtime,name,None)
                if p is not None and p.observer is not None:
                    return dict(ok=False,rank=runtime.rank,code=name.upper()+'_OBSERVER_ACTIVE',type='ValueError',audit=runtime.audit())
        if action in ('pre_rope_contract_start','pre_rope_contract_bind','pre_rope_contract_review'):
            runtime=self._b3_runtime()
            try:
                p=runtime.kv_backend_contracts
                if action=='pre_rope_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('PRE_ROPE_PHASE_ONLY')
                    value=p.begin(payload['phase'],pre_rope=True)
                else:
                    if payload not in (None,{}):raise ValueError('PRE_ROPE_NO_EXTERNAL_PROOFS')
                    if action=='pre_rope_contract_bind':
                        from fault_injection.b3.pre_rope_binding import bind
                        value=bind(runtime)
                    else:
                        from fault_injection.b3.kv_backend_binding import review as backend_review
                        from fault_injection.b3.pre_rope_join import review
                        io=backend_review(p.last_report,runtime.kv_release_contracts.last_report)['io']
                        proof=review(p.last_report,io)
                        value=dict(status='OBSERVED',sha256=proof['sha256'],binding_granted=False)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('kv_misdirect_contract_start','kv_misdirect_contract_bind','kv_misdirect_contract_review'):
            runtime=self._b3_runtime()
            try:
                p=runtime.kv_backend_contracts
                if action=='kv_misdirect_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('KV_MISDIRECT_PHASE_ONLY')
                    value=p.begin(payload['phase'],misdirect=True)
                else:
                    if payload not in (None,{}):raise ValueError('KV_MISDIRECT_NO_EXTERNAL_PROOFS')
                    if action=='kv_misdirect_contract_bind':
                        from fault_injection.b3.kv_misdirect_binding import bind
                        value=bind(runtime)
                    else:
                        from fault_injection.b3.kv_backend_binding import review as backend_review
                        from fault_injection.b3.kv_misdirect_join import review
                        io=backend_review(p.last_report,runtime.kv_release_contracts.last_report)['io']
                        proof=review(p.last_report,io)
                        value=dict(status='OBSERVED',sha256=proof['sha256'],binding_granted=False)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('kv_backend_contract_start','kv_backend_contract_stop','kv_backend_contract_page','kv_backend_contract_bind','kv_backend_contract_review'):
            runtime=self._b3_runtime()
            try:
                p=runtime.kv_backend_contracts
                if action=='kv_backend_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('KV_SURVEY_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='kv_backend_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('KV_SURVEY_PAGE_INDEX_ONLY')
                    value=p.page(payload['index'])
                elif action=='kv_backend_contract_stop':
                    if payload not in (None,{}):raise ValueError('KV_SURVEY_NO_EXTERNAL_PROOFS')
                    p.stop();value=p.summary()
                elif action=='kv_backend_contract_review':
                    if payload not in (None,{}):raise ValueError('KV_SURVEY_NO_EXTERNAL_PROOFS')
                    from fault_injection.b3.kv_backend_binding import review
                    proof=review(p.last_report,runtime.kv_release_contracts.last_report)
                    value=dict(status='OBSERVED',sha256=proof['sha256'],calls=len(proof['io']['calls']),binding_granted=False)
                else:
                    if payload not in (None,{}):raise ValueError('KV_SURVEY_NO_EXTERNAL_PROOFS')
                    from fault_injection.b3.kv_backend_binding import bind
                    value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('alias_contract_start','alias_contract_stop','alias_contract_page','alias_contract_bind'):
            runtime=self._b3_runtime()
            try:
                p=runtime.alias_contracts
                if action=='alias_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('ALIAS_CAPTURE_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='alias_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('ALIAS_PAGE_INDEX_ONLY')
                    value=p.page(payload['index'])
                elif action=='alias_contract_stop':
                    if payload not in (None,{}):raise ValueError('ALIAS_NO_EXTERNAL_PROOFS')
                    p.stop();value=p.summary()
                    from fault_injection.b3.attention_alias_binding import review
                    from fault_injection.b3.environment import fingerprint
                    try:
                        proof=review(p.last_report)
                        value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),calls=len(proof['calls']),binding_granted=False)
                    except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error),binding_granted=False)
                else:
                    if payload not in (None,{}):raise ValueError('ALIAS_NO_EXTERNAL_PROOFS')
                    from fault_injection.b3.attention_alias_binding import bind
                    value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('attention_contract_start','attention_contract_stop','attention_contract_page','attention_contract_bind'):
            runtime=self._b3_runtime()
            try:
                p=runtime.attention_contracts
                if action=='attention_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('ATTENTION_CAPTURE_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='attention_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('ATTENTION_PAGE_INDEX_ONLY')
                    value=p.page(payload['index'])
                elif action=='attention_contract_stop':
                    if payload not in (None,{}):raise ValueError('ATTENTION_NO_EXTERNAL_PROOFS')
                    p.stop();value=p.summary()
                    from fault_injection.b3.attention_binding import review
                    from fault_injection.b3.environment import fingerprint
                    try:
                        proof=review(p.last_report)
                        value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),calls=len(proof['calls']),binding_granted=False)
                    except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error),binding_granted=False)
                else:
                    if payload not in (None,{}):raise ValueError('ATTENTION_NO_EXTERNAL_PROOFS')
                    from fault_injection.b3.attention_binding import bind
                    value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('kv_release_contract_start','kv_release_contract_stop','kv_release_contract_page','kv_release_contract_bind'):
            runtime=self._b3_runtime()
            self._v11_release_monitor()
            try:
                p=runtime.kv_release_contracts
                if action=='kv_release_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('KV_RELEASE_CAPTURE_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='kv_release_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('KV_RELEASE_PAGE_INDEX_ONLY')
                    value=p.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('KV_RELEASE_NO_EXTERNAL_PROOFS')
                    if action=='kv_release_contract_stop':
                        p.stop();value=p.summary()
                        from fault_injection.b3.kv_release_contracts import review
                        from fault_injection.b3.environment import fingerprint
                        try:
                            proof=review(p.last_report)
                            value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),calls=len(proof['calls']))
                        except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:
                        from fault_injection.b3.kv_release_contracts import bind
                        value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('native_tail_contract_start','native_tail_contract_stop','native_tail_contract_page','native_tail_contract_bind','native_tail_contract_review'):
            runtime=self._b3_runtime()
            try:
                from fault_injection.b3.native_tail_contracts import NativeTailContracts
                from fault_injection.b3.native_tail_binding import bind
                from fault_injection.b3.native_tail_join import review
                if not hasattr(runtime,'native_tail_contracts'):
                    runtime.native_tail_contracts=NativeTailContracts(runtime)
                p=runtime.native_tail_contracts
                if action=='native_tail_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('NATIVE41_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='native_tail_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('NATIVE41_PAGE_ONLY')
                    value=p.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('NATIVE41_NO_EXTERNAL_PROOFS')
                    if action=='native_tail_contract_stop':
                        p.stop();value=p.summary()
                    elif action=='native_tail_contract_review':
                        try:
                            proof=review(p.last_report,runtime.kv_release_contracts.last_report)
                            value=dict(status='OBSERVED',sha256=proof['sha256'],calls=len(proof['native_proofs']))
                        except ValueError as error:value=dict(status='UNKNOWN',reason=str(error))
                    else:value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('native_input_contract_start','native_input_contract_stop','native_input_contract_page','native_input_contract_bind'):
            runtime=self._b3_runtime()
            try:
                from fault_injection.b3.native_input_contracts import NativeInputContracts,review,bind
                if not hasattr(runtime,'native_input_contracts'):
                    runtime.native_input_contracts=NativeInputContracts(runtime)
                p=runtime.native_input_contracts
                if action=='native_input_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('NATIVE20_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='native_input_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('NATIVE20_PAGE_ONLY')
                    value=p.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('NATIVE20_NO_EXTERNAL_PROOFS')
                    if action=='native_input_contract_stop':
                        p.stop();value=p.summary()
                        try:
                            proof=review(p.last_report)
                            value['review']=dict(status='OBSERVED',sha256=proof['sha256'],calls=len(proof['proofs']))
                        except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('native_row26_contract_start','native_row26_contract_stop','native_row26_contract_page','native_row26_contract_bind'):
            runtime=self._b3_runtime()
            try:
                from fault_injection.b3.native_row26_contracts import NativeRow26Contracts,review,bind
                if not hasattr(runtime,'native_row26_contracts'):
                    runtime.native_row26_contracts=NativeRow26Contracts(runtime)
                p=runtime.native_row26_contracts
                if action=='native_row26_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('NATIVE26_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='native_row26_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('NATIVE26_PAGE_ONLY')
                    value=p.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('NATIVE26_NO_EXTERNAL_PROOFS')
                    if action=='native_row26_contract_stop':
                        p.stop();value=p.summary()
                        try:
                            proof=review(p.last_report)
                            value['review']=dict(status='OBSERVED',sha256=proof['sha256'],calls=len(proof['proofs']))
                        except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('native_collective_contract_start','native_collective_contract_stop','native_collective_contract_page','native_collective_contract_bind'):
            runtime=self._b3_runtime()
            try:
                from fault_injection.b3.native_collective_contracts import NativeCollectiveContracts,review,bind
                if not hasattr(runtime,'native_collective_contracts'):
                    runtime.native_collective_contracts=NativeCollectiveContracts(runtime)
                p=runtime.native_collective_contracts
                if action=='native_collective_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('NATIVE_COLLECTIVE_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='native_collective_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('NATIVE_COLLECTIVE_PAGE_ONLY')
                    value=p.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('NATIVE_COLLECTIVE_NO_EXTERNAL_PROOFS')
                    if action=='native_collective_contract_stop':
                        p.stop();value=p.summary()
                        try:
                            proof=review(p.last_report)
                            value['review']=dict(status='OBSERVED',sha256=proof['native_proof_sha256'],calls=len(proof['calls']))
                        except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('collective_contract_start','collective_contract_stop','collective_contract_page','collective_contract_bind'):
            runtime=self._b3_runtime()
            try:
                p=runtime.collective_contracts
                if action=='collective_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('COLLECTIVE_CAPTURE_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='collective_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('COLLECTIVE_PAGE_INDEX_ONLY')
                    value=p.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('COLLECTIVE_NO_EXTERNAL_PROOFS')
                    if action=='collective_contract_stop':
                        p.stop();value=p.summary()
                        from fault_injection.b3.collective_contracts import review
                        from fault_injection.b3.environment import fingerprint
                        try:
                            proof=review(p.last_report)
                            value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),calls=len(proof['calls']))
                        except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:
                        from fault_injection.b3.collective_contracts import bind
                        value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action.endswith('_contract_start'):
            runtime=self._b3_runtime()
            if runtime.collective_contracts.observer is not None:
                return dict(ok=False,rank=runtime.rank,code='COLLECTIVE_OBSERVER_ACTIVE',type='ValueError',audit=runtime.audit())
        if action in ('sampling_contract_start','sampling_contract_stop','sampling_contract_page','sampling_contract_bind'):
            runtime=self._b3_runtime()
            try:
                p=runtime.sampling_contracts
                if action=='sampling_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('SAMPLING_CAPTURE_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='sampling_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('SAMPLING_PAGE_INDEX_ONLY')
                    value=p.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('SAMPLING_NO_EXTERNAL_PROOFS')
                    if action=='sampling_contract_stop':
                        p.stop();value=p.summary()
                        from fault_injection.b3.sampling_contracts import review
                        from fault_injection.b3.environment import fingerprint
                        try:
                            proof=review(p.last_report)
                            value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),calls=len(proof['calls']))
                        except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:
                        from fault_injection.b3.sampling_contracts import bind
                        value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action.endswith('_contract_start'):
            runtime=self._b3_runtime()
            if runtime.sampling_contracts.observer is not None:
                return dict(ok=False,rank=runtime.rank,code='SAMPLING_OBSERVER_ACTIVE',type='ValueError',audit=runtime.audit())
        if action in ('rope_contract_start','rope_contract_stop','rope_contract_page','rope_contract_bind'):
            runtime=self._b3_runtime()
            try:
                p=runtime.rope_contracts
                if action=='rope_contract_start':
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('ROPE_CAPTURE_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='rope_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('ROPE_PAGE_INDEX_ONLY')
                    value=p.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('ROPE_NO_EXTERNAL_PROOFS')
                    if action=='rope_contract_stop':
                        p.stop();value=p.summary()
                        from fault_injection.b3.rope_contracts import review
                        from fault_injection.b3.environment import fingerprint
                        try:
                            proof=review(p.last_report)
                            value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),calls=len(proof['calls']))
                        except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:
                        from fault_injection.b3.rope_contracts import bind
                        value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('vision_contract_start','vision_contract_stop','vision_contract_page','vision_contract_bind'):
            runtime=self._b3_runtime()
            try:
                p=runtime.vision_contracts
                if action=='vision_contract_start':
                    if runtime.rope_contracts.observer is not None:raise ValueError('ROPE_OBSERVER_ACTIVE')
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('VISION_CAPTURE_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='vision_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('VISION_PAGE_INDEX_ONLY')
                    value=p.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('VISION_NO_EXTERNAL_PROOFS')
                    if action=='vision_contract_stop':
                        p.stop();value=p.summary()
                        from fault_injection.b3.vision_contracts import review
                        from fault_injection.b3.environment import fingerprint
                        try:
                            proof=review(p.last_report)
                            value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),calls=len(proof['calls']))
                        except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:
                        from fault_injection.b3.vision_contracts import bind
                        value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('logits_contract_start','logits_contract_stop','logits_contract_page','logits_contract_bind'):
            runtime=self._b3_runtime()
            try:
                p=runtime.logits_contracts
                if action=='logits_contract_start':
                    if runtime.rope_contracts.observer is not None:raise ValueError('ROPE_OBSERVER_ACTIVE')
                    if runtime.vision_contracts.observer is not None:raise ValueError('VISION_OBSERVER_ACTIVE')
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('LOGITS_CAPTURE_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='logits_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('LOGITS_PAGE_INDEX_ONLY')
                    value=p.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('LOGITS_NO_EXTERNAL_PROOFS')
                    if action=='logits_contract_stop':
                        p.stop();value=p.summary()
                        from fault_injection.b3.logits_contracts import review
                        from fault_injection.b3.environment import fingerprint
                        try:
                            proof=review(p.last_report)
                            value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),heads=len(proof['heads']),samples=len(proof['samples']))
                        except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:
                        from fault_injection.b3.logits_contracts import bind
                        value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('parameter_contract_start','parameter_contract_stop','parameter_contract_page',
                      'parameter_contract_probe','parameter_contract_bind','parameter_snapshot_state'):
            runtime=self._b3_runtime()
            try:
                p=runtime.parameter_contracts
                if action=='parameter_contract_start':
                    if runtime.rope_contracts.observer is not None:raise ValueError('ROPE_OBSERVER_ACTIVE')
                    if runtime.vision_contracts.observer is not None:raise ValueError('VISION_OBSERVER_ACTIVE')
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('PARAMETER_CAPTURE_PHASE_ONLY')
                    value=p.begin(payload['phase'])
                elif action=='parameter_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('PARAMETER_PAGE_INDEX_ONLY')
                    value=p.page(payload['index'])
                elif action=='parameter_contract_probe':value=p.probe(payload)
                else:
                    if payload not in (None,{}):raise ValueError('PARAMETER_NO_EXTERNAL_PROOFS')
                    if action=='parameter_snapshot_state':value=p.snapshot_state()
                    elif action=='parameter_contract_stop':
                        p.stop();value=p.summary()
                        from fault_injection.b3.parameter_contracts import review
                        from fault_injection.b3.environment import fingerprint
                        try:
                            proof=review(p.last_report)
                            value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),parameters=len(proof['parameters']))
                        except ValueError as error:value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:
                        from fault_injection.b3.parameter_contracts import bind
                        value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('quant_contract_start','quant_contract_stop','quant_contract_bind','quant_contract_page'):
            runtime=self._b3_runtime()
            try:
                if action=='quant_contract_start':
                    if runtime.rope_contracts.observer is not None:raise ValueError('ROPE_OBSERVER_ACTIVE')
                    if runtime.vision_contracts.observer is not None:raise ValueError('VISION_OBSERVER_ACTIVE')
                    if runtime.logits_contracts.observer is not None:raise ValueError('QUANT_LOGITS_OBSERVER_ACTIVE')
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('QUANT_CAPTURE_PHASE_ONLY')
                    value=runtime.quant_contracts.begin(payload['phase'])
                elif action=='quant_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('QUANT_CAPTURE_PAGE_INDEX_ONLY')
                    value=runtime.quant_contracts.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('QUANT_BINDING_NO_EXTERNAL_PROOFS')
                    if action=='quant_contract_stop':
                        runtime.quant_contracts.stop()
                        value=runtime.quant_contracts.summary()
                        from fault_injection.b3.quant_contracts import review
                        from fault_injection.b3.environment import fingerprint
                        try:
                            proof=review(runtime.quant_contracts.last_report)
                            value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),
                                pairs=len(proof['pairs']),C06_observed=False)
                        except ValueError as error:
                            value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:
                        from fault_injection.b3.quant_contracts import bind
                        value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('module_contract_start','module_contract_stop','module_contract_bind','module_contract_page'):
            runtime=self._b3_runtime()
            try:
                if action=='module_contract_start':
                    if runtime.rope_contracts.observer is not None:raise ValueError('ROPE_OBSERVER_ACTIVE')
                    if runtime.vision_contracts.observer is not None:raise ValueError('VISION_OBSERVER_ACTIVE')
                    if runtime.logits_contracts.observer is not None:raise ValueError('MODULE_LOGITS_OBSERVER_ACTIVE')
                    if runtime.quant_contracts.observer is not None:raise ValueError('MODULE_OTHER_OBSERVER_ACTIVE')
                    if runtime.parameter_contracts.observer is not None:raise ValueError('MODULE_PARAMETER_OBSERVER_ACTIVE')
                    if not isinstance(payload,dict) or set(payload)!={'phase'}:raise ValueError('MODULE_CAPTURE_PHASE_ONLY')
                    value=runtime.module_contracts.begin(payload['phase'])
                elif action=='module_contract_page':
                    if not isinstance(payload,dict) or set(payload)!={'index'}:raise ValueError('MODULE_CAPTURE_PAGE_INDEX_ONLY')
                    value=runtime.module_contracts.page(payload['index'])
                else:
                    if payload not in (None,{}):raise ValueError('MODULE_BINDING_NO_EXTERNAL_PROOFS')
                    if action=='module_contract_stop':
                        runtime.module_contracts.stop()
                        value=runtime.module_contracts.summary()
                        from fault_injection.b3.module_contracts import review
                        from fault_injection.b3.environment import fingerprint
                        try:
                            proof=review(runtime.module_contracts.last_report)
                            value['review']=dict(status='OBSERVED',sha256=fingerprint(proof),
                                sites=len(proof['sites']),schemas=proof['observed_schemas'])
                        except ValueError as error:
                            value['review']=dict(status='UNKNOWN',reason=str(error))
                    else:
                        from fault_injection.b3.module_contracts import bind
                        value=bind(runtime)
                return dict(ok=True,rank=runtime.rank,value=value)
            except Exception as error:
                return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
        if action in ('foundation_report', 'foundation_idle_clean', 'foundation_finalize'):
            runtime = self._b3_runtime()
            try:
                if action == 'foundation_report':
                    if payload not in (None, {}):raise ValueError('FOUNDATION_REPORT_NO_ARGUMENTS')
                    value = runtime.foundation_protocol.report()
                elif action == 'foundation_idle_clean':
                    from fault_injection.b3.foundation_protocol import idle_clean
                    value = idle_clean(runtime, payload)
                else:
                    from fault_injection.b3.foundation_binding import finalize
                    value = finalize(runtime, payload)
                return dict(ok=True, rank=runtime.rank, value=value)
            except Exception as error:
                return dict(ok=False, rank=runtime.rank, code=str(error), type=type(error).__name__, audit=runtime.audit())
        if action != 'enable':
            return super().demoncat_b3(action, payload)
        runtime = self._b3_runtime()
        payload = payload or {}
        try:
            # Identity refusals participate in the same all-rank pre-write
            # round inside Runtime.enable; do not reject one peer beforehand.
            value = runtime.enable(payload.get('name'), payload.get('owner'), payload.get('generation'),
                control_contract=payload.get('contract') if set(payload) == {'name','owner','generation','contract'} else None)
            from fault_injection.b3.control_contract import validate
            identity = validate(runtime, payload.get('contract'), digest=runtime.recipe_sha256)
            return dict(ok=True, rank=runtime.rank, value=value, contract=identity)
        except Exception as error:
            return dict(ok=False, rank=runtime.rank, code=str(error), type=type(error).__name__, audit=runtime.audit())

    def _b3_runtime(self):
        if os.environ.get('DCAT_V11_CONTRACT_AUTHORITY') != 'dedicated-contract-candidate':
            raise ValueError('V11_CONTRACT_STARTUP_AUTHORITY_REQUIRED')
        if os.environ.get('DCAT_B3_AUTHORITY') != 'dedicated-candidate':
            raise ValueError('B3_STARTUP_AUTHORITY_REQUIRED')
        if not hasattr(self, '_b3_candidate'):
            mode = os.environ.get('DCAT_B3_MODE', 'daily')
            if mode == 'acceptance' and os.environ.get('DCAT_B3_ACCEPTANCE_AUTHORITY') != 'evidence-only':
                raise ValueError('B3_ACCEPTANCE_AUTHORITY_REQUIRED')
            from fault_injection.b3.contract_runtime import create_store
            from fault_injection.b3.runtime import Runtime
            # Inventory is independent of Runtime's old semantic resolver.
            store = create_store(self)
            self._b3_candidate = Runtime(self, mode=mode, contract_store=store)
        if self._b3_candidate.contract_store is None:
            raise ValueError('V11_SHARED_CONTRACT_STORE_REQUIRED')
        return self._b3_candidate
