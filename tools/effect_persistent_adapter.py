"""Test evidence bridge for the existing persistent host and ingress protocol."""
from tools.product_effect_adapter import ProductSession,ProductAdapter
from tools.product_effect_probe import COUNTERS,require
from demoncat.runtime.vllm_ascend.worker_extension.product_host import released_resources


class PersistentSession(ProductSession):
    def evidence(self):
        d=self.stopped
        require(d['recovery'].get('restored') is True and released_resources(d['cleanup']),
            'PERSISTENT_RECOVERY_UNPROVEN')
        from tools.effect_recovery_protocol import automatic_canary
        canary=automatic_canary(self,d)
        if canary is True:require(d['canary']['before']==d['canary']['after'],'PERSISTENT_CANARY_NOT_EXACT')
        rows=[]
        for receipt in d['cleanup']['unregister']:
            rank=receipt['worker']['rank'];s=receipt['response']['provider_state']
            require(receipt['attachment']['tenant_id']==self.client.identity.tenant_id,'PERSISTENT_TENANT_MISMATCH')
            if s.get('region_events') is not None:
                from tools.effect_kv import row_evidence
                row=row_evidence(s,rank,self.owner);row['canary_exact']=canary;rows.append(row);continue
            if s.get('derived_copy')=='SOURCE_AUDITED_NO_DERIVED_COPIES':
                from tools.effect_vocab_guard import row_evidence
                row=row_evidence(s,rank,self.owner);row['canary_exact']=canary;rows.append(row);continue
            body=s.get('derived_copy')=='SOURCE_AUDITED_SINGLE_NZ_BODY_AUXILIARIES_UNCHANGED'
            require(s.get('failure') is None and (s.get('derived_copy')=='original_object' or body),
                'PERSISTENT_DERIVED_COPY_NOT_RESTORED')
            if body:
                proofs=s.get('physical_byte_proofs',{})
                require(set(proofs)>={'weight','weight_scale','weight_offset','weight_scale_fp32'}
                    and proofs['weight'].get('format')==29 and all(type(p.get('bytes')) is int and p['bytes']>0
                    and p.get('includes_padding') is True and p.get('before_sha256')
                    and len(p['before_sha256'])==64 and p['before_sha256']==p.get('restored_sha256') for p in proofs.values()),
                    'PERSISTENT_PHYSICAL_STORAGE_RESTORE_UNPROVEN')
            events=s.get('events',[]);readers=s.get('readers',[])
            require(events and readers and s.get('reader_observations')==len(readers),'PERSISTENT_READERS_REQUIRED')
            require(all(e.get('restore_kind')=='BYTE_EXACT_SAME_ALLOCATION_GENERATION' and e.get('consumed')==1
                and e.get('restored')==1 and e.get('failed')==0 for e in events),'PERSISTENT_REGION_RESTORE_UNPROVEN')
            require(all(r.get('request_id') and r.get('device_read_complete') is True
                and r.get('consumer')=='npu::npu_quant_matmul'
                and r.get('consumed_changed_body' if body else 'consumed_changed_scale') is True
                and (not body or r.get('scale_reader_proven') is True) for r in readers),
                'PERSISTENT_REAL_CONSUMER_UNPROVEN')
            require(s.get('recovery')==dict(bytes_restored=True,resources_zero=True),'PERSISTENT_RESOURCES_REMAIN')
            counts={k:sum(e[k] for e in events) for k in COUNTERS}
            rows.append(dict(rank=rank,owner=self.owner,provider_owner=s['owner'],counts=counts,
                changed_elements=sum(e['changed_elements'] for e in events),reader_observations=len(readers),
                count_basis='PERSISTENT_REGION_WRITES; reader locations reported separately',
                request_ids=sorted({r['request_id'] for r in readers}),consumer=True,bytes_restored=True,
                resources_zero=True,canary_exact=canary,
                evidence_paths=['disabled.cleanup.unregister.*.response.provider_state','disabled.canary']))
        require(sorted(r['rank'] for r in rows)==list(range(len(self.worker_identity))),'PERSISTENT_RANKS_INCOMPLETE')
        return dict(ranks=rows,logits_changed=None)


class PersistentAdapter(ProductAdapter):
    def new_session(self):
        self.active_session=PersistentSession(self.client_factory());return self.active_session

    def infer(self,prompts,sampling):
        # The trusted harness is the sole HTTP client in the network-none
        # namespace. Never release the paused ingress to obtain OFF evidence.
        client=self.active_session.client;gate=client.ingress
        if not gate.snapshot()['accepting']:
            client._pause()
            with gate.canary_request(client.identity.owner,client.canary_request):
                reply=self.sender(prompts,sampling)
            client._pause()
            return reply
        from tools.effect_recovery_protocol import protocol,MEASURED
        # B.2 normal traffic must use the existing all-rank host control
        # boundary as well as its ingress token. The acceptance-only OFF
        # observations above retain the paused-entry recovery protocol.
        boundary=client.request if protocol(self.active_session)==MEASURED else gate.request
        with boundary(client.canary_request):return self.sender(prompts,sampling)
