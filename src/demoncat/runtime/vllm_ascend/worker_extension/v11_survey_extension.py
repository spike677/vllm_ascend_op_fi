"""Dedicated read-only extension; no product bootstrap or injection methods."""


class V11SurveyExtension:
    def dcat_v11_contract_survey(self, control_round=None):
        from fault_injection.b3.contract_survey import inspect_worker
        if control_round is not None:
            import re
            if not isinstance(control_round, str) or not re.fullmatch('[0-9a-f]{32}', control_round):
                raise ValueError('CONTRACT_SURVEY_CONTROL_ROUND_INVALID')
        return inspect_worker(self, control_round=control_round)

    def dcat_v11_contract_capture(self, action, payload=None):
        import os
        if os.environ.get('DCAT_CONTRACT_SURVEY_AUTHORITY') != 'dedicated-readonly-only':
            raise ValueError('CONTRACT_SURVEY_AUTHORITY_REQUIRED')
        payload = payload or {}
        if action == 'start':
            if getattr(self, '_dcat_contract_observer', None) is not None:
                raise ValueError('CONTRACT_CAPTURE_ALREADY_EXISTS')
            channels=payload.get('channels','legacy')
            if channels not in ('legacy','three_channel'):
                raise ValueError('CONTRACT_CAPTURE_CHANNELS_INVALID')
            options=dict(rank=self.rank,max_events=payload.get('max_events',50000),max_bytes=payload.get('max_bytes',64*1024*1024))
            if channels=='three_channel':
                from fault_injection.b3.three_channel_observer import ThreeChannelObserver
                from fault_injection.b3.readonly_api_profile import targets
                points,missing=targets(self.model_runner.model)
                observer=ThreeChannelObserver(self.model_runner.model,self.model_runner,api_targets=points,**options)
                observer.api_inventory.extend(missing)
            else:
                from fault_injection.b3.contract_observer import ReadonlyObserver
                observer=ReadonlyObserver(self.model_runner.model,self.model_runner,**options)
            observer.install()
            self._dcat_contract_observer = observer
            return observer.page(0, 1)
        observer = getattr(self, '_dcat_contract_observer', None)
        if observer is None:
            raise ValueError('CONTRACT_CAPTURE_NOT_INSTALLED')
        if action == 'stop':
            observer.remove()
            return observer.page(0, 1)
        if action == 'page':
            cursors = payload.get('rank_cursors')
            if cursors is not None:
                if not isinstance(cursors, dict) or str(self.rank) not in cursors:
                    raise ValueError('CONTRACT_CAPTURE_RANK_CURSOR_MISSING')
                cursor = cursors[str(self.rank)]
            else:
                cursor = payload.get('cursor', 0)
            return observer.page(cursor, payload.get('limit', 128))
        raise ValueError('CONTRACT_CAPTURE_ACTION_INVALID')

    def dcat_v11_survey(self):
        from fault_injection.b3.survey import inspect_worker
        return inspect_worker(self)
