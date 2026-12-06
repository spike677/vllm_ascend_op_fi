"""Dedicated read-only extension; no product bootstrap or injection methods."""


class V11SurveyExtension:
    def dcat_v11_survey(self):
        from fault_injection.b3.survey import inspect_worker
        return inspect_worker(self)
