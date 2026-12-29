"""Negative controls for the archived HC evidence, without product imports."""
import copy
import unittest

from tools.service_validation.service_trial21 import (destination_checks, reviewed_scope, catalogue,
                             DESTINATION_NAME, DESTINATION_WHEEL)

dest = destination_checks()


class AdmissionStage(unittest.TestCase):
    def test_read_only_and_trial_are_not_interchangeable(self):
        trial = dict(permit='c'*64)
        passive = dict(reason='ValueError SERVICE_READ_ONLY')
        dest.admission(passive,None)
        dest.admission(trial,trial['permit'])
        for site,permit in [(trial,None),(passive,'c'*64),(trial,'e'*64),
                            ({**trial,**passive},None),({**trial,**passive},'c'*64),({},'')]:
            with self.assertRaises(ValueError):
                dest.admission(site,permit)


def facts(v=False):
    return dict(name=dest.NAME, role=dest.ROLE, row=26, gain=1, semantic_version='3.0.0',
                mode=dest.MODE, handler=dest.MODE, scope=dest.layer(v),
                consumer=dest.V_READER if v else dest.Q_READER)


def records(v):
    width, heads, take = (5120, 32, 10) if v else (2048, 8, 8)
    m = dict(channel=0, channels=4, valid_rows=4, width=width, columns=width,
             selected_heads=take, heads=heads, head_dim=width//take,
             layout=[4, 4, width] if v else [4, 4*width], untouched=12*width,
             producer_pointer_changed=False, original_written=False, index=int(v),
             consumer=(dest.V_PATHS if v else dest.Q_PATHS)[0], changed=8, changed_rows=3,
             spans=[[0, 1], [1, 4]], by_span=[2, 6], residual='d'*64, argument='a'*64,
             projection='f'*64, source='1'*64,
             producer=(dict(boundary='_forward_attention', stage='before_inverse_rope') if v else
                       dict(boundary='_dispatch_qsa', plan=True, stage='before_gate')))
    return {'2-multi': dict(step=1, source=m['source'], output='e'*64,
                            per_request_output=['b'*64, 'c'*64], detail=dict(code='CHANGED', metrics=m))}


def report():
    return dict(role=dest.ROLE, mode=dest.MODE, gain=1, reader=dest.Q_READER, persistent_writes=0,
                deliveries={dest.Q_PATHS[0]: 1}, attempts=dict(attempts=1, hits=1, skips=0,
                failed=0, consumed=1), padding=0, missing=0, rejected=0, first_failure=None,
                membership_sha256='e'*64, skipped={}, readers=2, batches={'2-multi': 1})


class Readback(unittest.TestCase):
    def test_scoped(self):
        build = dict(sha256=DESTINATION_WHEEL)
        self.assertEqual(len(catalogue(build)), 28)
        for model in ('q4', 'v41'):
            for op in ('roles', 'roles-measure', 'roles-load'):
                self.assertEqual(reviewed_scope(build, dict(model=model, operation=op)), {DESTINATION_NAME})
            with self.assertRaises(ValueError):
                reviewed_scope(build, dict(model=model, operation='roles-long'))

    def test_preserve_effective_interval(self):
        for v in (False, True):
            dest.samples(facts(v), records(v))
            for bad in (dict(untouched=0), dict(spans=[[0, 2], [1, 4]]), dict(index=int(not v)),
                        dict(original_written=True), dict(producer_pointer_changed=True), dict(channel=1),
                        dict(by_span=[8, 0]), dict(selected_heads=32), dict(argument='d'*64),
                        dict(consumer='projection.copy_'), dict(columns=16384)):
                r = records(v)
                r['2-multi']['detail']['metrics'].update(bad)
                with self.subTest(v=v, bad=bad), self.assertRaises(ValueError):
                    dest.samples(facts(v), r)

    def test_binding(self):
        for v in (False, True):
            with self.assertRaises(ValueError):
                dest.recipe_check(dict(facts(v), scope=dest.layer(not v)))
            with self.assertRaises(ValueError):
                dest.site_check({'0': {}}, v)

    def test_observed_step(self):
        now = {0: report(), 1: report()}
        old = {0: {}, 1: {}}
        self.assertTrue(dest.wave(now, old, micro=False)['verified'])
        for bad in (dict(deliveries={}), dict(deliveries={dest.Q_PATHS[1]: 1}),
                    dict(first_failure='REFUSED'), dict(membership_sha256='c'*64),
                    dict(padding=2), dict(readers=3)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dest.wave({0: report(), 1: dict(report(), **bad)}, old, micro=False)
        with self.assertRaises(ValueError):
            dest.wave(now, now, micro=False)

    def test_alignment(self):
        first = dest.samples(facts(True), records(True))
        pair = {'0': first, '1': copy.deepcopy(first)}
        dest.cross_samples(pair)
        pair['1']['2-multi']['spans'] = [[0, 2], [2, 4]]
        with self.assertRaises(ValueError):
            dest.cross_samples(pair)
