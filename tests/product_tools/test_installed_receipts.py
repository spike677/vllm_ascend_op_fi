"""The archive reader is for historical evidence, independent of current activation."""
from copy import deepcopy
import unittest

from tools.service_validation.installed_receipts import fingerprint, query_evidence, reviewed_pair


class Observer(unittest.TestCase):
    def setUp(self):
        self.software = {'fault_injection/b3/service_catalogue.py':'declared'}
        self.cycle = dict(variant='original', public='visible', generation=9, program='dcat',
                          hits=[3,3], calls=[3,3], images=[4,3])
        self.recipe = dict(consumer='position', name='original', mode='image', gain=1,
                           semantic_version='1.0', row=20)
        self.reply = dict(active_key=dict(key=['server','mine',9,'original']),
                          service='server', public_name='visible', exit_code=0, qualification_granted=False,
                          ranks=[], identity=[])
        for rank, reads in zip([7,3], [4,3]):
            ident = dict(rank=rank, tp=[rank], ep=[7,3], boot='boot'+str(rank),
                         software=dict(loaded=self.software.copy(), sha256='installed'))
            self.reply['identity'].append(ident)
            report = dict(mode='image', gain=1, reader='position', readers=reads,
                          visual=dict(images=reads,patches=10), attempts=dict(hits=3,consumed=3,failed=0))
            self.reply['ranks'].append(dict(rank=rank,ok=True,value=dict(owner='mine',
                                     recipe=self.recipe.copy(), report=report)))

    def replay(self):
        return query_evidence(self.reply, self.cycle, self.software)

    def test_images_and_invocations_are_different_units(self):
        seen = self.replay()['workers']
        self.assertEqual([x['calls'] for x in seen], [3,3])
        self.assertEqual([x['reads'] for x in seen], [4,3])
        self.assertEqual([x['rank'] for x in seen], [7,3])

    def test_bad_provenance_fails(self):
        for label, path, replacement in [
            ('QUERY_IDENTITY',('active_key','key',2),10),
            ('QUERY_IDENTITY',('service',),'other'),
            ('QUERY_MEMBERS',('ranks',1,'rank'),7),
            ('QUERY_TP',('identity',1,'tp'),[13]),
            ('QUERY_GROUPS',('identity',1,'tp'),[7,3]),
            ('LOADED_SOURCE',('identity',1,'software','loaded'),{'changed':'declared'}),
            ('QUERY_OWNER',('ranks',1,'value','owner'),'another'),
            ('QUERY_RECIPE',('ranks',1,'value','recipe','semantic_version'),'2.0'),
            ('QUERY_RECIPE',('ranks',1,'value','report','reader'),'later'),
            ('QUERY_CONSUMPTION',('ranks',1,'value','report','attempts','failed'),1),
            ('QUERY_IMAGES',('ranks',1,'value','report','visual','images'),4)]:
            with self.subTest(path=path):
                data = deepcopy(self.reply)
                obj = data
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = replacement
                with self.assertRaisesRegex(ValueError,label):
                    query_evidence(data, self.cycle, self.software)

    def test_real_group_and_operation_are_required(self):
        dispatch = dict(consumer='position', group=[7,3], op='SUM', dtype='bf16')
        self.cycle['sum'] = dict(dispatch=dispatch, native_proven=False)
        for ident, row in zip(self.reply['identity'], self.reply['ranks']):
            ident['tp'] = [7,3]
            row['value']['report'].update(sums=3, group=[7,3], native_proven=False, readers=3)
        self.assertEqual(self.replay()['workers'][1]['sums'],3)
        for override in (dict(op='MAX'), dict(group=[3,7]), dict(dtype='int8')):
            with self.subTest(override=override):
                self.cycle['sum']['dispatch'] = {**dispatch, **override}
                with self.assertRaisesRegex(ValueError,'QUERY_SUM'):
                    self.replay()

    def test_decision_is_bound_to_this_archive_and_program_pair(self):
        observations = [self.replay()]
        source = [deepcopy(self.cycle)]
        self.cycle.update(program='dcatpfi-registry',generation=10)
        self.reply['active_key']['key'][2] = 10
        observations.append(self.replay())
        source.append(self.cycle)
        pair = dict(public='visible',internal='original',artifact='wheel',archive='tar')
        review = dict(public='visible', wheel='wheel', archive='tar', model='q4',
                      source='receipt.json', report_sha256='sha', row=20,
                      automatic_grant=False, grade='部分机理一致', scope='patch', basis='two entries',
                      invariants='spans', counterexample='changed image', version='1.0', reader='position',
                      queries=observations, pair_sha256=fingerprint([source,observations]))

        def verify(**changes):
            return reviewed_pair('receipt.json',20,'q4',{'cycles':source},'sha',pair,{**review,**changes})

        self.assertEqual(verify()['grade'],'部分机理一致')
        for bad in (dict(model='v41'),dict(wheel='later'),dict(reader='later'),dict(version='new'),
                    dict(grade='pass'),dict(archive='other'),dict(automatic_grant=True),dict(basis='')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify(**bad)
        source[1]['calls'][0] += 1
        with self.assertRaisesRegex(ValueError, 'REVIEW_PAIR'):
            verify()
