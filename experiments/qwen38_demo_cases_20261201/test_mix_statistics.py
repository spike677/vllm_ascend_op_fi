import unittest
from mix_statistics import prefill_gate


class PrefillGateTest(unittest.TestCase):
    def test_four_sequential_prefills(self):
        seen=set()
        for i in range(4):
            self.assertTrue(prefill_gate([str(i)],[7],[0],[7],seen))
            seen.add(str(i))
            for n in (7,8,9):
                self.assertFalse(prefill_gate([str(i)],[1],[n],[7],seen))

    def test_batch_eight_prefill(self):
        self.assertTrue(prefill_gate(list('abcdefgh'),[19]*8,[0]*8,[19]*8,set()))

    def test_partial_and_mixed_rejected(self):
        for counts, computed in (([3,7],[0,0]),([7,1],[0,7])):
            with self.assertRaisesRegex(RuntimeError,'SINGLE_COMPLETE'):
                prefill_gate(['a','b'],counts,computed,[7,7],set())

    def test_missing_not_defaulted(self):
        with self.assertRaisesRegex(RuntimeError,'METADATA_MISSING'):
            prefill_gate(['a'],[7],None,[7],set())

    def test_duplicate_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'DUPLICATE'):
            prefill_gate(['a'],[7],[0],[7],{'a'})

    def test_close_restores_only_observer_owned_forward(self):
        import torch
        from types import SimpleNamespace
        from mix_statistics import MixStatistics
        for foreign in (False,True):
            model=torch.nn.Linear(2,2)
            observer=MixStatistics.__new__(MixStatistics)
            observer.active=observer.enabled=False
            observer.wrapper=lambda:None
            observer.saved=lambda:1
            observer.runner=SimpleNamespace(_prepare_inputs=observer.wrapper)
            observer.present=True;observer.model=model
            original=lambda x:x
            installed=lambda x:x
            installed.__module__='msprobe.test'
            model.forward=installed
            observer.forward_before=[(model,True,original)]
            observer.observer_forwards={id(model):installed}
            observer.hook_ids=set();observer.alias_globals=[]
            if foreign:
                third_party=lambda x:x
                model.forward=third_party
                with self.assertRaisesRegex(AssertionError,'OWNER_CHANGED'):
                    observer.close_research_observer()
                self.assertIs(model.forward,third_party)
            else:
                result=observer.close_research_observer()
                self.assertIs(model.forward,original)
                self.assertTrue(result['alias_boundary_wrappers_restored'])


class TwoForwardGateTest(unittest.TestCase):
    def test_sequential_and_batch_two_steps_only(self):
        from mix_statistics import capture_gate
        for ids in (['a'],list('abcdefgh')):
            pref=set();dec=set();lengths=list(range(8,8+len(ids)))
            self.assertEqual(capture_gate(ids,lengths,[0]*len(ids),lengths,pref,dec),'prefill')
            pref.update(ids)
            self.assertEqual(capture_gate(ids,[1]*len(ids),lengths,lengths,pref,dec),'decode1')
            dec.update(ids)
            for step in range(1,4):
                self.assertIsNone(capture_gate(ids,[1]*len(ids),[n+step for n in lengths],lengths,pref,dec))
    def test_decode_requires_prefill_and_unique(self):
        from mix_statistics import capture_gate
        with self.assertRaisesRegex(RuntimeError,'WITHOUT_PREFILL'):
            capture_gate(['a'],[1],[8],[8],set(),set())
        with self.assertRaisesRegex(RuntimeError,'DUPLICATE_DECODE1'):
            capture_gate(['a'],[1],[8],[8],{'a'},{'a'})
    def test_mixed_first_and_later_decode_rejected(self):
        from mix_statistics import capture_gate
        with self.assertRaisesRegex(RuntimeError,'COMPLETE_DECODE1'):
            capture_gate(['a','b'],[1,1],[8,10],[8,9],{'a','b'},set())
