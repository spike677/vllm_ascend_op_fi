import unittest
from weekend_card_guard import decide

def container(cards,name='/atk-job',labels=None):
    return dict(Name=name,Config=dict(Labels=labels or {}),HostConfig=dict(Devices=[dict(PathOnHost='/dev/davinci'+str(n)) for n in cards]))

class Tests(unittest.TestCase):
    def test_only_target_cards(self):
        for cards in ([2],[5],[2,5]): self.assertEqual(decide(container(cards)),'STOP')
        self.assertEqual(decide(container([0,1])),'UNRELATED')
        self.assertEqual(decide(container([2,3])),'MIXED_CARDS_REPORT_ONLY')
    def test_owned_and_observed(self):
        self.assertEqual(decide(container([2],labels={'owner':'demoncat'})),'OWNED')
        self.assertEqual(decide(container([2],name='/dcat-daily-w58')),'OWNED')
        self.assertEqual(decide(container([]),[5]),'STOP')
        self.assertEqual(decide(container([2]),[3]),'MIXED_CARDS_REPORT_ONLY')
    def test_all_non_task_names(self):
        self.assertEqual(decide(container([5],name='/new-batch-name')),'STOP')

if __name__=='__main__':unittest.main()
