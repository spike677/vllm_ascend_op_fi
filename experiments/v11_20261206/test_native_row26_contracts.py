import copy
import types
import unittest
from fault_injection.b3.native_row26_contracts import agree,IDS,NAME
from fault_injection.b3.entry_contract_catalog import REGISTRY


class Native26BindingTests(unittest.TestCase):
    def runtime(self,members,change=None):
        def exchange(packet):
            rows=[dict(packet,rank=i) for i in members]
            return change(rows) if change else rows
        return types.SimpleNamespace(rank=members[0],group=types.SimpleNamespace(members=members),exchange=exchange)

    def test_all_members_agree_cpu_only(self):
        for members in ((0,1),(0,1,2,3)):
            agree(self.runtime(members),dict(reason=None,frames='same',sources='same'))

    def test_missing_duplicate_refused_and_different_frames(self):
        def refused(rows):rows[1]['reason']='PRIVATE_RESTORE_FAILED';return rows
        def changed(rows):rows[1]['frames']='other';return rows
        for change in (lambda rows:rows[:1],lambda rows:[rows[0],rows[0]],refused,changed):
            with self.assertRaises(ValueError):agree(self.runtime((0,1),change),dict(reason=None,frames='same',sources='same'))

    def test_runtime_and_geometry_sources_are_pinned(self):
        import hashlib,inspect
        from pathlib import Path
        from fault_injection.b3 import native,row26,row26_geometry
        from fault_injection.b3.native_row26_contracts import FROZEN
        for name,module in (('native',native),('row26',row26),('row26_geometry',row26_geometry)):
            self.assertEqual(hashlib.sha256(Path(inspect.getsourcefile(module)).read_bytes()).hexdigest(),FROZEN[name])

    def test_only_existing_row26_contracts_and_name(self):
        required=set(REGISTRY['recipes'][NAME]['required_contract_ids'])
        self.assertEqual(required-set(IDS),{'C23','C36','C37','C38'})


if __name__=='__main__':unittest.main()
