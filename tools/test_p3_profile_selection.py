"""Execute controller selection/preparation AST without starting a service."""
import ast
from pathlib import Path
import types
import unittest

PATH=Path(__file__).with_name('p3_full_profile_control_window.py')


def assignment(name):
    return next(n for n in ast.walk(ast.parse(PATH.read_bytes())) if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))


class Profiles(unittest.TestCase):
    def test_launch_groups_reach_controller_precheck(self):
        tree=ast.parse(PATH.read_bytes())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.Assert)
                  and isinstance(n.msg,ast.Constant) and n.msg.value=='DAILY_PROFILE_NOT_WIRED')
        for group in ('r1','variants','roles','isolated','weights','logits','communication','attention'):
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(PATH),'exec'),{'group':group})
        with self.assertRaises(AssertionError):
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(PATH),'exec'),{'group':'unknown'})

    def test_default_variants_runs_requested_group_not_all_catalogue(self):
        node=assignment('remaining')
        env=dict(group='variants',requested_names=None,names=['r1'],REGISTRY={'recipes':{'extra':{'public_name':'other'}}})
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(PATH),'exec'),env)
        self.assertEqual(env['remaining'],['r1'])

    def test_variants_and_roles_use_r1_originals_including_batch(self):
        node=assignment('all_records')
        for group in ('r1','variants','roles','isolated'):
            def wrong_group(*args):raise AssertionError('unexpected grouped originals')
            env=dict(group=group,m=types.SimpleNamespace(NAMES=('a',)),
                     q=types.SimpleNamespace(NAMES=('b',),A19=set(),originals=lambda *args:{'a':1,'b':2}),
                     grouped=types.SimpleNamespace(originals=wrong_group))
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(PATH),'exec'),env)
            self.assertEqual(env['all_records'],{'a':1,'b':2})

    def test_role_name_is_not_used_as_r1_request_key(self):
        tree=ast.parse(PATH.read_bytes())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
                  and ast.unparse(n.test)=='requested_names is not None')
        for group,name,expected in [('roles','column',['r1']),('isolated','column',['r1']),('variants','r1',('r1',))]:
            env=dict(group=group,requested_names=[name],names=['r1'],REGISTRY={'recipes':{'internal':{'public_name':'column'}}})
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(PATH),'exec'),env)
            self.assertEqual(env['names'],expected)
        env.update(group='roles',requested_names=['unknown'])
        with self.assertRaisesRegex(AssertionError,'UNKNOWN_OR_DUPLICATE'):
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(PATH),'exec'),env)


if __name__=='__main__':unittest.main()
