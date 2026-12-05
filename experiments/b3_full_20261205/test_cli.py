import unittest
from dcatpfi_tools.b3_cli import parse,execute,render


class CliTests(unittest.TestCase):
    def test_existing_named_command_and_wrong_clean_does_not_dispatch(self):
        calls=[]
        def rpc(action,payload):
            calls.append(action)
            return dict(exit_code=0,ranks=[dict(value=dict(owner='other',recipe={'name':'b3.row18.norm_output'}))])
        result=execute(parse(['clean b3.row3.activation_precision']),rpc)
        self.assertEqual(result['exit_code'],4);self.assertEqual(calls,['status'])
        calls.clear();execute(parse(['inject b3.row3.activation_precision']),rpc)
        self.assertEqual(calls,['enable'])

    def test_named_success_is_short_and_script_record_is_independent(self):
        for command in ('inject b3.row18.norm_output','clean b3.row18.norm_output'):
            lines=render(parse([command]),dict(exit_code=0,elapsed_seconds=.1))
            self.assertLessEqual(len(lines)+1,5)
        lines=render(parse(['inject b3.row18.norm_output']),dict(exit_code=5,recovery_required=True,code='timeout'))
        self.assertIn('重启',''.join(lines))


if __name__=='__main__':unittest.main()
