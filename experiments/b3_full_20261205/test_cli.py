import unittest
from dcatpfi_tools.b3_cli import parse,execute,render
from dcatpfi_tools.b3_display import description,location
from fault_injection.b3.recipes import RECIPES
from fault_injection.b3.group import Group


class CliTests(unittest.TestCase):
    def test_four_rank_unverified_notice_and_tp2_only_refusal_stay_distinct(self):
        name='b3.row18.norm_output';definition=dict(name=name,**RECIPES[name])
        values=[dict(recipe=definition,supported=True,targets=[],
                     environment=dict(state='available_unvalidated',reason='ENVIRONMENT_NOT_YET_VALIDATED',environment_sha256='a'*64),
                     applicability=Group((8,10,12,14),i).applicability('replicated')) for i in range(4)]
        result=dict(exit_code=0,ranks=[dict(rank=r,value=v) for r,v in zip((8,10,12,14),values)])
        show=render(parse(['show',name]),result)
        self.assertIn('未验证',show[-1]);self.assertLessEqual(len(show)+1,5)
        for verb in ('inject','query','clean'):
            lines=render(parse([verb,name]),result)
            self.assertIn('未验证',lines[-1]);self.assertLessEqual(len(lines)+1,5)
        kv='b3.row14.key_integer_quant.token_post'
        listed=dict(exit_code=0,ranks=[dict(rank=i,value=dict(recipes={
            name:values[i],kv:dict(supported=False,environment=dict(state='unavailable',reason='TP_UNSUPPORTED'),
                applicability=Group((8,10,12,14),i).applicability('kv_head'))})) for i in range(4)])
        lines=render(parse(['list']),listed)
        self.assertIn('norm.output_gain  可用；环境未验证',lines)
        self.assertIn('kv.key_quant.int4.token_post  当前环境不适用；TP_UNSUPPORTED',lines)

    def test_all_67_descriptions_use_live_locations_and_short_output(self):
        self.assertEqual(len(RECIPES),67)
        for name,body in RECIPES.items():
            definition=dict(name=name,**body)
            value=dict(recipe=definition,supported=True,environment=dict(state='available_unvalidated',environment_sha256='a'*64),targets=[
                dict(name='model.layers.3.self_attn.o_proj'),dict(name='model.layers.7.self_attn.o_proj')])
            lines=render(parse(['show',name]),dict(exit_code=0,ranks=[dict(rank=0,value=value),dict(rank=1,value=value)]))
            self.assertEqual(len(lines)+1,5)
            self.assertIn('2 层，2 个位置',lines[2])
            self.assertNotIn(body['scope'],lines[2])
            self.assertTrue(description(definition)[0])

    def test_missing_probe_or_rank_is_unknown_not_available(self):
        for rows in ([dict(value={'supported':True})], [dict(rank=0,value={'supported':True})]):
            lines=render(parse(['show','norm.output_gain']),dict(exit_code=0,ranks=rows))
            self.assertIn('兼容性未知',lines)

    def test_location_never_guesses_or_hides_rank_differences(self):
        definition=RECIPES['b3.row18.norm_output']
        self.assertIn('未提供',location(definition,[{}]))
        a=dict(targets=[dict(name='model.layers.0.norm')]);b=dict(targets=[dict(name='model.layers.1.norm')])
        self.assertIn('各 rank 位置不同',location(definition,[a,b]))
        self.assertNotIn('2 层',location(definition,[a,b]))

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
