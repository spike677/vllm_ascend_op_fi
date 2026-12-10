import copy
import types
import unittest
from dcatpfi_tools.b3_daily_consumer_result import downstream_change, finalize, WARNING
from dcatpfi_tools.b3_inject_proof import ProofRejected, proof
from dcatpfi_tools.b3_cli import render
from test_inject_proof import fixture
from test_verified_control import Backend


def output(digest):
    return dict(output=dict(logits=[dict(rank=r,requests=[dict(index=[0],steps=[
        dict(request_row_join=True,logits_sha256=digest)])]) for r in (0,1)]))


class DailyReaderResultTests(unittest.TestCase):
    def test_output_metadata_cannot_replace_real_numerical_change(self):
        a=output('a'*64);b=copy.deepcopy(a);b['output_sha256']='metadata-only-change'
        with self.assertRaisesRegex(ProofRejected,'NO_DOWNSTREAM_CHANGE'):
            downstream_change(a,b,(0,1))
        b=output('b'*64)
        result=downstream_change(a,b,(0,1))
        self.assertEqual(result['changed_choices'],[0])
        self.assertEqual(result['scope'],'request_output_not_per_target')
        self.assertFalse(result['reader_identity_proven'])

    def test_later_position_change_counts_but_length_only_does_not(self):
        a=output('a'*64);b=output('a'*64)
        for rank in a['output']['logits']:
            rank['requests'][0]['steps'].append(dict(request_row_join=True,logits_sha256='a'*64))
        for rank in b['output']['logits']:
            rank['requests'][0]['steps'].append(dict(request_row_join=True,logits_sha256='b'*64))
        self.assertEqual(downstream_change(a,b,(0,1))['changed_choices'],[0])
        with self.assertRaisesRegex(ProofRejected,'NO_DOWNSTREAM_CHANGE'):
            downstream_change(output('a'*64),b,(0,1))

    def test_missing_rank_or_bad_row_join_never_becomes_warning_success(self):
        for mutate,code in (
            (lambda x:x['output']['logits'].pop(),'RANKS_MISSING'),
            (lambda x:x['output']['logits'][1]['requests'][0]['steps'][0].update(request_row_join=False),'ROW_JOIN_MISSING'),
            (lambda x:x['output']['logits'][1]['requests'][0]['steps'][0].update(logits_sha256='c'*64),'RANK_LOGITS_DIFFER'),
            (lambda x:x['output']['logits'][1]['requests'].append(x['output']['logits'][1]['requests'][0]),'CHOICE_DUPLICATE')):
            b=output('b'*64);mutate(b)
            with self.assertRaisesRegex(ProofRejected,code):downstream_change(output('a'*64),b,(0,1))

    def test_strict_proof_rejects_same_missing_consumer_and_daily_preserves_counts(self):
        data=fixture()
        data['statuses'][1]['value']['targets'][0].update(consumed=0,failed=1)
        data['frames'][1]['value']['frames'][0]['target_count_delta']=[[1,0,1]]
        with self.assertRaisesRegex(ProofRejected,'FAILED_OR_STALE_COUNTS'):proof(**data)
        partial=proof(**data,allow_unproven=True)
        warned=finalize(partial,output('a'*64),output('b'*64),(0,1))
        self.assertEqual(warned['code'],WARNING)
        self.assertEqual(warned['ranks'][1]['targets'][0]['consumed'],0)
        self.assertEqual(warned['ranks'][1]['targets'][0]['failed'],1)
        self.assertFalse(warned['qualification_granted'])

    def test_inject_display_names_unrecognized_reader(self):
        result=dict(exit_code=0,verification=dict(code=WARNING,status='HIT_OBSERVED_CONSUMPTION_PARTIAL'))
        lines=render(types.SimpleNamespace(verb='inject',name='activation.zero'),result)
        self.assertIn('已注入，读取者未识别', '\n'.join(lines))
        self.assertNotIn('消费已证实','\n'.join(lines))


class PartialBackend(Backend):
    changed=True
    async def run(self,phase,plan,control):
        result=await super().run(phase,plan,control)
        digest='b'*64 if phase=='fault' and self.changed else 'a'*64
        result.update(output(digest))
        return result


class DailyReaderControlTests(unittest.IsolatedAsyncioTestCase):
    async def test_daily_unknown_reader_keeps_enabled_then_normal_clean(self):
        b=PartialBackend();b.consumer=False;c=b.control()
        result=await c.command('enable',dict(name='n0',owner='new'))
        self.assertEqual(result['exit_code'],0,result)
        self.assertEqual(result['verification']['code'],WARNING)
        self.assertEqual(b.owner,'new')
        cleaned=await c.command('clean',{})
        self.assertEqual(cleaned['exit_code'],0,cleaned)
        self.assertTrue(cleaned['health_check']['bitwise_proven'])
        self.assertIsNone(b.owner)

    async def test_no_downstream_change_has_reason_code_and_standard_cleanup(self):
        b=PartialBackend();b.consumer=False;b.changed=False;c=b.control()
        result=await c.command('enable',dict(name='n0',owner='new'))
        self.assertEqual(result['exit_code'],4,result)
        self.assertEqual(result['code'],'DAILY_CONSUMPTION_UNPROVEN_NO_DOWNSTREAM_CHANGE')
        self.assertTrue(result['automatic_clean'])
        self.assertTrue(result['recovery_proven'])
        self.assertIsNone(b.owner)


if __name__=='__main__':unittest.main()
