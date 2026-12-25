"""CPU checks for MRv2's native penalty order and mixed Han prose."""
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS

import torch

from dcatpfi_tools.effect_channels import SCRIPTS, han_context
from dcatpfi_tools.effect_distribution import Distribution, NAMES, Row, budget_for
from dcatpfi_tools.effect_sampling import Sampling
from test_effect_channels import Tokens, phase
from test_effect_linear import Linear
from test_effect_repeat import extend, logits, repeat
from test_effect_sampling import V2, V2Sampler, W, scores
from test_effect_think import ThinkTokens


def penalize(values, factor):
    # Same sign convention as the native kernel, only for seen tokens.
    return torch.where(values>0,values/factor,values*factor)


class PenaltySampler(V2Sampler):
    def __init__(self):
        super().__init__()
        self.factors = {}

    def add_request(self, req_idx, sampling_params):
        self.factors[req_idx] = sampling_params.repetition_penalty
        return super().add_request(req_idx,sampling_params)

    def apply_sampling_params(self, logits, expanded_idx_mapping, idx_mapping, idx_mapping_np,
                              pos, input_ids, expanded_local_pos, seq_lens_upper_bound_np):
        self.before_penalty = logits.clone()
        out = logits.float().clone()
        for i,slot in enumerate(idx_mapping_np):
            state = self.req_states
            seen = state.all_token_ids.gpu[slot,:state.total_len.gpu[slot]].unique()
            out[i,seen] = penalize(out[i,seen],self.factors[slot])
        self.after_penalty = out.clone()
        return out


class RepeatBudget(unittest.TestCase):
    def test_only_mrv2_high_repeat_gets_extra_room(self):
        for kind,limits in [('MRv1',(2.,5.,10.)),('MRv2',(2.,5.5,11.))]:
            for level,cap in zip(('low','medium','high'),limits):
                allowance = 2. if kind=='MRv2' and level=='high' else 0.
                self.assertEqual(budget_for(kind,NAMES[0],level)[1],cap+allowance)
                for name in (NAMES[1],NAMES[3]):
                    self.assertEqual(budget_for(kind,name,level)[1],cap)
                for name in (NAMES[2],*SCRIPTS):
                    self.assertEqual(budget_for(kind,name,level)[1],2*cap)

    def test_256_prompt_positive_negative_and_re_registration(self):
        t = ThinkTokens()
        r = V2()
        r.sampler = PenaltySampler()
        h = Sampling(r,t,len(t.parts),[t.eos_token_id],42,NAMES[0],'high',scope='body')
        h.attach()
        self.addCleanup(h.detach)
        state = r.sampler.req_states
        ids = t.seq('<think>','春','</think>',*'甲乙丙丁')
        end = 256+len(ids)
        state.prompt_len.gpu.fill_(256)
        state.prefill_len.gpu.fill_(256)
        state.total_len.gpu.fill_(end)
        state.all_token_ids.gpu = torch.full((3,end+8),t.ids['春'])
        state.all_token_ids.gpu[:,256:end] = torch.tensor(ids)
        r.batch.p = [end-1,end-1]
        for slot,factor in [(2,1.15),(0,1.)]:
            r.sampler.add_request(slot,NS(repetition_penalty=factor))
        candidate = t.ids['甲']
        for leader in (18.,-12.):
            x = logits(t,2)
            x[:,t.ids['天']] = leader
            x[:,candidate] = leader-8.
            original = x.clone()
            self.assertEqual(r.sample(x,r.batch).tolist(),[candidate,candidate])
            self.assertIsNone(h.reason)
            self.assertTrue(torch.equal(x,original))
            boosted = r.sampler.before_penalty[:,candidate]
            # Without the allowance the same native operation loses to the leader.
            self.assertLess(penalize(boosted[1],1.15),leader)
            self.assertGreater(r.sampler.after_penalty[0,candidate],leader)
            self.assertGreater(boosted[0],boosted[1])
            self.assertLessEqual(float(boosted[0]-boosted[1]),2.00001)
            self.assertLessEqual(float(boosted[0]-x[0,candidate]),13.)
        r.sampler.add_request(2,NS(repetition_penalty=1.))
        r.sample(x,r.batch)
        self.assertTrue(torch.equal(*r.sampler.before_penalty))

    def test_no_compensation_for_missing_invalid_or_discounted_penalty(self):
        t = Tokens()
        row = Row('r',4,1,t.seq(*'甲乙丙丁'))
        variants = [replace(row,repetition_penalty=p) for p in
                    (1.,None,False,0.,.85,float('inf'),float('nan'),'1.5')]
        x = logits(t,len(variants))
        x[:,t.ids['天']] = 18.
        x[:,t.ids['甲']] = 10.
        y,_,_ = repeat(t).apply(x,variants)
        self.assertTrue(torch.equal(y,y[0].expand_as(y)))

    def test_extreme_gaps_native_stops_and_masks_still_win(self):
        t = Tokens()
        row = Row('r',4,1,t.seq(*'甲乙丙丁'),repetition_penalty=2.)
        x = logits(t,4)
        x[:,t.ids['天']] = 18.
        x[:,t.ids['甲']] = 10.
        x[0,t.ids['甲']] = 1.
        x[1,t.eos_token_id] = 17.75
        x[2,list(row.tail)] = -torch.inf
        x[3,t.ids['<|message|>']] = 19.
        y,n,m = repeat(t).apply(x,[row]*4)
        self.assertEqual((n,m),(1,1))
        self.assertLessEqual(y[0,t.ids['甲']]-x[0,t.ids['甲']],13.)
        self.assertTrue(torch.equal(y[1:],x[1:]))
        self.assertEqual(y[0].argmax().item(),t.ids['天'])

    def test_conditional_rows_share_one_request_not_one_batch_penalty(self):
        for method,n in [('mtp',3),('dflash',5)]:
            r = Linear(method,n,accepted=0)
            h = Sampling(r,r.tokenizer,W,[7],42,NAMES[0],'high',spec=r.spec)
            h.attach()
            try:
                for slot,p in ((2,1.25),(0,1.)):
                    r.sampler.add_request(slot,NS(repetition_penalty=p))
                observed = []
                apply = h.algorithm.apply
                def trace(x,rows,**kwargs):
                    observed.extend(row.repetition_penalty for row in rows)
                    return apply(x,rows,**kwargs)
                h.algorithm.apply = trace
                r.sample(scores(n+2),r.batch)
                self.assertIsNone(h.reason)
                self.assertEqual(observed,[1.25]*(n+1)+[1.])
                self.assertEqual(h.counts['accepted_drafts'],0)
            finally:
                h.detach()
            self.assertFalse(h.hooks or h.stop_slots)


class HanPassages(unittest.TestCase):
    def test_chinese_prose_tolerates_dates_measurements_and_acronyms(self):
        for text in ('春天到了','今天是2026年12月，天气晴朗。','支持 GPU 和 CPU 混合调度。',
                     '这个季度的收入增长了12.5%，表现良好！','北京气温为21℃，天气晴朗',
                     '第一步: 读取 API 返回的中文内容。','第３次更新已完成。'):
            self.assertTrue(han_context(text),text)

    def test_syntax_non_han_and_partial_words_fail_closed(self):
        for text in ('','你好！','English words only.','中文说明 with lots of English letters.',
                     '中文字符说明1234567890123456789','中文说明文字GPU','时间还有2026',
                     '返回结果如下 print(中文说明)','这里写入中文内容 <tag>','用户通道<|message|>正文',
                     '输出中文内容 to=user','中文格式如下 {"内容":"结果"}','此处是中文 def run():',
                     '正文链接 https://example.test/说明','待补充的中文 \x60\x60\x60py','计算逻辑 a = 3',
                     '这里是中文说明 if x:', '中文正文里的循环变量 i--', '中文说明 3.',
                     '这段中文还有 1,', '中文内容里的代码 while True:',
                     '中文说明内容 import os','中文变量 snake_case','中文文字の混用','中文字段\ufffd结束'):
            self.assertFalse(han_context(text),text)

    def test_three_script_pools_and_body_gate_use_same_decision(self):
        prose = '今天用 GPU 完成了3次测试，结果稳定。'
        code = '中文测试结果 return print(结果)'
        t = extend(Tokens(),*prose,*code)
        for name in SCRIPTS:
            d = Distribution('MRv2',name,'high',t,len(t.parts),[4],scope='body')
            prefix = t.seq('to=self<|message|>',*'甲乙丙丁','<|eom|>','to=user<|message|>')
            self.assertFalse(phase(d.channels,t.seq('to=self<|message|>',*prose)).can_score)
            row = phase(d.channels,prefix+t.seq(*prose))
            self.assertTrue(row.can_score)
            x = logits(t,300)
            y,n,m = d.apply(x,[replace(row,position=i) for i in range(len(x))])
            self.assertTrue(0<n==m<=60)
            self.assertTrue(set(torch.where(y!=x)[1].tolist())<=set(d.pool_ids))
            unsafe = phase(d.channels,prefix+t.seq(*code))
            self.assertFalse(unsafe.can_score)
            # Generation scope uses the second guard in Distribution.apply.
            general = Distribution('MRv2',name,'high',t,len(t.parts),[4])
            self.assertEqual(general.apply(x,[Row('r',i,1,t.seq(*code)) for i in range(len(x))])[1],0)
