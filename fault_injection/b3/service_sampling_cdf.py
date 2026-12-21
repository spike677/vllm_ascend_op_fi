"""Qwen4 MRv2. Observe the real categorical wrapper and its returned selection."""
import math

import torch

from .quant import same
from .quant_squeeze_v2 import _hash, require
from .service_sampling_ops import check_choices, repeat_counter, selected_rows


def random_rows(temperatures, epsilon=0.0):
    require(temperatures.ndim == 1 and temperatures.is_floating_point(),
            'SAMPLE_TEMPERATURE_VECTOR')
    values = temperatures.detach().cpu().tolist()
    require(all(math.isfinite(t) and t >= 0 for t in values), 'SAMPLE_TEMPERATURE_RANGE')
    # Match the actual device comparison, including the FP32 epsilon boundary.
    mask = temperatures != 0 if epsilon == 0 else temperatures >= epsilon
    return tuple(mask.tolist())


class CategoricalRead:
    def __init__(self, batch, states, valid, period, measure):
        self.batch, self.states, self.valid = batch, states, valid
        self.period, self.measure = period, measure
        self.tokens = self.facts = self.original = self.before = None
        self.selected = ()

    def call(self, base, logits, mapping, temps, seeds, positions, **options):
        b = self.batch
        n = int(b.num_reqs)
        require(self.tokens is None and b.num_draft_tokens == 0
                and options.get('apply_temperature') is False and options.get('is_drafting') is False
                and not set(options) - {'apply_temperature','is_drafting','use_fp64'}
                and logits.ndim == 2 and logits.shape[0] == n and positions.shape == mapping.shape == (n,)
                and same(mapping,b.expanded_idx_mapping)
                and same(temps,self.states.temperature.gpu) and same(seeds,self.states.seeds.gpu)
                and torch.equal(positions,b.positions[b.logits_indices]), 'SAMPLE_CDF_PROTOCOL')
        indices = mapping.detach().cpu().tolist()
        require(indices == b.idx_mapping_np.tolist() and len(set(indices)) == n
                and all(type(i) is int and 0 <= i < min(len(temps),len(seeds)) for i in indices),
                'SAMPLE_CDF_OWNERS')
        random = random_rows(temps[indices])
        self.selected = selected_rows(self.valid,random)
        self.original = positions
        self.before = positions.clone()
        operand = repeat_counter(positions,self.selected,self.period)
        expected = self.before.tolist()
        for i in self.selected:
            expected[i] %= self.period
        require(operand.tolist() == expected, 'SAMPLE_CDF_REFERENCE')
        self.facts = dict(rows=n, valid=list(self.selected), columns=int(logits.shape[1]),
                          changed=int((operand != positions).sum().item()),
                          random=list(random), restored=False)
        if self.measure:
            self.facts.update(before=_hash(positions), counter=_hash(operand),
                              counters=expected, source_positions=self.before.tolist(),
                              logits=_hash(logits), state_indices=indices)
        self.tokens = base(logits,mapping,temps,seeds,operand,**options)
        require(self.tokens.shape == (n,) and self.tokens.dtype in (torch.int32,torch.int64),
                'SAMPLE_CDF_OUTPUT')
        # Advanced indexing copies only participating rows before any
        # subsequent processor can overwrite the returned token buffer.
        self.chosen = self.tokens[list(self.selected)]
        return self.tokens

    def review(self, output, counts):
        require(self.tokens is not None and self.tokens.shape == (self.batch.num_reqs,)
                and output.sampled_token_ids.shape == (self.batch.num_reqs,1)
                and same(self.tokens,output.sampled_token_ids.view(-1))
                and counts.tolist() == [int(i in self.valid) for i in range(self.batch.num_reqs)]
                and torch.equal(self.before,self.original),'SAMPLE_CDF_RESULT')
        check_choices(self.tokens,output.sampled_token_ids,self.selected)
        require(torch.equal(self.chosen,output.sampled_token_ids.view(-1)[list(self.selected)]),
                'SAMPLE_CDF_OVERWRITTEN')
        self.facts['restored'] = True
        if self.measure:
            self.facts.update(after=_hash(self.original),chosen=_hash(self.tokens))
        return self.facts
