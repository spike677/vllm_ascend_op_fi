"""Torch CPU registration for the route observer tests."""
import torch


LIB = torch.library.Library('npu', 'FRAGMENT')
LIB.define('npu_moe_token_unpermute(Tensor permuted_tokens, Tensor sorted_indices, Tensor? probs=None, bool padded_mode=False, int[]? restore_shape=None) -> Tensor')


def cpu_unpermute(permuted_tokens, sorted_indices, probs=None, padded_mode=False, restore_shape=None):
    tokens, topk = probs.shape
    return (permuted_tokens[sorted_indices.long()].reshape(tokens,topk,-1)
            *probs.unsqueeze(-1)).sum(1)


LIB.impl('npu_moe_token_unpermute',cpu_unpermute,'CPU')


class MoeWorkload(torch.nn.Module):
    def forward(self, hidden, indices, probs):
        return torch.ops.npu.npu_moe_token_unpermute(hidden,indices,probs) + 1
