"""
PrunableLinear: a custom linear layer with learnable, differentiable "gates"
that allow the network to prune its own weights during training.

Each weight w_ij has a paired gate_score g_ij. The effective weight used in
the forward pass is:

    gate_ij = sigmoid(gate_score_ij)          # in (0, 1)
    pruned_weight_ij = w_ij * gate_ij

If gate_ij -> 0, that connection's contribution vanishes -> the weight is
effectively pruned, WITHOUT physically removing it from the tensor. This
is what makes gradients still able to flow: pruning is "soft" (a
multiplicative mask learned during training), not a hard structural cut.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 gate_init: float = 4.0):
        """
        Args:
            in_features:  size of each input sample
            out_features: size of each output sample
            bias:         whether to include a learnable bias term
            gate_init:    initial value for every entry of gate_scores.
                          A positive value (default 4.0) means
                          sigmoid(4.0) ~= 0.982, so every connection starts
                          almost fully "open." This lets the network train
                          normally at first; the sparsity loss (added later,
                          in Part 2) is what gradually pushes unneeded gates
                          toward 0 over the course of training.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight parameter, same as nn.Linear.
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

        # The learnable gate parameter -- SAME SHAPE as weight, one gate
        # score per individual weight (not per neuron). This is registered
        # as an nn.Parameter, so the optimizer updates it just like `weight`.
        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), gate_init))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

        self._reset_parameters()

    def _reset_parameters(self):
        # Match nn.Linear's default initialization for weight/bias so that,
        # at gate_init large and positive (gates ~1), this layer behaves
        # almost identically to a normal nn.Linear at the start of training.
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def get_gates(self) -> torch.Tensor:
        """Returns the current gate values (post-sigmoid), shape = weight.shape."""
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.get_gates()                    # (out_features, in_features), in (0, 1)
        pruned_weight = self.weight * gates          # element-wise gating of the weight
        return F.linear(x, pruned_weight, self.bias)

    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'


if __name__ == "__main__":
    # Quick sanity check: shapes, forward pass, and gradient flow.
    torch.manual_seed(0)
    layer = PrunableLinear(in_features=8, out_features=4)

    x = torch.randn(3, 8, requires_grad=True)
    out = layer(x)
    print("Output shape:", out.shape)  # expect (3, 4)

    loss = out.sum()
    loss.backward()

    print("weight.grad is None?      ", layer.weight.grad is None)
    print("gate_scores.grad is None? ", layer.gate_scores.grad is None)
    print("Mean initial gate value:  ", layer.get_gates().mean().item())