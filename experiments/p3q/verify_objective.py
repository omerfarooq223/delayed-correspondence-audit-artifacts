"""Verify the added ablation objective without consuming recording outcomes."""
import copy
import json
import sys
from pathlib import Path
sys.path[:0] = ['scripts', 'src']
import torch
from run_p3q_pure_pairs import pure_loss, objective

class Identity:
    def __call__(self, x):
        return x

z = torch.linspace(-1, 1, 16).requires_grad_()
y = torch.tensor([[0.,0.],[1.,1.],[0.,1.],[1.,0.],[0.,1.],[0.,1.],[1.,0.],[1.,0.]])
row = {'features': z, 'messages': y, 'proposed': [], 'targets': torch.empty(0,2)}
value = pure_loss(Identity(), [row])
value.backward()
assert torch.equal(z.grad[4:], torch.zeros(12))
assert z.grad[:4].abs().sum() > 0
expected = torch.nn.functional.binary_cross_entropy_with_logits(z[:4], y[:2].flatten()) / 4
assert torch.allclose(value, expected)
row2 = copy.copy(row)
row2['messages'] = y.clone()
row2['messages'][2:] = row2['messages'][2:].flip(1)
assert torch.equal(value, pure_loss(Identity(), [row2]))
row3 = copy.copy(row)
row3['messages'] = torch.tensor([[0.,1.]]*8)
assert pure_loss(Identity(), [row3]) == 0
row4 = copy.copy(row)
row4['messages'] = torch.zeros_like(y)
assert torch.allclose(pure_loss(Identity(),[row4]), objective(Identity(),[row4],'exact_0'))
checks = {'mixed_pair_gradient_zero':True,'equal_pair_gradient_nonzero':True,
          'fixed_denominator_matches':True,'mixed_assignment_permutation_invariant':True,
          'all_mixed_data_gradient_zero':True,'all_equal_matches_exact':True}
Path('experiments/p3q/objective_verification.json').write_text(json.dumps(checks,indent=2)+'\n')
print(checks)
