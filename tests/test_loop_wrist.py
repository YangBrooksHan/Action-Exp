import unittest

import numpy as np

from action_exp.loop_panel import motion_steps
from action_exp.rotation_jets import exp_so3

try:
    import torch
except ImportError:
    torch = None


class MotionTest(unittest.TestCase):
    def test_ordered_increments_recover_pose_in_any_anchor(self):
        rel = exp_so3(np.eye(3)*.51)
        r = np.stack((rel[2], rel[2]@rel[0], rel[2]@rel[0]@rel[1]))
        pos = np.eye(3)
        step = motion_steps(r,pos)
        np.testing.assert_allclose(r[0] @ exp_so3(step[0,3:]) @ exp_so3(step[1,3:]),r[-1],atol=1e-12)
        np.testing.assert_allclose(step[:,:3].sum(0),pos[-1]-pos[0])
        np.testing.assert_allclose(motion_steps(rel[1]@r,pos)[:,3:],step[:,3:],atol=1e-12)


@unittest.skipUnless(torch is not None, 'optional PyTorch runtime')
class LoopTest(unittest.TestCase):
    def test_frozen_call_counts_and_zero_residual(self):
        from action_exp.loop_flow import WristField
        model = WristField(width=16)
        for b in model.blocks:
            for p in b.parameters():
                p.data.zero_()
        x = torch.randn(3,4,6)
        cond = torch.randn(3,13)
        s = torch.rand(3,1)
        calls = []
        for block in model.blocks:
            block.register_forward_hook(lambda *args:calls.append(1))
        for mode in ('once','damped','naive','extra_local'):
            calls.clear()
            actual = model(x,s,cond,mode)
            self.assertEqual(len(calls),2 if mode=='once' else 4)
            torch.testing.assert_close(actual,model.head(model.embed(x)+model.site))

    def test_tiny_batch_flow_target_can_be_fitted(self):
        from action_exp.loop_flow import WristField
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            model = WristField(width=16)
            opt = torch.optim.AdamW(model.parameters(),lr=.005)
            clean = torch.randn(3,4,6)
            noise = torch.randn_like(clean)
            h = torch.randn(3,13)
            sigma = torch.full((3,1),.4)
            x = .6*clean+.4*noise
            losses = []
            for _ in range(55):
                err = (model(x,sigma,h,'damped')-(noise-clean)).square().mean()
                losses.append(err.item())
                opt.zero_grad(set_to_none=True)
                err.backward()
                opt.step()
            self.assertLess(losses[-1], .1*losses[0])
