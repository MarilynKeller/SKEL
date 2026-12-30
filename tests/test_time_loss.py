import unittest

import torch

from skel.alignment.losses import compute_time_loss


class TimeLossTest(unittest.TestCase):
    def test_stationary_sequence(self):
        for n in (1, 5):
            with self.subTest(frames=n):
                poses = torch.ones(n, 4, requires_grad=True)
                loss = compute_time_loss(poses)
                self.assertEqual(loss.item(), 0)
                loss.backward()
                torch.testing.assert_close(poses.grad, torch.zeros_like(poses))

    def test_static_coordinate_does_not_change_the_loss(self):
        poses = torch.tensor([[1., 0.], [1., 2.], [1., 1.]], requires_grad=True)
        loss = compute_time_loss(poses)
        torch.testing.assert_close(loss, compute_time_loss(poses[:, 1:]))
        loss.backward()
        self.assertTrue(torch.isfinite(poses.grad).all())
