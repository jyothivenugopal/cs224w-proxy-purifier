"""Run with: python -m unittest -v test_proxy_purifier."""

import unittest

import torch

from proxy_purifier import ProxyPurifier


class ProxyPurifierTest(unittest.TestCase):
    def test_forward_equation_and_gradients(self):
        torch.manual_seed(7)
        model = ProxyPurifier(4, 6, hidden_dim=8, dropout=0.1)
        model.eval()
        z = torch.randn(3, 4, requires_grad=True)
        # Distinct scales ensure the implementation scales each output feature.
        with torch.no_grad():
            model.residual_scale.copy_(torch.linspace(0.2, 1.2, 6))
        proxy = model.proxy(z)
        hidden = torch.relu(model.purifier[0](torch.cat((z, proxy), dim=-1)))
        expected = proxy + model.residual_scale * model.purifier[3](hidden)
        output = model(z)
        self.assertEqual(output.shape, (3, 6))
        torch.testing.assert_close(output, expected)
        output.square().mean().backward()
        for parameter in [z, *model.parameters()]:
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_zero_scale_recovers_proxy(self):
        model = ProxyPurifier(4, 6, hidden_dim=8, residual_scale_init=0.0)
        z = torch.randn(2, 3, 4)
        torch.testing.assert_close(model(z), model.proxy(z))

    def test_dropout_and_validation(self):
        model = ProxyPurifier(4, 6, hidden_dim=8, dropout=1.0)
        model.train()
        z = torch.randn(3, 4)
        expected = model.proxy(z) + model.residual_scale * model.purifier[3].bias
        torch.testing.assert_close(model(z), expected)
        with self.assertRaises(ValueError):
            model(torch.randn(3, 5))
        for kwargs in ({"graph_dim": 0}, {"hidden_dim": -1}, {"dropout": 1.1}):
            options = dict(graph_dim=4, text_dim=6)
            options.update(kwargs)
            with self.assertRaises(ValueError):
                ProxyPurifier(**options)


if __name__ == "__main__":
    unittest.main()
