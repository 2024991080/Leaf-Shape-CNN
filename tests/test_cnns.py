"""Tests for the two Part B architectures (src/models/cnns.py).

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest tests.test_cnns -v
"""
import unittest

import torch
from torch import nn

from src.models import cnns


class ArchitectureTests(unittest.TestCase):
    def test_output_shape_for_each_arch_and_channel_count(self):
        for arch in cnns.ARCHS:
            for c in (1, 3):
                with self.subTest(arch=arch, channels=c):
                    m = cnns.build(arch, in_channels=c).eval()
                    self.assertEqual(m(torch.zeros(2, c, 128, 128)).shape, (2, 3))

    def test_backbone_output_is_128x8x8(self):
        m = cnns.build("gap")
        self.assertEqual(m.backbone(torch.zeros(1, 3, 128, 128)).shape, (1, 128, 8, 8))

    def test_architectures_differ_only_in_the_head(self):
        a = cnns.build("flatten", seed=0).state_dict()
        b = cnns.build("gap", seed=0).state_dict()
        backbone_a = {k: v.shape for k, v in a.items() if k.startswith("backbone.")}
        backbone_b = {k: v.shape for k, v in b.items() if k.startswith("backbone.")}
        self.assertEqual(backbone_a, backbone_b)
        self.assertEqual(a["head.2.weight"].shape, (3, 128 * 8 * 8))
        self.assertEqual(b["head.3.weight"].shape, (3, 128))

    def test_parameter_counts(self):
        # backbone: convs (no bias) 432 + 4 608 + 18 432 + 73 728 = 97 200
        #           BatchNorm gamma+beta 2*(16+32+64+128) = 480  -> 97 680
        backbone = 97_200 + 480
        self.assertEqual(cnns.count_params(cnns.build("flatten")), backbone + 8192 * 3 + 3)
        self.assertEqual(cnns.count_params(cnns.build("gap")), backbone + 128 * 3 + 3)


class InitialisationTests(unittest.TestCase):
    def test_same_seed_same_weights_different_seed_different_weights(self):
        a, b, c = (cnns.build("gap", seed=s).state_dict() for s in (1, 1, 2))
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]), k)
        self.assertFalse(torch.equal(a["backbone.blocks.0.0.weight"], c["backbone.blocks.0.0.weight"]))

    def test_he_initialisation_scale(self):
        m = cnns.build("flatten", seed=0)
        for mod in m.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                fan_in = mod.weight[0].numel()
                expected = (2.0 / fan_in) ** 0.5
                self.assertAlmostEqual(mod.weight.std().item(), expected, delta=0.15 * expected)
            if isinstance(mod, nn.BatchNorm2d):
                self.assertTrue(torch.all(mod.weight == 1) and torch.all(mod.bias == 0))

    def test_unknown_arch_is_rejected(self):
        with self.assertRaises(ValueError):
            cnns.build("resnet50")


if __name__ == "__main__":
    unittest.main()
