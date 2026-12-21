"""Run with python -m unittest src.test_checkpoint from the project root."""
import tempfile
import unittest
from pathlib import Path

import torch

from .model import MultiTaskCNN, load_model


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'model.pt'
        self.model = MultiTaskCNN()
        self.state = self.model.state_dict()

    def reload(self):
        torch.save({'variant': 'baseline', 'dropout': 0.3, 'model_state_dict': self.state}, self.path)
        return load_model(self.path, torch.device('cpu'))[0]

    def add_bucket_head(self):
        for layer in (0, 3):
            for param in ('weight', 'bias'):
                self.state[f'age_bucket_head.{layer}.{param}'] = torch.zeros(1)

    def test_current_and_legacy_weights(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                if legacy:
                    self.add_bucket_head()
                restored = self.reload()
                self.assertFalse(restored.training)
                for name, value in restored.state_dict().items():
                    self.assertTrue(torch.equal(value, self.state[name]), name)

    def test_incomplete_legacy_head_fails(self):
        self.add_bucket_head()
        del self.state['age_bucket_head.3.bias']
        with self.assertRaises(RuntimeError):
            self.reload()

    def test_unknown_weights_fail(self):
        self.add_bucket_head()
        self.state['unexpected.weight'] = torch.zeros(1)
        with self.assertRaises(RuntimeError):
            self.reload()

    def test_missing_required_weights_fail(self):
        self.add_bucket_head()
        del self.state['age_head.0.weight']
        with self.assertRaises(RuntimeError):
            self.reload()
