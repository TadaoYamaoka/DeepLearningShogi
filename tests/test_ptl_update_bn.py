"""Optional Lightning integration test for ptl_update_bn (requires lightning)."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from dlshogi.common import FEATURES1_NUM, FEATURES2_NUM, MAX_MOVE_LABEL_NUM


def split_state(model):
    state = {k: v.clone() for k, v in model.state_dict().items()}
    bn = {k: v for k, v in state.items() if 'running_' in k or 'num_batches' in k}
    return bn, {k: v for k, v in state.items() if k not in bn}


@unittest.skipUnless(importlib.util.find_spec('lightning'), 'requires Lightning')
class UpdateBnTests(unittest.TestCase):
    def assert_state_equal(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], msg=key)

    def test_updates_only_bn_of_ema_model(self):
        for use_compile in (False, True):
            with self.subTest(use_compile=use_compile):
                self.check_update_bn(use_compile)

    def check_update_bn(self, use_compile):
        import lightning.pytorch as pl
        from lightning.pytorch.loggers import CSVLogger
        from dlshogi.ptl_update_bn import Model

        torch.manual_seed(0)
        dataset = TensorDataset(
            torch.rand(8, FEATURES1_NUM, 9, 9),
            torch.rand(8, FEATURES2_NUM, 9, 9),
            torch.rand(8, 81 * MAX_MOVE_LABEL_NUM).softmax(-1),
            torch.rand(8, 1), torch.rand(8, 1),
        )
        loader = DataLoader(dataset, batch_size=4)
        model = Model(network='resnet10_relu', use_ema=True, model_filename='model.npz',
                      use_compile=use_compile, compile_backend='eager')
        model.configure_optimizers = lambda: torch.optim.SGD(model.model.parameters(), lr=0.1)

        raw_bn, raw_weights = split_state(model.model)
        _, ema_weights = split_state(model.ema_model)
        expected = copy.deepcopy(model.ema_model).train()
        with torch.no_grad():
            for features1, features2, *_ in loader:
                expected(features1, features2)
        expected_bn, _ = split_state(expected)
        original = model.model

        with tempfile.TemporaryDirectory() as directory:
            trainer = pl.Trainer(accelerator='cpu', devices=1, max_epochs=1,
                                 logger=CSVLogger(directory), enable_checkpointing=False,
                                 enable_progress_bar=False, enable_model_summary=False)
            trainer.fit(model, train_dataloaders=loader)
            self.assertTrue((Path(trainer.log_dir) / 'model.npz').is_file())

        actual_bn, actual_weights = split_state(model.ema_model)
        self.assert_state_equal(actual_bn, expected_bn)
        self.assert_state_equal(actual_weights, ema_weights)
        # The original model is restored and left untouched.
        self.assertIs(model.model, original)
        actual_bn, actual_weights = split_state(model.model)
        self.assert_state_equal(actual_bn, raw_bn)
        self.assert_state_equal(actual_weights, raw_weights)
        # forward() uses the original model again, not the EMA model.
        model.eval()
        with torch.no_grad():
            actual = model(features1, features2)
            restored = original(features1, features2)
            ema = model.ema_model(features1, features2)
        torch.testing.assert_close(actual, restored)
        self.assertFalse(torch.allclose(restored[0], ema[0]))


if __name__ == '__main__':
    unittest.main()
