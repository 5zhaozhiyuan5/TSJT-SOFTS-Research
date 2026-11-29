"""Fast, data-free unit tests for UrbanPG/ReAugment data alignment."""
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from reaugment_urbanpg import (
    UrbanPGReAugment, clock_features, load_window_tensors, urbanpg_inputs,
)
from reaugment.pipeline import DatasetPreset, ReAugmentConfig


class ReAugmentBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        ntime, nodes = 130, 3
        timeline = np.zeros((ntime, nodes, 3), dtype=np.float32)
        for i in range(ntime):
            timeline[i, :, 0] = i / 20.0 + np.arange(nodes) / 10.0
            timeline[i, :, 1] = (i % 288) / 288.0
            timeline[i, :, 2] = (i // 288) % 7
        # Mark TEST-only tail using a distinctive future flow. No TRAIN sample
        # has permission to see it, despite living in processed_data.
        timeline[110:, :, 0] = 9999.0
        indices = {
            "train": [(i, i+12, i+24) for i in range(72)],
            "valid": [(92, 104, 116)],
            "test": [(106, 118, 130)],
        }
        with (self.folder / "data_in_12_out_12.pkl").open("wb") as f:
            pickle.dump({"processed_data": timeline}, f)
        with (self.folder / "index_in_12_out_12.pkl").open("wb") as f:
            pickle.dump(indices, f)

    def tearDown(self):
        self.temp.cleanup()

    def test_clock_input_round_trip(self):
        flow = torch.randn(4, 12, 3)
        tod = torch.arange(12).float() / 288
        dow = torch.full_like(tod, 5)
        mark = clock_features(torch.stack((tod, dow), -1)).unsqueeze(0).expand(4, -1, -1)
        x = urbanpg_inputs(flow, mark)
        self.assertEqual(tuple(x.shape), (4, 12, 3, 3))
        self.assertTrue(torch.allclose(x[..., 0], flow))
        self.assertTrue(torch.allclose(x[..., 1], tod.view(1, 12, 1).expand(4, 12, 3)))
        self.assertTrue(torch.all(x[..., 2] == 5))

    def test_train_windows_never_use_validation_or_test_future(self):
        x, y, xm, ym = load_window_tensors(self.folder, 12, 12)
        self.assertEqual(tuple(x.shape), (72, 12, 3))
        self.assertEqual(tuple(y.shape), (72, 24, 3))
        self.assertEqual(tuple(xm.shape), (72, 12, 5))
        self.assertEqual(tuple(ym.shape), (72, 24, 5))
        self.assertLess(float(y.max()), 100.0)

    def test_embargo_is_after_support(self):
        cfg = ReAugmentConfig(device="cpu", work_dir=str(self.folder / "runs"),
                              seq_len=12, label_len=12, pred_len=12,
                              model_zoo_size=2, zoo_batch_size=4, num_workers=0)
        obj = UrbanPGReAugment(cfg, DatasetPreset("unit", "custom", "", "", "t"),
                               self.folder, 0.2, 0.0, None, 0, 2)
        obj._load_standard_splits()
        self.assertEqual(len(obj.fewshot_dataset), 33)
        self.assertEqual(len(obj.val_dataset), 15)
        self.assertTrue(torch.equal(obj.fewshot_tensors[0][0], load_window_tensors(self.folder, 12, 12)[0][0]))


if __name__ == "__main__":
    unittest.main()
