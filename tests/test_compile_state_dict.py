import unittest

import torch

from beatfcn.model.full_event_model import FullEventConfig, FullEventModel
from scripts.run_local_song_baseline import canonical_state_dict, load_model_state


def tiny():
    return FullEventConfig(d=8, heads=2, kv_heads=1, ffn=16, encoder_layers=1,
                           decoder_layers=1, tap_dim=4, taps=2, bands=1, band_slots=1)


class CompiledStateDictTests(unittest.TestCase):
    def test_compiled_prefix_is_stripped_on_save_and_ignored_on_load(self):
        torch.manual_seed(0)
        raw = FullEventModel(tiny())
        compiled = torch.compile(FullEventModel(tiny()))
        self.assertTrue(all(k.startswith('_orig_mod.') for k in compiled.state_dict()))
        canonical = canonical_state_dict(compiled.state_dict())
        self.assertEqual(set(canonical), set(raw.state_dict()))
        self.assertTrue(all(not k.startswith('_orig_mod.') for k in canonical))
        load_model_state(compiled, raw.state_dict(), strict=True)
        for key, value in raw.state_dict().items():
            self.assertTrue(torch.equal(canonical[key], value))


class StageLearningRateTests(unittest.TestCase):
    def test_loaded_optimizer_lr_is_reset_to_plan_base(self):
        from scripts.run_local_song_baseline import set_optimizer_learning_rate
        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.AdamW([parameter], lr=1e-3)
        saved = optimizer.state_dict()
        saved['param_groups'][0]['lr'] = 9e-3
        optimizer.load_state_dict(saved)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], 9e-3)
        set_optimizer_learning_rate(optimizer, 2e-5)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], 2e-5)


if __name__ == '__main__':
    unittest.main()
