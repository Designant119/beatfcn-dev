"""scripts/draft_song.py: new audio -> database-layout features -> whole-song draft -> playback-clock export.

CPU plumbing with a tiny RANDOM-INIT FullEventModel (an END-token logit bias makes it place notes) and a mocked
MERT network inside the REAL FrozenMert2.encode (windows, tail padding, clocks, metadata). Decoding uses the real
ffmpeg (skipped without ffmpeg/ffprobe/libmp3lame). Says nothing about any trained checkpoint.
"""
import contextlib
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np
import torch

from beatfcn.audio.mert2 import CELL_SAMPLES, REVISION, SR, FrozenMert2, Mert2Spec
from beatfcn.model.full_event_model import FullEventConfig, FullEventModel
import scripts.draft_song as ds
import scripts.run_workflow_benchmark as wb

ROOT = Path(__file__).resolve().parents[1]
FEATURE_FILES = {'L12.npy', 'L23.npy', 'times_s.npy', 'intervals_s.npy', 'mel10_complete.npy', 'receipt.json'}
TIMING_LINES = ['437,400,4,2,1,60,1,0', '2000,-200,4,2,1,60,0,1', '3000.5,375.5,3,2,1,70,1,1']
TIMING_OSU = '\r\n'.join(['osu file format v14', '', '[General]', 'AudioFilename: song.mp3', 'Mode: 3', '',
                          '[Metadata]', 'Title:T', 'Artist:A', '', '[Difficulty]', 'CircleSize:4',
                          'OverallDifficulty:8', '', '[TimingPoints]', *TIMING_LINES, '', '[HitObjects]', ''])


def have_mp3_tools():
    if not (shutil.which('ffmpeg') and shutil.which('ffprobe')):
        return False
    out = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], capture_output=True, text=True)
    return 'libmp3lame' in out.stdout


class FakeNet(torch.nn.Module):
    """Deterministic stand-in for the MERT forward: 24 hidden states [1, cells, 1024] from per-cell RMS."""

    def forward(self, input_values, output_hidden_states=True):
        x = input_values[0]
        cells = x.shape[0]//CELL_SAMPLES
        rms = x[:cells*CELL_SAMPLES].reshape(cells, CELL_SAMPLES).pow(2).mean(1).sqrt()
        base = torch.arange(1024, dtype=torch.float32)[None]/1024
        return SimpleNamespace(hidden_states=tuple((rms[:, None]*(i+1)+base)[None].to(torch.bfloat16)
                                                   for i in range(24)))


class FakeMert(FrozenMert2):
    """The real FrozenMert2.encode over FakeNet (no weights, no transformers)."""

    def __init__(self):
        self.spec, self.device, self.revision, self.model = Mert2Spec(), 'cpu', REVISION, FakeNet()
        self.calls = 0

    def encode(self, wave_):
        self.calls += 1
        return super().encode(wave_)


def tiny_config(**kw):
    return FullEventConfig(**dict(dict(d=32, heads=4, kv_heads=2, ffn=48, encoder_layers=1, decoder_layers=2,
                                       tap_dim=1024, taps=2, bands=1, band_slots=1, dropout=0., mel_bins=128,
                                       intensity_dim=3, onset_head=True, beat_features=True), **kw))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_export(path, stats_path, config=None, seed=0):
    torch.manual_seed(seed)
    config = config or tiny_config()
    model = FullEventModel(config)
    torch.save(dict(schema='beatfcn.final-model.v1', config=asdict(config), vocabulary={}, weights='ema',
                    model=model.state_dict(), parameters=sum(p.numel() for p in model.parameters()),
                    provenance=dict(plan_id='tiny-test', mel_normalization=dict(path=str(stats_path),
                                                                                sha256=sha(stats_path)))), path)
    return model


def end_bias(value):
    """Wrap ds.load_model: bias the grammar END token so the random model places notes."""
    real = ds.load_model

    def load(*args, **kwargs):
        model, identity, declared = real(*args, **kwargs)
        bias = torch.zeros(model.vocab.size)
        bias[model.vocab.token('group', 0)] = value
        model.output.register_forward_hook(lambda module, inputs, out: out+bias.to(out.device))
        return model, identity, declared
    return patch.object(ds, 'load_model', load)


def run_main(argv, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return ds.main([str(a) for a in argv], **kw)


@unittest.skipUnless(have_mp3_tools(), 'needs ffmpeg + ffprobe with libmp3lame')
class DraftSongTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        t = np.arange(int(10.5*44100))/44100  # 10.5 s: two 8 s cores
        signal = .3*np.sin(2*np.pi*440*t)*(np.mod(t, .5) < .06)
        with wave.open(str(cls.root/'song.wav'), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(44100)
            w.writeframes((signal*32767).astype('<i2').tobytes())
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(cls.root/'song.wav'), '-c:a', 'libmp3lame',
                        '-b:a', '128k', str(cls.root/'song.mp3')], check=True)
        cls.audio = cls.root/'song.mp3'
        cls.stats = cls.root/'mel-stats.json'
        cls.stats.write_text(json.dumps(dict(schema='train-mel-channel-v1', train_audios=['f'*64], frames=1,
                                             mean=[0.]*128, std=[1.]*128)))
        cls.model = cls.root/'tiny.pt'
        save_export(cls.model, cls.stats)
        cls.timing = cls.root/'timing.osu'
        cls.timing.write_bytes(TIMING_OSU.encode())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def out(self, name):
        return self.root/name

    def test_mania_draft_layout_roundtrip_clock_and_verbatim_timing(self):
        out, feat, mert = self.out('mania'), self.out('mania-features'), FakeMert()
        # 随机初始化的小模型在 temperature=0.05（近似 greedy）下会一直压着 END 吐到 1084 个音符、
        # 撑爆 core token 上限；提到 1.0 让 END 有被采样到的机会，长度才收得住。
        # 「压着 END 必然超限」这个场景由 test_incomplete_samples_are_never_exported... 专门验，那条用默认温度。
        with end_bias(-2.):
            r = run_main(['--model', self.model, '--audio', self.audio, '--mode', 'mania_4k', '--out-dir', out,
                          '--clock-mode', 'acoustic',
                          '--timing', self.timing, '--device', 'cpu', '--temperature', '1.0', '--features-dir', feat],
                         extractor=mert)
        audio_sha = sha(self.audio)
        # Features: database layout, readable by the unchanged MertFeatureStore.
        folder = feat/'features'/audio_sha
        self.assertEqual({p.name for p in folder.iterdir()}, FEATURE_FILES)
        receipt = json.loads((folder/'receipt.json').read_text())
        samples = receipt['decoded_samples']
        frames = (samples+959)//960
        self.assertEqual(samples, round(10.5*SR))
        self.assertEqual(np.load(folder/'L12.npy').shape, (frames, 1024))
        self.assertEqual(np.load(folder/'L23.npy').dtype, np.float16)
        self.assertEqual(np.load(folder/'mel10_complete.npy').shape, (frames*4, 128))
        np.testing.assert_array_equal(np.load(folder/'times_s.npy'), (np.arange(frames)*960+360)/SR)
        try:
            from beatfcn.data_prep.contract import verify_feature_folder
        except ImportError:  # optional dependency missing: the explicit checks above stand
            verify_feature_folder = None
        if verify_feature_folder is not None:  # the database's own receipt/shape/clock verifier
            verify_feature_folder(folder, dict(audio_sha256=audio_sha, expected_mel_frames=4*(samples//960)), REVISION)
        self.assertEqual(receipt['backend'], 'injected')
        self.assertEqual(receipt['draft_song']['codec'], 'mp3')
        store = ds.open_features(feat, audio_sha, json.loads(self.stats.read_text()))
        window = store.window(audio_sha, 0, 8_000_000)
        self.assertEqual(window['local'].shape, (2, min(frames, 300), 1, 1024))  # [taps, frames, bands, dim]
        self.assertEqual(window['mel'].shape, (min(frames, 300)*4, 128))
        self.assertEqual(r['audio']['duration_us'], samples*1_000_000//SR)
        # A complete draft from complete samples.
        self.assertTrue(r['complete'])
        self.assertEqual(mert.calls, 1)
        self.assertTrue(all(s['complete'] and s['cores'] == 2 for s in r['samples']))
        self.assertEqual(len(r['samples']), 1)  # mania is timing-only: single sample by default
        self.assertGreater(r['draft']['notes'], 0)
        self.assertEqual(r['draft']['legality'], [])
        # Timing-only extraction: no .osu export, the draft events ARE the product (editor --raw).
        self.assertIn('editor/infer.py --raw', r['draft']['export'])
        model_events = json.loads((out/'draft-events.json').read_text())['events']
        self.assertTrue(model_events)
        self.assertTrue(all(e['lane'] == -1 for e in model_events))
        # Clock: c(osu, mp3) = +14 ms still recorded for the editor to apply.
        self.assertEqual((r['clock']['c_ms'], r['clock']['basis']), (14, 'source_codec'))
        # --timing: the beat features input is shifted onto the model clock (+c).
        beat = r['timing']['beat_features']
        self.assertTrue(beat['used'])
        self.assertEqual(beat['segments_model_clock'], [[451_000., 400_000., 4], [3_014_500., 375_500., 3]])
        self.assertTrue(all(s['charter_timing_cores'] == s['cores'] for s in r['samples']))  # every core got it
        self.assertTrue(all(s['conditioned_cores'] == 0 for s in r['samples']))  # no tier / density request
        # Receipt: model identity, decoding settings, timings.
        disk = json.loads((out/'draft-receipt.json').read_text())
        self.assertTrue(disk['complete'])
        self.assertEqual(disk['model']['sha256'], sha(self.model))
        self.assertEqual(disk['model']['kind'], 'exported')
        self.assertEqual(disk['features']['mel_normalization']['sha256'], sha(self.stats))
        self.assertEqual(disk['decoding']['seeds'], [0])
        self.assertEqual(disk['decoding']['field_temperature'], ds.PRODUCT_FIELD_TEMPERATURE)
        self.assertFalse(disk['decoding']['matches_product_default'])  # T = 0.05 and 1 sample here
        self.assertEqual(disk['decoding']['charter_timing_input']['label'], 'charter_timing_input')
        for key in ('decode_s', 'mert_s', 'mel_s', 'model_load_s', 'generation_s', 'export_s', 'total_s'):
            self.assertIn(key, disk['timings'])

    def test_phira_tier_preset_product_decoding_and_original_clock(self):
        from beatfcn.events.phira import load_package
        out = self.out('phira')
        manifest = self.out('charts.jsonl')
        manifest.write_text(json.dumps(dict(chart_id='phira:1', status='parsed', source='phira', codec='mp3')))
        with end_bias(-3.):
            r = run_main(['--model', self.model, '--audio', self.audio, '--mode', 'phira', '--out-dir', out,
                          '--manifest', manifest,
                          '--tier', 'medium', '--device', 'cpu'], extractor=FakeMert())
        self.assertTrue(r['complete'])
        self.assertTrue(r['decoding']['matches_product_default'])
        self.assertEqual(r['decoding']['consensus']['min_votes'], 3)
        self.assertEqual(r['decoding']['consensus']['pattern_source'], 'anchor')
        self.assertIn('anchor', r['decoding']['consensus']['pattern'])
        self.assertEqual(r['decoding']['condition']['label'], 'charter_difficulty_preset')
        self.assertEqual(r['decoding']['condition']['density'], ds.DIFFICULTY_PRESETS[('phira', 'medium')])
        self.assertTrue(all(s['conditioned_cores'] == s['cores'] == 2 for s in r['samples']))
        self.assertTrue(all(s['charter_timing_cores'] == 0 for s in r['samples']))
        self.assertGreater(r['draft']['notes'], 0)
        self.assertFalse(r['features']['temporary'] and Path(r['features']['dir']).exists())  # temp dir removed
        self.assertEqual((r['clock']['clock_mode'], r['clock']['c_ms']), ('original', 0))
        events = json.loads((out/'draft-events.json').read_text())['events']
        chart = load_package(r['export']['chart']['path'])
        self.assertFalse(chart.quarantined)
        self.assertEqual(sorted((e.onset_us, e.end_us, e.type) for e in chart.events),
                         sorted((e['onset_us'], e['end_us'], e['type']) for e in events))

    def test_kind_bias_is_recorded_in_decoding_receipt(self):
        out = self.out('kind-bias')
        with end_bias(-3.):
            r = run_main(['--model', self.model, '--audio', self.audio, '--mode', 'phira',
                          '--out-dir', out, '--tier', 'medium', '--drag-ratio', '0.15',
                          '--device', 'cpu'], extractor=FakeMert())
        expected = ds.kind_bias(SimpleNamespace(mode='phira', drag_ratio=.15, flick_ratio=None))
        self.assertTrue(expected)
        self.assertEqual(r['decoding']['kind_bias'],
                         {key: float(value) for key, value in sorted(expected.items())})
        self.assertFalse(r['decoding']['matches_product_default'])
        disk = json.loads((out/'draft-receipt.json').read_text())
        self.assertEqual(disk['decoding']['kind_bias'], r['decoding']['kind_bias'])

    def test_two_step_reuse_skips_extraction_and_refuses_test_features_without_extractor(self):
        feat, mert = self.out('reuse-features'), FakeMert()
        r = run_main(['--extract-only', '--audio', self.audio, '--features-dir', feat, '--out-dir',
                      self.out('reuse-extract')], extractor=mert)
        self.assertTrue(r['extract_only'] and r['complete'])
        self.assertEqual(mert.calls, 1)
        with end_bias(-2.):
            again = run_main(['--model', self.model, '--audio', self.audio, '--mode', 'mania_4k', '--out-dir',
                              self.out('reuse-draft'), '--features-dir', feat, '--consensus', '1', '--device', 'cpu'],
                             extractor=mert)
        self.assertEqual(mert.calls, 1)
        self.assertTrue(again['features']['reused'] and again['complete'])
        self.assertEqual(again['audio']['codec_source'], 'feature receipt (ffprobe at extraction)')
        self.assertEqual(again['decoding']['aggregation'], 'single sample')
        with self.assertRaisesRegex(SystemExit, 'injected'):
            run_main(['--model', self.model, '--audio', self.audio, '--mode', 'mania_4k', '--out-dir',
                      self.out('reuse-refused'), '--features-dir', feat, '--device', 'cpu'])

    def test_incomplete_samples_are_never_exported_and_out_dir_never_overwritten(self):
        out = self.out('incomplete')
        # STRICT keeps the tiny cap: the automatic raise would otherwise give the
        # decoder enough room to finish and the truncation path would never run.
        with end_bias(-2.), patch.dict(os.environ, {'BEATFCN_TOKEN_CAP_STRICT': '1'}), \
                self.assertRaisesRegex(SystemExit, 'Incomplete'):
            run_main(['--model', self.model, '--audio', self.audio, '--mode', 'mania_4k', '--out-dir', out,
                      '--token-cap', '1', '--device', 'cpu'], extractor=FakeMert())
        disk = json.loads((out/'draft-receipt.json').read_text())
        self.assertFalse(disk['complete'])
        self.assertTrue(all(s['failure'] == 'core_token_limit' for s in disk['samples']))
        self.assertFalse(list(out.glob('*.osz')))
        with self.assertRaisesRegex(SystemExit, 'not empty'):
            run_main(['--model', self.model, '--audio', self.audio, '--mode', 'mania_4k', '--out-dir', out,
                      '--device', 'cpu'], extractor=FakeMert())

    def test_runtime_halo_preserves_explicit_zero_without_plan(self):
        self.assertEqual(ds.runtime_halo_us({}, dict(halo_us=0)), 0)
        self.assertEqual(ds.runtime_halo_us({}, dict(halo_us=2_000_000)), 2_000_000)
        self.assertEqual(ds.runtime_halo_us({}, {}), 4_000_000)
        self.assertEqual(ds.runtime_halo_us(dict(halo_us=0), dict(halo_us=4_000_000)), 0)
        self.assertEqual(ds.runtime_halo_us(dict(halo_us=None), dict(halo_us=0)), 4_000_000)

    def test_plan_identity_and_window_mode_must_match_checkpoint(self):
        path = self.root/'plan.json'
        path.write_text(json.dumps({'counterfactual_cell_us': 100000}))
        plan = json.loads(path.read_text())
        identity = dict(plan_sha256=sha(path), window_mode='legacy')
        self.assertEqual(ds.validate_plan_identity(identity, path, plan), sha(path))
        other = self.root/'other-plan.json'
        other.write_text(json.dumps({'counterfactual_cell_us': 200000}))
        with self.assertRaisesRegex(SystemExit, 'exact training plan'):
            ds.validate_plan_identity(identity, other, json.loads(other.read_text()))
        with self.assertRaisesRegex(SystemExit, 'request_window'):
            ds.validate_plan_identity(identity, path, {'request_window': True})
        with self.assertRaisesRegex(SystemExit, 'request_window'):
            ds.validate_plan_identity(dict(identity, window_mode='request'), path, plan)
        with self.assertRaisesRegex(SystemExit, 'halo_us'):
            ds.validate_plan_identity(dict(identity, halo_us=2_000_000), path, plan)
        no_sha = dict(identity, plan_sha256=None)
        self.assertEqual(ds.validate_plan_identity(no_sha, path, plan), sha(path))

    def test_model_files_exported_and_checkpoint_load_strictly(self):
        exported = ds.load_model(self.model, 'cpu')
        self.assertEqual((exported[1]['kind'], exported[1]['weights']), ('exported', 'ema'))
        self.assertEqual(exported[2], dict(path=str(self.stats), sha256=sha(self.stats)))
        with self.assertRaisesRegex(SystemExit, 'only its'):
            ds.load_model(self.model, 'cpu', 'raw')
        config = tiny_config()
        torch.manual_seed(1)
        raw, ema = FullEventModel(config), FullEventModel(config)
        path = self.root/'checkpoint.pt'
        torch.save(dict(config=asdict(config), vocabulary={}, model=raw.state_dict(), updates=7,
                        plan_sha256='abc123', ema=dict(model=ema.state_dict(), decay=.999)), path)
        for weights, source in (('auto', ema), ('ema', ema), ('raw', raw)):
            model, identity, declared = ds.load_model(path, 'cpu', weights)
            self.assertEqual(identity['kind'], 'training_checkpoint')
            self.assertEqual(identity['plan_sha256'], 'abc123')
            self.assertEqual(identity['halo_us'], 4_000_000)
            self.assertIsNone(declared)
            self.assertTrue(all(torch.equal(v, source.state_dict()[k]) for k, v in model.state_dict().items()))
        zero_path = self.root/'checkpoint-zero-halo.pt'
        torch.save(dict(config=asdict(config), vocabulary={}, model=raw.state_dict(), updates=8,
                        progress=dict(halo_us=0), ema=dict(model=ema.state_dict(), decay=.999)), zero_path)
        _, zero_identity, _ = ds.load_model(zero_path, 'cpu')
        self.assertEqual(zero_identity['halo_us'], 0)
        bad = self.root/'bad.pt'
        torch.save(dict(config=asdict(config), model={k: v for k, v in raw.state_dict().items()
                                                      if not k.startswith('output')}), bad)
        with self.assertRaises(RuntimeError):  # strict=True
            ds.load_model(bad, 'cpu')

    def test_exported_spec_halo_override_drafts_with_base_plan_and_rejects_modified_plan(self):
        import sys
        from scripts import export_final_model
        from beatfcn.model import features as FE
        saved_core, saved_halo = FE.CORE_US, FE.HALO_US

        def run_case(directory, effective_halo):
            directory = Path(directory)
            config = tiny_config()
            torch.manual_seed(1)
            raw = FullEventModel(config).state_dict()
            ema = FullEventModel(config).state_dict()
            plan_path = directory/'plan.json'
            plan_doc = dict(config=asdict(config), vocabulary={}, halo_us=4_000_000,
                            request_window=False,
                            mel_normalization=dict(path=str(self.stats), sha256=sha(self.stats)),
                            counterfactual_cell_us=100_000, accum_steps=4,
                            tape='missing-tape.json')
            plan_path.write_text(json.dumps(plan_doc))
            plan_sha = sha(plan_path)
            checkpoint = directory/'step-000001.pt'
            torch.save(dict(schema='beatfcn.evolve-checkpoint.v1', id='t',
                            config=asdict(config), vocabulary={}, weights='ema',
                            model=ema, raw=raw, ema=dict(decay=.9, updates=1), updates=1,
                            init={}, window_mode='legacy', halo_us=effective_halo,
                            base_plan_sha256=plan_sha, base_plan_halo_us=4_000_000,
                            halo_range_us=None, song_style=None,
                            base_plan_halo_range_us=None, base_plan_song_style=None),
                       checkpoint)
            final = directory/'final.pt'
            argv = ['export_final_model', '--checkpoint', str(checkpoint),
                    '--plan', str(plan_path), '--out', str(final), '--weights', 'ema']
            with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                export_final_model.main()
            provenance = torch.load(final, map_location='cpu', weights_only=False)['provenance']
            self.assertEqual(provenance['halo_us'], effective_halo)
            self.assertEqual(provenance['halo_us_overridden'],
                             effective_halo != 4_000_000)
            feat = directory/'features'
            with end_bias(-2.):
                result = run_main(['--model', final, '--plan', plan_path,
                                   '--audio', self.audio, '--mode', 'mania_4k',
                                   '--out-dir', directory/'out', '--device', 'cpu',
                                   '--temperature', '1.0', '--features-dir', feat],
                                  extractor=FakeMert())
            self.assertTrue(result['complete'])
            self.assertEqual(result['features']['halo_us'], effective_halo)
            modified = directory/'modified-plan.json'
            modified.write_text(json.dumps(dict(plan_doc, halo_us=2_000_000)))
            with self.assertRaisesRegex(SystemExit, 'exact training plan'):
                run_main(['--model', final, '--plan', modified,
                          '--audio', self.audio, '--mode', 'mania_4k',
                          '--out-dir', directory/'out-modified', '--device', 'cpu',
                          '--temperature', '1.0', '--features-dir', feat],
                         extractor=FakeMert())

        try:
            for effective_halo in (2_000_000, 4_000_000):
                with tempfile.TemporaryDirectory() as directory:
                    run_case(directory, effective_halo)
        finally:
            FE.set_core_us(saved_core)
            FE.set_halo_us(saved_halo)


class TableTests(unittest.TestCase):
    def test_clock_mode_manifest_and_legacy_constants(self):
        self.assertEqual(ds.draft_clock('phira', 'pcm_s16le', 'original')['c_ms'], 0)
        self.assertEqual(ds.draft_clock('mania_4k', 'mp3', 'original')['c_ms'], 0)
        self.assertEqual(ds.draft_clock('phira', 'mp3', 'acoustic')['c_ms'], -2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'charts.jsonl'
            original = dict(chart_id='phira:1', status='parsed', source='phira', codec='mp3')
            acoustic = dict(original, offset_decision=dict(decision_version=2, c_ms=16, shift_ms=-55))
            path.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, 'clock-mode'):
                ds.manifest_constants(path, 'acoustic')
            path.write_text(json.dumps(acoustic))
            constants = ds.manifest_constants(path, 'acoustic')
            self.assertEqual(ds.draft_clock('phira', 'mp3', 'acoustic', constants)['c_ms'], 16)
            with self.assertRaisesRegex(ValueError, 'No acoustic manifest constant'):
                ds.draft_clock('phira', 'vorbis', 'acoustic', constants)
            path.write_text(json.dumps(original)+'\n'+json.dumps(acoustic))
            with self.assertRaisesRegex(ValueError, 'clock-mode'):
                ds.manifest_constants(path, 'original')

    def test_codec_constants_match_the_database_table(self):
        stats = ROOT/ds.CODEC_TABLE_SOURCE['path']
        if not stats.is_file():
            self.skipTest('database manifest stats not local')
        self.assertEqual(sha(stats), ds.CODEC_TABLE_SOURCE['sha256'])
        table = json.loads(stats.read_text())['offset']
        got = {tuple(key.split('|')): (v['c_ms'], v['n_train'], v['basis']) for key, v in table.items()}
        self.assertEqual(got, ds.CODEC_CONSTANTS)

    def test_codec_constant_lookup_fallback_and_override(self):
        self.assertEqual(ds.codec_constant('mania_4k', 'vorbis')['c_ms'], 14)
        self.assertEqual(ds.codec_constant('phira', 'vorbis')['c_ms'], 10)
        pooled = ds.codec_constant('mania_4k', 'opus')
        self.assertEqual((pooled['c_ms'], pooled['n_train']), (14, 15212))
        self.assertTrue(pooled['basis'].startswith('source_pooled'))
        self.assertEqual(ds.codec_constant('phira', 'aac')['c_ms'], 0)
        self.assertEqual(ds.codec_constant('mania_4k', 'mp3', 9)['c_ms'], 9)

    def test_presets_match_report_and_render_like_the_benchmark_preset(self):
        report = ROOT/ds.PRESET_SOURCE['report']
        if report.is_file():
            presets = json.loads(report.read_text())['difficulty_presets']
            self.assertEqual({tuple(k.split('/')): v for k, v in presets.items()}, ds.DIFFICULTY_PRESETS)
        from beatfcn.model.full_event_codec import EventRequest
        panel = dict(songs=[dict(song_id='s', mode='mania_4k', references=[dict(chart_id='osu:1',
                                                                                stratum='density/high')])])
        theirs = wb.preset_condition_provider(panel, ds.DIFFICULTY_PRESETS, cell_us=100_000)
        ours = ds.constant_density_provider(ds.DIFFICULTY_PRESETS[('mania_4k', 'high')], cell_us=100_000,
                                            record=dict(label='charter_difficulty_preset'))
        request = EventRequest('mania_4k', 8_000_000, 13_500_000, 20_000_000)
        a, b = theirs(dict(chart_id='s', mode='mania_4k'), request), ours(dict(chart_id='s', mode='mania_4k'), request)
        self.assertEqual(set(a['inputs']), set(b['inputs']))
        for key in a['inputs']:
            np.testing.assert_array_equal(a['inputs'][key], b['inputs'][key])

    def test_mel_normalization_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'stats.json'
            path.write_text(json.dumps(dict(schema='train-mel-channel-v1', train_audios=['f'*64], mean=[0.]*128,
                                            std=[1.]*128)))
            stats, identity = ds.resolve_mel_normalization(dict(path=str(path), sha256=sha(path)))
            self.assertEqual(identity['sha256'], sha(path))
            with self.assertRaisesRegex(SystemExit, 'identity mismatch'):
                ds.resolve_mel_normalization(dict(path=str(path), sha256='0'*64))
            with self.assertRaisesRegex(SystemExit, 'does not declare'):
                ds.resolve_mel_normalization(None)
            self.assertEqual(ds.resolve_mel_normalization(None, mel_stats=path)[1]['path'], str(path))
        self.assertIsNone(ds.resolve_mel_normalization('none')[0])
        known = next(iter(ds.KNOWN_MEL_STATS))
        if (ROOT/ds.KNOWN_MEL_STATS[known]).is_file():  # volume path absent locally -> the repo copy
            _, identity = ds.resolve_mel_normalization(dict(path='/data/data-contract-v2-mel.json', sha256=known))
            self.assertEqual(identity['path'], str(ROOT/ds.KNOWN_MEL_STATS[known]))


class EvolveCheckpointLoadTests(unittest.TestCase):
    def test_evolve_checkpoint_metadata_window_halo_and_old_plan_fallback(self):
        config = tiny_config()
        torch.manual_seed(1)
        raw, ema = FullEventModel(config), FullEventModel(config)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'step-000003.pt'
            plan = Path(tmp)/'plan.json'
            plan.write_text(json.dumps(dict(request_window=True, halo_us=2_000_000)))
            torch.save(dict(schema='beatfcn.evolve-checkpoint.v1', id='t', config=asdict(config), vocabulary={},
                            weights='ema', model=ema.state_dict(), raw=raw.state_dict(),
                            ema=dict(decay=.9, updates=3), updates=3, init={},
                            window_mode='request', halo_us=2_000_000,
                            base_plan_sha256=sha(plan)), path)
            _, identity, _ = ds.load_model(path, 'cpu')
            self.assertTrue(identity['evolve_metadata'])
            self.assertEqual((identity['window_mode'], identity['halo_us']), ('request', 2_000_000))
            self.assertEqual(identity['plan_sha256'], sha(plan))
            self.assertEqual(ds.validate_plan_identity(identity, plan, json.loads(plan.read_text())), sha(plan))
            # Older evolve files lack metadata: the supplied plan supplies window/halo.
            legacy = Path(tmp)/'legacy.pt'
            torch.save(dict(schema='beatfcn.evolve-checkpoint.v1', id='t', config=asdict(config), vocabulary={},
                            weights='ema', model=ema.state_dict(), raw=raw.state_dict(),
                            ema=dict(decay=.9, updates=3), updates=3, init={}), legacy)
            _, old_identity, _ = ds.load_model(legacy, 'cpu')
            self.assertFalse(old_identity['evolve_metadata'])
            with self.assertRaisesRegex(SystemExit, 'allow-legacy-plan-window'):
                ds.reconcile_plan_identity(old_identity, plan, json.loads(plan.read_text()))
            with self.assertWarnsRegex(RuntimeWarning, 'Legacy evolve checkpoint'):
                digest, resolved = ds.reconcile_plan_identity(old_identity, plan,
                    json.loads(plan.read_text()), allow_legacy_plan_window=True)
            self.assertEqual(digest, sha(plan))
            self.assertEqual((resolved['window_mode'], resolved['halo_us']), ('request', 2_000_000))
            self.assertTrue(resolved['legacy_plan_window_assumed'])

    def test_request_window_truthiness_is_consistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp)/'plan.json'
            plan_path.write_text(json.dumps(dict(request_window=1, halo_us=4_000_000)))
            plan = json.loads(plan_path.read_text())
            identity = dict(window_mode='request', halo_us=4_000_000, plan_sha256=None)
            self.assertEqual(ds.validate_plan_identity(identity, plan_path, plan),
                             sha(plan_path))
            legacy = dict(window_mode='legacy', halo_us=4_000_000, plan_sha256=None)
            with self.assertRaisesRegex(SystemExit, 'request_window'):
                ds.validate_plan_identity(legacy, plan_path, plan)

    def test_evolve_checkpoint_loads_ema_and_raw_without_nested_ema_model(self):
        config = tiny_config()
        torch.manual_seed(1)
        raw, ema = FullEventModel(config), FullEventModel(config)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'step-000003.pt'
            torch.save(dict(schema='beatfcn.evolve-checkpoint.v1', id='t', config=asdict(config), vocabulary={},
                            weights='ema', model=ema.state_dict(), raw=raw.state_dict(),
                            ema=dict(decay=.9, updates=3), updates=3, init={}), path)
            model, identity, declared = ds.load_model(path, 'cpu')
            self.assertEqual((identity['kind'], identity['weights']), ('training_checkpoint', 'ema'))
            self.assertEqual(identity['schema'], 'beatfcn.evolve-checkpoint.v1')
            self.assertIsNone(declared)
            self.assertTrue(all(torch.equal(v, ema.state_dict()[k]) for k, v in model.state_dict().items()))
            model, identity, _ = ds.load_model(path, 'cpu', 'raw')
            self.assertEqual(identity['weights'], 'raw')
            self.assertTrue(all(torch.equal(v, raw.state_dict()[k]) for k, v in model.state_dict().items()))


if __name__ == '__main__':
    unittest.main()
