"""Feature-only full-video extraction must match the former teacher's u path."""
import ast
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from robojudo.video.vision_worker import _load_bundle

ROOT = Path(__file__).resolve().parents[1] / '.local/rgb_bfm/original_pipeline'


@pytest.mark.skipif(not (ROOT / 'pipeline.py').exists(), reason='Install shared RGB frontend')
def test_full_video_features_preserve_teacher_windows_and_values(monkeypatch):
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    bundle = _load_bundle(ROOT)
    source = (ROOT / 'code/video_frontend.py').read_text()
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'infer_features')
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'supplied-infer-features', 'exec'), namespace)
    # Only u and window selection are compared; retire the downstream motion
    # decoder/contact work without requiring those models to be installed.
    monkeypatch.setitem(sys.modules, 'lib.util.robot_rotation', types.SimpleNamespace(
        rot6d_to_quat_wxyz=lambda x: torch.zeros(len(x), 4)))
    monkeypatch.setitem(sys.modules, 'postprocess.contact_infer', types.SimpleNamespace(
        predict_contact_prob=lambda _, u, x, **kw: {'prob': torch.zeros(1, x.shape[1], 2)}))
    class Frontend:
        def __call__(self, x, *, context_kv, window_mask, valid_mask, return_motion_feature=True):
            return x * valid_mask[..., None] + (0 if context_kv is None else context_kv['img_kv'].mean())
    frontend = Frontend()
    teacher = types.SimpleNamespace(extract_motion_feature=frontend,
        predict_from_feature=lambda u, batch, length, *a, **kw: {'motion': torch.zeros(batch, length, 38)})
    from omegaconf import OmegaConf
    cfg = OmegaConf.create(bundle.load_info()['inference_config'])
    features = np.random.default_rng(3).normal(size=(137,1024)).astype(np.float32)
    old_u, _, _, old_windows = namespace['infer_features'](features, teacher, None, cfg, torch, 'cpu')
    new_u, new_windows = bundle.encode_features(features, frontend, 'cpu')
    np.testing.assert_array_equal(new_windows, old_windows)
    np.testing.assert_array_equal(new_u, old_u)
