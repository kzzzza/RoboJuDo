"""TCN-GRU causal state regression retained independently of removed controllers."""
import numpy as np
import pytest
import torch
from robojudo.video.model_assets import TCN_GRU_DIR, load_root_head


@pytest.mark.skipif(not (TCN_GRU_DIR / "best.pt").exists(), reason="Install TCN-GRU assets")
def test_root_head_whole_chunks_reset_and_worker_consumes_only_new_u():
    from robojudo.video.vision_worker import Sample, VisionWorker

    head = load_root_head("cpu")
    assert {p.dtype for p in head.parameters()} == {torch.float32}
    torch.manual_seed(42)
    u = torch.randn(1, 64, 1024)
    dt = torch.full((1, 64), 1 / 30)
    dt[:, 0] = 0
    with torch.inference_mode():
        whole = head(u, dt=dt)
        a = head(u[:, :50], dt=dt[:, :50])
        b = head(u[:, 50:], dt=dt[:, 50:], state=a["state"])
    for key in ("z", "root_position", "root_quaternion_wxyz"):
        torch.testing.assert_close(torch.cat((a[key], b[key]), 1), whole[key], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(whole["z"].norm(dim=-1).numpy(), 16, atol=1e-4)
    quat = whole["root_quaternion_wxyz"][0].numpy()
    assert np.all(np.sum(quat[:-1] * quat[1:], axis=1) > 0)
    w = VisionWorker.__new__(VisionWorker)
    w.device = "cpu"
    w.head = head
    w.result_count = 0
    w.reset_stream()
    w.samples.append(Sample(49, 49, 49 / 30, 100.0, None))
    w._root_results(u[0, :50], 50)
    w.samples.append(Sample(63, 63, 63 / 30, 101.0, None))
    w._root_results(u[0, 14:], 14)
    np.testing.assert_allclose(w.last_root_reference[1], whole["root_position"][0, -1].numpy(), atol=1e-5)
    assert w.root_head_state["history"].shape[1] == 14
    w.reset_stream()
    assert w.root_head_state is None and w.last_root_reference is None
    with torch.inference_mode():
        again = head(u, dt=dt)
    torch.testing.assert_close(again["z"], whole["z"])
