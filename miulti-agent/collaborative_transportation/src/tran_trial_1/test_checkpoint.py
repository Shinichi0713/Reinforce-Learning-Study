"""CheckpointManager のテスト (PyTorch 不要)。 python test_checkpoint.py"""
import os, tempfile
from checkpoint import CheckpointConfig, CheckpointManager

def fake_save(path, kind):
    with open(path, "w") as f: f.write(kind)

def ls(d): return sorted(os.listdir(d))

with tempfile.TemporaryDirectory() as d:
    # 1) iters 周期 + ローテーション(keep_last=3)
    m = CheckpointManager(CheckpointConfig(out_dir=d, save_every_iters=10, keep_last=3, save_best=False), fake_save)
    for it in range(1, 61): m.step(it, it * 1000)
    m.finish(60, 60000)
    files = ls(d); print("iters/keep3:", files)
    assert [f for f in files if f.startswith("ckpt_")] == ["ckpt_it000040.pt", "ckpt_it000050.pt", "ckpt_it000060.pt"]
    assert "actor_it000040.pt" in files and "actor_it000010.pt" not in files
    assert {"latest.pt", "final.pt", "actor_final.pt"} <= set(files) and not any(f.endswith(".tmp") for f in files)

    # 2) 再開: 既存ファイルをローテーション対象として認識
    m2 = CheckpointManager(CheckpointConfig(out_dir=d, save_every_iters=10, keep_last=3, save_best=False), fake_save)
    assert m2.periodic == [40, 50, 60]
    m2.step(70, 70000)
    assert "ckpt_it000040.pt" not in ls(d) and "ckpt_it000070.pt" in ls(d)

with tempfile.TemporaryDirectory() as d:
    # 3) steps 周期 (iters 無効)・再開時の二重保存防止
    m = CheckpointManager(CheckpointConfig(out_dir=d, save_every_iters=0, save_every_steps=5000, keep_last=0, save_best=False), fake_save)
    saved_its = [it for it in range(1, 21) if m.step(it, it * 1024)]
    print("steps周期で保存した it:", saved_its)
    assert saved_its == [5, 10, 15, 20]            # 1024*5=5120 >=5000, 以降 5000 刻み
    m.set_progress(20 * 1024)
    assert m.step(21, 21 * 1024) == []

with tempfile.TemporaryDirectory() as d:
    # 4) ベスト保存 (level ごと・最小エピソード数・改善時のみ)
    m = CheckpointManager(CheckpointConfig(out_dir=d, save_every_iters=0, best_min_episodes=5, best_window=10, save_final=False), fake_save)
    for _ in range(4): m.record_episode("A_0.0", True, 1.0)
    assert m.step(1, 0, "A_0.0") == []             # 4 < 5 エピソード
    m.record_episode("A_0.0", False, 0.0)
    assert any("best_A_0.0.pt" in p for p in m.step(2, 0, "A_0.0"))     # 0.8
    assert m.step(3, 0, "A_0.0") == []             # 改善なし
    for _ in range(5): m.record_episode("A_0.0", True, 1.0)
    assert any("best_A_0.0.pt" in p for p in m.step(4, 0, "A_0.0"))     # 1.0 に改善
    for _ in range(6): m.record_episode("B_0.0", False, -1.0)
    assert any("best_B_0.0.pt" in p for p in m.step(5, 0, "B_0.0"))     # 別 level は別管理
    print("best:", ls(d))

with tempfile.TemporaryDirectory() as d:
    # 5) 保存中の失敗で壊れたファイルを残さない
    def bad(path, kind):
        open(path, "w").write("partial"); raise RuntimeError("disk full")
    m = CheckpointManager(CheckpointConfig(out_dir=d, save_every_iters=1, save_best=False), bad)
    try: m.step(1, 0)
    except RuntimeError: pass
    assert not any(f.endswith(".pt") for f in ls(d)), ls(d)
print("ALL OK")
