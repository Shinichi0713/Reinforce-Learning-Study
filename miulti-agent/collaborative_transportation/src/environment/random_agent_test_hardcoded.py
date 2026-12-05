"""ランダムエージェントで環境を動かすテスト（パラメータハードコーディング版）。

このスクリプトは argparse を使わず、直接実行できます。

設定値:
  episodes = 5
  difficulty = 0.5
  seed = None（毎回異なるコース/行動）
  save_gif = None（GIF保存なし）
  gif_every = 3
  auto_release = 0（無効）
"""
import numpy as np
from coop_transport_env import make_env, REWARD_KEYS


# ========== ハードコーディングされたパラメータ ==========
EPISODES = 5
DIFFICULTY = 0.5
SEED = None          # None: 毎回異なるコース/行動。固定したい場合は整数を指定
SAVE_GIF = None      # 例: "random_episode.gif" とすると1エピソード目をGIF保存（Pillowが必要）
GIF_EVERY = 3        # GIF は N step ごとに1フレーム
AUTO_RELEASE = 0     # ゴール内保持の自動成功step数 (0=無効)
# =====================================================


def main():
    env = make_env({"term": {"auto_release_steps": AUTO_RELEASE}})
    rng = np.random.default_rng(SEED)
    frames = []

    for ep in range(EPISODES):
        # seed は最初の1回だけ渡す (毎回渡すと同じコースになる)
        obs, _ = env.reset(seed=SEED if ep == 0 else None, options={"difficulty": DIFFICULTY})
        # --- API 整合性チェック ---
        for ag in env.agents:
            assert env.observation_space(ag).contains(obs[ag]), "観測が observation_space に収まっていない"
        ret = {ag: 0.0 for ag in env.agents}
        info = {}

        while env.agents:
            # 各エージェントが独立にランダム行動 (grip も 0..1 の一様乱数)
            actions = {ag: rng.uniform(env.action_space(ag).low, env.action_space(ag).high).astype(np.float32)
                       for ag in env.agents}
            obs, rew, term, trunc, info = env.step(actions)
            for ag, r in rew.items():
                ret[ag] += r
            if SAVE_GIF and ep == 0 and env.t % GIF_EVERY == 0:
                frames.append(env.render())

        e = info["agent_0"]["episode"]
        comp = ", ".join(f"{k}={v:+.2f}" for k, v in e["comp_sum"].items() if abs(v) > 0.005)
        print(f"[ep {ep:2d}] steps={e['steps']:3d} success={e['success']!s:5} "
              f"truncated={e['truncated']!s:5} drops={e['drops']} grips={e['grips']} "
              f"coll={e['collisions']:3d} progress={1 - e['final_geo_frac']:+.2f} "
              f"return(a0/a1)={ret['agent_0']:+.2f}/{ret['agent_1']:+.2f}")
        print(f"         components: {comp}")

    print("\n=== summary ===")
    for k, v in env.get_metrics().items():
        print(f"{k:22s}: {v:.3f}" if isinstance(v, float) else f"{k:22s}: {v}")

    if SAVE_GIF and frames:
        try:
            import matplotlib
            matplotlib.use("Agg")
            from PIL import Image
            Image.fromarray(frames[0]).save(SAVE_GIF, save_all=True,
                                            append_images=[Image.fromarray(f) for f in frames[1:]],
                                            duration=80, loop=0)
            print(f"saved GIF: {SAVE_GIF} ({len(frames)} frames)")
        except Exception as ex:  # Pillow 未導入など
            print("GIF 保存に失敗:", ex)


if __name__ == "__main__":
    main()
