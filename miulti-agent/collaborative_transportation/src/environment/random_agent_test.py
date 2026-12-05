"""ランダムエージェントで環境を動かすテスト。

使い方:
  python random_agent_test.py                       # 5エピソード, 難易度0.5
  python random_agent_test.py -n 20 -d 1.0          # 20エピソード, 難易度1.0
  python random_agent_test.py --save-gif out.gif    # 1エピソード目を GIF 保存 (matplotlib+Pillow が必要)
  python random_agent_test.py --seed 0              # コース/行動を再現
"""
import argparse
import numpy as np
from coop_transport_env import make_env, REWARD_KEYS


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("-n", "--episodes", type=int, default=5)
    p.add_argument("-d", "--difficulty", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=None, help="指定すると毎回同じコース/行動になる")
    p.add_argument("--save-gif", type=str, default=None)
    p.add_argument("--gif-every", type=int, default=3, help="GIF は N step ごとに1フレーム")
    p.add_argument("--auto-release", type=int, default=0, help="ゴール内保持の自動成功step数 (0=無効)")
    return p.parse_args()


def main():
    args = parse()
    env = make_env({"term": {"auto_release_steps": args.auto_release}})
    rng = np.random.default_rng(args.seed)
    frames = []

    for ep in range(args.episodes):
        # seed は最初の1回だけ渡す (毎回渡すと同じコースになる)
        obs, _ = env.reset(seed=args.seed if ep == 0 else None, options={"difficulty": args.difficulty})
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
            if args.save_gif and ep == 0 and env.t % args.gif_every == 0:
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

    if args.save_gif and frames:
        try:
            import matplotlib
            matplotlib.use("Agg")
            from PIL import Image
            Image.fromarray(frames[0]).save(args.save_gif, save_all=True,
                                            append_images=[Image.fromarray(f) for f in frames[1:]],
                                            duration=80, loop=0)
            print(f"saved GIF: {args.save_gif} ({len(frames)} frames)")
        except Exception as ex:  # Pillow 未導入など
            print("GIF 保存に失敗:", ex)


if __name__ == "__main__":
    main()
