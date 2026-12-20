"""
train_mappo.py -- MAPPO (CTDE, パラメータ共有) + ViT-RoPE + ステージカリキュラム

  python train_mappo.py --smoke                       # 動作確認 (数十秒)
  python train_mappo.py --iters 2000 --n-envs 16      # 本学習 (A→B→C を自動昇格)
  python train_mappo.py --no-curriculum --stage C --difficulty 0.3
  python train_mappo.py --resume latest                # 中断した学習を latest.pt から再開 (optimizer/カリキュラムも復元)
  python train_mappo.py --save-every 20 --keep-last 10 # 保存周期・保持数を CLI で上書き (既定値はファイル上部の CKPT)
  python train_mappo.py --eval runs/actor_final.pt --stage C --difficulty 0.5

要点
  * Actor は局所観測のみ (分散実行)。Critic は global state + 自分の観測 + agent id (集中学習, per-agent 価値)
  * γ は環境の RewardConfig.gamma を使う (ポテンシャル整形の前提。ずらさないこと)
  * 時間切れ(truncation)は Critic でブートストラップ、真の終了(成功/失敗)はしない
  * --mirror-coef > 0 で左右鏡映の一貫性損失を追加
"""
import argparse
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from coop_transport_env import (CooperativeTransportEnv, EnvConfig, StageCurriculum, STATE_DIM, REWARD_KEYS)
from networks import Actor, Critic, ValueNorm, mirror_consistency_loss
from checkpoint import CheckpointConfig, CheckpointManager

# ============================================================================
# ★ チェックポイント設定 (ここを編集。CLI 引数を指定した項目だけ上書きされる) ★
# ============================================================================
CKPT = CheckpointConfig(
    out_dir="runs",
    save_every_iters=50,    # N イテレーションごとに保存 (0 で無効)
    save_every_steps=0,     # N 環境ステップごとに保存 (0 で無効)。例: 500_000
    keep_last=5,            # 周期保存の保持数 (0 で全保持)
    save_latest=True,       # latest.pt を毎回上書き (--resume latest 用)
    save_actor_only=True,   # 軽量な actor のみのファイルも保存
    save_final=True,
    save_best=True,         # カリキュラム段階ごとのベスト
    best_metric="success",  # "success" | "return"
    best_window=50,
    best_min_episodes=20,
)

NAMES = ["agent_0", "agent_1"]
A = len(NAMES)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr-actor", type=float, default=3e-4)
    p.add_argument("--lr-critic", type=float, default=5e-4)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--vf-coef", type=float, default=1.0)
    p.add_argument("--mirror-coef", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--no-curriculum", action="store_true")
    p.add_argument("--stage", type=str, default="A")
    p.add_argument("--difficulty", type=float, default=0.0)
    p.add_argument("--auto-release", type=int, default=3, help="ゴール内保持の自動成功step数 (0=仕様通り解除が必要)")
    p.add_argument("--seed", type=int, default=0)
    # --- チェックポイント (未指定なら上の CKPT の値を使う) ---
    p.add_argument("--out", type=str, default=None, help="保存先ディレクトリ (CKPT.out_dir を上書き)")
    p.add_argument("--save-every", type=int, default=None, help="N iter ごと (0=無効)")
    p.add_argument("--save-every-steps", type=int, default=None, help="N env-step ごと (0=無効)")
    p.add_argument("--keep-last", type=int, default=None, help="周期保存の保持数 (0=全保持)")
    p.add_argument("--no-best", action="store_true", help="ベスト保存を無効化")
    p.add_argument("--resume", type=str, default=None, help="再開するチェックポイント。'latest' で out/latest.pt")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--eval", type=str, default=None, help="チェックポイントを評価して終了")
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def stack_obs(obs_list):
    vis = np.stack([[o[n]["visual"] for n in NAMES] for o in obs_list]).astype(np.float32)   # (E,A,R,5)
    vec = np.stack([[o[n]["vector"] for n in NAMES] for o in obs_list]).astype(np.float32)   # (E,A,V)
    return vis, vec


def to_env_action(a: np.ndarray) -> dict:
    out = {}
    for i, n in enumerate(NAMES):
        x = a[i].astype(np.float32).copy()
        x[:3] = np.clip(x[:3], -1.0, 1.0)
        out[n] = x               # grip は 0/1 (環境側ヒステリシス閾値で解釈)
    return out


class Trainer:
    def __init__(self, args):
        self.args = args
        self.dev = torch.device(args.device)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        self.cfg = EnvConfig()
        self.cfg.term.auto_release_steps = args.auto_release
        self.gamma = self.cfg.reward.gamma
        self.envs = [CooperativeTransportEnv(self.cfg) for _ in range(args.n_envs)]
        self.cur = None if args.no_curriculum else StageCurriculum(window=50)
        self.fixed_opts = {"stage": args.stage, "difficulty": args.difficulty}
        s = self.cfg.sensor
        enc_kw = dict(n_rays=s.n_rays, ray_ch=5, fov_deg=s.fov_deg, dim=args.dim, depth=args.depth, heads=args.heads)
        self.actor = Actor(enc_kw).to(self.dev)
        self.critic = Critic(enc_kw, STATE_DIM, A).to(self.dev)
        self.vnorm = ValueNorm().to(self.dev)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=args.lr_actor, eps=1e-5)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=args.lr_critic, eps=1e-5)
        self.eye = torch.eye(A, device=self.dev)
        self.it, self.steps = 0, 0
        ck = CheckpointConfig(**vars(CKPT))
        if args.out is not None: ck.out_dir = args.out
        if args.save_every is not None: ck.save_every_iters = args.save_every
        if args.save_every_steps is not None: ck.save_every_steps = args.save_every_steps
        if args.keep_last is not None: ck.keep_last = args.keep_last
        if args.no_best: ck.save_best = False
        self.ckpt = CheckpointManager(ck, self.save)

    # ---- helpers ----------------------------------------------------------
    def opts(self):
        return self.cur.options() if self.cur else self.fixed_opts

    def T(self, x):
        return torch.as_tensor(x, device=self.dev)

    @torch.no_grad()
    def value(self, vis, vec, state):
        """vis (E,A,R,5), vec (E,A,V), state (E,S) → denormalized (E,A)"""
        E = vis.shape[0]
        v = self.critic(self.T(vis.reshape(E * A, *vis.shape[2:])), self.T(vec.reshape(E * A, -1)),
                        self.T(np.repeat(state, A, axis=0)), self.eye.repeat(E, 1))
        return self.vnorm.denormalize(v).view(E, A).cpu().numpy()

    # ---- rollout ----------------------------------------------------------
    def rollout(self, obs_list, state_list, ep_stats, run_ret):
        a, E, Tn = self.args, self.args.n_envs, self.args.rollout
        R, V = obs_list[0]["agent_0"]["visual"].shape, obs_list[0]["agent_0"]["vector"].shape[0]
        buf = dict(vis=np.zeros((Tn, E, A) + R, np.float32), vec=np.zeros((Tn, E, A, V), np.float32),
                   state=np.zeros((Tn, E, STATE_DIM), np.float32), act=np.zeros((Tn, E, A, 4), np.float32),
                   logp=np.zeros((Tn, E, A), np.float32), val=np.zeros((Tn, E, A), np.float32),
                   rew=np.zeros((Tn, E, A), np.float32), done=np.zeros((Tn, E), np.float32))
        for t in range(Tn):
            vis, vec = stack_obs(obs_list)
            state = np.stack(state_list).astype(np.float32)
            buf["vis"][t], buf["vec"][t], buf["state"][t] = vis, vec, state
            with torch.no_grad():
                act, logp = self.actor.act(self.T(vis.reshape(E * A, *R)), self.T(vec.reshape(E * A, -1)))
            buf["val"][t] = self.value(vis, vec, state)
            buf["act"][t] = act.cpu().numpy().reshape(E, A, 4)
            buf["logp"][t] = logp.cpu().numpy().reshape(E, A)
            for e, env in enumerate(self.envs):
                obs, rew, term, trunc, info = env.step(to_env_action(buf["act"][t, e]))
                r = np.array([rew[n] for n in NAMES], np.float32)
                run_ret[e] += r.mean()
                terminated, truncated = term[NAMES[0]], trunc[NAMES[0]]
                if terminated or truncated:
                    ep = info[NAMES[0]]["episode"]
                    ep["return"] = float(run_ret[e])
                    ep_stats.append(ep)
                    run_ret[e] = 0.0
                    if truncated and not terminated:   # 時間切れ: 最終状態の価値でブートストラップ
                        ov, ox = stack_obs([obs])
                        r = r + self.gamma * self.value(ov, ox, env.state()[None].astype(np.float32))[0]
                    buf["done"][t, e] = 1.0
                    self.ckpt.record_episode(self.level(), bool(ep["success"]), ep["return"])
                    if self.cur is not None:
                        self.cur.update(bool(ep["success"]))
                    obs, _ = env.reset(options=self.opts())
                buf["rew"][t, e] = r
                obs_list[e], state_list[e] = obs, env.state()
        vis, vec = stack_obs(obs_list)
        last_val = self.value(vis, vec, np.stack(state_list).astype(np.float32))
        return buf, last_val

    # ---- GAE ----------------------------------------------------------------
    def gae(self, buf, last_val):
        Tn = self.args.rollout
        adv = np.zeros_like(buf["rew"])
        last = np.zeros_like(last_val)
        for t in reversed(range(Tn)):
            nextv = last_val if t == Tn - 1 else buf["val"][t + 1]
            nonterm = (1.0 - buf["done"][t])[:, None]
            delta = buf["rew"][t] + self.gamma * nextv * nonterm - buf["val"][t]
            last = delta + self.gamma * self.args.lam * nonterm * last
            adv[t] = last
        return adv, adv + buf["val"]

    # ---- PPO update ----------------------------------------------------------
    def update(self, buf, adv, ret):
        a = self.args
        N = a.rollout * a.n_envs * A
        vis = self.T(buf["vis"].reshape(N, *buf["vis"].shape[3:]))
        vec = self.T(buf["vec"].reshape(N, -1))
        act = self.T(buf["act"].reshape(N, 4))
        old_lp = self.T(buf["logp"].reshape(N))
        state = self.T(np.repeat(buf["state"][:, :, None, :], A, axis=2).reshape(N, STATE_DIM))
        onehot = self.eye.repeat(a.rollout * a.n_envs, 1)
        advt = self.T(adv.reshape(N))
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)
        rett = self.T(ret.reshape(N))
        self.vnorm.update(rett)
        ret_n = self.vnorm.normalize(rett)

        logs = defaultdict(list)
        mb = N // a.minibatches
        stop = False
        for _ in range(a.epochs):
            perm = torch.randperm(N, device=self.dev)
            for i in range(a.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                lp, ent, mu, gl = self.actor.evaluate(vis[idx], vec[idx], act[idx])
                ratio = (lp - old_lp[idx]).exp()
                s1, s2 = ratio * advt[idx], ratio.clamp(1 - a.clip, 1 + a.clip) * advt[idx]
                pl = -torch.min(s1, s2).mean()
                loss_a = pl - a.ent_coef * ent.mean()
                if a.mirror_coef > 0:
                    ml = mirror_consistency_loss(self.actor, vis[idx], vec[idx], mu, gl)
                    loss_a = loss_a + a.mirror_coef * ml
                    logs["mirror"].append(ml.item())
                self.opt_a.zero_grad()
                loss_a.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), a.max_grad_norm)
                self.opt_a.step()

                v = self.critic(vis[idx], vec[idx], state[idx], onehot[idx])
                vl = F.huber_loss(v, ret_n[idx], delta=10.0)
                self.opt_c.zero_grad()
                (a.vf_coef * vl).backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), a.max_grad_norm)
                self.opt_c.step()

                kl = ((ratio - 1) - (ratio.log())).mean().item()
                logs["pl"].append(pl.item()); logs["vl"].append(vl.item())
                logs["ent"].append(ent.mean().item()); logs["kl"].append(kl)
                if kl > 1.5 * a.target_kl:
                    stop = True
                    break
            if stop:
                break
        return {k: float(np.mean(v)) for k, v in logs.items()}

    # ---- main loop --------------------------------------------------------------
    def train(self):
        a = self.args
        if a.resume:
            self.load(os.path.join(self.ckpt.cfg.out_dir, "latest.pt") if a.resume == "latest" else a.resume)
        self.ckpt.set_progress(self.steps)
        obs_list, state_list = [], []
        for e, env in enumerate(self.envs):
            o, _ = env.reset(seed=a.seed + e, options=self.opts())
            obs_list.append(o)
            state_list.append(env.state())
        run_ret = np.zeros(a.n_envs)
        t0, steps0 = time.time(), self.steps
        for it in range(self.it + 1, a.iters + 1):
            ep_stats = []
            buf, last_val = self.rollout(obs_list, state_list, ep_stats, run_ret)
            adv, ret = self.gae(buf, last_val)
            logs = self.update(buf, adv, ret)
            self.it, self.steps = it, self.steps + a.rollout * a.n_envs
            steps = self.steps
            msg = f"[it {it:4d}] steps={steps:8d} sps={(steps - steps0) / (time.time() - t0):6.0f}"
            if self.cur:
                msg += f" | stage={self.cur.stage} diff={self.cur.difficulty:.1f}"
            if ep_stats:
                sr = np.mean([e["success"] for e in ep_stats])
                comp = {k: np.mean([e["comp_sum"][k] for e in ep_stats]) for k in REWARD_KEYS}
                top = " ".join(f"{k[:5]}={v:+.1f}" for k, v in comp.items() if abs(v) >= 0.05)
                msg += (f" | eps={len(ep_stats)} succ={sr:.2f} ret={np.mean([e['return'] for e in ep_stats]):+.2f} "
                        f"drops={np.mean([e['drops'] for e in ep_stats]):.1f} grips={np.mean([e['grips'] for e in ep_stats]):.1f} "
                        f"| {top}")
            msg += " | " + " ".join(f"{k}={v:.3f}" for k, v in logs.items())
            print(msg, flush=True)
            for p in self.ckpt.step(it, steps, self.level()):
                print("  saved", p, flush=True)
        for p in self.ckpt.finish(self.it, self.steps):
            print("  saved", p, flush=True)

    def level(self) -> str:
        return self.cur.level() if self.cur else f"{self.fixed_opts['stage']}_{self.fixed_opts['difficulty']:.1f}"

    def save(self, path, kind="full"):
        """CheckpointManager から呼ばれる。kind='actor' は配備/評価用の軽量版。"""
        if kind == "actor":
            torch.save(dict(actor=self.actor.state_dict(), iteration=self.it, steps=self.steps,
                            level=self.level()), path)
            return
        torch.save(dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                        vnorm=self.vnorm.state_dict(), opt_a=self.opt_a.state_dict(), opt_c=self.opt_c.state_dict(),
                        curriculum=self.cur.state_dict() if self.cur else None, level=self.level(),
                        iteration=self.it, steps=self.steps, args=vars(self.args)), path)

    def load(self, path):
        ck = torch.load(path, map_location=self.dev)
        assert "critic" in ck, "再開には full チェックポイント (ckpt_*.pt / latest.pt) が必要です (actor_*.pt は不可)"
        self.actor.load_state_dict(ck["actor"]); self.critic.load_state_dict(ck["critic"])
        self.vnorm.load_state_dict(ck["vnorm"])
        self.opt_a.load_state_dict(ck["opt_a"]); self.opt_c.load_state_dict(ck["opt_c"])
        if self.cur and ck.get("curriculum"):
            self.cur.load_state_dict(ck["curriculum"])
        self.it, self.steps = int(ck["iteration"]), int(ck["steps"])
        print(f"resumed from {path}: it={self.it} steps={self.steps} level={ck.get('level')}")

    # ---- evaluation (決定的方策) --------------------------------------------------
    def evaluate(self, path, n):
        ck = torch.load(path, map_location=self.dev)
        self.actor.load_state_dict(ck["actor"])
        self.actor.eval()
        env = self.envs[0]
        opts = self.fixed_opts
        res = []
        for k in range(n):
            obs, _ = env.reset(seed=1000 + k, options=opts)
            while env.agents:
                vis, vec = stack_obs([obs])
                act, _ = self.actor.act(self.T(vis[0]), self.T(vec[0]), deterministic=True)
                obs, _, _, _, info = env.step(to_env_action(act.cpu().numpy()))
            res.append(info[NAMES[0]]["episode"])
        print(f"eval {opts}: success={np.mean([r['success'] for r in res]):.2f} "
              f"steps={np.mean([r['steps'] for r in res]):.0f} drops={np.mean([r['drops'] for r in res]):.2f} "
              f"collisions={np.mean([r['collisions'] for r in res]):.1f}")


if __name__ == "__main__":
    args = parse()
    if args.smoke:
        args.iters, args.n_envs, args.rollout, args.epochs, args.dim, args.depth = 2, 2, 32, 1, 32, 1
        args.out, args.save_every, args.keep_last = "runs_smoke", 1, 2
    tr = Trainer(args)
    if args.eval:
        tr.evaluate(args.eval, args.eval_episodes)
    else:
        tr.train()
