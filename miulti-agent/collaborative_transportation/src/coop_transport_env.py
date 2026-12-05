"""
coop_transport_env.py
=====================
2台のロボットが協調して荷物を迷路状の経路で搬送する MARL 環境
(PettingZoo ParallelEnv 互換 / 依存: numpy のみ。pettingzoo, gymnasium, pyyaml, matplotlib は任意)

設計方針
--------
* 物理: 2D 円(ロボット/荷物) × 占有グリッド(壁・障害物) の軽量運動学。1step が高速で大量サンプリング向き。
  (PyBullet 版へ移す場合も、Env 層 (報酬/観測/終了判定) はそのまま流用できるよう物理を `_step_physics` に隔離)
* 視覚: 自己中心の「レイスキャン画像」 (n_rays, 5)  [depth, is_wall, is_partner, is_cargo, goal_seen]
  壁による遮蔽あり・FOV/解像度/距離は SensorConfig で変更可。部分観測。
* 報酬: ★本コードの核心★ ``RewardConfig`` のコメントと ``_compute_rewards`` を参。
  - 密な進捗は「ポテンシャルベース報酬整形 F = γΦ(s') - Φ(s)」だけで与える (最適方策を変えず、往復/グリップ連打で稼げない)
  - 進捗は迷路の「測地距離 (経路距離)」で測る (ユークリッド距離は曲がり角で局所解になる)
  - 報酬成分を info["reward_components"] に全て出力 (チューニング/デバッグ用)
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field, is_dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# 任意依存 (無ければ最小シムで代替)
# ----------------------------------------------------------------------------
try:  # pragma: no cover
    from gymnasium import spaces
except Exception:  # pragma: no cover
    class _Box:
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.dtype = dtype
            low = np.asarray(low, dtype=dtype)
            high = np.asarray(high, dtype=dtype)
            self.shape = tuple(shape) if shape is not None else low.shape
            self.low = np.broadcast_to(low, self.shape).copy()
            self.high = np.broadcast_to(high, self.shape).copy()

        def sample(self):
            lo = np.where(np.isfinite(self.low), self.low, -1.0)
            hi = np.where(np.isfinite(self.high), self.high, 1.0)
            return np.random.uniform(lo, hi).astype(self.dtype)

        def contains(self, x):
            x = np.asarray(x)
            return x.shape == self.shape and bool(np.all(x >= self.low) and np.all(x <= self.high))

    class _Dict(dict):
        def sample(self):
            return {k: v.sample() for k, v in self.items()}

        def contains(self, x):
            return all(self[k].contains(x[k]) for k in self)

    class spaces:  # type: ignore
        Box = _Box
        Dict = _Dict

try:  # pragma: no cover
    from pettingzoo import ParallelEnv
except Exception:  # pragma: no cover
    class ParallelEnv:  # type: ignore
        pass


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
@dataclass
class MapConfig:
    res: float = 0.25                 # グリッド解像度 [m/cell]
    lattice_n: int = 4                # 経路ノード格子 (n x n)
    spacing: float = 4.0              # ノード間隔 [m]
    margin: float = 1.5               # 外周余白 [m]
    width_easy: float = 2.4           # difficulty=0 の経路幅 [m]
    width_hard: float = 1.5           # difficulty=1 の経路幅 [m]
    edges_easy: int = 3               # 経路セグメント数 (difficulty 0 → 1)
    edges_hard: int = 7
    branches_hard: int = 2            # 分岐(行き止まり)数 @difficulty=1
    obstacles_hard: int = 6           # 静的障害物数 @difficulty=1
    difficulty: float = 0.0           # 0..1 (reset(options={"difficulty": x}) で上書き可)


@dataclass
class RobotConfig:
    radius: float = 0.20
    max_v: float = 0.6                # [m/s]
    max_omega: float = 2.0            # [rad/s]
    vel_smooth: float = 0.5           # 指令への一次遅れ係数 (1=即時)
    grip_on: float = 0.6              # grip 指令ヒステリシス (>on で ON, <off で OFF)
    grip_off: float = 0.4


@dataclass
class CargoConfig:
    radius: float = 0.25
    grip_range: float = 0.75          # ロボット-荷物 中心距離がこれ以下で保持可能
    max_sep: float = 1.2              # 搬送中 ロボット間距離がこれを超えると落下
    regrip_cooldown: int = 5          # 落下後の再保持禁止ステップ数 (落下→即再保持ループ対策)


@dataclass
class SensorConfig:
    n_rays: int = 32
    fov_deg: float = 120.0
    max_range: float = 6.0
    ray_step: float = 0.1
    near_range: float = 1.5           # 近接センサ: この距離内の荷物は FOV 外でも相対位置が分かる (真横で見失う罠の防止)
    comm_range: float = 6.0           # この距離内なら相手ロボット状態を共有 (通信/近接認識)
    nav_hint: bool = True             # True: 経路方向ヒント(ナビ) を観測に含める / False: ハードモード


@dataclass
class RewardConfig:
    """
    報酬設計の考え方 (スケール: ゴール=+10 を基準にする)
    ---------------------------------------------------------------
    [A] 密な誘導 = ポテンシャルベース整形のみ  F = γΦ(s') − Φ(s)
        Φ_team  = carry_weight * clip(1 − 荷物の測地距離/初期測地距離, 0, 1) + hold_weight * 保持中
        Φ_i     = approach_weight * (1 − 荷物までの残距離/approach_norm) [未保持時] + ready_weight * (射程内&grip ON)
        ※ Φ は常に 0 以上にする。Φ<0 だと γ<1 のとき静止しているだけで (γ−1)Φ>0 が毎step入る(idle ハック)。
        → 保持=+hold_weight, 落下=−hold_weight が自動で付く (保持成功報酬/落下ペナルティ相当)。
          往復・保持/解除の連打は Φ の telescoping で合計ゼロ(γ<1 ならむしろ微損) = 報酬ハックできない。
    [B] 疎で大きい報酬 = ゴール(+10, 保持解除で成功)。失敗(落下回数超過)は軽い負報酬。
    [C] 非ポテンシャル項(小さく): 時間, 追加落下ペナルティ, 衝突, 間隔逸脱, 隊形。
        これらは [A] の合計(最大 ≒ carry+hold+approach ≒ 6.3)より十分小さく保ち、進捗信号を潰さない。
        (衝突 −5/step のような大きな値は「動かない」が最適になる典型的失敗原因)
    [D] クレジットアサインメント: チーム項は全員同額、個別項(接近/準備/自分の衝突)は各自に付与。
    """
    gamma: float = 0.99               # ★学習アルゴリズムの γ と必ず揃える★
    # --- potential (dense) ---
    carry_weight: float = 5.0
    hold_weight: float = 1.0
    approach_weight: float = 0.5
    approach_norm: float = 6.0        # [m]
    ready_weight: float = 0.2
    # --- sparse ---
    goal_reward: float = 10.0
    failure_penalty: float = -2.0
    # --- small non-potential terms ---
    time_penalty: float = -0.005
    drop_penalty: float = -0.5        # 落下イベント1回たり(ポテンシャル由来の -hold_weight に加算)
    collision_penalty: float = -0.05  # 壁/相手との接触 1step あたり (個別)
    cargo_collision_penalty: float = -0.02 # 搬送中の荷物が壁に接触 (チーム)
    sep_weight: float = 0.05          # 間隔が落下限界に近づくほど罰 (落下の予防信号)
    sep_soft_frac: float = 0.8
    # --- formation (optional) ---
    formation_enabled: bool = True
    formation_weight: float = 0.02    # 狭い箇所で、ペア軸が進行方向に直交(横並び)なら加点
    narrow_wide: float = 1.0          # 半幅[m]: これ以上は広いとみなし隊形報酬なし
    narrow_tight: float = 0.65
    # --- 個別/チーム配分 ---
    individual_scale: float = 1.0     # 個別項の係数 (0 で完全チーム報酬)


@dataclass
class TerminationConfig:
    max_steps: int = 600
    max_drops: int = 5                # 落下 (重複含む) がこれに達したら失敗
    goal_radius: float = 0.7
    auto_release_steps: int = 0       # >0: ゴール内で保持し続けたら自動成功 (序盤の学習補助。0=仕様通り解除が必要)


@dataclass
class EnvConfig:
    dt: float = 0.1
    map: MapConfig = field(default_factory=MapConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    cargo: CargoConfig = field(default_factory=CargoConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    term: TerminationConfig = field(default_factory=TerminationConfig)


def load_config(src=None) -> EnvConfig:
    """dict もしくは YAML パスから EnvConfig を構築 (部分指定可)。"""
    cfg = EnvConfig()
    if src is None:
        return cfg
    if isinstance(src, str):
        import yaml
        with open(src, "r", encoding="utf-8") as f:
            src = yaml.safe_load(f) or {}

    def upd(obj, d):
        for k, v in d.items():
            cur = getattr(obj, k)
            if is_dataclass(cur):
                upd(cur, v)
            else:
                setattr(obj, k, type(cur)(v) if cur is not None else v)

    upd(cfg, src)
    return cfg


# ----------------------------------------------------------------------------
# Map
# ----------------------------------------------------------------------------
SQ2 = math.sqrt(2.0)
_N8 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def _cheb_dist_cells(wall: np.ndarray) -> np.ndarray:
    """壁からのチェビシェフ距離[cell] (壁=0, 壁に接する空きセル=1, ...)。"""
    cur = ~wall
    d = np.zeros(wall.shape, dtype=np.int32)
    lvl = 1
    while cur.any():
        d[cur] = lvl
        p = np.pad(cur, 1)
        cur = (cur & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
               & p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:])
        lvl += 1
    return d


def _reachable(mask: np.ndarray, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    if not (mask[a] and mask[b]):
        return False
    W, H = mask.shape
    seen = np.zeros_like(mask)
    seen[a] = True
    dq = deque([a])
    while dq:
        x, y = dq.popleft()
        if (x, y) == b:
            return True
        for dx, dy in _N8[:4]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and mask[nx, ny] and not seen[nx, ny]:
                seen[nx, ny] = True
                dq.append((nx, ny))
    return False


def _dijkstra(mask: np.ndarray, cost: np.ndarray, src: Tuple[int, int], res: float) -> np.ndarray:
    W, H = mask.shape
    m = mask.ravel().tolist()
    c = cost.ravel().tolist()
    dist = [math.inf] * (W * H)
    s = src[0] * H + src[1]
    dist[s] = 0.0
    pq = [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        x, y = divmod(u, H)
        for dx, dy in _N8:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W and 0 <= ny < H):
                continue
            v = nx * H + ny
            if not m[v]:
                continue
            if dx != 0 and dy != 0 and not (m[(x + dx) * H + y] and m[x * H + (y + dy)]):
                continue  # 角抜け禁止
            nd = d + (SQ2 if dx and dy else 1.0) * res * 0.5 * (c[u] + c[v])
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return np.array(dist).reshape(W, H)


@dataclass
class GridMap:
    wall: np.ndarray
    res: float
    start_pos: np.ndarray
    start_dir: np.ndarray
    cargo_pos: np.ndarray
    goal_pos: np.ndarray
    clear_cells: np.ndarray
    field: np.ndarray        # ゴールまでの測地距離 (壁際コスト加重)
    flow: np.ndarray         # 先読み経路方向 (W,H,2)
    G0: float                # 荷物初期位置の測地距離 (正規化用)
    n_corners: int
    size_m: Tuple[float, float]

    def cell(self, p) -> Tuple[int, int]:
        W, H = self.wall.shape
        return (int(np.clip(p[0] / self.res, 0, W - 1)), int(np.clip(p[1] / self.res, 0, H - 1)))

    def geo(self, p) -> float:
        v = self.field[self.cell(p)]
        return float(v) if np.isfinite(v) else self.G0 * 1.5

    def flow_dir(self, p) -> np.ndarray:
        return self.flow[self.cell(p)]

    def clearance_m(self, p) -> float:
        return max(0.0, (self.clear_cells[self.cell(p)] - 0.5) * self.res)

    def hits(self, p, r: float) -> bool:
        """円(中心p, 半径r) が壁セルと重なるか。"""
        res = self.res
        W, H = self.wall.shape
        ix0, ix1 = int((p[0] - r) / res), int((p[0] + r) / res)
        iy0, iy1 = int((p[1] - r) / res), int((p[1] + r) / res)
        if p[0] - r < 0 or p[1] - r < 0 or ix1 >= W or iy1 >= H:
            return True
        sub = self.wall[ix0:ix1 + 1, iy0:iy1 + 1]
        if not sub.any():
            return False
        xs = np.arange(ix0, ix1 + 1) * res
        ys = np.arange(iy0, iy1 + 1) * res
        cx = np.clip(p[0], xs, xs + res)[:, None]
        cy = np.clip(p[1], ys, ys + res)[None, :]
        return bool((((cx - p[0]) ** 2 + (cy - p[1]) ** 2 < r * r) & sub).any())


class MapGenerator:
    """格子ノード上の自己回避ウォーク(本線: start→goal) + 行き止まり分岐 + 静的障害物。難易度で幅/曲がり/分岐/障害物を調整。
    障害物は「ロボット1台が通れる経路が必ず残る」ことを検証して配置する (通行可能性の保証)。"""

    DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    def __init__(self, cfg: MapConfig, robot_r: float, cargo_r: float):
        self.cfg, self.robot_r, self.cargo_r = cfg, robot_r, cargo_r

    def _walk(self, rng, n_edges: int, straight_bias: float) -> List[Tuple[int, int]]:
        N = self.cfg.lattice_n
        best: List[Tuple[int, int]] = []
        for _ in range(100):
            cur = (int(rng.integers(N)), int(rng.integers(N)))
            path, dr = [cur], None
            for _ in range(n_edges):
                c, w = [], []
                for d in self.DIRS:
                    nx = (cur[0] + d[0], cur[1] + d[1])
                    if 0 <= nx[0] < N and 0 <= nx[1] < N and nx not in path:
                        c.append((d, nx))
                        w.append(straight_bias if d == dr else 1.0)
                if not c:
                    break
                k = int(rng.choice(len(c), p=np.array(w) / sum(w)))
                dr, cur = c[k]
                path.append(cur)
            if len(path) > len(best):
                best = path
            if len(path) - 1 >= n_edges:
                break
        return best

    def generate(self, rng: np.random.Generator, difficulty: float) -> GridMap:
        cfg = self.cfg
        d = float(np.clip(difficulty, 0.0, 1.0))
        lerp = lambda a, b: a + (b - a) * d
        width = lerp(cfg.width_easy, cfg.width_hard)
        n_edges = max(2, int(round(lerp(cfg.edges_easy, cfg.edges_hard))))
        path = self._walk(rng, n_edges, straight_bias=1.5 - d)
        used = set(path)
        edges = list(zip(path[:-1], path[1:]))
        # 行き止まり分岐
        for _ in range(int(round(lerp(0, cfg.branches_hard)))):
            if len(path) < 3:
                break
            u = path[int(rng.integers(1, len(path) - 1))]
            opts = [(u[0] + a, u[1] + b) for a, b in self.DIRS
                    if 0 <= u[0] + a < cfg.lattice_n and 0 <= u[1] + b < cfg.lattice_n and (u[0] + a, u[1] + b) not in used]
            if opts:
                v = opts[int(rng.integers(len(opts)))]
                edges.append((u, v))
                used.add(v)

        res = cfg.res
        size = 2 * cfg.margin + (cfg.lattice_n - 1) * cfg.spacing
        W = H = int(math.ceil(size / res))
        node = lambda n: np.array([cfg.margin + n[0] * cfg.spacing, cfg.margin + n[1] * cfg.spacing])
        xs = (np.arange(W) + 0.5) * res
        ys = (np.arange(H) + 0.5) * res
        free = np.zeros((W, H), dtype=bool)
        for u, v in edges:
            a, b = node(u), node(v)
            lo, hi = np.minimum(a, b) - width / 2, np.maximum(a, b) + width / 2
            free |= ((xs[:, None] >= lo[0]) & (xs[:, None] <= hi[0]) & (ys[None, :] >= lo[1]) & (ys[None, :] <= hi[1]))
        wall = ~free

        start, goal = node(path[0]), node(path[-1])
        sdir = node(path[1]) - start
        sdir /= np.linalg.norm(sdir)
        cargo = start + sdir * float(rng.uniform(1.3, 2.0))

        # 障害物 (通行可能性を保証)
        def passable(w):
            m = _cheb_dist_cells(w) >= 2
            return _reachable(m, (int(start[0] / res), int(start[1] / res)), (int(goal[0] / res), int(goal[1] / res)))

        for _ in range(int(round(lerp(0, cfg.obstacles_hard)))):
            for _try in range(40):
                bw, bh = int(rng.integers(2, 4)), int(rng.integers(2, 4))
                x, y = int(rng.integers(1, W - bw)), int(rng.integers(1, H - bh))
                if wall[x:x + bw, y:y + bh].any():
                    continue
                ctr = np.array([(x + bw / 2) * res, (y + bh / 2) * res])
                if min(np.linalg.norm(ctr - q) for q in (start, cargo, goal)) < 2.0:
                    continue
                w2 = wall.copy()
                w2[x:x + bw, y:y + bh] = True
                if passable(w2):
                    wall = w2
                    break

        cc = _cheb_dist_cells(wall)
        # 壁際ほど高コスト → 経路方向/測地距離が通路中央寄りになる
        cost = 1.0 + 3.0 * np.clip((3 - cc) / 2.0, 0, 1)
        gcell = (int(goal[0] / res), int(goal[1] / res))
        fld = _dijkstra(~wall, cost, gcell, res)

        # 先読み経路方向 (最急降下を 4 セル先まで)
        fpad = np.pad(fld, 1, constant_values=np.inf)
        bx, by = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
        best, nx_, ny_ = fld.copy(), bx.copy(), by.copy()
        for dx, dy in _N8:
            cand = fpad[1 + dx:1 + dx + W, 1 + dy:1 + dy + H]
            better = cand < best
            best = np.where(better, cand, best)
            nx_ = np.where(better, bx + dx, nx_)
            ny_ = np.where(better, by + dy, ny_)
        nxt = (nx_ * H + ny_).ravel()
        for _ in range(2):
            nxt = nxt[nxt]
        tx, ty = (nxt // H).reshape(W, H), (nxt % H).reshape(W, H)
        vec = np.stack([tx - bx, ty - by], -1).astype(np.float32)
        nrm = np.linalg.norm(vec, axis=-1, keepdims=True)
        flow = np.where(nrm > 0, vec / np.maximum(nrm, 1e-6), 0.0).astype(np.float32)

        gm = GridMap(wall=wall, res=res, start_pos=start, start_dir=sdir, cargo_pos=cargo, goal_pos=goal,
                     clear_cells=cc, field=fld, flow=flow, G0=1.0, n_corners=max(0, len(path) - 2),
                     size_m=(W * res, H * res))
        gm.G0 = max(gm.geo(cargo), 1.0)
        return gm


# ----------------------------------------------------------------------------
# Curriculum helper
# ----------------------------------------------------------------------------
class Curriculum:
    """直近 window エピソードの成功率で難易度を上下 (env.reset(options={'difficulty': cur.difficulty}))。"""

    def __init__(self, window: int = 50, up: float = 0.8, down: float = 0.3, step: float = 0.1, start: float = 0.0):
        self.window, self.up, self.down, self.step = window, up, down, step
        self.difficulty = start
        self.hist: deque = deque(maxlen=window)

    def update(self, success: bool) -> float:
        self.hist.append(float(success))
        if len(self.hist) == self.window:
            sr = float(np.mean(self.hist))
            if sr >= self.up:
                self.difficulty = min(1.0, self.difficulty + self.step)
                self.hist.clear()
            elif sr <= self.down:
                self.difficulty = max(0.0, self.difficulty - self.step)
                self.hist.clear()
        return self.difficulty


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
VEC_DIM = 21
STATE_DIM = 21
REWARD_KEYS = ["time", "carry", "hold", "approach", "ready", "goal", "drop", "collision",
               "cargo_collision", "sep", "formation", "failure"]


class CooperativeTransportEnv(ParallelEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "coop_transport_v0"}

    def __init__(self, config: Optional[EnvConfig] = None, render_mode: Optional[str] = None):
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        self.possible_agents = ["agent_0", "agent_1"]
        self.agents: List[str] = []
        self.difficulty = self.cfg.map.difficulty
        self.rng = np.random.default_rng()
        self.map_gen = MapGenerator(self.cfg.map, self.cfg.robot.radius, self.cfg.cargo.radius)
        s = self.cfg.sensor
        self._ray_off = np.deg2rad(np.linspace(-s.fov_deg / 2, s.fov_deg / 2, s.n_rays))
        self._ray_ts = np.arange(1, int(s.max_range / s.ray_step) + 1) * s.ray_step
        self.metrics_hist: deque = deque(maxlen=100)
        self.map: Optional[GridMap] = None
        self._fig = None

    # ---- spaces -------------------------------------------------------------
    @lru_cache(maxsize=None)
    def observation_space(self, agent=None):
        return spaces.Dict({
            "visual": spaces.Box(0.0, 1.0, shape=(self.cfg.sensor.n_rays, 5), dtype=np.float32),
            "vector": spaces.Box(-np.inf, np.inf, shape=(VEC_DIM,), dtype=np.float32),
        })

    @lru_cache(maxsize=None)
    def action_space(self, agent=None):
        # [vx, vy, omega, grip]  (vx,vy,omega は機体座標系, grip は 0..1 → ヒステリシスでバイナリ化)
        return spaces.Box(np.array([-1, -1, -1, 0], np.float32), np.array([1, 1, 1, 1], np.float32), dtype=np.float32)

    # ---- reset --------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options and "difficulty" in options:
            self.difficulty = float(options["difficulty"])
        cfg = self.cfg
        self.map = self.map_gen.generate(self.rng, self.difficulty)
        m = self.map
        self.agents = list(self.possible_agents)
        perp = np.array([-m.start_dir[1], m.start_dir[0]])
        sgn = 1.0 if self.rng.random() < 0.5 else -1.0
        lat = min(0.45, 0.5 * self.cfg.map.width_hard / 2 + 0.2)
        self.pos = np.stack([m.start_pos + perp * lat * sgn, m.start_pos - perp * lat * sgn]).astype(np.float64)
        base = math.atan2(m.start_dir[1], m.start_dir[0])
        self.yaw = base + self.rng.uniform(-0.3, 0.3, size=2)
        self.vel_b = np.zeros((2, 3))             # [vx_b, vy_b, omega]
        self.grip = np.zeros(2, dtype=bool)
        self.cargo = m.cargo_pos.astype(np.float64).copy()
        self.held = False
        self.cooldown = 0
        self.t = 0
        self.n_drops = 0
        self.n_grips = 0
        self.goal_hold = 0
        self.collisions = 0
        self.cargo_collisions = 0
        self.first_hold_t = -1
        self.ep_comp = {k: 0.0 for k in REWARD_KEYS}
        self._phi = self._phi_parts()
        obs = {a: self._obs(i) for i, a in enumerate(self.agents)}
        return obs, {a: {"difficulty": self.difficulty} for a in self.agents}

    # ---- physics helpers ----------------------------------------------------
    def _blocked(self, i: int, p: np.ndarray) -> int:
        """0: free / 1: wall / 2: robot / 3: cargo(未保持時) / 4: 搬送中の荷物が壁に接触"""
        r = self.cfg.robot.radius
        if self.map.hits(p, r):
            return 1
        if np.linalg.norm(p - self.pos[1 - i]) < 2 * r:
            return 2
        if not self.held and np.linalg.norm(p - self.cargo) < r + self.cfg.cargo.radius:
            return 3
        if self.held and self.map.hits((p + self.pos[1 - i]) / 2.0, self.cfg.cargo.radius):
            return 4   # 搬送中: 荷物(中点)が壁に当たる移動は不可 (壁に沿って滑れる)
        return 0

    def _move_robot(self, i: int, act: np.ndarray, ev: dict):
        rc, dt = self.cfg.robot, self.cfg.dt
        cmd = np.array([act[0] * rc.max_v, act[1] * rc.max_v, act[2] * rc.max_omega])
        self.vel_b[i] = rc.vel_smooth * cmd + (1 - rc.vel_smooth) * self.vel_b[i]
        self.yaw[i] += self.vel_b[i][2] * dt
        c, s = math.cos(self.yaw[i]), math.sin(self.yaw[i])
        vw = np.array([c * self.vel_b[i][0] - s * self.vel_b[i][1], s * self.vel_b[i][0] + c * self.vel_b[i][1]])
        new = self.pos[i] + vw * dt
        code = self._blocked(i, new)
        if code == 0:
            self.pos[i] = new
            return
        if code == 1:
            ev["wall_hit"][i] = True
        elif code == 2:
            ev["robot_hit"][i] = True
        elif code == 4:
            ev["cargo_hit"] = True
        # 壁/相手に沿って滑る
        for cand in (np.array([new[0], self.pos[i][1]]), np.array([self.pos[i][0], new[1]])):
            if self._blocked(i, cand) == 0:
                self.pos[i] = cand
                return
        self.vel_b[i][:2] = 0.0

    def _in_goal(self) -> bool:
        return bool(np.linalg.norm(self.cargo - self.map.goal_pos) <= self.cfg.term.goal_radius)

    def _release(self, ev: dict, stretch: bool = False):
        self.held = False
        self.goal_hold = 0
        if self._in_goal() and not stretch:
            ev["success"] = True
        else:
            ev["drop"] = True
            self.n_drops += 1
            self.cooldown = self.cfg.cargo.regrip_cooldown

    # ---- step ---------------------------------------------------------------
    def step(self, actions: Dict[str, np.ndarray]):
        cfg = self.cfg
        lo, hi = self.action_space().low, self.action_space().high
        a = np.zeros((2, 4), np.float32)
        for i, ag in enumerate(self.possible_agents):
            if ag in actions:
                a[i] = np.clip(np.asarray(actions[ag], np.float32), lo, hi)
        self.t += 1
        ev = dict(drop=False, success=False, attach=False, cargo_hit=False,
                  wall_hit=[False, False], robot_hit=[False, False])

        # grip (ヒステリシス)
        for i in range(2):
            if a[i, 3] > cfg.robot.grip_on:
                self.grip[i] = True
            elif a[i, 3] < cfg.robot.grip_off:
                self.grip[i] = False

        # 移動 (処理順はランダム化して先手有利をなくす)
        prev = self.pos.copy()
        for i in self.rng.permutation(2):
            self._move_robot(int(i), a[i], ev)

        # 搬送中: 荷物は中点に拘束。壁に当たるなら両者の移動を取り消し
        if self.held:
            mid = self.pos.mean(0)
            if self.map.hits(mid, cfg.cargo.radius):   # 逐次移動の合成で稀に発生: 取消し
                self.pos = prev
                self.vel_b[:, :2] = 0.0
                ev["cargo_hit"] = True
            else:
                self.cargo = mid
            self.cargo_collisions += int(ev["cargo_hit"])
            if np.linalg.norm(self.pos[0] - self.pos[1]) > cfg.cargo.max_sep:
                self._release(ev, stretch=True)          # 間隔超過 → 落下
            elif not self.grip.all():
                self._release(ev)                        # 解除: ゴール内なら成功/それ以外は落下
        elif self.cooldown > 0:
            self.cooldown -= 1

        # 保持成立判定
        if not self.held and not ev["success"] and self.cooldown == 0 and self.grip.all():
            d = np.linalg.norm(self.pos - self.cargo, axis=1)
            sep = np.linalg.norm(self.pos[0] - self.pos[1])
            mid = self.pos.mean(0)
            if (d <= cfg.cargo.grip_range).all() and sep <= cfg.cargo.max_sep * 0.95                     and not self.map.hits(mid, cfg.cargo.radius):
                self.held = True
                self.cargo = mid
                ev["attach"] = True
                self.n_grips += 1
                if self.first_hold_t < 0:
                    self.first_hold_t = self.t

        # ゴール内保持の自動成功 (任意)
        if self.held and cfg.term.auto_release_steps > 0:
            self.goal_hold = self.goal_hold + 1 if self._in_goal() else 0
            if self.goal_hold >= cfg.term.auto_release_steps:
                self.held = False
                ev["success"] = True
        ev_collide = [ev["wall_hit"][i] or ev["robot_hit"][i] for i in range(2)]
        self.collisions += int(any(ev_collide))

        success = ev["success"]
        failure = (not success) and self.n_drops >= cfg.term.max_drops
        terminated = success or failure
        truncated = (not terminated) and self.t >= cfg.term.max_steps

        rewards, comps = self._compute_rewards(ev, success, failure)
        obs = {ag: self._obs(i) for i, ag in enumerate(self.agents)}
        done = terminated or truncated
        infos = {ag: {"reward_components": comps[i]} for i, ag in enumerate(self.agents)}
        if done:
            stats = dict(success=success, steps=self.t, drops=self.n_drops, grips=self.n_grips,
                         collisions=self.collisions, cargo_collisions=self.cargo_collisions,
                         first_hold_t=self.first_hold_t, difficulty=self.difficulty,
                         final_geo_frac=self.map.geo(self.cargo) / self.map.G0,
                         comp_sum=dict(self.ep_comp), truncated=truncated)
            self.metrics_hist.append(stats)
            for ag in infos:
                infos[ag]["episode"] = stats
        term_d = {ag: terminated for ag in self.agents}
        trunc_d = {ag: truncated for ag in self.agents}
        if done:
            self.agents = []
        return obs, rewards, term_d, trunc_d, infos

    # ---- reward (★核心★) -----------------------------------------------------
    def _phi_parts(self, force_held: bool = False):
        rc = self.cfg.reward
        m = self.map
        # ★全 Φ を 0 以上にする★: Φ<0 だと静止でも (γ-1)Φ>0 が毎step貰える(idle ハック)。Φ>=0 なら静止のリークは<=0。
        carry = rc.carry_weight * float(np.clip(1.0 - m.geo(self.cargo) / m.G0, 0.0, 1.0))
        held = self.held or force_held
        hold = rc.hold_weight * float(held)
        d = np.linalg.norm(self.pos - self.cargo, axis=1)
        dd = np.maximum(0.0, d - 0.8 * self.cfg.cargo.grip_range)
        appr = rc.approach_weight * (1.0 - np.minimum(1.0, dd / rc.approach_norm)) * (0.0 if held else 1.0)
        ready = rc.ready_weight * ((d <= self.cfg.cargo.grip_range) & self.grip & (not held)).astype(float)
        return carry, hold, appr, ready

    def _compute_rewards(self, ev: dict, success: bool, failure: bool):
        rc, cc = self.cfg.reward, self.cfg.cargo
        g = rc.gamma
        pc, ph, pa, pr = self._phi
        nc, nh, na, nr = self._phi_parts(force_held=success)   # 成功時の解除で hold 分を失わせない
        self._phi = self._phi_parts()

        team = dict.fromkeys(REWARD_KEYS, 0.0)
        team["time"] = rc.time_penalty
        team["carry"] = g * nc - pc                    # ポテンシャル: 測地距離の縮小
        team["hold"] = g * nh - ph                     # ポテンシャル: 保持(+)/落下(−)
        team["goal"] = rc.goal_reward if success else 0.0
        team["drop"] = rc.drop_penalty if ev["drop"] else 0.0
        team["failure"] = rc.failure_penalty if failure else 0.0
        team["cargo_collision"] = rc.cargo_collision_penalty if ev["cargo_hit"] else 0.0
        if self.held:
            sep = float(np.linalg.norm(self.pos[0] - self.pos[1]))
            soft = rc.sep_soft_frac * cc.max_sep
            if sep > soft:
                team["sep"] = -rc.sep_weight * ((sep - soft) / (cc.max_sep - soft)) ** 2
            if rc.formation_enabled:
                narrow = float(np.clip((rc.narrow_wide - self.map.clearance_m(self.cargo))
                                       / (rc.narrow_wide - rc.narrow_tight), 0, 1))
                axis = self.pos[1] - self.pos[0]
                axis = axis / max(np.linalg.norm(axis), 1e-6)
                fd = self.map.flow_dir(self.cargo)
                align = abs(axis[0] * fd[1] - axis[1] * fd[0])   # 1: 進行方向に直交(横並び)
                team["formation"] = rc.formation_weight * narrow * align
        team_total = sum(team.values())

        rewards, comps = {}, []
        for i, ag in enumerate(self.possible_agents):
            ind = dict.fromkeys(REWARD_KEYS, 0.0)
            ind["approach"] = g * na[i] - pa[i]
            ind["ready"] = g * nr[i] - pr[i]
            if ev["wall_hit"][i] or ev["robot_hit"][i]:
                ind["collision"] = rc.collision_penalty
            ind_total = rc.individual_scale * sum(ind.values())
            rewards[ag] = float(team_total + ind_total)
            c = {k: team[k] + rc.individual_scale * ind[k] for k in REWARD_KEYS}
            comps.append(c)
            for k in REWARD_KEYS:
                self.ep_comp[k] += c[k] / 2.0          # 2 エージェント平均
        return rewards, comps

    # ---- observation --------------------------------------------------------
    def _to_body(self, i: int, v: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.yaw[i]), math.sin(self.yaw[i])
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])

    def _scan(self, i: int):
        s, m = self.cfg.sensor, self.map
        p = self.pos[i]
        ang = self.yaw[i] + self._ray_off
        dirs = np.stack([np.cos(ang), np.sin(ang)], 1)                       # (R,2)
        pts = p[None, None, :] + dirs[:, None, :] * self._ray_ts[None, :, None]
        ix, iy = (pts[..., 0] / m.res).astype(int), (pts[..., 1] / m.res).astype(int)
        W, H = m.wall.shape
        inb = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        hit = ~inb | m.wall[np.clip(ix, 0, W - 1), np.clip(iy, 0, H - 1)]
        wall_t = np.where(hit.any(1), self._ray_ts[hit.argmax(1)], s.max_range)

        def circ(c, r):
            rel = c - p
            b = dirs @ rel
            disc = b * b - (rel @ rel - r * r)
            t = b - np.sqrt(np.maximum(disc, 0.0))
            return np.where((disc >= 0) & (t > 0) & (t < s.max_range), t, np.inf)

        t_p = circ(self.pos[1 - i], self.cfg.robot.radius)
        t_c = circ(self.cargo, self.cfg.cargo.radius)
        depth = np.minimum(wall_t, np.minimum(t_p, t_c))
        is_p, is_c = (t_p <= depth) & np.isfinite(t_p), (t_c <= depth) & np.isfinite(t_c)
        is_w = ~(is_p | is_c)
        t_g = circ(m.goal_pos, self.cfg.term.goal_radius)
        inside = np.linalg.norm(m.goal_pos - p) < self.cfg.term.goal_radius
        goal_seen = (np.isfinite(t_g) & (t_g < wall_t)) | (inside & True)
        img = np.stack([depth / s.max_range, is_w, is_p, is_c, goal_seen], 1).astype(np.float32)
        return img, bool(is_c.any())

    def _obs(self, i: int) -> Dict[str, np.ndarray]:
        cfg, s, m = self.cfg, self.cfg.sensor, self.map
        img, cargo_vis = self._scan(i)
        j = 1 - i
        partner_rel = self.pos[j] - self.pos[i]
        pd = float(np.linalg.norm(partner_rel))
        p_avail = pd <= s.comm_range
        v: List[float] = []
        v += [self.vel_b[i][0] / cfg.robot.max_v, self.vel_b[i][1] / cfg.robot.max_v,
              self.vel_b[i][2] / cfg.robot.max_omega, float(self.grip[i])]                      # 4
        if p_avail:
            pr = self._to_body(i, partner_rel) / s.comm_range
            dy = self.yaw[j] - self.yaw[i]
            v += [pr[0], pr[1], math.sin(dy), math.cos(dy), float(self.grip[j]), 1.0]           # 6
        else:
            v += [0.0] * 6
        cargo_avail = cargo_vis or self.held or (float(np.linalg.norm(self.cargo - self.pos[i])) <= s.near_range)
        cd = float(np.linalg.norm(self.cargo - self.pos[i]))
        if cargo_avail:
            cr = self._to_body(i, self.cargo - self.pos[i]) / s.max_range
            v += [cr[0], cr[1], 1.0]
        else:
            v += [0.0, 0.0, 0.0]
        v += [float(self.held), float(cd <= cfg.cargo.grip_range),
              self.n_drops / max(cfg.term.max_drops, 1)]                                          # 計 16
        if s.nav_hint:
            fd = self._to_body(i, m.flow_dir(self.pos[i]))
            v += [fd[0], fd[1], min(m.geo(self.cargo) / m.G0, 1.5)]
        else:
            v += [0.0, 0.0, 0.0]
        v += [float(self._in_goal()), self.t / cfg.term.max_steps]                                # 計 21
        vec = np.asarray(v, np.float32)
        assert vec.shape == (VEC_DIM,)
        return {"visual": img, "vector": vec}

    def state(self) -> np.ndarray:
        """CTDE の集中 Critic 用グローバル状態 (正規化済み, 実行時には使わないこと)。"""
        m, cfg = self.map, self.cfg
        S = np.array(m.size_m)
        parts = []
        for i in range(2):
            parts += [*(self.pos[i] / S), math.sin(self.yaw[i]), math.cos(self.yaw[i]),
                      self.vel_b[i][0] / cfg.robot.max_v, self.vel_b[i][1] / cfg.robot.max_v, float(self.grip[i])]
        parts += [*(self.cargo / S), float(self.held), min(m.geo(self.cargo) / m.G0, 1.5)]
        parts += [*(m.goal_pos / S), self.t / cfg.term.max_steps]
        st = np.asarray(parts, np.float32)
        assert st.shape == (STATE_DIM,)
        return st

    # ---- metrics / render ---------------------------------------------------
    def get_metrics(self) -> dict:
        h = list(self.metrics_hist)
        if not h:
            return {}
        succ = [e for e in h if e["success"]]
        return dict(episodes=len(h), success_rate=len(succ) / len(h),
                    mean_goal_time=float(np.mean([e["steps"] for e in succ])) if succ else float("nan"),
                    mean_drops=float(np.mean([e["drops"] for e in h])),
                    mean_collisions=float(np.mean([e["collisions"] for e in h])),
                    mean_final_geo_frac=float(np.mean([e["final_geo_frac"] for e in h])))

    def render(self):
        if self.map is None:
            return None
        m, ppc = self.map, 6
        W, H = m.wall.shape
        img = np.where(m.wall[..., None], np.array([60, 60, 70]), np.array([225, 225, 215])).astype(np.uint8)
        img = np.repeat(np.repeat(img, ppc, 0), ppc, 1)
        X, Y = np.meshgrid((np.arange(W * ppc) + .5) * m.res / ppc, (np.arange(H * ppc) + .5) * m.res / ppc, indexing="ij")

        def disc(c, r, col):
            img[(X - c[0]) ** 2 + (Y - c[1]) ** 2 <= r * r] = col

        disc(m.goal_pos, self.cfg.term.goal_radius, (120, 220, 120))
        if self.held:
            for i in range(2):
                n = max(int(np.linalg.norm(self.pos[i] - self.cargo) / 0.05), 1)
                for k in range(n):
                    q = self.cargo + (self.pos[i] - self.cargo) * k / n
                    disc(q, 0.04, (30, 30, 30))
        disc(self.cargo, self.cfg.cargo.radius, (230, 160, 40) if not self.held else (240, 90, 30))
        for i, col in enumerate([(50, 90, 230), (200, 50, 200)]):
            disc(self.pos[i], self.cfg.robot.radius, col)
            tip = self.pos[i] + self.cfg.robot.radius * np.array([math.cos(self.yaw[i]), math.sin(self.yaw[i])])
            disc(tip, 0.06, (255, 255, 255))
        rgb = img.transpose(1, 0, 2)[::-1].copy()
        if self.render_mode == "human":  # pragma: no cover
            import matplotlib.pyplot as plt
            if self._fig is None:
                plt.ion()
                self._fig, self._ax = plt.subplots()
            self._ax.clear()
            self._ax.imshow(rgb)
            self._ax.axis("off")
            plt.pause(0.001)
        return rgb

    def close(self):
        if self._fig is not None:  # pragma: no cover
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None


def make_env(config=None, **kw) -> CooperativeTransportEnv:
    return CooperativeTransportEnv(load_config(config) if not isinstance(config, EnvConfig) else config, **kw)
