
ここまで取り組んできたマルチエージェント強化学習の問題をもう少しひねってみてトライしてみようと思いました。
ロボットを2台置きにして、迷路状の経路や障害物を回避しながら経路を選択して、協調的な行動を行うというものです。

## 問題意義
この問題を解く意義と現実応用を以下に簡潔にまとめます。

### 問題を解く意義

1. **単一ロボットの限界を超える搬送能力**  
   大型・重量物や不安定な荷物は1台では持ち上げ・運搬が困難です。複数台の歩行ロボットが力と知覚を足し合わせることで、従来ロボットでは対応できなかったタスクを実行できるようになります。

2. **通信に依存しない分散協調の獲得**  
   集中制御では現場のノイズや通信遮断に弱いため、各ロボットが局所観測のみから相手の意図を推定し、隊形維持や曲がり角通過を行う分散方策を学ぶことが重要です。これは「集中学習・分散実行（CTDE）」の枠組みで実現され、現場展開の堅牢性を高めます。

3. **未知環境・動的障害物への汎化**  
   事前の地図や軌道計画なしに、視覚センサと接触力だけで障害物を回避しながら搬送を続ける能力を獲得できます。これにより、構造化されていない現実環境への適用が可能になります。

4. **物体の多様性への適応**  
   質量、摩擦係数、形状の異なる荷物に対して、ロボットが自ら物体特性を推定し、保持位置や歩調を調整する適応的な協調戦略を獲得できます。


### 現実世界の応用例

- **物流・倉庫内搬送**  
  複数の搬送ロボットが衝突やデッドロックを回避しつつ協調して荷物を運ぶ制御は、既に倉庫内自動搬送の研究対象となっています。[UTokyo RCAST AI Lab](https://ailab.t.u-tokyo.ac.jp/archives/wp-publications/kawaguchirsj2025)

- **建設現場・工場での資材搬送**  
  四足歩行ロボットを用いた協調搬送は、建設現場や工場自動化、部屋の整理といった長時間・長距離の搬送タスクへの応用が期待されています。[Learning Multi-Agent Loco-Manipulation](https://arxiv.org/html/2411.07104v4)

- **災害救助・搜索活動**  
  瓦礫が散乱し地図が不完全な環境で、複数の歩行ロボットが資材を協力して運搬することは、搜索救助や現場復旧における重要な応用です。[Task-priority Intermediated Hierarchical Distributed Policies](https://doi.org/10.1109/sii59315.2025.10870944)

- **異種ロボット・人とロボットの協調搬送**  
  四足ロボットと人間、あるいは車輪型と歩行型が混在するチームでも、拡散ポリシー等を用いることでデモンストレーションなしに協調搬送を学習できることが示されています。[HA-DiPO](https://physicalainews.jp/papers/2610.33584)

- **未知物体への適応的搬送**  
  形状や物理特性の異なる物体に対して、局所観測のみから物体特徴を推定し、実機ロボットで直接協調搬送を実行できる手法も確立されています。[NAIST 修士論文要旨](http://isw3.naist.jp/IS/MasterThesis/2025/abst2603/2411157.pdf)


## 環境要件

以下に今回制作する環境コードについて示します。

### 1. システム概要

本環境は、2台の歩行ロボットが協力して荷物を搬送し、指定ゴールへ運ぶことを目的としたマルチエージェント強化学習（MARL）用シミュレーション環境です。ロボット間の連携、視覚に基づく経路計画、および協調保持機構が主要な学習要素となります。

### 2. エージェント要件

__2.1 歩行ロボット（2台）__
- **台数**: 2台（エージェントA、エージェントB）
- **運動能力**: 2次元平面上での歩行（前後進、旋回、横歩き等を含むかは実装方針による）
- **視覚センサ**:
  - 周囲環境を認識できるカメラ相当のセンサを装備
  - 出力は画像または処理済み特徴量（例: 深度画像、セマンティックセグメンテーション画像等）
  - 視野角、解像度、有効距離はパラメータとして設定可能とする
- **保持機構**:
  - 荷物に接触し、保持状態に入るアクチュエータを持つ
  - 単独では荷物を持ち上げられず、2台が同時に保持した場合のみ搬送可能
- **相互認識**:
  - 相手ロボットの位置・姿勢・状態（保持中か否か等）を観測または推定できる情報を含む

### 3. 環境要件

__3.1 経路・マップ__
- **構造**:
  - 直線区間、曲がり角、分岐路等を含む経路を生成
  - 経路には**幅**があり、ロボットが並走・縦列走行できる程度の余裕を持たせる
- **障害物**:
  - 経路上または周辺に静的障害物（壁、ブロック等）を配置
  - 障害物はロボットおよび荷物との衝突判定を持つ
- **ゴール**:
  - 荷物を配置すべき目標領域（Goal Zone）を1つ以上設定
  - ゴールは視視覚的に識別可能な特徴（色、形状、マーカー等）を持つ

__3.2 荷物（カーゴ）__
- **形状・サイズ**:
  - 一定の大きさ（例: 長方形ボックス）で、2台のロボットが挟み込み可能な寸法
- **物理特性**:
  - 質量は1台では持ち上げられず、2台の保持力が合わさった場合のみ搬送状態になる
  - **落下条件**: 2台の距離が一定閾値を超えた場合、または保持が解除された場合に落下
  - 落下時は搬送不可となり、再保持を試みる必要がある
- **初期配置**:
  - エピソード開始時に経路上の所定位置にランダムまたは固定配置

### 4. 観測空間（Observation Space）

各エージェントが受け取る観測情報は以下を含む：

| 要素 | 内容 |
|------|------|
| 視覚情報 | カメラ画像（または前処理済み特徴量）。周囲の壁、障害物、相手ロボット、荷物、ゴールを含む |
| 自局情報 | 自ロボットの位置（相対または絶対）、姿勢、速度、保持状態 |
| 他局情報 | 相手ロボットの相対位置・姿勢・保持状態（直接観測 or 通信による共有） |
| 荷物情報 | 荷物の相対位置、保持状態（誰が保持しているか）、落下状態 |
| ゴール情報 | ゴールの相対位置または方向 |

- **部分観測性**: 視界外の情報は含まれない（MARLの部分観測環境として設計）

### 5. 行動空間（Action Space）

各エージェントは離散または連続行動を選択可能：

| 行動カテゴリ | 例 |
|-------------|-----|
| 移動 | 前進、後退、旋回、横歩き（XY平移＋回転） |
| 保持 | 荷物を保持する／解除する |
| 協調制御 | 相手との距離維持モードの選択（必要に応じて） |

- 2台の行動は非同期に決定される（分散制御を想定）

### 6. 報酬設計（Reward Function）

__6.1 基本報酬__
- **時間報酬**: ステップごとに微小な負報酬（早く完了させるインセンティブ）
- **ゴール報酬**: 荷物をゴールに配置できた際に大きな正報酬
- **距離報酬**: 荷物をゴールに近づけた場合に比例報酬（オプション）

__6.2 協調報酬__
- **保持成功報酬**: 2台が同時に荷物を保持できた際に正報酬
- **落下ペナルティ**: 荷物が落下した際に負報酬
- **衝突ペナルティ**: 障害物や相手ロボット、壁との衝突時に負報酬

__6.3 隊形報酬（オプション）__
- 曲がり角や狭い区間において、適切な相対位置関係（例: 左右対称に挟む）を保てた場合に正報酬

### 7. 終了条件（Termination Conditions）

- **成功**: 荷物がゴール領域内に配置された状態で保持が解除された場合
- **失敗（以下いずれか）**:
  - 荷物が経路外に落下し、回復不能となった場合
  - ロボットが転倒または行動不能になった場合
  - 最大ステップ数に到達した場合

### 8. 物理・シミュレーション要件

- **物理エンジン**: 剛体动力学に基づく衝突・接触・摩擦を扱えるエンジン（例: PyBullet, MuJoCo, Isaac Gym等）
- **保持判定**:
  - 2台が荷物の所定保持点に接触し、「保持」行動を実行している場合のみ搬送状態
  - 搬送中、2台の距離が荷物サイズ＋許容誤差を超えると保持解除→落下
- **視覚レンダリング**:
  - 各ロボットのカメラ視点からのRGB画像または深度画像を取得可能
  - リアルタイムレンダリングおよびバッチシミュレーションに対応

### 9. 実装上の拡張性・非機能要件

- **マップ生成**: プロシージャル生成または複数の固定マップをサポート（汎化性能評価用）
- **スケーラビリティ**: 将来的にロボット台数や荷物数を増やせる設計とする
- **ログ機能**: エピソードごとの成功率、平均ゴール時間、落下回数、衝突回数を記録
- **API互換性**: Gymnasium（旧OpenAI Gym）またはPettingZooのマルチエージェントAPIに準拠

### 10. 学習上の想定課題

- **クレジットアサインメント**: どちらのロボットの行動が成功に寄与したかの評価
- **部分観測性**: 視界遮断や通信制限下での推論
- **協調の創発**: 明示的な通信なしで、隊形維持・曲がり角通過・保持タイミングの連携を獲得すること

## システム構想

以下に、ご提示いただいた要件に基づく**実装構想設計**をまとめます。PettingZoo互換のマルチエージェント環境をPyBullet上に構築することを前提とし、モジュール構成から段階的な実装計画までを示します。

### 1. システムアーキテクチャ概要

本環境は **「物理シミュレーション層」「環境制御層」「学習インターフェース層」** の3層構成とします。

![1795916866527](image/problem_definition/1795916866527.png)

### 2. レイヤードアーキテクチャと責務

| 層 | 主要モジュール | 責務 |
|---|---|---|
| **学習インターフェース層** | `CooperativeTransportEnv` | PettingZoo `ParallelEnv` を継承。`reset()`, `step()` を提供。エージェント名（"agent_0", "agent_1"）で観測・報酬・行動を管理。 |
| **環境制御層** | `Map`, `RewardCalculator`, `ObservationBuilder`, `TerminationManager` | マップ生成、報酬の集計、観測の構築、終了判定の管理。設定ファイル（YAML）からパラメータを読み込む。 |
| **物理シミュレーション層** | `PhysicsEngine`, `Robot`, `Cargo`, `GoalZone`, `VisionSensor` | PyBulletのラッパ。剛体の生成・制御・拘束（constraint）管理、カメラ画像取得、接触判定。 |

### 3. 主要クラス設計

__3.1 学習インターフェース層__

```python
class CooperativeTransportEnv(ParallelEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "coop_transport_v0"}
    
    def __init__(self, config: EnvConfig):
        self.physics = PhysicsEngine(config.physics)
        self.map_gen = MapGenerator(config.map)
        self.reward_calc = RewardCalculator(config.rewards)
        self.obs_builder = ObservationBuilder(config.observation)
        self.term_manager = TerminationManager(config.termination)
        self.agents = ["agent_0", "agent_1"]
        
    def reset(self, seed=None, options=None):
        # マップ生成 → 物理世界構築 → 初期観測返却
        pass
        
    def step(self, actions: Dict[str, np.ndarray]):
        # 行動適用 → 物理ステップ → 観測・報酬・終了判定
        pass
```

__3.2 物理シミュレーション層__

```python
class PhysicsEngine:
    def __init__(self, config: PhysicsConfig):
        self.client = p.connect(p.GUI if config.render else p.DIRECT)
        self.robots: Dict[str, Robot] = {}
        self.cargo: Optional[Cargo] = None
        self.goal: Optional[GoalZone] = None
        
    def step_simulation(self):
        p.stepSimulation(self.client)
        
    def get_camera_image(self, agent_id: str) -> np.ndarray:
        # ロボットのカメラ座標からPyBulletのgetCameraImageを実行
        pass

class Robot:
    def __init__(self, robot_id: str, start_pos, start_ori, config: RobotConfig):
        self.body_id: int  # PyBullet body Unique ID
        self.grip_state: bool = False
        self.grip_constraint: Optional[int] = None  # PyBullet constraint ID
        
    def apply_action(self, action: np.ndarray):
        # action: [vx, vy, omega, grip] (連続値または離散)
        pass
        
    def get_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        # 位置・姿勢を返す
        pass

class Cargo:
    def __init__(self, position, config: CargoConfig):
        self.body_id: int
        self.is_held: bool = False
        self.holding_agents: Set[str] = set()
        
    def update_grip_status(self, agents: Dict[str, Robot]):
        # 両者が保持点に近接 & grip=True で拘束作成
        # 距離が閾値を超えたら拘束解除 → 落下
        pass
        
    def check_dropped(self, agents: Dict[str, Robot]) -> bool:
        pass

class GoalZone:
    def __init__(self, position, config: GoalConfig):
        self.body_id: int  # 可視化用の平面または枠
        self.zone_bounds: Tuple  # AABBまたは円形領域
        
    def check_inside(self, cargo_pos) -> bool:
        pass
```

__3.3 環境制御層__

```python
class MapGenerator:
    def generate(self, difficulty: float = 0.0) -> Map:
        # 直線区間、曲がり角、分岐路、障害物をプロシージャル生成
        # difficultyに応じて経路幅、障害物密度、曲率を調整
        pass

class ObservationBuilder:
    def build(self, agent_id: str, physics: PhysicsEngine) -> Dict[str, np.ndarray]:
        # {
        #   "visual": (H, W, C) RGB画像,
        #   "vector": [self_pos, self_vel, partner_rel_pos, cargo_rel_pos, 
        #              cargo_state, goal_rel_pos, grip_state]
        # }
        pass

class RewardCalculator:
    def compute(self, physics: PhysicsEngine, actions, step_count: int) -> Dict[str, float]:
        # 基本報酬 + 協調報酬 + 隊形報酬を集計
        pass

class TerminationManager:
    def check(self, physics: PhysicsEngine, step_count: int) -> Tuple[bool, bool, Dict]:
        # (terminated, truncated, infos) を返す
        pass
```

### 4. データ構造とインターフェース詳細

__4.1 行動空間（Action Space）__

各エージェントは以下の連続または離散行動を出力します。

```python
# 連続行動の場合（推奨）
action_space = spaces.Box(
    low=np.array([-1.0, -1.0, -1.0, 0.0]),   # [vx, vy, omega, grip]
    high=np.array([1.0, 1.0, 1.0, 1.0]),
    dtype=np.float32
)

# 離散行動の場合（簡易版）
action_space = spaces.Discrete(N)  # 前進, 後退, 左旋回, 右旋回, 横歩き, 保持ON/OFF の組み合わせ
```

- `vx, vy`: ローカル座標系での移動速度（2D平面上）
- `omega`: 旋回角速度
- `grip`: 0.0（解除）または1.0（保持試行）。閾値処理でバイナリ化。

__4.2 観測空間（Observation Space）__

```python
observation_space = spaces.Dict({
    "visual": spaces.Box(low=0, high=255, shape=(64, 64, 3), dtype=np.uint8),
    "vector": spaces.Box(low=-np.inf, high=np.inf, shape=(20,), dtype=np.float32)
})
```

**vector観測の内容（例）**:
| 次元 | 内容 |
|---|---|
| 0-2 | 自ロボットの位置（絶対 or 正規化） |
| 3-5 | 自ロボットの姿勢（クォータニオンまたは yaw） |
| 6-8 | 自ロボットの速度 |
| 9-11 | 相手ロボットの相対位置 |
| 12-14 | 荷物の相対位置 |
| 15 | 荷物の保持状態（0: 自由, 1: 搬送中） |
| 16-18 | ゴールの相対位置 |
| 19 | 自ロボットのグリップ状態（0/1） |

__4.3 報酬関数のパラメータ化__

YAML等で重みを調整可能にし、実験の再現性を担保します。

```yaml
rewards:
  time_penalty: -0.01
  goal_reward: 100.0
  distance_reward_scale: 1.0
  grip_success_reward: 5.0
  drop_penalty: -10.0
  collision_penalty: -5.0
  formation_reward:
    enabled: true
    corner_bonus: 2.0  # 曲がり角での適切な隊形
```

### 5. 物理シミュレーションの核心ロジック

__5.1 保持・搬送・落下のメカニズム__

1. **保持判定**:
   - 各ロボットと荷物の保持点（左右に1つずつ）の距離を計算
   - 距離 < `grip_threshold` かつ `grip_action == 1` の場合、PyBulletの `createConstraint` でロボットと荷物を固定
   - 2台ともconstraintが成立した時点で `cargo.is_held = True`

2. **搬送中の拘束**:
   - 搬送中、2台のロボット間距離を監視
   - 距離 > `cargo_size + tolerance` であれば両方のconstraintを削除 → 荷物は自由剛体となり落下
   - または、どちらかが `grip_action == 0` にした場合も解除

3. **落下判定**:
   - 荷物のZ座標が所定値以下になった場合、または保持解除後に一定時間経過しても再保持されない場合に「回復不能」とみなす

__5.2 視覚センサの実装__

```python
class VisionSensor:
    def __init__(self, robot: Robot, config: SensorConfig):
        self.fov = config.fov
        self.aspect = config.aspect
        self.near = config.near
        self.far = config.far
        self.image_size = (config.height, config.width)
        
    def get_observation(self) -> np.ndarray:
        robot_pos, robot_orn = self.robot.get_pose()
        # ロボットの正面方向にカメラを配置
        camera_pos = robot_pos + offset
        view_matrix = p.computeViewMatrix(camera_pos, target_pos, up_axis)
        proj_matrix = p.computeProjectionMatrixFOV(self.fov, self.aspect, self.near, self.far)
        img = p.getCameraImage(..., renderer=p.ER_BULLET_HARDWARE_OPENGL)
        return self._process(img)
```

- **出力**: RGB画像（uint8）または深度画像（float32）
- **レンダリングモード**: 学習時は `ER_TINY_RENDERER` または `ER_BULLET_HARDWARE_OPENGL`（GUI時）を選択可能とする

### 6. マップ生成の設計

__6.1 経路セルベース生成__

経路を「直線セル」「曲がり角セル」「分岐セル」のモジュールとして定義し、グラフ構造で接続します。

```python
class Map:
    def __init__(self):
        self.path_segments: List[PathSegment] = []  # 経路セグメント
        self.obstacles: List[Obstacle] = []         # 追加障害物
        self.walls: List[Wall] = []                   # 経路の境界壁
        
class PathSegment(ABC):
    @property
    def bounds(self) -> Tuple[float, float, float, float]:  # xmin, xmax, ymin, ymax
        pass
        
class StraightSegment(PathSegment): ...
class CornerSegment(PathSegment): ...  # 90度曲がり角等
```

- **経路幅**: セルごとにパラメータ化（例: 1.5m〜3.0m）
- **障害物配置**: セル内のランダム位置に静的ボックスを配置。経路の通行可能性は保証（通路を塞がない配置ルール）

__6.2 難易度カリキュラム__

```python
class Curriculum:
    def update(self, success_rate: float):
        if success_rate > 0.8:
            self.difficulty += 0.1  # 経路幅を狭く、障害物を増やす
```

### 7. 学習基盤との接続

__7.1 PettingZoo Parallel API の実装ポイント__

```python
@property
def observation_spaces(self):
    return {agent_id: self.observation_space for agent_id in self.agents}

@property
def action_spaces(self):
    return {agent_id: self.action_space for agent_id in self.agents}

def step(self, actions):
    # actions: {"agent_0": ndarray, "agent_1": ndarray}
    self.physics.apply_actions(actions)
    self.physics.step_simulation()
    
    observations = {a: self.obs_builder.build(a, self.physics) for a in self.agents}
    rewards = {a: self.reward_calc.compute_agent(a, self.physics) for a in self.agents}
    terminations = {a: self.term_manager.check_agent(a) for a in self.agents}
    truncations = {a: self.term_manager.check_timeout() for a in self.agents}
    infos = {a: {} for a in self.agents}
    
    return observations, rewards, terminations, truncations, infos
```

__7.2 推奨学習アルゴリズム構成__

- **CTDE（Centralized Training with Decentralized Execution）**:
  - 学習時は両エージェントの観測・状態を用いた集中Criticを使用
  - 実行時は各エージェントが局所観測のみで行動（通信不要）
- **候補アルゴリズム**: MAPPO, QMIX, IPPO（ベースライン）

### 8. 実装ロードマップ（フェーズ分け）

__Phase 1: 基盤構築（Week 1-2）__
- PyBullet環境のセットアップ
- `CooperativeTransportEnv` の骨格実装（PettingZoo API準拠）
- 2D移動ロボット（円柱または箱型）の実装
- シンプルな直線経路での動作確認

__Phase 2: 荷物・保持機構（Week 3）__
- `Cargo` クラス実装
- `createConstraint` による保持・落下メカニズム
- 報酬計算（基本報酬 + 保持成功/落下ペナルティ）

__Phase 3: 視覚センサ・マップ拡張（Week 4）__
- `VisionSensor` 実装（PyBulletカメラ）
- `MapGenerator` 実装（曲がり角、障害物）
- 視覚観測を含む `ObservationBuilder` の完成

__Phase 4: 隊形報酬・カリキュラム学習（Week 5）__
- 曲がり角での隊形報酬実装
- 難易度カリキュラムの導入
- ログ機能・評価メトリクス（成功率、ゴール時間、落下回数）

__Phase 5: 学習実験・チューニング（Week 6-8）__
- RLlibまたはCleanRLとの統合
- CTDE実装（集中Critic）
- ハイパーパラメータ調整と性能評価

## 総括

ということでマルチエージェントの協調動作の問題設定を行いました。
次回から環境コードの作成から進めていきます。

