# Reinforcement Learning Study

A hands-on study repository for **Reinforcement Learning (RL)** and **Multi-Agent Reinforcement Learning (MARL)**.

This repository contains step-by-step algorithm implementations, experiment results, theory notes, and applications to robotics, operations research, imitation learning, and game AI. The goal is to learn RL by implementing it and to keep the experiments reproducible.

![Reinforcement Learning Study](image/README/main_title.png)

## Contents

- [Repository map](#repository-map)
- [Newly documented here](#newly-documented-here)
- [Quick start](#quick-start)
- [How to study this repository](#how-to-study-this-repository)
- [basic: step-by-step implementations](#basic-step-by-step-implementations)
- [Experiment highlights](#experiment-highlights)
- [Multi-agent RL](#multi-agent-rl)
- [Operations research](#operations-research)
- [Imitation learning and inverse RL](#imitation-learning-and-inverse-rl)
- [Physical AI and robot learning](#physical-ai-and-robot-learning)
- [Game AI and physical engine](#game-ai-and-physical-engine)
- [Theory notes](#theory-notes)
- [Fundamental knowledge](#fundamental-knowledge)
- [My work](#my-work)
- [Cite and references](#cite-and-references)

## Repository map

| Directory | What it contains | Start here |
| :--- | :--- | :--- |
| [`basic/`](basic/) | The core curriculum: value/policy iteration, TD learning, SARSA/Q-learning, policy gradient, actor-critic, DQN variants, maze solving, and entropy regularization. | [`basic/11_maze/readme.md`](basic/11_maze/readme.md) |
| [`docs/`](docs/) | Theory notes published as a GitHub Pages site, plus blog articles and paper summaries. | [`docs/index.md`](docs/index.md) |
| [`miulti-agent/`](miulti-agent/) | MARL experiments: cooperative search, warehouse delivery, switch task, PettingZoo games (boxing, wizard war, pursuit), MCTS, and collaborative transportation. | [`miulti-agent/readme.md`](miulti-agent/readme.md) |
| [`physical_ai/`](physical_ai/) | OpenAI Gym / Gymnasium continuous-control experiments: ball catcher, pendulum, lunar lander, BipedalWalkerHardcore, and CarRacing. | [`physical_ai/README.md`](physical_ai/README.md) |
| [`physical_engine/`](physical_engine/) | Game AI and low-level implementations: C++ Go and chess AI with ONNX inference, C++ RL from scratch, OpenSpiel environments, multi-action control, and an RL library. | [`physical_engine/chess/doc/0_tech_introduction.md`](physical_engine/chess/doc/0_tech_introduction.md) |
| [`or-problems/`](or-problems/) | RL for operations research: traveling salesman problem (TSP), job-shop scheduling (JSSP), and SDN traffic engineering (ScaleDeep). | [`or-problems/readme.md`](or-problems/readme.md) |
| [`imitation learning/`](imitation%20learning/) | Behavior cloning, inverse reinforcement learning (IRL), GAIL, and an Invader example. | [`imitation learning/1-easy/doc/explanation.md`](imitation%20learning/1-easy/doc/explanation.md) |
| [`irl/`](irl/) | Dyna-Q implementation and notes on the original IRL paper. | [`irl/dyna-q/doc/explanation.md`](irl/dyna-q/doc/explanation.md) |
| [`robo-study/`](robo-study/) | Robot-learning sandbox: GridWorld, PyBullet humanoid simulation, Webots robot control, and walking experiments. | [`robo-study/robot_cont1/README.md`](robo-study/robot_cont1/README.md) |
| [`errors/`](errors/) | Troubleshooting notes for common RL environment and library errors. | [`errors/rl-module.md`](errors/rl-module.md) |
| [`ple-cited/`](ple-cited/) | A cited fork of PyGame-Learning-Environment, used by some experiments in this repository. | [`ple-cited/README.md`](ple-cited/README.md) |

> **Note:** The multi-agent directory is spelled `miulti-agent` in this repository. All links above use the actual path.

## Newly documented here

These areas were not described in the previous README and are now documented here:

- [`basic/11_maze`](basic/11_maze): maze solving with DQN, PPO, and universal-transformer variants.
- [`basic/12_entropy`](basic/12_entropy): an experiment on how entropy regularization affects exploration and network weights.
- [`miulti-agent/collaborative_transportation`](miulti-agent/collaborative_transportation): two quadruped robots cooperating to carry cargo through a maze.
- [`miulti-agent/src/mcts`](miulti-agent/src/mcts): Monte Carlo Tree Search implementation and notes.
- [`miulti-agent/doc/marl_A2PO.md`](miulti-agent/doc/marl_A2PO.md): A2PO theory note for MARL.
- [`or-problems/3_nw_or`](or-problems/3_nw_or): a ScaleDeep-style network traffic-engineering experiment.
- [`physical_engine/chess`](physical_engine/chess): C++ Go AI with ONNX inference and a C++ chess game.

## Quick start

```bash
git clone https://github.com/Shinichi0713/Reinforce-Learning-Study.git
cd Reinforce-Learning-Study

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirement.txt
```

The root [`requirement.txt`](requirement.txt) contains only the common minimum (`gym` and `matplotlib`). Each experiment has its own dependencies. Depending on the directory, you may also need:

- `torch`
- `gymnasium`
- `stable-baselines3`
- `pettingzoo`
- `pygame`
- `numpy` / `scipy` / `networkx`

Check the `doc/`, `README.md`, or `requirements.txt` inside each project before running it.

## How to study this repository

| Step | Directory | What to learn |
| :---: | :--- | :--- |
| 1 | [`basic/1-value-function`](basic/1-value-function) to [`basic/6-sarsa-q-learn`](basic/6-sarsa-q-learn) | MDP basics, value functions, dynamic programming, TD error, SARSA, and Q-learning. |
| 2 | [`basic/7-policy-base-method`](basic/7-policy-base-method) to [`basic/9-td-lambda`](basic/9-td-lambda) | Policy gradient, actor-critic, and TD(lambda). |
| 3 | [`basic/10-cartpole-cnn`](basic/10-cartpole-cnn) to [`basic/12_entropy`](basic/12_entropy) | DQN on images, maze solving, and entropy regularization. |
| 4 | [`docs/`](docs/) | Theory and paper notes behind the implementations. |
| 5 | [`physical_ai/`](physical_ai/) | Apply the algorithms to Gym continuous-control tasks. |
| 6 | [`miulti-agent/`](miulti-agent/) | Extend single-agent RL to MARL. |
| 7 | [`or-problems/`](or-problems/), [`imitation learning/`](imitation%20learning/), [`irl/`](irl/) | Apply RL to optimization, demonstrations, and reward inference. |

## basic: step-by-step implementations

| No. | Directory | Topic |
| :---: | :--- | :--- |
| 1 | [`1-value-function`](basic/1-value-function) | Introduction to value functions. |
| 2 | [`2-q-function`](basic/2-q-function) | Action-value (Q) functions. |
| 3 | [`3-pi_iteration`](basic/3-pi_iteration) | Policy iteration. |
| 4 | [`4-val-iteration`](basic/4-val-iteration) | Value iteration. |
| 5 | [`5-td-error`](basic/5-td-error) | Temporal-difference (TD) error. |
| 6 | [`6-sarsa-q-learn`](basic/6-sarsa-q-learn) | SARSA and Q-learning. |
| 7 | [`7-policy-base-method`](basic/7-policy-base-method) | Policy-gradient methods, including REINFORCE. |
| 8 | [`8-optimize-layout`](basic/8-optimize-layout) | Layout optimization with RL. |
| 9 | [`9-td-lambda`](basic/9-td-lambda) | TD(lambda) and eligibility traces. |
| 10 | [`10-cartpole-cnn`](basic/10-cartpole-cnn) | CNN-based DQN on CartPole; see also [accuracy notes](basic/10-cartpole-cnn/doc/improve-accuracy.md). |
| 11 | [`11_maze`](basic/11_maze) | Maze solving with DQN, PPO, and transformer-based improvements. |
| 12 | [`12_entropy`](basic/12_entropy) | How entropy regularization changes exploration and network weights. |

Additional single-agent examples:

| Directory | Topic |
| :--- | :--- |
| [`actor-critic`](basic/actor-critic) | Actor-critic implementation and a comparison of MAT vs MAPPO. |
| [`pole-problem`](basic/pole-problem) | Pole balancing with Q-learning, DQN, and DDQN. |
| [`reinforce-implementation`](basic/reinforce-implementation) | A small REINFORCE implementation in C++. |
| [`simple_pygame`](basic/simple_pygame) | A minimal Pygame environment for RL. |

## Experiment highlights

### Grid World with Dyna-Q

Using Dyna-Q, the agent learns a model of the environment and updates its policy from both real and simulated experience. The graph below shows the transition of reward versus episode.

![Dyna-Q reward transition](image/README/1762658300029.png)

Code: [`irl/dyna-q`](irl/dyna-q)

### Ball catcher

Behavior of a Q-learning agent in the ball-catching environment.

<img src="image/ball-catch-q-agent.gif" alt="ball catcher with Q-learning" width="300px" height="auto">

Code: [`physical_ai/open_gym/ball_catcher`](physical_ai/open_gym/ball_catcher)

### Pole cart

The pole-balancing task solved with DQN.

<img src="image/pole-cart.gif" alt="pole cart with DQN" width="300px" height="auto">

Code: [`basic/pole-problem`](basic/pole-problem)

### Pendulum

Behavior of a Soft Actor-Critic (SAC) agent on the pendulum task.

<img src="image/pendulum.gif" alt="pendulum with SAC" width="300px" height="auto">

Code: [`physical_ai/open_gym/pendulum`](physical_ai/open_gym/pendulum)

### Lunar landing

Behavior of SAC on LunarLanderContinuous. DDPG does not work well on this task.

<img src="image/luna-landing.gif" alt="lunar lander with SAC" width="300px" height="auto">

Code: [`physical_ai/lunar-lander-continuous-v2`](physical_ai/lunar-lander-continuous-v2)

### Robo-walking

Walking behavior learned with actor-critic.

<img src="image/robo-walking.gif" alt="robot walking with actor-critic" width="300px" height="auto">

Code: [`robo-study/walk-learning`](robo-study/walk-learning)

### BipedalWalkerHardcore

With SAC, the agent gradually learns to walk. The first agent uses a plain feed-forward neural network (FNN); training does not progress well.

<img src="image/bipedal_walker_v1.gif" alt="BipedalWalkerHardcore with FNN SAC" width="300px" height="auto">

The next agent uses a transformer-based architecture. The model is not large, but training progresses as expected. This experiment shows that architecture choice matters in RL. The agent still does not use both legs, which is likely due to insufficient exploration.

<img src="image/bipedalwalkerhardcore.gif" alt="BipedalWalkerHardcore with transformer SAC" width="300px" height="auto">

<img src="image/bipewalker_another.gif" alt="BipedalWalkerHardcore additional result" width="300px" height="auto">

Code: [`physical_ai/open_gym/bipedalwalkerhardcore`](physical_ai/open_gym/bipedalwalkerhardcore)

### TSP

Behavior of a PointerNet-based solver. The result is still experimental.

<img src="image/TSP.png" alt="TSP with PointerNet" width="300px" height="auto">

Comparison of three methods:

<img src="image/TSP-2.png" alt="TSP comparison" width="300px" height="auto">

Code: [`or-problems/1-prob1`](or-problems/1-prob1)

### JSSP

Actor-critic with a transformer network. The agent learns to shorten the total job completion time.

<img src="image/JSSP-1.png" alt="JSSP result 1" width="300px" height="auto">

<img src="image/JSSP-2.png" alt="JSSP result 2" width="300px" height="auto">

<img src="image/JSSP-3.png" alt="JSSP result 3" width="300px" height="auto">

Code: [`or-problems/2-or-prob2`](or-problems/2-or-prob2)

### Imitation learning: behavior cloning

When imitation learning is used, reward improves. The three graphs show results with different amounts of demonstration data.

<img src="image/reward_history_imitation_0.png" alt="behavior cloning with 0 demonstrations" width="300px" height="auto">

<img src="image/reward_history_imitation_50.png" alt="behavior cloning with 50 demonstrations" width="300px" height="auto">

<img src="image/reward_history_imitation_300.png" alt="behavior cloning with 300 demonstrations" width="300px" height="auto">

Code: [`imitation learning/1-easy`](imitation%20learning/1-easy) and [`imitation learning/2-pole-cart`](imitation%20learning/2-pole-cart)

### IRL-GAIL

Using `stable_baselines3` and `imitation`, the agent is trained with GAIL. The rewards are:

| Trial | Reward |
| :---: | :---: |
| 1st | 289.0 |
| 2nd | 295.0 |
| 3rd | 278.0 |

Code: [`imitation learning/4-gail`](imitation%20learning/4-gail)

### Arranging boxes

With DDQN, the agent can arrange boxes within a restricted space.

![Box arrangement with DDQN](image/arranging-boxes.png)

Code: [`basic/8-optimize-layout`](basic/8-optimize-layout)

### Reward design: why sparse delayed rewards are hard

**Key idea:** In RL, tasks where rewards only come after many actions are much harder to learn than tasks where rewards arrive quickly. Delayed rewards weaken the learning signal and make it hard to know which actions were actually good.

#### 1. Intuitive reasons

- **Credit assignment problem:** When a sequence of actions leads to a reward only at the end, it is unclear which specific actions contributed most to success. The agent struggles to assign credit correctly to earlier actions.
- **Exploration becomes inefficient:** If rewards are rare and delayed, the agent may never stumble upon the right sequence of actions by random exploration.
- **Weak learning signal:** Temporal-difference (TD) errors and policy gradients become small when rewards are sparse and delayed, slowing down learning.

#### 2. Mathematical explanation (MDP perspective)

In an MDP, the discounted return is

$$
G_t = \sum_{k=0}^\infty \gamma^k R_{t+k+1}.
$$

If a large reward $R_T$ only appears after many steps $T$, then

$$
G_0 \approx \gamma^{T-1} R_T.
$$

With discount factor $\gamma < 1$, $\gamma^{T-1}$ decays quickly as $T$ grows:

- Large $T$ -> small $G_0$ -> weak value-function signal.
- The TD error $\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$ becomes dominated by value differences rather than rewards, reducing the influence of actual reward feedback.

#### 3. Policy-gradient perspective

Policy-gradient updates scale roughly with $G_t$:

$$
\nabla_\theta J(\theta) \propto \mathbb{E}_\pi[G_t \nabla_\theta \log \pi_\theta(A_t \mid S_t)].
$$

If $G_t$ is small due to delayed rewards, gradients are small and learning is slow. Variance also increases, making learning unstable.

#### 4. Experimental result

Two reward designs were compared in a robot delivery task:

- **Case 1:** Reward only when grasping an object and when delivering it to the goal.
- **Case 2:** Additional shaping rewards when the robot adjusts its output toward the object or the goal.

Result: Case 2 with shaping rewards learned successfully; the robot learned to grasp objects and move them to the goal. Case 1 with only sparse terminal rewards failed to even learn grasping reliably.

## Multi-agent RL

The repository contains several MARL experiments. The main index is [`miulti-agent/readme.md`](miulti-agent/readme.md).

### MARL exercise list

| Problem | Theme | Status |
| :--- | :--- | :--- |
| [`exe-1`](miulti-agent/src/exe-1) | Rock-Paper-Scissors as a single-step zero-sum game. | Complete |
| [`exe-2`](miulti-agent/src/exe-2) | Two agents moving in an environment. | Complete |
| [`exe-3`](miulti-agent/src/exe-3) | Random quest / cooperative search. | Complete |
| [`exe-4`](miulti-agent/src/exe-4) | Two-drone delivery. | In progress |
| [`exe-5`](miulti-agent/src/exe-5) | Two agents moving to a shared goal. | Complete |
| [`exe-6`](miulti-agent/src/exe-6) | Two agents moving to each other's goal (switch task). | Complete |
| [`exe-7`](miulti-agent/src/exe-7) | Two robots working cooperatively (QMIX). | In progress |

### MARL example: Rock-Paper-Scissors

DQN training with two Rock-Paper-Scissors agents as a minimal multi-agent example. Two aspects are visualized:

- The trend of Agent 1's average reward (learning stability).
- The trend of Agent 1's final Q-values (learned action strategy).

<img src="image/README/1763209192634.png" alt="Rock-Paper-Scissors MARL result" width="500px" height="auto">

### MARL warehouse

The warehouse problem asks two agents to deliver items to designated locations within a warehouse.

The first approach used QMIX, but either both agents failed to move or only one of them operated. The main cause was a lack of exploration. After switching to HSAC (Heterogeneous Soft Actor-Critic), the agents began to cooperate and function properly.

With QMIX, the agents do not work well:

<img src="image/README/marl_agent_motion.gif" alt="warehouse with QMIX" width="500px" height="auto">

With HSAC, the multi-agent system starts to operate in coordination:

<img src="miulti-agent/src/exe-4/doc/image/3_mappo_improvement/uav_delivery_mappo_v2.gif" alt="warehouse with HSAC" width="500px" height="auto">

### MARL adventure: cooperative search

This is a cooperative MARL example focused on **information sharing** and **continuous coordination**. The core challenge is to cover an unknown area efficiently by pooling decentralized knowledge.

| Item | Details |
| :--- | :--- |
| **Environment** | An unknown grid map representing a disaster site where critical targets are hidden. |
| **Observation** | Each drone has a very narrow sensor range (e.g., only adjacent cells), leading to significant local partial observability. |
| **Agents** | Multiple search drones (or mobile sensor robots). |
| **Actions** | Movement (up, down, left, right, stay). |
| **Goal** | Maximize map-coverage efficiency by minimizing the time required to fully explore the map. |

Learning objectives:

1. **Information sharing and distributed knowledge**
   - Without sharing information about previously explored areas, agents perform redundant searches.
   - Agents must learn to integrate local observations into a common global knowledge map and use it to prioritize unexplored locations.
2. **Optimal coverage and spatial load balancing**
   - This task emphasizes positive cooperation ("dividing up the unexplored area") rather than negative cooperation ("avoiding collisions").
   - The drone swarm must learn a spatial load-balancing strategy: keeping an appropriate distance from each other while segmenting the search area.

<img src="image/README/marl_agent_adventure.gif" alt="cooperative search" width="500px" height="auto">

<img src="miulti-agent/src/exe-3/doc/image/2_with_a2po/rollout (1).gif" alt="cooperative search with A2PO" width="500px" height="auto">

### Collaborative transportation

A newer MARL theme: two quadruped robots cooperate to carry cargo through maze-like paths while avoiding obstacles. The environment is partially observable, and the agents must learn formation keeping, grasping, and path following without centralized control at execution time.

The design covers:

- Cooperative grasping and transport by two robots.
- Partial observability with egocentric ray scans and limited communication range.
- Geodesic (path) distance instead of Euclidean distance for progress evaluation.
- Potential-based reward shaping to avoid reward hacking such as shuttling, grip spamming, and idling.
- Team rewards for task outcomes and individual rewards for local behavior.
- MAPPO with parameter sharing and CTDE, plus curriculum learning.

Documents:

- [Problem definition](miulti-agent/collaborative_transportation/doc/problem_definition.md)
- [Environment design](miulti-agent/collaborative_transportation/doc/1_environment.md)
- [First RL trial](miulti-agent/collaborative_transportation/doc/2_make_rl_trial_v1.md)
- [Related work: multi-quadruped cooperative object transport](miulti-agent/collaborative_transportation/doc/multi_quadruped_cooperative_object_transport.md)

### PettingZoo: Atari boxing

Here is a concise summary of why the agent approaches the opponent but fails to punch, along with potential fixes.

**Probable causes**

- **Reward traps (local optima):** The proximity reward is too easy to earn. The agent learns that staying near the opponent is a safe way to maximize reward without the risk of missing a punch or being counter-attacked.
- **Sparse scoring reward:** Actual hits that result in game points are rare. The agent has not yet linked the punch action with the score reward, favoring the consistent proximity reward.
- **Excessive action penalty:** If the penalty for missing or punching at a distance is too high, the agent learns to avoid punching.
- **Spatial perception limits:** The CNN may not capture the tiny pixel changes needed to understand the exact range required for a successful hit.

**Recommended fixes**

- **Zero out proximity rewards at close range:** Once the agent is within striking distance, stop giving rewards for closeness. This forces the agent to punch to get further points.
- **Boost punch action bias:** Increase the reward for the punch action when within `CLOSE_THRESHOLD`, regardless of whether it scores.
- **Increase entropy (`ent_coef`):** Raise the entropy coefficient during training to encourage exploration.
- **Stricter proximity threshold:** Lower the distance required to trigger closeness.

<img src="miulti-agent/petting_zoo/src/2_boxing/doc/image/4_train_result/output.gif" alt="Atari boxing" width="500px" style="display: block; margin: 0 auto;">

Code: [`miulti-agent/petting_zoo/src/2_boxing`](miulti-agent/petting_zoo/src/2_boxing)

### PettingZoo: Wizard War

Wizard War is a simple multi-agent game where wizards move around and shoot magic bullets at each other. The goal is to defeat enemy wizards while avoiding being hit.

In early training, agents learned unnatural behaviors:

- They rushed into enemies to kill them even if it meant dying, because the reward for killing an enemy was much larger than the penalty for dying.
- They often shot allies instead of enemies, because friendly kills gave the same reward as enemy kills.

To fix this, the reward design was improved:

- Added a large death penalty (`-50`) and a small survival reward (`+0.1`) to encourage staying alive.
- Added a large penalty (`-50`) for suspected friendly fire.

After retraining, the agent approaches enemies safely while firing bullets, avoiding reckless charges and unnecessary friendly fire.

<img src="miulti-agent/petting_zoo/src/3_wizard_war/doc/image/6_improve/episode_20260529_235615.gif" alt="Wizard War" width="500px" style="display: block; margin: 0 auto;">

Code: [`miulti-agent/petting_zoo/src/3_wizard_war`](miulti-agent/petting_zoo/src/3_wizard_war)

### PettingZoo: Pursuit

Pursuit is a game where pursuers and an evader are separated, and the pursuers cooperate to chase the evader. A single player cannot solve the task alone, and the pursuers do not receive a reward unless they surround the evader. The pursuers are implemented with MAPPO.

Initially, the agents used standard CNN-based observation processing, but even with MAPPO they could not achieve team coordination. The issues were a lack of global and relational information from the observed images, and insufficient accuracy in the positional information captured by the CNN. The agents were changed to Transformers, and the reward structure was modified to reward gathering and cooperation.

Repository: [`miulti-agent/petting_zoo/src/4_pursuit`](miulti-agent/petting_zoo/src/4_pursuit)

<img src="miulti-agent/petting_zoo/src/4_pursuit/doc/image/17_team_action_v4/pursuit_mat_fixed.gif" alt="Pursuit with MAPPO and Transformers" width="500px" style="display: block; margin: 0 auto;">

### MCTS

The repository also contains a Monte Carlo Tree Search (MCTS) implementation and explanation. MCTS combines tree search with Monte Carlo simulation and is widely used in game AI such as AlphaGo, AlphaZero, and MuZero.

Code and notes: [`miulti-agent/src/mcts/src`](miulti-agent/src/mcts/src)

### MARL theory: A2PO

A note on A2PO (Agent-by-Agent Policy Optimization) is available in [`miulti-agent/doc/marl_A2PO.md`](miulti-agent/doc/marl_A2PO.md). It covers the motivation, PreOPC, monotonic improvement, and update-order selection.

## Operations research

RL is also applied to combinatorial optimization and network control.

| Problem | Approach | Directory |
| :--- | :--- | :--- |
| Traveling salesman problem (TSP) | PointerNet / attention-based RL | [`or-problems/1-prob1`](or-problems/1-prob1) |
| Job-shop scheduling problem (JSSP) | Actor-critic with a transformer | [`or-problems/2-or-prob2`](or-problems/2-or-prob2) |
| SDN traffic engineering | ScaleDeep-style DRL for critical-node selection | [`or-problems/3_nw_or`](or-problems/3_nw_or) |

The network experiment compares ECMP, Random-k, Top-k, DRL (PPO), and a full-node LP optimum on an Abilene topology. It evaluates how much partial control by critical nodes reduces maximum link utilization (MLU). See [`experiment.md`](or-problems/3_nw_or/experiment.md).

The directory index also contains a general introduction to optimization problems solvable with RL: [`or-problems/readme.md`](or-problems/readme.md).

## Imitation learning and inverse RL

| Directory | Topic |
| :--- | :--- |
| [`imitation learning/1-easy`](imitation%20learning/1-easy) | A simple behavior-cloning example. |
| [`imitation learning/2-pole-cart`](imitation%20learning/2-pole-cart) | Behavior cloning on the pole-cart task. |
| [`imitation learning/3-inverse-reinforcement`](imitation%20learning/3-inverse-reinforcement) | Inverse reinforcement learning, including MaxEnt IRL. |
| [`imitation learning/4-gail`](imitation%20learning/4-gail) | GAIL with `stable_baselines3` and `imitation`. |
| [`imitation learning/5-invader`](imitation%20learning/5-invader) | An Invader example. |
| [`irl/dyna-q`](irl/dyna-q) | Dyna-Q, which learns a model and uses simulated experience. |
| [`irl/paper`](irl/paper) | Notes on the original IRL paper and the degeneracy problem. |

## Physical AI and robot learning

### Physical AI

[`physical_ai/README.md`](physical_ai/README.md) summarizes the concept of Physical AI: AI with a physical body that perceives, decides, and acts in the real world. It also explains how learning paradigms change when the target moves from digital data to multimodal physical data.

### Gym environments

| Environment | Algorithm | Directory |
| :--- | :--- | :--- |
| Ball catcher | Q-learning | [`physical_ai/open_gym/ball_catcher`](physical_ai/open_gym/ball_catcher) |
| Pendulum | SAC / DQN / DDQN | [`physical_ai/open_gym/pendulum`](physical_ai/open_gym/pendulum) |
| LunarLanderContinuous-v2 | SAC | [`physical_ai/lunar-lander-continuous-v2`](physical_ai/lunar-lander-continuous-v2) |
| BipedalWalkerHardcore | SAC with FNN / LSTM / Transformer | [`physical_ai/open_gym/bipedalwalkerhardcore`](physical_ai/open_gym/bipedalwalkerhardcore) |
| CarRacing | SAC / vision-based agent | [`physical_ai/open_gym/car-tracing`](physical_ai/open_gym/car-tracing) |

The BipedalWalkerHardcore code also includes a presentation and a set of result plots and videos under [`src/sac-bipedal-walker`](physical_ai/open_gym/bipedalwalkerhardcore/src/sac-bipedal-walker).

### Robot learning

- [`robo-study/GridWorld`](robo-study/GridWorld): grid-world experiments.
- [`robo-study/humanoid`](robo-study/humanoid): PyBullet humanoid simulation.
- [`robo-study/robot_cont1`](robo-study/robot_cont1): Webots robot control example.
- [`robo-study/walk-learning`](robo-study/walk-learning): walking experiments and trained agents.

## Game AI and physical engine

| Directory | What it contains |
| :--- | :--- |
| [`physical_engine/chess`](physical_engine/chess) | C++ Go/chess game AI. Training is done in Python, exported to ONNX, and executed in C++. See the [technical introduction](physical_engine/chess/doc/0_tech_introduction.md). |
| [`physical_engine/open_spiel`](physical_engine/open_spiel) | OpenSpiel-based Go and tic-tac-toe environments. |
| [`physical_engine/cp_project`](physical_engine/cp_project) | Building a neural network and RL components from scratch in C++. |
| [`physical_engine/multi_action`](physical_engine/multi_action) | Multi-step / multi-action control experiments. |
| [`physical_engine/child_world`](physical_engine/child_world) | C++ DQN and actor-critic implementations with a simulation world. |
| [`physical_engine/rl_lib`](physical_engine/rl_lib) | An RL library and environment structure notes. |

The C++ examples are useful when you want to see the numerical details behind RL instead of relying on a high-level framework.

## Theory notes

The `docs/` directory is the theory side of the repository. It is also published as a documentation site:

- [Documentation site](https://shinichi0713.github.io/Reinforce-Learning-Study/)

Main sections:

- [`docs/index.md`](docs/index.md): overview and project index.
- [`docs/1_intoro.md`](docs/1_intoro.md): introduction to RL.
- [`docs/2_td-learn.md`](docs/2_td-learn.md) and [`docs/9-td-error.md`](docs/9-td-error.md): TD learning.
- [`docs/4_actor-critic.md`](docs/4_actor-critic.md): actor-critic.
- [`docs/5_deep-Q-Learning.md`](docs/5_deep-Q-Learning.md) and [`docs/6_double_network.md`](docs/6_double_network.md): DQN and double networks.
- [`docs/7-physical-simulation.md`](docs/7-physical-simulation.md): physical simulation.
- [`docs/8-imitative-learning.md`](docs/8-imitative-learning.md): imitation learning.
- [`docs/theory-belloman/README.md`](docs/theory-belloman/README.md): Bellman equations and policy-gradient notes.
- [`docs/blog`](docs/blog): blog-style articles on QMIX, MADDPG, COMA, warehouse tasks, GRPO, Agentic RL, and more.
- [`docs/paper`](docs/paper): paper summaries and reading notes.

The site also has a [`roadmap.md`](docs/roadmap.md) for planned topics.

## Fundamental knowledge

### Roles of memory in deep reinforcement learning

Memory, often called a **replay buffer** or **experience replay**, is essential in DRL for three main reasons: stabilizing training and improving efficiency.

#### 1. Breaking data correlation (i.i.d. assumption)

Neural networks are optimized under the assumption that training data is independent and identically distributed (i.i.d.).

- **The problem:** In RL, an agent acts sequentially, so the current state is highly correlated with the previous state. Training directly on this sequential data causes the network to overfit to specific temporal patterns, leading to unstable training or divergence.
- **The role of memory:** By storing past experiences in memory and sampling randomly, we break the temporal correlations, satisfying the i.i.d. assumption and stabilizing learning.

#### 2. Reuse of valuable experiences (sample efficiency)

In RL, obtaining a reward often requires many steps, making experiences with significant rewards extremely valuable.

- **The problem:** If data is discarded immediately after a single action, the agent would need an enormous amount of trial and error to replicate the same success.
- **The role of memory:** Storing rare successes or critical failures allows the agent to learn from them repeatedly, becoming proficient with fewer interactions.

#### 3. Enabling off-policy learning

Algorithms such as DQN use off-policy learning, which allows the agent to learn from data generated by a different version of its policy (its past self or other agents).

- **The role of memory:** By looking back at historical records, the agent can evaluate and refine its current decision-making strategy.

### Centralized vs. decentralized learning

In RL, "centralized learning" and "decentralized learning" refer to structural differences in **who processes the information and where the command center for learning is located**.

#### 1. Centralized training

This style collects data (observations, actions, rewards) from all agents into a single location to train a single, large intelligence.

- **Mechanism:** Learning is based on a global state that integrates information from all agents. In football terms, a manager oversees the entire pitch and gives synchronized instructions to all players.
- **Pros:** Directly learns complex interactions between agents. Theoretically the most likely to reach an optimal global solution.
- **Cons:** The curse of dimensionality: as the number of agents increases, the combinations of information grow exponentially. It also assumes access to everyone's information during training and often requires constant communication during execution.

#### 2. Decentralized training

Each agent learns independently based only on its own experience.

- **Mechanism:** Other agents are treated as part of the environment (like moving obstacles), and each agent updates its network individually.
- **Pros:** High scalability because the computational load is distributed per agent. Resilient to privacy concerns and communication limits.
- **Cons:** The non-stationarity problem: because others change their behavior while an agent is learning, the rules of the world appear to change arbitrarily. Cooperative behavior relies on chance, making high-level coordination difficult.

#### 3. Hybrid: centralized training, decentralized execution (CTDE)

CTDE is currently the most popular approach for tasks such as cooperative drone control.

- **Concept:** Training is like reviewing game tapes together, while execution is handled by each individual's judgment.
- **Features:** Training is centralized, refining the critic by considering the actions of others. Execution is decentralized, where the actor acts quickly based only on its own local sensor data.
- **Representative examples:** QMIX, MADDPG.

#### Summary comparison

| Feature | Centralized | Decentralized | CTDE (hybrid) |
| :--- | :--- | :--- | :--- |
| **Data aggregation** | Always centralized | Distributed per agent | Centralized only during training |
| **Learning stability** | High (global view) | Low (others are moving) | Medium to high (balanced) |
| **Execution autonomy** | Low (requires communication) | High (operates alone) | High (operates alone) |
| **Primary use cases** | Small-scale precision control | Large-scale independent environments | Multi-drone coordination |

**Conclusion:** The modern MARL consensus is that **CTDE (centralized training, decentralized execution)** is the most efficient and practical solution.

### MARL learning methodologies

The major frameworks for cooperative learning in MARL are categorized by how they handle information and the learning process. While CTDE is the current standard, here are the characteristics of each.

#### 1. Decentralized training, decentralized execution (DTDE)

The simplest form: each agent treats others as part of the environment and learns/executes independently.

- **Mechanism:** Each agent runs a single-agent algorithm (e.g., DQN, PPO) independently (independent RL).
- **Pros:** Simple algorithm; the structure remains the same regardless of the number of agents.
- **Challenges:** Environment instability (non-stationarity) makes convergence difficult.

#### 2. Centralized training, centralized execution (CTCE)

Treats all agents as one giant AI, processing all observations and actions collectively.

- **Mechanism:** All observations are merged into one input vector, and all actions are defined in one giant joint action space.
- **Pros:** Theoretically can learn the most optimal cooperative combinations.
- **Challenges:** The curse of dimensionality makes computation impossible as agents increase; requires constant communication during execution.

#### 3. Centralized training, decentralized execution (CTDE)

**The current de facto standard.** It shares information only during training and maintains independence during execution.

- **Mechanism:** During training, a critic or mixing network looks at the states and actions of all agents to evaluate each action accurately. During execution, each agent uses only its own actor network based on local information.
- **Representative methods:** MADDPG (individual critics see others' actions), QMIX/VDN (individual values integrated into a team value).
- **Pros:** Stable learning; works in environments with weak communication infrastructure.

#### 4. Communication-based learning

Agents encourage cooperation by sending messages to one another.

- **Mechanism:** Adds a network layer to exchange vectorized information (communication protocols) before selecting an action.
- **Pros:** Allows agents to know the status of teammates outside their field of view, enabling high-level coordination.
- **Representative methods:** CommNet, DIAL.

#### 5. Hierarchical / role-based learning

Divides agents into a manager (commander) and workers (executors), or assigns specific roles.

- **Mechanism:** Separates the AI that sets long-term goals from the AI that performs specific operations.
- **Pros:** Efficiently learns complex, long-term tasks.
- **Representative methods:** ROMA (dynamic role learning).

For more detail, see [`miulti-agent`](miulti-agent/).

## My work

I am writing a book on reinforcement learning. It is designed for beginners to learn RL step by step, covering everything from the basics to practical applications. It is published on Amazon Kindle.

[実践!強化学習入門: Pythonで動かしながら理解する AI学習書 (AI関係書籍)](https://www.amazon.co.jp/%E5%AE%9F%E8%B7%B5-%E5%BC%B7%E5%8C%96%E5%AD%A6%E7%BF%92%E5%85%A5%E9%96%80-Python%E3%81%A7%E5%8B%95%E3%81%8B%E3%81%97%E3%81%AA%E3%81%8C%E3%82%89%E7%90%86%E8%A7%A3%E3%81%99%E3%82%8B-AI%E5%AD%A6%E7%BF%92%E6%9B%B8-AI%E9%96%A2%E4%BF%82%E6%9B%B8%E7%B1%8D-ebook/dp/B0FH4VKHLJ)

<img src="image/README/1763209669056.png" alt="reinforcement learning book" width="300px" height="auto">

## Related repositories

- [Shinichi0713/Reinforce-Learning-Study](https://github.com/Shinichi0713/Reinforce-Learning-Study): the code in this repository.
- [Shinichi0713/LLM-fundamental-study](https://github.com/Shinichi0713/LLM-fundamental-study): fundamental notes on LLM mechanisms.

## Cite and references

This repository uses the open-source project **PyGame-Learning-Environment**:

- [ntasfi/PyGame-Learning-Environment](https://github.com/ntasfi/PyGame-Learning-Environment)

DeepMind's research repository was also a useful reference:

- [google-deepmind/deepmind-research](https://github.com/google-deepmind/deepmind-research)

Other useful references for studying RL:

- [AI compass](https://ai-compass.weeybrid.co.jp/): AI knowledge with insight.
- [星の本棚](https://yagami12.hatenablog.com/entry/2019/02/22/210608): tips on reinforcement learning.

## Blog

I publish technical articles focused on reinforcement learning and related techniques on my blog. Feel free to visit and have a read.

- [Writer's blog](https://yoshishinnze.hatenablog.com/)
