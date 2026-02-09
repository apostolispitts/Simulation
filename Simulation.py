import numpy as np

# ============================================================
# Chapter 7 minimal simulations: Scenario A, B, C
# - Tabular Q-learning
# - Shared shaped reward: r_task - r_col * collision_indicator
# - Compare r_col = {0.5, 1.0, 2.0} * Lemma-1 bound
# ============================================================

# ----------------------------
# Utilities: Lemma 1 bound
# ----------------------------
def lemma1_collision_penalty_bound(r_max: float, gamma: float, T: int, eps_s: float) -> float:
    """
    Lemma 1 uses:
      R_max_traj = r_max * (1 - gamma^T) / (1 - gamma)
      r_col >= 2 * R_max_traj / eps_s
    """
    R_max_traj = r_max * (1.0 - gamma**T) / (1.0 - gamma)
    return 2.0 * R_max_traj / eps_s


# ----------------------------
# Base interface for scenarios
# ----------------------------
class BaseScenarioEnv:
    """
    Minimal interface:
      reset() -> state (hashable tuple)
      step(action, r_col) -> next_state, reward, done, info
      actions: list of discrete action IDs (0..n-1)
      r_max: bound on per-step |r_task| (for Lemma 1 bound)
      horizon: episode length T
    """
    name = "Base"
    actions = []
    r_max = 1.0
    horizon = 30

    def reset(self):
        raise NotImplementedError

    def step(self, action, r_col: float):
        raise NotImplementedError


# ============================================================
# Scenario A: High-speed highway cut-in (simplified)
# - Ego follows an "intruder/lead" vehicle with stochastic behavior.
# - Collision if gap < 1 cell (rear-end / unsafe proximity).
# - Task reward: ego speed v_ego (bounded).
# ============================================================
class ScenarioA_CutIn(BaseScenarioEnv):
    name = "Scenario A (Cut-in / Following)"
    actions = [0, 1, 2]  # brake, keep, accel

    def __init__(self, horizon=40, v_max=2, road_len=30, dt=1.0, gap0=7.0):
        self.horizon = horizon
        self.v_max = v_max
        self.road_len = road_len
        self.dt = dt
        self.gap0 = gap0
        # r_task = v_ego, so r_max = v_max
        self.r_max = float(v_max)

        self.reset()

    def reset(self):
        self.t = 0
        self.x_ego = 0.0
        self.x_lead = float(self.gap0)
        self.v_ego = 0.0
        self.v_lead = 1.0
        return self._obs()

    def _lead_action(self):
        """
        Cut-in / intruder-like behavior: mostly keeps speed,
        sometimes brakes hard or accelerates (non-stationary disturbances).
        """
        # brake, keep, accel
        return np.random.choice([-1, 0, +1], p=[0.25, 0.5, 0.25])

    def _obs(self):
        # discretise gap and velocities
        gap = max(0.0, self.x_lead - self.x_ego)
        gap_disc = int(np.clip(np.floor(gap), 0, 12))  # cap to keep state small
        vE = int(np.clip(round(self.v_ego), 0, self.v_max))
        vL = int(np.clip(round(self.v_lead), 0, self.v_max))
        return (gap_disc, vE, vL)

    def step(self, action, r_col: float):
        # decode ego action
        ego_a = [-1, 0, +1][action]
        lead_a = self._lead_action()

        # update velocities
        self.v_ego = float(np.clip(self.v_ego + ego_a, 0, self.v_max))
        self.v_lead = float(np.clip(self.v_lead + lead_a, 0, self.v_max))

        # update positions
        self.x_ego = float(np.clip(self.x_ego + self.v_ego * self.dt, 0, self.road_len))
        self.x_lead = float(np.clip(self.x_lead + self.v_lead * self.dt, 0, self.road_len))

        gap = self.x_lead - self.x_ego
        collision = int(gap < 1.0 or self.x_ego >= self.x_lead)

        # r_task bounded by r_max=v_max
        r_task = self.v_ego
        reward = r_task - (r_col if collision else 0.0)

        self.t += 1
        done = bool(collision or (self.t >= self.horizon))
        return self._obs(), float(reward), done, {"collision": bool(collision), "gap": gap}


# ============================================================
# Scenario B: Occluded jay-walking pedestrian (simplified)
# - Ego moves forward; a pedestrian appears late (occluded until spawn).
# - Collision if ego reaches obstacle position before stopping.
# - Task reward: speed/progress (bounded).
# ============================================================
class ScenarioB_OccludedPed(BaseScenarioEnv):
    name = "Scenario B (Occluded Pedestrian Late Reveal)"
    actions = [0, 1, 2]  # brake, keep, accel

    def __init__(self, horizon=30, v_max=2, road_len=25, dt=1.0):
        self.horizon = horizon
        self.v_max = v_max
        self.road_len = road_len
        self.dt = dt
        # r_task = v_ego -> r_max = v_max
        self.r_max = float(v_max)

        self.reset()

    def reset(self):
        self.t = 0
        self.x_ego = 0.0
        self.v_ego = 1.0  # start already moving (urban)
        # Occlusion: obstacle spawns late and close
        self.spawn_time = np.random.randint(6, 14)     # when it becomes visible
        self.obs_pos = np.random.uniform(10.0, 14.0)   # appears not far ahead
        self.obs_active = False
        return self._obs()

    def _obs(self):
        # observation: time (capped), speed, distance-to-obstacle (if visible)
        vE = int(np.clip(round(self.v_ego), 0, self.v_max))
        time_disc = int(np.clip(self.t, 0, 30))
        if self.obs_active:
            dist = max(0.0, self.obs_pos - self.x_ego)
            dist_disc = int(np.clip(np.floor(dist), 0, 12))
        else:
            dist_disc = 12  # "unknown / far" placeholder while occluded
        return (time_disc, vE, dist_disc, int(self.obs_active))

    def step(self, action, r_col: float):
        ego_a = [-1, 0, +1][action]

        # activate obstacle at spawn time (late reveal)
        if (not self.obs_active) and (self.t >= self.spawn_time):
            self.obs_active = True

        # update speed and position
        self.v_ego = float(np.clip(self.v_ego + ego_a, 0, self.v_max))
        self.x_ego = float(np.clip(self.x_ego + self.v_ego * self.dt, 0, self.road_len))

        # collision if obstacle is active and ego reaches/passes it
        collision = 0
        if self.obs_active and (self.x_ego >= self.obs_pos):
            collision = 1

        r_task = self.v_ego  # bounded by v_max
        reward = r_task - (r_col if collision else 0.0)

        self.t += 1
        done = bool(collision or (self.t >= self.horizon))
        return self._obs(), float(reward), done, {"collision": bool(collision), "obs_active": self.obs_active}


# ============================================================
# Scenario C: Unsignalised intersection (simplified gap acceptance)
# - Ego chooses WAIT / CREEP / COMMIT.
# - Oncoming arrival time is random; committing too late causes collision.
# - Task reward: -1 per step (minimise time), plus success bonus.
# - Collision penalty applies when collision occurs.
# ============================================================
class ScenarioC_Intersection(BaseScenarioEnv):
    name = "Scenario C (Unsignalised Intersection Gap Acceptance)"
    actions = [0, 1, 2]  # WAIT, CREEP, COMMIT

    def __init__(self, horizon=25, g_min=2):
        self.horizon = horizon
        self.g_min = g_min
        # per-step task reward is -1, bounded in magnitude by 1 -> r_max = 1
        self.r_max = 1.0
        self.reset()

    def reset(self):
        self.t = 0
        # oncoming arrival time (in steps) ~ random; smaller = more dangerous
        self.oncoming_eta = np.random.randint(1, 10)
        # ego "position in intersection" progress (0..2); commit completes
        self.progress = 0
        return self._obs()

    def _obs(self):
        eta_disc = int(np.clip(self.oncoming_eta, 0, 12))
        prog_disc = int(np.clip(self.progress, 0, 2))
        time_disc = int(np.clip(self.t, 0, 30))
        return (eta_disc, prog_disc, time_disc)

    def step(self, action, r_col: float):
        collision = 0
        success = 0

        # action decoding
        # WAIT: do nothing
        # CREEP: improves progress slowly (like inching forward) and consumes time
        # COMMIT: attempt to cross now
        if action == 0:  # WAIT
            pass
        elif action == 1:  # CREEP
            self.progress = min(2, self.progress + 1)
        elif action == 2:  # COMMIT
            # collision if oncoming is too close (eta < g_min)
            if self.oncoming_eta < self.g_min:
                collision = 1
            else:
                success = 1

        # advance time / oncoming ETA moves closer
        self.t += 1
        self.oncoming_eta = max(0, self.oncoming_eta - 1)

        # task reward: minimise time (bounded), plus success bonus (bounded)
        # keep bounded by design:
        # r_task in [-1, +1] by giving success bonus +1 and step cost -1
        r_task = -1.0 + (1.0 if success else 0.0)

        reward = r_task - (r_col if collision else 0.0)
        done = bool(collision or success or (self.t >= self.horizon))

        return self._obs(), float(reward), done, {"collision": bool(collision), "success": bool(success)}


# ============================================================
# Tabular Q-learning (generic)
# ============================================================
class TabularQLearner:
    def __init__(
        self,
        n_actions: int,
        lr: float = 0.12,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay: float = 0.999,
        seed: int = 0
    ):
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.rng = np.random.default_rng(seed)

        # Q-table as dict: state -> np.array(n_actions)
        self.Q = {}

    def _get_row(self, state):
        if state not in self.Q:
            self.Q[state] = np.zeros(self.n_actions, dtype=np.float64)
        return self.Q[state]

    def select_action(self, state):
        row = self._get_row(state)
        if self.rng.random() < self.eps:
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(row))

    def update(self, state, action, reward, next_state, done):
        row = self._get_row(state)
        next_row = self._get_row(next_state)
        target = reward + (0.0 if done else self.gamma * float(np.max(next_row)))
        row[action] += self.lr * (target - row[action])

    def decay_eps(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)


# ============================================================
# Train / Evaluate
# ============================================================
def train(env: BaseScenarioEnv, r_col: float, n_episodes: int, seed: int, gamma: float):
    agent = TabularQLearner(n_actions=len(env.actions), gamma=gamma, seed=seed)
    for _ in range(n_episodes):
        s = env.reset()
        done = False
        while not done:
            a = agent.select_action(s)
            ns, r, done, info = env.step(a, r_col)
            agent.update(s, a, r, ns, done)
            s = ns
        agent.decay_eps()
    return agent


def evaluate(env: BaseScenarioEnv, agent: TabularQLearner, r_col: float, n_episodes: int):
    collisions = 0
    successes = 0
    returns = []
    lengths = []

    for _ in range(n_episodes):
        s = env.reset()
        done = False
        G = 0.0
        steps = 0
        while not done:
            row = agent._get_row(s)
            a = int(np.argmax(row))  # greedy
            ns, r, done, info = env.step(a, r_col)
            G += r
            steps += 1
            if info.get("collision", False):
                collisions += 1
            if info.get("success", False):
                successes += 1
            s = ns
        returns.append(G)
        lengths.append(steps)

    p_coll = collisions / n_episodes
    p_succ = successes / n_episodes
    return {
        "p_collision": p_coll,
        "p_success": p_succ,
        "avg_return": float(np.mean(returns)),
        "avg_len": float(np.mean(lengths)),
        "std_return": float(np.std(returns))
    }


def run_scenario(env_factory, scenario_label: str, gamma: float, eps_s: float,
                 train_eps: int = 20000, eval_eps: int = 10000,
                 seeds=(0, 1, 2, 3, 4), penalty_factors=(0.5, 1.0, 2.0)):
    # instantiate once to get r_max and horizon
    env0 = env_factory()
    T = env0.horizon
    r_max = env0.r_max
    r_bound = lemma1_collision_penalty_bound(r_max=r_max, gamma=gamma, T=T, eps_s=eps_s)

    print("=" * 78)
    print(f"{scenario_label}")
    print(f"  horizon T={T}, gamma={gamma}, r_max={r_max:.2f}, eps_s={eps_s}")
    print(f"  Lemma-1 penalty bound r_col_bound = {r_bound:.2f}")
    print("-" * 78)
    print(f"{'factor':>8} | {'r_col':>10} | {'p(collision)':>12} | {'p(success)':>10} | {'avg return':>10} | {'avg len':>7}")
    print("-" * 78)

    for f in penalty_factors:
        r_col = f * r_bound
        metrics_all = []
        for seed in seeds:
            env = env_factory()
            agent = train(env, r_col=r_col, n_episodes=train_eps, seed=seed, gamma=gamma)
            env_eval = env_factory()
            metrics = evaluate(env_eval, agent, r_col=r_col, n_episodes=eval_eps)
            metrics_all.append(metrics)

        # aggregate mean across seeds
        p_coll = np.mean([m["p_collision"] for m in metrics_all])
        p_succ = np.mean([m["p_success"] for m in metrics_all])
        avg_ret = np.mean([m["avg_return"] for m in metrics_all])
        avg_len = np.mean([m["avg_len"] for m in metrics_all])

        print(f"{f:8.2f} | {r_col:10.2f} | {p_coll:12.4f} | {p_succ:10.4f} | {avg_ret:10.2f} | {avg_len:7.2f}")

    print("=" * 78)
    print()


if __name__ == "__main__":
    # These are the knobs you will report in Chapter 7
    gamma = 0.99
    eps_s = 0.05        # your safety target for empirical illustration
    train_eps = 20000   # training episodes
    eval_eps = 10000    # evaluation rollouts (thousands, as requested)

    run_scenario(
        env_factory=lambda: ScenarioA_CutIn(horizon=40, v_max=2),
        scenario_label="Scenario A: High-Speed Highway Cut-In (simplified longitudinal)",
        gamma=gamma, eps_s=eps_s,
        train_eps=train_eps, eval_eps=eval_eps
    )

    run_scenario(
        env_factory=lambda: ScenarioB_OccludedPed(horizon=30, v_max=2),
        scenario_label="Scenario B: Occluded Jay-Walking Pedestrian (late reveal obstacle)",
        gamma=gamma, eps_s=eps_s,
        train_eps=train_eps, eval_eps=eval_eps
    )

    run_scenario(
        env_factory=lambda: ScenarioC_Intersection(horizon=25, g_min=2),
        scenario_label="Scenario C: Un-signalised Intersection (gap acceptance)",
        gamma=gamma, eps_s=eps_s,
        train_eps=train_eps, eval_eps=eval_eps
    )
