# 1. Sequential Decision Problems and Maximum Expected Utility

### 1.1 Bridging Deterministic Search and Probabilistic Uncertainty

In classical artificial intelligence, problem solving is frequently framed as search. In deterministic search problems, an agent plans an open-loop sequence of actions from an initial state to a goal state. The core assumptions of deterministic search are:
* **Guaranteed Transitions**: When an agent takes an action $a$ from state $s$, the successor state $s'$ is known with certainty ($P(s' \mid s, a) = 1$).
* **Cost Minimization**: The primary objective is to discover a sequence of actions that reaches a defined goal state while minimizing cumulative path cost.

In realistic domains, real-world environments violate determinism. Sensor noise, dynamic obstacles, wheel slippage, and shifting conditions introduce environmental stochasticity. Under uncertainty, taking action $a$ in state $s$ does not produce a single guaranteed outcome; instead, it yields a probability distribution over a set of possible successor states.

Sequential decision problems unify the principles of search with probabilistic reasoning:
* **Multi-Step Trajectories**: Rather than making a single isolated choice, the agent executes an ongoing sequence of decisions over time.
* **Downstream Consequence**: Every action influences both immediate feedback and the distribution of future states the agent will encounter, thereby dictating future decision choices.
* **Decision-Theoretic Evaluation**: Because no sequence of actions guarantees a single outcome, the agent cannot optimize for a single best-case path. Instead, it must evaluate actions on expectation, balancing immediate risks against long-term future prospects.

```mermaid
graph TD
    A[Deterministic Search] -->|Introduce Environmental Uncertainty| B[Sequential Decision Problems]
    C[Probabilistic Modeling] -->|Introduce Goal-Directed Planning| B
    B --> D[Closed-Loop Policy Optimization]
```

### 1.2 Foundations of Decision Theory

Decision theory serves as the formal mathematical foundation for rational agency under uncertainty. It couples probability theory with utility theory to define how an agent should select actions when outcomes are nondeterministic.

#### 1.2.1 Core Pillars: Probability and Utility
Decision theory decomposes the evaluation of an action into two foundational components:
1. **Probability Distribution**: Quantifies environmental uncertainty by assigning likelihoods to potential transition outcomes:

   $$P(s' \mid s, a)$$

   where $s'$ is the candidate next state given current state $s$ and executed action $a$ (or more generally conditioned on evidence $e$: $P(s' \mid a, e) $).
2. **State Utility Function**: Quantifies the intrinsic desirability of a state via a scalar value:
   $$U(s)$$
   where higher values represent more favorable states for the agent.

#### 1.2.2 Expected Utility Formulation
Because outcomes are probabilistic, an agent evaluates the quality of an action according to its average (expected) outcome across all potential successor states. The **Expected Utility** ($EU$) of an action $a$ executed in state $s$ (given background evidence $e$) is the probability-weighted sum of the utilities of all reachable outcomes:

$$EU(a \mid s) = \sum\limits_{s'} P(s' \mid s, a) U(s')$$

In general decision-theoretic terms conditioned on general evidence $e$:

$$EU(a \mid e) = \sum\limits_{s'} P(s' \mid a, e) U(s')$$

This expectation is equivalent to computing an inner product between a probability transition vector $\overrightarrow{p}_{s, a}$ and the state utility vector $\overrightarrow{U}$:

$$EU(a \mid s) = \overrightarrow{p}_{s, a}^T \\; \overrightarrow{U}$$

where the $i$-th entry of $\overrightarrow{p}_{s, a}$ is $P(s_i \mid s, a)$ and the $i$-th entry of $\overrightarrow{U}$ is $U(s_i)$.

#### 1.2.3 Principle of Maximum Expected Utility (MEU)
A rational agent adheres to the **Principle of Maximum Expected Utility (MEU)**, selecting the action $a^*$ that maximizes expected utility from the set of candidate actions $A$:

$$a^* = \underset{a \in A}{\text{argmax}} \\; EU(a \mid s) = \underset{a \in A}{\text{argmax}} \\; \sum\limits_{s'} P(s' \mid s, a) U(s')$$

In sequential decision settings, MEU extends beyond immediate payoff. An action with high immediate utility that places the agent in a hazardous downstream state with low future utilities is suboptimal compared to a conservative action that consistently routes the agent toward sustainable long-term rewards.

```mermaid
graph TD
    S[Current State s] --> A1[Evaluate Action a_1]
    S --> A2[Evaluate Action a_2]
    A1 --> EU1["Calculate Expected Utility EU(a_1 | s)"]
    A2 --> EU2["Calculate Expected Utility EU(a_2 | s)"]
    EU1 --> MEU["Select Optimal Action: a* = argmax EU(a | s)"]
    EU2 --> MEU
```

### 1.3 Canonical Grid World Formulation

To formalize sequential decision problems, the lecture adopts a 3-rows and 4-columns grid world benchmark introduced by Russell and Norvig.

#### 1.3.1 Environment Topology and Reward Structure
The environment consists of a discrete 2D grid of size 3-rows and 4-columns:
* **Start State**: The agent begins at coordinate $(1, 1)$ located at the bottom-left corner.
* **Obstacle**: Coordinate $(2, 2)$ contains an impassable wall. Attempting to enter $(2, 2)$ causes the agent to bounce back to its originating cell.
* **Terminal States**:
  * Positive Goal State at $(4, 3)$ with terminal reward $+1$.
  * Negative Penalty State at $(4, 2)$ with terminal reward $-1$.
  Once the agent enters a terminal state, the sequential process terminates.
* **Living Reward (Step Cost)**: Every non-terminal transition incurs a small living reward:
  $$R(s) = -0.04$$
  The negative living reward serves as an explicit operational incentive:
  * **Incentivizing Efficiency**: A negative reward penalizes delay, compelling the agent to seek the $+1$ terminal state via the most direct path.
  * **Avoiding Infinite Loops**: If non-terminal states carried positive rewards ($R(s) > 0$), the agent would intentionally wander indefinitely within safe cells to accumulate infinite reward without ever exiting.

<table>
  <thead>
    <tr>
      <th align="center"><i>y</i> \ <i>x</i></th>
      <th align="center">1</th>
      <th align="center">2</th>
      <th align="center">3</th>
      <th align="center">4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th align="center">3</th>
      <td align="center">&nbsp;</td>
      <td align="center">&nbsp;</td>
      <td align="center">&nbsp;</td>
      <td align="center"><b>+1</b><br><i>(Goal)</i></td>
    </tr>
    <tr>
      <th align="center">2</th>
      <td align="center">&nbsp;</td>
      <td align="center"><b>[ Obstacle ]</b></td>
      <td align="center">&nbsp;</td>
      <td align="center"><b>-1</b><br><i>(Penalty)</i></td>
    </tr>
    <tr>
      <th align="center">1</th>
      <td align="center"><b>Start</b><br>(1, 1)</td>
      <td align="center">&nbsp;</td>
      <td align="center">&nbsp;</td>
      <td align="center">&nbsp;</td>
    </tr>
  </tbody>
</table>



#### 1.3.2 Stochastic Transition Dynamics
The agent can attempt four discrete actions:
$$A = \\{\text{Up}, \text{Down}, \text{Left}, \text{Right}\\}$$

The transition model is stochastic rather than deterministic. When the agent attempts an action:
* **Intended Direction**: The agent successfully moves in the commanded direction with probability $0.80$ ($80\\%$).
* **Left Divergence**: The agent veers $90^\circ$ to the left of the intended direction with probability $0.10$ ($10\\%$).
* **Right Divergence**: The agent veers $90^\circ$ to the right of the intended direction with probability $0.10$ ($10\\%$).
* **Boundary Collisions**: If an intended movement or orthogonal deflection collides with an outer grid boundary or the obstacle at $(2, 2)$, the agent bounces off the barrier and remains in its current cell.

```mermaid
graph TD
    Action[Commanded Action: Up] -->|Probability = 0.80| Success[Move Up]
    Action -->|Probability = 0.10| VeerLeft[Veer Left 90 deg]
    Action -->|Probability = 0.10| VeerRight[Veer Right 90 deg]
```

#### 1.3.3 Numerical Example: Action from Start State (1, 1)
Consider the agent executing the action $a = \text{Up}$ from the start state $s = (1, 1)$:
1. With probability $0.80$, the agent successfully moves Up to successor state $(1, 2)$.
2. With probability $0.10$, the agent veers Left. Because the left wall blocks movement, the agent bounces off and remains at $(1, 1)$.
3. With probability $0.10$, the agent veers Right, moving to successor state $(2, 1)$.

Formally, the transition probabilities from state $(1, 1)$ under action $\text{Up}$ are:
$$P((1, 2) \mid (1, 1), \text{Up}) = 0.80$$
$$P((1, 1) \mid (1, 1), \text{Up}) = 0.10$$
$$P((2, 1) \mid (1, 1), \text{Up}) = 0.10$$

All other state transitions from $(1, 1)$ under $a = \text{Up}$ have probability $0$.

#### 1.3.4 The Markov Property
A critical architectural foundation of this environment is that transitions satisfy the **Markov Property**:
The conditional probability distribution of future states depends solely upon the current state and the chosen action, remaining completely independent of the historical path taken to reach the current state.

Mathematically, for any sequence of historical states and actions $s_0, a_0, s_1, a_1, \dots, s_t, a_t$:

$$P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots, s_0, a_0) = P(s_{t+1} \mid s_t, a_t)$$

In our grid, if the agent arrives at cell $(1, 3)$, the transition probability of moving into $(2, 3)$ under action $\text{Right}$ is identically $0.80$, regardless of whether the agent took a direct two-step path from $(1, 1)$ or wandered through multiple cycles. Path history is discarded because the state description is conditionally complete.

### 1.4 From Fixed Action Sequences to Contingent Policies

#### 1.4.1 Failure of Open-Loop Plans
In deterministic search, the output solution is an **open-loop sequence of actions**:
$$\overrightarrow{a} = [a_1, a_2, \dots, a_k]$$
Because every state transition is guaranteed, the agent executes this sequence without observing the environment between steps.

In a stochastic environment, open-loop execution fails catastrophically:
* If the agent executes the sequence $[\text{Up}, \text{Up}, \text{Right}, \text{Right}, \text{Right}]$ intending to reach $(4, 3)$, a single stochastic deflection at step 1 into $(2, 1)$ will derail the entire trajectory.
* Continuing with predetermined open-loop commands from an unexpected state can steer the agent directly into the $-1$ terminal penalty state at $(4, 2)$.

#### 1.4.2 Closed-Loop Contingent Policies
To operate rationally in uncertain environments, an agent requires a **closed-loop policy**, denoted by $\pi$:

$$\pi: S \to A$$

A policy is a function that maps every reachable state $s \in S$ to a prescribed action $a \in A$:

$$\pi(s) = a$$

* **Contingency Planning**: Rather than prescribing a fixed temporal sequence, a policy dictates what action to execute conditionally upon whichever state the agent actually occupies.
* **Robustness to Stochasticity**: If an unintended deflection occurs, the agent does not fail; it observes its new state $s'$ and queries the policy $\pi(s')$ to retrieve the optimal contingent response.

The ultimate objective of solving a sequential decision problem is identifying the **optimal policy** $\pi^*$ that maximizes the agent's expected cumulative utility across the entire state space.

```mermaid
graph TD
    State[Current State s] --> Policy["Query Policy: a = \pi(s)"]
    Policy --> Execute[Execute Action a]
    Execute --> Environment["Stochastic Environment: P(s' | s, a)"]
    Environment --> NextState[Observe Successor State s']
    NextState --> State
```

# 2. Markov Decision Processes (MDP) and Policy Structures

A sequential decision problem in a fully observable, stochastic environment with Markovian transitions and additive rewards is formally designated as a **Markov Decision Process (MDP)**. In this section, we formulate the mathematical structure of an MDP, define policies, examine how environmental constraints (such as living rewards and time horizons) fundamentally alter agent behavior, and establish the geometric discounting mechanism for cumulative utility.

## 2.1 Formal Mathematical Definition of an MDP

A Markov Decision Process provides the foundational framework for modeling decision-making where outcomes are partly random and partly under the control of a decision-maker.

Formally, an MDP is defined as a 5-tuple:

$$(S, A, P, R, \gamma)$$

The semantic meaning and operational role of each element in the 5-tuple are defined as follows:

### 2.1.1 The State Space $S$
The set of all valid environmental states:
$$S = \\{s_1, s_2, \dots, s_n\\}$$
* In the canonical grid world, each non-obstacle cell represents an environmental state identified by its Cartesian coordinates $(x, y)$.
* **Initial State**: A designated starting state $s_0 \in S$ (e.g., coordinate $(1, 1) $).
* **Terminal States**: Absorbing states (e.g., $(4, 3)$ with reward $+1$, and $(4, 2)$ with reward $-1$) from which no further actions or transitions occur once entered.

### 2.1.2 The Action Space $A$ (or $A(s) $)
The set of discrete actions available to the agent:

$$A = \\{\text{Up}, \text{Down}, \text{Left}, \text{Right}\\}$$

In general MDP formulations, the set of allowed actions can be state-dependent, denoted as $A(s) \subseteq A$.

### 2.1.3 The Transition Model $P(s' \mid s, a)$
The transition probability function defines the probability of transitioning from state $s$ to state $s'$ when executing action $a$:

$$P(s' \mid s, a) = P(S_{t+1} = s' \mid S_t = s, A_t = a)$$

Because transition dynamics satisfy the **Markov Property**, the probability distribution over next states depends exclusively on the current state $s$ and chosen action $a$, remaining conditionally independent of the historical trajectory:

$$\sum\limits_{s' \in S} P(s' \mid s, a) = 1, \quad \forall s \in S, \forall a \in A$$

From a linear algebra perspective, for any fixed action $a$, the transition probabilities form a row-stochastic transition matrix $T_a$ of size $|S| \times |S|$, where row $i$ represents $\overrightarrow{p}_{s_i, a}$ and sums to $1$.

### 2.1.4 The Reward Function $R(s)$ (or $R(s, a, s') $)
A real-valued feedback signal provided by the environment. In the lecture's formulation, rewards are state-dependent maps each state $s \in S$ to a real-valued scalar:

$$R: S \to \text{Real Number}$$

* Non-terminal states carry a living reward $R(s)$ (e.g., $-0.04$).
* Terminal states carry definitive terminal rewards (e.g., $R((4, 3)) = +1$ and $R((4, 2)) = -1$).

### 2.1.5 The Discount Factor $\gamma$
A tunable hyperparameter constrained to the half-open interval:
$$\gamma \in [0, 1)$$
The discount factor models the decaying present value of future rewards, ensuring mathematical convergence in infinite horizons and governing the agent's temporal preference (balancing immediate gratification versus long-term returns).

## 2.2 Policy Representation and the Optimal Policy $\pi^*$

The primary objective when solving an MDP is to derive a **policy**.

### 2.2.1 Mathematical Representation of a Policy $\pi$
A policy $\pi$ is a mapping from states to actions:
$$\pi: S \to A$$
For any state $s$, $\pi(s)$ denotes the action the agent prescribes:
$$\pi(s) = a \in A$$
* **Closed-Loop Contingency**: A policy is not an open-loop sequence of actions $(\langle a_1, a_2, \dots \rangle)$. Because actions are stochastic, an agent cannot predict with certainty which state it will occupy at step $t$. A policy functions as a comprehensive lookup table: regardless of which state $s$ the agent is deflected into, $\pi(s)$ immediately provides the optimal response.

### 2.2.2 The Optimal Policy $\pi^*$
A policy is evaluated by the expected cumulative utility it yields when executed by an agent. Different policies produce different expected returns.

The **Optimal Policy**, denoted $\pi^*$, is the policy that achieves the maximum expected utility across all states:

$$\pi^* = \underset{\pi}{\text{argmax}} \\; U^{\pi}(s), \quad \forall s \in S$$

For a given state $s$, $\pi^*(s)$ prescribes the specific action that maximizes long-term expected returns, accounting for both immediate living rewards and downstream probabilistic outcomes.

## 2.3 Environmental Constraints Shaping Agent Behavior

The specific policy $\pi^*$ an agent adopts is sensitive to environmental parameters, primarily the magnitude of the living reward $R(s)$ and the duration of the time horizon.

### 2.3.1 Sensitivity Analysis of Living Rewards $R(s)$
The living reward $R(s)$ acts as an operational regulator governing how the agent balances risk, exploration, and exit urgency.

```mermaid
graph TD
    RewardType[Living Reward Magnitude R s] --> Pos[Positive: R s > 0]
    RewardType --> SmallNeg[Slightly Negative: e.g. R s = -0.04]
    RewardType --> LargeNeg[Moderately Negative: e.g. R s = -0.4]
    RewardType --> ExtremeNeg[Extremely Negative: e.g. R s < -1.0]

    Pos --> BehaviorPos[Infinite Wandering / Avoid Exits]
    SmallNeg --> BehaviorSmallNeg[Balanced Efficiency: Cautious Route to +1]
    LargeNeg --> BehaviorLargeNeg[Risk-Tolerant: Direct Reckless Path to +1]
    ExtremeNeg --> BehaviorExtremeNeg[Suicidal: Immediate Exit via -1 Penalty]
```

1. **Positive Living Reward ($R(s) > 0$)**:
   * If remaining alive yields positive utility, the agent has no incentive to exit the environment.
   * **Behavior**: The agent will deliberately wander forever within non-terminal states, repeatedly accumulating positive living rewards and actively avoiding both the $+1$ and $-1$ terminal exits.

2. **Slightly Negative Living Reward ($R(s) = -0.04$)**:
   * A mild step cost penalizes unnecessary delay while keeping the $-1$ penalty severely undesirable compared to a few extra exploratory steps.
   * **Behavior**: The agent acts with **balanced caution**. In cell $(3, 1)$, for instance, instead of moving directly East toward cell $(4, 1)$—which risks an accidental deflection upward into the $-1$ terminal state at $(4, 2)$—the optimal policy chooses to route West and around the central barrier, prioritizing safety over speed.

3. **Moderately Negative Living Reward (e.g., $R(s) = -0.4$)**:
   * The cost of living per step becomes substantial relative to the terminal outcomes.
   * **Behavior**: The agent becomes willing to accept higher risks of accidental failure to reach the $+1$ exit sooner. Rather than taking a safe, prolonged detour around obstacles, the agent will move along paths immediately adjacent to the $-1$ terminal hazard.

4. **Extremely Negative Living Reward (e.g., $R(s) \le -1.0$)**:
   * Remaining in the environment for even a single additional step inflicts a penalty worse than or equal to entering the $-1$ exit.
   * **Behavior**: The agent exhibits "suicidal" behavior. Accumulating even two steps of living cost ($-2.0$) is worse than taking the immediate $-1$ exit. Consequently, if starting near the $-1$ terminal state, the agent will intentionally leap into the penalty exit simply to terminate the process and halt further losses.

### 2.3.2 Time Horizons: Finite vs. Infinite

The length of time an agent is allotted to operate dramatically impacts whether its optimal policy remains constant over time.

```mermaid
graph TD
    Horizon[Time Horizon Formulation] --> Finite[Finite Horizon: Time Limit n Steps]
    Horizon --> Infinite[Infinite Horizon: No Step Limit]

    Finite --> NonStationary[Policy is Non-Stationary: pi_t s Depends on Time Remaining]
    Infinite --> Stationary[Policy is Stationary: pi s is Time-Invariant]
```

#### 2.3.2.1 Finite Time Horizon
In a finite horizon setting, the process terminates after a fixed number of steps $n$:
* Decisions made at time step $t \ge n$ have zero consequence on cumulative utility.
* **Non-Stationary Optimal Policy**: The optimal action depends not only on the current state $s$, but also on the remaining time steps $(n - t)$.
  * **Short Horizon ($n = 3$)**: With only 3 steps remaining, an agent situated far from the goal has no time for conservative detours. It must rush aggressively along the most direct path toward the $+1$ goal, accepting high risks of deflection into the $-1$ penalty state because a safe detour cannot reach the goal before time expires.
  * **Long Horizon ($n = 100$)**: The agent has ample time to navigate carefully, allowing it to adopt a cautious policy that skirts far away from hazards.
* Formally, the policy must be indexed by time: $\pi_t(s)$.

#### 2.3.2.2 Infinite Time Horizon
In an infinite horizon setting, there is no fixed terminal deadline; the agent interacts with the environment indefinitely until a terminal state is reached:
* **Stationary Optimal Policy**: The optimal decision rules are **time-invariant**. Because an infinite future remains ahead regardless of how many steps have elapsed, the desirability of being in state $s$ at $t = 0$ is identical to the desirability of being in state $s$ at $t = 1000$.
* Formally:
  $$\pi(s, t) = \pi(s)$$
* All subsequent discussions and algorithmic developments (Value Iteration and Policy Iteration) operate under the **infinite horizon stationary policy** framework.

## 2.4 Cumulative Utility and Discounted Rewards

To evaluate candidate policies under an infinite horizon, we must define how rewards accumulated across a sequence of states translate into a single scalar utility value.

### 2.4.1 State Sequences and Additive Utility
Let an agent's execution of a policy generate an environmental history $h$, defined as an infinite trajectory of states:

$$h = \langle s_0, s_1, s_2, s_3, \dots \rangle$$

Under a pure additive reward formulation, the utility of this history, denoted $U_h$, is the sum of rewards received at each step:

$$U_h(s_0, s_1, s_2, \dots) = \sum\limits_{t=0}^{\infty} R(s_t)$$

#### The Infinite Sum Problem
If the horizon is infinite and non-terminal states yield continuous non-zero rewards, the simple additive sum can diverge:

$$\lim\limits_{T \to \infty} \sum\limits_{t=0}^{T} R(s_t) = \pm \infty$$

When all infinite paths yield $\pm \infty$, the agent cannot mathematically distinguish between a good policy and a bad policy.

### 2.4.2 Geometric Discounting
To guarantee mathematical convergence and capture realistic temporal preferences, MDPs incorporate geometric discounting using the discount factor $\gamma \in [0, 1)$.

The discounted cumulative utility of trajectory $h$ is defined as:

$$U_h(s_0, s_1, s_2, \dots) = \sum\limits_{t=0}^{\infty} \gamma^t R(s_t) = R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \dots$$

Using the standard multi-line alignment environment:

$$
\begin{alignat*}{4}
&& U_h(s_0, s_1, s_2, \dots) &= R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \dots && \\
&& &= R(s_0) + \gamma \left( R(s_1) + \gamma R(s_2) + \dots \right) && \text{Factor out } \gamma \\
&& &= R(s_0) + \gamma U_h(s_1, s_2, \dots) && \text{Recursive decomposition} \\
\end{alignat*}
$$

### 2.4.3 Mathematical Properties of the Discount Factor $\gamma$

#### 2.4.3.1 Bounded Utility Guarantee
Suppose the environmental reward is strictly bounded by a maximum magnitude $R_{\max}$:

$$\bigl|R(s) \bigr| \le R_{\max}, \quad \forall s \in S$$

The maximum possible cumulative utility of any infinite trajectory is bounded by the sum of an infinite geometric series:

$$
\begin{alignat*}{4}
&& |U_h| &= \left| \sum\limits_{t=0}^{\infty} \gamma^t R(s_t) \right| && \\
&& &\le \sum\limits_{t=0}^{\infty} \gamma^t \bigl| R(s_t) \bigr| && \text{Triangle inequality for real number $|a+b| \le |a|+|b|$} \\
&& &\le R_{\max} \sum\limits_{t=0}^{\infty} \gamma^t && \text{Bound each term by } R_{\max} \\
&& &= \dfrac{R_{\max}}{1 - \gamma} && \text{Sum of infinite geometric series for } \gamma \in [0, 1) \\
\end{alignat*}
$$

Because $\gamma < 1$, the denominator $1 - \gamma > 0$, guaranteeing that cumulative utilities remain finite and well-defined over infinite horizons.

#### 2.4.3.2 Temporal Preference Dynamics
The magnitude of $\gamma$ dictates how the agent weighs immediate feedback against delayed rewards:
* **Myopic / Short-Sighted ($\gamma \to 0$)**:
  * Future rewards are aggressively attenuated ($\gamma^t \approx 0$ for $t \ge 1$).
  * The agent prioritizes immediate rewards $R(s_0)$ and ignores long-term terminal outcomes.
* **Far-Sighted ($\gamma \to 1$)**:
  * Future rewards are weighted almost equally to immediate rewards.
  * The agent exhibits patience, willing to endure sustained living penalties if it leads to a higher terminal reward in the distant future.

### 2.4.4 State Utility as Expected Cumulative Discounted Reward
Because environmental transitions are stochastic, an agent starting in state $s$ does not generate a single deterministic trajectory $h$, but rather a probability distribution over trajectories.

The **Utility of a State** $U(s)$ under policy $\pi$ is formally defined as the expected sum of discounted rewards:

$$U^{\pi}(s) = \mathbb{E}\left[ \sum\limits_{t=0}^{\infty} \gamma^t R(s_t) \\;\middle|\\; s_0 = s, \pi \right]$$

This formulation establishes that the utility of a state encompasses both:
1. The **immediate living reward** $R(s)$.
2. The **long-term discounted expected reward** accumulated across all subsequent successor states when adhering to policy $\pi$.

In the canonical grid world with $\gamma = 0.9$ and $R(s) = -0.04$, an agent situated at start state $(1, 1)$ possesses an optimal utility of approximately $0.705$. Evaluating candidate moves to successor states (such as $(1, 2)$ with utility $\approx 0.762$ versus $(2, 1)$ with utility $\approx 0.655$) enables the agent to select the action that maximizes expected utility, establishing the foundation for the **Bellman Equations** explored in Section 3.

# 3. Value Iteration and the Bellman Equation

## 3.1 The Bellman Equation for Optimal Utilities

In an MDP with an infinite horizon and stationary dynamics, the utility of a state $s$ under an optimal policy—denoted as $U(s)$ or $U^*(s)$—is defined as the expected sum of discounted rewards obtained when starting in state $s$ and acting optimally thereafter. 

### 3.1.1 Recursive Decomposition
The foundational breakthrough formulated by Richard Bellman (1957) is the **Principle of Optimality**: an optimal policy has the property that whatever the initial state and initial decision are, the remaining decisions must constitute an optimal policy with regard to the state resulting from the first decision.

Mathematically, this translates into a recursive decomposition that breaks the infinite-horizon sum into two distinct components:
1. The **immediate reward** received for occupying the current state: $R(s)$.
2. The **discounted expected utility** of subsequent states, assuming the agent selects the optimal action: $\gamma \max\limits_{a \in A} \sum\limits_{s'} P(s' \mid s, a) U(s')$.

The **Bellman Equation** for optimal utilities is defined as:

$$U(s) = R(s) + \gamma \max\limits_{a \in A} \sum\limits_{s'} P(s' \mid s, a) U(s')$$

### 3.1.2 Non-Linearity and the System of Equations
For an environment with $|S| = n$ distinct states, there is exactly one Bellman equation per state, forming a coupled system of $n$ equations with $n$ unknown utility values:

$$\begin{cases}
U(s_1) = R(s_1) + \gamma \max\limits_{a \in A} \sum\limits_{s'} P(s' \mid s_1, a) U(s') \\
U(s_2) = R(s_2) + \gamma \max\limits_{a \in A} \sum\limits_{s'} P(s' \mid s_2, a) U(s') \\
\quad \vdots \\
U(s_n) = R(s_n) + \gamma \max\limits_{a \in A} \sum\limits_{s'} P(s' \mid s_n, a) U(s')
\end{cases}$$

#### Why Standard Linear Algebra Solvers Cannot Solve the System Directly
In classical linear systems of the form $\overrightarrow{A}\overrightarrow{x} = \overrightarrow{b}$, solutions can be directly obtained using Gaussian elimination or matrix inversion $\overrightarrow{x} = \overrightarrow{A}^{-1}\overrightarrow{b}$ in $O(n^3)$ time.

However, the Bellman system is **fundamentally non-linear** due to the presence of the $\max\limits_{a \in A}$ operator:
* The $\max$ operator acts as a non-linear conditional switch: which action achieves the maximum depends directly on the unknown utility values $U(s')$.
* Because the system cannot be factored into a linear matrix equation, we cannot solve it in a single closed-form matrix operation.
* Instead, we must use an iterative relaxation technique: **Value Iteration**.

## 3.2 Step-by-Step Numerical Walkthrough on the Grid World

To understand how the Bellman equation operates computationally, we walk through the numerical evaluation of a specific non-terminal cell on the canonical grid world.

### 3.2.1 Environment Setup and Parameters
The canonical grid world uses the following parameters:
* **Living Reward**: $R(s) = -0.04$ for all non-terminal states.
* **Discount Factor**: $\gamma = 0.9$.
* **Terminal States**:
  * Positive Goal at coordinate $(4, 3)$ with fixed terminal reward $+1.0$.
  * Negative Penalty at coordinate $(4, 2)$ with fixed terminal reward $-1.0$.
* **Initial Utilities**: All state utilities are initialized to zero:

  $$U_0(s) = 0, \quad \forall s \in S \setminus \\{(4, 3), (4, 2)\\}$$

* **Transition Probabilities**:
  * Intended movement: $P = 0.80$.
  * Veers to the left ($90^\circ$ relative to heading): $P = 0.10$.
  * Veers to the right ($90^\circ$ relative to heading): $P = 0.10$.
  * Boundary collisions: If an intended step or slip collides with an outer perimeter wall or the obstacle at $(2, 2)$, the agent bounces back and remains in its originating cell.

#### Heading and Veering Direction Mapping
Veering is defined relative to the agent's intended movement direction (heading) from its current cell. The resulting compass movements on the grid are:
* **Intended Movement: Up (North)**:
  * Veering Left moves **West** (Left on grid map).
  * Veering Right moves **East** (Right on grid map).
* **Intended Movement: Down (South)**:
  * Veering Left moves **East** (Right on grid map).
  * Veering Right moves **West** (Left on grid map).
* **Intended Movement: Left (West)**:
  * Veering Left moves **South** (Down on grid map).
  * Veering Right moves **North** (Up on grid map).
* **Intended Movement: Right (East)**:
  * Veering Left moves **North** (Up on grid map).
  * Veering Right moves **South** (Down on grid map).

The environment layout is represented below:

<table>
  <thead>
    <tr>
      <th align="center"><i>y</i> \ <i>x</i></th>
      <th align="center">1</th>
      <th align="center">2</th>
      <th align="center">3</th>
      <th align="center">4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th align="center">3</th>
      <td align="center">&nbsp;</td>
      <td align="center">&nbsp;</td>
      <td align="center"><b>(3, 3)</b><br><i>Target Cell</i></td>
      <td align="center"><b>+1.0</b><br><i>(Goal)</i></td>
    </tr>
    <tr>
      <th align="center">2</th>
      <td align="center">&nbsp;</td>
      <td align="center"><b>[ Obstacle ]</b></td>
      <td align="center">&nbsp;</td>
      <td align="center"><b>-1.0</b><br><i>(Penalty)</i></td>
    </tr>
    <tr>
      <th align="center">1</th>
      <td align="center"><b>Start</b><br>(1, 1)</td>
      <td align="center">&nbsp;</td>
      <td align="center">&nbsp;</td>
      <td align="center">&nbsp;</td>
    </tr>
  </tbody>
</table>

### 3.2.2 Bellman Evaluation for Target Cell $(3, 3)$
We examine state $s = (3, 3)$, which is situated directly to the left of the $+1.0$ goal state. At iteration $k = 0$, all non-terminal cell utilities are $0$, while terminal states have their fixed payoffs.

The agent evaluates the expected future utility for each of the four possible actions $a \in \\{\text{Up}, \text{Left}, \text{Down}, \text{Right}\\}$:

#### 1. Action $a = \text{Up}$
* $80\%$ chance of moving Up (North): Hits the northern perimeter wall and bounces back into $(3, 3)$. Utility is $U_0(3, 3) = 0$.
* $10\%$ chance of veering Left (West): Moves into $(2, 3)$. Utility is $U_0(2, 3) = 0$.
* $10\%$ chance of veering Right (East): Reaches the goal state $(4, 3)$. Utility is $U(4, 3) = +1.0$.

$$\sum\limits_{s'} P(s' \mid (3, 3), \text{Up}) U_0(s') = (0.80 \cdot 0) + (0.10 \cdot 0) + (0.10 \cdot 1.0) = 0.10$$

#### 2. Action $a = \text{Left}$
* $80\%$ chance of moving Left (West): Moves into $(2, 3)$. Utility is $U_0(2, 3) = 0$.
* $10\%$ chance of veering Left (South): Moves into $(3, 2)$. Utility is $U_0(3, 2) = 0$.
* $10\%$ chance of veering Right (North): Hits the northern wall and bounces back to $(3, 3)$. Utility is $U_0(3, 3) = 0$.

$$\sum\limits_{s'} P(s' \mid (3, 3), \text{Left}) U_0(s') = (0.80 \cdot 0) + (0.10 \cdot 0) + (0.10 \cdot 0) = 0.00$$

#### 3. Action $a = \text{Down}$
* $80\%$ chance of moving Down (South): Moves into $(3, 2)$. Utility is $U_0(3, 2) = 0$.
* $10\%$ chance of veering Left (East): Moves directly from $(3, 3)$ into the goal state $(4, 3)$. Utility is $U(4, 3) = +1.0$.
* $10\%$ chance of veering Right (West): Moves into $(2, 3)$. Utility is $U_0(2, 3) = 0$.

$$\sum\limits_{s'} P(s' \mid (3, 3), \text{Down}) U_0(s') = (0.80 \cdot 0) + (0.10 \cdot 1.0) + (0.10 \cdot 0) = 0.10$$

#### 4. Action $a = \text{Right}$
* $80\%$ chance of moving Right (East): Moves directly into the goal state $(4, 3)$. Utility is $U(4, 3) = +1.0$.
* $10\%$ chance of veering Left (North): Hits the northern wall and bounces back to $(3, 3)$. Utility is $U_0(3, 3) = 0$.
* $10\%$ chance of veering Right (South): Moves into $(3, 2)$. Utility is $U_0(3, 2) = 0$.

$$\sum\limits_{s'} P(s' \mid (3, 3), \text{Right}) U_0(s') = (0.80 \cdot 1.0) + (0.10 \cdot 0) + (0.10 \cdot 0) = 0.80$$

### 3.2.3 Maximization and Updated State Utility
The agent determines the maximum expected future utility across all candidate actions:

$$\max\limits_{a \in A} \sum\limits_{s'} P(s' \mid (3, 3), a) U_0(s') = \max(0.10, 0.00, 0.10, 0.80) = 0.80$$

Applying the complete Bellman update:

$$
\begin{alignat*}{4}
&& U_1(3, 3) &= R(3, 3) + \gamma \max\limits_{a \in A} \sum\limits_{s'} P(s' \mid (3, 3), a) U_0(s') && \\
&& &= -0.04 + 0.90 \cdot 0.80 && \text{Substitute } R(3,3) = -0.04, \gamma = 0.90, \max = 0.80 \\
&& &= -0.04 + 0.72 && \text{Perform multiplication} \\
&& &= 0.68 && \text{Calculated first-iteration utility} \\
\end{alignat*}
$$

While this manual trace illustrates the Bellman update for the single target cell $(3, 3)$, a complete iteration of the Value Iteration algorithm computes this update across all available non-terminal states $\forall s \in S \setminus \\{(4, 3), (4, 2)\\}$. During this initial sweep ($k = 1$), state $(3, 3)$ receives an updated utility estimate of $U_1(3, 3) = 0.68$, while distant states remain at $-0.04$. The algorithm repeatedly sweeps through every non-terminal state in subsequent iterations ($k = 2, 3, \dots$), allowing utility values to propagate outward through neighboring cells until the global utility vector $\overrightarrow{U}$ converges within the error threshold ($\delta \le \theta$) [see `Section 3.3.1`]. Upon reaching full equilibrium, the optimal utility $U^*(3, 3)$ converges to approximately $0.918$.

## 3.3 The Value Iteration Algorithm

Value Iteration operationalizes the Bellman update into an iterative dynamic programming algorithm that computes the optimal utility values across all states.

### 3.3.1 Algorithmic Structure and Pseudocode
The algorithm maintains two utility vectors:
* $\overrightarrow{U}$: Stores the utilities from the previous iteration.
* $\overrightarrow{U}'$: Stores the newly computed utilities for the current iteration.
* $\delta$: Tracks the maximum absolute change in utility across all states during the current sweep.
* $\theta$: A predetermined error tolerance threshold that serves as the stopping condition.

```mermaid
graph TD
    Start([Initialize utility vectors to 0, specify error threshold theta]) --> LoopStart[Start Iteration Sweep]
    LoopStart --> CopyVec["Copy U_prime to U, reset delta to 0"]
    CopyVec --> ForEachState[For each state s in S]
    ForEachState --> BellmanUpdate["Compute U_prime(s) via Bellman Equation"]
    BellmanUpdate --> TrackDelta["delta = max(delta, abs(U_prime(s) - U(s)))"]
    TrackDelta --> CheckAllStates{All states updated?}
    CheckAllStates -- No --> ForEachState
    CheckAllStates -- Yes --> CheckConvergence{delta &le; theta ?}
    CheckConvergence -- No --> LoopStart
    CheckConvergence -- Yes --> Terminate([Return converged utility vector U])
```

#### Algorithmic Specification

```python
def value_iteration(mdp, theta):
    # mdp: (states S, actions A, transition P, reward R, discount gamma)
    # theta: maximum allowable error threshold
    
    # Initialize utility vectors to zero
    U = {s: 0.0 for s in mdp.S}
    U_prime = {s: 0.0 for s in mdp.S}
    
    while True:
        U = U_prime.copy()
        delta = 0.0
        
        for s in mdp.S:
            if s in mdp.terminals:
                U_prime[s] = mdp.R(s)
                continue
                
            # Compute expected utility for each candidate action
            action_values = []
            for a in mdp.A:
                expected_utility = sum(
                    mdp.P(s_next, s, a) * U[s_next] 
                    for s_next in mdp.S
                )
                action_values.append(expected_utility)
                
            # Bellman update
            U_prime[s] = mdp.R(s) + mdp.gamma * max(action_values)
            
            # Track maximum change across all states
            delta = max(delta, abs(U_prime[s] - U[s]))
            
        # Termination check
        if delta <= theta:
            return U_prime
```

### 3.3.2 Utility Propagation Dynamics
The progression of Value Iteration exhibits distinct behavioral phases:
1. **Initial Step Costs**: In early sweeps, non-terminal cells far from the goal accumulate negative living rewards (e.g., $-0.04$), causing their initial utilities to dip below zero.
2. **Terminal Propagation Wavefront**: As iterations proceed, the large positive payoff from the goal $(+1.0)$ propagates outward to adjacent states like $(3, 3)$, then $(2, 3)$ and $(3, 2)$, expanding through the state space like a wavefront.
3. **Equilibrium**: Eventually, the balance between incoming discounted future payoffs and cumulative step costs stabilizes, satisfying $U(s) \approx R(s) + \gamma \max\limits_{a} \sum\limits_{s'} P(s' \mid s, a) U(s')$.

### 3.3.3 Policy Loss and Utility Error Bounds
While Value Iteration outputs utility values, the ultimate objective is to extract the optimal decision policy:

$$\pi(s) = \arg\max\limits_{a \in A} \sum\limits_{s'} P(s' \mid s, a) U(s')$$

The algorithm does not need to compute utilities to infinite precision. What matters is **policy stability**: the utility estimates only need to be accurate enough to preserve the relative ranking between actions.

#### Stopping Criteria and Bound Guarantees
If the algorithm terminates when the maximum utility change across all states satisfies:

$$\delta \le \theta = \epsilon \dfrac{1 - \gamma}{\gamma}$$

then the computed utility vector $\overrightarrow{U}$ is guaranteed to be within $\epsilon$ of the true optimal utility vector $\overrightarrow{U}^*$ under the infinity norm(largest absolute value among all components):

$$\lVert \overrightarrow{U} - \overrightarrow{U}^*\rVert_\infty \le \epsilon$$

Furthermore, the **Policy Loss**—defined as the maximum utility penalty incurred by executing the greedy policy $\pi$ derived from $\overrightarrow{U}$ instead of the true optimal policy $\pi^*$—is strictly bounded:

$$\lVert U^\pi - U^*\rVert_\infty \le \dfrac{2 \epsilon \gamma}{1 - \gamma}$$

# 4. Policy Iteration

In sequential decision-making under uncertainty, our primary goal is to find an optimal policy $\pi^\*$ that directs an agent's actions across all states. While Value Iteration approaches this objective indirectly by computing the precise numerical equilibrium utilities $\overrightarrow{U}^*$ of all states, **Policy Iteration** manipulates policies directly. By decoupling the search into alternating stages of evaluation and greedy improvement, Policy Iteration often converges to the optimal decision rule in significantly fewer iterations.

## 4.1 Motivation: Value Space vs. Policy Space

To understand why Policy Iteration is developed, we examine the computational inefficiencies inherent in Value Iteration and compare how the two algorithms navigate their respective solution spaces.

### 4.1.1 The Computational Bottleneck of Value Iteration
In Value Iteration, the algorithm updates real-valued state utilities $\overrightarrow{U}_k$ in a continuous value space $\mathbb{R}^{|S|}$. A fundamental practical observation in Markov Decision Processes is:

$\pi(s) = \underset{a \in A}{\text{argmax}}\\; \sum\limits_{s'} P(s' \mid s, a) U_k(s')$

* **Early Policy Convergence**: The policy $\pi(s) = \underset{a \in A}{\text{argmax}}\\; \sum\limits_{s'} P(s' \mid s, a) U_k(s')$ frequently stabilizes and becomes strictly optimal long before the numerical utilities $U_k(s)$ converge within the strict tolerance threshold $\theta = \epsilon \dfrac{1 - \gamma}{\gamma}$.
* **Redundant Numerical Precision**: Value Iteration spends the vast majority of its computational cycles making minuscule fractional adjustments to utility values (e.g., from $0.9175$ to $0.9180$) to satisfy the contraction stopping condition $\delta \le \theta$. However, these subtle utility shifts do not change the ranking of actions; the best discrete action at each state remains unchanged.

If our ultimate objective is the discrete policy $\pi^\*(s)$ rather than the exact floating-point utilities $U^\*(s)$, continuously updating utilities across dozens or hundreds of sweeps represents unnecessary computation.

### 4.1.2 Contrasting Solution Paradigms
The two algorithms operate over fundamentally different mathematical spaces:

* **Value Iteration (Operating in Value Space $\mathbb{R}^{|S|}$)**:
  * Iterates over a continuous, infinite space of utility vectors.
  * Output: Converged optimal utility vector $\overrightarrow{U}^*$.
  * Post-Processing: Requires an explicit, final policy extraction pass using $\text{argmax}$ across all actions to obtain the optimal policy $\pi^*$.
* **Policy Iteration (Operating in Policy Space $A^{|S|}$)**:
  * Iterates directly over the discrete, finite space of valid policies.
  * Output: Directly returns the optimal policy vector $\overrightarrow{\pi}^*$ without post-processing.
  * Core Premise: Instead of nudging utilities toward equilibrium one small Bellman step at a time, Policy Iteration completely evaluates a fixed policy, immediately updates all actions to their greedy choices, and repeats.

## 4.2 The Alternating Policy Iteration Framework

Policy Iteration solves the MDP by alternating between two complementary phases until the policy ceases to change.

### 4.2.1 Conceptual Flow
The algorithm executes a cyclical feedback loop:

1. **Initialization**: Select an arbitrary initial policy $\pi_0$ (e.g., choose a random valid action for every state).
2. **Policy Evaluation**: Calculate the exact utilities $\overrightarrow{U}_i = \overrightarrow{U}^{\pi_i}$ that would result if the agent permanently executed the fixed policy $\pi_i$.
3. **Policy Improvement**: Using the newly computed utilities $\overrightarrow{U}_i$, perform a 1-step lookahead at every state to determine whether selecting an alternative action yields a higher expected utility. Construct an improved policy $\pi\_{i+1}$.
4. **Termination Check**: If $\pi_{i+1} = \pi_i$ for all states, the policy has stabilized at the global optimum $\pi^*$. The algorithm terminates. Otherwise, set $i \leftarrow i + 1$ and return to Phase 1.

### 4.2.2 Algorithmic Flowchart

```mermaid
graph TD
    Start([Initialize Policy &pi; arbitrarily]) --> Eval[Phase 1: Policy Evaluation<br>Compute exact utilities U for current &pi;]
    Eval --> SetFlag["unchanged &larr; true"]
    SetFlag --> LoopStates[For each state s in S]
    LoopStates --> ArgMax["a* &larr; argmax &Sigma; P s'|s, a U s'"]
    ArgMax --> CheckAction{"a* &ne; &pi;(s) ?"}
    CheckAction -- Yes --> UpdatePolicy["&pi;(s) &larr; a*<br>unchanged &larr; false"]
    CheckAction -- No --> CheckAllDone{All states evaluated?}
    UpdatePolicy --> CheckAllDone
    CheckAllDone -- No --> LoopStates
    CheckAllDone -- Yes --> CheckStable{"unchanged == true ?"}
    CheckStable -- No --> Eval
    CheckStable -- Yes --> Terminate([Return Optimal Policy &pi;*])
```

## 4.3 Phase 1: Policy Evaluation

The purpose of Policy Evaluation is to compute the exact utility $U_i(s)$ for every state $s \in S$ under the assumption that the agent follows policy $\pi_i$ indefinitely. Because the policy is fixed, the action at each state is predetermined, which eliminates the non-linear $\max$ operator and reduces the evaluation problem to solving a set of simultaneous linear equations. In practice, Policy Evaluation can be solved using two distinct computational paradigms:

1. **Direct Matrix Inversion / Linear Algebra**: Formulating the state dependencies as a linear system $(\mathbf{I} - \gamma \mathbf{P}_{\pi_i}) \overrightarrow{U}_i = \overrightarrow{R}$ and solving it directly in a single step via matrix inversion or Gaussian elimination.
2. **Iterative Dynamic Programming**: Starting from an initial baseline estimate and repeatedly applying simplified, linear Bellman policy updates until state utilities converge within a numerical tolerance threshold.

### 4.3.1 Eliminating the Non-Linear Maximization Operator
In the standard Bellman Optimality Equation used in Value Iteration, the $\max$ operator over all available actions introduces a non-linear piecewise dependency:

$$U(s) = R(s) + \gamma \max\limits_{a \in A} \sum\limits_{s'} P(s' \mid s, a) U(s')$$

In Policy Evaluation, the action at state $s$ is fixed and predetermined by the policy: $a = \pi_i(s)$. Because there is no choice of action to maximize over, the non-linear $\max$ operator disappears completely:

$$U_i(s) = R(s) + \gamma \sum\limits_{s'} P(s' \mid s, \pi_i(s)) U_i(s')$$

This simplified equation is strictly **linear** in the unknown state utilities $U_i(s')$.

### 4.3.2 Linear System Representation
For an environment with $n$ states, fixing the policy yields a system of $n$ linear equations with $n$ unknowns.

We can express this system compactly in matrix-vector notation. Let:
* $\overrightarrow{U}_i \in \mathbb{R}^n$ be the column vector of state utilities: $\overrightarrow{U}_i = [U_i(s_1), U_i(s_2), \dots, U_i(s_n)]^T$.
* $\overrightarrow{R} \in \mathbb{R}^n$ be the column vector of state rewards: $\overrightarrow{R} = [R(s_1), R(s_2), \dots, R(s_n)]^T$.
* $\mathbf{P}_{\pi_i} \in \mathbb{R}^{n \times n}$ be the state transition probability matrix induced by policy $\pi_i$, where entry $(j, k)$ is $P(s_k \mid s_j, \pi_i(s_j))$.
* $\mathbf{I} \in \mathbb{R}^{n \times n}$ be the $n \times n$ identity matrix.

The system of linear equations is formulated as:

$$\overrightarrow{U}_i = \overrightarrow{R} + \gamma \mathbf{P}_{\pi_i} \overrightarrow{U}_i$$

Rearranging the terms to isolate $\overrightarrow{U}_i$:

$$
\begin{alignat*}{4}
&& \overrightarrow{U}_i - \gamma \mathbf{P}_{\pi_i} \overrightarrow{U}_i &= \overrightarrow{R} && \text{Subtract } \gamma \mathbf{P}_{\pi_i} \overrightarrow{U}_i \text{ from both sides} \\
&& (\mathbf{I} - \gamma \mathbf{P}_{\pi_i}) \overrightarrow{U}_i &= \overrightarrow{R} && \text{Factor out utility vector } \overrightarrow{U}_i \\
&& \overrightarrow{U}_i &= (\mathbf{I} - \gamma \mathbf{P}_{\pi_i})^{-1} \overrightarrow{R} && \text{Multiply by matrix inverse } (\mathbf{I} - \gamma \mathbf{P}_{\pi_i})^{-1} \\
\end{alignat*}
$$

#### Linear Algebra Properties and Complexity
1. **Invertibility Guarantee**: Because $\mathbf{P}\_{\pi_i}$ is a row-stochastic matrix (all row sums equal $1$, so its spectral radius $\rho(\mathbf{P}\_{\pi_i}) \le 1$) and the discount factor satisfies $0 \le \gamma < 1$, the matrix $(\mathbf{I} - \gamma \mathbf{P}_{\pi_i})$ is strictly diagonally dominant and guaranteed to be non-singular and invertible.
2. **Computational Cost**: Solving an $n \times n$ linear system via exact Gaussian elimination or matrix inversion requires $O(n^3)$ floating-point operations. For moderate state spaces, this direct linear solve is very fast and yields exact utilities in a single step.

### 4.3.3 Numerical Example on the Grid World
To see how a specific linear equation is formulated, consider the canonical grid world with living reward $R(s) = -0.04$ and discount factor $\gamma = 0.90$.

Suppose our current policy at starting cell $(1, 1)$ specifies moving Up:
$$\pi_i(1, 1) = \text{Up}$$

Under the transition model for intended action Up:
* $80\%$ chance of moving Up into $(1, 2)$.
* $10\%$ chance of veering Left (West): hits the western boundary wall and bounces back into $(1, 1)$.
* $10\%$ chance of veering Right (East): moves into $(2, 1)$.

Applying the linear policy evaluation equation for state $(1, 1)$:

$$U_i(1, 1) = R(1, 1) + \gamma \sum\limits_{s'} P(s' \mid (1, 1), \text{Up}) U_i(s')$$

Substituting the known numerical probabilities and parameters:

$$U_i(1, 1) = -0.04 + 0.90 \left[ 0.80 \cdot U_i(1, 2) + 0.10 \cdot U_i(1, 1) + 0.10 \cdot U_i(2, 1) \right]$$

Expanding and collecting like terms for $U_i(1, 1)$:

$$
\begin{alignat*}{4}
&& U_i(1, 1) &= -0.04 + 0.72 \, U_i(1, 2) + 0.09 \, U_i(1, 1) + 0.09 \, U_i(2, 1) && \text{Distribute } \gamma = 0.90 \\
&& U_i(1, 1) - 0.09 \, U_i(1, 1) - 0.72 \, U_i(1, 2) - 0.09 \, U_i(2, 1) &= -0.04 && \text{Move all utility variables to left side} \\
&& 0.91 \, U_i(1, 1) - 0.72 \, U_i(1, 2) - 0.09 \, U_i(2, 1) &= -0.04 && \text{Combine coefficients for } U_i(1, 1) \\
\end{alignat*}
$$

$$
\begin{alignat*}{4}
&& U_i(1, 1) &= -0.04 + 0.72 \\, U_i(1, 2) + 0.09 \\, U_i(1, 1) + 0.09 \\, U_i(2, 1) && \text{Distribute } \gamma = 0.90 \\
&& U_i(1, 1) - 0.09 \\, U_i(1, 1) - 0.72 \\, U_i(1, 2) - 0.09 \\, U_i(2, 1) &= -0.04 && \text{Move all utility variables to left side} \\
&& 0.91 \\, U_i(1, 1) - 0.72 \\, U_i(1, 2) - 0.09 \\, U_i(2, 1) &= -0.04 && \text{Combine coefficients for } U_i(1, 1) \\
\end{alignat*}
$$


This equation forms one individual row in the global linear system $(\mathbf{I} - \gamma \mathbf{P}_{\pi_i}) \overrightarrow{U}_i = \overrightarrow{R}$. When combined across all non-terminal states, the resulting linear system is solved simultaneously to determine the exact utilities of all states under policy $\pi_i$.

### 4.3.4 Iterative Policy Evaluation (Dynamic Programming Approach)

While Subsection 4.3.2 formulates policy evaluation as a direct linear system $(\mathbf{I} - \gamma \mathbf{P}_{\pi_i}) \overrightarrow{U}_i = \overrightarrow{R}$, policy evaluation can also be executed iteratively using dynamic programming.

#### 4.3.4.1 Motivation: Scaling Beyond Exact Matrix Inversion
Solving an $n \times n$ system of linear equations via exact Gaussian elimination or matrix inversion requires $O(n^3)$ floating-point operations and $O(n^2)$ memory storage to represent the transition matrix $\mathbf{P}_{\pi_i}$. For environments with tens of thousands of states, computing an exact matrix inverse on every iteration of Policy Iteration is computationally prohibitive.

Iterative Policy Evaluation replaces direct matrix inversion with an iterative relaxation scheme that scales efficiently with the number of states and transitions.

#### 4.3.4.2 The Iterative Bellman Update for a Fixed Policy
Instead of solving all $n$ equations simultaneously, Iterative Policy Evaluation converts the Bellman policy equation into an iterative assignment operator. Starting from an initial utility estimate vector $\overrightarrow{U}^{(0)}$ (typically initialized to zero for all states), the algorithm generates successive approximations $\overrightarrow{U}^{(1)}, \overrightarrow{U}^{(2)}, \dots$:

$$U^{(k+1)}(s) = R(s) + \gamma \sum\limits_{s'} P(s' \mid s, \pi_i(s)) U^{(k)}(s')$$

This update exhibits key computational characteristics:
* **Absence of Non-Linear Maximization**: Unlike Value Iteration, which evaluates all candidate actions via $\max\limits_{a \in A}$, the action $a = \pi_i(s)$ in policy evaluation is predetermined by the fixed policy $\pi_i$. The computation for each state is a simple expected value sum over successor states $s'$.
* **Local Sparse Computation**: For environments where transitions are sparse (such as a grid world where an agent can only transition to at most 4 neighboring cells), computing $U^{(k+1)}(s)$ requires only $O(1)$ operations per state, resulting in an overall sweep complexity of $O(n)$ per iteration rather than $O(n^3)$.

#### 4.3.4.3 Algorithmic Execution and Convergence
Iterative policy evaluation operates through sequential sweeps across all non-terminal states $s \in S$:

```mermaid
graph TD
    Init["Initialize U^(0)(s) = 0 for all s in S"] --> Sweep["Start Sweep k + 1"]
    Sweep --> Update["For each state s in S:<br>Compute U^(k+1)(s) using fixed action pi_i(s)"]
    Update --> Delta["Track maximum shift:<br>&Delta; &larr; max |U^(k+1)(s) - U^(k)(s)|"]
    Delta --> Check{"&Delta; &le; &theta; ?"}
    Check -- No --> Sweep
    Check -- Yes --> Converged["Return evaluated utility vector U_i"]
```

The iterative process terminates when the maximum change across all states between consecutive sweeps falls below a predefined numerical tolerance threshold $\theta$:

$$\max\limits_{s \in S} |U^{(k+1)}(s) - U^{(k)}(s)| \le \theta$$

Upon reaching this condition, the final vector $\overrightarrow{U}^{(k+1)}$ is accepted as the evaluated utility vector $\overrightarrow{U}_i$ for policy $\pi_i$ and passed to Phase 2 (Policy Improvement).

#### 4.3.4.4 Practical Trade-Off and Foundation for Modified Policy Iteration
The distinction between direct matrix inversion and iterative policy evaluation highlights a fundamental practical trade-off:

| Dimension | Exact Linear Inversion (Subsection 4.3.2) | Iterative Policy Evaluation |
| :--- | :--- | :--- |
| **Solving Method** | Direct linear algebra ($(\mathbf{I} - \gamma \mathbf{P}_{\pi_i})^{-1} \overrightarrow{R}$) | Repeated dynamic programming sweeps |
| **Time Complexity** | $O(n^3)$ operations | $O(k \cdot \lvert S \rvert \cdot \lvert S' \rvert)$ operations for $k$ sweeps |
| **Memory Complexity** | $O(n^2)$ to store the transition matrix $\mathbf{P}$ | $O(n)$ to store current utility vectors |
| **Stopping Condition** | Exact single-step analytical solve | Stops when $\max\limits_{s} \lvert U^{(k+1)}(s) - U^{(k)}(s) \rvert \le \theta$ |
| **Suitability** | Small state spaces ($n \le 1000$) | Large or sparse state spaces |

Furthermore, Iterative Policy Evaluation provides the foundation for **Modified Policy Iteration** (Subsection 4.5.3). In practice, it is often unnecessary to iterate until full numerical convergence ($\Delta \le \theta$). Executing a small, fixed number $m$ of iterative sweeps (e.g., $m = 5$ or $10$) frequently provides utility estimates that are sufficiently accurate to identify the optimal policy updates in Phase 2, saving substantial computational time.


## 4.4 Phase 2: Policy Improvement

Once Phase 1 produces the utility vector $\overrightarrow{U}_i$ for policy $\pi_i$, **Policy Improvement** determines whether the agent can do better by altering its action choices.

### 4.4.1 One-Step Lookahead and Policy Extraction
For each state $s \in S$, the agent tests all candidate actions $a \in A$ using a 1-step lookahead against the current utility landscape:

$$\pi_{i+1}(s) = \underset{a \in A}{\text{argmax}}\\; \sum\limits_{s'} P(s' \mid s, a) U_i(s')$$

#### Understanding the $\arg\max$ Operator
It is essential to distinguish between $\max$ and $\text{argmax}$:
* $\max$ returns the **maximum numerical value** (a real number in $\mathbb{R}$).
* $\text{argmax}$ (arguments of the maxima) returns the **action** $a^* \in A$ that produces that maximum value.

Because Policy Iteration updates the decision rule itself, the output of the lookahead is assigned directly to the policy vector $\overrightarrow{\pi}_{i+1}$.

### 4.4.2 The Policy Improvement Theorem
Why are we guaranteed that the updated policy $\pi_{i+1}$ is at least as good as $\pi_i$?

The **Policy Improvement Theorem** states that if an action $a = \pi_{i+1}(s)$ satisfies:

$$\sum\limits_{s'} P(s' \mid s, \pi_{i+1}(s)) U^{\pi_i}(s') \ge \sum\limits_{s'} P(s' \mid s, \pi_i(s)) U^{\pi_i}(s'), \quad \forall s \in S$$

then the overall utility under the new policy is monotonically greater than or equal to the utility under the previous policy for every state:

$$U^{\pi_{i+1}}(s) \ge U^{\pi_i}(s), \quad \forall s \in S$$

Furthermore:
* **Strict Improvement**: If there is at least one state where a candidate action strictly outperforms the current policy's action, then $U^{\pi_{i+1}}(s) > U^{\pi_i}(s)$ for at least one state.
* **Optimality Condition**: If no state can find an action that improves upon $\pi_i(s)$, then the policy satisfies the Bellman optimality condition across all states simultaneously, proving that $\pi_i$ is an optimal policy $\pi^*$.

### 4.4.3 Tracking Stability via the `unchanged` Flag
To detect convergence programmatically, the algorithm uses a boolean variable `unchanged`:
1. At the beginning of each policy improvement pass, set `unchanged = true`.
2. As each state is updated:
   * If $\underset{a \in A}{\text{argmax}}\\; \sum\limits_{s'} P(s' \mid s, a) U_i(s') \ne \pi_i(s)$, assign the new action to $\pi_{i+1}(s)$ and toggle `unchanged = false`.
   * If the maximizing action matches $\pi_i(s)$, the policy at state $s$ remains unchanged.
3. If `unchanged` remains `true` after examining all states in $S$, no action was modified. The policy has converged, and the algorithm halts.

## 4.5 The Complete Policy Iteration Algorithm

Combining Policy Evaluation and Policy Improvement yields the complete Policy Iteration algorithm.

### 4.5.1 Algorithmic Specification and Pseudocode

```text
function POLICY-ITERATION(mdp) returns a policy
    inputs: mdp, an MDP with states S, actions A(s), transition model P(s' | s, a),
                 rewards R(s), discount factor gamma
    local variables: U, a vector of utilities for states in S, initially all 0
                     pi, a vector of actions indexed by state, initialized arbitrarily

    repeat
        // Step 1: Policy Evaluation
        U <- POLICY-EVALUATION(pi, U, mdp)

        // Step 2: Policy Improvement
        unchanged <- true
        for each state s in S do
            // Find the action that maximizes expected future utility under U
            a_best <- argmax_{a in A(s)} sum_{s'} P(s' | s, a) * U[s']

            // If a superior or different maximizing action is discovered
            if a_best != pi[s] then
                pi[s] <- a_best
                unchanged <- false
    until unchanged == true

    return pi
```

### 4.5.2 Finite Termination and Convergence Guarantee
Policy Iteration exhibits a powerful mathematical convergence property that sets it apart from Value Iteration: **exact convergence in a finite number of iterations**.

1. **Finite Policy Space**: For an MDP with $|S|$ states and $|A|$ actions per state, the total number of distinct deterministic policies is finite, bounded by $|A|^{|S|}$.
2. **Monotonic Improvement**: By the Policy Improvement Theorem, each iteration produces a strictly superior policy ($U^{\pi_{i+1}} > U^{\pi_i}$) unless the policy is already optimal.
3. **No Cycling**: Because utilities strictly increase with each update, the algorithm can never revisit a previously evaluated sub-optimal policy.
4. **Finite Termination**: Since there are only finitely many policies and no policy can be visited twice, the algorithm **must terminate in a finite number of iterations** at the globally optimal policy $\pi^*$.

In practice, Policy Iteration typically converges in remarkably few iterations (often under 10 iterations, even for problems where Value Iteration requires dozens of sweeps).

### 4.5.3 Approximate / Modified Policy Iteration
While Policy Iteration converges in few policy iterations, performing exact Policy Evaluation via matrix inversion becomes computationally prohibitive when the state space $|S|$ is large ($O(|S|^3)$ per iteration).

To resolve this bottleneck, **Modified Policy Iteration** (or **Truncated Policy Iteration**) replaces exact matrix inversion with an iterative approximation:
* Instead of solving $(\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1} \overrightarrow{R}$ exactly, execute a small, fixed number $m$ of simplified iterative Bellman updates (without $\max$):

  $$U^{(k+1)}(s) \leftarrow R(s) + \gamma \sum\limits_{s'} P(s' \mid s, \pi(s)) U^{(k)}(s'), \quad k = 1, 2, \dots, m$$

* Once utilities are roughly estimated over $m$ steps, immediately proceed to the Policy Improvement step.

Modified Policy Iteration strikes an effective computational balance, combining the rapid policy-space convergence of Policy Iteration with the cheap per-step cost of Value Iteration.

## 4.6 Comprehensive Comparison: Value Iteration vs. Policy Iteration

The table below summarizes the key operational and theoretical trade-offs between Value Iteration and Policy Iteration:

| Evaluation Dimension | Value Iteration | Policy Iteration |
| :--- | :--- | :--- |
| **Primary Variable Updated** | State Utilities $\overrightarrow{U}(s) \in \mathbb{R}^{\lvert S \rvert}$ | Action Policies $\overrightarrow{\pi}(s) \in A^{\lvert S \rvert}$ |
| **Mathematical Nature of Step** | Non-linear system (contains piecewise $\max$ operator) | Alternates: Linear system solve (no $\max$) followed by $\text{argmax}$ lookahead |
| **Per-Iteration Computational Cost** | $O(\lvert S \rvert^2 \cdot \lvert A \rvert)$ per sweep (fast and simple) | $O(\lvert S \rvert^3)$ for exact evaluation, or $O(m \cdot \lvert S \rvert^2)$ for modified evaluation |
| **Total Iterations to Convergence** | Higher (requires many sweeps for utilities to reach numerical $\epsilon$-tolerance) | Extremely low (frequently converges in fewer than $10$ iterations) |
| **Termination Criterion** | Bounded utility shift: $\delta \le \theta = \epsilon \dfrac{1 - \gamma}{\gamma}$ | Discrete policy stability: `unchanged == true` |
| **Convergence Guarantee** | Asymptotic geometric convergence to $\overrightarrow{U}^*$ via Banach fixed-point theorem | Exact termination at optimal policy $\pi^*$ in a finite number of steps |
| **Final Output** | Utility vector $\overrightarrow{U}^\*$ (requires post-processing to extract $\pi^\*$) | Optimal policy vector $\overrightarrow{\pi}^*$ (directly executable by agent) |
| **Best Practical Domain** | Large state spaces where solving linear systems is too expensive and $O(\lvert S \rvert^2)$ sweeps are preferred | Small-to-medium state spaces where policy stability is reached rapidly, or using modified evaluation |
