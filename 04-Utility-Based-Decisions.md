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
$$A = \{\text{Up}, \text{Down}, \text{Left}, \text{Right}\}$$

The transition model is stochastic rather than deterministic. When the agent attempts an action:
* **Intended Direction**: The agent successfully moves in the commanded direction with probability $0.80$ ($80\%$).
* **Left Divergence**: The agent veers $90^\circ$ to the left of the intended direction with probability $0.10$ ($10\%$).
* **Right Divergence**: The agent veers $90^\circ$ to the right of the intended direction with probability $0.10$ ($10\%$).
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

In the $4 \times 3$ grid, if the agent arrives at cell $(1, 3)$, the transition probability of moving into $(2, 3)$ under action $\text{Right}$ is identically $0.80$, regardless of whether the agent took a direct two-step path from $(1, 1)$ or wandered through multiple cycles. Path history is discarded because the state description is conditionally complete.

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

