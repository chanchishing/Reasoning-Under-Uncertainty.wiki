# 1. The Most Likely State Sequence and the Viterbi Algorithm

## 1.1 Motivation and Context within Temporal Inference

### 1.1.1 Limitations of Pointwise Marginal Inference (Filtering/Smoothing) vs. Joint Path Decoding
In Modules 3a and 3b, we examined three fundamental temporal probabilistic inference tasks:
1. **Filtering (Tracking the Present)**: Computing the marginal distribution over the current state given evidence accumulated up to the present moment, $P(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t})$.
2. **Prediction (Forecasting the Future)**: Computing the marginal distribution over a future state given evidence only up to the present, $P(\overrightarrow{X}\_{t+h} \mid \overrightarrow{e}\_{1:t})$ for $h > 0$.
3. **Smoothing (Hindsight over the Past)**: Computing the retrospective marginal distribution over a past state given all evidence up to the current horizon, $P(\overrightarrow{X}_k \mid \overrightarrow{e}\_{1:t})$ for $0 \le k < t$.

All three algorithms are **marginal inference** methods. They sum out (marginalize) all intermediate and alternative state variables to evaluate the probability of a single state variable at a specific time index $k$.

However, in many critical artificial intelligence applications, an agent does not seek isolated marginal probabilities at disconnected time slices. Instead, the agent requires the single **most likely coherent trajectory or sequence of states** over time:

$$\overrightarrow{x}_{1:t}^* = \underset{\overrightarrow{x}\_{1:t}}{\text{argmax}} \\; P(\overrightarrow{x}\_{1:t} \mid \overrightarrow{e}_{1:t}) = \underset{x_1, x_2, \dots, x_t}{\text{argmax}} \\; P(x_1, x_2, \dots, x_t \mid \overrightarrow{e}\_{1:t})$$

#### Why Pointwise Marginal Maximization Fails (The Incoherence Problem)
A naive approach might attempt to find the optimal sequence by running smoothing or filtering independently at each time step $k \in \{1, 2, \dots, t\}$, selecting the locally maximal state at each slice:


$$\hat{x}_k = \underset{x_k}{\text{argmax}}\\;P(X_k = x_k \mid \overrightarrow{e}_{1:t}) \quad \text{for each } k \in \{1, 2, \dots, t\}$$

This pointwise marginal maximization strategy suffers from a severe conceptual flaw: **the concatenated sequence of locally maximal states $(\hat{x}_1, \hat{x}_2, \dots, \hat{x}_t)$ may form an improbable or even physically impossible path.**

Consider a simple two-state system with states $A$ and $B$, where physical transition dynamics dictate that state $A$ can never transition to state $A$ (i.e., $P(X_2 = A \mid X_1 = A) = 0$). Suppose evidence yields the following smoothed marginals at individual time steps:
* At time $t=1$: $P(X_1 = A \mid \overrightarrow{e}\_{1:2}) = 0.51$, $P(X_1 = B \mid \overrightarrow{e}\_{1:2}) = 0.49 \implies \hat{x}_1 = A$
* At time $t=2$: $P(X_2 = A \mid \overrightarrow{e}\_{1:2}) = 0.51$, $P(X_2 = B \mid \overrightarrow{e}\_{1:2}) = 0.49 \implies \hat{x}_2 = A$

Concatenating the locally optimal marginal states yields the proposed sequence $(A, A)$. Yet the joint probability of this sequence is identically zero because the transition is physically forbidden:

$$P(X_1 = A, X_2 = A, \overrightarrow{e}_{1:2}) = P(X_1 = A) P(e_1 \mid A) \cdot P(X_2 = A \mid X_1 = A) \cdot P(e_2 \mid A) = 0$$

Pointwise marginalization averages over all possible historical and future branches via summation, which obscures the sequential dependencies between adjacent states. To guarantee that a reconstructed sequence is globally consistent, physically admissible, and jointly optimal, we must solve the **joint Maximum A Posteriori (MAP) path decoding problem**.

```mermaid
graph TD
    QueryGoal["Temporal Inference Goal"] --> MarginalBranch["Marginal Inference<br/>(Sum-Product)"]
    QueryGoal --> JointBranch["Joint Path Decoding<br/>(Max-Product)"]

    MarginalBranch --> TaskFilter["Filtering: P(X_t | e_1:t)<br/>Track Current State"]
    MarginalBranch --> TaskPred["Prediction: P(X_t+h | e_1:t)<br/>Forecast Future State"]
    MarginalBranch --> TaskSmooth["Smoothing: P(X_k | e_1:t)<br/>Retrospective State Belief"]

    JointBranch --> TaskViterbi["Most Likely Explanation (MAP):<br/>argmax P(x_1:t | e_1:t)<br/>Viterbi Algorithm"]
```

### 1.1.2 Motivating Example: The Umbrella World Sequence Query
In the classic Umbrella Security Guard domain introduced in Module 3a, an underground security guard observes whether the facility director carries an umbrella each day. Consider a 5-day horizon where the observed evidence stream is:
* Day 1: Umbrella observed ($U_1 = u_1$)
* Day 2: Umbrella observed ($U_2 = u_2$)
* Day 3: No umbrella observed ($U_3 = \neg u_3$)
* Day 4: Umbrella observed ($U_4 = u_4$)
* Day 5: Umbrella observed ($U_5 = u_5$)

The guard asks: **What is the most likely 5-day sequence of weather outside to explain these observations?**

Two competing hypotheses emerge:
1. **Hypothesis 1 (Persistent Rain)**: It rained continuously for all 5 days $(r_1, r_2, r_3, r_4, r_5)$, and the director simply forgot to bring an umbrella on Day 3 despite the rain.
2. **Hypothesis 2 (Mid-Week Clearing)**: It rained on Days 1 and 2, cleared up to sunshine on Day 3, and resumed raining on Days 4 and 5 $(r_1, r_2, \neg r_3, r_4, r_5)$.

Evaluating which narrative is globally superior requires weighing the weather's persistence inertia against the director's sensor false-negative rate over the entire joint sequence. Pointwise evaluation cannot resolve which full trajectory has the highest joint posterior probability. The Viterbi algorithm provides the exact, polynomial-time mathematical tool to answer this sequence query.

### 1.1.3 The Speech Processing Domain: "Ice Cream" vs. "I Scream"
While weather tracking illustrates the conceptual mechanics, sequence decoding is indispensable in automated speech processing and natural language understanding.

In acoustic speech recognition, an audio recording arrives as an acoustic pressure waveform. After framing and Fourier analysis, the evidence sequence $\overrightarrow{e}_{1:t}$ consists of acoustic feature vectors (such as Mel-Frequency Cepstral Coefficients, MFCCs) extracted across short time intervals.

Consider a speaker uttering a phrase that acoustically sounds like:
$$\text{/aɪ skriːm/}$$

The listener's speech recognition engine must determine the intended underlying word sequence:
* Did the speaker say **"ice cream"**?
* Or did the speaker say **"I scream"**?

Acoustically, the audio signals for these two word sequences are nearly indistinguishable:
$$P(\overrightarrow{e} \mid \text{"ice cream"}) \approx P(\overrightarrow{e} \mid \text{"I scream"})$$

To resolve this ambiguity, speech recognition systems integrate acoustic evidence with a **language model** (a Markov transition model encoding lexical syntax and word co-occurrence frequencies):
1. **Acoustic Sensor Model $P(\overrightarrow{e}_t \mid X_t)$**: Quantifies how closely the audio frame matches candidate phonemes or words.
2. **Language Transition Model $P(X_t \mid X\_{t-1})$**: Quantifies the grammatical likelihood of word transitions (for instance, the transition $P(\text{scream} \mid \text{I})$ vs. $P(\text{cream} \mid \text{ice}) $).
3. **Prior Model $P(X_1)$**: Quantifies the unconditioned baseline frequency of candidate starting words.

By combining the language model with acoustic sensor likelihoods across time, the Viterbi algorithm evaluates all candidate word trajectories and extracts the globally optimal linguistic interpretation.

## 1.2 Bayesian Network Foundations and Derivation of the Viterbi Recurrence

### 1.2.1 Maximum A Posteriori (MAP) State Sequence Problem Formulation
Let the unrolled temporal model encompass $t$ discrete time slices:
* Hidden state trajectory: $\overrightarrow{X}_{1:t} = (X_1, X_2, \dots, X_t)$, where each $X_k$ takes values from a finite state space $S = \{s_1, s_2, \dots, s_N\}$.
* Observed evidence sequence: $\overrightarrow{e}_{1:t} = (e_1, e_2, \dots, e_t)$.

The Maximum A Posteriori (MAP) sequence decoding objective is defined as:

$$\overrightarrow{x}\_{1:t}^* = \underset{x_1, x_2, \dots, x_t}{\text{argmax}}\\;P(x_1, x_2, \dots, x_t \mid \overrightarrow{e}\_{1:t})$$

By Bayes' Rule:

$$P(x_1, x_2, \dots, x_t \mid \overrightarrow{e}_{1:t}) = \dfrac{P(x_1, x_2, \dots, x_t, \overrightarrow{e}_{1:t})}{P(\overrightarrow{e}_{1:t})}$$

Because the evidence sequence $\overrightarrow{e}_{1:t}$ is fixed and observed, the denominator $P(\overrightarrow{e}\_{1:t})$ is a constant independent of the state trajectory $(x_1, \dots, x_t)$. Consequently, maximizing the conditional posterior probability is strictly equivalent to maximizing the full joint probability distribution:

$$\overrightarrow{x}\_{1:t}^* = \underset{x_1, x_2, \dots, x_t}{\text{argmax}}\\; P(x_1, x_2, \dots, x_t, \overrightarrow{e}_{1:t})$$

### 1.2.2 Bayes Net Joint Factorization and the Max-Product Principle
In Module 3a (Section 3.2.1), we established that the full joint distribution of an unrolled first-order temporal Bayesian Network factors into the product of the initial prior distribution, the first-order Markov transition distributions, and the sensor observation likelihoods:

$$P(x_1, x_2, \dots, x_t, \overrightarrow{e}_{1:t}) = P(x_1) P(e_1 \mid x_1) \prod\limits_{k=2}^t P(x_k \mid x_{k-1}) P(e_k \mid x_k)$$

#### The Combinatorial Explosion of Brute Force
A brute-force search over all possible trajectories would require evaluating the joint probability for every possible assignment of $(x_1, x_2, \dots, x_t)$. For a state space of cardinality $|S| = N$ across $t$ time steps:
* Number of distinct paths: $N^t$
* Computational complexity: $O(t \cdot N^t)$

For an alphabet of 50 phonemes across a 100-frame audio clip, $50^{100} \approx 7.89 \times 10^{169}$ candidate paths exist, a number far exceeding the atom count of the observable universe. Exact brute-force enumeration is computationally impossible.

#### The Principle of Optimality (Bellman's Principle)
Dynamic programming overcomes exponential complexity by exploiting the **optimal substructure** of the unrolled Bayesian Network causal chain:

$$\text{If the globally optimal path } \overrightarrow{x}_{1:t}^* \text{ passes through state } s_j \text{ at time } t, \text{ then its sub-path from time } 1 \text{ to } t-1 \text{ must be the optimal path ending in state } x_{t-1}^*.$$

Because state transitions depend strictly on the immediate predecessor (First-Order Markov Assumption) and observations depend strictly on the current state (Sensor Markov Assumption), the maximization operator distributes over products:

$$\max(a \cdot b, a \cdot c) = a \cdot \max(b, c) \quad \text{for } a \ge 0$$

This algebraic property allows us to push the maximization operators inward through the product terms, converting an intractable global combinatorial search into a sequence of local polynomial-time recursions.

### 1.2.3 Formal Derivation of the Viterbi Trellis Equation ($\delta_t$) via Dynamic Programming

To formalize the dynamic programming recursion, we define the **Viterbi trellis state variable** $\delta_t(j)$.

#### 1.2.3.1 Definition of $\delta_t(j)$ and the Base Step ($t = 1$)

For any time slice $t \ge 1$ and any candidate state $s_j \in S$, $\delta_t(j)$ represents the maximum joint probability of the most likely partial hidden state sequence $(x_1, x_2, \dots, x_{t-1})$ ending in state $X_t = s_j$, while accounting for all evidence observed from time $1$ up to time $t$:

$$\delta_t(j) = \max\limits_{x_1, x_2, \dots, x_{t-1}} P(x_1, x_2, \dots, x_{t-1}, X_t = s_j, \overrightarrow{e}_{1:t})$$

##### Base Step ($t = 1$)
At the initial time slice $t = 1$, no historical states exist to optimize over. By the product rule of probability:

$$\begin{alignat*}{4}
&&\delta_1(j) &= P(X_1 = s_j, e_1) && \text{Definition of } \delta_1(j) \text{ at } t=1 \\
&& &= P(X_1 = s_j) P(e_1 \mid X_1 = s_j) && \text{Product Rule of Probability} \\
\end{alignat*}$$

where $P(X_1 = s_j)$ is the prior probability of state $s_j$ and $P(e_1 \mid X_1 = s_j)$ is the initial sensor likelihood.

#### 1.2.3.2 Unrolled Bayesian Network Topology and Inductive Step Derivation ($t \ge 2$)

To derive the inductive transition for $t \ge 2$, we analyze the conditional independence properties (d-separation) of the unrolled temporal Bayesian Network DAG:

```mermaid
graph TD
    Past["Past History: {x_{1:t-1}, e_{1:t-1}}"] --> XtMinus1["X_{t-1}"]
    XtMinus1 --> Xt["X_t"]
    Xt --> Et["e_t"]
```

In this directed graphical model:
1. The only parent (direct cause) of the hidden state $X_t$ is its immediate predecessor $X_{t-1}$. Conditioned on $X_{t-1}$, $X_t$ is d-separated from all past states $(x_1, \dots, x_{t-2})$ and all past evidence $\overrightarrow{e}_{1:t-1}$ (**First-Order Markov Property**).
2. The only parent (direct cause) of the evidence variable $e_t$ is the current hidden state $X_t$. Conditioned on $X_t$, $e_t$ is d-separated from the entire past history $\{x_{1:t-1}, \overrightarrow{e}_{1:t-1}\}$ (**Sensor Markov Property**).

##### Comprehensive Multi-Line Mathematical Derivation

We now rigorously expand $\delta_t(j)$ from first principles using the standard multi-line alignment environment:

$$\begin{alignat*}{4}
&&\delta_t(j) &= \max\limits_{x_1, \dots, x_{t-1}} P(x_1, \dots, x_{t-1}, X_t = s_j, \overrightarrow{e}_{1:t}) && \text{Definition of } \delta_t(j) \\
&& &= \max\limits_{x_1, \dots, x_{t-1}} P(x_1, \dots, x_{t-1}, X_t = s_j, \overrightarrow{e}_{1:t-1}, e_t) && \text{Partition evidence into past } \overrightarrow{e}_{1:t-1} \text{ and present } e_t \\
&& &= \max\limits_{x_1, \dots, x_{t-1}} \left[ P(x_1, \dots, x_{t-1}, \overrightarrow{e}_{1:t-1}) \cdot P(X_t = s_j, e_t \mid x_1, \dots, x_{t-1}, \overrightarrow{e}_{1:t-1}) \right] && \text{General Product Rule: } P(U, V) = P(U) P(V \mid U) \\
&& &= \max\limits_{x_1, \dots, x_{t-1}} \left[ P(x_1, \dots, x_{t-1}, \overrightarrow{e}_{1:t-1}) \cdot P(X_t = s_j \mid x_{1:t-1}, \overrightarrow{e}_{1:t-1}) \cdot P(e_t \mid X_t = s_j, x_{1:t-1}, \overrightarrow{e}_{1:t-1}) \right] && \text{Chain Rule on conditional joint term} \\
&& &= \max\limits_{x_1, \dots, x_{t-1}} \left[ P(x_1, \dots, x_{t-1}, \overrightarrow{e}_{1:t-1}) \cdot P(X_t = s_j \mid x_{t-1}) \cdot P(e_t \mid X_t = s_j) \right] && \because \text{d-separation: First-Order Markov and Sensor Markov properties} \\
&& &= \max\limits_{x_{t-1}} \max\limits_{x_1, \dots, x_{t-2}} \left[ P(x_1, \dots, x_{t-1}, \overrightarrow{e}_{1:t-1}) \cdot P(X_t = s_j \mid x_{t-1}) \cdot P(e_t \mid X_t = s_j) \right] && \text{Decompose global maximization into nested searches} \\
&& &= P(e_t \mid X_t = s_j) \cdot \max\limits_{x_{t-1}} \left[ P(X_t = s_j \mid x_{t-1}) \cdot \max\limits_{x_1, \dots, x_{t-2}} P(x_1, \dots, x_{t-1}, \overrightarrow{e}_{1:t-1}) \right] && \text{Distributive property of } \max \text{ over non-negative products} \\
&& &= P(e_t \mid X_t = s_j) \cdot \max\limits_{i \in \{1, \dots, N\}} \left[ P(X_t = s_j \mid X_{t-1} = s_i) \cdot \max\limits_{x_1, \dots, x_{t-2}} P(x_1, \dots, X_{t-1} = s_i, \overrightarrow{e}_{1:t-1}) \right] && \text{Iterate predecessor over discrete state space } S = \{s_1, \dots, s_N\} \\
&& &= P(e_t \mid X_t = s_j) \cdot \max\limits_{i \in \{1, \dots, N\}} \left[ P(X_t = s_j \mid X_{t-1} = s_i) \cdot \delta_{t-1}(i) \right] && \because \delta_{t-1}(i) \triangleq \max\limits_{x_1, \dots, x_{t-2}} P(x_1, \dots, X_{t-1} = s_i, \overrightarrow{e}_{1:t-1}) \\
&& &= P(e_t \mid X_t = s_j) \cdot \max\limits_{i \in \{1, \dots, N\}} \left[ \delta_{t-1}(i) \cdot P(X_t = s_j \mid X_{t-1} = s_i) \right] && \text{Commutative property of scalar multiplication} \\
\end{alignat*}$$

#### 1.2.3.3 Computer Science Intuition: Variable Scoping and Dynamic Programming Memoization

For students with a Computer Science background, the algebraic transformations between lines 4, 5, and 6 of the inductive derivation can be understood directly through compiler optimizations and dynamic programming:

##### 1. Line 5 to Line 7: Loop Nesting and Loop-Invariant Hoisting
In line 5, we evaluate a single joint search over all candidate trajectories $(x_1, \dots, x_{t-1})$. We split this single loop into two nested loops:
* An **outer loop** iterating over the immediate predecessor state $x_{t-1}$.
* An **inner loop** iterating over the historical state trajectory $(x_1, \dots, x_{t-2})$.

Because multiplication distributes over the maximum operator for non-negative values ($\max(c \cdot a, c \cdot b) = c \cdot \max(a, b)$ for $c \ge 0$), any factor that does not depend on an index can be hoisted out of that loop:
* **The sensor model factor $P(e_t \mid X_t = s_j)$:** Does not depend on any past state $(x_1, \dots, x_{t-1})$. It is loop-invariant across the entire search space and is hoisted completely outside all maximization operators.
* **The transition model factor $P(X_t = s_j \mid x_{t-1})$:** Depends strictly on the immediate predecessor $x_{t-1}$, but is completely independent of the older history $(x_1, \dots, x_{t-2})$. Inside the outer loop (where $x_{t-1}$ is fixed), this term is invariant with respect to the inner maximization and is hoisted out of the inner loop into the outer loop.

##### 2. Line 7 to Line 9: Bellman's Principle and Memoization ($O(1)$ Table Lookup)
In line 7, the remaining inner expression evaluates:

$$\max\limits_{x_1, \dots, x_{t-2}} P(x_1, \dots, x_{t-2}, X_{t-1} = s_i, \overrightarrow{e}_{1:t-1})$$

By definition, this inner maximization is the exact mathematical definition of $\delta_{t-1}(i)$—the optimal score of reaching state $s_i$ at time slice $t-1$.

Instead of executing an exponential recursive search over all historical sequences $(x_1, \dots, x_{t-2})$, **Bellman's Principle of Optimality** ensures that the optimal path to state $s_j$ at time $t$ must consist of an optimal sub-path to some state $s_i$ at time $t-1$, followed by a single transition from $s_i$ to $s_j$. We simply replace the inner maximization with the memoized entry $\delta_{t-1}(i)$ stored in our dynamic programming trellis table:

```
Exponential Historical Search  ==>  O(1) Memoized Table Lookup: delta_{t-1}(i)
```

#### 1.2.3.4 The Canonical Viterbi Trellis Recurrence

The final resulting recurrence equation expresses the value of each trellis cell $\delta_t(j)$ as a local computation over the $N$ cells of the preceding column:

$$\delta_t(j) = P(e_t \mid X_t = s_j) \cdot \max\limits_{i \in \{1, \dots, N\}} \left[ \delta_{t-1}(i) \cdot P(X_t = s_j \mid X_{t-1} = s_i) \right]$$

This achieves the reduction from exponential complexity $O(t \cdot N^t)$ to polynomial time $O(t \cdot N^2)$.




### 1.2.3 Formal Derivation of the Viterbi Trellis Equation ($\delta_t$) via Dynamic Programming
To formalize the dynamic programming recursion, we define the **Viterbi trellis state variable** $\delta_t(j)$.

#### Definition of $\delta_t(j)$
For any time slice $t \ge 1$ and any state $s_j \in S$, $\delta_t(j)$ represents the maximum joint probability of the most likely partial state sequence $(x_1, x_2, \dots, x_{t-1})$ ending in state $X_t = s_j$, while accounting for all evidence observed up to time $t$:

$$\delta_t(j) = \max\limits_{x_1, x_2, \dots, x_{t-1}} P(x_1, x_2, \dots, x_{t-1}, X_t = s_j, \overrightarrow{e}_{1:t})$$

We now derive the recursive formula for $\delta_t(j)$ from the unrolled Bayesian Network factorization using the standard multi-line alignment environment.

#### Base Step ($t = 1$)
At the initial time slice $t = 1$, no previous states exist to maximize over. By definition of the joint probability:

$$\begin{alignat*}{4}
&&\delta_1(j) &= P(X_1 = s_j, e_1) && \text{Definition of } \delta_1(j) \\
&& &= P(X_1 = s_j) P(e_1 \mid X_1 = s_j) && \text{Product Rule of Probability} \\
\end{alignat*}$$

#### Inductive Step ($t \ge 2$)
We now expand $\delta_t(j)$ by partitioning the evidence into past evidence $\overrightarrow{e}\_{1:t-1}$ and current evidence $e_t$, and conditioning on the predecessor state $X\_{t-1}$:

$$\begin{alignat*}{4}
&&\delta_t(j) &= \max\limits_{x_1, \dots, x_{t-1}} P(x_1, \dots, x_{t-1}, X_t = s_j, \overrightarrow{e}_{1:t}) && \text{Definition of } \delta_t(j) \\
&& &= \max\limits_{x_1, \dots, x_{t-1}} P(x_1, \dots, x_{t-1}, X_t = s_j, \overrightarrow{e}_{1:t-1}, e_t) && \text{Partition evidence into } \overrightarrow{e}_{1:t-1} \text{ and } e_t \\
&& &= \max\limits_{x_1, \dots, x_{t-1}} \left[ P(x_1, \dots, x_{t-1}, \overrightarrow{e}_{1:t-1}) \cdot P(X_t = s_j, e_t \mid x_1, \dots, x_{t-1}, \overrightarrow{e}_{1:t-1}) \right] && \text{General Product Rule of Probability} \\
&& &= \max\limits_{x_1, \dots, x_{t-1}} \left[ P(x_1, \dots, x_{t-1}, \overrightarrow{e}_{1:t-1}) \cdot P(X_t = s_j \mid x_{t-1}) \cdot P(e_t \mid X_t = s_j) \right] && \because \text{First-Order Markov and Sensor Markov properties} \\
&& &= P(e_t \mid X_t = s_j) \cdot \max\limits_{x_{t-1}} \left[ P(X_t = s_j \mid x_{t-1}) \cdot \max\limits_{x_1, \dots, x_{t-2}} P(x_1, \dots, x_{t-1}, \overrightarrow{e}_{1:t-1}) \right] && \text{Distributive property of } \max \text{ over non-negative products} \\
&& &= P(e_t \mid X_t = s_j) \cdot \max\limits_{i \in \{1, \dots, N\}} \left[ P(X_t = s_j \mid X_{t-1} = s_i) \cdot \delta_{t-1}(i) \right] && \because \delta_{t-1}(i) = \max\limits_{x_1, \dots, x_{t-2}} P(x_1, \dots, X_{t-1} = s_i, \overrightarrow{e}_{1:t-1}) \\
\end{alignat*}$$

#### The Master Viterbi Forward Recurrence
Reordering terms yields the canonical Viterbi equation:

$$\delta_t(j) = P(e_t \mid X_t = s_j) \cdot \max\limits_{i \in \{1, \dots, N\}} \left[ \delta_{t-1}(i) \cdot P(X_t = s_j \mid X_{t-1} = s_i) \right]$$

### 1.2.4 Optimal Substructure and the Backpointer Function ($\psi_t$)
The scalar value $\delta_t(j)$ records the *probability* of the best path reaching state $s_j$ at time $t$. However, knowing the probability alone does not reveal which sequence of states produced that maximum.

To recover the actual state trajectory, the algorithm must maintain a parallel table of **backpointers** (parent pointers), denoted by $\psi_t(j)$.

#### Definition of $\psi_t(j)$
For each time step $t \ge 2$ and each candidate destination state $s_j \in S$, the backpointer $\psi_t(j)$ records the specific predecessor state index $i \in \{1, \dots, N\}$ at time $t-1$ that maximized the incoming transition path:

$$\psi_t(j) = \operatorname*{argmax}\limits_{i \in \{1, \dots, N\}} \left[ \delta_{t-1}(i) \cdot P(X_t = s_j \mid X_{t-1} = s_i) \right]$$

Notice that the sensor likelihood $P(e_t \mid X_t = s_j)$ is omitted from the $\operatorname*{argmax}$ in $\psi_t(j)$ because it is a constant factor across all candidate incoming transitions into state $s_j$, and thus does not alter the maximizing predecessor argument $i$.

```
graph TD
    subgraph StepTminus1["Time Slice t - 1"]
        S1["State s_1: delta_{t-1}(1)"]
        Si["State s_i: delta_{t-1}(i)"]
        SN["State s_N: delta_{t-1}(N)"]
    end

    subgraph StepT["Time Slice t"]
        Sj["Destination State s_j"]
    end

    S1 -->|"delta_{t-1}(1) * P(s_j | s_1)"| Sj
    Si ==>|"Optimal Path (argmax): psi_t(j) = s_i"| Sj
    SN -->|"delta_{t-1}(N) * P(s_j | s_N)"| Sj

    Sensor["Sensor Model: P(e_t | s_j)"] -.->|"Multiply by Max Branch"| Sj
```

## 1.3 Step-by-Step Numerical Walkthrough: The Speech Decoding Example

### 1.3.1 Model Parameterization (States, Transitions, and Sensor Likelihoods)
To observe the algorithmic mechanics in detail, we execute an end-to-end trace of the speech recognition example presented in the lecture video.

#### 1. Discrete Time Slices and Candidate State Spaces
To simplify the computation, the candidate lexical states at each time slice are constrained to two competing hypotheses:
* At time slice $t = 1$: $S_1 = \{\text{"I"}, \text{"ice"}\}$
* At time slice $t = 2$: $S_2 = \{\text{"cream"}, \text{"scream"}\}$
* At time slice $t = 3$: $S_3 = \{\text{"today"}, \text{"tonight"}\}$

#### 2. Prior State Probabilities ($t = 1$)
The unconditioned starting frequencies for the initial words are:
* $P(X_1 = \text{"I"}) = 0.60$
* $P(X_1 = \text{"ice"}) = 0.40$

*(Note: While the lecture narrator verbally mentions $0.4$ for "I" and $0.6$ for "ice" during the preliminary slide, the actual mathematical derivation and numbers on the board explicitly evaluate $P(\text{"I"}) = 0.60$ and $P(\text{"ice"}) = 0.40$. We utilize the exact mathematical values from the lecture derivation).*

#### 3. Acoustic Observation Likelihoods (Sensor Model CPTs)
The likelihood of observing the extracted acoustic feature vectors given each candidate word:
* **Time Slice $t = 1$**:
  * $P(e_1 \mid X_1 = \text{"I"}) = 0.50$
  * $P(e_1 \mid X_1 = \text{"ice"}) = 0.20$
* **Time Slice $t = 2$**:
  * $P(e_2 \mid X_2 = \text{"cream"}) = 0.30$
  * $P(e_2 \mid X_2 = \text{"scream"}) = 0.40$
* **Time Slice $t = 3$**:
  * $P(e_3 \mid X_3 = \text{"today"}) = 0.60$
  * $P(e_3 \mid X_3 = \text{"tonight"}) = 0.30$

#### 4. Transition Model CPTs (Language Grammar Model)
The transition probabilities governing adjacent word pairs:
* **Transitions from $t = 1$ to $t = 2$ ($P(X_2 \mid X_1)$)**:
  * $P(X_2 = \text{"cream"} \mid X_1 = \text{"I"}) = 0.50$
  * $P(X_2 = \text{"scream"} \mid X_1 = \text{"I"}) = 0.50$
  * $P(X_2 = \text{"cream"} \mid X_1 = \text{"ice"}) = 0.90$
  * $P(X_2 = \text{"scream"} \mid X_1 = \text{"ice"}) = 0.10$

* **Transitions from $t = 2$ to $t = 3$ ($P(X_3 \mid X_2)$)**:
  * $P(X_3 = \text{"today"} \mid X_2 = \text{"cream"}) = 0.20$
  * $P(X_3 = \text{"tonight"} \mid X_2 = \text{"cream"}) = 0.80$
  * $P(X_3 = \text{"today"} \mid X_2 = \text{"scream"}) = 0.70$
  * $P(X_3 = \text{"tonight"} \mid X_2 = \text{"scream"}) = 0.30$

### 1.3.2 Time Slice $t=1$: Initialization ($\delta_1$)
At $t = 1$, we initialize the trellis values for each candidate starting word by multiplying the prior probability by the acoustic sensor likelihood.

#### Trellis Value for State "I"
$$\begin{alignat*}{4}
&&\delta_1(\text{"I"}) &= P(X_1 = \text{"I"}) \cdot P(e_1 \mid X_1 = \text{"I"}) && \text{Base initialization equation} \\
&& &= (0.60) \cdot (0.50) && \text{Substitute prior and acoustic likelihood} \\
&& &= 0.3000 && \text{Compute initial path probability} \\
\end{alignat*}$$

#### Trellis Value for State "ice"
$$\begin{alignat*}{4}
&&\delta_1(\text{"ice"}) &= P(X_1 = \text{"ice"}) \cdot P(e_1 \mid X_1 = \text{"ice"}) && \text{Base initialization equation} \\
&& &= (0.40) \cdot (0.20) && \text{Substitute prior and acoustic likelihood} \\
&& &= 0.0800 && \text{Compute initial path probability} \\
\end{alignat*}$$

#### Backpointers at $t = 1$
Because $t = 1$ is the start of the sequence, there are no predecessor states:
$$\psi_1(\text{"I"}) = \text{None}, \quad \psi_1(\text{"ice"}) = \text{None}$$

### 1.3.3 Time Slice $t=2$: Trellis Expansion, Max Selection, and Parent Assignment
At $t = 2$, we evaluate the candidate incoming paths for each destination word in $S_2 = \{\text{"cream"}, \text{"scream"}\}$.

#### Destination State 1: $X_2 = \text{"cream"}$
1. **Evaluate Incoming Branches**:
   * Path from "I": $\delta_1(\text{"I"}) \cdot P(\text{"cream"} \mid \text{"I"}) = (0.3000) \cdot (0.50) = 0.1500$
   * Path from "ice": $\delta_1(\text{"ice"}) \cdot P(\text{"cream"} \mid \text{"ice"}) = (0.0800) \cdot (0.90) = 0.0720$

2. **Select Maximum and Assign Backpointer**:
   $$\max(0.1500, 0.0720) = 0.1500 \implies \psi_2(\text{"cream"}) = \text{"I"}$$

3. **Incorporate Acoustic Evidence $P(e_2 \mid \text{"cream"}) = 0.30$**:
   $$\begin{alignat*}{4}
   &&\delta_2(\text{"cream"}) &= P(e_2 \mid \text{"cream"}) \cdot \max\limits_{i} \left[ \delta_1(i) \cdot P(\text{"cream"} \mid X_1 = i) \right] && \text{Viterbi recurrence} \\
   && &= (0.30) \cdot (0.1500) && \text{Multiply maximal incoming value by sensor likelihood} \\
   && &= 0.0450 && \text{Trellis probability for cream at } t=2 \\
   \end{alignat*}$$

#### Destination State 2: $X_2 = \text{"scream"}$
1. **Evaluate Incoming Branches**:
   * Path from "I": $\delta_1(\text{"I"}) \cdot P(\text{"scream"} \mid \text{"I"}) = (0.3000) \cdot (0.50) = 0.1500$
   * Path from "ice": $\delta_1(\text{"ice"}) \cdot P(\text{"scream"} \mid \text{"ice"}) = (0.0800) \cdot (0.10) = 0.0080$

2. **Select Maximum and Assign Backpointer**:
   $$\max(0.1500, 0.0080) = 0.1500 \implies \psi_2(\text{"scream"}) = \text{"I"}$$

3. **Incorporate Acoustic Evidence $P(e_2 \mid \text{"scream"}) = 0.40$**:
   $$\begin{alignat*}{4}
   &&\delta_2(\text{"scream"}) &= P(e_2 \mid \text{"scream"}) \cdot \max\limits_{i} \left[ \delta_1(i) \cdot P(\text{"scream"} \mid X_1 = i) \right] && \text{Viterbi recurrence} \\
   && &= (0.40) \cdot (0.1500) && \text{Multiply maximal incoming value by sensor likelihood} \\
   && &= 0.0600 && \text{Trellis probability for scream at } t=2 \\
   \end{alignat*}$$

At the conclusion of $t = 2$, both candidate destination words trace their optimal historical path back to the parent word **"I"**.

### 1.3.4 Time Slice $t=3$: Final Trellis Step and Global Termination
At $t = 3$, we expand to candidate states in $S_3 = \{\text{"today"}, \text{"tonight"}\}$.

#### Destination State 1: $X_3 = \text{"today"}$
1. **Evaluate Incoming Branches**:
   * Path from "cream": $\delta_2(\text{"cream"}) \cdot P(\text{"today"} \mid \text{"cream"}) = (0.0450) \cdot (0.20) = 0.0090$
   * Path from "scream": $\delta_2(\text{"scream"}) \cdot P(\text{"today"} \mid \text{"scream"}) = (0.0600) \cdot (0.70) = 0.0420$

2. **Select Maximum and Assign Backpointer**:
   $$\max(0.0090, 0.0420) = 0.0420 \implies \psi_3(\text{"today"}) = \text{"scream"}$$

3. **Incorporate Acoustic Evidence $P(e_3 \mid \text{"today"}) = 0.60$**:
   $$\begin{alignat*}{4}
   &&\delta_3(\text{"today"}) &= P(e_3 \mid \text{"today"}) \cdot \max\limits_{i} \left[ \delta_2(i) \cdot P(\text{"today"} \mid X_2 = i) \right] && \text{Viterbi recurrence} \\
   && &= (0.60) \cdot (0.0420) && \text{Multiply maximal incoming value by sensor likelihood} \\
   && &= 0.0252 && \text{Trellis probability for today at } t=3 \\
   \end{alignat*}$$

#### Destination State 2: $X_3 = \text{"tonight"}$
1. **Evaluate Incoming Branches**:
   * Path from "cream": $\delta_2(\text{"cream"}) \cdot P(\text{"tonight"} \mid \text{"cream"}) = (0.0450) \cdot (0.80) = 0.0360$
   * Path from "scream": $\delta_2(\text{"scream"}) \cdot P(\text{"tonight"} \mid \text{"scream"}) = (0.0600) \cdot (0.30) = 0.0180$

2. **Select Maximum and Assign Backpointer**:
   $$\max(0.0360, 0.0180) = 0.0360 \implies \psi_3(\text{"tonight"}) = \text{"cream"}$$

3. **Incorporate Acoustic Evidence $P(e_3 \mid \text{"tonight"}) = 0.30$**:
   $$\begin{alignat*}{4}
   &&\delta_3(\text{"tonight"}) &= P(e_3 \mid \text{"tonight"}) \cdot \max\limits_{i} \left[ \delta_2(i) \cdot P(\text{"tonight"} \mid X_2 = i) \right] && \text{Viterbi recurrence} \\
   && &= (0.30) \cdot (0.0360) && \text{Multiply maximal incoming value by sensor likelihood} \\
   && &= 0.0108 && \text{Trellis probability for tonight at } t=3 \\
   \end{alignat*}$$

#### Global Termination Step
Having reached the sequence horizon $T = 3$, we identify the optimal terminal state $x_T^*$ by taking the global maximum across all candidate states at time $T$:

$$x_3^* = \operatorname*{argmax}\limits_{s \in \{\text{"today"}, \text{"tonight"}\}} \delta_3(s) = \operatorname*{argmax}(0.0252, 0.0108) = \text{"today"}$$

The maximal path probability across the entire model is $P(\overrightarrow{x}_{1:3}^*, \overrightarrow{e}_{1:3}) = 0.0252$.

### 1.3.5 Backtracking: Reconstructing the Globally Optimal Sequence ("I scream today")
Once the optimal terminal state is identified, we reconstruct the complete state sequence by tracing backward through the stored backpointer array $\psi$:

1. **At Time Slice $t = 3$**:
   $$x_3^* = \text{"today"}$$

2. **Backtrack to Time Slice $t = 2$**:
   $$x_2^* = \psi_3(x_3^*) = \psi_3(\text{"today"}) = \text{"scream"}$$

3. **Backtrack to Time Slice $t = 1$**:
   $$x_1^* = \psi_2(x_2^*) = \psi_2(\text{"scream"}) = \text{"I"}$$

#### Final Decoded Sequence
The globally optimal Maximum A Posteriori word sequence is:
$$\overrightarrow{x}_{1:3}^* = (\text{"I"}, \text{"scream"}, \text{"today"})$$

Even though "ice cream" is an extremely common bigram, the incoming acoustic evidence and transition dynamics over the 3-day sequence decisively favor **"I scream today"**.

```
graph TD
    subgraph Time1["Time Slice t = 1"]
        W1_I["State: I<br/>delta_1 = 0.3000"]
        W1_Ice["State: ice<br/>delta_1 = 0.0800"]
    end

    subgraph Time2["Time Slice t = 2"]
        W2_Cream["State: cream<br/>delta_2 = 0.0450<br/>Parent: I"]
        W2_Scream["State: scream<br/>delta_2 = 0.0600<br/>Parent: I"]
    end

    subgraph Time3["Time Slice t = 3"]
        W3_Today["State: today<br/>delta_3 = 0.0252<br/>Parent: scream<br/>(GLOBAL MAX)"]
        W3_Tonight["State: tonight<br/>delta_3 = 0.0108<br/>Parent: cream"]
    end

    W1_I ==>|"Max Transition"| W2_Scream
    W1_I -->|"Max Transition"| W2_Cream
    W1_Ice -.-> W2_Cream
    W1_Ice -.-> W2_Scream

    W2_Scream ==>|"Max Transition"| W3_Today
    W2_Scream -.-> W3_Tonight
    W2_Cream -->|"Max Transition"| W3_Tonight
    W2_Cream -.-> W3_Today

    classDef default fill:#f9f9f9,stroke:#333,stroke-width:1px;
    classDef optimal fill:#e1f5fe,stroke:#0288d1,stroke-width:3px;
    class W1_I,W2_Scream,W3_Today optimal;
```

## 1.4 Algorithmic Properties and Computational Analysis

### 1.4.1 The Trellis Graph and Dynamic Programming Representation
The computational structure of the Viterbi algorithm is naturally visualized as a **trellis diagram** (or lattice). In a trellis:
* The horizontal axis represents discrete time slices $t \in \{1, 2, \dots, T\}$.
* The vertical axis at each time slice represents the set of candidate states $S = \{s_1, s_2, \dots, s_N\}$.
* Edges represent directed state transitions from $X_{t-1} = s_i$ to $X_t = s_j$, weighted by $\delta_{t-1}(i) \cdot P(s_j \mid s_i)$.

Rather than expanding an exponential tree of $N^t$ trajectories, the trellis merges all historical trajectories entering state $s_j$ at time $t$ into a single optimal representative. Any path that reaches state $s_j$ sub-optimally is pruned immediately because it can never form part of a globally optimal sequence.

### 1.4.2 Time and Space Complexity Analysis ($O(t \cdot |S|^2)$ vs. $O(t \cdot |S|)$)
Let $T$ denote the total number of time steps, and let $|S| = N$ denote the number of discrete states in the hidden state space.

#### 1. Time Complexity
At each time step $t$ from $2$ to $T$:
* There are $N$ destination states $s_j \in S$.
* For each destination state, the algorithm evaluates $N$ incoming transitions from predecessor states $s_i \in S$.
* Each incoming branch requires 1 scalar multiplication: $\delta_{t-1}(i) \cdot P(s_j \mid s_i)$.
* Finding the maximum over $N$ branches takes $O(N)$ operations.
* Incorporating the sensor likelihood requires 1 multiplication: $P(e_t \mid s_j) \cdot \max$.

Thus, computing the values for all $N$ states at time slice $t$ requires:
$$N \times O(N) = O(N^2) = O(|S|^2) \text{ operations per time slice}$$

Across all $T$ time slices, the total time complexity is:
$$\text{Total Time Complexity} = O(T \cdot |S|^2)$$

When sequence length $T = 100$ and $|S| = 50$:
* Brute-force operations: $\approx 100 \times 50^{100} \approx 10^{171}$
* Viterbi operations: $100 \times 50^2 = 250,000$ operations (executed in milliseconds).

#### 2. Space Complexity
To reconstruct the path, the algorithm must store:
1. The trellis probability table $\delta_t(j)$ of size $T \times |S|$, taking $O(T \cdot |S|)$ memory.
2. The backpointer table $\psi_t(j)$ of size $T \times |S|$, taking $O(T \cdot |S|)$ memory.

$$\text{Total Auxiliary Space Complexity} = O(T \cdot |S|)$$

Notice the fundamental contrast between **Filtering** and **Viterbi**:
* Online filtering only needs to remember the single running vector of the previous belief state $B_{t-1}$ (requiring $O(|S|)$ memory).
* The Viterbi algorithm must preserve the full 2D table of backpointers across all $T$ slices to enable the final backtracking pass (requiring $O(T \cdot |S|)$ memory).

### 1.4.3 Algorithmic Duality: Sum-Product (Forward Filtering) vs. Max-Product (Viterbi)
From a computer science and abstract algebra perspective, Forward Filtering (Module 3a) and Viterbi Decoding share a profound mathematical relationship known as **semiring duality**.

Both algorithms traverse an identical trellis topology. The only structural difference lies in the algebraic operators applied across incoming branches:

$$\begin{alignat*}{4}
&&\text{Forward Filtering (Sum-Product)}: \quad &\alpha_t(j) = P(e_t \mid s_j) \cdot \sum\limits_{i=1}^N \left[ \alpha_{t-1}(i) \cdot P(s_j \mid s_i) \right] && \\
&&\text{Viterbi Decoding (Max-Product)}: \quad &\delta_t(j) = P(e_t \mid s_j) \cdot \max\limits_{i=1}^N \left[ \delta_{t-1}(i) \cdot P(s_j \mid s_i) \right] && \\
\end{alignat*}$$

#### Comparative Semiring Structure
| Dimension | Forward Filtering Algorithm (Module 3a) | Viterbi Decoding Algorithm (Module 3c) |
| :-- | :-- | :-- |
| **Algebraic Semiring** | $(+, \times)$ Probability Semiring | $(\max, \times)$ Tropical / Max-Product Semiring |
| **Aggregation Operator** | Summation ($\sum\limits$) | Maximization ($\max\limits$) |
| **Statistical Objective** | Marginal Probability (Expectation over all paths) | Mode / MAP (Single best individual path) |
| **Mathematical Query** | $P(X_t \mid \overrightarrow{e}_{1:t})$ | $\operatorname*{argmax}\limits_{\overrightarrow{x}_{1:t}} P(\overrightarrow{x}_{1:t} \mid \overrightarrow{e}_{1:t})$ |
| **Memory Requirement** | $O(|S|)$ (Markov sufficient statistic) | $O(T \cdot |S|)$ (Backpointer trellis required) |
| **Trajectory Admissibility** | May yield impossible concatenated states | Guaranteed to yield an admissible, optimal path |
