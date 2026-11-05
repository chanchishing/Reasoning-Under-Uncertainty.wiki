# 1. Introduction to Approximate Inference & Monte Carlo Methods

## 1.1 Motivation: Computational Complexity of Exact Inference in Large Bayesian Networks

In Bayesian Network (Bayes Net) inference, our primary objective is to evaluate unconditioned marginal probabilities $P(X_i)$ or conditional query distributions $P(\overrightarrow{Y} \mid \overrightarrow{e})$ given a set of observed evidence variables $\overrightarrow{e}$. 

In Module 2a, we examined exact inference techniques such as direct enumeration and variable elimination. In exact inference, calculating joint or conditional distributions over a network of $n$ Boolean random variables requires marginalizing (summing out) all unobserved nuisance variables:

$$P(\overrightarrow{Y} \mid \overrightarrow{e}) = \dfrac{P(\overrightarrow{Y}, \overrightarrow{e})}{P(\overrightarrow{e})} = \dfrac{\sum\limits_{\overrightarrow{z}} P(\overrightarrow{Y}, \overrightarrow{e}, \overrightarrow{z})}{\sum\limits_{\overrightarrow{y}, \overrightarrow{z}} P(\overrightarrow{Y}, \overrightarrow{e}, \overrightarrow{z})}$$

Where $\overrightarrow{z}$ denotes the set of unobserved non-query, non-evidence variables.

### 1.1.1 The Exponential Computational Bottleneck
While Bayesian Network factorization breaks down an unconstrained $2^n - 1$ joint parameter space into local Conditional Probability Tables (CPTs) requiring $O(n \cdot 2^k)$ parameters (where $k$ is the maximum number of parents per node), **exact inference remains NP-hard** in general directed acyclic graphs (DAGs). 

As the network scale $n$ increases or graph connectivity becomes dense:
* The size of intermediate factor tables generated during variable elimination grows exponentially with the network's treewidth.
* Performing exact summation across high-dimensional state spaces becomes intractable in terms of both execution time and memory footprint.

To overcome this fundamental scalability limit in large real-world Bayesian Networks, we shift from exact algebraic summation to **approximate inference**.

### 1.1.2 The Approximate Inference Paradigm
Approximate inference trades exact numerical precision for computational tractability. Instead of analytically summing over $2^n$ joint states, approximate inference utilizes **stochastic simulation** (Monte Carlo sampling) to generate randomized samples drawn from the network's underlying probability distribution.

By processing $N$ generated samples, we can estimate probabilities using empirical sample frequencies. As $N \to \infty$, the approximate estimate converges to the exact probability distribution, providing a scalable alternative for high-dimensional probabilistic reasoning.

## 1.2 Monte Carlo Sampling Principles & Coin Flip Intuition

Monte Carlo methods rely on the **Law of Large Numbers**: as the number of independent, identically distributed (i.i.d.) random samples $N$ drawn from a probability distribution increases, the empirical sample mean approaches the true expected value of the distribution.

### 1.2.1 Coin Flip Simulation Mechanics
To understand how stochastic simulation models random variables, consider a standard fair coin with state space $X \in \\{\text{Heads}, \text{Tails}\\}$, where the true underlying probabilities are:

$$P(X = \text{Heads}) = 0.5, \quad P(X = \text{Tails}) = 0.5$$

We simulate a coin flip computationally by generating a pseudo-random decimal $u$ from a continuous Uniform distribution $U[0, 1)$ or an integer $r$ from a discrete Uniform distribution over $[1, 100)$:

```mermaid
graph TD
    A[Generate Random Number r in 1..100] --> B{Is r <= 50?}
    B -- Yes --> C[Sample State: Heads]
    B -- No --> D[Sample State: Tails]
```

Mathematically, the sample mapping is defined as:

$$X^{(i)} = \begin{cases} \text{Heads}, & \text{if } 1 \le r \le 50 \quad (u \le 0.50) \\
                          \text{Tails}, & \text{if } 51 \le r \le 100 \quad (u > 0.50) 
            \end{cases}$$

### 1.2.2 Numerical Demonstration ($N = 5$ Samples)
Suppose we draw $N = 5$ pseudo-random integers from $[1, 100]$:

$$\\{62, 23, 54, 21, 89\\}$$

Evaluating each generated number against our decision boundary yields the following sequence of sample outcomes:

1. $r_1 = 62 > 50 \implies \text{Tails}$
2. $r_2 = 23 \le 50 \implies \text{Heads}$
3. $r_3 = 54 > 50 \implies \text{Tails}$
4. $r_4 = 21 \le 50 \implies \text{Heads}$
5. $r_5 = 89 > 50 \implies \text{Tails}$

The resulting sample set is $\\{\text{Tails}, \text{Heads}, \text{Tails}, \text{Heads}, \text{Tails}\\}$.

### 1.2.3 Empirical Probability Estimation & Convergence
From our $N = 5$ generated samples, we calculate the empirical probabilities $\hat{P}(X)$:

$$\begin{alignat*}{4}
&&\hat{P}(X = \text{Heads}) &= \dfrac{\text{Count}(X = \text{Heads})}{N} && \\
&& &= \dfrac{2}{5} = 0.40 \quad (40\\%) && \\
&&\hat{P}(X = \text{Tails}) &= \dfrac{\text{Count}(X = \text{Tails})}{N} && \\
&& &= \dfrac{3}{5} = 0.60 \quad (60\\%) &&
\end{alignat*}$$

#### Computer Science & Mathematical Intuition
For small sample sizes ($N = 5$), variance is high, resulting in an empirical error ($|0.40 - 0.50| = 0.10$). However, by the Weak Law of Large Numbers, for any tolerance $\epsilon > 0$:

$$\lim\limits_{N \to \infty} P\left(\left| \hat{P}(X) - P(X) \right| \ge \epsilon\right) = 0$$

As $N \to \infty$, the sample proportion $\hat{P}(X = \text{Heads}) \to 0.50$. In Bayesian Networks, direct sampling extends this exact uniform-to-categorical sampling principle sequentially across complex graph topologies.

# 2. Direct Sampling Algorithms

## 2.1 Prior Sampling (Forward Sampling)

### 2.1.1 Algorithm Mechanics & Topological Sampling Order

**Prior Sampling** (also known as **Forward Sampling**) is the simplest stochastic simulation algorithm for Bayesian Networks. The fundamental objective of prior sampling is to generate full joint samples $(x_1, x_2, \dots, x_n)$ drawn from the network's joint probability distribution $P(X_1, X_2, \dots, X_n)$ without requiring any exact inference calculations.

The algorithm relies on the **Topological Sampling Order** of the Directed Acyclic Graph (DAG). In a Bayesian Network, a topological ordering is a sequential ordering of random variables $X_1, X_2, \dots, X_n$ such that for every directed arc $X_i \to X_j$, the parent node $X_i$ appears before the child node $X_j$ in the sequence ($\text{Parents}(X_j) \subseteq \\{X_1, \dots, X_{j-1}\\}$).

```mermaid
graph TD
    P[Pollution: High / Low] --> C[Cancer: True / False]
    S[Smoker: True / False] --> C[Cancer: True / False]
    C --> X[X-ray: True / False]
    C --> B[Dyspnea: True / False]
```

Under this topological ordering, sampling proceeds strictly top-down from root causes to leaf symptoms:

1. **Root Nodes (Unconditioned Prior Sampling):** For nodes with no parents ($\text{Parents}(X_i) = \emptyset$), sample the state $x_i$ directly from the unconditioned prior probability distribution $P(X_i)$.
2. **Child Nodes (Conditioned Sampling):** For nodes with parent nodes ($\text{Parents}(X_i) \neq \emptyset$), all parent variables $\text{Parents}(X_i)$ have already been sampled in previous topological steps. Sample the state $x_i$ from the specific conditional probability table entry $P(X_i \mid \text{Parents}(X_i) = \overrightarrow{e}\_{\text{parents}})$, where $\overrightarrow{e}_{\text{parents}}$ represents the values already assigned to the parents.

Mathematically, to sample a discrete binary random variable $X_i \in \\{\text{True}, \text{False}\\}$ with conditional probability $p = P(X_i = \text{True} \mid \text{Parents}(X_i))$, draw a pseudo-random floating-point number $u \sim \text{Uniform}[0, 1)$:

$$\begin{alignat*}{4}
&& x_i = \begin{cases} \text{True}, & \text{if } u \le p \\
                       \text{False}, & \text{if } u > p 
         \end{cases} &&
\end{alignat*}$$

Repeating this process over all $n$ nodes generates one complete joint sample $\overrightarrow{s} = (x_1, x_2, \dots, x_n)$.

### 2.1.2 Step-by-Step Numerical Walkthrough (5-Node Medical Network Example)

Consider the 5-node medical diagnostic Bayesian Network containing random variables:
* $P \in \\{\text{High}, \text{Low}\\}$ (Pollution)
* $S \in \\{\text{True}, \text{False}\\}$ (Smoker)
* $C \in \\{\text{True}, \text{False}\\}$ (Cancer)
* $X \in \\{\text{True}, \text{False}\\}$ (X-ray)
* $B \in \\{\text{True}, \text{False}\\}$ (Dyspnea / Shortness of Breath)

The topological order of sampling is $(P, S, C, X, B)$.

#### Network CPT Parameters
* **Pollution ($P$):** $P(P = \text{Low}) = 0.90 \implies P(P = \text{High}) = 0.10$
* **Smoker ($S$):** $P(S = \text{True}) = 0.30 \implies P(S = \text{False}) = 0.70$
* **Cancer ($C \mid P, S$):**
  * $P(C = \text{True} \mid P = \text{High}, S = \text{True}) = 0.050$
  * $P(C = \text{True} \mid P = \text{High}, S = \text{False}) = 0.020$
  * $P(C = \text{True} \mid P = \text{Low}, S = \text{True}) = 0.030$
  * $P(C = \text{True} \mid P = \text{Low}, S = \text{False}) = 0.001$
* **X-ray ($X \mid C$):** $P(X = \text{True} \mid C = \text{True}) = 0.90$, $P(X = \text{True} \mid C = \text{False}) = 0.20$
* **Dyspnea ($B \mid C$):** $P(B = \text{True} \mid C = \text{True}) = 0.65$, $P(B = \text{True} \mid C = \text{False}) = 0.30$

#### Step-by-Step Execution for One Sample
Assume a sequence of 5 independent uniformly distributed random numbers are generated:

$$u_1 = 0.50, \quad u_2 = 0.40, \quad u_3 = 0.10, \quad u_4 = 0.25, \quad u_5 = 0.45$$

##### Step 1: Sample Root Node $P$ (Pollution)
* **Threshold:** $P(P = \text{Low}) = 0.90$.
* **Random Draw:** $u_1 = 0.50$.
* **Evaluation:** Since $0.50 \le 0.90$, we sample $P = \text{Low}$.

##### Step 2: Sample Root Node $S$ (Smoker)
* **Threshold:** $P(S = \text{True}) = 0.30$.
* **Random Draw:** $u_2 = 0.40$.
* **Evaluation:** Since $0.40 > 0.30$, we sample $S = \text{False}$.

##### Step 3: Sample Intermediate Node $C$ (Cancer)
* **Sampled Parent States:** $P = \text{Low}, S = \text{False}$.
* **Threshold:** Look up CPT entry $P(C = \text{True} \mid P = \text{Low}, S = \text{False}) = 0.001$.
* **Random Draw:** $u_3 = 0.10$.
* **Evaluation:** Since $0.10 > 0.001$, we sample $C = \text{False}$.

##### Step 4: Sample Symptom Node $X$ (X-ray)
* **Sampled Parent State:** $C = \text{False}$.
* **Threshold:** Look up CPT entry $P(X = \text{True} \mid C = \text{False}) = 0.20$.
* **Random Draw:** $u_4 = 0.25$.
* **Evaluation:** Since $0.25 > 0.20$, we sample $X = \text{False}$.

##### Step 5: Sample Symptom Node $B$ (Dyspnea)
* **Sampled Parent State:** $C = \text{False}$.
* **Threshold:** Look up CPT entry $P(B = \text{True} \mid C = \text{False}) = 0.30$.
* **Random Draw:** $u_5 = 0.45$.
* **Evaluation:** Since $0.45 > 0.30$, we sample $B = \text{False}$.

#### Generated Joint Sample Output
The complete joint sample generated by this pass is:

$$\overrightarrow{s}_1 = (P = \text{Low}, S = \text{False}, C = \text{False}, X = \text{False}, B = \text{False})$$

### 2.1.3 Estimating Unconditioned Marginal Probabilities

Once a large batch of $N$ full joint samples $\mathcal{S} = \\{\overrightarrow{s}_1, \overrightarrow{s}_2, \dots, \overrightarrow{s}_N\\}$ has been generated via Prior Sampling, any unconditioned marginal probability $P(X_i = x)$ for a target variable $X_i$ can be estimated empirically.

Let $N(X_i = x)$ denote the total number of generated samples in which variable $X_i$ takes on state $x$. By the Law of Large Numbers, the sample frequency estimator $\hat{P}(X_i = x)$ converges asymptotically to the true probability distribution $P(X_i = x)$ as $N \to \infty$:

$$\begin{alignat*}{4}
&&\hat{P}(X_i = x) &= \dfrac{N(X_i = x)}{N} && \text{Law of Large Numbers Estimator} \\
&&\lim\limits_{N \to \infty} \hat{P}(X_i = x) &= P(X_i = x) && \text{Asymptotic Convergence}
\end{alignat*}$$

#### Numerical Example from Lecture
Suppose $N = 100$ total prior samples are generated across the 5-node Bayesian Network. To estimate the marginal probability of lung cancer $P(C = \text{True})$:
1. Count all samples where $C = \text{True}$, regardless of the sampled values for pollution, smoking, X-ray, or shortness of breath.
2. Suppose $C = \text{True}$ is observed in exactly $2$ out of $100$ samples ($N(C = \text{True}) = 2$).
3. The estimated marginal probability is calculated as:

$$\begin{alignat*}{4}
&&\hat{P}(C = \text{True}) &= \dfrac{N(C = \text{True})}{N} && \\
&& &= \dfrac{2}{100} && \\
&& &= 0.02 && \text{(2.0\\% estimated risk)}
\end{alignat*}$$


## 2.2 Rejection Sampling for Conditional Queries

### 2.2.1 Algorithm Mechanics & Evidence Filtering ($P(X \mid \overrightarrow{e}) $)

In probabilistic reasoning, most real-world queries require computing a conditional probability distribution $P(X \mid \overrightarrow{E} = \overrightarrow{e})$, where $X$ is the target query variable and $\overrightarrow{E} = \overrightarrow{e}$ represents a vector of observed evidence variables.

**Rejection Sampling** adapts Prior Sampling to handle conditional queries by introducing an **Evidence Filtering** mechanism.

```mermaid
graph TD
    Start[Generate Prior Sample via Forward Sampling] --> Check{Does Sample Match Evidence e?}
    Check -- Yes: Match --> Retain[Retain Sample in Dataset]
    Check -- No: Mismatch --> Reject[Discard Sample / Reject]
    Retain --> Count[Update Empirical Counts for Query X]
```

#### Rejection Sampling Procedure
1. **Sample Generation:** Generate a full joint sample $\overrightarrow{s} = (x_1, x_2, \dots, x_n)$ using standard Prior Sampling (Forward Sampling) following topological order.
2. **Evidence Consistency Check:** Compare the generated values for the evidence variables $\overrightarrow{E}$ against the observed evidence values $\overrightarrow{e}$:
   * If $\overrightarrow{s}_{\overrightarrow{E}} = \overrightarrow{e}$ (sample matches all observed evidence), **retain** the sample.
   * If $\overrightarrow{s}_{\overrightarrow{E}} \neq \overrightarrow{e}$ (sample violates any observed evidence value), **reject/discard** the sample immediately.
3. **Posterior Estimation:** Repeat the process until $N$ prior samples have been generated. Let $N(\overrightarrow{E} = \overrightarrow{e})$ be the number of retained samples matching the evidence, and let $N(X = x, \overrightarrow{E} = \overrightarrow{e})$ be the number of retained samples where query variable $X$ also equals $x$.

The conditional posterior probability $P(X = x \mid \overrightarrow{E} = \overrightarrow{e})$ is estimated as the ratio of retained matching samples:

$$\begin{alignat*}{4}
&&\hat{P}(X = x \mid \overrightarrow{E} = \overrightarrow{e}) &= \dfrac{N(X = x, \overrightarrow{E} = \overrightarrow{e})}{N(\overrightarrow{E} = \overrightarrow{e})} && \text{Rejection Sampling Estimator}
\end{alignat*}$$

### 2.2.2 Step-by-Step Numerical Walkthrough

Consider computing the conditional probability of lung cancer given a positive X-ray test result:

$$\text{Query: } P(C = \text{True} \mid X = \text{True})$$

#### Scenario Setup
* **Total Prior Samples Generated ($N$):** $1,000$ samples.
* **Observed Evidence Vector ($\overrightarrow{e}$):** $X = \text{True}$.

#### Step-by-Step Execution
1. **Forward Sampling:** Generate $1,000$ full joint samples across all 5 nodes using prior sampling.
2. **Filtering Evidence:** Inspect the $X$ variable in all $1,000$ samples:
   * In $250$ samples, $X = \text{True}$. These $250$ samples match the evidence and are **retained** ($N(X = \text{True}) = 250$).
   * In $750$ samples, $X = \text{False}$. These $750$ samples mismatch the evidence and are **discarded / rejected**.
3. **Evaluating Target Query:** Among the $250$ retained samples where $X = \text{True}$, inspect the state of the cancer variable $C$:
   * In $75$ samples, $C = \text{True}$ ($N(C = \text{True}, X = \text{True}) = 75$).
   * In $175$ samples, $C = \text{False}$ ($N(C = \text{False}, X = \text{True}) = 175$).

#### Posterior Calculation
The estimated posterior probability is derived as:

$$\begin{alignat*}{4}
&&\hat{P}(C = \text{True} \mid X = \text{True}) &= \dfrac{N(C = \text{True}, X = \text{True})}{N(X = \text{True})} && \\
&& &= \dfrac{75}{250} && \\
&& &= 0.30 && \text{(30.0\% posterior probability)}
\end{alignat*}$$

### 2.2.3 Inefficiency & Sample Wastage in Rare Evidence Scenarios

While Rejection Sampling produces unbiased estimates of conditional probabilities, its primary limitation is extreme **computational inefficiency in rare evidence scenarios**.

#### Theoretical Source of Wastage
The probability that a prior sample matches the evidence vector $\overrightarrow{e}$ is equal to the prior marginal probability of the evidence $P(\overrightarrow{e})$. Consequently, the expected number of retained samples out of $N$ generated prior samples is:

$$\begin{alignat*}{4}
&&\mathbb{E}[N(\overrightarrow{e})] &= N \cdot P(\overrightarrow{e}) &&
\end{alignat*}$$

The fraction of samples rejected by the algorithm is given by $1 - P(\overrightarrow{e})$.

```mermaid
graph TD
    Total[10,000 Total Generated Samples] --> Split{Evidence Matching Test}
    Split -- 1% Match: Retained --> Keep[100 Retained Samples used for Inference]
    Split -- 99% Mismatch: Discarded --> Waste[9,900 Discarded Samples Wasted Computation]
```

#### Rare Evidence Numerical Example
Suppose we query a Bayesian Network where the observed evidence $\overrightarrow{e}$ represents a rare clinical condition or rare sensor reading occurring with a prior probability of only $1\%$ ($P(\overrightarrow{e}) = 0.01$).

If we generate $N = 10,000$ prior samples:
* **Retained Samples:** $N(\overrightarrow{e}) \approx 10,000 \times 0.01 = 100$ samples.
* **Discarded Samples:** $10,000 - 100 = 9,900$ samples ($99\\%$ wastage rate).

#### Exponential Scaling Bottleneck
As the number of observed evidence variables $|\overrightarrow{E}|$ increases, the joint prior probability of observing the specific evidence combination drops exponentially ($P(\overrightarrow{e}) \to 0$).

For large or high-dimensional Bayesian Networks, Rejection Sampling becomes computationally intractable because the vast majority of CPU cycles are wasted generating samples that are immediately discarded. This critical failure motivates the transition to **Markov Chain Monte Carlo (MCMC)** algorithms such as **Gibbs Sampling**, which fix evidence variables permanently and sample exclusively from non-evidence variables.

# 3. Markov Chain Monte Carlo (MCMC) & Gibbs Sampling

## 3.1 Fundamental Concepts of Gibbs Sampling

### 3.1.1 Local Sampling & Fixed Evidence Principle
Gibbs sampling is an iterative Markov Chain Monte Carlo (MCMC) algorithm designed for approximate inference in Bayesian Networks when conditional evidence $\overrightarrow{e}$ is observed. Unlike direct rejection sampling—which generates independent full-joint instances from top to bottom and discards any sample where non-evidence variables fail to match $\overrightarrow{e}$—Gibbs sampling operates by keeping all observed evidence variables permanently fixed to their witnessed values.

The core principle of Gibbs sampling is **local resampling**: instead of sampling all network variables simultaneously, the algorithm updates non-evidence variables sequentially, **one variable at a time**, while keeping all other variables (both fixed evidence and current states of remaining non-evidence nodes) constant.

```mermaid
graph TD
    SubGraph1[Full Joint Space] --> FixedEv[Fix Observed Evidence e]
    FixedEv --> InitState[Initialize Non-Evidence Variables Randomly]
    InitState --> LoopStart[Select Non-Evidence Variable X_i]
    LoopStart --> LocalDist[Compute Local Conditional P X_i #124; MB X_i ]
    LocalDist --> SampleState[Sample New State for X_i]
    SampleState --> NextVar[Advance to Next Non-Evidence Variable]
    NextVar --> LoopStart
```

Because evidence is never allowed to change, **zero samples are discarded due to evidence mismatch**. Every generated state after initialization constitutes a valid state consistent with $\overrightarrow{e}$, resolving the severe sample wastage associated with rare evidence queries.

### 3.1.2 The Markov Blanket ($\text{MB}(X_i) $) & Local Conditional Distributions
A primary computational bottleneck in large Bayesian Networks is evaluating full joint conditioning. Gibbs sampling simplifies local updates by leveraging the **Markov Blanket** property of Bayesian Networks.

The Markov Blanket of a target variable $X_i$, denoted $\text{MB}(X_i)$, is defined as the minimal set of surrounding nodes that completely isolates $X_i$ from the rest of the network. Formally, $\text{MB}(X_i)$ consists of:
1. **Parents**: $\text{Parents}(X_i)$
2. **Children**: $\text{Children}(X_i)$
3. **Co-Parents**: Parents of $\text{Children}(X_i)$ (excluding $X_i$ itself)

```mermaid
graph TD
    P1[Parent 1] --> Xi[Target Variable X_i]
    P2[Parent 2] --> Xi
    Xi --> C1[Child 1]
    Xi --> C2[Child 2]
    CP1[Co-Parent 1] --> C1
    CP2[Co-Parent 2] --> C2
```

Under the Local Markov Property, a variable $X_i$ is conditionally independent of all other nodes in the network given its Markov Blanket:

$$X_i \perp \left( \\{X_1, X_2, \dots, X_n\\} \setminus \\{X_i \cup \text{MB}(X_i)\\} \right) \mid \text{MB}(X_i)$$

(Note: The symbol $\setminus$ denotes the Set Minus operator, $\left( \\{X_1, X_2, \dots, X_n\\} \setminus \\{X_i \cup \text{MB}(X_i)\\} \right)$ representing the set of all network variables excluding $X_i$ and its Markov Blanket $\text{MB}(X_i) $).

Consequently, when resampling $X_i$, the conditional distribution over all remaining variables in the network reduces strictly to conditioning on $\text{MB}(X_i)$:

$$P(X_i \mid X_1, \dots, X_{i-1}, X_{i+1}, \dots, X_n) = P(X_i \mid \text{MB}(X_i))$$

This locality property makes local conditional probability updates scalable, requiring only immediate topological neighbors rather than full joint network evaluations.

## 3.2 Mathematical Formulation & Conditional Distribution Derivation

### 3.2.1 Target Query Parameterization with Observed Evidence ($X=\text{True}, B=\text{True}$)

```mermaid
graph TD
    P["Pollution (P)<br/>[Unobserved Root]"] --> C["Cancer (C)<br/>[Unobserved Intermediate]"]
    S["Smoker (S)<br/>[Unobserved Root]"] --> C
    
    C --> X["X-ray (X)<br/>[Observed Evidence: True]"]
    C --> B["Bronchitis / Dyspnea (B)<br/>[Observed Evidence: True]"]

    %% Visual Styling
    classDef unobserved fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef evidence fill:#d4edda,stroke:#28a745,stroke-width:3px,font-weight:bold;
    
    class P,S,C unobserved;
    class X,B evidence;
```

Consider the 5-node medical diagnostic network containing variables $\\{P, S, C, X, B\\}$ (Pollution, Smoker, Cancer, X-ray, Dyspnea/Bronchitis). Suppose we observe positive evidence for both diagnostic tests:

$$\overrightarrow{e} = \\{X = \text{True}, B = \text{True}\\}$$

Our target objective is to compute the posterior distribution $P(C \mid X = \text{True}, B = \text{True})$. The non-evidence variables that must be resampled iteratively are:

$$\mathbf{Y} = \\{P, S, C\\}$$

To resample intermediate node $C$ (Cancer), we identify its Markov Blanket:
* $\text{Parents}(C) = \\{P, S\\}$
* $\text{Children}(C) = \\{X, B\\}$
* $\text{Co-Parents}(C) = \emptyset$ (since $X$ and $B$ have no other parents)

Thus, $\text{MB}(C) = \\{P, S, X, B\\}$.

To derive the local conditional distribution $P(C \mid \text{MB}(C))$, we evaluate the joint probability of all variables in the network conditioned on the current values of $\\{P, S\\}$ and fixed evidence $\\{X=\text{True}, B=\text{True}\\}$.

By the definition of conditional probability:

$$P(C \mid P, S, X=\text{True}, B=\text{True}) = \dfrac{P(C, P, S, X=\text{True}, B=\text{True})}{P(P, S, X=\text{True}, B=\text{True})}$$

Because the denominator $P(P, S, X=\text{True}, B=\text{True})$ does not depend on the target variable $C$, it acts as a constant normalization factor $\alpha^{-1}$ with respect to $C$. Therefore, the conditional distribution is directly proportional to the full joint probability distribution:

$$P(C \mid \text{MB}(C)) \propto P(C, P, S, X=\text{True}, B=\text{True})$$

Using the fundamental Bayes Net Factorization Theorem, the joint probability over all 5 variables expands into the product of each variable given its topological parents:

$$P(P, S, C, X, B) = P(P) \cdot P(S) \cdot P(C \mid P, S) \cdot P(X \mid C) \cdot P(B \mid C)$$

Evaluating this joint distribution at fixed evidence values $X = \text{True}$ and $B = \text{True}$, the multi-step algebraic derivation proceeds as follows:

$$\begin{alignat*}{4}
&& P(C \mid \text{MB}(C)) &= P(C \mid P, S, X=\text{True}, B=\text{True}) && \text{Definition of local conditioning on } \text{MB}(C) \\
&& &= \dfrac{P(C, P, S, X=\text{True}, B=\text{True})}{P(P, S, X=\text{True}, B=\text{True})} && \text{Definition of conditional probability} \\
&& &\propto P(C, P, S, X=\text{True}, B=\text{True}) && \text{Denominator } P(P, S, e) \text{ is constant w.r.t. } C \\
&& &= P(P) \cdot P(S) \cdot P(C \mid P, S) \cdot P(X=\text{True} \mid C) \cdot P(B=\text{True} \mid C) && \text{Apply Bayes Net Joint Factorization} \\
&& &\propto P(C \mid P, S) \cdot P(X = \text{True} \mid C) \cdot P(B = \text{True} \mid C) && \text{Absorb } P(P) \cdot P(S) \text{ into proportionality constant}
\end{alignat*}$$

In this final expression:
* $P(C \mid P, S)$ represents the conditional probability of $C$ given its **Parents** $\\{P, S\\}$.
* $P(X = \text{True} \mid C)$ represents the CPT of **Child 1** ($X$) given $C$.
* $P(B = \text{True} \mid C)$ represents the CPT of **Child 2** ($B$) given $C$.

Because $P(P)$ and $P(S)$ do not involve $C$, they remain constant whether $C = \text{True}$ or $C = \text{False}$ and cancel out during normalization. This proves that local conditional probability depends exclusively on the nodes in $\text{MB}(C)$.

### 3.2.2 Normalization Weight Calculations ($w_{\text{true}}, w_{\text{false}}$) & Proportionality
Because $C$ is a Boolean random variable ($C \in \\{\text{True}, \text{False}\\}$), we evaluate unnormalized weights $w_{\text{true}}$ and $w_{\text{false}}$ for each candidate assignment of $C$, holding current values of $\\{P, S\\}$ and fixed evidence $\\{X=\text{True}, B=\text{True}\\}$ fixed.

1. **Unnormalized Weight for $C = \text{True}$**:
$$w_{\text{true}} = P(C = \text{True} \mid P, S) \cdot P(X = \text{True} \mid C = \text{True}) \cdot P(B = \text{True} \mid C = \text{True})$$

2. **Unnormalized Weight for $C = \text{False}$**:
$$w_{\text{false}} = P(C = \text{False} \mid P, S) \cdot P(X = \text{True} \mid C = \text{False}) \cdot P(B = \text{True} \mid C = \text{False})$$

The normalized conditional probability distribution $P(C = \text{True} \mid \text{MB}(C))$ is computed by dividing by the normalization factor $\alpha = w_{\text{true}} + w_{\text{false}}$:

$$\begin{alignat*}{4}
&& P(C = \text{True} \mid \text{MB}(C)) &= \dfrac{w_{\text{true}}}{w_{\text{true}} + w_{\text{false}}} && \text{Normalize over binary state space} \\
&& P(C = \text{False} \mid \text{MB}(C)) &= \dfrac{w_{\text{false}}}{w_{\text{true}} + w_{\text{false}}} = 1 - P(C = \text{True} \mid \text{MB}(C)) && \text{Complementary probability} \\
\end{alignat*}$$

### 3.2.3 Markov Blanket Simplification for Ancestral Variables ($P, S$)
When resampling root cause variables such as Pollution ($P$), we identify its Markov Blanket $\text{MB}(P)$:
* $\text{Parents}(P) = \emptyset$ (Root node)
* $\text{Children}(P) = \\{C\\}$
* $\text{Co-Parents of } P \text{ through } C = \\{S\\}$

Thus, $\text{MB}(P) = \\{C, S\\}$. Leaf evidence nodes $X$ and $B$ are outside the Markov Blanket of $P$ because intermediate node $C$ screens off downstream leaf nodes.

#### Step-by-Step Mathematical Derivation for $P(P \mid \text{MB}(P))$

To resample Pollution $P \in \\{\text{Low}, \text{High}\\}$, we evaluate the local conditional probability given all other variables in the network:

1. **Step A: Equality ($=$) via the Markov Blanket Property**  
- Under the Local Markov Property of Bayesian Networks, variable $P$ is conditionally independent of all nodes outside $\text{MB}(P)$ (namely diagnostic leaf evidence $X$ and $B$) given its Markov Blanket:

$$P \perp \{X, B\} \mid \text{MB}(P)$$

- Because $X$ and $B$ are conditionally independent of $P$ given $\\{C, S\\}$, adding $X = \text{True}$ and $B = \text{True}$ to the conditioning set does not alter the probability distribution. This establishes a strict equality ($=$):

$$P(P \mid \text{MB}(P)) = P(P \mid S, C) = P(P \mid S, C, X = \text{True}, B = \text{True})$$

2. **Step B: Proportionality ($\propto$) via the Joint Distribution**  
- Evaluating conditional probability using its fundamental definition:

$$P(P \mid S, C, X = \text{True}, B = \text{True}) = \dfrac{P(P, S, C, X = \text{True}, B = \text{True})}{P(S, C, X = \text{True}, B = \text{True})}$$

- When evaluating this ratio across possible state assignments $P \in \\{\text{Low}, \text{High}\\}$, the denominator $P(S, C, X = \text{True}, B = \text{True})$ contains no $P$ terms and acts as a constant normalizing factor $\alpha^{-1}$. Dropping the denominator converts equality into proportionality ($\propto$):

$$P(P \mid S, C, X = \text{True}, B = \text{True}) \propto P(P, S, C, X = \text{True}, B = \text{True})$$

3. **Step C: Joint Factorization & Algebraic Simplification**  
- Applying Bayes Net Factorization to expand the full joint probability product:

$$\begin{alignat*}{4}
&& P(P \mid \text{MB}(P)) &= P(P \mid S, C, X=\text{True}, B=\text{True}) && \text{Equality by Markov Blanket screening off } \\{X, B\\} \\
&& &\propto P(P, S, C, X=\text{True}, B=\text{True}) && \text{Drop constant denominator } P(S, C, e) \text{ w.r.t. } P \\
&& &= P(P) \cdot P(S) \cdot P(C \mid P, S) \cdot P(X=\text{True} \mid C) \cdot P(B=\text{True} \mid C) && \text{Apply Bayes Net Joint Factorization} \\
&& &= \Big[ P(P) \cdot P(C \mid P, S) \Big] \cdot \underbrace{\Big[ P(S) \cdot P(X=\text{True} \mid C) \cdot P(B=\text{True} \mid C) \Big]}_{\text{Constant multiplier with respect to } P} && \text{Group factors by variable dependence} \\
&& &\propto P(P) \cdot P(C \mid P, S) && \text{Absorb constant factors into proportionality constant}
\end{alignat*}$$

Consequently, the local conditional distribution for $P$ simplifies to:

$$P(P \mid \text{MB}(P)) \propto P(P) \cdot P(C \mid P, S)$$

Similarly, for Smoker ($S$), $\text{MB}(S) = \\{C, P\\}$, yielding the symmetrical derivation:

$$P(S \mid \text{MB}(S)) \propto P(S) \cdot P(C \mid P, S)$$

Leaf nodes $X$ and $B$ influence root updates strictly through the current state of intermediate node $C$.

## 3.3 Step-by-Step Walkthrough of One Full Gibbs Sweep

Given the CPTs of our 5-node Bays Net is as follow:

#### Prior Distributions for Root Nodes ($\text{Parents} = \emptyset$)

#### Pollution ($P$) Prior Table
| State | $P(P)$ |
| :--- | :--- |
| **Low** | $0.90$ |
| **High** | $0.10$ |

#### Smoker ($S$) Prior Table
| State | $P(S)$ |
| :--- | :--- |
| **True** | $0.30$ |
| **False** | $0.70$ |


#### Intermediate Node CPT: Cancer ($C$)
Given Parents: $\text{Parents}(C) = \\{P, S\\}$

| Pollution ($P$) | Smoker ($S$) | $P(C = \text{True} \mid P, S)$ | $P(C = \text{False} \mid P, S)$ |
| :--- | :--- | :--- | :--- |
| **High** | **True** | $0.050$ | $0.950$ |
| **High** | **False** | $0.020$ | $0.980$ |
| **Low** | **True** | $0.030$ | $0.970$ |
| **Low** | **False** | $0.001$ | $0.999$ |


#### Symptom / Diagnostic Leaf Node CPTs

#### X-ray ($X$) CPT (Sensitivity & False Positive Rate)
Given Parent: $\text{Parents}(X) = \\{C\\}$

| Cancer ($C$) | $P(X = \text{True} \mid C)$ | $P(X = \text{False} \mid C)$ |
| :--- | :--- | :--- |
| **True** | $0.90$ | $0.10$ |
| **False** | $0.20$ | $0.80$ |

#### Bronchitis / Dyspnea ($B$) CPT (Sensitivity & False Positive Rate)
Given Parent: $\text{Parents}(B) = \\{C\\}$

| Cancer ($C$) | $P(B = \text{True} \mid C)$ | $P(B = \text{False} \mid C)$ |
| :--- | :--- | :--- |
| **True** | $0.65$ | $0.35$ |
| **False** | $0.30$ | $0.70$ |



### 3.3.1 Initialization & Fixed Evidence Setup
We initialize the Gibbs sampler with the fixed evidence and arbitrary initial assignments for non-evidence variables:

* **Fixed Evidence**: $X = \text{True}, B = \text{True}$
* **Initial Random Assignments**:
  * $P^{(0)} = \text{Low}$
  * $S^{(0)} = \text{True}$
  * $C^{(0)} = \text{False}$

Initial State Vector: $\mathbf{S}^{(0)} = (P=\text{Low}, S=\text{True}, C=\text{False}, X=\text{True}, B=\text{True})$.

### 3.3.2 Step 1: Resampling Intermediate Node (Cancer)
We update $C$ given current state $P = \text{Low}, S = \text{True}$ and evidence $X = \text{True}, B = \text{True}$.

Using CPT parameters:
* $P(C = \text{True} \mid P=\text{Low}, S=\text{True}) = 0.03 \implies P(C = \text{False} \mid P=\text{Low}, S=\text{True}) = 0.97$
* $P(X = \text{True} \mid C = \text{True}) = 0.90, \quad P(X = \text{True} \mid C = \text{False}) = 0.20$
* $P(B = \text{True} \mid C = \text{True}) = 0.65, \quad P(B = \text{True} \mid C = \text{False}) = 0.30$

Calculate unnormalized weights:

$$\begin{alignat*}{4}
&& w_{\text{true}} &= P(C=\text{True} \mid \text{Low}, \text{True}) \cdot P(X=\text{True} \mid C=\text{True}) \cdot P(B=\text{True} \mid C=\text{True}) && \\
&& &= 0.03 \times 0.90 \times 0.65 = 0.01755 && \\
&& w_{\text{false}} &= P(C=\text{False} \mid \text{Low}, \text{True}) \cdot P(X=\text{True} \mid C=\text{False}) \cdot P(B=\text{True} \mid C=\text{False}) && \\
&& &= 0.97 \times 0.20 \times 0.30 = 0.05820 && \\
\end{alignat*}$$

Calculate normalized probability cutoff for $C = \text{True}$:

$$P(C = \text{True} \mid \text{MB}(C)) = \dfrac{0.01755}{0.01755 + 0.05820} = \dfrac{0.01755}{0.07575} \approx 0.23168 \approx 0.23$$

**Stochastic Update**: Draw uniform random number $u_1 \sim U[0, 1)$.
Suppose $u_1 = 0.22$. Since $u_1 = 0.22 < 0.23$, $C$ is updated to $\text{True}$:

$$C^{(1)} = \text{True}$$

Updated State: $(P=\text{Low}, S=\text{True}, C=\text{True}, X=\text{True}, B=\text{True})$.

### 3.3.3 Step 2: Resampling Root Cause 1 (Pollution)
We update $P$ using updated state $C = \text{True}$ and current state $S = \text{True}$.

Using CPT parameters:
* $P(P = \text{Low}) = 0.90, \quad P(P = \text{High}) = 0.10$
* $P(C = \text{True} \mid P=\text{Low}, S=\text{True}) = 0.03$
* $P(C = \text{True} \mid P=\text{High}, S=\text{True}) = 0.05$

Calculate unnormalized weights:

$$\begin{alignat*}{4}
&& w_{\text{low}} &= P(P = \text{Low}) \cdot P(C = \text{True} \mid P=\text{Low}, S=\text{True}) && \\
&& &= 0.90 \times 0.03 = 0.0270 && \\
&& w_{\text{high}} &= P(P = \text{High}) \cdot P(C = \text{True} \mid P=\text{High}, S=\text{True}) && \\
&& &= 0.10 \times 0.05 = 0.0050 && \\
\end{alignat*}$$

Calculate normalized probability cutoff for $P = \text{Low}$:

$$P(P = \text{Low} \mid \text{MB}(P)) = \dfrac{0.0270}{0.0270 + 0.0050} = \dfrac{0.0270}{0.0320} = 0.84375 \approx 0.84$$

**Stochastic Update**: Draw uniform random number $u_2 \sim U[0, 1)$.
Suppose $u_2 = 0.90$. Since $u_2 = 0.90 > 0.84$, $P$ is updated to $\text{High}$:

$$P^{(1)} = \text{High}$$

Updated State: $(P=\text{High}, S=\text{True}, C=\text{True}, X=\text{True}, B=\text{True})$.

### 3.3.4 Step 3: Resampling Root Cause 2 (Smoker)
We update $S$ using updated states $C = \text{True}$ and $P = \text{High}$.

Using CPT parameters:
* $P(S = \text{True}) = 0.30, \quad P(S = \text{False}) = 0.70$
* $P(C = \text{True} \mid P=\text{High}, S=\text{True}) = 0.05$
* $P(C = \text{True} \mid P=\text{High}, S=\text{False}) = 0.02$

Calculate unnormalized weights:

$$\begin{alignat*}{4}
&& w_{\text{strue}} &= P(S = \text{True}) \cdot P(C = \text{True} \mid P=\text{High}, S=\text{True}) && \\
&& &= 0.30 \times 0.05 = 0.0150 && \\
&& w_{\text{sfalse}} &= P(S = \text{False}) \cdot P(C = \text{True} \mid P=\text{High}, S=\text{False}) && \\
&& &= 0.70 \times 0.02 = 0.0140 && \\
\end{alignat*}$$

Calculate normalized probability cutoff for $S = \text{True}$:

$$P(S = \text{True} \mid \text{MB}(S)) = \dfrac{0.0150}{0.0150 + 0.0140} = \dfrac{0.0150}{0.0290} \approx 0.51724 \approx 0.517$$

**Stochastic Update**: Draw uniform random number $u_3 \sim U[0, 1)$.
Suppose $u_3 = 0.60$. Since $u_3 = 0.60 > 0.517$, $S$ is updated to $\text{False}$:

$$S^{(1)} = \text{False}$$

Final State Vector after Sweep 1: $\mathbf{S}^{(1)} = (P=\text{High}, S=\text{False}, C=\text{True}, X=\text{True}, B=\text{True})$.

### 3.3.5 State Transition & Sequential Sweep Mechanics
Sweep 2 picks up directly from state $\mathbf{S}^{(1)}$. The sampler never resets to arbitrary initial states between iterations.

```mermaid
graph TD
    S0["Initial State S(0): (P=Low, S=True, C=False)"] --> Step1["Resample C -> C(1)=True"]
    Step1 --> Step2["Resample P -> P(1)=High"]
    Step2 --> Step3["Resample S -> S(1)=False"]
    Step3 --> S1["End of Sweep 1 State S(1): (P=High, S=False, C=True)"]
    S1 --> Sweep2["Sweep 2 Begins from S(1)"]
```

By continuously chaining dependent updates, the state sequence $\mathbf{S}^{(0)}, \mathbf{S}^{(1)}, \mathbf{S}^{(2)}, \dots, \mathbf{S}^{(N)}$ forms a ergodic Markov Chain whose stationary distribution converges precisely to the target posterior distribution $P(\mathbf{Y} \mid \overrightarrow{e})$.

## 3.4 Algorithmic Characteristics, Convergence, and Performance Trade-offs

### 3.4.1 The Burn-in Period & Sample Retention
Because the sampler starts from an arbitrary initial state $\mathbf{S}^{(0)}$, initial iterations may reside in low-probability regions of the target distribution.

```mermaid
graph TD
    Iter0[Iterations 1 to K: Burn-in Phase] --> Discard[Discard Initial Samples]
    Discard --> Stationary[Reach Stationary Distribution]
    Stationary --> Collect[Iterations K+1 to N: Retain Samples for Inference]
```

To eliminate initialization bias:
1. **Burn-in Phase**: The first $K$ sweeps (e.g., $K = 1000$) are discarded.
2. **Stationary Retention Phase**: Samples from iteration $K+1$ to $N$ are retained.

Once past burn-in, **100% of generated samples are retained**, and posterior queries are estimated by direct relative frequency over retained samples:

$$\hat{P}(X_i = x \mid \overrightarrow{e}) = \dfrac{1}{N - K} \sum\limits_{t = K + 1}^{N} \mathbb{I}\left(X_i^{(t)} = x\right)$$

where $\mathbb{I}(\cdot)$ is the indicator function.

### 3.4.2 Comparative Advantages over Rejection Sampling
1. **100% Retention Efficiency**: Rejection sampling discards up to $99\%$ of samples when evidence is rare ($P(\overrightarrow{e}) \ll 0.01$). Gibbs sampling fixes evidence, yielding zero sample rejection post-burn-in.
2. **Scalability in Sparse Networks**: Updating $X_i$ depends strictly on local nodes in $\text{MB}(X_i)$, enabling linear per-sweep computational complexity $O(|\mathbf{Y}| \cdot k)$ where $k$ is max local CPT size.

### 3.4.3 Limitations: Highly Correlated Variables, High-Probability Traps, and Sampling Complexity
1. **High Variable Correlation**: When two non-evidence variables $X_i$ and $X_j$ are strongly correlated, updating one variable at a time causes extremely slow movement through state space (slow mixing rate).
2. **High-Probability Traps**: If local conditional distributions contain near-zero probabilities, the Markov chain can become trapped in localized probability modes, taking many iterations to transition across low-probability energy barriers.
3. **Local Conditional Tractability**: Gibbs sampling requires that local conditional distributions $P(X_i \mid \text{MB}(X_i))$ can be easily computed and sampled. If local CPTs are complex or continuous distributions without simple conjugate priors, sampling $X_i$ efficiently becomes non-trivial.

# 4. Comparative Summary of Bayes Net Sampling Paradigms

## 4.1 Summary Matrix of Sampling Algorithms (Prior, Rejection, Gibbs)

Approximate inference in Bayesian Networks replaces exact joint factor updates—which are NP-hard in complex or densely connected topologies—with stochastic simulation. The three fundamental sampling paradigms introduced in Module 2b (Prior Sampling, Rejection Sampling, and Gibbs Sampling) represent distinct trade-offs between computational simplicity, evidence handling, and sampling efficiency.

The matrix below provides a systematic comparison across all operational parameters:

| Comparison Dimension | Prior Sampling (Forward Sampling) | Rejection Sampling | Gibbs Sampling (MCMC) |
| :--- | :--- | :--- | :--- |
| **Primary Objective** | Estimate unconditioned marginal probabilities $\hat{P}(X_i)$ | Estimate posterior distributions $\hat{P}(X \mid \overrightarrow{e})$ for evidence $\overrightarrow{e}$ | Estimate posterior distributions $\hat{P}(X \mid \overrightarrow{e})$ under fixed evidence $\overrightarrow{e}$ |
| **Sampling Order** | Strict **Topological Order** (Root $\to$ Intermediate $\to$ Leaf) | Strict **Topological Order** (Root $\to$ Intermediate $\to$ Leaf) | **Non-Topological Sweep** (Sequential cyclic scan or random variable selection) |
| **Evidence Handling ($\overrightarrow{e}$)** | Completely ignored during sample generation | Sampled blindly; samples mismatched with $\overrightarrow{e}$ are **rejected** | Evidence variables $\overrightarrow{e}$ are **permanently fixed**; non-evidence variables are resampled locally |
| **Sample Efficiency & Wastage** | $100\%$ sample retention (Zero wastage for unconditioned queries) | **High sample wastage** when evidence $\overrightarrow{e}$ is rare ($P(\overrightarrow{e}) \to 0$) | **Zero sample rejection** post-burn-in; $100\%$ retention of stationary Markov chain states |
| **Local Probability Computation** | Sample $X_i \sim P(X_i \mid \text{Parents}(X_i))$ using CPT | Sample $X_i \sim P(X_i \mid \text{Parents}(X_i))$ using CPT | Sample $X_i \sim P(X_i \mid \text{MB}(X_i)) \propto P(X_i \mid \text{Parents}) \prod_{Y \in \text{Children}} P(Y \mid \text{Parents}(Y))$ |
| **Random Draw Mechanism** | Uniform pseudo-random float $u \in [0, 1)$ against cumulative CPT | Uniform pseudo-random float $u \in [0, 1)$ against cumulative CPT | Uniform pseudo-random float $u \in [0, 1)$ against normalized local weight ratio $\dfrac{w_{\text{true}}}{w_{\text{true}} + w_{\text{false}}}$ |
| **Sample Independence** | **Independent and Identically Distributed (i.i.d.)** | **Independent and Identically Distributed (i.i.d.)** among accepted samples | **Dependent (Correlated)** successive samples forming a stationary Markov chain |
| **Convergence Rate** | $O\left(\dfrac{1}{\sqrt{N}}\right)$ via standard Law of Large Numbers | $O\left(\dfrac{1}{\sqrt{N_{\text{accepted}}}}\right)$; effective sample size $N_{\text{accepted}} = N \cdot P(\overrightarrow{e})$ | Asymptotic convergence to target posterior distribution $P(\mathbf{Y} \mid \overrightarrow{e})$ as $N \to \infty$ |
| **Key Operational Bottleneck** | Cannot handle conditional queries efficiently | Exponential sample rejection for multi-variable or rare evidence | Initial **Burn-in period** delay; potential **High-Probability Traps** in correlated spaces |


## 4.2 Practical Guidance & Transition to Dynamic Probabilistic Models

### 4.2.1 Algorithm Selection Decision Framework

Selecting the optimal approximate inference algorithm depends on the presence of conditional evidence, evidence prior probability $P(\overrightarrow{e})$, and network connectivity.

```mermaid
graph TD
    Start[Inference Query] --> QueryType{Is there conditional evidence e?}
    
    QueryType -- No evidence e --> Prior[Use Prior / Forward Sampling]
    QueryType -- Yes evidence e --> EvProb{Is P e frequent or rare?}
    
    EvProb -- Frequent evidence --> Rejection[Use Rejection Sampling]
    EvProb -- Rare evidence --> CorrelationCheck{Are non-evidence variables tightly correlated?}
    
    CorrelationCheck -- Standard / Low correlation --> Gibbs[Use Gibbs Sampling MCMC]
    CorrelationCheck -- Extremely tight deterministic bounds --> AdvancedMCMC[Use Advanced MCMC / Block Gibbs / Exact Factor Graph]

    %% Styling
    classDef default fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef highlight fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    class Start,Prior,Rejection,Gibbs highlight;
```

#### Practical Rules of Thumb:
1. **Unconditioned Baseline Queries ($\hat{P}(X_i)$)**: Always use **Prior Sampling**. Top-down generation is computationally lightweight and guarantees $100\%$ sample acceptance.
2. **Abundant Conditional Evidence ($P(\overrightarrow{e}) > 0.10$)**: **Rejection Sampling** is highly effective because accepted samples are completely independent (i.i.d.), avoiding burn-in setup or Markov chain autocorrelation.
3. **Rare Conditional Evidence ($P(\overrightarrow{e}) < 0.01$)**: Use **Gibbs Sampling**. Rejection sampling loses exponential efficiency as evidence size or rarity grows, whereas Gibbs sampling fixes evidence $\overrightarrow{e}$ and generates $100\%$ usable samples after discarding the initial burn-in phase ($K$ sweeps).
4. **Deterministic or Near-Deterministic CPTs ($P \approx 0$ or $P \approx 1$)**: Exercise caution with standard Gibbs sampling. Near-zero probabilities create high-probability energy barriers that trap the sampler in local modes. In such topologies, block updates or exact inference methods (e.g., Variable Elimination) are preferred.
