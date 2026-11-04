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
To understand how stochastic simulation models random variables, consider a standard fair coin with state space $X \in \{\text{Heads}, \text{Tails}\}$, where the true underlying probabilities are:

$$P(X = \text{Heads}) = 0.5, \quad P(X = \text{Tails}) = 0.5$$

We simulate a coin flip computationally by generating a pseudo-random decimal $u$ from a continuous Uniform distribution $U(0, 1)$ or an integer $r$ from a discrete Uniform distribution over $[1, 100]$:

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

$$\{62, 23, 54, 21, 89\}$$

Evaluating each generated number against our decision boundary yields the following sequence of sample outcomes:

1. $r_1 = 62 > 50 \implies \text{Tails}$
2. $r_2 = 23 \le 50 \implies \text{Heads}$
3. $r_3 = 54 > 50 \implies \text{Tails}$
4. $r_4 = 21 \le 50 \implies \text{Heads}$
5. $r_5 = 89 > 50 \implies \text{Tails}$

The resulting sample set is $\{\text{Tails}, \text{Heads}, \text{Tails}, \text{Heads}, \text{Tails}\}$.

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

The algorithm relies on the **Topological Sampling Order** of the Directed Acyclic Graph (DAG). In a Bayesian Network, a topological ordering is a sequential ordering of random variables $X_1, X_2, \dots, X_n$ such that for every directed arc $X_i \to X_j$, the parent node $X_i$ appears before the child node $X_j$ in the sequence ($\text{Parents}(X_j) \subseteq \{X_1, \dots, X_{j-1}\}$).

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

Mathematically, to sample a discrete binary random variable $X_i \in \{\text{True}, \text{False}\}$ with conditional probability $p = P(X_i = \text{True} \mid \text{Parents}(X_i))$, draw a pseudo-random floating-point number $u \sim \text{Uniform}(0, 1)$:

$$\begin{alignat*}{4}
&& x_i = \begin{cases} \text{True}, & \text{if } u \le p \\
                       \text{False}, & \text{if } u > p 
         \end{cases} &&
\end{alignat*}$$

Repeating this process over all $n$ nodes generates one complete joint sample $\overrightarrow{s} = (x_1, x_2, \dots, x_n)$.

### 2.1.2 Step-by-Step Numerical Walkthrough (5-Node Medical Network Example)

Consider the 5-node medical diagnostic Bayesian Network containing random variables:
* $P \in \{\text{High}, \text{Low}\}$ (Pollution)
* $S \in \{\text{True}, \text{False}\}$ (Smoker)
* $C \in \{\text{True}, \text{False}\}$ (Cancer)
* $X \in \{\text{True}, \text{False}\}$ (X-ray)
* $B \in \{\text{True}, \text{False}\}$ (Dyspnea / Shortness of Breath)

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

Once a large batch of $N$ full joint samples $\mathcal{S} = \{\overrightarrow{s}_1, \overrightarrow{s}_2, \dots, \overrightarrow{s}_N\}$ has been generated via Prior Sampling, any unconditioned marginal probability $P(X_i = x)$ for a target variable $X_i$ can be estimated empirically.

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

---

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
