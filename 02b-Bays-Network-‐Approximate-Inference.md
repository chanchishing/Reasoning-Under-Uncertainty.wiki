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
