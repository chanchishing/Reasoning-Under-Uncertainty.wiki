# 1. Introduction to Bayesian Networks

## 1.1 Definition, Graphical Representation, and Structural Purpose

A **Bayesian Network** (also referred to as a **Bayes Net** or **BN**) is a compact probabilistic data structure that represents the full joint probability distribution over a set of random variables $X_1, X_2, \dots, X_n$ using a Directed Acyclic Graph (DAG).

In reasoning under uncertainty, artificial intelligence agents encounter severe computational bottlenecks when scaling to high-dimensional domains. A general joint probability distribution over $n$ Boolean random variables requires storing $2^n - 1$ independent parameters. Evaluating joint queries directly over this unconstrained table quickly becomes intractable in memory and execution time.

A Bayesian Network overcomes this exponential parameter growth by visually and algorithmically capturing **conditional independence relationships** inherent in the domain. The structural purpose of a Bayes Net is twofold:
1. **Qualitative Representation**: A visual graph topology where random variables are nodes and direct probabilistic or causal dependencies are directed arcs (edges).
2. **Quantitative Representation**: A collection of local probability distributions (Conditional Probability Tables) associated with each variable, defining how a node depends strictly on its immediate parent nodes.

By embedding conditional independence assertions into graph topology, a Bayesian Network allows the full joint distribution to factorize into smaller local distributions, dramatically reducing spatial and computational complexity.

## 1.2 Network Components: Nodes, Directed Arcs, and Conditional Probability Tables (CPTs)

A Bayesian Network consists of three core structural components:

### 1.2.1 Nodes (Random Variables)
Each node in a Bayesian Network represents a discrete or continuous random variable $X_i$:
* Nodes can represent unobserved states (e.g., medical conditions or hidden causes like $\text{Fire}$ or $\text{Cancer}$).
* Nodes can represent observable evidence (e.g., sensor readings or symptoms like $\text{Smoke}$, $\text{Alarm}$, or $\text{Dyspnea}$).
* For discrete Boolean domains, a node $X_i$ takes on binary states $X_i \in \{\text{True}, \text{False}\}$, though multi-state categorical or continuous continuous distributions are also supported.

### 1.2.2 Directed Arcs (Parent-Child Dependencies)
Directed arrows (arcs) connect pairs of nodes to define probabilistic influence:
* An arc pointing from node $X_i$ to node $X_j$ ($X_i \to X_j$) indicates that $X_i$ has a direct influence on $X_j$.
* Under this connection, $X_i$ is designated as a **parent** of $X_j$, and $X_j$ is a **child** of $X_i$.
* The set of all parents for a given node $X_i$ is formally denoted as $\text{Parents}(X_i)$.
* The graph must strictly remain acyclic (no directed paths leading from a node back to itself), ensuring a valid, non-circular joint probability distribution.

### 1.2.3 Conditional Probability Tables (CPTs)
Every node $X_i$ in the network is parameterized by a **Conditional Probability Table (CPT)**:
* The CPT quantifies the conditional probability distribution $P(X_i \mid \text{Parents}(X_i))$, which measures the likelihood of each state of $X_i$ given every possible combination of states of its parent nodes.
* **Root Nodes**: Nodes without parents ($\text{Parents}(X_i) = \emptyset$) have no incoming arcs. Their CPT reduces to an unconditioned **prior probability distribution** $P(X_i)$.
* **Child Nodes**: Nodes with one or more parents require a conditional table specifying $P(X_i = \text{True} \mid \text{Parents}(X_i))$ for all parent truth assignments. Because probabilities over the states of $X_i$ must sum to $1.0$, specifying $P(X_i = \text{True} \mid \text{Parents}(X_i))$ implicitly defines $P(X_i = \text{False} \mid \text{Parents}(X_i)) = 1 - P(X_i = \text{True} \mid \text{Parents}(X_i))$.

## 1.3 The Core Bayesian Network Factorization Theorem

### 1.3.1 General Factorization Formula

The foundational theorem of Bayesian Networks states that the full joint probability distribution of $n$ random variables $X_1, X_2, \dots, X_n$ is identically equal to the product of the local conditional probability distributions of each node given its parents:

$$P(X_1, X_2, \dots, X_n) = \prod\limits_{i=1}^{n} P(X_i \mid \text{Parents}(X_i))$$

#### Mathematical Intuition & Parameter Reduction
By the General Chain Rule of Probability, any joint distribution can be expanded without making any independence assumptions as:

$$P(X_1, X_2, \dots, X_n) = \prod\limits_{i=1}^{n} P(X_i \mid X_1, X_2, \dots, X_{i-1})$$

A Bayesian Network asserts the **Markov Blanket Assumption**: a node $X_i$ is conditionally independent of all its non-descendants given its immediate parents $\text{Parents}(X_i)$. 

Applying this conditional independence simplification to each term in the product converts the general condition $P(X_i \mid X_1, \dots, X_{i-1})$ directly into $P(X_i \mid \text{Parents}(X_i))$. 

This factorization yields exponential computational savings:
* **Unconstrained Full Joint Distribution**: Requires storing $O(2^n)$ independent parameters.
* **Bayesian Network Distribution**: If each node has at most $k$ parents ($k \ll n$), the total number of required parameters drops to $O(n \cdot 2^k)$, making large-scale probabilistic reasoning tractable.

### 1.3.2 Minimal 3-Node Example (Fire, Smoke, Alarm Topology)

To illustrate the factorization theorem, consider a classic 3-variable safety monitoring domain consisting of three Boolean random variables:
* $F$: Fire is present ($F \in \{\text{True}, \text{False}\}$)
* $S$: Smoke is detected ($S \in \{\text{True}, \text{False}\}$)
* $A$: Alarm rings ($A \in \{\text{True}, \text{False}\}$)

#### Network Topology
The domain dynamics dictate that $\text{Fire}$ causes both $\text{Smoke}$ and $\text{Alarm}$. Furthermore, given direct observation of $\text{Fire}$, knowing whether the alarm is sounding provides no additional information about the presence of smoke ($S \perp A \mid F$).

```mermaid
graph TD
    F[Fire] --> S[Smoke]
    F[Fire] --> A[Alarm]
```

In this structure:
* $F$ is a root node with $\text{Parents}(F) = \emptyset$.
* $S$ is a child node with $\text{Parents}(S) = \{F\}$.
* $A$ is a child node with $\text{Parents}(A) = \{F\}$.

#### Local Conditional Probability Tables (CPTs)
The quantitative parameters for this network are defined as follows:

1. **Root Node $F$ (Prior Probability)**:
   $$P(F = \text{True}) = 0.01 \implies P(F = \text{False}) = 0.99$$

2. **Child Node $S$ (Conditional Table $P(S \mid F)$)**:
   * $P(S = \text{True} \mid F = \text{True}) = 0.90$
   * $P(S = \text{True} \mid F = \text{False}) = 0.05$

3. **Child Node $A$ (Conditional Table $P(A \mid F)$)**:
   * $P(A = \text{True} \mid F = \text{True}) = 0.95$
   * $P(A = \text{True} \mid F = \text{False}) = 0.02$

#### Step-by-Step Factorization Derivation
We prove how the full joint distribution $P(F, S, A)$ factorizes under this graph topology using the standard LaTeX alignment format:

$$\begin{alignat*}{4}
&& P(F, S, A) &= P(F) \cdot P(S \mid F) \cdot P(A \mid F, S) && \text{Apply General Chain Rule of Probability} \\
&& &= P(F) \cdot P(S \mid F) \cdot P(A \mid F) && \because A \perp S \mid F \text{ (Conditional Independence of } A \text{ and } S \text{ given } F\text{)} \\
\end{alignat*}$$

Thus, the 8-entry joint probability table $P(F, S, A)$ is completely specified by just $1 + 2 + 2 = 5$ independent parameters, demonstrating the power of Bayesian Network factorization.
