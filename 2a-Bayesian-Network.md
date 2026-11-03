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

A Bayesian Network asserts the **Local Markov Property** (also known as the Parental Markov Condition): a node $X_i$ is conditionally independent of all its non-descendants given its immediate parents $\text{Parents}(X_i)$. 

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

2. **Child Node $S$ (Conditional Table $P(S \mid F) $)**:
   * $P(S = \text{True} \mid F = \text{True}) = 0.90$
   * $P(S = \text{True} \mid F = \text{False}) = 0.05$

3. **Child Node $A$ (Conditional Table $P(A \mid F) $)**:
   * $P(A = \text{True} \mid F = \text{True}) = 0.95$
   * $P(A = \text{True} \mid F = \text{False}) = 0.02$

#### Step-by-Step Factorization Derivation
We prove how the full joint distribution $P(F, S, A)$ factorizes under this graph topology:

$$\begin{alignat*}{4}
&& P(F, S, A) &= P(F) \cdot P(S \mid F) \cdot P(A \mid F, S) && \text{Apply General Chain Rule of Probability} \\
&& &= P(F) \cdot P(S \mid F) \cdot P(A \mid F) && \because A \perp S \mid F \text{ (Conditional Independence of } A \text{ and } S \text{ given } F\text{)} \\
\end{alignat*}$$

Thus, the 8-entry joint probability table $P(F, S, A)$ is completely specified by just $1 + 2 + 2 = 5$ independent parameters, demonstrating the power of Bayesian Network factorization.

# 2. Constructing Bayesian Networks

## 2.1 Qualitative and Quantitative Network Construction (Medical Diagnostic Example)

Constructing a Bayesian Network involves two distinct modeling phases: **Qualitative Construction**, which defines the graphical topology (nodes and directed causal arcs), and **Quantitative Parameterization**, which populates the local Conditional Probability Tables (CPTs) for each node.

To illustrate this two-phase methodology, we examine the medical diagnostic domain of lung cancer introduced in the course lectures.

### 2.1.1 Qualitative Modeling: Variable Selection & Causal Structure ($P, S \to C \to X, B$)

Qualitative construction begins by identifying the key domain variables, defining their possible states, and drawing directed arcs from causes to effects to form a Directed Acyclic Graph (DAG).

#### Domain Variables and State Space
In our medical diagnostic scenario, a patient presents to a physician complaining of shortness of breath. The domain is modeled using five discrete Boolean random variables:

1. $P$ (**Pollution**): The level of environmental air pollution to which the patient is exposed.  
   $$\text{State Space: } P \in \{\text{High}, \text{Low}\}$$
2. $S$ (**Smoker**): Whether the patient is a tobacco smoker.  
   $$\text{State Space: } S \in \{\text{True}, \text{False}\}$$
3. $C$ (**Cancer**): Whether the patient has developed lung cancer.  
   $$\text{State Space: } C \in \{\text{True}, \text{False}\}$$
4. $X$ (**X-ray**): Whether a chest X-ray result is positive for lung cancer.  
   $$\text{State Space: } X \in \{\text{True}, \text{False}\}$$
5. $B$ (**Dyspnea / Shortness of Breath**): Whether the patient exhibits dyspnea.  
   $$\text{State Space: } B \in \{\text{True}, \text{False}\}$$

#### Establishing Causal Arcs
The network topology is established by mapping real-world causal relationships:
* **Root Causes**: Environmental pollution ($P$) and smoking habits ($S$) directly influence the likelihood of developing lung cancer ($C$). Thus, directed arcs point from $P \to C$ and $S \to C$, making $P$ and $S$ the parent nodes of $C$.
* **Observable Symptoms / Test Results**: Lung cancer ($C$) causes physical manifestations, namely positive X-ray findings ($X$) and dyspnea ($B$). Thus, directed arcs point from $C \to X$ and $C \to B$, making $C$ the parent node of both $X$ and $B$.

#### Network Topology (Top-to-Bottom Flow)

```mermaid
graph TD
    P[Pollution: High / Low] --> C[Cancer: True / False]
    S[Smoker: True / False] --> C[Cancer: True / False]
    C --> X[X-ray: True / False]
    C --> B[Dyspnea: True / False]
```

### 2.1.2 Quantitative Parameterization: Prior Distributions and CPT Tables

Once the graph topology is established, each node $X_i$ is parameterized by a Conditional Probability Table $P(X_i \mid \text{Parents}(X_i))$.

#### 1. Prior Distributions for Root Nodes ($\,\text{Parents} = \emptyset\,$)
Nodes without incoming arcs require unconditioned prior probability distributions representing population baseline frequencies:

* **Pollution ($P$)**: Assuming $90\%$ of the population lives in low pollution environments and $10\%$ in high pollution environments:
  $$P(P = \text{Low}) = 0.90 \implies P(P = \text{High}) = 0.10$$
* **Smoker ($S$)**: Assuming $30\%$ of the population smokes:
  $$P(S = \text{True}) = 0.30 \implies P(S = \text{False}) = 0.70$$

#### 2. Conditional Probability Table for Intermediate Cause ($C$)
The intermediate node $C$ has two binary parents ($P$ and $S$), requiring $2^2 = 4$ conditional entries specifying $P(C = \text{True} \mid P, S)$:

| Pollution ($P$) | Smoker ($S$) | $P(C = \text{True} \mid P, S)$ | $P(C = \text{False} \mid P, S)$ |
| :--- | :--- | :--- | :--- |
| $\text{High}$ | $\text{True}$ | $0.050$ | $0.950$ |
| $\text{High}$ | $\text{False}$ | $0.020$ | $0.980$ |
| $\text{Low}$ | $\text{True}$ | $0.030$ | $0.970$ |
| $\text{Low}$ | $\text{False}$ | $0.001$ | $0.999$ |

#### 3. Conditional Probability Tables for Symptom / Leaf Nodes ($X, B$)
The leaf nodes $X$ and $B$ each have a single parent ($C$), requiring $2^1 = 2$ conditional entries each:

* **X-ray ($X$) CPT**: Specifies sensitivity ($90\%$) and false positive rate ($20\%$):

| Cancer ($C$) | $P(X = \text{True} \mid C)$ | $P(X = \text{False} \mid C)$ |
| :--- | :--- | :--- |
| $\text{True}$ | $0.90$ | $0.10$ |
| $\text{False}$ | $0.20$ | $0.80$ |

* **Dyspnea ($B$) CPT**: Specifies sensitivity ($65\%$) and false positive rate ($30\%$ due to non-cancer causes like bronchitis or asthma):

| Cancer ($C$) | $P(B = \text{True} \mid C)$ | $P(B = \text{False} \mid C)$ |
| :--- | :--- | :--- |
| $\text{True}$ | $0.65$ | $0.35$ |
| $\text{False}$ | $0.30$ | $0.70$ |

## 2.2 Canonical Independence Structures

The graph structure of a Bayesian Network encodes explicit conditional independence assertions. Three fundamental canonical structures govern dependency flows across three-node configurations: **Causal Chains**, **Common Causes**, and **Common Effects**.

### 2.2.1 Causal Chains ($A \to B \to C$): Active vs. Blocked Paths & Independence

A causal chain represents a sequential cascade of influence where node $A$ causes node $B$, which in turn causes node $C$.

```mermaid
graph TD
    A[Node A: Smoker] --> B[Node B: Cancer]
    B --> C[Node C: X-ray]
```

#### Independence Property: $A \perp C \mid B$
In a causal chain:
1. **Unobserved Intermediate ($B$ Unobserved)**: Nodes $A$ and $C$ are **marginally dependent** ($A \not\perp C$). Knowing that a patient is a smoker ($A$) increases the likelihood of lung cancer ($B$), which subsequently increases the likelihood of a positive X-ray ($C$).
2. **Observed Intermediate ($B$ Observed)**: When node $B$ is directly observed as evidence, the path between $A$ and $C$ becomes **blocked**. Nodes $A$ and $C$ become **conditionally independent given $B$**:
   $$P(C \mid A, B) = P(C \mid B) \implies A \perp C \mid B$$

#### Mathematical Derivation of Causal Chain Independence
We prove that $P(C \mid A, B) = P(C \mid B)$ using the Bayesian Network factorization rule and standard probability definitions:

$$\begin{alignat*}{4}
&& P(A, B, C) &= P(A) \cdot P(B \mid A) \cdot P(C \mid B) && \text{Bayesian Network Factorization for } A \to B \to C \\
&& P(C \mid A, B) &= \dfrac{P(A, B, C)}{P(A, B)} && \text{Definition of Conditional Probability} \\
&& &= \dfrac{P(A) \cdot P(B \mid A) \cdot P(C \mid B)}{P(A) \cdot P(B \mid A)} && \text{Substitute } P(A, B, C) \text{ factorization and } P(A, B) = P(A)P(B \mid A) \\
&& &= P(C \mid B) && \text{Cancel common factors } P(A)P(B \mid A) \\
\end{alignat*}$$

#### Intuition
Once a patient's cancer status ($B$) is definitively known (e.g., $B = \text{True}$), learning whether the patient was a smoker ($A$) provides no additional information about the likelihood of a positive X-ray ($C$). The intermediate cause $B$ completely "screens off" the root cause $A$ from the leaf effect $C$.

#### Causal Chains in the 5-Node Diagnostic Model Example
In our 5-node medical diagnostic network ($P, S \to C \to X, B$), there are **4 distinct 3-node causal chains**:

1. **Chain 1 ($P \to C \to X$)**: $\text{Pollution} \to \text{Cancer} \to \text{X-ray}$
2. **Chain 2 ($P \to C \to B$)**: $\text{Pollution} \to \text{Cancer} \to \text{Dyspnea}$
3. **Chain 3 ($S \to C \to X$)**: $\text{Smoker} \to \text{Cancer} \to \text{X-ray}$
4. **Chain 4 ($S \to C \to B$)**: $\text{Smoker} \to \text{Cancer} \to \text{Dyspnea}$

All four chains share the identical path-blocking property: observing the presence or absence of Cancer ($C = \text{True}$ or $C = \text{False}$) blocks the flow of influence, rendering the root cause ($P$ or $S$) conditionally independent of the downstream symptom ($X$ or $B$).

### 2.2.2 Common Causes ($A \leftarrow B \to C$): Shared Cause & Independence Given Evidence

A common cause structure (also known as a fork) occurs when a single parent node $B$ directly influences two distinct child nodes, $A$ and $C$.

```mermaid
graph TD
    B[Node B: Cancer] --> A[Node A: X-ray]
    B --> C[Node C: Dyspnea]
```

#### Independence Property: $A \perp C \mid B$
In a common cause configuration:
1. **Unobserved Cause ($B$ Unobserved)**: The two effect nodes $A$ and $C$ are **marginally dependent** ($A \not\perp C$). Observing a positive X-ray ($A$) increases the probability that the patient has cancer ($B$), which in turn increases the probability that the patient exhibits dyspnea ($C$).
2. **Observed Cause ($B$ Observed)**: Once the common cause $B$ is observed, the connection between $A$ and $C$ is **blocked**. The two effects become **conditionally independent given $B$**:
   $$P(A, C \mid B) = P(A \mid B) \cdot P(C \mid B) \implies A \perp C \mid B$$

#### Mathematical Derivation of Common Cause Independence
We prove that $P(A, C \mid B) = P(A \mid B) \cdot P(C \mid B)$ under the common cause graph topology:

$$\begin{alignat*}{4}
&& P(A, B, C) &= P(B) \cdot P(A \mid B) \cdot P(C \mid B) && \text{Bayesian Network Factorization for } A \leftarrow B \to C \\
&& P(A, C \mid B) &= \dfrac{P(A, B, C)}{P(B)} && \text{Definition of Conditional Probability} \\
&& &= \dfrac{P(B) \cdot P(A \mid B) \cdot P(C \mid B)}{P(B)} && \text{Substitute } P(A, B, C) \text{ factorization} \\
&& &= P(A \mid B) \cdot P(C \mid B) && \text{Cancel common term } P(B) \\
\end{alignat*}$$

#### Intuition
If the physician already knows that the patient has lung cancer ($B = \text{True}$), discovering that the patient's X-ray is positive ($A = \text{True}$) yields no extra information regarding whether the patient has shortness of breath ($C$). The common cause $B$ accounts for the shared correlation between the symptoms.

### 2.2.3 Common Effects ($A \to B \leftarrow C$): V-Structure & Explaining Away Phenomenon

A common effect structure (also known as a inverted fork or **V-structure**) occurs when two independent parent nodes $A$ and $C$ converge on a single child node $B$.

```mermaid
graph TD
    A[Node A: Pollution] --> B[Node B: Cancer]
    C[Node C: Smoker] --> B
```

#### Independence Property: Active Path Upon Observing Evidence ($A \not\perp C \mid B$)
The behavior of a common effect structure is the exact inverse of causal chains and common causes:
1. **Unobserved Effect ($B$ Unobserved)**: The two cause nodes $A$ and $C$ are **marginally independent** ($A \perp C$). Whether a patient lives in a high pollution area ($A$) is physically independent of whether they choose to smoke ($C$):
   $$P(A, C) = P(A) \cdot P(C)$$
2. **Observed Effect ($B$ Observed)**: When the common effect node $B$ (or any of its descendants) is observed, the path between $A$ and $C$ becomes **activated**. The parent nodes become **conditionally dependent given $B$**:
   $$P(A \mid C, B) \neq P(A \mid B) \implies A \not\perp C \mid B$$

#### The Explaining Away Phenomenon
When common effect $B$ is observed (e.g., $B = \text{Cancer}$ is $\text{True}$), learning that one cause is present (e.g., $C = \text{Smoker}$ is $\text{True}$) reduces the posterior probability of the competing cause ($A = \text{Pollution}$ being $\text{High}$). 

The observation that the patient is a smoker **explains away** the presence of cancer, making high pollution a less necessary explanation for the observed effect.

#### Summary Comparison of Independence Structures

| Structure Type | Graph Topology | Condition | Path Status | Independence Relation |
| :--- | :--- | :--- | :--- | :--- |
| **Causal Chain** | $A \to B \to C$ | $B$ Unobserved | Active | $A \not\perp C$ |
| | | $B$ Observed | Blocked | $A \perp C \mid B$ |
| **Common Cause** | $A \leftarrow B \to C$ | $B$ Unobserved | Active | $A \not\perp C$ |
| | | $B$ Observed | Blocked | $A \perp C \mid B$ |
| **Common Effect (V-Structure)** | $A \to B \leftarrow C$ | $B$ Unobserved | Blocked | $A \perp C$ |
| | | $B$ Observed | Active | $A \not\perp C \mid B$ |

# 3. Probabilistic Reasoning & Step-by-Step Algebraic Derivations

## 3.1 Mathematical Foundation of the 5-Node Reference Architecture ($A, B \to C \to D, E$)

In probabilistic reasoning, a Bayesian Network allows us to perform exact inference by answering query questions about unobserved state variables given observed evidence. To establish mathematical rigor, we first establish the general algebraic derivations for the 5-node reference architecture ($A, B \to C \to D, E$), matching the concrete medical diagnostic topology ($P, S \to C \to X, B$).

```mermaid
graph TD
    A[Node A: Pollution / P] --> C[Node C: Cancer / C]
    B[Node B: Smoker / S] --> C
    C --> D[Node D: X-ray / X]
    C --> E[Node E: Dyspnea / B]
```

### 3.1.1 Algebraic Derivation of the Full Joint Distribution $P(A, B, C, D, E)$

By the General Chain Rule of Probability, the joint distribution of the five random variables $A, B, C, D, E$ without any conditional independence assumptions expands as:

$$
P(A, B, C, D, E) = P(A) \cdot P(B \mid A) \cdot P(C \mid A, B) \cdot P(D \mid A, B, C) \cdot P(E \mid A, B, C, D)
$$

Applying the structural conditional independence assertions encoded in the DAG topology:
1. $A$ and $B$ are root nodes with no parents ($\text{Parents}(A) = \emptyset, \text{Parents}(B) = \emptyset$), and are marginally independent: $P(B \mid A) = P(B)$.
2. $C$ depends directly only on its immediate parents $A$ and $B$: $\text{Parents}(C) = \{A, B\}$.
3. Leaf node $D$ is conditionally independent of all non-descendants given its parent $C$: $P(D \mid A, B, C) = P(D \mid C)$.
4. Leaf node $E$ is conditionally independent of all non-descendants given its parent $C$: $P(E \mid A, B, C, D) = P(E \mid C)$.

Substituting these local conditional distributions yields the core factorization formula:

$$
\begin{alignat*}{4}
&& P(A, B, C, D, E) &= P(A) \cdot P(B \mid A) \cdot P(C \mid A, B) \cdot P(D \mid A, B, C) \cdot P(E \mid A, B, C, D) && \text{General Chain Rule} \\
&& &= P(A) \cdot P(B) \cdot P(C \mid A, B) \cdot P(D \mid C) \cdot P(E \mid C) && \text{Apply Markov Property Simplifications} \\
\end{alignat*}
$$

### 3.1.2 Algebraic Derivation of Middle Node Marginal $P(C)$ via Parent Summation

Before evaluating downstream leaf nodes or computing posterior probabilities, we must compute the marginal probability $P(C = \text{True})$ of the intermediate node $C$.

Because $C$ depends directly on parents $A$ and $B$, $P(C)$ is obtained by marginalizing (summing out) all possible boolean combinations of $A$ and $B$ using the Law of Total Probability:

$$
\begin{alignat*}{4}
&& P(C) &= \sum\limits_{a \in \{a, \neg a\}} \sum\limits_{b \in \{b, \neg b\}} P(C, a, b) && \text{Law of Total Probability} \\
&& &= \sum\limits_{a \in \{a, \neg a\}} \sum\limits_{b \in \{b, \neg b\}} P(C \mid a, b) \cdot P(a, b) && \text{Definition of Conditional Probability} \\
&& &= \sum\limits_{a \in \{a, \neg a\}} \sum\limits_{b \in \{b, \neg b\}} P(C \mid a, b) \cdot P(a) \cdot P(b) && \because A \perp B \text{ (Marginal Independence of Root Causes)} \\
\end{alignat*}
$$

#### Numerical Calculation for $P(C = \text{True})$ in the Medical Domain
Using the parameters from Section 2.1:
* $P(P = \text{High}) = 0.10, \quad P(P = \text{Low}) = 0.90$
* $P(S = \text{True}) = 0.30, \quad P(S = \text{False}) = 0.70$
* $P(C \mid P_{\text{high}}, S_{\text{true}}) = 0.050, \quad P(C \mid P_{\text{high}}, S_{\text{false}}) = 0.020$
* $P(C \mid P_{\text{low}}, S_{\text{true}}) = 0.030, \quad P(C \mid P_{\text{low}}, S_{\text{false}}) = 0.001$

Expanding the four terms of the summation:

$$
\begin{alignat*}{4}
&& P(C) &= P(C \mid P_{\text{high}}, S_{\text{true}}) P(P_{\text{high}}) P(S_{\text{true}}) + P(C \mid P_{\text{high}}, S_{\text{false}}) P(P_{\text{high}}) P(S_{\text{false}}) && \\
&& &+ P(C \mid P_{\text{low}}, S_{\text{true}}) P(P_{\text{low}}) P(S_{\text{true}}) + P(C \mid P_{\text{low}}, S_{\text{false}}) P(P_{\text{low}}) P(S_{\text{false}}) && \\
&& &= (0.050 \times 0.10 \times 0.30) + (0.020 \times 0.10 \times 0.70) && \\
&& &+ (0.030 \times 0.90 \times 0.30) + (0.001 \times 0.90 \times 0.70) && \\
&& &= 0.00150 + 0.00140 + 0.00810 + 0.00063 && \\
&& &= 0.01163 && \\
\end{alignat*}
$$

Thus, the prior baseline likelihood of a patient having lung cancer in this population is $P(C = \text{True}) = 0.01163$ ($1.163\\%$), and $P(C = \text{False}) = 1 - 0.01163 = 0.98837$.

## 3.2 Diagnostic Reasoning (Child-to-Parent / Bottom-Up Inference)

Diagnostic reasoning involves updating beliefs about an unobserved underlying cause based on observed symptoms or evidence (inferring cause from effect).

### 3.2.1 General Algebraic Derivation of Posterior $P(C \mid E)$ and Child Marginal $P(E)$

Consider observing symptom $E$ (e.g., Dyspnea $B$). We wish to derive the posterior probability $P(C \mid E)$ of the parent node $C$.

#### Step 1: Child Marginal $P(E)$ Derivation
By the Law of Total Probability, the marginal probability of symptom $E$ is obtained by marginalizing over the parent variable $C$:

$$
\begin{alignat*}{4}
&& P(E) &= \sum\limits_{c \in \{c, \neg c\}} P(E, c) && \text{Law of Total Probability} \\
&& &= \sum\limits_{c \in \{c, \neg c\}} P(E \mid c) \cdot P(c) && \text{Definition of Conditional Probability} \\
&& &= P(E \mid C) P(C) + P(E \mid \neg C) P(\neg C) && \text{Expand Binary Summation} \\
\end{alignat*}
$$

#### Step 2: Posterior $P(C \mid E)$ Derivation
Applying Bayes' Rule:

$$
\begin{alignat*}{4}
&& P(C \mid E) &= \dfrac{P(E \mid C) \cdot P(C)}{P(E)} && \text{Apply Bayes' Rule} \\
&& &= \dfrac{P(E \mid C) \cdot P(C)}{P(E \mid C) P(C) + P(E \mid \neg C) P(\neg C)} && \text{Substitute Marginal Expansion of } P(E) \\
\end{alignat*}
$$

### 3.2.2 Step-by-Step Numerical Calculation: $P(\text{Cancer} \mid \text{Dyspnea})$

We apply this derivation to calculate $P(C = \text{True} \mid B = \text{True})$, the posterior probability of cancer given that the patient presents with shortness of breath.

#### Parameters:
* $P(C = \text{True}) = 0.01163 \implies P(C = \text{False}) = 0.98837$
* $P(B = \text{True} \mid C = \text{True}) = 0.65$
* $P(B = \text{True} \mid C = \text{False}) = 0.30$

#### 1. Marginal Probability of Dyspnea $P(B = \text{True})$:

$$
\begin{alignat*}{4}
&& P(B = \text{True}) &= P(B \mid C) P(C) + P(B \mid \neg C) P(\neg C) && \\
&& &= (0.65 \times 0.01163) + (0.30 \times 0.98837) && \\
&& &= 0.0075595 + 0.2965110 && \\
&& &= 0.3040705 && \\
\end{alignat*}
$$

#### 2. Diagnostic Posterior $P(C = \text{True} \mid B = \text{True})$:

$$
\begin{alignat*}{4}
&& P(C = \text{True} \mid B = \text{True}) &= \dfrac{P(B \mid C) P(C)}{P(B)} && \\
&& &= \dfrac{0.65 \times 0.01163}{0.3040705} && \\
&& &= \dfrac{0.0075595}{0.3040705} && \\
&& &\approx 0.02486 && \\
\end{alignat*}
$$

#### Interpretation
Observing shortness of breath ($B = \text{True}$) increases the patient's probability of having lung cancer from the baseline prior of $1.163\%$ to $2.486\%$ (more than doubling the posterior risk).

## 3.3 Predictive Reasoning (Parent-to-Child / Top-Down Inference)

Predictive reasoning involves updating beliefs about a downstream effect based on known prior conditions or causes (inferring effect from cause).


### 3.3.1 General Algebraic Derivation of Posterior $P(C \mid B_{\text{root}})$

Consider observing that root node $B$ (Smoker $S$) is $\text{True}$. We wish to calculate the predictive probability of intermediate node $C$ ($\text{Cancer}$).

#### Derivation:
Since $C$ depends on both root parents $A$ and $B$, when $B$ is observed, parent $A$ must be marginalized (summed out):

$$
\begin{alignat*}{4}
&& P(C \mid B) &= \sum\limits_{a \in \{a, \neg a\}} P(C, a \mid B) && \text{Law of Total Probability} \\
&& &= \sum\limits_{a \in \{a, \neg a\}} \dfrac{P(C, a, B)}{P(B)} && \text{Definition of Conditional Probability} \\
&& &= \sum\limits_{a \in \{a, \neg a\}} \dfrac{P(a) \cdot P(B) \cdot P(C \mid a, B)}{P(B)} && \text{Substitute Joint Factorization } P(C, a, B) \\
&& &= \sum\limits_{a \in \{a, \neg a\}} P(a) P(C \mid a, B) && \text{Cancel Common Term } P(B) \\
&& &= P(A = \text{High}) P(C \mid A_{\text{high}}, B) + P(A = \text{Low}) P(C \mid A_{\text{low}}, B) && \text{Expand Summation} \\
\end{alignat*}
$$

#### Detailed Derivation of Joint Term $P(C, a, B)$ via Topological Expansion
To expand the joint probability $P(C, a, B)$ into terms that map directly to the stored Conditional Probability Tables (CPTs), we expand by the General Chain Rule strictly in **topological order** (ordering parents before children: $A \to B \to C$):

$$
\begin{alignat*}{4}
&& P(C, a, B) &= P(a, B, C) && \text{Reorder Joint Variables} \\
&& &= P(a) \cdot P(B \mid a) \cdot P(C \mid a, B) && \text{Apply General Chain Rule in Topological Order} \\
&& &= P(a) \cdot P(B) \cdot P(C \mid a, B) && \because A \perp B \text{ (Marginal Independence of Root Nodes } A \text{ and } B\text{)} \\
\end{alignat*}
$$

**Why Topological Expansion Matters:**
1. **Prior Term $P(a)$**: Represents the unconditioned prior probability of root node $A$.
2. **Prior Term $P(B)$**: Because root causes $A$ and $B$ share no parents or unobserved common ancestors, they are marginally independent ($A \perp B$). Thus, $P(B \mid a)$ simplifies directly to $P(B)$.
3. **CPT Term $P(C \mid a, B)$**: Maps directly to the local Conditional Probability Table stored at child node $C$ given its parents.

*Note:* Expanding out of topological order (e.g., $P(a, B, C) = P(a) P(C \mid a) P(B \mid a, C) $) introduces non-CPT terms like $P(C \mid a)$ and diagnostic terms like $P(B \mid a, C)$, which are not directly available in the network tables.

### 3.3.2 Step-by-Step Numerical Calculation: $P(\text{Cancer} \mid \text{Smoker})$

We compute $P(C = \text{True} \mid S = \text{True})$, the predictive probability of lung cancer given that the patient is a smoker.

#### Parameters:
* $P(P = \text{High}) = 0.10, \quad P(P = \text{Low}) = 0.90$
* $P(C \mid P_{\text{high}}, S_{\text{true}}) = 0.050$
* $P(C \mid P_{\text{low}}, S_{\text{true}}) = 0.030$

#### Computation:

$$
\begin{alignat*}{4}
&& P(C = \text{True} \mid S = \text{True}) &= P(P_{\text{high}}) P(C \mid P_{\text{high}}, S_{\text{true}}) + P(P_{\text{low}}) P(C \mid P_{\text{low}}, S_{\text{true}}) && \\
&& &= (0.10 \times 0.050) + (0.90 \times 0.030) && \\
&& &= 0.0050 + 0.0270 && \\
&& &= 0.0320 && \\
\end{alignat*}
$$

#### Interpretation
Knowing that the patient is a smoker increases the predictive probability of developing cancer from the baseline prior of $1.163\%$ up to $3.200\%$.

## 3.4 Intercausal Reasoning (Mutual Causes & Explaining Away)

Intercausal reasoning involves updating beliefs about one root cause ($A = \text{Pollution}$) when evidence is obtained about another root cause ($B = \text{Smoker}$) given that their common effect ($C = \text{Cancer}$) or a downstream symptom ($E = \text{Dyspnea}$) has been observed.

### 3.4.1 General Algebraic Derivation of Root Posteriors $P(A \mid C)$ and $P(A \mid C, B)$

#### 1. Derivation of $P(A \mid C)$ (Single Cause Given Intermediate Effect)
Applying Bayes' Rule:

$$
\begin{alignat*}{4}
&& P(A \mid C) &= \dfrac{P(A, C)}{P(C)} && \text{Bayes' Rule} \\
&& &= \dfrac{\sum\limits_{b} P(A, b, C)}{P(C)} && \text{Marginalize Root Parent } B \\
&& &= \dfrac{\sum\limits_{b} P(A) P(b) P(C \mid A, b)}{P(C)} && \text{Substitute Joint Factorization} \\
&& &= \dfrac{P(A) \sum\limits_{b} P(b) P(C \mid A, b)}{P(C)} && \text{Factor out } P(A) \\
\end{alignat*}
$$

#### 2. Derivation of $P(A \mid C, B)$ (Root Posterior Given Effect AND Competing Cause)
When both effect $C$ and competing cause $B$ are observed:

$$
\begin{alignat*}{4}
&& P(A \mid C, B) &= \dfrac{P(A, B, C)}{P(B, C)} && \text{Definition of Conditional Probability} \\
&& &= \dfrac{P(A) P(B) P(C \mid A, B)}{P(B) P(C \mid B)} && \text{Factor Numerator and Denominator} \\
&& &= \dfrac{P(A) P(C \mid A, B)}{P(C \mid B)} && \text{Cancel Common Term } P(B) \\
\end{alignat*}
$$

### 3.4.2 Step-by-Step Numerical Calculation: $P(\text{Pollution} \mid \text{Cancer})$ vs. $P(\text{Pollution} \mid \text{Cancer}, \text{Smoker})$

We now numerically demonstrate the **explaining away phenomenon** by comparing the posterior probability of High Pollution given Cancer alone versus given both Cancer and Smoking.

#### Parameters:
* $P(P = \text{High}) = 0.10, \quad P(P = \text{Low}) = 0.90$
* $P(S = \text{True}) = 0.30, \quad P(S = \text{False}) = 0.70$
* $P(C = \text{True}) = 0.01163$
* $P(C = \text{True} \mid S = \text{True}) = 0.0320$

#### 1. Calculation of $P(P = \text{High} \mid C = \text{True})$:

$$
\begin{alignat*}{4}
&& P(P_{\text{high}} \mid C) &= \dfrac{P(P_{\text{high}}) \left[ P(S_{\text{true}}) P(C \mid P_{\text{high}}, S_{\text{true}}) + P(S_{\text{false}}) P(C \mid P_{\text{high}}, S_{\text{false}}) \right]}{P(C)} && \\
&& &= \dfrac{0.10 \times \left[ (0.30 \times 0.050) + (0.70 \times 0.020) \right]}{0.01163} && \\
&& &= \dfrac{0.10 \times [ 0.0150 + 0.0140 ]}{0.01163} && \\
&& &= \dfrac{0.10 \times 0.0290}{0.01163} && \\
&& &= \dfrac{0.00290}{0.01163} && \\
&& &\approx 0.24936 \quad (24.936\\%) && \\
\end{alignat*}
$$

Learning that the patient has cancer increases the posterior probability of high pollution exposure from $10\%$ to $24.936\%$.

#### 2. Calculation of $P(P = \text{High} \mid C = \text{True}, S = \text{True})$:

$$
\begin{alignat*}{4}
&& P(P_{\text{high}} \mid C, S_{\text{true}}) &= \dfrac{P(P_{\text{high}}) P(C \mid P_{\text{high}}, S_{\text{true}})}{P(C \mid S_{\text{true}})} && \\
&& &= \dfrac{0.10 \times 0.050}{0.0320} && \\
&& &= \dfrac{0.0050}{0.0320} && \\
&& &= 0.15625 \quad (15.625\\%) && \\
\end{alignat*}
$$

#### Theoretical Conclusion & Intuition of Explaining Away
Comparing the two posteriors:
* $P(P = \text{High} \mid C = \text{True}) = 24.936\\%$
* $P(P = \text{High} \mid C = \text{True}, S = \text{True}) = 15.625\\%$

When cancer is observed ($C = \text{True}$), learning that the patient is a smoker ($S = \text{True}$) **explains away** the cancer diagnosis. Because smoking is a strong independent cause of cancer, discovering that the patient smokes significantly reduces the likelihood that high pollution was the primary underlying cause (dropping the posterior from $24.936\\%$ down to $15.625\\%$).

# 4. Mathematical Reference & Teaser for Approximate Inference

## 4.1 Summary Matrix of Exact Bayes Net Inference Formulas (5-Node Reference Model)

To serve as a quick-reference guide for problem-solving, this section summarizes the exact mathematical formulas for the abstract 5-node reference Bayesian Network ($A, B \to C \to D, E$), matching the concrete medical diagnostic domain ($P, S \to C \to X, B$).

```mermaid
graph TD
    A[Node A: Root Cause 1] --> C[Node C: Intermediate Cause]
    B[Node B: Root Cause 2] --> C
    C --> D[Node D: Leaf Symptom 1]
    C --> E[Node E: Leaf Symptom 2]
```

### 4.1.1 Summary Matrix of Exact Inference Equations

| Inference Task | Target Query | Exact Mathematical Expression | Computational Notes |
| :--- | :--- | :--- | :--- |
| **Full Joint Distribution** | $P(A, B, C, D, E)$ | $P(A) P(B) P(C \mid A, B) P(D \mid C) P(E \mid C)$ | Direct factorization via Local Markov Property. |
| **Middle Node Marginal** | $P(C)$ | $\sum\limits_{a \in \{a, \neg a\}} \sum\limits_{b \in \{b, \neg b\}} P(C \mid a, b) P(a) P(b)$ | Sums out root causes $A$ and $B$ over prior distributions. |
| **Leaf Node Marginal** | $P(D)$ | $P(D \mid C) P(C) + P(D \mid \neg C) P(\neg C)$ | Marginally sums over intermediate cause state $C$. |
| **Diagnostic Posterior** | $P(C \mid D)$ | $\dfrac{P(D \mid C) P(C)}{P(D)}$ | Bottom-up inference via Bayes' Rule given leaf evidence $D$. |
| **Predictive Posterior** | $P(C \mid B)$ | $\sum\limits_{a \in \{a, \neg a\}} P(a) P(C \mid a, B)$ | Top-down inference summing out unobserved root parent $A$. |
| **Root Diagnostic Posterior** | $P(A \mid D)$ | $\dfrac{P(A) \sum\limits_{b} \sum\limits_{c} P(b) P(c \mid A, b) P(D \mid c)}{\sum\limits_{a} \sum\limits_{b} \sum\limits_{c} P(a) P(b) P(c \mid a, b) P(D \mid c)}$ | Bottom-up marginalization of root cause given leaf evidence $D$. |
| **Intercausal Posterior** | $P(A \mid C, B)$ | $\dfrac{P(A) P(C \mid A, B)}{P(C \mid B)}$ | Demonstrates explaining away when both effect $C$ and competing cause $B$ are observed. |

## 4.2 Teaser for Module 2b: Approximate Inference Paradigms (Rejection & Gibbs Sampling Formulations)

While exact probabilistic inference using variable elimination or join tree algorithms is highly efficient for small DAGs, exact inference in arbitrarily structured Bayesian Networks is **$NP$-hard**. As the number of variables $n$ and network connectivity grow, calculating exact joint sums becomes computationally intractable.

To address this scalability challenge, **Module 2b** introduces **Approximate Inference Algorithms** based on stochastic simulation and sampling.

### 4.2.1 Rejection Sampling

**Rejection Sampling** is a Monte Carlo algorithm that generates full state samples from the network's prior distribution and rejects those that do not match the observed evidence.

#### Algorithmic Mechanism:
1. Sample each variable in topological order according to its local CPT:
   * Sample $a \sim P(A)$, $b \sim P(B)$
   * Sample $c \sim P(C \mid a, b)$
   * Sample $d \sim P(D \mid c)$, $e \sim P(E \mid c)$
2. If the generated sample matches the observed evidence $\mathbf{e}$ (e.g., $E = \text{True}$), accept the sample; otherwise, **reject** and discard it.
3. Estimate the posterior probability $\hat{P}(X \mid \mathbf{e})$ as the ratio of accepted samples matching query state $X$:

$$\hat{P}(X \mid \mathbf{e}) = \dfrac{N_{\text{matching}}(X, \mathbf{e})}{N_{\text{matching}}(\mathbf{e})}$$

#### Limitation:
When the observed evidence $\mathbf{e}$ is rare (e.g., $P(\mathbf{e}) \ll 0.01$), the vast majority of generated samples are rejected, causing extreme variance and low computational efficiency.

### 4.2.2 Gibbs Sampling (Markov Chain Monte Carlo - MCMC)

To avoid discarding samples, **Gibbs Sampling** fixes the evidence variables $\mathbf{E} = \mathbf{e}$ and iteratively re-samples non-evidence variables one at a time conditional on their local neighborhood.

#### The Role of the Markov Blanket:
As distinguished in Section 1.3.1, while the *Local Markov Property* conditions a node on its parents for factorization, Gibbs Sampling relies on the **Markov Blanket**:

$$\text{MB}(X_i) = \text{Parents}(X_i) \cup \text{Children}(X_i) \cup \text{Co-Parents}(X_i)$$

A node $X_i$ is conditionally independent of all other variables in the network given its Markov Blanket $\text{MB}(X_i)$.

#### Local Conditional Sampling Probability:
The conditional sampling distribution for node $X_i$ given all other current state assignments reduces strictly to its Markov Blanket terms:

$$\begin{alignat*}{4}
&& P(X_i \mid \mathbf{X} \setminus \{X_i\}) &= P(X_i \mid \text{MB}(X_i)) && \text{Markov Blanket Independence Property} \\
&& &= \alpha \cdot P(X_i \mid \text{Parents}(X_i)) \prod\limits_{Y_j \in \text{Children}(X_i)} P(Y_j \mid \text{Parents}(Y_j)) && \text{Local CPT Product Factorization} \\
\end{alignat*}$$

where $\alpha = \dfrac{1}{\sum\limits_{x_i} P(x_i \mid \text{MB}(x_i))}$ is the normalization constant.

By sweeping through all unobserved variables and updating them according to this local transition probability, Gibbs Sampling constructs a Markov Chain whose stationary distribution converges to the true joint posterior distribution $P(\mathbf{X} \mid \mathbf{e})$.
