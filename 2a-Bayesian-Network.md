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

