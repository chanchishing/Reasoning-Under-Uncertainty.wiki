# 1. Probabilistic Inference

## 1.1 Knowledge Base & Full Joint Distribution

### 1.1.1 The Russell & Norvig Dentistry Example
In artificial intelligence and knowledge representation under uncertainty, probabilistic inference provides a formal mathematical framework to draw conclusions from data given observable evidence.

The classic domain example introduced from Russell & Norvig's *Artificial Intelligence: A Modern Approach* involves a patient visiting a dentist. The patient presents with a symptom and undergoes an examination. The scenario is governed by three Boolean random variables:
* $\text{Cavity} \in \{\text{true}, \text{false}\}$: The underlying state of interest (whether the patient has a dental cavity).
* $\text{Toothache} \in \{\text{true}, \text{false}\}$: A reported symptom (whether the patient feels tooth pain).
* $\text{Catch} \in \{\text{true}, \text{false}\}$: An examination observation (whether the dentist's steel probe catches on the tooth).

### 1.1.2 Full Joint Distribution Representation & Table Structure
The full joint probability distribution specifies the probability of every possible atomic state (every combination of assignments to all random variables in the domain). For $n = 3$ Boolean variables, there are $2^3 = 8$ atomic events.

The full joint distribution table $P(\text{Cavity}, \text{Toothache}, \text{Catch})$ is structured as follows:

| $\text{Cavity}$ | $\text{Toothache} = \text{true}, \text{Catch} = \text{true}$ | $\text{Toothache} = \text{true}, \text{Catch} = \text{false}$ | $\text{Toothache} = \text{false}, \text{Catch} = \text{true}$ | $\text{Toothache} = \text{false}, \text{Catch} = \text{false}$ |
| :--- | :--- | :--- | :--- | :--- |
| $\text{true}$ | $0.108$ | $0.012$ | $0.072$ | $0.008$ |
| $\text{false}$ | $0.016$ | $0.064$ | $0.144$ | $0.576$ |

To lookup atomic probabilities from the table:
* $P(\text{Cavity} = \text{true} \land \text{Toothache} = \text{true} \land \text{Catch} = \text{true}) = 0.108$
* $P(\text{Cavity} = \text{true} \land \text{Toothache} = \text{false} \land \text{Catch} = \text{false}) = 0.008$

All $8$ probabilities sum to $1.0$:
$$0.108 + 0.012 + 0.072 + 0.008 + 0.016 + 0.064 + 0.144 + 0.576 = 1.0$$

## 1.2 Marginalization (Summing Out Unobserved Variables)

### 1.2.1 Mathematical Formulation of Marginal Probability
When we want to compute the distribution of a subset of variables (e.g., $P(\text{Cavity}) $) from a joint distribution, we eliminate the unobserved or nuisance variables by summing their probabilities over all their possible states. This algebraic process is known as **marginalization** or **summing out**.

For a set of query variables $X$ and unobserved variables $Y$, the marginal probability is defined as:

$$P(X) = \sum\limits_{y \in Y} P(X, Y = y)$$

### 1.2.2 Computing Unconditioned Probabilities from Joint Distributions
To calculate the unconditioned marginal probability $P(\text{Cavity} = \text{true})$, we sum over all combinations of $\text{Toothache}$ and $\text{Catch}$:

$$\begin{alignat*}{4}
&& P(\text{Cavity} = \text{true}) &= \sum\limits_{t \in \text{Toothache}} \sum\limits_{c \in \text{Catch}} P(\text{Cavity} = \text{true}, \text{Toothache} = t, \text{Catch} = c) && \text{Definition of Marginalization} \\
&& &= P(\text{true}, \text{true}, \text{true}) + P(\text{true}, \text{true}, \text{false}) + P(\text{true}, \text{false}, \text{true}) + P(\text{true}, \text{false}, \text{false}) && \text{Expand all atomic events} \\
&& &= 0.108 + 0.012 + 0.072 + 0.008 && \text{Substitute table probabilities} \\
&& &= 0.20 && \text{Evaluate sum} \\
\end{alignat*}$$

Thus, the marginal probability of having a cavity is $P(\text{Cavity} = \text{true}) = 0.20$ (or $20\\%$).

## 1.3 Posterior Probability & Normalization

### 1.3.1 Computing Conditional Distributions with Evidence
In diagnostic reasoning, we observe evidence $E$ (e.g., $\text{Toothache} = \text{true}$) and wish to compute the posterior probability of a query variable $X$ (e.g., $\text{Cavity}$).

By the definition of conditional probability:

$$P(X \mid E) = \dfrac{P(X, E)}{P(E)} = \dfrac{\sum\limits_{y \in Y} P(X, E, Y = y)}{P(E)}$$

For $P(\text{Cavity} = \text{true} \mid \text{Toothache} = \text{true})$:

$$\begin{alignat*}{4}
&& P(\text{Cavity} = \text{true} \mid \text{Toothache} = \text{true}) &= \dfrac{P(\text{Cavity} = \text{true}, \text{Toothache} = \text{true})}{P(\text{Toothache} = \text{true})} && \text{Conditional Probability Definition} \\
&& &= \dfrac{0.108 + 0.012}{0.108 + 0.012 + 0.016 + 0.064} && \text{Sum out Catch in numerator and denominator} \\
&& &= \dfrac{0.120}{0.200} && \text{Evaluate sums} \\
&& &= 0.60 && \text{Simplify fraction} \\
\end{alignat*}$$

Similarly, using the complement rule $P(\neg \text{Cavity} \mid \text{Toothache}) = 1 - P(\text{Cavity} \mid \text{Toothache})$:

$$\begin{alignat*}{4}
&& P(\text{Cavity} = \text{false} \mid \text{Toothache} = \text{true}) &= \dfrac{P(\text{Cavity} = \text{false}, \text{Toothache} = \text{true})}{P(\text{Toothache} = \text{true})} && \text{Conditional Probability Definition} \\
&& &= \dfrac{0.016 + 0.064}{0.108 + 0.012 + 0.016 + 0.064} && \text{Sum out Catch in numerator and denominator} \\
&& &= \dfrac{0.080}{0.200} && \text{Evaluate sums} \\
&& &= 0.40 && \text{Simplify fraction} \\
\end{alignat*}$$

### 1.3.2 Normalization Constant ($\alpha$) and General Inference Procedure
Notice that the denominator $P(E) = P(\text{Toothache} = \text{true}) = 0.200$ is identical for both $P(\text{Cavity} = \text{true} \mid e)$ and $P(\text{Cavity} = \text{false} \mid e)$.

Because the posterior probabilities over all states of the query variable must sum to $1.0$, we can view $1 / P(E)$ as a normalizing constant $\alpha$:

$$\alpha = \dfrac{1}{P(E)} = \dfrac{1}{0.200} = 5.0$$

Instead of computing $P(E)$ explicitly, we can compute the unnormalized joint vector $\mathbf{Q}$:

$$\mathbf{Q} = \left\langle P(\text{Cavity} = \text{true}, \text{Toothache} = \text{true}), P(\text{Cavity} = \text{false}, \text{Toothache} = \text{true}) \right\rangle = \langle 0.120, 0.080 \rangle$$

We then apply $\alpha$ to ensure the distribution sums to $1$:

$$P(\mathbf{Cavity} \mid \text{Toothache} = \text{true}) = \alpha \cdot \langle 0.120, 0.080 \rangle = 5.0 \cdot \langle 0.120, 0.080 \rangle = \langle 0.60, 0.40 \rangle$$

#### General Probabilistic Inference Procedure
For a query variable $X$, observed evidence variables $E = e$, and unobserved variables $Y$:

$$P(X \mid E = e) = \alpha \cdot P(X, E = e) = \alpha \cdot \sum\limits_{y \in Y} P(X, E = e, Y = y)$$

where $\alpha$ is determined by enforcing the normalization constraint:

$$\sum\limits_{x \in X} P(X = x \mid E = e) = 1.0 \implies \alpha = \dfrac{1}{\sum\limits_{x \in X} \sum\limits_{y \in Y} P(X = x, E = e, Y = y)}$$

## 1.4 Computational Complexity of Joint Distributions

While the full joint distribution serves as a complete knowledge base from which any probabilistic query can be answered, storing and manipulating it directly is computationally intractable for complex AI domains.

For $n$ discrete Boolean random variables:
* **Space Complexity**: The joint distribution table requires storing $2^n - 1$ independent probability values.
* **Time Complexity**: Summing out unobserved variables requires $O(2^n)$ operations per inference query.

As $n$ grows (e.g., $n = 100$ variables in a medical diagnostic system), $2^{100} \approx 1.26 \times 10^{30}$ entries, which exceeds physical storage limits and processing capabilities. This exponential bottleneck motivates the need for **variable independence** and **conditional independence** to factorize the full joint distribution into compact representations.


# 2. Variable Independence

## 2.1 Concept of Absolute (Marginal) Independence

### 2.1.1 Extending Joint Distributions (The Weather Variable Example)
In Section 1, the full joint probability distribution for the dental domain was constructed using three boolean random variables: $\text{Cavity}$, $\text{Toothache}$, and $\text{Catch}$. This domain contained $2^3 = 8$ atomic entries in its full joint probability table.

Now, consider expanding the knowledge base by adding an unrelated variable from outside the medical domain, such as $\text{Weather}$. Suppose the random variable $\text{Weather}$ can take on one of four discrete categorical states:

$$\text{Weather} \in \{\text{Sunny}, \text{Rain}, \text{Cloudy}, \text{Snow}\}$$

If a single joint distribution table is constructed naively across all four variables, the number of total atomic combinations expands multiplicatively:

$$\text{Table Size} = 2 \times 2 \times 2 \times 4 = 32 \text{ entries}$$

Evaluating the physical relationship between these variables reveals a fundamental disconnect: whether a patient has a cavity has no physical or causal influence on meteorological conditions. Observing that $\text{Weather} = \text{Cloudy}$ provides no additional insight or evidence regarding whether the patient has a cavity, toothache, or catch.

When learning the state of one random variable leaves the probability distribution of another random variable completely unchanged, the two variables are defined as **independent**.

### 2.1.2 Mathematical Definition & Properties
Two random variables $X$ and $Y$ possess **absolute independence** (also referred to as **marginal independence**) if and only if observing evidence for $Y$ does not alter the belief state regarding $X$.

Mathematically, absolute independence is defined by the equality:

$$P(X \mid Y) = P(X)$$

Symmetrically, observing $X$ provides no information about $Y$:

$$P(Y \mid X) = P(Y)$$

Using the general product rule of probability, the joint probability distribution of two absolutely independent variables factors cleanly into the product of their individual marginal distributions:

$$\begin{alignat*}{4}
&& P(X, Y) &= P(X \mid Y) P(Y) && \text{By general Product Rule of probability} \\
&& &= P(X) P(Y) && \because P(X \mid Y) = P(X) \text{ under absolute independence}
\end{alignat*}$$

This property generalizes to a vector of $n$ mutually independent random variables $\overrightarrow{X} = (X_1, X_2, \dots, X_n)^T$:

$$P(X_1, X_2, \dots, X_n) = \prod\limits_{i=1}^{n} P(X_i)$$

Applying this factorization property to the extended dentistry and weather domain splits the 32-entry joint distribution into two separate, smaller distributions:

$$P(\text{Toothache}, \text{Catch}, \text{Cavity}, \text{Weather}) = P(\text{Toothache}, \text{Catch}, \text{Cavity}) \cdot P(\text{Weather})$$

### 2.1.3 Classic Example: Independent Coin Flips
A foundational example of absolute variable independence is a sequence of $n$ repeated coin flips using a fair coin.

Let $C_i \in \{\text{Heads}, \text{Tails}\}$ represent the outcome of the $i$-th coin flip, where the prior probability distribution for any flip is given by $P(C_i = \text{Heads}) = 0.5$ and $P(C_i = \text{Tails}) = 0.5$.

Because each flip is memoryless and physically isolated from preceding trials, observing the outcome of the first $k-1$ flips alters nothing about the probability of the $k$-th flip:

$$P(C_k = \text{Heads} \mid C_1, C_2, \dots, C_{k-1}) = P(C_k = \text{Heads}) = 0.5$$

Without independence, representing the full joint distribution of $n$ boolean coin flips requires storing a joint table of size $2^n$ containing $2^n - 1$ independent probability parameters.

Under absolute independence, the joint probability factors completely:

$$P(C_1, C_2, \dots, C_n) = \prod\limits_{i=1}^{n} P(C_i)$$

This reduces the parameter space complexity from exponential $O(2^n)$ down to linear $O(n)$, requiring only $n$ independent parameters (specifically $P(C_i = \text{Heads})$ for $i = 1, \dots, n$).

## 2.2 Factoring Joint Distributions in AI Systems

### 2.2.1 Complexity Reduction through Problem Decomposition
In artificial intelligence systems reasoning under uncertainty, memory capacity and computational execution speed are primary constraints. The ability to decompose a large problem into independent components is one of the most effective tools for reducing computational complexity.

When variables are absolutely independent, an AI agent does not need to store or compute probabilities over a single massive joint table. Instead, the agent factors the full joint distribution into a set of completely separate, smaller sub-domain joint tables.

In the extended dental example:
* Storing the un-factored 4-variable joint table requires $32$ probability entries.
* Factoring the domain into dentistry variables ($2^3 = 8$ entries) and weather variables ($4$ entries) requires storing only $8 + 4 = 12$ total entries.

By decomposing the knowledge base, probabilistic queries regarding dental health can be computed entirely within the 8-entry sub-table, completely ignoring the weather distribution.

### 2.2.2 World Knowledge, Assumptions, and Risks of False Independence
Determining whether two variables are independent cannot be performed arbitrarily or solely through numerical manipulation; it requires explicit **world knowledge** about the underlying domain dynamics and causal structures.

While absolute independence offers immense computational savings, it is relatively rare in real-world AI applications. Most variables within a specific problem domain of interest interact with one another. For instance, in medical diagnosis, symptoms like $\text{Toothache}$ and $\text{Catch}$ are **not** mutually independent because both are driven by a common underlying medical condition ($\text{Cavity}$).

If an AI practitioner incorrectly assumes absolute independence between dependent variables, the factored joint expression fails:

$$P(A, B) \neq P(A) P(B) \quad \text{(when } A \text{ and } B \text{ are dependent)}$$

Falsely asserting independence discards crucial correlation information from the knowledge base, introducing significant mathematical errors into posterior inferences and leading the AI system to arrive at invalid or dangerous conclusions.
