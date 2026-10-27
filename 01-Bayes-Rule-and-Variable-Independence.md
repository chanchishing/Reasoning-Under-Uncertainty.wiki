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
