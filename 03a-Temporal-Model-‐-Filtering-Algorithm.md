# 1. Introduction to Probabilistic Reasoning Over Time

## 1.1 Motivation and Transition from Static to Dynamic Worlds

### 1.1.1 Limitations of Static Bayesian Networks
In Module 2a, we examined static Bayesian Networks as compact probabilistic graphical models that represent full joint probability distributions over fixed sets of random variables. In those static architectures (such as the 5-node medical diagnostic network with variables $\text{Pollution}$, $\text{Smoker}$, $\text{Cancer}$, $\text{X-ray}$, and $\text{Dyspnea}$), time was treated as static or atemporal. Variables represented singular, unchanging events or eternal propositions evaluated at one fixed moment in time.

However, intelligent agents operating in real-world environments continuously encounter dynamic processes where the underlying state of the world evolves. For example, consider an autonomous medical diagnostic assistant monitoring a patient with diabetes:
* The patient receives variable insulin dosages and consumes meals throughout the day.
* Blood glucose levels change dynamically over hours as food and insulin are metabolized.
* Sensor observations (such as continuous blood glucose monitoring readings, heart rate measurements, and symptomatic physical presentations) arrive sequentially over time.

A static Bayesian Network cannot effectively model this dynamic reality. Representing every possible event at every instant as a distinct node in an unconstrained static graph would either cause the network to grow without bound or fail to capture the recurring causal relationships that govern physical state transitions. To model evolving environments under uncertainty, we must extend probabilistic graphical models into temporal probabilistic models.

### 1.1.2 Modeling Dynamic Systems in Discrete Time Slices
To capture the evolution of a dynamic world systematically, we discretize continuous time into a sequence of regular intervals or **time slices**:

$$t \in \\{0, 1, 2, \dots\\}$$

The choice of time duration for each interval $\Delta t$ depends on the problem domain and the characteristic frequency of the underlying physical phenomenon:
* In weather tracking or economic forecasting, $t$ may represent consecutive days or fiscal quarters.
* In patient vital sign monitoring, $t$ may represent minutes or hours.
* In speech recognition or robotic control, $t$ may represent milliseconds.

Each discrete time slice $t$ provides a structural snapshot of the domain. By replicating the relevant random variables across successive time slices and defining probabilistic relationships between them, we convert an otherwise intractable continuous temporal process into an **unrolled Bayesian Network** structured over discrete time.

```mermaid
graph TD
    subgraph TimeSlice0["Time Slice t = 0"]
        X0["State Variables: X_0"]
    end
    subgraph TimeSlice1["Time Slice t = 1"]
        X1["State Variables: X_1"]
        E1["Evidence Variables: E_1"]
    end
    subgraph TimeSlice2["Time Slice t = 2"]
        X2["State Variables: X_2"]
        E2["Evidence Variables: E_2"]
    end
    subgraph TimeSliceT["Time Slice t"]
        Xt["State Variables: X_t"]
        Et["Evidence Variables: E_t"]
    end

    X0 --> X1
    X1 --> E1
    X1 --> X2
    X2 --> E2
    X2 -.-> Xt
    Xt --> Et
```

## 1.2 Core Components of Temporal Models

### 1.2.1 Hidden State Variables vs. Observable Evidence Variables
In temporal probabilistic models, the random variables at each time slice $t$ are partitioned into two fundamental classes:

#### 1. Unobserved (Hidden) State Variables ($\overrightarrow{X}_t$)
The state vector $\overrightarrow{X}_t$ represents the true, underlying condition of the physical world at time slice $t$. These variables cannot be directly perceived by the agent:
* In medical monitoring, $\overrightarrow{X}_t$ represents the true physiological state of the patient (e.g., actual blood glucose concentration, metabolic rate, or presence of infection).
* In robotics and tracking, $\overrightarrow{X}_t$ represents the true physical coordinates, orientation, and velocity of a vehicle.
* In weather modeling, $\overrightarrow{X}_t$ represents whether it is truly raining or sunny outside an enclosed facility.
* The state sequence begins at index $t = 0$: $\overrightarrow{X}_0, \overrightarrow{X}_1, \overrightarrow{X}_2, \dots, \overrightarrow{X}_t$. At $t = 0$, $\overrightarrow{X}_0$ defines the initial prior state before any observations are collected.

When $\overrightarrow{X}_t$ consists of a single discrete random variable taking on finite values, the resulting model belongs to the class of **Hidden Markov Models (HMMs)**.

#### 2. Observable Evidence (Sensor) Variables ($\overrightarrow{E}_t$)
The evidence vector $\overrightarrow{E}_t$ represents the set of all observable sensor signals, diagnostic measurements, or environmental indicators recorded at time slice $t$:
* In medical care, $\overrightarrow{E}_t$ denotes blood glucose meter readings, recorded heart rates, or documented food/insulin logs.
* In weather tracking, $\overrightarrow{E}_t$ denotes whether visitors arriving at an indoor facility carry umbrellas.
* The evidence stream begins at time slice $t = 1$: $\overrightarrow{E}_1, \overrightarrow{E}_2, \dots, \overrightarrow{E}_t$. At any specific time step, the concrete realization of observed evidence is denoted by lowercase notation $\overrightarrow{E}_t = \overrightarrow{e}_t$.

The history of all evidence accumulated from time step $1$ through time step $t$ is denoted compactly as:

$$\overrightarrow{e}_{1:t} = (\overrightarrow{e}_1, \overrightarrow{e}_2, \dots, \overrightarrow{e}_t)$$

### 1.2.2 State Transition Model and Sensor (Observation) Model
To govern how the world evolves and how sensor observations relate to physical states, a temporal probabilistic model requires two core parameterized components:

#### 1. The State Transition Model ($P(\overrightarrow{X}_t \mid \overrightarrow{X}\_{0:t-1}) $)
The transition model specifies the conditional probability distribution of entering state $\overrightarrow{X}_t$ given the entire preceding historical trajectory of states from $0$ up to $t-1$:

$$P(\overrightarrow{X}_t \mid \overrightarrow{X}_{0:t-1}) = P(\overrightarrow{X}_t \mid \overrightarrow{X}_0, \overrightarrow{X}_1, \dots, \overrightarrow{X}_{t-1})$$

In Course 1 (Deterministic Search and Planning), transition models determined deterministically which successor states were physically reachable by executing an action. In temporal models under uncertainty, the transition model quantifies the exact likelihood of transitioning to each candidate state, explicitly accounting for environmental stochasticity, noise, and imperfect dynamical systems.

#### 2. The Sensor Model / Observation Model ($P(\overrightarrow{E}_t \mid \overrightarrow{X}\_{0:t}, \overrightarrow{E}\_{1:t-1}) $)
The sensor model specifies the likelihood of observing evidence $\overrightarrow{E}_t$ given the historical trajectory of all past states and past observations:

$$P(\overrightarrow{E}_t \mid \overrightarrow{X}_{0:t}, \overrightarrow{E}_{1:t-1})$$

The sensor model accounts for measurement inaccuracies, sensor noise, false alarms, and observational ambiguity.

## 1.3 Fundamental Markov Assumptions and Stationarity

### 1.3.1 First-Order Markov Assumption (Causal Chain Screening)
Specifying an unconstrained transition model that depends on the entire historical sequence $\overrightarrow{X}\_{0:t-1}$ causes the state space and parameter requirements to grow without bound as $t$ advances. To make temporal reasoning computationally tractable, we introduce the **First-Order Markov Assumption**.

#### Formal Definition
A temporal stochastic process satisfies the first-order Markov property if the conditional probability distribution of the current state $\overrightarrow{X}_t$, given all past states $\overrightarrow{X}\_{0:t-1}$, depends exclusively on the immediately preceding state $\overrightarrow{X}\_{t-1}$:

$$P(\overrightarrow{X}_t \mid \overrightarrow{X}_0, \overrightarrow{X}_1, \dots, \overrightarrow{X}_{t-1}) = P(\overrightarrow{X}_t \mid \overrightarrow{X}_{t-1})$$

#### Theoretical Connection to Bayesian Network Causal Chains & d-Separation
In Module 2a, we proved the canonical properties of a 3-node **Causal Chain** ($A \to B \to C$). In any causal chain, conditioning on the intermediate node $B$ blocks the active path between $A$ and $C$, rendering $A$ and $C$ conditionally independent:

$$P(C \mid A, B) = P(C \mid B) \iff A \perp C \mid B$$

The unrolled temporal state sequence $\overrightarrow{X}_0 \to \overrightarrow{X}_1 \to \dots \to \overrightarrow{X}\_{t-1} \to \overrightarrow{X}_t$ forms an extended causal chain. By the d-separation theorem:
* Conditioning on the immediate past state $\overrightarrow{X}\_{t-1}$ blocks all active paths from the historical trajectory $\{\overrightarrow{X}_0, \dots, \overrightarrow{X}\_{t-2}\}$ to the current state $\overrightarrow{X}_t$.
* In other words, the immediate past state $\overrightarrow{X}\_{t-1}$ **screens off** the current state $\overrightarrow{X}_t$ from all older history:

$$\overrightarrow{X}_t \perp \\{\overrightarrow{X}_0, \overrightarrow{X}_1, \dots, \overrightarrow{X}_{t-2}\\} \mid \overrightarrow{X}_{t-1}$$

#### Higher-Order Markov Processes
If a physical system's dynamics require memory of multiple previous time steps, the model can be generalized to a **$k$-th Order Markov Process**, where:

$$P(\overrightarrow{X}_t \mid \overrightarrow{X}\_{0:t-1}) = P(\overrightarrow{X}_t \mid \overrightarrow{X}\_{t-1}, \overrightarrow{X}\_{t-2}, \dots, \overrightarrow{X}\_{t-k})$$

For instance, in a second-order Markov model ($k=2$), $P(\overrightarrow{X}_t \mid \overrightarrow{X}\_{0:t-1}) = P(\overrightarrow{X}_t \mid \overrightarrow{X}\_{t-1}, \overrightarrow{X}\_{t-2})$. Any $k$-th order discrete Markov process can be reformulated as a first-order Markov process by defining a composite state vector containing $k$ consecutive states.

### 1.3.2 Sensor Markov Assumption
Parallel to the transition model, an unconstrained sensor distribution conditioning on all historical states and observations would also require unbounded memory. We therefore assert the **Sensor Markov Assumption**.

#### Formal Definition
The evidence observed at time slice $t$ depends strictly and exclusively on the current physical state $\overrightarrow{X}_t$:

$$P(\overrightarrow{E}_t \mid \overrightarrow{X}_{0:t}, \overrightarrow{E}_{1:t-1}) = P(\overrightarrow{E}_t \mid \overrightarrow{X}_t)$$

#### Structural Independence in the Unrolled DAG
In the unrolled Bayesian Network, directed arcs flow exclusively from the current state to the current observation ($\overrightarrow{X}_t \to \overrightarrow{E}_t$). 
* There are no directed arcs between consecutive observations ($\overrightarrow{E}\_{t-1} \not\to \overrightarrow{E}_t$).
* Given the current hidden state $\overrightarrow{X}_t$, the evidence $\overrightarrow{E}_t$ is d-separated from all past states $\overrightarrow{X}\_{0:t-1}$ and all past evidence $\overrightarrow{E}\_{1:t-1}$:

$$\overrightarrow{E}_t \perp \\{\overrightarrow{X}_{0:t-1}, \overrightarrow{E}_{1:t-1}\\} \mid \overrightarrow{X}_t$$

```mermaid
graph TD
    XtMinus1["State: X_{t-1}"] --> Xt["State: X_t"]
    Xt --> XtPlus1["State: X_{t+1}"]
    XtMinus1 --> EtMinus1["Evidence: E_{t-1}"]
    Xt --> Et["Evidence: E_t"]
    XtPlus1 --> EtPlus1["Evidence: E_{t+1}"]

    classDef hidden fill:#e8f4f8,stroke:#0288d1,stroke-width:2px;
    classDef observed fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    class XtMinus1,Xt,XtPlus1 hidden;
    class EtMinus1,Et,EtPlus1 observed;
```

### 1.3.3 Stationary Transition and Sensor Probabilities
In addition to the Markov assumptions, we assume the physical laws governing the dynamic system do not change over time. This property is known as **Stationarity** (or time-homogeneity).

#### 1. Stationary Transition Model
The transition probabilities between states remain identical for all time slices $t$:

$$P(\overrightarrow{X}_t \mid \overrightarrow{X}_{t-1}) = P(\overrightarrow{X}_{t'} \mid \overrightarrow{X}_{t'-1}) \quad \forall \; t, t' \ge 1$$

The conditional probability of transitioning from state $i$ to state $j$ on day $1$ is identical to the transition probability on day $100$.

#### 2. Stationary Sensor Model
The likelihood of generating observation $\overrightarrow{e}_t$ given state $\overrightarrow{x}_t$ remains identical across all time slices:

$$P(\overrightarrow{E}_t \mid \overrightarrow{X}_t) = P(\overrightarrow{E}_{t'} \mid \overrightarrow{X}_{t'}) \quad \forall \; t, t' \ge 1$$

#### Parameter Compactness
Stationarity ensures that regardless of the number of time steps $T$ simulated, the temporal model requires specifying only:
1. One prior distribution over initial states: $P(\overrightarrow{X}_0)$.
2. One fixed Conditional Probability Table (CPT) for transitions: $P(\overrightarrow{X}_t \mid \overrightarrow{X}\_{t-1})$.
3. One fixed Conditional Probability Table (CPT) for observations: $P(\overrightarrow{E}_t \mid \overrightarrow{X}_t)$.

The total number of parameters remains strictly constant ($O(1) $) with respect to the length of time $T$.

## 1.4 The Umbrella Security Guard Running Example

### 1.4.1 Problem Formulation and State/Evidence Space
To ground these theoretical concepts, the lecture introduces a classic scenario from Russell & Norvig's Artificial Intelligence textbook:
* A security guard works in an underground military installation with no windows or direct visual access to the outdoors.
* The security guard wishes to know whether it is currently raining outside.
* The guard cannot observe the weather directly, but every morning at time step $t$ (where each time slice represents one day), the facility director arrives carrying an umbrella or not carrying an umbrella.
* The security guard must infer the probability that it is raining outside solely based on whether the director is observed carrying an umbrella.

#### Variable Definitions and State Spaces
1. **Hidden State Variable ($R_t \in \\{\text{True}, \text{False}\\}$)**:
   * $R_t = \text{True}$: It is raining on day $t$.
   * $R_t = \text{False}$: It is not raining on day $t$.
   * State sequence: $R_0, R_1, R_2, \dots, R_t$.

2. **Evidence Variable ($U_t \in \\{\text{True}, \text{False}\\}$)**:
   * $U_t = \text{True}$: The director is observed carrying an umbrella on day $t$.
   * $U_t = \text{False}$: The director is observed without an umbrella on day $t$.
   * Evidence sequence: $U_1, U_2, \dots, U_t$ (beginning at day $1$).

### 1.4.2 Conditional Probability Tables (CPTs) Setup

#### 1. Prior Initial Distribution ($t = 0$)
At day $t = 0$, prior to recording any umbrella observations, the prior probability distribution of rain is parameterized by the stationary climatological baseline:

$$P(R_0 = \text{True}) = 0.50, \quad P(R_0 = \text{False}) = 0.50$$

In vector notation:

$$\overrightarrow{P}(R_0) = \langle 0.50, 0.50 \rangle$$

#### 2. Transition Model CPT: $P(R_t \mid R_{t-1})$
The weather transition dynamics between consecutive days are parameterized by the following Conditional Probability Table:

| Weather on Day $t-1$ ($R_{t-1}$) | $P(R_t = \text{True} \mid R_{t-1})$ | $P(R_t = \text{False} \mid R_{t-1})$ |
| :--- | :--- | :--- |
| **True** (Raining yesterday) | $0.70$ | $0.30$ |
| **False** (Dry yesterday) | $0.30$ | $0.70$ |

*Domain Intuition*: Weather exhibits temporal persistence (inertia). If it rained yesterday, there is a $70\%$ probability that it continues to rain today. If it was dry yesterday, there is a $70\\%$ probability that it remains dry today ($P(R_t = \text{False} \mid R_{t-1} = \text{False}) = 0.70 \implies P(R_t = \text{True} \mid R_{t-1} = \text{False}) = 0.30$).

#### 3. Sensor Model CPT: $P(U_t \mid R_t)$
The relationship between the director carrying an umbrella and the true weather is parameterized by the following observation CPT:

| Weather on Day $t$ ($R_t$) | $P(U_t = \text{True} \mid R_t)$ | $P(U_t = \text{False} \mid R_t)$ |
| :--- | :--- | :--- |
| **True** (Raining today) | $0.90$ | $0.10$ |
| **False** (Dry today) | $0.20$ | $0.80$ |

*Domain Intuition*:
* **Sensor Sensitivity**: When it is raining, the director carries an umbrella $90\%$ of the time ($P(U_t = \text{True} \mid R_t = \text{True}) = 0.90$).
* **False Positive Rate**: When it is not raining, there is still a $20\%$ chance the director carries an umbrella as a precaution ($P(U_t = \text{True} \mid R_t = \text{False}) = 0.20$).
