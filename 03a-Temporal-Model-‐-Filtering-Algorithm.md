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
* Conditioning on the immediate past state $\overrightarrow{X}\_{t-1}$ blocks all active paths from the historical trajectory $\\{\overrightarrow{X}_0, \dots, \overrightarrow{X}\_{t-2}\\}$ to the current state $\overrightarrow{X}_t$.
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

# 2. Inference in Temporal Models

## 2.1 Taxonomy of Temporal Inference Tasks
In static Bayesian Networks (Module 2a), probabilistic inference computes posterior distributions over query variables given fixed, timeless evidence $P(\text{Query} \mid \text{Evidence})$. When time is introduced, the relationship between the time index of the query state variable and the time interval of the observed evidence sequence defines the fundamental taxonomy of temporal reasoning.

Formally, let the sequence of evidence observed from time step $1$ up to time step $t$ be represented by the composite evidence vector $\overrightarrow{e}_{1:t} = (\overrightarrow{e}_1, \overrightarrow{e}_2, \dots, \overrightarrow{e}_t)$. Temporal probabilistic inference tasks are categorized by evaluating the query distribution over a hidden state vector $\overrightarrow{X}_k$ at time $k$ relative to the evidence horizon $t$:

```mermaid
graph TD
    EvidenceHorizon["Evidence Horizon Observed: e_1:t (Time 1 to t)"] --> TaskSelect{"Relationship between Target State Time k and Evidence Time t"}
    TaskSelect -- "k = t" --> FilterNode["Filtering: P(X_t | e_1:t)<br/>Track Current State"]
    TaskSelect -- "k = t + h (h > 0)" --> PredNode["Prediction: P(X_t+h | e_1:t)<br/>Forecast Future State"]
    TaskSelect -- "k < t (0 <= k < t)" --> SmoothNode["Smoothing: P(X_k | e_1:t)<br/>Hindsight / Past Reconstruction"]
    TaskSelect -- "k = 1:t (Sequence)" --> MostLikelyNode["Most Likely Explanation: argmax P(x_1:t | e_1:t)<br/>Viterbi / Sequence Decoding"]

    classDef default fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef highlight fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    class FilterNode,PredNode,SmoothNode,MostLikelyNode highlight;
```

### 2.1.1 Filtering (Tracking the Present)
**Filtering** (also called **state estimation** or **tracking**) computes the posterior probability distribution over the *current* unobserved state $\overrightarrow{X}_t$ given all evidence accumulated from the beginning up through time $t$:

$$\overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t})$$

* **Temporal Relationship**: $k = t$.
* **Operational Objective**: To maintain an up-to-date, real-time assessment (the **belief state**) of where the system currently is, systematically stripping away (filtering out) sensor noise and environmental uncertainty.
* **Algorithmic Nature**: Filtering is calculated **recursively online**. The agent does not reprocess the historical database from $t=0$; instead, the agent updates its previous belief state $\overrightarrow{P}(\overrightarrow{X}\_{t-1} \mid \overrightarrow{e}\_{1:t-1})$ using only the transition model and the newest sensor observation $\overrightarrow{e}_t$.

### 2.1.2 Prediction (Forecasting the Future)
**Prediction** (also known as **forecasting**) computes the posterior distribution over a *future* unobserved state $\overrightarrow{X}\_{t+h}$ (for horizon lead time $h > 0$) given the evidence accumulated only up to the present time $t$:

$$\overrightarrow{P}(\overrightarrow{X}_{t+h} \mid \overrightarrow{e}_{1:t}) \quad \text{where } h > 0$$

* **Temporal Relationship**: $k = t + h > t$.
* **Operational Objective**: To evaluate the probable future evolution of the system before observations for those future periods are witnessed.
* **Mechanism & Horizon Decay**: Prediction runs the transition model forward through repeated matrix multiplications without incorporating new sensor evidence (since future evidence has not yet occurred). As the forecast horizon $h \to \infty$, the predictive distribution $\overrightarrow{P}(\overrightarrow{X}\_{t+h} \mid \overrightarrow{e}\_{1:t})$ progressively loses the informative value of evidence $\overrightarrow{e}\_{1:t}$ and asymptotically converges to the stationary prior distribution of the Markov chain.

### 2.1.3 Smoothing (Hindsight over the Past)
**Smoothing** (also referred to as **hindsight** or **retrospective analysis**) computes the posterior distribution over a *past* hidden state $\overrightarrow{X}_k$ (where $0 \le k < t$) given evidence gathered up through a subsequent time $t$:

$$\overrightarrow{P}(\overrightarrow{X}_k \mid \overrightarrow{e}_{1:t}) \quad \text{where } 0 \le k < t$$

* **Temporal Relationship**: $k < t$.
* **Operational Objective**: To reconstruct history with greater accuracy than was possible in real time. 
* **Intuition & Information Gain**: When estimating $\overrightarrow{X}_k$ at the time it occurred ($k$), only historical evidence $\overrightarrow{e}\_{1:k}$ was available. By incorporating future evidence $\overrightarrow{e}\_{k+1:t}$, smoothing uses observations that occurred *after* event $\overrightarrow{X}_k$ to refine, clarify, and resolve historical ambiguities (e.g., medical post-mortems, forensic accounting, or re-evaluating historical weather records).

### 2.1.4 Most Likely Explanation (Decoding the State Sequence)
While filtering, prediction, and smoothing evaluate marginal probability distributions over individual state variables $\overrightarrow{X}_k$, the **Most Likely Explanation** task seeks the single joint sequence of hidden states that maximizes the posterior probability given all witnessed observations:

$$\overrightarrow{x}_{1:t}^* = \underset{\overrightarrow{x}\_{1:t}}{\text{argmax}}~P(\overrightarrow{x}_{1:t} \mid \overrightarrow{e}_{1:t})$$

* **Operational Objective**: To find the optimal coherent historical trajectory rather than isolated marginal state probabilities.
* **Algorithmic Foundation**: Evaluated efficiently via the dynamic programming **Viterbi Algorithm** (which replaces the marginalization summation operators in filtering with maximization operators).

### 2.1.5 Comparative Summary Matrix of Temporal Inference Tasks
The table below summarizes the four primary inference queries executed over temporal Bayesian Networks:

| Inference Task | Target Query Form | State Index ($k$) vs. Evidence Horizon ($t$) | Primary Operational Use Case |
| :--- | :--- | :--- | :--- |
| **Filtering** | $\overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t})$ | $k = t$ | Real-time monitoring, robotic localization, tracking |
| **Prediction** | $\overrightarrow{P}(\overrightarrow{X}\_{t+h} \mid \overrightarrow{e}\_{1:t})$ | $k = t + h$ ($h > 0$) | Early warning systems, weather forecasting, demand planning |
| **Smoothing** | $\overrightarrow{P}(\overrightarrow{X}_k \mid \overrightarrow{e}\_{1:t})$ | $k < t$ ($0 \le k < t$) | Historical diagnostic auditing, trajectory reconstruction |
| **Most Likely Explanation** | $\underset{\overrightarrow{x}\_{1:t}}{\text{argmax}}~P(\overrightarrow{x}\_{1:t} \mid \overrightarrow{e}\_{1:t})$ | Sequence $\overrightarrow{X}_{1:t}$ | Speech transcription, gene sequence alignment, decoding |

## 2.2 Real-World Applications of Temporal Inference
Temporal probabilistic inference provides the foundational mathematical engine across a wide spectrum of computational and data science domains where true underlying conditions cannot be directly inspected and must be inferred from sequential noisy signals.

### 2.2.1 Speech Recognition
In automated speech processing, an acoustic signal is captured continuously over time by a microphone:

* **Hidden State Space ($\overrightarrow{X}_t$)**: The sequence of intended phonemes, syllables, or words uttered by the speaker.
* **Evidence Vector ($\overrightarrow{E}_t$)**: The discrete acoustic spectral feature vectors (e.g., Mel-Frequency Cepstral Coefficients, MFCCs) extracted from short overlapping audio frames (typically 10–25 milliseconds).
* **Inference Operations Applied**:
  * *Filtering*: Interprets incoming streaming audio in real time, maintaining a running probability distribution over candidate words to enable low-latency interactive voice assistants.
  * *Most Likely Explanation (Viterbi Decoding)*: Recovers the complete, most grammatical sentence sequence from the entire spoken audio utterance by integrating lexical transition models (language grammar) and acoustic observation likelihoods.

```mermaid
graph TD
    PhonemeT["Hidden State X_t: Intended Word / Phoneme"] --> AcousticT["Observable Evidence E_t: Acoustic Spectral Features (MFCCs)"]
    PhonemeT --> PhonemeNext["Hidden State X_t+1: Next Word / Phoneme"]
    AcousticT --> AudioDecoder["Online Real-Time Filtering & Viterbi Decoder"]
```

### 2.2.2 Health and Patient Monitoring
In intensive care units (ICUs) or chronic illness tracking (such as the diabetic patient scenario introduced in the lecture):

* **Hidden State Space ($\overrightarrow{X}_t$)**: The actual physiological health status of the patient (e.g., true blood glucose concentration, onset of systemic sepsis, or internal cardiac arterial pressure).
* **Evidence Vector ($\overrightarrow{E}_t$)**: Discrete physical and biochemical measurements gathered at discrete intervals (e.g., finger-prick blood sugar readings, continuous heart rate telemetry, blood pressure cuffs, insulin dosage records, and dietary logs).
* **Inference Operations Applied**:
  * *Filtering*: Continuously tracks the current physiological state of the patient, alerting clinicians immediately when the probability of an acute adverse event (such as ketoacidosis or septic shock) crosses a safety threshold despite noisy sensor readings.
  * *Smoothing*: Analyzes patient records over the preceding 48 hours to determine the exact time a treatment regime began failing, allowing medical researchers to evaluate pharmacological efficacy.

### 2.2.3 Financial Market Volatility Tracking
In quantitative finance and algorithmic asset management:

* **Hidden State Space ($\overrightarrow{X}_t$)**: The unobservable macroeconomic regime or latent market volatility state (e.g., High-Volatility Panic Regime vs. Low-Volatility Bullish Regime).
* **Evidence Vector ($\overrightarrow{E}_t$)**: Observable high-frequency transaction data, discrete daily closing price returns, bid-ask spreads, and trade volume metrics.
* **Inference Operations Applied**:
  * *Filtering*: Estimates the current latent volatility regime from recent tick-by-tick market returns, dynamically adjusting trading risk exposure and option pricing parameters in real time.
  * *Prediction*: Forecasts the likelihood of transitioning into an illiquid market state over the subsequent trading week ($t+h$) to establish risk buffers and Value-at-Risk (VaR) allocations.

# 3. The Filtering Algorithm: Theory, Derivation, and Bayes Net Foundations

## 3.1 The Filtering Problem Formulation

### 3.1.1 Definition of the Belief State

In temporal probabilistic reasoning, an agent's understanding of the world at any discrete time $t$ is encapsulated by its **belief state**. The belief state is the posterior conditional probability distribution over the current hidden state vector $\overrightarrow{X}_t$, conditioned on the entire historical sequence of observed evidence from step $1$ up to time $t$, denoted as $\overrightarrow{e}\_{1:t}$:

$$\overrightarrow{B}_t = \overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t})$$

In this vector notation:
* The vector arrow $\overrightarrow{B}_t$ and $\overrightarrow{P}$ indicates that the belief state represents a complete probability distribution over all possible discrete assignments of the hidden state variable $\overrightarrow{X}_t$.
* For a binary state variable such as the umbrella example $R_t \in \\{\text{True}, \text{False}\\}$, the belief state is a 2-dimensional probability vector:

$$\overrightarrow{B}_t = \langle P(R_t = \text{True} \mid \overrightarrow{e}_{1:t}), P(R_t = \text{False} \mid \overrightarrow{e}_{1:t}) \rangle$$

The fundamental objective of filtering is to maintain and update this belief vector $\overrightarrow{B}_t$ continuously as time progresses and new observations arrive.

### 3.1.2 Online Recursive Computation vs. Batch Re-computation

A foundational question in algorithm design is how an agent should compute $\overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t})$ at each time step $t$. Two paradigms exist:

1. **Batch Re-computation (Naive Full History Inference)**:
   Whenever a new observation $\overrightarrow{e}_t$ arrives at time $t$, the agent runs standard Bayesian network inference (such as Variable Elimination or Joint Enumeration from Module 2a) over the entire joint network unrolled from $t = 0$ to $t$.
   * **Computational Time Complexity**: Because the unrolled Bayesian network grows by one time slice at every step, the total number of variables in the network at step $t$ is $2t + 1$. Performing exact inference from scratch at every step requires time that grows at least linearly with history, yielding an accumulated complexity of $O(t^2)$ after $t$ steps.
   * **Space Complexity**: The agent must permanently retain the entire history of evidence $\overrightarrow{e}_{1:t}$ in memory, requiring $O(t)$ storage space. In systems running indefinitely (such as autonomous robotics, continuous medical telemetry, or stock market tracking), unbounded memory growth leads to inevitable system failure.

2. **Online Recursive Computation (The Filtering Approach)**:
   Instead of looking back through all raw past observations $\overrightarrow{e}_1, \dots, \overrightarrow{e}\_{t-1}$, the agent summarizes all past historical evidence into a single compact sufficient statistic: the prior belief state $\overrightarrow{B}\_{t-1} = \overrightarrow{P}(\overrightarrow{X}\_{t-1} \mid \overrightarrow{e}\_{1:t-1})$.
   * When a new observation $\overrightarrow{e}_t$ arrives, the agent computes $\overrightarrow{B}_t$ solely as a function of the previous belief $\overrightarrow{B}\_{t-1}$ and the current evidence $\overrightarrow{e}_t$:

$$\overrightarrow{B}_t = \text{FORWARD}(\overrightarrow{B}\_{t-1}, \overrightarrow{e}_t)$$

   * **Computational Time Complexity**: $O(1)$ constant time per step (independent of $t$).
   * **Space Complexity**: $O(1)$ constant space, as past raw observations can be discarded immediately after processing.

```mermaid
graph TD
    PrevBelief["Previous Belief State B_{t-1} = P(X_{t-1} | e_{1:t-1})"] --> PredictStep["Prediction Step (Marginalize X_{t-1})"]
    TransitionModel["Transition Model P(X_t | X_{t-1})"] --> PredictStep
    PredictStep --> PriorState["Prior Belief at t: P(X_t | e_{1:t-1})"]
    PriorState --> UpdateStep["Update Step (Condition on e_t via Bayes' Rule)"]
    NewEvidence["Current Evidence e_t"] --> SensorModel["Sensor Model P(e_t | X_t)"]
    SensorModel --> UpdateStep
    UpdateStep --> Norm["Normalization Constant alpha"]
    Norm --> NewBelief["Updated Belief State B_t = P(X_t | e_{1:t})"]
```

## 3.2 Rigorous Derivation from Bayesian Network Principles

### 3.2.1 Temporal Unrolling of the Bayes Net Factorization Theorem

In Module 2a, the Core Bayesian Network Factorization Theorem proved that any Bayesian network DAG decomposes the full joint distribution into the product of each variable conditioned on its parents:

$$P(V_1, V_2, \dots, V_n) = \prod\limits_{i=1}^n P(V_i \mid \text{Parents}(V_i))$$

For a temporal model unrolled from $t = 0$ to $t$, the set of all variables comprises the hidden states $\overrightarrow{X}_0, \overrightarrow{X}_1, \dots, \overrightarrow{X}_t$ and the observed evidence variables $\overrightarrow{E}_1, \overrightarrow{E}_2, \dots, \overrightarrow{E}_t$. Examining parent relationships in the DAG:
* $\text{Parents}(\overrightarrow{X}_0) = \emptyset$ (Prior model $P(\overrightarrow{X}_0) $).
* $\text{Parents}(\overrightarrow{X}_i) = \\{\overrightarrow{X}\_{i-1}\\}$ for $i \ge 1$ (First-Order Markov Transition Model $P(\overrightarrow{X}_i \mid \overrightarrow{X}\_{i-1}) $).
* $\text{Parents}(\overrightarrow{E}_i) = \\{\overrightarrow{X}_i\\}$ for $i \ge 1$ (Sensor Observation Model $P(\overrightarrow{E}_i \mid \overrightarrow{X}_i) $).

Thus, the full joint distribution factorizes into:

$$P(\overrightarrow{X}_0, \overrightarrow{X}_1, \dots, \overrightarrow{X}_t, \overrightarrow{E}_1, \dots, \overrightarrow{E}_t) = P(\overrightarrow{X}_0) \prod\limits_{i=1}^t \left( P(\overrightarrow{X}_i \mid \overrightarrow{X}_{i-1}) P(\overrightarrow{E}_i \mid \overrightarrow{X}_i)\right)$$


By applying d-separation (Module 2a) to this causal chain structure:
1. **First-Order Markov Property**: Conditioning on state $\overrightarrow{X}\_{t-1}$ d-separates $\overrightarrow{X}_t$ from all past states $\overrightarrow{X}\_{0:t-2}$ and past observations $\overrightarrow{E}\_{1:t-1}$.
2. **Sensor Markov Property**: Conditioning on current state $\overrightarrow{X}_t$ d-separates current observation $\overrightarrow{E}_t$ from all historical states $\overrightarrow{X}\_{0:t-1}$ and past observations $\overrightarrow{E}\_{1:t-1}$.

### 3.2.2 The Two-Phase Decomposition: Prediction and Update

The recursive derivation naturally decomposes the transition from $\overrightarrow{B}_{t-1}$ to $\overrightarrow{B}_t$ into two conceptual phases:

**Phase 1: The Prediction Step (Projecting Forward in Time)**
Before incorporating the new observation $\overrightarrow{e}_t$, the agent predicts the state distribution at time $t$ based solely on evidence accumulated up to step $t-1$. This is achieved by marginalizing over the previous hidden state $\overrightarrow{X}\_{t-1}$ using the Law of Total Probability:

$$P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1}) = \sum\limits_{\overrightarrow{x}_{t-1}} P(\overrightarrow{X}_t \mid \overrightarrow{x}_{t-1}) P(\overrightarrow{x}_{t-1} \mid \overrightarrow{e}_{1:t-1})$$

* Intuition: This is a matrix-vector product where the transition probability matrix propagates the uncertainty of yesterday's belief state forward into today.

**Phase 2: The Update Step (Conditioning on New Evidence)**
Once the new observation $\overrightarrow{e}_t$ is observed, the agent updates the predicted distribution using Bayes' Rule:

$$P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t}) = P(\overrightarrow{X}_t \mid \overrightarrow{e}_t, \overrightarrow{e}_{1:t-1}) = \alpha P(\overrightarrow{e}_t \mid \overrightarrow{X}_t) P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1})$$

where $\alpha$ is a normalization constant ensuring that $\sum\limits_{\overrightarrow{x}_t} P(\overrightarrow{x}_t \mid \overrightarrow{e}\_{1:t}) = 1$.

### 3.2.3 Formal Mathematical Derivation (Expanded Step-by-Step Proof)

The recursive filtering equation is the computational engine of temporal probabilistic reasoning. This section provides an expanded, step-by-step mathematical proof demonstrating how the master equation is derived directly from the axioms of probability theory, Bayes' Rule, and the conditional independence properties of the unrolled Bayesian Network.

#### 3.2.3.1 Problem Setup and Background Conditioning Context

To understand the derivation, we first define the probability query and establish the notation for evidence partitioning.

At time slice $t$, the agent seeks to compute the posterior distribution of the current hidden state $\overrightarrow{X}_t$ conditioned on the complete sequence of observations from step $1$ to step $t$, denoted as $\overrightarrow{e}\_{1:t}$:

$$\overrightarrow{B}_t = P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t})$$

We partition the cumulative observation history into two components:
1. The most recent observation received at the current time step: $\overrightarrow{e}_t$.
2. The historical observations accumulated up to the previous time step: $\overrightarrow{e}_{1:t-1}$.

Thus, the query is rewritten identically as:

$$P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t}) = P(\overrightarrow{X}_t \mid \overrightarrow{e}_t, \overrightarrow{e}_{1:t-1})$$

In standard probability theory, any probability rule (such as Bayes' Rule or the Law of Total Probability) remains strictly valid when an invariant conditioning context is present across all terms. Throughout the first part of this proof, the historical evidence sequence $\overrightarrow{e}_{1:t-1}$ serves as this constant background context.

#### 3.2.3.2 Part I: The Update Step (Conditioning on Current Evidence via Bayes' Rule)

We begin by applying Bayes' Rule to incorporate the latest observation $\overrightarrow{e}_t$.

**Mathematical Intuition (Conditional Bayes' Rule with Background Context)**:  
  Recall Bayes' Rule with generic variables $A$ and $B$, conditioned on an invariant background context $K$:

$$P(A \mid B, K) = \dfrac{P(B \mid A, K) P(A \mid K)}{P(B \mid K)} = \alpha P(B \mid A, K) P(A \mid K)$$

  **Proof from First Principles via the Chain Rule of Probability**:
  
1. *Definition of Conditional Probability*:  
   Treating $(B, K)$ as the joint conditioning event:

$$P(A \mid B, K) = \dfrac{P(A, B, K)}{P(B, K)}$$

2. *Factoring the Numerator via the Chain Rule*:  
     By the General Product Rule (Chain Rule of Probability), we factor the joint distribution $P(A, B, K)$ in the sequence $K \to A \to B$:
     
$$
\begin{alignat*}{4}
&& P(A, B, K) &= P(K) P(A \mid K) P(B \mid A, K) && \text{Chain Rule of Probability} \\
\end{alignat*}
$$

   3. *Factoring the Denominator via the Product Rule*:  
      Similarly, factoring $P(B, K)$ by conditioning on context $K$:

$$
\begin{alignat*}{4}
&& P(B, K) &= P(K) P(B \mid K) && \text{Product Rule of Probability} \\
\end{alignat*}
$$

  4. *Substitution and Cancellation*:  
     Substituting the factored expressions into the definition:

$$\begin{alignat*}{4}
&& P(A \mid B, K) &= \dfrac{P(A, B, K)}{P(B, K)} && \text{Definition of conditional probability} \\
&& &= \dfrac{P(K) P(A \mid K) P(B \mid A, K)}{P(K) P(B \mid K)} && \text{Substitute Chain Rule factorizations} \\
&& &= \dfrac{P(B \mid A, K) P(A \mid K)}{P(B \mid K)} && \because P(K) > 0 \text{ cancels from numerator and denominator} \\
&& &= \alpha P(B \mid A, K) P(A \mid K) && \text{Define scalar } \alpha = \dfrac{1}{P(B \mid K)} \\
\end{alignat*}$$

Setting $A = \overrightarrow{X}_t$, $B = \overrightarrow{e}_t$, and $K = \overrightarrow{e}\_{1:t-1}$:

$$\begin{alignat*}{4}
&& P(\overrightarrow{X}_t \mid \overrightarrow{e}_t, \overrightarrow{e}_{1:t-1}) &= \dfrac{P(\overrightarrow{e}_t \mid \overrightarrow{X}_t, \overrightarrow{e}_{1:t-1}) P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1})}{P(\overrightarrow{e}_t \mid \overrightarrow{e}_{1:t-1})} && \text{Apply Bayes' Rule with background } \overrightarrow{e}_{1:t-1} \\
&& &= \alpha P(\overrightarrow{e}_t \mid \overrightarrow{X}_t, \overrightarrow{e}_{1:t-1}) P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1}) && \text{Replace denominator with normalization constant } \alpha \\
\end{alignat*}$$

where $\alpha = \dfrac{1}{P(\overrightarrow{e}_t \mid \overrightarrow{e}\_{1:t-1})}$ is a scalar constant that normalizes the distribution

so that $\sum\limits_{\overrightarrow{x}_t} P(\overrightarrow{x}_t \mid \overrightarrow{e}\_{1:t}) = 1$.


**Simplification via the Sensor Markov Property**:
Now examine the term $P(\overrightarrow{e}_t \mid \overrightarrow{X}_t, \overrightarrow{e}\_{1:t-1})$. 
In the temporal Bayesian Network graph:

```mermaid
graph TD
    X_past[Past States X_0:t-1] --> X_curr[Current State X_t]
    E_past[Past Evidence E_1:t-1] -.-> X_past
    X_curr --> E_curr[Current Evidence E_t]
```

By the **Sensor Markov Assumption** (established in Section 1.3.2 via d-separation in causal chains), the evidence variable $\overrightarrow{E}_t$ has exactly one parent in the DAG: the current state $\overrightarrow{X}_t$. 
Conditioning on $\overrightarrow{X}_t$ blocks all active paths from $\overrightarrow{E}_t$ to past states $\overrightarrow{X}\_{0:t-1}$ and past observations $\overrightarrow{E}\_{1:t-1}$. 
Therefore:

$$\overrightarrow{E}_t \perp \overrightarrow{E}_{1:t-1} \mid \overrightarrow{X}_t$$

This conditional independence simplifies the likelihood term:

$$P(\overrightarrow{e}_t \mid \overrightarrow{X}_t, \overrightarrow{e}_{1:t-1}) = P(\overrightarrow{e}_t \mid \overrightarrow{X}_t)$$

Substituting this back into our expression yields the **Phase 2 Update Equation**:

$$\begin{alignat*}{4}
&& P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t}) &= \alpha P(\overrightarrow{e}_t \mid \overrightarrow{X}_t) P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1}) && \because \overrightarrow{E}_t \perp \overrightarrow{E}_{1:t-1} \mid \overrightarrow{X}_t \text{ (Sensor Markov Property)} \\
\end{alignat*}$$

At this midpoint, we have decoupled the problem:
* $P(\overrightarrow{e}_t \mid \overrightarrow{X}_t)$ is directly obtained from the **Sensor Model** CPT.
* $P(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t-1})$ is the **predicted state distribution** prior to observing $\overrightarrow{e}_t$.

#### 3.2.3.3 Part II: The Prediction Step (Marginalization over Previous State)

We now derive an expression for the predicted term $P(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t-1})$ by connecting it recursively to the previous time slice $t-1$.


**Step 1: Marginalization via the Law of Total Probability**:  
To connect the target state $\overrightarrow{X}_t$ to the previous time step, we introduce the unobserved state $\overrightarrow{X}\_{t-1}$ by considering the joint distribution of $\overrightarrow{X}_t$ and $\overrightarrow{X}\_{t-1}$ (conditioned on past history $\overrightarrow{e}\_{1:t-1}$). By the Law of Total Probability, we marginalize out (sum out) the random variable $\overrightarrow{X}\_{t-1}$ across all mutually exclusive and exhaustive states $\overrightarrow{x}\_{t-1}$ that it can take (In probability theory, any discrete random variable (such as $\overrightarrow{X}\_{t-1}$) takes on mutually exclusive and exhaustive states, e.g. Rain vs. No Rain, we can introduce and sum it out across any joint probability distribution):

$$P(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t-1}) = \sum\limits_{\overrightarrow{x}\_{t-1}} P(\overrightarrow{X}_t, \overrightarrow{x}\_{t-1} \mid \overrightarrow{e}\_{1:t-1})$$

  * **Computer Science / Linear Algebra Intuition**: Viewing $P(\overrightarrow{X}_t, \overrightarrow{X}\_{t-1} \mid \overrightarrow{e}\_{1:t-1})$ as an $N \times N$ joint probability matrix where rows represent today's state $\overrightarrow{X}_t$ and columns represent yesterday's state $\overrightarrow{X}\_{t-1}$, marginalizing out $\overrightarrow{X}\_{t-1}$ corresponds to computing row sums across all columns (`np.sum(joint_matrix, axis=1)`). This collapses the nuisance historical dimension and leaves the 1D marginal distribution over $\overrightarrow{X}_t$.

**Step 2: Factoring via the Product Rule of Probability**
By the definition of conditional probability (the Product Rule), the joint probability of two variables $A$ and $B$ given background $K$ factors as $P(A, B \mid K) = P(A \mid B, K) P(B \mid K)$.
Applying this to the terms inside the summation with $A = \overrightarrow{X}_t$, $B = \overrightarrow{x}\_{t-1}$, and $K = \overrightarrow{e}\_{1:t-1}$:

$$P(\overrightarrow{X}_t, \overrightarrow{x}_{t-1} \mid \overrightarrow{e}_{1:t-1}) = P(\overrightarrow{X}_t \mid \overrightarrow{x}_{t-1}, \overrightarrow{e}_{1:t-1}) P(\overrightarrow{x}_{t-1} \mid \overrightarrow{e}_{1:t-1})$$

Substituting this factorization back into the summation gives:

$$P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1}) = \sum\limits_{\overrightarrow{x}_{t-1}} \left( P(\overrightarrow{X}_t \mid \overrightarrow{x}_{t-1}, \overrightarrow{e}_{1:t-1}) P(\overrightarrow{x}_{t-1} \mid \overrightarrow{e}_{1:t-1}) \right)$$


**Step 3: Simplification via the First-Order Markov Property**
Consider the first factor inside the summation: $P(\overrightarrow{X}_t \mid \overrightarrow{x}\_{t-1}, \overrightarrow{e}\_{1:t-1})$.
In the unrolled temporal Bayesian Network:

```mermaid
graph TD
    E_past[Past Evidence E_1:t-1] -.-> X_prev[Previous State X_t-1]
    X_prev --> X_curr[Current State X_t]
```

The relationship forms a causal chain: $\overrightarrow{E}\_{1:t-1} \to \dots \to \overrightarrow{X}\_{t-1} \to \overrightarrow{X}_t$.
By the **First-Order Markov Property** (d-separation in causal chains):
Once the intermediate state $\overrightarrow{X}\_{t-1} = \overrightarrow{x}\_{t-1}$ is known/conditioned upon, the node $\overrightarrow{X}\_{t-1}$ acts as an information shield (Markov blanket boundary) that d-separates the future state $\overrightarrow{X}_t$ from all past observations $\overrightarrow{e}\_{1:t-1}$:

$$\overrightarrow{X}_t \perp \overrightarrow{E}\_{1:t-1} \mid \overrightarrow{X}\_{t-1}$$

Consequently, historical evidence $\overrightarrow{e}\_{1:t-1}$ provides zero additional information about $\overrightarrow{X}_t$ once $\overrightarrow{x}\_{t-1}$ is given:

$$P(\overrightarrow{X}_t \mid \overrightarrow{x}_{t-1}, \overrightarrow{e}_{1:t-1}) = P(\overrightarrow{X}_t \mid \overrightarrow{x}_{t-1})$$

Substituting this simplification into the summation completes the derivation of the **Phase 1 Prediction Equation**:

$$\begin{alignat*}{4}
&& P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1}) &= \sum\limits_{\overrightarrow{x}_{t-1}} \left( P(\overrightarrow{X}_t \mid \overrightarrow{x}_{t-1}) P(\overrightarrow{x}_{t-1} \mid \overrightarrow{e}_{1:t-1}) \right) && \because \overrightarrow{X}_t \perp \overrightarrow{E}_{1:t-1} \mid \overrightarrow{X}_{t-1} \text{ (First-Order Markov Property)} \\
\end{alignat*}$$


Notice the fundamental recursive breakthrough:
* $P(\overrightarrow{X}_t \mid \overrightarrow{x}\_{t-1})$ is the static transition probability given by the **State Transition Model**.
* $P(\overrightarrow{x}\_{t-1} \mid \overrightarrow{e}\_{1:t-1})$ is precisely the **belief state at time $t-1$** ($\overrightarrow{B}\_{t-1} $), which was already computed at the end of the previous time slice!

#### 3.2.3.4 Part III: Complete End-to-End Derivation Alignment

Combining the Update Step (Part I) and the Prediction Step (Part II) yields the continuous multi-line derivation:

$$\begin{alignat*}{4}
&& P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t}) &= P(\overrightarrow{X}_t \mid \overrightarrow{e}_t, \overrightarrow{e}_{1:t-1}) && \text{Partition evidence into current } \overrightarrow{e}_t \text{ and past } \overrightarrow{e}_{1:t-1} \\
&& &= \alpha P(\overrightarrow{e}_t \mid \overrightarrow{X}_t, \overrightarrow{e}_{1:t-1}) P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1}) && \text{Apply Bayes' Rule conditioning on } \overrightarrow{e}_t \text{ with background } \overrightarrow{e}_{1:t-1} \\
&& &= \alpha P(\overrightarrow{e}_t \mid \overrightarrow{X}_t) P(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1}) && \because \overrightarrow{E}_t \perp \overrightarrow{E}_{1:t-1} \mid \overrightarrow{X}_t \text{ by Sensor Markov Property} \\
&& &= \alpha P(\overrightarrow{e}_t \mid \overrightarrow{X}_t) \sum\limits_{\overrightarrow{x}_{t-1}} P(\overrightarrow{X}_t, \overrightarrow{x}_{t-1} \mid \overrightarrow{e}_{1:t-1}) && \text{Marginalize over previous hidden state } \overrightarrow{X}_{t-1} \\
&& &= \alpha P(\overrightarrow{e}_t \mid \overrightarrow{X}_t) \sum\limits_{\overrightarrow{x}_{t-1}} P(\overrightarrow{X}_t \mid \overrightarrow{x}_{t-1}, \overrightarrow{e}_{1:t-1}) P(\overrightarrow{x}_{t-1} \mid \overrightarrow{e}_{1:t-1}) && \text{Apply Product Rule of Probability to joint term} \\
&& &= \alpha P(\overrightarrow{e}_t \mid \overrightarrow{X}_t) \sum\limits_{\overrightarrow{x}_{t-1}} P(\overrightarrow{X}_t \mid \overrightarrow{x}_{t-1}) P(\overrightarrow{x}_{t-1} \mid \overrightarrow{e}_{1:t-1}) && \because \overrightarrow{X}_t \perp \overrightarrow{E}_{1:t-1} \mid \overrightarrow{X}_{t-1} \text{ by First-Order Markov Property} \\
\end{alignat*}$$

In this expression:
* $P(\overrightarrow{x}\_{t-1} \mid \overrightarrow{e}\_{1:t-1})$ is the known scalar entry from the last belief state $\overrightarrow{B}\_{t-1}$.
* $\overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{x}\_{t-1})$ is the row of the transition model corresponding to previous state $\overrightarrow{x}\_{t-1}$.
* $\overrightarrow{P}(\overrightarrow{e}_t \mid \overrightarrow{X}_t)$ is the likelihood vector obtained from the sensor model given current evidence $\overrightarrow{e}_t$.
* $\alpha = \dfrac{1}{\sum\limits_{\overrightarrow{x}_t} P(\overrightarrow{e}_t \mid \overrightarrow{x}_t) P(\overrightarrow{x}_t \mid \overrightarrow{e}\_{1:t-1})}$ is the normalization constant.

This algebraic identity proves why filtering can run continuously in an online stream without growing in memory or execution time:

At every discrete step $t$:
1. **Input**: A static vector of length $|X|$, representing $\overrightarrow{B}\_{t-1} = P(\overrightarrow{X}\_{t-1} \mid \overrightarrow{e}\_{1:t-1})$, and the single new observation $\overrightarrow{e}_t$.
2. **Matrix-Vector Multiplication (Prediction)**: We project $\overrightarrow{B}\_{t-1}$ forward through the transition matrix $T$ where $T\_{ij} = P(X_t = j \mid X\_{t-1} = i)$.
3. **Element-wise Product (Update)**: We perform an element-wise (Hadamard) product between the predicted vector and the sensor likelihood column vector $\overrightarrow{P}(\overrightarrow{e}_t \mid \overrightarrow{X}\_t)$.
4. **Normalization**: We divide by the sum of vector elements to obtain a valid probability distribution.
5. **Output**: The new belief state vector $\overrightarrow{B}_t$, while all older raw observations $\overrightarrow{e}_1, \dots, \overrightarrow{e}\_{t-1}$ are safely discarded from memory.

## 3.3 Step-by-Step Numerical Walkthrough (Umbrella World)

To illustrate the algebraic mechanics of the recursive filtering equation, we compute the belief state for Day 1 and Day 2 of the Umbrella Security Guard problem introduced in Section 1.4.

**Recap of Model Parameters**:
* State variable: $R_t \in \\{r_t, \neg r_t\\}$ (where $r_t$ denotes Rain, $\neg r_t$ denotes No Rain).
* Evidence variable: $U_t \in \\{u_t, \neg u_t\\}$ (where $u_t$ denotes Umbrella observed, $\neg u_t$ denotes No Umbrella).
* Prior Distribution at Day 0:
$$\overrightarrow{P}(R_0) = \langle P(r_0), P(\neg r_0) \rangle = \langle 0.50, 0.50 \rangle$$
* Transition Model $P(R_t \mid R_{t-1})$:
  * $P(r_t \mid r_{t-1}) = 0.70, \quad P(\neg r_t \mid r_{t-1}) = 0.30$
  * $P(r_t \mid \neg r_{t-1}) = 0.30, \quad P(\neg r_t \mid \neg r_{t-1}) = 0.70$
* Sensor Model $P(U_t \mid R_t)$:
  * $P(u_t \mid r_t) = 0.90, \quad P(\neg u_t \mid r_t) = 0.10$
  * $P(u_t \mid \neg r_t) = 0.20, \quad P(\neg u_t \mid \neg r_t) = 0.80$

### 3.3.1 Day 1: Evidence $U_1 = \text{True}$ ($u_1$)

On Day 1, the guard observes the director carrying an umbrella ($U_1 = u_1$).

**Step 1: Prediction Step (Projecting Day 0 to Day 1)**
We calculate the predicted probability of rain before seeing the umbrella by marginalizing over $R_0$:

$$\begin{alignat*}{4}
&& P(r_1) &= \sum\limits_{r_0 \in \\{r_0, \neg r_0\\}} P(r_1 \mid r_0) P(r_0) && \text{Law of Total Probability over Day 0 states} \\
&& &= P(r_1 \mid r_0) P(r_0) + P(r_1 \mid \neg r_0) P(\neg r_0) && \text{Expand summation} \\
&& &= (0.70)(0.50) + (0.30)(0.50) && \text{Substitute transition and prior probabilities} \\
&& &= 0.35 + 0.15 && \text{Compute terms} \\
&& &= 0.50 && \\
\end{alignat*}$$

Similarly, for $\neg r_1$:

$$\begin{alignat*}{4}
&& P(\neg r_1) &= P(\neg r_1 \mid r_0) P(r_0) + P(\neg r_1 \mid \neg r_0) P(\neg r_0) && \text{Law of Total Probability} \\
&& &= (0.30)(0.50) + (0.70)(0.50) && \text{Substitute transition and prior probabilities} \\
&& &= 0.15 + 0.35 && \text{Compute terms} \\
&& &= 0.50 && \\
\end{alignat*}$$

Thus, the predicted state vector before incorporating Day 1 evidence is:

$$\overrightarrow{P}(R_1) = \langle 0.50, 0.50 \rangle$$

**Step 2: Update Step (Incorporating Evidence $U_1 = u_1$)**
We multiply the predicted probabilities by the sensor likelihood of seeing an umbrella:

$$\begin{alignat*}{4}
&& P(R_1 \mid u_1) &= \alpha P(u_1 \mid R_1) P(R_1) && \text{Bayes' Rule} \\
&& &= \alpha \langle P(u_1 \mid r_1) P(r_1), P(u_1 \mid \neg r_1) P(\neg r_1) \rangle && \text{Vector component breakdown} \\
&& &= \alpha \langle (0.90)(0.50), (0.20)(0.50) \rangle && \text{Substitute sensor likelihoods and predictions} \\
&& &= \alpha \langle 0.45, 0.10 \rangle && \text{Unnormalized joint probabilities} \\
\end{alignat*}$$

**Step 3: Normalization**
We compute the normalization constant $\alpha_1$:

$$\alpha_1 = \dfrac{1}{0.45 + 0.10} = \dfrac{1}{0.55} \approx 1.81818$$

Applying $\alpha_1$:

$$P(r_1 \mid u_1) = \dfrac{0.45}{0.55} = \dfrac{9}{11} \approx 0.8182$$

$$P(\neg r_1 \mid u_1) = \dfrac{0.10}{0.55} = \dfrac{2}{11} \approx 0.1818$$

Thus, the updated belief state at the end of Day 1 is:

$$\overrightarrow{B}_1 = \overrightarrow{P}(R_1 \mid u_1) \approx \langle 0.8182, 0.1818 \rangle$$

Notice how seeing an umbrella increased the probability of rain from an initial prior of $0.50$ to nearly $82\%$.

### 3.3.2 Day 2: Evidence $U_2 = \text{True}$ ($u_2$)

On Day 2, the director again brings an umbrella ($U_2 = u_2$). We use $\overrightarrow{B}_1 = \langle 0.8182, 0.1818 \rangle$ as our recursive input.

**Step 1: Prediction Step (Projecting Day 1 to Day 2)**
Marginalizing over Day 1 states:

$$\begin{alignat*}{4}
&& P(r_2 \mid u_1) &= \sum\limits_{r_1 \in \\{r_1, \neg r_1\\}} P(r_2 \mid r_1) P(r_1 \mid u_1) && \text{Marginalize over } R_1 \text{ conditioned on past evidence } u_1 \\
&& &= P(r_2 \mid r_1) P(r_1 \mid u_1) + P(r_2 \mid \neg r_1) P(\neg r_1 \mid u_1) && \text{Expand summation} \\
&& &= (0.70)(0.8182) + (0.30)(0.1818) && \text{Substitute transition parameters and } \overrightarrow{B}_1 \\
&& &\approx 0.5727 + 0.0545 && \text{Compute terms} \\
&& &\approx 0.6273 && \\
\end{alignat*}$$

For $\neg r_2$:

$$\begin{alignat*}{4}
&& P(\neg r_2 \mid u_1) &= P(\neg r_2 \mid r_1) P(r_1 \mid u_1) + P(\neg r_2 \mid \neg r_1) P(\neg r_1 \mid u_1) && \text{Law of Total Probability} \\
&& &= (0.30)(0.8182) + (0.70)(0.1818) && \text{Substitute transition parameters and } \overrightarrow{B}_1 \\
&& &\approx 0.2455 + 0.1273 && \text{Compute terms} \\
&& &\approx 0.3727 && \\
\end{alignat*}$$

Notice that before observing the Day 2 umbrella, the predicted belief of rain dropped from $0.8182$ to $0.6273$. This occurs because the weather has a $30\%$ chance of changing ($P(\neg r_t \mid r_{t-1}) = 0.30$), introducing uncertainty as we project forward in time.

The predicted state vector is:

$$\overrightarrow{P}(R_2 \mid u_1) \approx \langle 0.6273, 0.3727 \rangle$$

**Step 2: Update Step (Incorporating Evidence $U_2 = u_2$)**
Conditioning on the new observation $U_2 = u_2$:

$$\begin{alignat*}{4}
&& P(R_2 \mid u_1, u_2) &= \alpha P(u_2 \mid R_2) P(R_2 \mid u_1) && \text{Bayes' Rule} \\
&& &= \alpha \langle P(u_2 \mid r_2) P(r_2 \mid u_1), P(u_2 \mid \neg r_2) P(\neg r_2 \mid u_1) \rangle && \text{Component breakdown} \\
&& &= \alpha \langle (0.90)(0.6273), (0.20)(0.3727) \rangle && \text{Substitute sensor likelihoods and predictions} \\
&& &\approx \alpha \langle 0.5645, 0.0745 \rangle && \text{Unnormalized joint probabilities} \\
\end{alignat*}$$

**Step 3: Normalization**
We compute the normalization constant $\alpha_2$:

$$\alpha_2 = \dfrac{1}{0.5645 + 0.0745} = \dfrac{1}{0.6391} \approx 1.5647$$

Applying $\alpha_2$:

$$P(r_2 \mid u_1, u_2) = \dfrac{0.5645}{0.6391} \approx 0.8834$$

$$P(\neg r_2 \mid u_1, u_2) = \dfrac{0.0745}{0.6391} \approx 0.1166$$

Thus, the updated belief state at the end of Day 2 is:

$$\overrightarrow{B}_2 = \overrightarrow{P}(R_2 \mid u_1, u_2) \approx \langle 0.8834, 0.1166 \rangle$$

### 3.3.3 Numerical Convergence and Belief Evolution Analysis

Examining the progression of the belief in rain over the sequence of umbrella observations reveals key characteristics of temporal inference:

| Stage | Event / Observation | $P(\text{Rain})$ | $P(\text{No Rain})$ | Core Probabilistic Driver |
| :--- | :--- | :--- | :--- | :--- |
| **Day 0** | Initial Prior | $0.5000$ | $0.5000$ | Stationary equilibrium prior |
| **Day 1: Predict** | Projection $t=0 \to 1$ | $0.5000$ | $0.5000$ | Matrix multiplication with symmetric prior |
| **Day 1: Update** | Observation $U_1 = \text{True}$ | $0.8182$ | $0.1818$ | High sensor likelihood ratio $\dfrac{P(u \mid r)}{P(u \mid \neg r)} = \dfrac{0.90}{0.20} = 4.5$ |
| **Day 2: Predict** | Projection $t=1 \to 2$ | $0.6273$ | $0.3727$ | Temporal diffusion / uncertainty decay toward stationary distribution |
| **Day 2: Update** | Observation $U_2 = \text{True}$ | $0.8834$ | $0.1166$ | Reinforcement by consecutive positive evidence |

Key takeaways from this progression:
1. **The Dampening Effect of the Prediction Step**: Between the update of Day 1 ($0.8182$) and the prediction of Day 2 ($0.6273$), confidence drops. Transition models with non-deterministic transitions always act to inject entropy, pulling belief states toward the system's stationary distribution.
2. **The Reinforcement Effect of Consecutive Evidence**: Observing an umbrella two days in a row overcomes this entropy injection, driving the belief in rain higher ($0.8834$) than it was on Day 1 ($0.8182$).
3. **Asymptotic Convergence**: If the director continues to bring an umbrella every day ($u_1, u_2, u_3, \dots, u_\infty$), the belief state will asymptotically converge to a fixed-point upper bound determined by the balance between the sensor's false-positive rate ($0.20$) and the weather's persistence rate ($0.70$).

# 4. Algorithmic Properties and Summary Reference

## 4.1 Computational Complexity and Forward Algorithm Formulation

### 4.1.1 Time and Space Complexity Analysis

A foundational motivation for temporal modeling in artificial intelligence is maintaining real-time tractability as time advances indefinitely ($t \to \infty$). Analyzing the computational resource requirements highlights the superiority of recursive filtering over naive batch re-computation:

* **Time Complexity per Time Slice ($\mathcal{O}(|X|^2) $)**:
  * For a discrete state space where the hidden variable $\overrightarrow{X}_t$ can take on $N = |X|$ distinct values:

 1. **Phase 1 (Prediction Step)**:

$$\overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t-1}) = \sum\limits_{\overrightarrow{x}\_{t-1}} \left( \overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{x}\_{t-1}) P(\overrightarrow{x}\_{t-1} \mid \overrightarrow{e}\_{1:t-1}) \right)$$

>Evaluating this summation for a single state $\overrightarrow{X}_t = s_i$ requires iterating over all $N$ possible predecessor states $s_j \in \text{States}$, performing $N$ scalar multiplications and $N-1$ additions. Because there are $N$ target states $s_i \in \text{States}$, computing the complete predicted distribution vector takes exactly $N \times N = N^2$ operations. In linear algebra, this corresponds directly to a dense matrix-vector product of size $(N \times N)$ by $(N \times 1)$, requiring $\mathcal{O}(N^2)$ time.

 2. **Phase 2 (Update Step)**:

       $$\overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t}) = \alpha \overrightarrow{P}(\overrightarrow{e}_t \mid \overrightarrow{X}_t) \circ \overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t-1})$$

       Conditioning on new evidence $\overrightarrow{e}_t$ involves an element-wise (Hadamard) vector product between the likelihood vector of size $N$ and the predicted belief vector of size $N$, taking $\mathcal{O}(N)$ operations.

 3. **Normalization**:
       Summing the $N$ unnormalized probabilities to determine the scalar normalization constant $\alpha = \dfrac{1}{\sum\limits_{i=1}^N P(\overrightarrow{e}_t \mid s_i) P(s_i \mid \overrightarrow{e}\_{1:t-1})}$ and scaling each entry requires $2N$ scalar operations, running in $\mathcal{O}(N)$ time.
  * **Overall Time per Step**: $\mathcal{O}(N^2) + \mathcal{O}(N) + \mathcal{O}(N) = \mathcal{O}(N^2) = \mathcal{O}(|X|^2)$. Notice that this runtime is completely independent of the time horizon $t$, achieving $\mathcal{O}(1)$ time complexity with respect to the sequence length $t$.
  * **Cumulative Runtime over Horizon $t$**: Processing a sequence of $t$ observations requires $\mathcal{O}(t \cdot |X|^2)$ total operations, which scales strictly linearly with sequence length. By contrast, a naive batch inference algorithm that reconstructs the joint tree from scratch at each step takes $\mathcal{O}(t^2 \cdot |X|^2)$ cumulative time.

* **Space Complexity ($\mathcal{O}(|X|) $)**:
  * The memory footprint required by the online agent at time step $t$ is strictly bounded:
    1. The belief state at the previous step, $\overrightarrow{B}\_{t-1} = \overrightarrow{P}(\overrightarrow{X}\_{t-1} \mid \overrightarrow{e}\_{1:t-1})$, stored as an $N$-dimensional probability vector ($\mathcal{O}(N)$ space).
    2. The stationary transition matrix $T$ of dimensions $N \times N$, which remains invariant over time ($\mathcal{O}(N^2)$ fixed model parameter memory).
    3. The current sensor observation vector $\overrightarrow{e}_t$ and resulting likelihood vector of length $N$ ($\mathcal{O}(N)$ space).
  * Critically, the past observation history $\overrightarrow{e}\_{1:t-1}$ does **not** need to be retained in memory. The belief state vector $\overrightarrow{B}\_{t-1}$ acts as a sufficient statistic summarizing all informative history from time $0$ to $t-1$. Thus, dynamic auxiliary memory is strictly $\mathcal{O}(|X|)$, achieving $\mathcal{O}(1)$ memory growth with respect to time horizon $t$.

### 4.1.2 Vectorized Matrix Formulation: The Forward Equation

In modern scientific computing libraries (such as NumPy or PyTorch), the recursive filtering algorithm is executed using vectorized tensor operations. This avoids explicit Python loops over states and leverages hardware acceleration (SIMD instructions and GPU parallelism).

Let the state space consist of $N$ discrete values $\text{States} = \{s_1, s_2, \dots, s_N\}$. We define:
* **Belief State Vector ($\overrightarrow{b}_t \in \mathbb{R}^{N \times 1}$)**:
  $$\overrightarrow{b}_t = \begin{pmatrix} P(\overrightarrow{X}_t = s_1 \mid \overrightarrow{e}_{1:t}) \\ P(\overrightarrow{X}_t = s_2 \mid \overrightarrow{e}_{1:t}) \\ \vdots \\ P(\overrightarrow{X}_t = s_N \mid \overrightarrow{e}_{1:t}) \end{pmatrix}$$
* **Transition Matrix ($T \in \mathbb{R}^{N \times N}$)**:
  Where row $i$, column $j$ contains the transition probability from state $s_j$ to state $s_i$:
  $$T_{ij} = P(\overrightarrow{X}_t = s_i \mid \overrightarrow{X}_{t-1} = s_j)$$
  $$\begin{alignat*}{4}
  && T &= \begin{pmatrix} 
  P(s_1 \mid s_1) & P(s_1 \mid s_2) & \dots & P(s_1 \mid s_N) \\
  P(s_2 \mid s_1) & P(s_2 \mid s_2) & \dots & P(s_2 \mid s_N) \\
  \vdots & \vdots & \ddots & \vdots \\
  P(s_N \mid s_1) & P(s_N \mid s_2) & \dots & P(s_N \mid s_N)
  \end{pmatrix} && \text{Column-stochastic matrix where } \sum\limits_{i=1}^N T_{ij} = 1 \\
  \end{alignat*}$$
* **Sensor Observation Matrix ($O_t \in \mathbb{R}^{N \times N}$)**:
  A diagonal matrix populated with the likelihood of observing current evidence $\overrightarrow{e}_t$ given each underlying state $s_i$:
  $$\begin{alignat*}{4}
  && O_t &= \text{diag}\left( P(\overrightarrow{e}_t \mid \overrightarrow{X}_t = s_1), P(\overrightarrow{e}_t \mid \overrightarrow{X}_t = s_2), \dots, P(\overrightarrow{e}_t \mid \overrightarrow{X}_t = s_N) \right) && \\
  && &= \begin{pmatrix} 
  P(\overrightarrow{e}_t \mid s_1) & 0 & \dots & 0 \\
  0 & P(\overrightarrow{e}_t \mid s_2) & \dots & 0 \\
  \vdots & \vdots & \ddots & \vdots \\
  0 & 0 & \dots & P(\overrightarrow{e}_t \mid s_N)
  \end{pmatrix} && \\
  \end{alignat*}$$

Under this linear algebraic formulation, the two phases of filtering unify into an elegant matrix-vector product:

1. **Prediction Step**:
   $$\overrightarrow{b}_{t \mid t-1} = T \overrightarrow{b}_{t-1}$$
2. **Update Step**:
   $$\overrightarrow{b}_t = \alpha O_t \overrightarrow{b}_{t \mid t-1} = \alpha O_t T \overrightarrow{b}_{t-1}$$

where $\alpha = \dfrac{1}{\mathbf{1}^T (O_t T \overrightarrow{b}_{t-1})}$ is the scalar normalization factor (with $\mathbf{1}$ denoting a column vector of ones, such that $\mathbf{1}^T \overrightarrow{v} = \sum\limits_{i=1}^N v_i$).

```python
# NumPy Vectorized Implementation of a Single Filtering Step
import numpy as np

def filtering_step(b_prev: np.ndarray, T: np.ndarray, obs_likelihood: np.ndarray) -> np.ndarray:
    """
    Executes one recursive step of forward filtering.
    
    Parameters:
        b_prev: np.ndarray of shape (N, 1), belief state at time t-1
        T: np.ndarray of shape (N, N), column-stochastic transition matrix
        obs_likelihood: np.ndarray of shape (N, 1), P(e_t | X_t = s_i)
        
    Returns:
        b_curr: np.ndarray of shape (N, 1), updated belief state at time t
    """
    # Phase 1: Prediction (Matrix-Vector Multiplication)
    b_pred = np.dot(T, b_prev)
    
    # Phase 2: Update (Element-wise Hadamard product with sensor likelihood)
    b_unnormalized = obs_likelihood * b_pred
    
    # Normalization
    alpha = 1.0 / np.sum(b_unnormalized)
    b_curr = alpha * b_unnormalized
    
    return b_curr
```

## 4.2 Summary Matrix of Temporal Probabilistic Formulas

To serve as a comprehensive reference, the following table summarizes the fundamental definitions, target inference queries, mathematical formulations, and algorithmic mechanics across all temporal reasoning tasks introduced in Modules 3a:

| Dimension / Task | Mathematical Query Form | Primary Operational Mechanism | Temporal Horizon Relationship |
| :--- | :--- | :--- | :--- |
| **First-Order Markov Transition Model** | $P(\overrightarrow{X}_t \mid \overrightarrow{X}_{t-1})$ | Encodes temporal physics/dynamics; d-separates current state from past history | $\overrightarrow{X}_{t-1} \to \overrightarrow{X}_t$ |
| **Sensor Observation Model** | $P(\overrightarrow{E}_t \mid \overrightarrow{X}_t)$ | Encodes sensor noise and diagnostic likelihood; d-separates observation from past states | $\overrightarrow{X}_t \to \overrightarrow{E}_t$ |
| **Filtering (Tracking)** | $\overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t})$ | Two-phase recursive cycle: Prediction (marginalization) followed by Update (Bayes' Rule) | Present state ($k = t$) given past and present evidence |
| **Prediction (Forecasting)** | $\overrightarrow{P}(\overrightarrow{X}_{t+h} \mid \overrightarrow{e}_{1:t}), h > 0$ | Repeated multiplication by transition matrix $T^h$; decays toward stationary distribution $\overrightarrow{\pi}_\infty$ | Future state ($k > t$) without subsequent evidence |
| **Smoothing (Hindsight)** | $\overrightarrow{P}(\overrightarrow{X}_k \mid \overrightarrow{e}_{1:t}), k < t$ | Forward-Backward algorithm combining forward filtering pass with backward evidence message pass | Past state ($k < t$) conditioned on future evidence |
| **Most Likely Explanation** | $\arg\max\limits_{\overrightarrow{x}_{1:t}} P(\overrightarrow{x}_{1:t} \mid \overrightarrow{e}_{1:t})$ | Dynamic programming via Viterbi algorithm to decode the optimal state sequence path | Sequence decoding over entire trajectory ($1 \le k \le t$) |

### 4.2.1 Core Formula Reference Sheet

* **Full Joint Distribution Factorization**:
  $$P(\overrightarrow{X}_0, \dots, \overrightarrow{X}_t, \overrightarrow{E}_1, \dots, \overrightarrow{E}_t) = P(\overrightarrow{X}_0) \prod\limits_{i=1}^t \left( P(\overrightarrow{X}_i \mid \overrightarrow{X}_{i-1}) P(\overrightarrow{E}_i \mid \overrightarrow{X}_i) \right)$$

* **Prediction Phase (Marginalization / Total Probability)**:
  $$\overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1}) = \sum\limits_{\overrightarrow{x}_{t-1}} \left( \overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{x}_{t-1}) P(\overrightarrow{x}_{t-1} \mid \overrightarrow{e}_{1:t-1}) \right)$$

* **Update Phase (Bayes' Rule conditioning on evidence $\overrightarrow{e}_t$)**:
  $$\overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t}) = \alpha \overrightarrow{P}(\overrightarrow{e}_t \mid \overrightarrow{X}_t) \circ \overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t-1})$$

* **Unified Recursive Master Filtering Equation**:
  $$\overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{e}_{1:t}) = \alpha \overrightarrow{P}(\overrightarrow{e}_t \mid \overrightarrow{X}_t) \circ \left( \sum\limits_{\overrightarrow{x}_{t-1}} \left( \overrightarrow{P}(\overrightarrow{X}_t \mid \overrightarrow{x}_{t-1}) P(\overrightarrow{x}_{t-1} \mid \overrightarrow{e}_{1:t-1}) \right) \right)$$

* **Scalar Normalization Constant $\alpha$**:
  $$\alpha = \dfrac{1}{\sum\limits_{\overrightarrow{x}_t} \left( P(\overrightarrow{e}_t \mid \overrightarrow{x}_t) P(\overrightarrow{x}_t \mid \overrightarrow{e}_{1:t-1}) \right)} = \dfrac{1}{P(\overrightarrow{e}_t \mid \overrightarrow{e}_{1:t-1})}$$







