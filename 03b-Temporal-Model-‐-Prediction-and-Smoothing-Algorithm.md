# 1. Overview of Temporal Inference Tasks

## 1.1 Context within Temporal Models: Evolution from Filtering (Module 3a) to Prediction and Smoothing

### 1.1.1 Limitations of Atemporal Reasoning and the Role of Filtering
In static probabilistic models (such as the standard Bayesian Networks analyzed in Module 2a), random variables represent timeless propositions or singular events evaluated at a single static instant. However, dynamic real-world environments evolve over time: physical parameters shift, physiological indicators fluctuate, and sensory observations arrive as an ongoing sequential stream.

In Module 3a, we formalized temporal probabilistic models by unrolling discrete time slices $t \in \{0, 1, 2, \dots\}$. To prevent computational history from expanding without bound, we imposed two structural assumptions:
1. The **First-Order Markov Assumption**: The current true physical state $\overrightarrow{X}_t$ depends exclusively on the immediately preceding state $\overrightarrow{X}\_{t-1}$, rendering $\overrightarrow{X}_t$ conditionally independent of all earlier history $\overrightarrow{X}\_{0:t-2}$ given $\overrightarrow{X}\_{t-1}$.
2. The **Sensor Markov Assumption**: The observable evidence $\overrightarrow{E}_t$ generated at time $t$ depends strictly on the concurrent physical state $\overrightarrow{X}_t$, rendering $\overrightarrow{E}_t$ conditionally independent of all past states and observations given $\overrightarrow{X}_t$.

Under these assumptions, Module 3a developed the **Filtering Algorithm** (also known as the **Forward Algorithm**), which maintains an up-to-date belief state $\overrightarrow{B}_t = P(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t})$ online. By interleaving a **prediction step** (propagating uncertainty forward via the transition model) with an **update step** (incorporating the latest evidence $\overrightarrow{e}_t$ via Bayes' Rule), filtering computes the current state distribution in $O(1)$ constant time per step and $O(|\overrightarrow{X}|)$ memory.

### 1.1.2 Beyond Current Tracking: The Need for Forward Projection and Retrospective Revision
While filtering provides real-time state tracking for an agent situated at the present moment $t$, real-world decision-making demands two additional temporal reasoning operations:
1. **Anticipating the Future (Prediction)**: Often, decisions must be made before corresponding sensory evidence becomes available. For instance, an autonomous agent planning a trajectory must anticipate obstacle positions seconds into the future, an emergency response unit must forecast severe storm landfall hours before satellite telemetry arrives, and text editors must predict impending keystrokes to power real-time autocomplete. Computing $P(\overrightarrow{X}\_{t+h} \mid \overrightarrow{e}\_{1:t})$ for $h > 0$ requires running the dynamical system forward in time without the conditioning anchor of new observations.
2. **Revising History in Hindsight (Smoothing)**: Real-time observations are inevitably corrupted by sensor noise, measurement dropouts, and perceptual ambiguities. While filtering produces the optimal estimate possible using evidence up to the moment an event occurred ($P(\overrightarrow{X}_k \mid \overrightarrow{e}\_{1:k}) $), subsequent observations $\overrightarrow{e}\_{k+1:t}$ carry retrospective information about what must have transpired earlier. In clinical diagnostics, tracking disease progression over a week provides crucial hindsight that clarifies whether an ambiguous symptom on Day 2 was an early indicator of sepsis or a benign measurement artifact. Computing $P(\overrightarrow{X}_k \mid \overrightarrow{e}\_{1:t})$ for $k < t$ leverages future evidence to smooth out noise and reconstruct a high-fidelity historical trajectory.

### 1.1.3 The Temporal Bayesian Network Backbone
The probabilistic dependencies connecting filtering, prediction, and smoothing are governed by the unrolled temporal Bayesian Network Directed Acyclic Graph (DAG):

```mermaid
graph TD
    subgraph Past["Past Slices (0 to k)"]
        X0["State: X_0"] --> X1["State: X_1"]
        X1 --> E1["Evidence: E_1"]
        X1 -.-> Xk["State: X_k"]
        Xk --> Ek["Evidence: E_k"]
    end

    subgraph Present["Present Horizon Slice (t)"]
        Xk -.-> Xt["State: X_t"]
        Xt --> Et["Evidence: E_t"]
    end

    subgraph Future["Future Projection Slices (t+1 to t+h)"]
        Xt --> Xt1["State: X_t+1"]
        Xt1 -.-> Xth["State: X_t+h"]
    end

    classDef hidden fill:#e8f4f8,stroke:#0288d1,stroke-width:2px;
    classDef observed fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    class X0,X1,Xk,Xt,Xt1,Xth hidden;
    class E1,Ek,Et observed;
```

In this unrolled topology:
* **Horizontal Markov Chain Backbone**: Directed transition edges $\overrightarrow{X}_{i-1} \to \overrightarrow{X}_i$ propagate the physical dynamics forward across discrete time slices.
* **Vertical Diagnostic Emission Arcs**: Directed observation edges $\overrightarrow{X}_i \to \overrightarrow{E}_i$ model sensor noise and diagnostic likelihoods.
* **Evidence Horizon**: Sensor readings are observed up to time $t$ ($\overrightarrow{e}_{1:t} = \{\overrightarrow{e}_1, \overrightarrow{e}_2, \dots, \overrightarrow{e}_t\} $). Beyond time $t$, future sensor nodes $\overrightarrow{E}\_{t+1}, \dots, \overrightarrow{E}\_{t+h}$ remain unobserved random variables.

## 1.2 Unified Taxonomy of Temporal Inference: Query Times vs. Evidence Horizons

### 1.2.1 Formal Horizon Framework: Target State Time $k$ vs. Evidence Horizon $t$
In probabilistic temporal reasoning, any inference task is characterized by evaluating the conditional distribution of a hidden state vector $\overrightarrow{X}_k$ evaluated at time index $k$, conditioned on an evidence stream observed across the horizon interval from time $1$ to time $t$, denoted compactly as:

$$P(\overrightarrow{X}_k \mid \overrightarrow{e}_{1:t}) = P(\overrightarrow{X}_k \mid \overrightarrow{e}_1, \overrightarrow{e}_2, \dots, \overrightarrow{e}_t)$$

The temporal relationship between the query time index $k$ and the observation boundary $t$ categorizes the foundational inference tasks of temporal reasoning:

```mermaid
graph TD
    EvidenceHorizon["Evidence Stream Observed: e_1:t (Horizon t)"] --> QueryBranch{"Temporal Relationship of Query Time k to Horizon t"}
    QueryBranch -- "k = t" --> TaskFilter["Filtering: P(X_t | e_1:t)<br/>Track Current State in Real Time"]
    QueryBranch -- "k = t + h (h > 0)" --> TaskPred["Prediction: P(X_t+h | e_1:t)<br/>Forecast Future State Without New Evidence"]
    QueryBranch -- "k < t (0 <= k < t)" --> TaskSmooth["Smoothing: P(X_k | e_1:t)<br/>Retrospective Hindsight Using Future Evidence"]
    QueryBranch -- "k = 1:t (Joint Path)" --> TaskViterbi["Most Likely Explanation: argmax P(x_1:t | e_1:t)<br/>Viterbi Global Trajectory Sequence Decoding"]

    classDef default fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef taskCard fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    class TaskFilter,TaskPred,TaskSmooth,TaskViterbi taskCard;
```

### 1.2.2 Filtering: Tracking the Present ($k = t$)
* **Target Query Form**: $P(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t})$
* **Temporal Horizon**: The query variable $\overrightarrow{X}_t$ exactly coincides with the most recent observation $\overrightarrow{e}_t$.
* **Operational Objective**: To maintain an accurate, online belief distribution over the system's current physical state by recursively integrating the latest observation while discarding historical raw sensor data.
* **Algorithmic Role**: Serves as the recursive foundation for both prediction and smoothing. The belief state $\overrightarrow{B}_t$ produced by filtering acts as the initial starting state for forward prediction and supplies the forward message pass in smoothing.

### 1.2.3 Prediction: Forecasting the Future ($k = t + h, h > 0$)
* **Target Query Form**: $P(\overrightarrow{X}\_{t+h} \mid \overrightarrow{e}\_{1:t})$ where $h \ge 1$
* **Temporal Horizon**: The query state $\overrightarrow{X}\_{t+h}$ lies $h$ discrete time steps ahead of the latest observed evidence $\overrightarrow{e}_t$.
* **Operational Objective**: To project the system's state distribution into the future in the absence of upcoming sensor telemetry.
* **Algorithmic Mechanism**: Because no observations exist for time steps $t+1$ through $t+h$, prediction repeatedly applies the state transition model $P(\overrightarrow{X}_{i} \mid \overrightarrow{X}\_{i-1})$ via marginalization. Prediction is mathematically equivalent to filtering without performing an update step.
* **Information Decay**: With each additional forward step $h$, the conditioning influence of past evidence $\overrightarrow{e}\_{1:t}$ attenuates due to transition noise. As $h \to \infty$, the predictive distribution asymptotically converges to the stationary distribution $\overrightarrow{\pi}_\infty$ of the underlying Markov process.

### 1.2.4 Smoothing: Hindsight over the Past ($k < t$)
* **Target Query Form**: $P(\overrightarrow{X}_k \mid \overrightarrow{e}\_{1:t})$ where $0 \le k < t$
* **Temporal Horizon**: The query state $\overrightarrow{X}_k$ represents a historical event that occurred prior to the evidence horizon $t$.
* **Operational Objective**: To reconstruct historical states with greater accuracy and lower variance than was attainable at the moment $k$ when the event originally transpired.
* **Algorithmic Mechanism**: Smoothing partitions the total evidence $\overrightarrow{e}\_{1:t}$ around time slice $k$ into two components:
  1. Past and concurrent evidence $\overrightarrow{e}\_{1:k}$, processed via the standard forward filtering algorithm to yield the forward message $\overrightarrow{f}\_{1:k}$.
  2. Future evidence $\overrightarrow{e}\_{k+1:t}$, processed backward in time from horizon $t$ down to $k$ to yield the backward message $\overrightarrow{b}\_{k+1:t}$.
* Pointwise fusion of the forward and backward messages computes the smoothed posterior $P(\overrightarrow{X}_k \mid \overrightarrow{e}\_{1:t}) = \alpha \overrightarrow{f}\_{1:k} \circ \overrightarrow{b}\_{k+1:t}$.

### 1.2.5 Most Likely Explanation: Decoding State Sequences ($k = 1:t$)
* **Target Query Form**: $\underset{\overrightarrow{x}\_{1:t}}{\text{argmax}}~P(\overrightarrow{x}\_{1:t} \mid \overrightarrow{e}\_{1:t})$
* **Operational Objective**: Rather than computing isolated marginal probabilities $P(\overrightarrow{X}_k \mid \overrightarrow{e}\_{1:t})$ independently for each individual time step, the Most Likely Explanation task identifies the globally optimal, joint state trajectory $\overrightarrow{x}\_{1:t}^{\*} = (\overrightarrow{x}_1^{\*}, \dots, \overrightarrow{x}_t^{\*})$ that maximizes the joint posterior probability given all observed evidence.
* **Algorithmic Distinction**: Solved via the **Viterbi Algorithm** (Module 3c), which replaces the summation (marginalization) operators in forward filtering with maximization operators.

### 1.2.6 Comparative Taxonomy Matrix

| Inference Task | Mathematical Query Form | Horizon Relationship | Computational Engine | Key Practical Characteristic |
| :--- | :--- | :--- | :--- | :--- |
| **Filtering** | $P(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t})$ | $k = t$ | Online Forward Recursion (Predict + Update) | Real-time tracking; constant $O(1)$ time and $O(\|\overrightarrow{X}\|)$ memory per step |
| **Prediction** | $P(\overrightarrow{X}\_{t+h} \mid \overrightarrow{e}_{1:t})$ | $k = t + h$ ($h > 0$) | Repeated Matrix Multiplication (Transition Only) | Forward forecasting without observations; decays asymptotically to stationary distribution $\overrightarrow{\pi}_\infty$ |
| **Smoothing** | $P(\overrightarrow{X}_k \mid \overrightarrow{e}\_{1:t})$ | $k < t$ ($0 \le k < t$) | Forward-Backward Message Fusion | Retrospective analysis; incorporates future evidence to filter measurement noise |
| **Most Likely Explanation** | $\underset{\overrightarrow{x}\_{1:t}}{\text{argmax}}~P(\overrightarrow{x}\_{1:t} \mid \overrightarrow{e}\_{1:t})$ | Joint Sequence $1:t$ | Viterbi Dynamic Programming (Max-Product) | Global sequence decoding; avoids generating mutually inconsistent independent state estimates |

## 1.3 Real-World Application Domains

### 1.3.1 Speech Processing and Natural Language Autocomplete
Speech recognition and predictive text composition rely heavily on the full temporal inference taxonomy:
* **The Underlying Dynamic System**:
  * Hidden State ($\overrightarrow{X}_t$): Intended phonemes, lexical tokens, or semantic concepts.
  * Observed Evidence ($\overrightarrow{E}_t$): Acoustic spectral vectors (e.g., Mel-Frequency Cepstral Coefficients, MFCCs) or recorded user keystrokes.
* **Inference Modes in Action**:
  * **Prediction (Real-Time Text Autocomplete)**: When a user types a prefix in a word processor or search engine, the system evaluates $P(\overrightarrow{X}\_{t+1} \mid \overrightarrow{e}_{1:t})$ to anticipate upcoming words based on lexical language models and typing history.
  * **Smoothing (Post-Utterance Transcription Refinement)**: In speech-to-text engines, an acoustic signal at time $k$ may be ambiguous (e.g., homophones such as "there", "their", or "they're"). By withholding final word assignment until the entire spoken sentence concludes at time $t$, backward smoothing incorporates subsequent words $\overrightarrow{e}\_{k+1:t}$ to resolve the ambiguous token using grammatical context.

### 1.3.2 Video Tracking and Robotics State Estimation
Autonomous robotic navigation and surveillance camera vision require continuous tracking of moving physical targets:
* **The Underlying Dynamic System**:
  * Hidden State ($\overrightarrow{X}_t$): True continuous or discrete physical coordinates, velocity, and orientation of a moving target.
  * Observed Evidence ($\overrightarrow{E}_t$): Noisy bounding box detections, LiDAR range returns, or pixel coordinate measurements.
* **Inference Modes in Action**:
  * **Filtering**: Provides real-time state estimates to guide immediate motor control and collision avoidance.
  * **Prediction**: Projects target coordinates forward when line-of-sight is temporarily occluded (e.g., a vehicle passing behind a highway billboard), predicting $P(\overrightarrow{X}\_{t+h} \mid \overrightarrow{e}\_{1:t})$ until optical re-acquisition occurs.
  * **Smoothing**: In post-mission flight telemetry analysis or video production tracking, retrospective smoothing runs the backward algorithm over recorded video frames, eliminating optical jitter and camera sensor artifacts to reconstruct the exact, smooth physical trajectory.

### 1.3.3 Patient Health Telemetry and Clinical Diagnosis
In medical intensive care units (ICUs) and chronic disease management (such as continuous glucose tracking for diabetes):
* **The Underlying Dynamic System**:
  * Hidden State ($\overrightarrow{X}_t$): True physiological status (e.g., systemic insulin sensitivity, onset of internal sepsis, arterial cardiac output).
  * Observed Evidence ($\overrightarrow{E}_t$): Intermittent biosensor readings, blood glucose telemetry, heart rate monitors, and clinical lab results.
* **Inference Modes in Action**:
  * **Filtering**: Monitors patient vital signs in real time, triggering clinical alarms if the probability of an acute adverse event crosses a critical medical threshold.
  * **Smoothing**: Post-treatment medical auditing utilizes patient records over an extended multi-day horizon $t$ to evaluate $P(\overrightarrow{X}_k \mid \overrightarrow{e}\_{1:t})$. Retrospective smoothing pinpoints the precise historical moment $k$ a patient's metabolic state deteriorated, clarifying whether sudden organ distress was caused by gradual bacterial infection or an acute drug reaction.

### 1.3.4 Meteorology and Financial Forecasting
Macroscopic stochastic processes such as weather patterns and economic markets operate with substantial uncertainty:
* **The Underlying Dynamic System**:
  * Hidden State ($\overrightarrow{X}_t$): Latent atmospheric pressure systems (Rain / No Rain) or latent economic volatility regimes (High Volatility / Bullish Equilibrium).
  * Observed Evidence ($\overrightarrow{E}_t$): Physical sensor observations (e.g., director carrying an umbrella, barometric sensors) or market transactions (e.g., daily asset returns, trading volume).
* **Inference Modes in Action**:
  * **Prediction**: The core engine of weather forecasting and quantitative portfolio risk modeling. Given economic indicators up to the current fiscal quarter $t$, analysts compute $P(\overrightarrow{X}\_{t+h} \mid \overrightarrow{e}\_{1:t})$ to forecast market liquidity and risk exposure over subsequent quarters.
  * **Smoothing**: Reconstructs historical climatological benchmarks or backtests financial risk models by evaluating how latent volatility states evolved during historical financial crises.

# 2. Prediction in Temporal Models

## 2.1 Problem Formulation and Intuitive Framing (Filtering Without Incoming Evidence)

### 2.1.1 Conceptual Definition
In Module 3a, we established the **filtering** framework, which continuously updates an agent's current belief state $\overrightarrow{B}_t = P(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t})$ as each discrete time slice delivers a new sensor observation $\overrightarrow{e}_t$. Filtering operates strictly in lockstep with incoming observations ($k = t$).

**Prediction** (also known as **state forecasting** or **forward projection**) addresses scenarios where the agent must estimate the probability distribution over a future hidden state $\overrightarrow{X}\_{t+k}$ (where $k \ge 1$) conditioned exclusively on observations collected up to time $t$ ($\overrightarrow{e}\_{1:t}$):

$$P(\overrightarrow{X}_{t+k} \mid \overrightarrow{e}_{1:t}) \quad \text{for } k \ge 1$$

In the lecture's framing, prediction is mathematically characterized as **filtering without new evidence**. Because the target time $t+k$ lies beyond the current evidence horizon $t$, no sensor observations exist for the intermediate steps $t+1, t+2, \dots, t+k$. Consequently, the agent cannot perform the Bayesian update step. The calculation advances purely through repeated applications of the state transition model.

### 2.1.2 Operational Scenarios in Computer Science and Data Science
Prediction algorithms are vital in domains where decision-making must preempt physical events:
* **Interactive Autocomplete & Generative Language Modeling**: When a user types a prompt into a text editor or virtual keyboard, the system predicts the subsequent tokens $\overrightarrow{X}\_{t+1}, \overrightarrow{X}\_{t+2}$ based exclusively on the previously typed characters $\overrightarrow{e}\_{1:t}$ before the user strikes the next key.
* **Autonomous Navigation & Sensor Occlusion**: When a self-driving vehicle tracks a pedestrian who walks behind a bus or through a tunnel, visual telemetry $\overrightarrow{e}$ ceases. The tracking module switches from filtering to prediction, projecting the pedestrian's coordinates forward using kinematic transition models to prevent collisions.
* **Early Warning Telemetry**: In cloud infrastructure monitoring, predictive models project server memory utilization 15 minutes into the future based on historical telemetry to trigger autoscaling before out-of-memory crashes occur.

```mermaid
graph TD
    subgraph EvidencePhase["Evidence Available (Filtering Horizon t)"]
        X0["State: X_0"] --> X1["State: X_1"]
        X1 --> X2["State: X_2"]
        X2 -.-> Xt["Current State: X_t"]
        X1 --> E1["Evidence: e_1"]
        X2 --> E2["Evidence: e_2"]
        Xt --> Et["Evidence: e_t"]
    end

    subgraph PredictionPhase["No Evidence Available (Forecast Horizon t + k)"]
        Xt --> XtPlus1["Future State: X_t+1"]
        XtPlus1 --> XtPlus2["Future State: X_t+2"]
        XtPlus2 -.-> XtPlusK["Future State: X_t+k"]
        NoE1["No Evidence (Future)"]
        NoE2["No Evidence (Future)"]
        NoEK["No Evidence (Future)"]
    end

    classDef observed fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef hidden fill:#e8f4f8,stroke:#0288d1,stroke-width:2px;
    classDef missing fill:#fff3e0,stroke:#e65100,stroke-width:2px,stroke-dasharray: 5 5;

    class E1,E2,Et observed;
    class X0,X1,X2,Xt,XtPlus1,XtPlus2,XtPlusK hidden;
    class NoE1,NoE2,NoEK missing;
```

## 2.2 Mathematical Derivation via Bayesian Network Principles

### 2.2.1 Connection to Module 3a One-Step Prediction (Reference Baseline)
In Module 3a (Section 3.2.3.3), we derived the one-step-ahead prediction distribution as the first phase of the recursive filtering cycle. Specifically, given the filtered belief state at time $t-1$, denoted $\overrightarrow{B}\_{t-1} = P(\overrightarrow{X}\_{t-1} \mid \overrightarrow{e}\_{1:t-1})$, the predicted state distribution prior to observing $\overrightarrow{e}_t$ was proven to be:

$$P(\overrightarrow{X}_t \mid \overrightarrow{e}\_{1:t-1}) = \sum\limits_{\overrightarrow{x}\_{t-1}} P(\overrightarrow{X}_t \mid \overrightarrow{x}\_{t-1}) P(\overrightarrow{x}\_{t-1} \mid \overrightarrow{e}\_{1:t-1})$$

In Module 3b, this one-step projection serves as our inductive base case. When projecting forward from the current time $t$ to $t+1$ with evidence $\overrightarrow{e}\_{1:t}$, the equation takes the identical form:

$$P(\overrightarrow{X}\_{t+1} \mid \overrightarrow{e}\_{1:t}) = \sum\limits_{\overrightarrow{x}_t} P(\overrightarrow{X}\_{t+1} \mid \overrightarrow{x}_t) P(\overrightarrow{x}_t \mid \overrightarrow{e}\_{1:t})$$

Here, $P(\overrightarrow{x}_t \mid \overrightarrow{e}\_{1:t})$ is precisely the current filtered belief vector $\overrightarrow{B}_t$, and $P(\overrightarrow{X}\_{t+1} \mid \overrightarrow{x}_t)$ is the transition model.

### 2.2.2 Multi-Step State Projection Problem Formulation
To generalize to an arbitrary future horizon $k > 1$, we formulate the multi-step prediction task as computing:

$$P(\overrightarrow{X}\_{t+k+1} \mid \overrightarrow{e}\_{1:t})$$

recursively from the intermediate predictive distribution at horizon $k$, namely $P(\overrightarrow{X}\_{t+k} \mid \overrightarrow{e}\_{1:t})$.

### 2.2.3 Bayes Net d-Separation Proof of the Multi-Step State Recursion
While the lecture introduces the multi-step recursion directly, we can ground it rigorously in the unrolled Bayesian Network DAG structure established in Module 3a.

Consider the causal chain unrolled past the evidence horizon $t$:

$$\overrightarrow{E}\_{1:t} \dots \longrightarrow \overrightarrow{X}_t \longrightarrow \overrightarrow{X}\_{t+1} \longrightarrow \dots \longrightarrow \overrightarrow{X}\_{t+k} \longrightarrow \overrightarrow{X}\_{t+k+1}$$

```mermaid
graph TD
    E_hist["Historical Evidence: e_1:t"] -.-> Xt["State: X_t"]
    Xt --> XtPlus1["State: X_t+1"]
    XtPlus1 -.-> XtPlusK["Intermediate Future State: X_t+k"]
    XtPlusK --> XtPlusKPlus1["Target Future State: X_t+k+1"]

    classDef evidence fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef state fill:#e8f4f8,stroke:#0288d1,stroke-width:2px;
    class E_hist evidence;
    class Xt,XtPlus1,XtPlusK,XtPlusKPlus1 state;
```

We now derive the general multi-step Chapman-Kolmogorov recursion from first principles:

$$\begin{alignat*}{4}
&& P(\overrightarrow{X}_{t+k+1} \mid \overrightarrow{e}_{1:t}) &= \sum\limits_{\overrightarrow{x}_{t+k}} P(\overrightarrow{X}_{t+k+1}, \overrightarrow{x}_{t+k} \mid \overrightarrow{e}_{1:t}) && \text{Marginalize over intermediate future state } \overrightarrow{X}_{t+k} \\
&& &= \sum\limits_{\overrightarrow{x}_{t+k}} P(\overrightarrow{X}_{t+k+1} \mid \overrightarrow{x}_{t+k}, \overrightarrow{e}_{1:t}) P(\overrightarrow{x}_{t+k} \mid \overrightarrow{e}_{1:t}) && \text{Apply Product Rule with background context } \overrightarrow{e}_{1:t} \\
&& &= \sum\limits_{\overrightarrow{x}_{t+k}} P(\overrightarrow{X}_{t+k+1} \mid \overrightarrow{x}_{t+k}) P(\overrightarrow{x}_{t+k} \mid \overrightarrow{e}_{1:t}) && \because \overrightarrow{X}_{t+k+1} \perp \overrightarrow{E}_{1:t} \mid \overrightarrow{X}_{t+k} \text{ by d-separation (First-Order Markov)} \\
\end{alignat*}$$

**Bayes Net Justification of Step 3**:
In the unrolled Bayesian Network, the intermediate state node $\overrightarrow{X}_{t+k}$ lies directly on the active directed path between the historical evidence variables $\overrightarrow{E}\_{1:t}$ and the target state $\overrightarrow{X}\_{t+k+1}$. Conditioning on $\overrightarrow{X}\_{t+k}$ blocks this causal path. By the d-separation theorem, $\overrightarrow{X}\_{t+k+1}$ is conditionally independent of all historical evidence $\overrightarrow{E}\_{1:t}$ given the intermediate state:

$$\overrightarrow{X}\_{t+k+1} \perp \overrightarrow{E}\_{1:t} \mid \overrightarrow{X}\_{t+k}$$

Consequently:

$$P(\overrightarrow{X}\_{t+k+1} \mid \overrightarrow{x}\_{t+k}, \overrightarrow{e}\_{1:t}) = P(\overrightarrow{X}\_{t+k+1} \mid \overrightarrow{x}\_{t+k})$$

This simplifies the conditional distribution into the stationary state transition probability $P(\overrightarrow{X}\_{t+k+1} \mid \overrightarrow{x}\_{t+k})$, proving the master prediction recursion.

### 2.2.4 Matrix Representation for Discrete State Spaces
For a discrete system with $N$ states, let the belief distribution be represented as a row vector $\overrightarrow{P}\_{t+k} = P(\overrightarrow{X}\_{t+k} \mid \overrightarrow{e}\_{1:t})$ of size $1 \times N$. Let $\overrightarrow{T}$ be the $N \times N$ transition probability matrix where entry $\overrightarrow{T}\_{i,j} = P(X\_{t+1} = j \mid X_t = i)$.

The recursive prediction formula corresponds to a vector-matrix product:

$$\overrightarrow{P}\_{t+k+1} = \overrightarrow{P}\_{t+k} \overrightarrow{T}$$

By unrolling the recursion over $k$ lead steps starting from the filtered baseline $\overrightarrow{B}_t$:

$$\overrightarrow{P}\_{t+k} = \overrightarrow{B}\_t \overrightarrow{T}^k$$

## 2.3 Long-Horizon Asymptotic Dynamics: Information Decay and Convergence to the Stationary Distribution

### 2.3.1 Entropy Diffusion and Information Loss
In any real-world physical system, state transitions are stochastic rather than deterministic. Each transition matrix multiplication mixes probability mass across states, acting as a dissipative operator that injects uncertainty (entropy) into the forecast.

When new sensor observations are available (filtering), each observation injects information (reduces entropy), pulling the belief distribution toward certainty. However, in pure prediction, no new evidence arrives. With each additional forecast step $k$:
1. The influence of the initial evidence $\overrightarrow{e}_{1:t}$ progressively attenuates.
2. The predictive distribution diffuses across the state space.
3. The belief state steadily approaches the long-term equilibrium of the underlying Markov process.

### 2.3.2 Convergence to the Stationary Distribution ($\overrightarrow{\pi}_\infty$)
A discrete-time Markov chain with transition matrix $\overrightarrow{T}$ possesses a **stationary distribution** $\overrightarrow{\pi}_\infty$ satisfying:

$$\overrightarrow{\pi}_\infty = \overrightarrow{\pi}_\infty \overrightarrow{T} \quad \text{subject to } \sum\limits_{i} \pi_i = 1$$

Under the Perron-Frobenius theorem for regular Markov chains (chains that are irreducible and aperiodic):

$$\lim\limits_{k \to \infty} \overrightarrow{T}^k = \begin{bmatrix} 
                                                    \overrightarrow{\pi}_\infty \\
                                                    \overrightarrow{\pi}_\infty \\
                                                    \vdots \\
                                                    \overrightarrow{\pi}_\infty
                                                    \end{bmatrix}$$

Every row of the limiting transition matrix becomes identical to the stationary distribution vector $\overrightarrow{\pi}_\infty$.

Therefore, regardless of how strong or definitive the historical evidence $\overrightarrow{e}_{1:t}$ was at time $t$:

$$\lim\limits_{k \to \infty} P(\overrightarrow{X}_{t+k} \mid \overrightarrow{e}_{1:t}) = \lim\limits_{k \to \infty} \left( \overrightarrow{B}_t \overrightarrow{T}^k \right) = \overrightarrow{B}_t \begin{bmatrix} 
                                                                         \overrightarrow{\pi}_\infty \\
                                                                         \vdots \\ 
                                                                         \overrightarrow{\pi}_\infty 
                                                                         \end{bmatrix} = \left( \sum\limits_{i} B_{t,i} \right) \overrightarrow{\pi}_\infty = \overrightarrow{\pi}_\infty$$

**Takeaway**: In the distant future ($k \to \infty$), historical observations carry zero predictive power. The best possible prediction reverts entirely to the unconditioned climatological prior of the environment.

## 2.4 End-to-End Numerical Walkthrough: The Rain-Umbrella Model

### 2.4.1 Baseline Belief State at Day 2 (from Module 3a)
We adopt the running Umbrella Security Guard problem parameterized in Module 3a (Section 1.4):
* **Hidden State**: $R_t \in \{r_t, \neg r_t\}$ (Rain vs. No Rain).
* **Observation**: $U_t \in \{u_t, \neg u_t\}$ (Umbrella observed vs. No Umbrella).
* **Stationary Transition Model**:

$$\overrightarrow{T} = \begin{bmatrix} 
                         P(r\_{t+1} \mid r_t) & P(\neg r\_{t+1} \mid r_t) \\
                         P(r\_{t+1} \mid \neg r_t) & P(\neg r\_{t+1} \mid \neg r_t) 
                         \end{bmatrix} = \begin{bmatrix} 
                                         0.70 & 0.30 \\
                                         0.30 & 0.70
                                         \end{bmatrix}$$

* **Stationary Sensor Model**:
  $$P(u_t \mid r_t) = 0.90, \quad P(u_t \mid \neg r_t) = 0.20$$

From Module 3a (Section 3.3.2), after observing umbrellas on both Day 1 and Day 2 ($U_1 = u_1, U_2 = u_2$), the filtered belief state at $t = 2$ was computed as:

$$\overrightarrow{B}_2 = P(R_2 \mid u_1, u_2) = \langle P(r_2 \mid u_1, u_2), P(\neg r_2 \mid u_1, u_2) \rangle \approx \langle 0.8834, 0.1166 \rangle$$

(*Note:* In the lecture video, the instructor rounds this baseline to $\langle 0.883, 0.117 \rangle$. We present the exact calculations following the lecture's rounding).

Now, assume the security guard is asked: *What is the probability of rain on Day 3 and Day 4, given only the observations from Days 1 and 2?* No umbrella observations are recorded for Day 3 or Day 4.

### 2.4.2 Day 3 Prediction Calculation ($P(R_3 \mid u_1, u_2) $)
To predict weather on Day 3 ($t+1 = 3$) from evidence through Day 2 ($t = 2$), we apply the prediction recursion:

$$P(R_3 \mid u_1, u_2) = \sum\limits_{r_2 \in \{r_2, \neg r_2\}} P(R_3 \mid r_2) P(r_2 \mid u_1, u_2)$$

We compute each state assignment individually using the multi-line derivation format:

#### 1. Probability of Rain on Day 3 ($r_3$)
$$\begin{alignat*}{4}
&& P(r_3 \mid u_1, u_2) &= \sum\limits_{r_2 \in \{r_2, \neg r_2\}} P(r_3 \mid r_2) P(r_2 \mid u_1, u_2) && \text{Law of Total Probability over Day 2 states} \\
&& &= P(r_3 \mid r_2) P(r_2 \mid u_1, u_2) + P(r_3 \mid \neg r_2) P(\neg r_2 \mid u_1, u_2) && \text{Expand binary state summation} \\
&& &= (0.70)(0.883) + (0.30)(0.117) && \text{Substitute transition parameters and Day 2 baseline} \\
&& &= 0.6181 + 0.0351 && \text{Evaluate individual product terms} \\
&& &= 0.6532 && \text{Sum marginal probability} \\
\end{alignat*}$$

#### 2. Probability of No Rain on Day 3 ($\neg r_3$)
$$\begin{alignat*}{4}
&& P(\neg r_3 \mid u_1, u_2) &= \sum\limits_{r_2 \in \{r_2, \neg r_2\}} P(\neg r_3 \mid r_2) P(r_2 \mid u_1, u_2) && \text{Law of Total Probability over Day 2 states} \\
&& &= P(\neg r_3 \mid r_2) P(r_2 \mid u_1, u_2) + P(\neg r_3 \mid \neg r_2) P(\neg r_2 \mid u_1, u_2) && \text{Expand binary state summation} \\
&& &= (0.30)(0.883) + (0.70)(0.117) && \text{Substitute transition parameters and Day 2 baseline} \\
&& &= 0.2649 + 0.0819 && \text{Evaluate individual product terms} \\
&& &= 0.3468 && \text{Sum marginal probability} \\
\end{alignat*}$$

#### Verification and Vector Result
Notice that:
$$0.6532 + 0.3468 = 1.0000$$
Unlike filtering, which produces unnormalized joint likelihoods requiring a normalization constant $\alpha$, the prediction step operates via true conditional probability expansions; the resulting vector is already normalized.

The predictive belief state for Day 3 is:
$$\overrightarrow{P}_3 = P(R_3 \mid u_1, u_2) = \langle 0.6532, 0.3468 \rangle$$

As highlighted in the lecture, the calculation stops here. If an umbrella observation $u_3$ had been recorded, the agent would multiply by the sensor model and normalize. In pure prediction, no sensor update takes place.

### 2.4.3 Day 4 Prediction Calculation ($P(R_4 \mid u_1, u_2) $) and Entropy Diffusion
To forecast Day 4 ($t+2 = 4$) given evidence up to Day 2, we project the Day 3 prediction forward through the transition model:

$$P(R_4 \mid u_1, u_2) = \sum\limits_{r_3 \in \{r_3, \neg r_3\}} P(R_4 \mid r_3) P(r_3 \mid u_1, u_2)$$

#### 1. Probability of Rain on Day 4 ($r_4$)
$$\begin{alignat*}{4}
&& P(r_4 \mid u_1, u_2) &= \sum\limits_{r_3 \in \{r_3, \neg r_3\}} P(r_4 \mid r_3) P(r_3 \mid u_1, u_2) && \text{Law of Total Probability over Day 3 predicted states} \\
&& &= P(r_4 \mid r_3) P(r_3 \mid u_1, u_2) + P(r_4 \mid \neg r_3) P(\neg r_3 \mid u_1, u_2) && \text{Expand binary state summation} \\
&& &= (0.70)(0.6532) + (0.30)(0.3468) && \text{Substitute transition parameters and Day 3 prediction} \\
&& &= 0.45724 + 0.10404 && \text{Evaluate product terms} \\
&& &= 0.56128 \approx 0.5613 && \text{Sum marginal probability} \\
\end{alignat*}$$

#### 2. Probability of No Rain on Day 4 ($\neg r_4$)
$$\begin{alignat*}{4}
&& P(\neg r_4 \mid u_1, u_2) &= \sum\limits_{r_3 \in \{r_3, \neg r_3\}} P(\neg r_4 \mid r_3) P(r_3 \mid u_1, u_2) && \text{Law of Total Probability over Day 3 predicted states} \\
&& &= P(\neg r_4 \mid r_3) P(r_3 \mid u_1, u_2) + P(\neg r_4 \mid \neg r_3) P(\neg r_3 \mid u_1, u_2) && \text{Expand binary state summation} \\
&& &= (0.30)(0.6532) + (0.70)(0.3468) && \text{Substitute transition parameters and Day 3 prediction} \\
&& &= 0.19596 + 0.24276 && \text{Evaluate product terms} \\
&& &= 0.43872 \approx 0.4387 && \text{Sum marginal probability} \\
\end{alignat*}$$

The predictive belief state for Day 4 is:
$$\overrightarrow{P}_4 = P(R_4 \mid u_1, u_2) \approx \langle 0.5613, 0.4387 \rangle$$

### 2.4.4 Numerical Analysis of Asymptotic Decay
Tracking the progression of belief over time reveals the decay of historical evidence:

| Time Slice | Step Type | $P(\text{Rain})$ | $P(\text{No Rain})$ | Evidentiary Status / Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **Day 2** | Filtered Baseline | $0.8834$ | $0.1166$ | Strongly informed by $U_1 = \text{True}, U_2 = \text{True}$ |
| **Day 3** | 1-Step Prediction | $0.6532$ | $0.3468$ | Project 1 day forward with no new evidence; confidence drops by $\approx 23\%$ |
| **Day 4** | 2-Step Prediction | $0.5613$ | $0.4387$ | Project 2 days forward; confidence drops further toward $0.50$ |
| **Day 5** | 3-Step Prediction | $0.5245$ | $0.4755$ | $(0.70)(0.5613) + (0.30)(0.4387) = 0.5245$ |
| **Day $\infty$** | Equilibrium Limit | $0.5000$ | $0.5000$ | Stationary distribution $\overrightarrow{\pi}_\infty$; evidence $u_1, u_2$ is completely dissipated |

Because the transition matrix 

$$\overrightarrow{T} = \begin{bmatrix} 0.70 & 0.30 \\
                                      0.30 & 0.70 
                      \end{bmatrix}$$

is symmetric, the stationary distribution solves $\overrightarrow{\pi}\_\infty \overrightarrow{T} = \overrightarrow{\pi}\_\infty$, yielding $\overrightarrow{\pi}_\infty = \langle 0.50, 0.50 \rangle$. 

As demonstrated mathematically and numerically:

$$\lim\limits_{k \to \infty} P(R_{2+k} \mid u_1, u_2) = \langle 0.50, 0.50 \rangle$$

Each passing day without observations subjects the state estimate to the stochastic fluctuations of the transition model, dissipating information until the forecast provides no more certainty than an ungrounded flip of a fair coin.
