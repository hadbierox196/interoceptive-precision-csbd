# Model Specification

Full mathematical specification of the hierarchical Active Inference
model of interoceptive precision collapse.

---

## 1. Overview

The model is a discrete-time, discrete-state Active Inference agent
operating over two hierarchical levels. The key free parameter is the
interoceptive precision **ω**, which controls how strongly the agent
weights sensory evidence (physiological observations) relative to its
prior expectations.

---

## 2. Hidden State Space

### Level 1

Six hidden states encoding arousal level × cue context:

| Index | Arousal    | Cue context  |
|-------|-----------|--------------|
| 0     | Low        | Absent       |
| 1     | Moderate   | Absent       |
| 2     | Compulsive | Absent       |
| 3     | Low        | Present      |
| 4     | Moderate   | Present      |
| 5     | Compulsive | Present      |

State 5 is the **absorbing attractor**: once entered, self-transition
probability is high, formalising the subjective irresistibility of
compulsive urges.

### Level 2

Two hidden states encoding interoceptive reliability:

| Index | Meaning        |
|-------|---------------|
| 0     | Calibrated    |
| 1     | Miscalibrated |

---

## 3. Observation Space

Three physiological modalities, each discretised into 3 bins:

| Modality | Bins                        | Unit |
|----------|-----------------------------|------|
| HRV RMSSD | High / Medium / Low        | ms   |
| EDA tonic | Low / Medium / High        | μS   |
| Pupil     | Small / Medium / Large     | mm   |

Total joint observations: 3 × 3 × 3 = **27** using a factorised
likelihood.

---

## 4. Generative Model Matrices

### A — Likelihood matrix

$$P(o_t \mid s_t^{(1)}, \omega) = \text{softmax}\!\left(\omega \cdot \mathbf{A}_{o,\, s_t^{(1)}}\right)$$

**ω** ∈ [0, 1] scales the informativeness of the mapping:

- **ω = 1**: each hidden state produces a distinctive, informative observation
- **ω = 0**: all states produce a uniform distribution over observations
  *(precision collapse — observations carry no information)*

Implemented as a convex mixture:

$$\mathbf{A}(\omega) = \omega \cdot \mathbf{A}_{\text{sharp}} + (1 - \omega) \cdot \mathbf{A}_{\text{uniform}}$$

### B — Transition matrix

$$P(s_{t+1}^{(1)} \mid s_t^{(1)},\, u_t) = \mathbf{B}^{u_t}_{s_{t+1},\, s_t}$$

Two actions: **resist** (u=0) and **engage** (u=1).

Compulsive drive state self-transition:

$$B_{2,2}^{u} = B_{5,5}^{u} = p_{\text{absorb}} \approx 0.85$$

### C — Prior preferences

$$\mathbf{C}_o \propto \text{CSBI}_i \cdot w_{\text{arousal}} \cdot I(o\text{ is high-arousal})$$

Compulsivity score scales preference for high-arousal observations,
capturing the motivational salience of arousal cues in CSBD.

---

## 5. Variational Free Energy

The agent minimises variational free energy F at each timestep:

$$\mathcal{F} = \underbrace{D_{\text{KL}}\!\left[Q(s) \;\|\; P(s)\right]}_{\text{complexity}} - \underbrace{\mathbb{E}_{Q(s)}\!\left[\ln P(o \mid s)\right]}_{\text{accuracy}}$$

Belief updating (perceptual inference):

$$Q(s_t^{(1)}) \propto \text{softmax}\!\left(\omega \cdot \ln \mathbf{A}^\top o_t + \ln \mathbf{B}^{u_t} Q(s_{t-1}^{(1)})\right)$$

Policy selection (active inference):

$$P(\pi) \propto \exp\!\left(-\gamma \cdot G(\pi)\right)$$

where G(π) is the expected free energy:

$$G(\pi) = -\mathbb{E}_{Q(o,s|\pi)}\!\left[\ln P(o)\right] + D_{\text{KL}}\!\left[Q(s|\pi) \;\|\; P(s)\right]$$

---

## 6. Hierarchical Coupling

### Level 2 dynamics

Level 2 updates every *l2_timescale* steps (default 5), slower than Level 1,
consistent with the temporal hierarchy of cortical processing
(Kiebel et al., 2008).

Update uses evidence from Level 1 free energy:

- High F(t) → evidence for miscalibration
- Low F(t) → evidence for calibration

$$Q(s_t^{(2)}) \propto P\!\left(F_t \mid s^{(2)}\right) \cdot \mathbf{B}^{(2)} Q(s_{t-1}^{(2)})$$

### Precision modulation

Level 2 posterior modulates Level 1 precision via multiplicative gain:

$$\omega_t = \omega_0 \cdot \left[Q\!\left(s_t^{(2)} = \text{calibrated}\right) - Q\!\left(s_t^{(2)} = \text{miscalibrated}\right)\right] + \varepsilon$$

where ε = 10⁻⁶ prevents exact zero.

**Interpretation:**

| Level 2 state         | ω_t      | Effect                           |
|-----------------------|----------|----------------------------------|
| Fully calibrated      | ≈ ω₀     | Full interoceptive precision     |
| Uncertain (50/50)     | ≈ ε      | Near-zero precision              |
| Fully miscalibrated   | ≈ ε      | Precision collapse               |

---

## 7. Model Inversion

Parameter recovery via variational Laplace:

$$\hat{\omega}_i = \arg\min_{\omega \in [0.01,\, 1.0]} \sum_{t=1}^{T} \mathcal{F}\!\left(o_{1:t}^{(i)},\, \omega\right)$$

Algorithm: **L-BFGS-B** with 5 random restarts.
Convergence criterion: gradient norm < 10⁻⁶.
Identifiability criterion: r² > 0.80, RMSE < 0.10 on synthetic recovery.

---

## 8. Intervention Model

Three perturbation types at timing point *t*:

| Intervention            | Model perturbation              | Clinical analogue         |
|-------------------------|---------------------------------|--------------------------|
| Peripheral dampening    | Increase ω₀ by dampening factor | Beta-blockers, biofeedback |
| Top-down recalibration  | Reset L2 beliefs toward [0.85, 0.15] | tDCS over right insula  |
| Prior flattening        | Scale C matrix by (1 - flatten_factor) | SSRIs, CBT            |

Outcome: proportion of agents avoiding compulsive drive state entry
by trial end.

---

## 9. Bayesian Model Selection

Three candidate architectures:

| Model          | Description                               |
|----------------|-------------------------------------------|
| Flat           | Single level, fixed ω = 0.5              |
| Single-level   | L2 timescale = 1 (updates every step)    |
| Hierarchical   | L2 timescale = 5 (updates slowly)        |

Log model evidence per agent: negative free energy at convergence.

Group-level BMS via random-effects approach (Stephan et al., 2009):
protected exceedance probability with Dirichlet posterior over model
frequencies.

Strong evidence threshold: PXP > 0.95.

---

## 10. Parameter Table

| Symbol         | Description                          | Value          | Unit         |
|----------------|--------------------------------------|----------------|--------------|
| ω              | Interoceptive precision              | fitted [0.01, 1.0] | —        |
| ω₀             | Baseline precision                   | fitted         | —            |
| ε              | Precision floor                      | 10⁻⁶           | —            |
| N_s1           | Level 1 hidden states                | 6              | —            |
| N_s2           | Level 2 hidden states                | 2              | —            |
| N_obs          | Observation bins                     | 27             | —            |
| p_absorb       | Compulsive drive self-transition     | 0.85           | —            |
| γ              | Policy precision                     | 16.0           | —            |
| l2_timescale   | Level 2 update interval              | 5              | steps        |
| T              | Trials per agent (synthetic)         | 100            | trials       |
| N_restarts     | Inversion restarts                   | 5              | —            |
