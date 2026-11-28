---
title: "Learning to Stabilise: Deep Reinforcement Learning, Endogenous Banks, and the Limits of Conventional Monetary Policy Rules"
author: "Matteo Melis"
date: "May 2026"
abstract: |
  We build an open-source causal macro-finance simulator in which a central bank
  learns monetary policy via Soft Actor-Critic (SAC) reinforcement learning inside
  a stylized reduced-form model of nine macro-financial variables. Relative to a
  Taylor rule, the learned policy reduces inflation RMSE by 11% and output-gap RMSE
  by 18%, and in a paired counterfactual experiment it lowers post-crisis credit
  spreads by 24 basis points. When banks are made endogenous —
  setting leverage and loan standards adaptively — the learned central bank shifts
  from pure inflation targeting toward financial cycle dampening, compressing bank
  leverage volatility by 62% at the cost of mean reward. The econometric punchline:
  fitting a standard OLS Taylor rule to RL-generated data yields an estimated
  inflation coefficient of 0.28 (true benchmark: 1.5), wrong-sign financial
  stability responses, and highest R² precisely when the misspecification is
  worst. Within this simulator we conclude that (i) the learned policy outperforms
  a grid-constrained Taylor rule, especially in crisis recovery; (ii) endogenous
  banks change the learned policy qualitatively; and (iii) a linear Taylor-rule
  regression misreads what a learning policy is doing. All results come from a
  single training seed per policy.
keywords: "reinforcement learning, monetary policy, macro-finance simulation, causal inference, Taylor rule, misspecification"
---

# 1. Introduction

Modern central banks face a sequential decision problem under uncertainty: set
the policy rate each period, observe outcomes, and update. The canonical solution
— the Taylor rule — is a simple linear feedback rule calibrated to historical
data. It is transparent, communicable, and reasonably effective in normal times.
But it is also backward-looking, linear, and agnostic about the financial system.

This paper asks three questions. First, can a central bank that *learns* via deep
reinforcement learning do better than a Taylor rule? Second, does the
answer change when commercial banks are themselves adaptive — endogenously setting
leverage and loan standards? Third, and most importantly: if the true data-generating
process (DGP) is a learning RL central bank, what do conventional econometric tools
recover?

We answer all three questions using a purpose-built open-source simulator,
**econlab**, which embeds RL agents inside a stylized reduced-form macro-finance model.
The simulator allows clean causal counterfactuals — replaying histories from a
fixed intervention point with a different policy but identical shock sequences —
and produces panel data on which we estimate standard econometric models.

Our main findings are:

1. **RL beats Taylor Rule.** SAC reduces inflation RMSE by 11% and output-gap
   RMSE by 18% across 50 Monte Carlo episodes with stochastic financial shocks.
   Post-crisis, the RL policy cuts rates about 100bps more, lowering credit
   spreads by 24bps and defaults by 0.05pp in the paired counterfactual.

2. **Endogenous banks change optimal policy qualitatively.** When banks adapt
   their leverage to macro conditions, the RL central bank learns to suppress
   leverage *volatility* (std leverage 0.211 vs 0.554 under single-agent) at
   the cost of average reward. It learns a macro-prudential stabilisation
   strategy that a standard Taylor rule does not produce.

3. **Standard econometrics is structurally blind to learned policy.**
   OLS estimation of a Taylor rule on RL-generated data recovers an inflation
   coefficient of 0.28 (bias −1.22, true benchmark 1.5). The financial stability
   response has wrong sign. R² is *highest* in the regime with the worst bias.
   An econometrician would conclude the central bank is nearly passive with
   respect to inflation, when it is in fact following a non-linear learned policy.

The paper is organised as follows. Section 2 describes the macro-finance model.
Section 3 presents the RL policy design. Section 4 reports the policy comparison
and causal counterfactual results. Section 5 presents the two-agent results.
Section 6 presents the misspecification study. Section 7 states the limitations
and Section 8 concludes.

---

# 2. Model

## 2.1 Overview

The model is a discrete-time, reduced-form macro-finance model: households and
firms are not modelled individually, and each variable follows a linear law of
motion with hand-set coefficients, clipped to fixed bounds. The central bank is
the only decision-maker (plus the bank agent in Section 2.3). The state at period
*t* is:

$$s_t = (\pi_t,\ y_t,\ u_t,\ \Delta k_t,\ \sigma_t,\ \ell_t,\ d_t,\ q_t,\ r_t)$$

where $\pi_t$ is inflation, $y_t$ the output gap, $u_t$ unemployment,
$\Delta k_t$ credit growth, $\sigma_t$ the credit spread, $\ell_t$ bank
leverage, $d_t$ the aggregate default rate, $q_t$ the asset price gap, and
$r_t$ the policy rate.

## 2.2 Transition dynamics

Each period, the model evolves as:

$$s_{t+1} = f(s_t,\ r_t,\ \text{bank}(s_t),\ \varepsilon_t)$$

where $f(\cdot)$ is implemented in `MacroModel.step()`. The macro block
captures IS-LM-style interest rate transmission (higher rates compress output
and inflation), a Phillips-curve term (a positive output gap raises inflation),
and a financial block (credit spreads, leverage, and defaults respond to both
macro conditions and the policy rate). Independent Gaussian shocks with hand-set
standard deviations (`ModelParameters`, 0.002 to 0.010) are added to eight of
the nine variables each period; the policy rate is the action.

In the **stochastic shock** mode, structured shocks are also drawn each period:
a financial crisis with probability 1.5%, a credit crunch (1.0%), stagflation
(0.8%), and demand and productivity shocks (2.0% each). A financial crisis adds
4 to 10pp to credit spreads and defaults, 2 to 6x to leverage, and −1 to −3pp
to output, drawn uniformly. The counterfactual experiment in Section 4.2 instead
injects one deterministic crisis of +6pp spreads, +6pp defaults, +4x leverage
and −2pp output.

## 2.3 Endogenous bank (two-agent extension)

In the two-agent extension, bank leverage is no longer driven solely by the
macro model's reduced-form equations. Instead, a `HeuristicBankAgent` sets
target leverage each period as:

$$\ell^*_t = \bar\ell - \alpha \sigma_t - \beta d_t + \gamma q_t$$

with partial adjustment $\ell_{t+1} = \rho \ell_t + (1-\rho)\ell^*_t$.
Loan standards tighten by $\tau_t = \kappa \max(\ell_t - \bar\ell^{\max}, 0)
+ \mu \max(d_t - \bar d, 0)$, clipped to $[0, 1]$, which scales down credit
growth by $(1 - 0.3\tau_t)$ and adds $0.01\tau_t$ to spreads and defaults.
This creates endogenous financial cycles: asset price booms → leverage expansion
→ credit tightening → spread widening → output contraction, a pattern consistent
with the financial accelerator literature (Bernanke, Gertler, Gilchrist, 1999).

---

# 3. Reinforcement Learning Policy Design

## 3.1 MDP formulation

The central bank's problem is cast as a Markov Decision Process. The state
$s_t \in \mathbb{R}^9$ (or $\mathbb{R}^{10}$ in the two-agent case, adding
the loan tightening signal $\tau_t$) is observed each period. The action is the
target policy rate $r_t \in [r_{\min}, r_{\max}]$, treated as a continuous
variable. The per-period reward is:

$$R_t = -\frac{1}{\lambda}\Big[w_\pi(\pi_t - \pi^*)^2 + w_y y_t^2
       + w_f \big(\max(\sigma_t - \bar\sigma, 0)^2
       + \max(d_t - \bar d, 0)^2\big)
       + w_r (r_t - r_{t-1})^2\Big]$$

with $w_\pi = 2.0$, $w_y = 1.0$, $w_f = 0.1$, $w_r = 0.2$,
$\lambda = 0.002$, with $\bar\sigma = 0.03$ and $\bar d = 0.04$, and the
reward clipped to $[-20, 0]$. This is a quadratic central-bank loss augmented
with a financial stability term and a rate-smoothing penalty. In the two-agent
environment the loss has one extra term, $0.15\,\tau_t^2$, penalising credit
crunches.

## 3.2 Algorithm and training

We use Soft Actor-Critic (SAC; Haarnoja et al., 2018) with automatic entropy
tuning. SAC is chosen for three reasons: (i) it is off-policy, enabling
sample-efficient replay; (ii) it maximises an entropy-regularised objective, inducing
exploration that is particularly valuable in crisis-prone environments; and (iii)
its continuous action space is the natural representation of a policy rate.

Training proceeds in two stages via curriculum learning. **Stage 1** (200k
timesteps): the environment has no structured crisis shocks (`shock_mode=none`),
allowing the agent to first learn the basic inflation/output stabilisation
problem. **Stage 2** (200k timesteps): the agent fine-tunes with stochastic
crisis shocks enabled, initialised from the best Stage 1 checkpoint. Stage 1
reaches a best evaluation reward of −2.97 (30 evaluation episodes); Stage 2
reaches −12.40 with stochastic crises included. The repository has no
like-for-like run without the curriculum, so we make no claim about how much
the curriculum speeds up learning. The two-agent policy is trained from scratch
for 300k timesteps with the same hyperparameters.

Network architecture: MLP [256, 256, 128] for both actor and critic.
Replay buffer: 300,000 transitions. Batch size: 256. Learning rate: $3 \times 10^{-4}$.

---

# 4. Policy Comparison and Causal Counterfactuals

## 4.1 Monte Carlo comparison

Table 1 reports summary statistics across 50 Monte Carlo episodes (seeds 0 to 49,
horizon=120, stochastic shocks) for three policies: a Taylor rule, the SAC
single-agent policy, and a random policy (lower bound). The Taylor rule and the
random policy act on the environment's discrete grid of ten rates (−1% to 10%),
so the Taylor rate is snapped to the nearest grid point; SAC sets the rate
continuously. This handicaps the Taylor rule. Source:
`results/figures/policy_comparison.csv`.

**Table 1 — Policy Comparison (50 episodes, stochastic shocks)**

| Policy | Mean reward | Std reward | p5 reward | Inflation RMSE | Output gap RMSE | Crisis frac |
|---|---|---|---|---|---|---|
| Taylor Rule | −20.85 | 10.94 | −37.33 | 0.00572 | 0.01444 | 0.66 |
| SAC (single-agent) | **−15.20** | **9.85** | **−30.73** | **0.00507** | **0.01187** | **0.64** |
| Random | −132.46 | 35.16 | −193.36 | 0.01850 | 0.03134 | 0.66 |

SAC improves on Taylor Rule by 27% in mean reward, reduces inflation RMSE by
11%, output-gap RMSE by 18%, and reduces tail risk (p5 reward −30.7 vs −37.3).

![Inflation, Monte Carlo bands](../figures/mc_inflation_bands.png)

![Output gap, Monte Carlo bands](../figures/mc_output_gap_bands.png)

![Total reward distribution](../figures/reward_distribution.png)

## 4.2 Causal counterfactual: financial crisis experiment

We run 200 counterfactual experiments. Each experiment: (i) a financial stress
shock is injected at period $T_c = 30$; (ii) the policy follows the Taylor
rule through period $T_I = 40$; (iii) at $T_I$ the policy switches to SAC.
Both the baseline (Taylor throughout) and the alternative (Taylor to SAC)
use the *identical shock sequence* — the same RNG seed — so within the model
the divergence of outcomes post-$T_I$ is attributable to the policy switch.
In this experiment the Taylor rule is not snapped to the grid. ATT is the mean
over runs of the post-intervention average difference (periods 40 to 120).
Source: `results/figures/counterfactual/att_table.csv`.

**Table 2 — Average Treatment Effect of Switching to SAC at T=40**
**following a financial crisis at T=30 (n=200 counterfactual pairs)**

| Variable | ATT | Std err | t-stat | p-value |
|---|---|---|---|---|
| Inflation | +0.00454 | 0.000015 | 295.3 | 0.000 |
| Output gap | **+0.00620** | 0.000021 | 295.4 | 0.000 |
| Credit spread | **−0.00243** | 0.000008 | −295.4 | 0.000 |
| Default rate | **−0.000456** | 0.000002 | −294.9 | 0.000 |
| Policy rate | **−0.01022** | 0.000035 | −294.1 | 0.000 |
| Bank leverage | +0.0569 | 0.000693 | 81.9 | 0.000 |

The SAC policy keeps rates about 100bps lower than Taylor after the crisis.
This lowers credit spreads by 24bps and defaults by 0.05pp, and raises the
output gap by 0.62pp. Inflation rises by 0.45pp: the policy accepts
above-target inflation in exchange for higher output. Because the paired runs
share every shock, the paired differences are nearly deterministic; the very
large t-statistics reflect this design and add little beyond the sign and size
of the effects.

![Counterfactual paths](../figures/counterfactual/counterfactual_paths.png)

---

# 5. Two-Agent Results: Endogenous Banks

## 5.1 Three-way comparison

When commercial banks are made endogenous — setting leverage and loan standards
adaptively via `HeuristicBankAgent` — the CB must learn a qualitatively different
policy. Table 3 reports the three-way comparison (50 episodes, stochastic
shocks; source: `results/figures/twoagent/threeway_comparison.csv`). Each SAC
policy is evaluated in the environment it was trained in.

**Table 3 — Three-Way Policy Comparison: Taylor, SAC Single-Agent, SAC Two-Agent**

| Policy | Mean reward | Std reward | p5 reward | Output gap RMSE | Mean leverage | Std leverage | Mean spread |
|---|---|---|---|---|---|---|---|
| Taylor Rule | −20.85 | 10.94 | −37.33 | 0.01444 | 9.330 | 0.555 | 0.04071 |
| SAC (single-agent) | **−15.20** | 9.85 | **−30.73** | 0.01187 | 9.378 | 0.554 | 0.03855 |
| SAC (two-agent) | −19.59 | 14.76 | −37.51 | **0.01177** | 9.492 | **0.211** | **0.03804** |

The two-agent CB achieves a slightly lower output-gap RMSE than the
single-agent CB (0.01177 vs 0.01187) and the lowest credit spreads, but with
more variable rewards (std reward 14.76 vs 9.85). Bank leverage volatility
falls sharply: std leverage 0.211 vs 0.554. The CB learned to suppress leverage
cycles at the cost of mean reward. The Taylor rule was not evaluated in the
two-agent environment (its row uses the single-agent environment), so this
comparison cannot separate the policy's contribution from the smoothing built
into the bank's partial-adjustment rule.

![Leverage dynamics](../figures/twoagent/leverage_dynamics.png)

![Policy rate paths](../figures/twoagent/policy_rate_paths.png)

## 5.2 Interpretation

The single-agent CB optimises the classic inflation/output trade-off with a
financial stress penalty. The two-agent CB faces a harder problem: it must
also condition on the bank's endogenous response to policy. The learned
strategy is to lean against the bank's procyclical leverage, accepting worse
average outcomes but preventing the leverage amplification that generates
tail crises. This is consistent with the Tinbergen principle: a second
objective (financial stability) requires a second instrument, but since the
CB has only one instrument (the rate), it optimally trades off mean performance
for cycle dampening.

---

# 6. The Econometrician's Misspecification Problem

## 6.1 Setup

We simulate 200 episodes (horizon=120) under each of three DGPs: Taylor Rule,
SAC single-agent, and SAC two-agent. On each pooled panel (24,200 observations),
we fit an augmented Taylor rule by OLS:

$$\hat r_t = \hat\alpha + \hat\beta_\pi (\pi_t - \pi^*) + \hat\beta_y y_t
           + \hat\beta_\sigma \sigma_t + \hat\beta_\ell \ell_t + \varepsilon_t$$

The benchmark values are $\beta_\pi = 1.5$, $\beta_y = 0.5$ (the coefficients
of our Taylor rule, as in Taylor 1993), $\beta_\sigma = 0$ and $\beta_\ell = 0$
(the Taylor rule ignores financial variables by construction). For the SAC
regimes these are the values a Taylor-rule reading would expect, not the SAC
policy's own coefficients, which do not exist in linear form; "bias" is
measured against them. As in Section 4.1, the Taylor DGP uses the grid-snapped
rule. Source: `results/figures/misspecification/misspecification_table.csv`.

## 6.2 Results

**Table 4 — OLS Taylor Rule Estimation: Estimated vs True Coefficients by DGP**

| DGP | $\hat\beta_\pi$ (true: 1.5) | bias | $\hat\beta_y$ (true: 0.5) | bias | $\hat\beta_\sigma$ (true: 0) | $\hat\beta_\ell$ (true: 0) | R² |
|---|---|---|---|---|---|---|---|
| Taylor Rule | 1.169 | −0.331 | 0.225 | −0.275 | −0.049 | 0.003 | 0.561 |
| SAC (single) | **0.279** | **−1.221** | 0.247 | −0.253 | **−0.097** | 0.004 | 0.521 |
| SAC (two-agent) | **0.223** | **−1.277** | 0.169 | −0.331 | **+0.028** | **0.010** | **0.604** |

Three findings stand out:

**Finding 1 — Inflation coefficient collapses.** Under Taylor Rule DGP, the
estimated inflation coefficient is 1.17 (bias −0.33), already below the rule's
1.5 even though the rule is known; in this simulation the realised rate is the
rule snapped to a 1pp grid and bounded to $[-1\%, 10\%]$, not the linear rule
itself. Under SAC DGP, it collapses to 0.28 (bias −1.22). An
econometrician observing this data would conclude the central bank is nearly
passive with respect to inflation. The SAC policy is a non-linear function of
all nine state variables, which a linear regression on two gaps cannot represent.

**Finding 2 — Financial stability response has wrong sign.** Under Taylor DGP,
$\hat\beta_\sigma = -0.049$: the CB appears slightly pro-cyclical (cuts rates
when spreads widen). Under SAC single-agent, this worsens to −0.097. Under
two-agent SAC, the sign *flips* to +0.028: the CB appears to *raise* rates when
spreads widen. One reading is that the two-agent CB leans against the bank
leverage cycle, which the OLS translates into a positive spread coefficient.

**Finding 3 — R² is highest when misspecification is worst.** The two-agent
SAC DGP yields R²=0.604, the highest of the three. One possible reason is that the
endogenous bank-CB interaction makes the state variables move together, so the
linear model fits well without recovering the policy. This is the most
important practical point: a practitioner using model fit as a guide to specification quality
would be misled.

![Misspecification coefficients](../figures/misspecification/misspecification_coefficients.png)

## 6.3 Implications

These are results from one simulator with one trained policy per regime, so
they suggest hypotheses rather than establish facts about real central banks.
With that caveat, they bear on empirical monetary economics.
(i) Studies using Taylor rule OLS on post-2008 data — where major central banks
were arguably learning non-standard responses — may substantially underestimate
inflation coefficients, misattributing active crisis management to passivity.
(ii) The apparent responsiveness to financial variables in augmented Taylor rules
(e.g., Clarida et al., 2000; Bernanke and Gertler, 1999) may reflect
misspecification of a learned non-linear policy rather than deliberate
financial stability targeting.
(iii) Model selection criteria that favour OLS R² are unreliable when the true
DGP involves learning agents.

---

# 7. Limitations

- The model is a hand-parameterised linear system with clipping, not an
  estimated or micro-founded model. The results describe this simulator, not
  real economies.
- In the policy comparison, the two-agent comparison and the misspecification
  study, the Taylor rule's rate is snapped to the ten-point grid, while SAC
  chooses the rate continuously. This handicaps the Taylor rule. The
  counterfactual uses the unsnapped rule.
- Each policy comes from one training seed, and the evaluation uses one set of
  50 (or 200) episode seeds.
- The counterfactual pairs share all shocks, so the paired differences are
  nearly deterministic and the reported t-statistics overstate the evidence.
- In the misspecification table, "true value" and "bias" refer to the Taylor
  rule's coefficients, not to the SAC policy.

---

# 8. Conclusion

In this simulator, a deep reinforcement learning central bank outperforms a
grid-constrained Taylor rule on average, in the tail and in crisis recovery,
and it suppresses leverage volatility when banks are endogenous.

The econometric contribution is the more fundamental one. When the true DGP
involves a learning central bank, standard OLS estimation of a Taylor rule
recovers badly biased coefficients (inflation bias −1.22), wrong-sign financial
stability responses, and deceptively high R². The toolkit that empirical
macroeconomists use to evaluate monetary policy was calibrated to a world where
the central bank follows a fixed linear rule. That world is changing.

The code is released as an open-source Python package (`econlab`). Trained
checkpoints and simulated datasets are not included; the repository README
lists the commands that regenerate them, and the tables cited here are in
`results/figures/`.

---

# References

- Bernanke, B. S., Gertler, M., & Gilchrist, S. (1999). The financial accelerator
  in a quantitative business cycle framework. *Handbook of Macroeconomics*, 1, 1341–1393.
- Clarida, R., Galí, J., & Gertler, M. (2000). Monetary policy rules and
  macroeconomic stability: Evidence and some theory. *Quarterly Journal of
  Economics*, 115(1), 147–180.
- Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft actor-critic:
  Off-policy maximum entropy deep reinforcement learning with a stochastic actor.
  *ICML 2018*.
- Taylor, J. B. (1993). Discretion versus policy rules in practice.
  *Carnegie-Rochester Conference Series on Public Policy*, 39, 195–214.
- Tinbergen, J. (1952). *On the Theory of Economic Policy*. North-Holland.

---

*Code available at: <https://github.com/Matteo404404/econlab-causal-macro-rl>*
