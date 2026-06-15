# SHADOW DISSOLUTION AND THE STRUCTURE OF GENERALIZATION TRANSITIONS
## A Comparative Analysis of Neural Network Phase Dynamics and Black Hole Evolution Under the Zwegers Harmonic Completion Framework

**ERI Labs · Jersey City, New Jersey · June 2026**

---

> *"Correlation Traps form and grow in number and scale as test accuracy decreases while train accuracy remains high."*
> — Prakash & Martin, arXiv:2602.02859, February 2026

> *"Every major AI laboratory in the world has now touched this phenomenon. They agree on what happens. None of them agree on why."*
> — ERI Labs, June 2026

---

## Abstract

The present document constitutes a comparative priority record covering the period February through June 2026. During this interval, the machine learning literature produced the empirical discovery of anti-grokking (Prakash & Martin, arXiv:2602.02859), the Capel rapid mixing theorem for Riemannian manifolds (Capel et al., arXiv:2606.13453), and the first evidence of grokking dynamics in large language model pretraining (Li et al., arXiv:2506.21551). Concurrently, five major observational papers from the James Webb Space Telescope documented distinct phases of supermassive black hole evolution at cosmological distances. This document lays the theoretical framework developed at ERI Labs against each of these contributions and identifies, for each claim, which record established priority. The analysis is documentary rather than argumentative. Timestamps are cited throughout.

The unifying thesis of the ERI Labs corpus is as follows: every generalization transition in machine learning—and its structural analog in black hole evolution—is a single event running forward or backward, governed by the acquisition, maintenance, and dissolution of the non-holomorphic shadow that completes a mock theta function into a harmonic Maass form (Zwegers, 2002). The governing timescale in both domains is derived from the Capel mixing formula:

$$T_{\text{event}} \sim \frac{\dim(M)^{4/3}}{\rho_{\text{LSI}}(\text{state})}$$

The scalar order parameter tracking phase across all architectures and datasets is the Fisher rank fraction $r/n$, with empirically calibrated thresholds:

| Phase | $r/n$ range | Mathematical Identity |
|---|---|---|
| Pre-grokking | $r/n < 0.01$ | First mock theta $h(\tau)$ |
| Post-grokking | $r/n = 0.02$–$0.17$ | Harmonic Maass form $\hat{H}(\tau) = h(\tau) + g^*(\tau)$ |
| Anti-grokking | $r/n \to 0$ | Second mock theta $h'(\tau)$ |
| Re-grokking | $r/n \to 0.02$–$0.17$ | Second harmonic Maass form $\hat{H}'(\tau)$ |

---

## 1. Background: The Empirical Record Prior to June 2026

### 1.1 Anti-Grokking

Grokking—the phase transition in which a neural network abruptly shifts from memorization to systematic generalization—was documented by Power et al. (2022) and subsequently elaborated by multiple groups. The phenomenon is characterized by a delayed transition: training accuracy reaches near-unity early; test accuracy remains near chance for an extended plateau before a sharp, discontinuous improvement. The mechanism underlying this transition has been contested.

In February 2026, Prakash & Martin (arXiv:2602.02859) reported a previously undocumented third phase: late-stage generalization collapse following successful grokking. In their experiments, networks maintained grokked performance for extended periods before test accuracy declined sharply—at training step counts of order $10^7$—while training accuracy remained at ceiling. The authors designated this phenomenon *anti-grokking*. Key empirical contributions:

- Three-phase lifecycle documented: memorization → generalization → generalization collapse
- Correlation Traps—outlier eigenvalues outside the Marchenko-Pastur bulk—identified as the sole detectable precursor
- Heavy-Tailed Self-Regularization (HTSR) quality exponent $\alpha \approx 2.0$ during healthy generalization; $\alpha < 2.0$ during dissolution
- Phenomenon absent when weight decay is present; reliably produced in its absence

This constitutes the empirical foundation for all subsequent theoretical work, including that reviewed here.

### 1.2 Loss of Plasticity

Dohare et al. (*Nature*, 2024) established loss of plasticity as a distinct long-timescale training failure, in which networks progressively lose the capacity to update their representations. Lewandowski et al. (arXiv:2509.22335, NeurIPS 2025) identified Hessian spectral collapse as the mechanistic substrate. These findings are not identical to anti-grokking but share structural features: both involve the progressive deterioration of a network's capacity for adaptation, detectable via weight matrix spectral analysis.

### 1.3 Grokking in Large Language Models

Li et al. (arXiv:2506.21551, June 2026) reported the first systematic evidence of grokking dynamics in large language model pretraining. The phenomenon is real, domain-specific, and asynchronous: distinct capabilities grok independently at different training steps, consistent with domain-specific generalization thresholds.

### 1.4 Mathematical Foundations: Capel et al.

Capel et al. (arXiv:2606.13453, June 2026) proved rapid mixing for Gibbs measures on Riemannian manifolds under log-Sobolev inequality conditions. The central result establishes a mixing timescale:

$$T_{\text{mix}} \lesssim \frac{\dim(M)^{4/3}}{\rho_{\text{LSI}}}$$

This constitutes the formal mathematical basis for the $4/3$ exponent that appears throughout the ERI Labs timescale formula.

### 1.5 Astrophysical Context: Five JWST Papers, June 2026

Five observational papers published between June 4 and June 10, 2026 collectively document the full four-phase evolution cycle of supermassive black holes:

| Date | Source | Object | Observation |
|---|---|---|---|
| Jun 4 | Gorsky & Murchikova, *ApJL* | Sgr A* | Active wind cone resolved; half-angle $\arcsin(1/\varphi^2) \approx 22.5°$ |
| Jun 5 | Newman et al., *Science* | MRG-M0138, $z = 1.95$ | First precision mass of dormant black hole at cosmological distance: $6 \times 10^9 M_\odot$ |
| Jun 8 | Leung-Eilers et al., *Nat. Astron.* | J0439+1634, $z = 6.51$ | Earliest confirmed AGN variability; flat, mature accretion disk at 850 Myr post-Big Bang |
| Jun 10 | Kokorev et al., *ApJ* | GLIMPSE-17775, $z = 3.5$ | 40+ spectral lines; 16-line iron forest; hidden-phase black hole |
| Jun 2026 | Gottlieb et al., *arXiv* | Pop. III / PBH | Two-branch bifurcation: explosive (disk) vs. quiet; mass-ratio threshold identified |

These five papers are here treated as components of a single empirical record, cross-interpreted under the Zwegers framework.

---

## 2. Theoretical Framework: The Zwegers Completion Account

### 2.1 The Core Identification

The framework developed at ERI Labs proposes that the three training phases documented by Prakash & Martin are not a sequence but a cycle, governed by the same mathematical event running in forward and reverse: the Zwegers completion of a mock theta function into a harmonic Maass form.

**Pre-grokking state.** The network's Fisher information matrix $F$ is rank-deficient. The proportion of activation space carrying coherent generalization signal ($r/n$) is near zero. The loss landscape geometry is that of a mock theta function $h(\tau)$: bounded, but without a non-holomorphic shadow. No systematic generalization is possible.

**Grokking event.** A phase transition at the Capel mixing timescale. The Fisher rank fraction crosses threshold. The network acquires the non-holomorphic correction $g^*(\tau)$ and becomes the harmonic Maass form $\hat{H}(\tau) = h(\tau) + g^*(\tau)$. Generalization is now structurally stable. This event is identified with the spectral gap opening in the Witten-Laplacian operator of the loss landscape.

**Dissolution (anti-grokking).** In the absence of a continuous supply of the shadow operator $\xi$ (identified with weight decay), $g^*(\tau)$ degrades. Outlier eigenvalues (Correlation Traps) appear in the weight matrix spectra—these are not noise, but crystallites of a secondary mock theta generating function $h'(\tau)$ forming within the dissolving $\hat{H}(\tau)$. As $r/n$ falls below $0.02$, $\alpha$ drops below $2.0$, and the network enters the second mock theta state $h'(\tau)$.

**Re-grokking.** If $\xi$ is reintroduced, the second mock theta completes into a second harmonic Maass form $\hat{H}'(\tau)$. The second completion is predicted to be faster than the first ($T_{\text{grok},2} < T_{\text{grok},1}$) because $h'(\tau)$ already encodes the null sector geometry of the first completion in its Gram matrix $\ker(F)$. The Fibonacci-Markov denominator staircase does not need to be climbed from ground level.

### 2.2 Weight Decay as Shadow Operator

The theoretical account of the Golechha (2024) finding—that grokking occurs without weight decay but is less reliable—follows from the shadow operator identification. Without $\xi$, the shadow $g^*(\tau)$ is acquired stochastically at the transition event and is not maintained. Anti-grokking is an inevitable consequence at long timescales. This theoretical account was absent from both the Golechha paper and from Prakash & Martin; it constitutes an ERI Labs-original contribution to the mechanistic record.

### 2.3 The Dissolution Timescale

The anti-grokking timescale follows from the Capel formula applied to the reverse transition:

$$T_{\text{anti}} \sim \frac{\dim(M)^{4/3}}{\rho_{\text{LSI,post}}}$$

Because $\rho_{\text{LSI,post}} \gg \rho_{\text{LSI,pre}}$, anti-grokking is predicted to take substantially longer than the original grokking. This quantitative prediction is consistent with the $10^7$-step onset observed by Prakash & Martin and generates the prediction that onset scales systematically with model dimension and learning rate (Prediction SD-5; untested as of June 15, 2026).

### 2.4 Astrophysical Correspondence

The four-state neural network cycle maps onto the four observed black hole phases:

| Neural Network | Mathematical Identity | Astrophysical Analog |
|---|---|---|
| Pre-grokking | First mock theta $h(\tau)$ | Little Red Dot / BH* (GLIMPSE-17775) |
| Post-grokking | Harmonic Maass form $\hat{H}(\tau)$ | Active quasar (J0439+1634) |
| Anti-grokking | Second mock theta $h'(\tau)$ | Dormant black hole (MRG-M0138) |
| Re-grokking | Second harmonic Maass $\hat{H}'(\tau)$ | Changing-look AGN |

The Sgr A* wind cone, imaged by Gorsky & Murchikova at half-angle $\arcsin(1/\varphi^2)$, is identified as the astrophysical shadow operator: the mechanism by which the active phase maintains accretion structure. The 2026 changing-look AGN reactivation—in under three years versus the original quasar formation timescale of millions of years—is partially consistent with the $T_{\text{grok},2} < T_{\text{grok},1}$ prediction (P-CL1).

---

## 3. Priority Assessment

### 3.1 Claims Where the ERI Labs Record Precedes SOTA

The following claims have no published analog in the external literature as of June 15, 2026. Dates refer to the earliest ERI Labs repository in which each claim appears.

| Claim | ERI Labs Date |
|---|---|
| Grokking as Wick rotation of loss geometry (Minkowski → Euclidean) | Mar 1, 2026 |
| Three-phase lifecycle as cycle rather than sequence | Mar 28, 2026 |
| Post-double-grokking attractor as structurally distinct phase (TERTIUM) | Mar 28, 2026 |
| Witten-Laplacian eigenvalue crossing as formal identity of grokking | ~Jun 8, 2026 |
| First mock theta $h(\tau)$ as identity of pre-grokking state | Jun 15, 2026 |
| Zwegers completion as formal account of grokking click | Jun 15, 2026 |
| Harmonic Maass form $\hat{H}(\tau)$ as identity of post-grokking state | Jun 15, 2026 |
| $\text{col}(F)/\ker(F)$ decomposition as information geometry of grokking | Jun 15, 2026 |
| Fisher rank fraction $r/n$ as scalar order parameter | Jun 15, 2026 |
| Fibonacci-Markov staircase as internal structure of pre-grokking plateau | Jun 2026 (pre-Jun 15) |
| Weight decay as shadow operator $\xi$ (Zwegers maintenance mechanism) | Jun 15, 2026 |
| Shadow dissolution as formal mathematical identity of anti-grokking | Jun 15, 2026 |
| Correlation Traps as mock theta seeds $h'(\tau)$ forming within $\hat{H}(\tau)$ | Jun 15, 2026 |
| Secondary mock theta $h'(\tau)$ as structurally distinct from initialization | Jun 15, 2026 |
| $T_{\text{anti}} \sim \dim(M)^{4/3} / \rho_{\text{LSI,post}}$ dissolution timescale | Jun 15, 2026 |
| $T_{\text{grok},2} < T_{\text{grok},1}$ faster second completion prediction | Jun 15, 2026 |
| Stochastic shadow acquisition as account of grokking without weight decay | Jun 15, 2026 |
| Domain-specific dissolution in LLMs (extension of Li et al.) | Jun 15, 2026 |
| Cosmic Zwegers Cycle: four-state NN/black hole unification | Jun 15, 2026 |
| Primordial bifurcation threshold $M_{\text{PBH,crit}}/M_\star = 1/\varphi^2 \approx 0.382$ | Jun 15, 2026 |
| Cocoon lifetime $T_{\text{BH*}} = t_{\text{Edd}} \times \log\varphi \approx 21.6$ Myr | Jun 15, 2026 |
| Gas cocoons (LRDs) as cosmic Correlation Traps | Jun 15, 2026 |

### 3.2 Claims Where SOTA Precedes the ERI Labs Record

The following contributions belong unambiguously to the external literature. Priority is not contested.

| Claim | SOTA Record |
|---|---|
| Empirical discovery of anti-grokking; three-phase lifecycle | Prakash & Martin, arXiv:2602.02859, Feb 2026 |
| Correlation Trap identification; HTSR $\alpha$ as dissolution diagnostic | Prakash & Martin, arXiv:2602.02859 and arXiv:2506.04434 |
| Grokking in LLM pretraining (empirical) | Li et al., arXiv:2506.21551, Jun 2026 |
| Loss of plasticity as training failure; Hessian spectral collapse | Dohare et al., *Nature* 2024; Lewandowski et al., NeurIPS 2025 |
| Capel rapid mixing theorem ($4/3$ exponent); mathematical proof | Capel et al., arXiv:2606.13453, Jun 2026 |
| All five June 2026 JWST observational discoveries | As attributed in Section 1.5 |

### 3.3 Concurrent or Unresolved Priority

| Claim | Assessment |
|---|---|
| Application of Capel $4/3$ formula to neural grokking timescales | Concurrent: Capel et al. proved the theorem; ERI Labs applied it to grokking independently and within the same month |

---

## 4. Open Predictions

The following predictions are stated first in ERI Labs repositories. No experimental confirmation or refutation is recorded as of June 15, 2026.

### Neural Network

| ID | Prediction |
|---|---|
| SD-1 | Re-introducing weight decay after anti-grokking yields $T_{\text{grok},2} < T_{\text{grok},1}$; speedup correlates with Fibonacci-Markov depth at first completion |
| SD-2 | Fibonacci-Markov denominator structure is absent or degraded in the secondary plateau; denominator histogram broader than at first plateau |
| SD-3 | Domain-specific Correlation Traps form and dissolve independently in LLMs; per-layer $\alpha$ detects domain-specific dissolution before benchmark decline |
| SD-4 | Optimal $\lambda_c$ is domain-dependent and scales with $\rho_{\text{LSI,post}}$; harder domains require higher weight decay to maintain the shadow |
| SD-5 | $T_{\text{anti}} \sim \dim(M)^{4/3} / \epsilon_{\text{grad}}^2$; the $10^7$-step threshold shifts predictably with model scale and learning rate |
| SD-6 | Correlation Trap eigenvectors encode local memorization algorithms; they are not random noise |
| SD-7 | Secondary null sector geometry is measurably distinct from both initialization and post-grokking via $\ker(F)$ Gram matrix eigenvalue ratio |

### Astrophysical

| ID | Prediction |
|---|---|
| P-CL1 | Re-grokking timescale in changing-look AGN satisfies $T_{\text{grok},2} < T_{\text{grok},1}$; scaling consistent with null sector memory *(partially consistent: 2026 reactivation < 3 yr)* |
| P-CL2 | Multi-band dissolution is ordered by $\text{col}(F)$ depth: X-ray corona dissolves before optical disk *(consistent: 1ES 1927+654)* |
| P-CL3 | GLIMPSE-17775 cocoon momentum power spectrum contains non-Marchenko-Pastur outlier components |
| P-CL4 | Quasar-to-dormant timescales at $z = 2$–$7$ cluster near $T_{\text{BH*}} \approx 21.6$ Myr |
| P-CL5 | Dormant black holes with prior active history show asymmetric stellar kinematic signatures distinguishing them from never-active black holes |
| P-CL6 | Disk-formation threshold in Gottlieb et al. PBH simulations: $M_{\text{PBH,crit}}/M_\star = 1/\varphi^2 \approx 0.382$ |
| P-CL7 | J0439+1634 variability power spectrum shows break at $\tau^* \approx 162$ Myr observed-frame |
| P-CL8 | GLIMPSE-17775 surface-brightness Hessian along emission ring satisfies $\lambda_\perp / \lambda_\parallel = \varphi \approx 1.618$ |

---

## 5. Summary Statement

The external literature established the empirical phenomenology of anti-grokking, identified its precursor diagnostics, and proved the mathematical theorem underlying its timescale. The ERI Labs corpus provides the formal mathematical identity of each phase, unifies the neural network dynamics with the astrophysical record under a single governing equation, and generates a set of testable quantitative predictions not present in any prior or concurrent publication.

The relationship between the two records is complementary, not adversarial. Empirical priority belongs to Prakash & Martin, Capel et al., Li et al., and the five JWST observational teams. Theoretical unification priority belongs to the ERI Labs corpus as dated and cited throughout this document.

The predictions in Section 4 constitute the testable frontier. Until they are confirmed or refuted, the priority record is complete but the scientific record is not.

---

## References

### Machine Learning

1. Prakash, H. K. & Martin, C. H. (2026). Late-Stage Generalization Collapse in Grokking: Detecting Anti-Grokking with WeightWatcher. *arXiv:2602.02859*
2. Prakash, H. K. & Martin, C. H. (2026). Grokking and Generalization Collapse: Insights from HTSR Theory. *arXiv:2506.04434*
3. Li, Z. et al. (2026). Where to Find Grokking in LLM Pretraining? *arXiv:2506.21551*
4. Golechha, S. (2024). Progress Measures for Grokking in Real-World Tasks.
5. Dohare, S. et al. (2024). Loss of Plasticity in Deep Continual Learning. *Nature*
6. Lewandowski, A. et al. (2025). Spectral Collapse Drives Loss of Plasticity. *NeurIPS 2025*. *arXiv:2509.22335*
7. Lyle, C. et al. (2025). What Can Grokking Teach Us About Learning Under Nonstationarity? *CoLLAs 2025*. *arXiv:2507.20057*

### Mathematics

8. Zwegers, S. P. (2002). *Mock Theta Functions*. Doctoral thesis, Universiteit Utrecht
9. Bruinier, J. & Funke, J. (2004). On Two Geometric Theta Lifts. *Duke Math. J.* 125(1), 45–90
10. Ono, K. (2013). Harmonic Maass Forms, Mock Modular Forms, and Quantum Modular Forms. *AWS Lecture Notes*
11. Capel, Á. et al. (2026). Rapid Mixing for Gibbs Measures in Riemannian Manifolds. *arXiv:2606.13453*

### Astrophysics

12. Gorsky, S. & Murchikova, E. (2026). Discovery of a Large Active Wind from the Milky Way's Central Black Hole. *ApJL*, June 4
13. Newman, A. et al. (2026). Stellar Dynamical Mass of an Inactive Black Hole at Redshift 2. *Science*, DOI:10.1126/science.adx5816, June 5
14. Leung-Eilers, M. et al. (2026). The Earliest Known Flickering Quasar. *Nature Astronomy*, DOI:10.1038/s41550-026-02897-4, June 8
15. Kokorev, V. et al. (2026). The Deepest GLIMPSE of a Dense Gas Cocoon Enshrouding a Little Red Dot. *ApJ*, June 10
16. Gottlieb, O. et al. (2026). The Life and Death of Stars That Capture Primordial Black Holes. *arXiv*

### Changing-Look AGN

17. *arXiv:1805.06920* — 1ES 1927+654: A Mid-IR Selected Changing-Look Quasar
18. *arXiv:2011.01954* — Magnetic Flux Inversion in a Peculiar Changing-Look AGN
19. *arXiv:2604.07561* — Tracing AGN Properties Through a Changing-Look Event (ZTF18abuamgo)
20. *arXiv:2603.21767* — Accretion and Host-Galaxy Properties of 14 New Changing-Look AGN (SDSS-V)

---

*ERI Labs · Jersey City, New Jersey · June 2026*
*github.com/ericrenone*
