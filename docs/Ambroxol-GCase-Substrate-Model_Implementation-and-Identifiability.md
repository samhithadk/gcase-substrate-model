---
title: 'Ambroxol → GCase → GlcCer/GlcSph Model: Implementation, Trial Check, and Identifiability'
---

# Ambroxol → GCase → GlcCer/GlcSph Model: Implementation, Trial Check, and Identifiability

## Summary

This hack documents a working implementation of the chain **oral ambroxol → CSF drug level → lysosomal GCase → GlcCer/GlcSph burden**, and three checks on it. Terms are defined in the [Glossary](#Glossary). Every number is traced to a source in [Section 2](#2-Where-each-number-comes-from), every derivation is written out in [Section 3](#3-Derivations), and every assumption is explained in [Section 4](#4-Assumptions-and-why-they-were-made).

1. **The model runs end to end.** It is one Python file, `gcase_substrate.py`, with 21 passing self-checks.
2. **It is consistent with both trial readouts, with one unexplained gap.** The model is calibrated to the +35.2% rise in CSF GCase protein in the [AiM-PD ambroxol trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6990847). Using the inhibition the trial authors measured directly in CSF, it predicts CSF GCase activity falls 15.4%; the trial observed a 19.1% fall. Using the inhibition constant measured on recombinant enzyme, it predicts a 25.3% rise. The two inhibition constants differ about 7.5-fold and this is not explained.
3. **Only one substrate parameter is measured.** The predicted GlcCer reduction at the trial dose is 19.1% or 49.8% depending on substrate turnover rates that have not been measured.
4. **The model cannot be fitted to a single treated patient.** In synthetic tests with known truth, no kinetic parameter is recovered from CSF readouts at four visits.

The practical consequence is that fitting should target a population (genotype-group contrasts plus trial data), and substrate turnover time is the measurement that would most reduce uncertainty.

## 1. Model

```mermaid
flowchart LR
    DOSE["Ambroxol dose"] --> C["CSF ambroxol C(t)"]
    C -->|"chaperone gain F(C)"| P["Lysosomal GCase protein P(t)"]
    P --> E["Active GCase e(t)"]
    E -->|"sets hydrolysis capacity"| G["GlcCer G(t)"]
    E -->|"sets hydrolysis capacity"| L["GlcSph L(t)"]
    G -->|"acid ceramidase"| L
    G -.-> OG["CSF GlcCer"]
    L -.-> OL["CSF / plasma GlcSph"]
    P -.-> OP["CSF GCase protein"]
    P -.-> OA["CSF GCase activity"]
    C -.->|"inhibits in the sample"| OA
```

Solid arrows are model dynamics. Dashed arrows are observation mappings.

### 1.1 Substrate module

States are GlcCer, $G(t)$, and GlcSph, $L(t)$, in one well-mixed lysosomal compartment. The input $e(t)$ is active lysosomal GCase relative to a reference level. Time is in days.

$$
v_G = V_G\, e(t)\, \frac{G}{K_G + G}, \qquad
v_L = V_L\, e(t)\, \frac{L}{K_L + L}, \qquad
v_{AC} = k_{AC}\, G
$$

$$
\frac{dG}{dt} = q_G - v_G - v_{AC} - k_G G, \qquad
\frac{dL}{dt} = q_L + v_{AC} - v_L - k_L L
$$

Design choices:

- **Normalized enzyme term.** $V_G\,e(t)$ replaces $k_{cat} \times E_a$, because turnover number and enzyme concentration cannot be separated from substrate data.
- **Acid ceramidase conversion.** First-order by default. A saturating form with a Hill exponent is available as a switch; [Reed et al. (2026)](https://doi.org/10.1016/j.mbs.2026.109827) use an exponent of 2.
- **Other removal.** $k_G$, $k_L$ and $q_L$ are present. They are zero in the illustrative set and non-zero in the micromolar set.
- **Stochastic version.** Multiplicative noise $\sigma X\,dW$ integrated with the Milstein scheme, which keeps concentrations non-negative.

### 1.2 Ambroxol module

$$
\frac{dC}{dt} = k_{pk}\,\big(C_{ss} - C\big), \qquad
\frac{dP}{dt} = k_{deg}\,\big(P_0\,F(C) - P\big)
$$

$$
F(C) = 1 + (F_{max} - 1)\,\frac{\kappa C}{EC_{50} + \kappa C}, \qquad
e(t) = \frac{P(t)}{1 + C/K_{i,lys}}
$$

- $C$ is CSF ambroxol in μM, and $P$ is lysosomal GCase protein relative to its untreated level $P_0$.
- $\kappa$ is the ratio of the drug level acting on the enzyme to the CSF level.
- Lysosomal inhibition is off ($K_{i,lys} = \infty$); the reason is in Section 4.

### 1.3 Observation model

CSF and plasma levels are not lysosomal concentrations, so each readout carries an unknown scale factor. Measured CSF GCase activity is also reduced by the ambroxol present in the sample:

$$
\text{CSF GlcCer} = s_G\,G, \quad
\text{CSF GlcSph} = s_L\,L, \quad
\text{CSF GCase protein} = s_P\,P, \quad
\text{CSF GCase activity} = s_A\,P\,\rho(C), \quad
\rho(C) = \frac{1}{1 + C/K_{i,csf}}
$$

## 2. Where each number comes from

### 2.1 Measured values

| Quantity | Value | What was measured | Source |
|---|---|---|---|
| $K_G$, the GlcCer K_m | 108 μM | Natural GlcCer, recombinant enzyme, pH 5.9, 37 °C, 10 mM taurocholate (Table 1) | [Motabar et al. (2012)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3351006/) |
| GlcCer V_max in that assay | 305 pmol/min | Same assay; 5 nM final enzyme concentration in a 30 μl reaction (Table 1 and Methods) | [Motabar et al. (2012)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3351006/) |
| Ambroxol K_i at pH 7.0 | 5.2 ± 0.2 μM | Recombinant GCase, artificial substrate, mixed inhibition (Table 1) | [Maegawa et al. (2009)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2749124/) |
| Ambroxol K_i at pH 5.6 | 23 ± 3 μM | Recombinant GCase, artificial substrate, mixed inhibition (Table 1) | [Maegawa et al. (2009)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2749124/) |
| Ambroxol inhibition at pH 4.3 | none | Recombinant GCase; the Discussion states ambroxol stops inhibiting below pH 4.5 | [Maegawa et al. (2009)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2749124/) |
| Enhancement in cells | about 2-fold at 30 μM; enhancement seen from 5 to 60 μM | N370S/N370S lymphoblasts (2-fold, reported as data not shown) and fibroblasts (range), 5 days | [Maegawa et al. (2009)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2749124/) |
| Washout of enhancement | back to baseline within about 6 days | N370S/N370S fibroblasts after 5 days at 60 μM (Figure 3B) | [Maegawa et al. (2009)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2749124/) |
| Trial dose | 1.26 g/day (420 mg three times daily), reached after a 28-day escalation; 186 days in total | Dosing schedule | [Mullin et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6990847) |
| CSF ambroxol, day 186 | +156 ng/mL (lower 95% limit 129) | 17 participants | [Mullin et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6990847) |
| Serum ambroxol, day 186 | 1432 ng/mL (SD 570) | Same participants (Table 2) | [Mullin et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6990847) |
| CSF GCase protein | +88 pmol/L on a baseline of 250 pmol/L | Day 186 against day 0 (Table 2) | [Mullin et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6990847) |
| CSF GCase activity | −0.059 nmol/mL/h on a baseline of 0.309 (95% CI −0.115 to −0.002) | Day 186 against day 0 (Table 2) | [Mullin et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6990847) |
| Inhibition in CSF | 42% (SD 12%) lower GCase activity | 500 nM ambroxol added in vitro to CSF from 5 healthy participants | [Mullin et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6990847) |
| Assay variability | 5.8% to 44.5% within-subject, between-day | Reported for plasma and PBMCs; no CSF figure is given | [den Heijer et al. (2023)](https://scholarlypublications.universiteitleiden.nl/access/item%3A3720645/view) |

### 2.2 Values borrowed from a published model

These come from [Reed et al. (2026)](https://doi.org/10.1016/j.mbs.2026.109827), converted from per hour to per day. That paper states that its linear rate constants are guesses and that V_max values were chosen to give plausible concentrations, so none of these is a measurement.

| Parameter | Value here | Value in the source | Source |
|---|---|---|---|
| $V_G$ | 9600 μM/day | GCase1 V_max 400 μM/hr (Table 2) | [Reed et al. (2026)](https://doi.org/10.1016/j.mbs.2026.109827) |
| $q_G$ | 1200 μM/day | GM3 input 50 μM/hr | [Reed et al. (2026)](https://doi.org/10.1016/j.mbs.2026.109827) |
| $k_G$ | 24 per day | GlcCer to GM3 0.5/hr plus GlcCer out 0.5/hr (Table 3) | [Reed et al. (2026)](https://doi.org/10.1016/j.mbs.2026.109827) |
| $k_L$ | 24 per day | GlcSph to plasma 1/hr (Table 3) | [Reed et al. (2026)](https://doi.org/10.1016/j.mbs.2026.109827) |
| $V_L$, $K_L$ | 9600 μM/day, 33 μM | GCase1 V_max 400 μM/hr and K_m 33 μM for GlcCer (Table 2); applying them to GlcSph is an assumption, see Section 4 | [Reed et al. (2026)](https://doi.org/10.1016/j.mbs.2026.109827) |

The source uses a GlcCer K_m of 33 μM and cites a literature range of 14 to 650 μM. This model uses the measured 108 μM instead.

### 2.3 What was not obtained

- **Gaucher model parameters.** The [quantitative systems pharmacology model of Gaucher disease](https://pmc.ncbi.nlm.nih.gov/articles/PMC7376290/) (Abrams et al., 2020) keeps its equations and parameter values in supplementary material, which was not retrieved.
- **CSF assay conditions in the trial.** Substrate, pH and dilution for the CSF GCase activity assay are in the trial's supplement, which was not retrieved.

## 3. Derivations

Each derived number in this hack is worked out here. The code repeats each derivation as a comment next to the constant.

**D1. CSF ambroxol in μM.** Ambroxol free base is C₁₃H₁₈Br₂N₂O: 13(12.011) + 18(1.008) + 2(79.904) + 2(14.007) + 15.999 = 378.1 g/mol. Then 156 ng/mL = 156 μg/L, and 156 / 378.1 = **0.413 μM**. The trial paper equates 500 nM with 189 ng/mL, and 0.5 × 378.1 = 189, which confirms its ng/mL figures refer to the free base.

**D2. Serum ambroxol in μM.** 1432 / 378.1 = **3.79 μM**. CSF is 156 / 1432 = 10.9% of serum; the paper reports 11%.

**D3. Protein and activity changes.** Protein: 88 / 250 = **+35.2%**. Activity: −0.059 / 0.309 = **−19.1%**. The confidence interval for activity, −0.115 to −0.002, is −37% to −0.6% of baseline.

**D4. Activity per unit protein needed to match the trial.** If measured activity = protein × $\rho$, then $\rho$ = 0.809 / 1.352 = **0.598**.

**D5. Inhibition predicted from the recombinant-enzyme K_i.** $\rho = 1/(1 + C/K_i) = 1/(1 + 0.413/5.2)$ = **0.927**. Predicted activity change: 1.352 × 0.927 = 1.253, a **25.3% rise**. This formula is the largest inhibition a one-site inhibitor can give; with substrate present, mixed inhibition is weaker, so the rise would be at least this large.

**D6. Apparent K_i in CSF.** 500 nM ambroxol left 58% of activity. From $0.58 = 1/(1 + 0.5/K_i)$: $K_i = 0.5 \times 0.58 / 0.42$ = **0.690 μM**. This assumes simple one-site inhibition.

**D7. Inhibition predicted from the in-CSF K_i.** $\rho = 1/(1 + 0.413/0.690)$ = **0.626**. Predicted activity change: 1.352 × 0.626 = 0.846, a **15.4% fall**. The observed fall is 19.1%, and the prediction is inside the trial's confidence interval.

**D8. Gap between the two inhibition constants.** 5.2 / 0.690 = **7.5-fold**.

**D9. Calibration of $\kappa$.** Set $F(C) = 1.352$ at $C = 0.413$ μM with $F_{max} = 2$ and $EC_{50} = 10$ μM. Let $x = \kappa C / EC_{50}$. Then $x/(1+x) = 0.352/1 = 0.352$, so $x = 0.352/0.648 = 0.543$, $\kappa C$ = **5.43 μM**, and $\kappa = 5.43/0.413$ = **13.2**. The drug level acting on the enzyme is therefore 13.2 times the CSF level, or 5.43 / 3.79 = **1.43 times the serum level**.

**D10. Enzyme turnover rate $k_{deg}$.** In Maegawa et al. Figure 3B, relative GCase activity is about 2.5 after 5 days at 60 μM and about 1.25 six days after washout. These bar heights were read from the figure by eye. Excess over baseline falls from 1.5 to 0.25, so $k_{deg} = \ln(1.5/0.25)/6 = \ln(6)/6$ = **0.30 per day**. The intermediate bars are not monotonic, the cells are fibroblasts, and washout mixes drug loss with enzyme turnover, so this is rough.

**D11. Acid ceramidase rate $k_{AC}$.** Reed et al. use $V_{ACR2} = 20\,G^2/(90^2 + G^2)$ μM/hr. At this model's untreated GlcCer level of 19.1 μM: 20 × 364.8 / 8464.8 = 0.862 μM/hr = 20.7 μM/day, and 20.7 / 19.1 = 1.08 per day, rounded to **1 per day**. This is circular, because 19.1 μM is itself computed with $k_{AC} = 1$.

**D12. Turnover number implied by the Motabar assay (not used in the model).** 5 nM × 30 μl = 0.15 pmol enzyme. 305 pmol/min ÷ 0.15 pmol = **about 2,000 per minute**. This holds only if the reported V_max is per 30 μl reaction; the paper gives V_max in pmol/min without stating the basis.

**D13. Relaxation times.** For a state with removal $r(X)$, the local relaxation time is $1/r'(X)$. For the saturating term, $\frac{d}{dG}\left[\frac{V e G}{K+G}\right] = \frac{V e K}{(K+G)^2}$.
- Illustrative set at $e = 0.5$ ($G = 4$, $L = 2$): GlcCer rate = 2(0.5)(1)/5² + 0.05 = 0.09 per day, so **11.1 days**. GlcSph rate = 0.5(0.5)(0.5)/2.5² = 0.02 per day, so **50 days**.
- Micromolar set at $e = 0.5$ ($G = 19.1$, $L = 0.113$): GlcCer rate = 4800(108)/127.1² + 1 + 24 = 57.1 per day, so **0.0175 days (25 minutes)**. GlcSph rate = 4800(33)/33.1² + 24 = 168.5 per day, so **0.0059 days (9 minutes)**.

**D14. Enzyme level on treatment.** $e = E_0 \times 1.352 = 0.5 \times 1.352$ = **0.676**.

**D15. Parameter count for genotype-group contrasts.** Three groups × two lipids = 6 measured numbers. Unknowns: 8 kinetic parameters + 2 scale factors = 10.

## 4. Assumptions and why they were made

| Assumption | Value | Why it was made | Does it change the reported results? |
|---|---|---|---|
| Untreated enzyme level $E_0$ | 0.5 of reference | No measurement of neuronal lysosomal GCase in *GBA1* carriers was found. One-half is the value expected if one allele contributes nothing. | Yes. See the table in Section 6. |
| CSF approach rate $k_{pk}$ | 1 per day | The trial sampled CSF only at days 0 and 186, so no time course exists. | No. Changing it from 0.2 to 5 per day moves $e$ at day 30 by 0.001 and leaves day 186 unchanged. |
| Full dose from day 0 | 1.26 g/day | The trial escalated over 28 days. Modelling that needs a dose-to-CSF relation at lower doses, which was not measured. | Only in the first month, where the model runs ahead of the trial. |
| CSF level proportional to dose | 0.327 μM per g/day | Only one dose level was measured. | No. Only the trial dose is simulated. |
| $F_{max}$ | 2 | The largest enhancement quantified in the source is about 2-fold at one concentration. No maximum was measured. | No, at the trial dose. After calibration the gain is 1.352 whatever $F_{max}$ and $EC_{50}$ are; the self-test confirms this with $F_{max} = 3$, $EC_{50} = 40$. It would matter at other doses. |
| $EC_{50}$ | 10 μM | Enhancement was seen from 5 to 60 μM in cells, but no EC₅₀ was fitted in the source. | No, at the trial dose, for the same reason. |
| No lysosomal inhibition | $K_{i,lys} = \infty$ | Ambroxol did not inhibit at pH 4.3, and lysosomal pH is taken to be in that range. | Yes, if lysosomal pH is higher than assumed. |
| CSF GCase protein tracks active lysosomal GCase | $e = P$ | Lysosomal activity cannot be measured in vivo. The trial authors interpret the protein rise as target engagement. | Yes. This is the central untested link. |
| CSF and plasma lipids proportional to lysosomal lipids | scale factors $s_G$, $s_L$ | No measurement relates fluid levels to lysosomal levels. | Yes. It is why absolute levels carry no kinetic information in Section 8. |
| $V_L$, $K_L$ equal to the GlcCer values | 9600 μM/day, 33 μM | Reed et al. write GlcSph hydrolysis with the same enzyme function and give no separate constants, and no GlcSph-specific kinetic measurement was found. | Yes, for GlcSph predictions. |
| $q_G$ ignores recycling | 1200 μM/day | Reed et al. also return sphingosine and GlcCer to the input pool. Reproducing that needs their full pathway. | Yes. 1200 μM/day is a lower bound on inflow. |
| GCase feedback factors dropped | 1 | Reed et al. multiply V_max by terms for GlcSph and α-synuclein inhibition, which this model does not include. | Yes. See Section 9. |
| Noise in the stochastic runs | $\sigma$ = 0.03 | No data on intrinsic fluctuation; chosen to be visible but small. | Only the ± values. |

## 5. Check against the ambroxol trial

| Readout at day 186 | Trial | Model |
|---|---|---|
| CSF ambroxol | 0.413 μM | input |
| CSF GCase protein | +35.2% | +35.2% (calibrated, not predicted) |
| CSF GCase activity, in-CSF inhibition (K_i 0.690 μM) | −19.1% | −15.4% |
| CSF GCase activity, recombinant-enzyme inhibition (K_i 5.2 μM) | −19.1% | +25.3% |

- **The activity fall is consistent with inhibition in the CSF sample.** The trial authors anticipated it from pretrial work and attribute it to ambroxol binding free enzyme in acellular CSF. Their own in vitro measurement, applied in the model, gives a 15.4% fall against 19.1% observed.
- **The fall does not by itself show lower lysosomal activity.** On this reading the enzyme is inhibited in the sample, not in the lysosome. Lysosomal activity remains unmeasured.
- **The 7.5-fold gap is unexplained.** Ambroxol inhibits GCase in CSF much more strongly than the recombinant-enzyme constant predicts. The enzyme source and the assay differ between the two measurements, and the CSF assay conditions were not retrieved.
- **The protein rise requires a drug level near serum, not CSF.** Matching +35.2% needs 5.43 μM at the enzyme, which is 13.2 times the CSF level and 1.43 times the serum level. Because there is one data point, $\kappa$, $EC_{50}$ and $F_{max}$ cannot be separated.

## 6. Predicted substrate response

Ambroxol at the trial dose raises $e$ from 0.500 to 0.676. Reductions are relative to an untreated arm run with the same random seeds (10 seeds, mean ± SD).

| Parameter set | Untreated GlcCer, GlcSph | Relaxation time, GlcCer / GlcSph | GlcCer reduction, day 186 | GlcSph reduction, day 186 |
|---|---|---|---|---|
| Illustrative (normalized units) | 4, 2 | 11.1 days / 50 days | 49.8% ± 1.9 | 90.1% ± 2.0 |
| Micromolar (measured $K_G$, borrowed rates) | 19.1 μM, 0.113 μM | 25 minutes / 9 minutes | 19.1% ± 0.0 | 37.9% ± 0.0 |

The two sets disagree by more than a factor of two on GlcCer, and substrate turnover is roughly 600 times faster for GlcCer (11.1 days against 25 minutes) and 8,000 times faster for GlcSph in the micromolar set. Neither is validated.

**The illustrative GlcSph figure is fragile.** In the illustrative set GlcSph has no finite steady state for $e$ below 0.47, because GCase is its only removal route there. At $E_0 = 0.5$ the untreated state sits just above that limit, which inflates the 90% reduction.

### Sensitivity to the untreated enzyme level

Steady-state reduction when $e$ rises by the trial protein gain (deterministic):

| $E_0$ | Illustrative GlcCer | Illustrative GlcSph | Micromolar GlcCer | Micromolar GlcSph |
|---|---|---|---|---|
| 0.3 | no steady state | no steady state | 15.4% | 33.8% |
| 0.5 | 50.2% | 89.5% | 19.1% | 37.9% |
| 0.7 | 45.4% | 66.7% | 21.0% | 40.0% |
| 0.9 | 40.3% | 59.1% | 22.1% | 41.2% |

### Why the untreated arm is required

If a run starts above its steady state, the untreated arm also falls. With the illustrative set and a simple ramp in $e$ from 0.50 to 0.65 over 30 days, at day 168:

| Starting point | GlcCer reduction against untreated | GlcCer reduction from own baseline |
|---|---|---|
| At the untreated steady state | 46.0% | 45.3% |
| 50% above the untreated steady state | 46.0% | 63.5% |

All treatment effects in this hack are reported against a paired untreated arm.

## 7. Mapping to available data

| Model quantity | Readout | Where it exists | Assumption in the mapping |
|---|---|---|---|
| $G$ | CSF GlcCer | [PPMI, 411 participants](https://pmc.ncbi.nlm.nih.gov/articles/PMC8608962) (Huh et al., 2021). That study measured GlcCer, ceramide, sphingomyelin and lactosylceramide, not GlcSph. | CSF level is proportional to lysosomal GlcCer |
| $L$ | CSF and plasma GlcSph | [PPMI, 2026 preprint](https://sciety.org/articles/activity/10.64898/2026.06.19.733447), which reports higher CSF and plasma GlcSph in *GBA1* heterozygous carriers | Fluid level is proportional to lysosomal GlcSph |
| $e$ | GCase activity in dried blood spots | [PPMI, 1559 samples over four annual visits](https://pmc.ncbi.nlm.nih.gov/articles/PMC7545591) (Alcalay et al., 2020) | Blood activity ratio tracks neuronal lysosomal activity |
| $P$ | CSF GCase protein | [AiM-PD](https://pmc.ncbi.nlm.nih.gov/articles/PMC6990847), days 0 and 186 | CSF protein ratio tracks lysosomal GCase protein |

None of the four proportionality assumptions has been tested.

PPMI is observational. It provides steady-state contrasts between genotype groups, not a response to treatment. The only human perturbation data are the AiM-PD readouts at two time points in 17 participants.

## 8. Identifiability

Each test simulates data from known parameters, adds lognormal noise, and refits from 8 random starts. A parameter counts as recovered if its approximate uncertainty is under 30%.

| Design | Data points | Free parameters | Recovered, illustrative slow set | Recovered, micromolar set |
|---|---|---|---|---|
| **A.** Bench ideal: $G$ and $L$ measured directly in absolute units, $e$ known, three step experiments, 5% noise, $k_G$ and $k_L$ fixed | 60 | 6 | 6 of 6 (3% to 6%) | 1 of 6 ($k_{AC}$, 29%) |
| **B.** Same as A with $k_G$ and $k_L$ free | 60 | 8 | 6 of 8 | 0 of 8 |
| **C.** One treated patient: CSF GlcCer, GlcSph and GCase protein at days 0, 90, 186, 365; unknown scale factors; ambroxol effect free; 20% noise | 12 | 12 | 0 kinetic | 0 kinetic |
| **D.** Same data as C with $K_G$, $K_L$, $k_{AC}$, $k_G$, $k_L$ fixed at their true values | 12 | 7 | 0 kinetic | 0 kinetic |

Findings:

- **Removal terms are weakly determined even at the bench.** In design B with the slow set, the six core parameters hold at 7% to 11%, but $k_G$ and $k_L$ come out at 121% and 43%.
- **Fast turnover defeats weekly sampling.** In the micromolar set, substrate settles in minutes (D13), so samples at day 7 and later only see steady states. Separating kinetic rates would need sampling on the scale of minutes to hours.
- **Saturation matters.** In the micromolar set GlcSph sits far below $K_L$ (0.113 μM against 33 μM), so only the ratio $V_L / K_L$ affects the output.
- **A single patient identifies nothing kinetic.** In designs C and D only the protein scale factor is recovered (17% to 19%). The ambroxol effect size $\kappa$ has 106% to 128% uncertainty.
- **Genotype-group contrasts alone are also underdetermined.** Six measured numbers against ten unknowns (D15). This is a counting argument and was not run as a fit.

How the test was set up, and why:

| Choice | Value | Reason |
|---|---|---|
| Illustrative slow set | illustrative set with $k_G = k_L = 0.02$ per day | Parameters are fitted on a log scale, so the true values must be non-zero for the removal terms to be testable. The value is arbitrary. |
| Bench step experiments | $e$: 0.5 → 0.65, 0.5 → 1.0, 1.0 → 0.45 | Arbitrary. Chosen to include one small and two large perturbations. |
| Bench sampling | days 7, 14, 28, 56, 84, 126, 168, 252, 365, plus day 0 | Arbitrary. A dense schedule relative to clinical visits. |
| Bench noise | 5% | Assumed for a controlled assay. |
| Clinical visits | days 0, 90, 186, 365 | Days 0 and 186 match the trial. Days 90 and 365 are hypothetical extra visits, so the design is more generous than the real data. |
| Clinical noise | 20% | Assumed. It lies inside the 5.8% to 44.5% range reported for plasma and PBMC assays; no CSF figure is available. |
| Enzyme reference in the clinical design | $e$ relative to the patient's own baseline | The patient's absolute enzyme level is confounded with $V_G$ and $V_L$, so only the ratio can be fitted. |
| True scale factors | $s_G = s_L = 0.01$, $s_P = 1$ | Arbitrary. They enter as additive constants on the log scale and do not affect the result. |
| Search bounds | 100-fold either side of the truth | Wide enough that an unidentified parameter shows as such. |
| Uncertainty measure | local linearization at the best fit, with a weak prior the width of the bounds | A full profile likelihood would be more reliable but was not run. |
| Random seeds | noise seed 1, start seed 0 | Fixed so the results are reproducible. One noise realization per design. |

Designs C and D also assume the model structure is correct, which favours recovery.

## 9. What the model does not include

- **GlcSph inhibition of GCase and α-synuclein feedback.** Reed et al. show these produce two stable steady states with hysteresis. This model has neither, so it cannot show bistability.
- **Substrate competition.** GlcCer and GlcSph are hydrolysed independently.
- **Detailed pharmacokinetics.** No dose escalation, and no plasma or gut compartments.
- **Downstream modules.** No α-synuclein aggregation or clinical readouts. The published [aggregation model](https://link.springer.com/article/10.1038/s42004-025-01558-3) (Righetti et al., 2025; [code](https://github.com/cosbi-research/aSynAggMod)) has 12 variables and uses a different lipid (DMPS vesicles), so GlcCer and GlcSph cannot be passed to it without an additional relationship.

## 10. Open questions

1. **Unit of inference.** Per-patient fitting is not feasible with these readouts. Should the target be a population model that pools PPMI genotype contrasts with the AiM-PD data?
2. **Substrate turnover time.** Is there a measurement (for example, a GlcCer or GlcSph time course after enzyme inhibition or washout) that distinguishes minutes from days?
3. **Inhibition in CSF.** Why does ambroxol inhibit GCase in CSF about 7.5 times more strongly than on recombinant enzyme, and does that affect the assumption that it does not inhibit in the lysosome?
4. **Untreated enzyme level.** What is the active lysosomal GCase level in *GBA1* carriers relative to non-carriers, by variant severity?
5. **Structured learning.** [PHAST](https://arxiv.org/abs/2602.17998) could learn the unknown parts of the dynamics, but it needs the observed variables fixed first. Section 7 is a candidate definition.

## 11. Running the code

```
python gcase_substrate.py            # full run; the identifiability ladder takes about 9 minutes
python gcase_substrate.py --no-fit   # self-test, trial check, sensitivity, paired arms, plot (seconds)
```

Requirements are NumPy, SciPy and Matplotlib. Results in this hack were produced with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2. Every number in Sections 5, 6 and 8 is printed by the full run.

## Glossary

| Term | Meaning |
|---|---|
| GCase | Glucocerebrosidase (glucosylceramidase), the lysosomal enzyme encoded by *GBA1*. It hydrolyses GlcCer and GlcSph. |
| *GBA1* | The gene encoding GCase. Variants reduce enzyme activity and are a major genetic risk factor for Parkinson's disease. |
| GlcCer | Glucosylceramide, the main GCase substrate. |
| GlcSph | Glucosylsphingosine, formed from GlcCer by acid ceramidase and also a GCase substrate. |
| Acid ceramidase | Lysosomal enzyme that removes the fatty-acid chain from GlcCer to give GlcSph. |
| GM3 | A ganglioside upstream of GlcCer in the lysosomal degradation pathway. |
| Ambroxol | A drug that binds GCase in a pH-dependent way and acts as a pharmacological chaperone, increasing delivery of the enzyme to the lysosome. |
| Chaperone gain, $F(C)$ | Fold-increase in lysosomal GCase protein at drug level $C$. |
| CSF | Cerebrospinal fluid. |
| PBMC | Peripheral blood mononuclear cell. |
| K_m | Substrate concentration at which an enzyme works at half its maximum rate. |
| V_max | Maximum reaction rate at saturating substrate. |
| K_i | Inhibitor concentration that occupies half the enzyme; lower means stronger inhibition. |
| EC₅₀ | Drug concentration giving half the maximum effect. |
| $e(t)$ | Active lysosomal GCase as a fraction of a reference level. |
| $\rho$ | Fraction of GCase in a CSF sample that is not inhibited by the ambroxol in that sample. |
| Steady state | The concentrations at which input and removal balance. |
| Relaxation time | How long a concentration takes to return most of the way to steady state after a small disturbance. |
| Identifiability | Whether a parameter's value can be recovered from the available data. |
| Paired arm | A treated and an untreated simulation sharing the same random noise, so their difference isolates the treatment effect. |
| Milstein scheme | A numerical method for stochastic differential equations that is more accurate than Euler stepping when noise scales with the state. |
| PPMI | Parkinson's Progression Markers Initiative, a longitudinal observational cohort. |
| AiM-PD | The open-label trial of ambroxol in Parkinson's disease reported by Mullin et al. (2020). |
| PHAST | Port-Hamiltonian Architecture for Structured Temporal dynamics forecasting. |

## References

1. Motabar O, Goldin E, Leister W, Liu K, Southall N, Huang W, Marugan JJ, Sidransky E, Zheng W. A high throughput glucocerebrosidase assay using the natural substrate glucosylceramide. *Anal Bioanal Chem* 402(2):731–739 (2012; online 2011). doi:10.1007/s00216-011-5496-z. https://pmc.ncbi.nlm.nih.gov/articles/PMC3351006/
2. Maegawa GHB, Tropak MB, Buttner JD, et al. Identification and characterization of ambroxol as an enzyme enhancement agent for Gaucher disease. *J Biol Chem* 284(35):23502–23516 (2009). doi:10.1074/jbc.M109.012393. https://pmc.ncbi.nlm.nih.gov/articles/PMC2749124/
3. Mullin S, Smith L, Lee K, et al. Ambroxol for the treatment of patients with Parkinson disease with and without glucocerebrosidase gene mutations: a nonrandomized, noncontrolled trial. *JAMA Neurol* 77(4):427–434 (2020). doi:10.1001/jamaneurol.2019.4611. https://pmc.ncbi.nlm.nih.gov/articles/PMC6990847
4. Reed MC, Best J, Lansbury P, Justman C, Nijhout HF. Parkinson's disease, Gaucher disease, and bistability in the lysosomal degradation pathway. *Mathematical Biosciences* 402:109827 (2026). https://doi.org/10.1016/j.mbs.2026.109827
5. Huh YE, Park H, Chiang MSR, et al. Glucosylceramide in cerebrospinal fluid of patients with GBA-associated and idiopathic Parkinson's disease enrolled in PPMI. *npj Parkinson's Disease* (2021). https://pmc.ncbi.nlm.nih.gov/articles/PMC8608962
6. Alcalay RN, Wolf P, Chiang MSR, et al. Longitudinal measurements of glucocerebrosidase activity in Parkinson's patients. *Ann Clin Transl Neurol* 7(10):1816–1830 (2020). doi:10.1002/acn3.51164. https://pmc.ncbi.nlm.nih.gov/articles/PMC7545591
7. den Heijer JM, Cullen VC, Pereira DR, et al. A biomarker study in patients with GBA1-Parkinson's disease and healthy controls. *Mov Disord* 38(5):783–795 (2023). doi:10.1002/mds.29360. https://scholarlypublications.universiteitleiden.nl/access/item%3A3720645/view
8. Abrams R, Kaddi CD, Tao M, et al. A quantitative systems pharmacology model of Gaucher disease type 1 provides mechanistic insight into the response to substrate reduction therapy with eliglustat. *CPT Pharmacometrics Syst Pharmacol* 9(7):374–383 (2020). doi:10.1002/psp4.12506. https://pmc.ncbi.nlm.nih.gov/articles/PMC7376290/
9. Righetti E, Marchetti L, Domenici E, et al. A mechanistic model of pure and lipidic α-synuclein aggregation for advancing Parkinson's therapies. *Communications Chemistry* 8:186 (2025). doi:10.1038/s42004-025-01558-3. https://link.springer.com/article/10.1038/s42004-025-01558-3 ; code: https://github.com/cosbi-research/aSynAggMod
10. Bhardwaj S, Bajaj C. PHAST: Port-Hamiltonian Architecture for Structured Temporal Dynamics Forecasting. arXiv:2602.17998 (2026). https://arxiv.org/abs/2602.17998
11. CSF glucosylsphingosine is a central readout of GCase impairment across genetic and sporadic Parkinson's disease. Preprint (2026). doi:10.64898/2026.06.19.733447. https://sciety.org/articles/activity/10.64898/2026.06.19.733447
