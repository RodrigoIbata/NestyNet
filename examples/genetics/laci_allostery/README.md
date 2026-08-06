# LacI allostery: a real mixed-input genetics example

This example fits one NestyNet surrogate to replicate-level measurements from
the classic LacI mutational study by Chure et al. It is intended as a compact,
scientifically meaningful demonstration of the mixed-tabular interface: two
continuous experimental variables, three categorical biological variables,
real replicate noise, exact continuous derivatives, categorical
counterfactuals, and double-mutant interactions—all on a laptop.

## Motivation

Many modern genetics and biophysics datasets are tables rather than images or
sequences. A row may combine a continuous environment (dose or temperature),
a quantitative cellular state (copy number), and discrete choices such as
genotype, binding site, strain, or treatment. The scientific questions are
usually richer than “predict the last column”:

- How rapidly does the phenotype respond to dose?
- Does a mutation change the baseline, the response threshold, or the response
  shape?
- Is the effect of one mutation altered by a second mutation?
- Does a smooth model interpolate entire experimental conditions that were not
  used for fitting?

This is an attractive use case for NestyNet. One segmented network can learn a
shared response surface across continuous and categorical inputs. Its analytic
input derivatives quantify sensitivity along genuine continuous coordinates,
while finite counterfactual contrasts handle mutations and other discrete
states without assigning a fictitious derivative to a category.

The example is also deliberately modest. It uses an important published system
and real measurements, but the default model has 234 parameters and the
optimizer portion of the fit takes about a second on a single CPU thread. It is
large enough to be scientifically interesting and small enough to inspect,
modify, and rerun during a conversation.

## Scientific background

The *lac* operon is a canonical model of allosteric gene regulation in
*Escherichia coli*. In the absence of inducer, the LacI repressor binds an
operator sequence and suppresses transcription. IPTG binds LacI and shifts its
allosteric balance, reducing repression and increasing gene expression. The
measured phenotype here is `fold_change` in expression for a regulated strain
relative to an unregulated reference.

Chure et al. introduced point mutations in two functional regions of LacI:

- the DNA-binding domain, which directly affects operator recognition; and
- the inducer-binding domain, which affects the allosteric response to IPTG.

They also measured double mutants containing one mutation from each domain.
The original study used a mechanistic Monod–Wyman–Changeux model and
free-energy reasoning to test whether domain-localized mutations perturb
corresponding subsets of biophysical parameters.

NestyNet serves a different, complementary role here. It is a flexible,
non-mechanistic surrogate for

```text
fold_change = f(
    IPTG concentration,
    repressor abundance,
    operator,
    DNA-domain mutation,
    inducer-domain mutation
).
```

The fitted surface is used to examine four related questions:

1. Can a single model represent wild-type, single-mutant, and double-mutant
   induction profiles?
2. Can it interpolate complete IPTG conditions that were withheld from
   training?
3. How does exact dose sensitivity vary with genotype?
4. Does the double-mutant phenotype depart from addition of the two
   single-mutant effects?

For a DNA-domain state `D` and inducer-domain state `I`, the plotted
phenotype-scale interaction is

```text
epsilon(D, I) =
    f(D, I) - f(D, WT) - f(WT, I) + f(WT, WT).
```

A zero value means additive effects on the measured fold-change scale. A
nonzero value is phenotype-scale epistasis; it is not automatically evidence
of a new molecular interaction because the mapping from molecular free energy
to expression is itself nonlinear.

## Dataset at a glance

The example uses `Chure2019_compiled_data.csv`, the authors' replicate-level
table rather than their plotting-only summary file.

| Property | Value |
|---|---:|
| Biological replicate measurements | 4,296 |
| IPTG conditions | 12, from 0 to 5,000 µM |
| Native operators | O1, O2, O3 |
| Repressor abundances | 60, 124, 260, 1,220 dimers/cell |
| DNA-domain single mutants | Q21A, Q21M, Y20I |
| Inducer-domain single mutants | F164T, Q294K, Q294R, Q294V |
| Double mutants | 9 |
| Distinct mutation/operator/repressor profiles | 35 |

Each source row is one measured biological replicate. NestyNet is fitted to
those individual rows; replicate means and standard errors are computed only
for evaluation and plotting.

Some measured fold-change values are slightly below zero or above one because
of experimental noise. The example intentionally neither clips them nor
applies a logit transform.

## Technical design

### Factorizing genotype

The upstream `mutant` label is split into two categorical columns before
encoding:

| Upstream label | `dna_mutation` | `inducer_mutation` |
|---|---|---|
| `wt` | `WT` | `WT` |
| `Q21A` | `Q21A` | `WT` |
| `Q294K` | `WT` | `Q294K` |
| `Q21A-Q294K` | `Q21A` | `Q294K` |

This factorization lets the model share information between a single mutant
and double mutants containing the same domain mutation. Because both encoded
domain states enter the nonlinear network together, the model can still
represent non-additive interactions. This is a categorical representation,
not a protein-sequence embedding: it cannot infer the behavior of an unseen
amino-acid substitution.

### Mixed-feature encoding

`MixedFeatureEncoder` is fitted on the training rows and reused unchanged for
validation and inference.

| Source quantity | NestyNet column | Type | Representation |
|---|---|---|---|
| IPTG concentration `c` | `log10_1p_IPTG` | continuous | `log10(1 + c / 0.1 µM)`, then standardized |
| Repressor abundance `R` | `log10_repressors` | continuous | `log10(R)`, then standardized |
| Operator | `operator` | categorical | effect coding of O1/O2/O3 |
| DNA-domain state | `dna_mutation` | categorical | effect coding of WT plus 3 mutations |
| Inducer-domain state | `inducer_mutation` | categorical | effect coding of WT plus 4 mutations |

The resulting model input has 11 dimensions:

```text
2 continuous + (3 - 1) operator + (4 - 1) DNA + (5 - 1) inducer = 11.
```

The category vocabularies and their order are declared explicitly. A valid
declared level therefore retains the same encoding even if it is absent from a
particular training split. Missing values and undeclared or misspelled levels
raise an error instead of silently changing the encoding.

### Network and optimizer

The default fit uses:

- a scalar-output NestyNet `G_Model`;
- 18 segments with `seg_width=1`;
- 234 trainable parameters;
- float64 arithmetic;
- canonical affine/quantile initialization;
- full-batch residuals; and
- the predictive Levenberg–Marquardt optimizer with `direct_solve` for 80
  steps.

With the encoded vector `z`, the model is a sum of softplus ridge functions of
the form `a_s softplus(k_s^T z + b_s)`. The nonlinear dependence on the joint
encoded vector permits continuous–categorical and categorical–categorical
interactions.

### Validation design

The default split withholds every replicate at 10, 75, and 500 µM IPTG for
every measured profile:

| Partition or summary | Entries | Aggregation level |
|---|---:|---|
| Training | 3,251 | biological replicate rows at the remaining 9 IPTG values |
| Validation | 1,045 | biological replicate rows at 10, 75, and 500 µM |
| Validation condition summary | 105 | one mean per profile and held-out dose (35 × 3) |

Holding out complete conditions avoids the common leakage error in which
replicates from the same genotype and dose appear in both partitions. This
tests interpolation along the dose axis for already observed profiles. It does
not test generalization to a new mutation.

A reference single-thread CPU run produced:

| Metric | Reference value |
|---|---:|
| Training replicate RMSE | 0.08190 |
| Held-out replicate RMSE | 0.08288 |
| Held-out replicate R² | 0.9534 |
| Held-out condition-mean RMSE | 0.02831 |
| Held-out condition-mean R² | 0.9945 |

Exact timings vary by machine; the reported NestyNet optimizer time was roughly
0.7–0.9 seconds in the reference runs. Matplotlib startup and font-cache
creation are not included in that timer.

### Continuous derivatives and discrete contrasts

`TabularSurrogate.continuous_gradient` returns exact analytic derivatives in
the source coordinates supplied to the encoder. Panel B displays

```text
d(fold_change) / d log10(1 + IPTG / 0.1 µM).
```

If a derivative with respect to physical IPTG concentration `c` is desired,
the chain rule gives

```text
d f / d c =
    [d f / d log10(1 + c / 0.1 µM)]
    / [ln(10) (c + 0.1 µM)].
```

The derivative with respect to `log10_repressors` is also available, although
it is not plotted.

A mutation is not a continuous coordinate. Its effect is therefore evaluated
as a finite counterfactual contrast at fixed values of all other inputs:

```text
Delta_Q21A(x) = f(x, dna_mutation=Q21A) - f(x, dna_mutation=WT).
```

`TabularSurrogate.contrast` performs this operation using the original table
columns and the fitted categorical vocabulary.

## Running the example

From the NestyNet repository root:

```bash
python examples/genetics/laci_allostery/fetch_data.py
python examples/genetics/laci_allostery/fit_laci.py
```

Or from this directory:

```bash
python fetch_data.py
python fit_laci.py
```

The fetcher downloads the public replicate CSV from the authors' project site,
checks its pinned SHA-256 digest, and only then installs it under `data/`. The
CSV is ignored by git.

From the example directory, useful variants are:

```bash
# Fast pipeline smoke test
python fit_laci.py --epochs 3 --segments 6

# More model capacity for experimentation
python fit_laci.py --epochs 150 --segments 24

# Choose a different complete-dose validation split
python fit_laci.py --validation-doses 5 50 250
```

From the NestyNet repository root, exercise the example and the underlying
mixed-tabular interface with:

```bash
pytest -q \
  examples/genetics/laci_allostery/test_laci_data.py \
  tests/general_tests/test_tabular_mixed_features.py
```

## Outputs

`fit_laci.py` writes generated artifacts under `results/`, which is ignored by
git:

- `metrics.json` contains the split, model size, runtime, and replicate- and
  condition-level metrics.
- `heldout_predictions.csv` contains the 105 held-out condition means,
  replicate statistics, predictions, and residuals.
- `laci_nestynet.png` is a four-panel scientific summary:
  - A: measured and fitted induction profiles for WT, Q21A, Q294K, and
    Q21A–Q294K;
  - B: exact analytic dose sensitivity for those four genotypes;
  - C: finite Q21A and Q294K mutation contrasts relative to WT;
  - D: Q21A × Q294K phenotype-scale epistasis.

Observed circles mark training doses and open diamonds mark held-out doses. The
four displayed genotype curves use O2 and 260 repressors per cell, where all
four required profiles were measured.

Panel A error bars are standard errors of replicate means. Panels C and D
propagate those SEMs in quadrature, which assumes the four profile estimates
are independent. When a condition has only one replicate, its sample standard
deviation is undefined; the current summary retains `NaN` in
`observed_std` but writes `0.0` in `observed_sem` for plotting. Treat that
value as “uncertainty not estimable,” not as evidence of zero uncertainty, and
inspect `n_replicates` in the exported CSV.

## Interpretation and limitations

This example is designed to support specific, modest claims:

- It demonstrates that NestyNet can fit one smooth mixed-input response surface
  to real genotype–environment measurements.
- It evaluates interpolation at entirely withheld dose conditions.
- It provides exact model sensitivities along continuous coordinates and
  well-defined finite contrasts along categorical coordinates.
- It exposes a data-driven interaction curve that can motivate a mechanistic
  follow-up.

It does **not** establish the following:

- **A mechanistic replacement for the MWC model.** The surrogate does not
  directly infer binding energies, allosteric constants, or molecular states.
- **Causal molecular epistasis.** Panel D is an interaction on the
  fold-change scale, not the free-energy interaction analyzed in the paper.
- **Generalization to unseen mutations.** Mutation names are categorical
  levels; no sequence or structural representation is present.
- **A complete factorial biological model.** The published experiment is
  sparse across operator, repressor abundance, and mutation combinations.
  Double mutants were measured at O2 and 260 repressors per cell, so
  predictions for unmeasured categorical combinations are not validated.
- **Calibrated predictive uncertainty.** Error bars describe replicate
  standard errors; the NestyNet curves are point estimates. Bootstrap or
  hierarchical refitting would be needed for model uncertainty.

These distinctions are useful scientifically: the surrogate can reveal where a
compact mechanistic model deserves closer inspection without being mistaken
for that mechanism.

## Code map

| File | Responsibility |
|---|---|
| `fetch_data.py` | Download the upstream CSV atomically and verify its checksum |
| `laci_data.py` | Validate rows, factorize mutations, transform coordinates, split doses, and summarize replicates |
| `fit_laci.py` | Build the encoder/model/optimizer, fit, evaluate, and generate artifacts |
| `test_laci_data.py` | Check mutation parsing, leakage-safe splitting, encoding, coordinate transforms, and genetic algebra |
| `README.md` | Scientific rationale, technical design, usage, and limitations |

Natural extensions include holding out an entire genotype profile while
retaining its component mutation states in other profiles, bootstrapping
biological replicates, comparing the surrogate directly with the mechanistic
MWC prediction, fitting a free-energy-transformed target, or using analytic
dose sensitivity to propose informative new IPTG conditions. Generalization to
a genuinely unseen mutation would first require sequence, structure, or other
transferable mutation features.

## Data and attribution

The data are from:

> Chure G, Razo-Mejia M, Belliveau NM, et al. (2019), “Predictive shifts in
> free energy couple mutations to their phenotypic consequences,” *PNAS*
> 116(37):18275–18284. DOI:
> [10.1073/pnas.1907869116](https://doi.org/10.1073/pnas.1907869116).

Primary resources:

- [interactive paper and data site](https://www.rpgroup.caltech.edu/mwc_mutants/)
- [authors' analysis repository](https://github.com/RPGroup-PBoC/mwc_mutants)
- [open-access paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6744869/)

Please retain the authors' attribution and inspect the upstream repository for
the applicable data/code licensing terms before redistributing the CSV.
