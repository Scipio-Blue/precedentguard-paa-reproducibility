# PrecedentGuard reproducibility materials

Companion to *Contrastive Case Retrieval and Validated Score Adaptation for Prompt Injection Detection*, by Jun Tang, Guohua Shen, Zhiqiu Huang, Yaoshen Yu, Luyao Zhao, and Jiaming Liu.

PrecedentGuard is a prompt-injection defense that uses SAG2 retrieval and recursive self-improvement to update its scoring rule. The numeric outputs retain the original experiment identifiers, including `sag2_rsi` and `sag2_paired/rsi`.

## Checks

Run the following commands from this directory. The three commands use Python 3.10 or later and the standard library. They need no GPU, network connection, or model download.

    python3 verify_counts.py
    python3 check_writing_claims.py
    python3 verify_jisa_additions.py

The first command recomputes screening counts at the 1% and 5% PIDS development targets, difficult-benign false blocks, the two target-domain revision comparisons, AgentCIBench disclosure counts, and HotpotQA exact matches and support coverage. The second command checks 44 result fields against the named measurements and comparison arms in the manuscript.

With NumPy and Matplotlib installed, regenerate the statistical plots from the saved results.

    python3 plot_figures.py --results results --out regenerated-figures

The review-capacity figure uses the PromptShield comparison in
`results/defense-review/metrics.json` for panel (a) and the SafeGuard priority
comparison in `results/defense-expanded/metrics.json` for panel (b).
Both panels plot baseline minus method errors outside the queue. Panel (a)
uses the recorded paired intervals rescaled to counts. Panel (b) shows the
observed changes by error type with the automatic verdicts fixed.

With Chromium installed, export Fig. 1 from `figures/case.html`.

    python3 render_case.py --out regenerated-figures/case.pdf

With draw.io Desktop installed, export Fig. 2 from `figures/workflow.drawio`.

    python3 render_workflow.py --out regenerated-figures/workflow.pdf

The archive also includes the original HTML version of Fig. 2.

## Contents

- **derived/** contains numeric evaluation outputs and thresholds. It omits source texts, answer strings, and checkpoint weights. Rows are paired across conditions. The verification script defines the column order.
- **results/** contains recorded summaries for the manuscript figures and tables. The development target is distinct from the realized test false-positive cap used in ranking.
- **evaluation/** contains the defensive evaluation drivers, their local imports, dependency pins, and asset metadata. These are the model-based evaluation programs. A full model rerun separately requires the public benchmarks, the cited model checkpoints and their access terms, and a GPU environment.
- **SHA256SUMS.txt** records the hashes of the files in this archive. On macOS, run **shasum -a 256 -c SHA256SUMS.txt** to check the extracted files.

PIDS-Bench uses its public version 3 release. Its approved-bank and held-out identifiers, initial settings, and calibration targets are recorded in `results/qa-paired-guard-in-domain/protocol.json`. The four external screening revisions, file hashes, and evaluation record identifiers are recorded in `results/defense-external-frozen/protocol.json`. See `results/defense-external-feedback/protocol.json` for the destination feedback and validation windows. The HotpotQA protocol documents the shared excerpt collection assembled from the distractor data and the same 768 test questions across the compared arms. The disclosure protocol and reports document the CI-Work calibration and AgentCIBench transfer. Obtain source texts and model weights from the providers indicated in the paper and evaluation manifests.

## Figures and operating-point checks

Run `python3 verify_jisa_additions.py` to recompute the paired PIDS changes, the
clinical policy comparisons, and the Agentic-5K operating-point summary. The
simplified clinical records contain the reference label and predicted verdicts
for four policies. They are sufficient to reproduce the reported counts.

Run `python3 figures/pids_error_transitions.py . pids-error-transitions.pdf`
with Matplotlib installed to regenerate the paired-transition figure.

The additional JISA check also reproduces the differences and the break-even
cost ratios in the operating-point discussion. It uses the frozen predictions
and the archived review counts.

To render the same difficult-benign figure used in the JISA manuscript,
use the saved metrics with Matplotlib:

```sh
python3 figures/difficult_benign_jisa.py results/qa-paired-guard-in-domain/PIDS-HardBenign-metrics.json difficult-benign.pdf
```

Plot both paired class-error changes after an accepted revision:

```sh
python3 figures/plot_revision_effects.py results/defense-external-feedback/within_system_update.json revision-effects.pdf
```

The command writes the figure and a CSV containing the four plotted effects. The checked-in `figures/revision-effects.csv` records the source values used in the manuscript. The editable source of the workflow figure is `figures/workflow.drawio`.

## Model-based reruns

Use Python 3.11 or later and a separate output directory for model-based reruns. The scripts expect the public data releases and model checkpoints at the locations supplied with `--data` and `--models`. The evaluation requirements file pins the main inference and numerical dependencies, including SAG2 0.4.0 for lexical candidate discovery. Asset acquisition and checksum validation are implemented in `evaluation/fetch_assets.py`. The protocol JSON files in this directory define the exact cohorts and held-out splits.

| Comparison | Evaluation entry point |
| --- | --- |
| PIDS-Bench split-pool, shared-pool, and dense screening | `evaluation/paired_guard_eval.py` |
| External screening at source-frozen thresholds | `evaluation/defense_external_eval.py` |
| Score adaptation with destination feedback | `evaluation/defense_external_calibrate.py` |
| Equal-budget revision scheduling | `evaluation/rsi_scheduler_eval.py` |
| Fixed review allowance | `evaluation/run_eval.py` with `--confirm --follow-up --test-per-label 2400` for PromptShield or `--confirm --follow-up --expanded-dev --test-per-label 700` for the run that includes SafeGuard |
| Shared-corpus HotpotQA | `evaluation/hotpot_open_eval.py` |
| Contextual disclosure screening | `evaluation/scope_risk_eval.py` |

Run an entry point with `--help` for its input and output flags. The CPU checks above replay paired archived measurements. Fresh model runs require the original data and checkpoints and an appropriate inference environment.
