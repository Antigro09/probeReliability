# When Intervention Scores Do Not Rank Probes

## Reproduce the analyses

In this repository, the two original supplements are already combined in this directory. Start in `reproducibility/eacl2027/`. If working from the original ZIPs instead, extract both into the same empty directory. Run these commands from that directory in a fresh Python 3.12 environment. We tested the analysis with Python 3.12.16. For a quick check, run the first three commands.

```sh
python -m pip install -r requirements.txt
python audit.py
python check_pairs.py
python data/audit/analyze_archives.py --bootstrap 10000 --out recheck
python strength.py
python paired.py
python figures.py
```

The analysis uses CPU only. No keys, checkpoints, or external datasets are needed after installing dependencies. On machines with many CPU cores, limiting BLAS to one thread can speed up the small linear algebra operations. The simulation commands regenerate the CSV files and figures in place. Make a copy first to retain the comparison files. Numerical libraries may affect the last few digits.

## What to compare

| Paper | Code and expected output |
|---|---|
| §2 | audit.py checks the within-column pairs of printed scores from Canby et al., Table 1, and Huang et al., Table 2. The tables were transcribed in column order with blanks omitted. |
| §3 and Table 1 | audit.py recomputes Table 1 from `data/phase1/records/*.jsonl` and reports the complete tie and aggregation checks. check_pairs.py verifies the 69 apparent hits, the duplicate MLP summaries, and the sensitivity to removing the entry labeled RLACE. |
| §4 | audit.py uses the stored paired edits for two sign tests, leave-one-model-out means and the bound on the gap. The shift is named AlterRep in the historical files. |
| §4.1 and Figure 1 | strength.py runs the eight radii using the same classifiers and inputs within each of 200 replicates. See replicates.csv and summary.csv. |
| §5 and Figure 2 | check_pairs.py prints both sets of denominators and the GPT-2 example. audit.py computes the share of global midrank variance within cells. figures.py draws both figures. |
| §6.1 | check_pairs.py selects the top 180 of 540 XOR fits by recovery before forming pairs. Only pairs from the same replicate and training agreement are compared. The validity battery and head-to-head results are in data/reported_code/results/ws5. |
| §6.2 | paired.py reruns the two counterfactual simulations with 2,400 total fits. See paired.csv and paired_summary.csv. |
| §7 and appendices | audit.py reports the stricter selection cutoffs. check_pairs.py verifies the task-specific architecture hits. Compare recheck/archive_analysis.json and recheck/phase2_inclusion_matrix.csv with the files under verification for the block resampling and full inclusion matrix. |

Console output from the first two checks is included in audit_output.txt and verification/check_pairs.txt. A few checks deliberately depend on the expected sample sizes and counts, so a changed input can trigger an assertion.

## Scope and provenance

The two protocols, candidate summaries, evaluator controls, manifests and synthetic outputs are historical records. Files under data/reported_code/src, scripts and configs document the earlier implementation. Requirements cover the analysis above only. The historical implementation retains the limitations discussed in the paper and is provided for inspection. The original hidden states, edited predictions and individual exclusion scores are unavailable. The simulations are follow-up analyses. They cannot replace the missing conditions of the registered experiments.

The JSONL field R_cand is the quantity called D_cand in the paper. R_v1_max and R_v1_mean summarize the fixed edits. The term gender refers to the Winogender-based task. data/phase2 and data/reported_code/results/benchmark_v2 contain the same candidate records under slightly different names. Use one copy for each calculation. Combining them would double the sample size. The same principle applies to the two copies of the paired control. Archived summary files can include earlier cell-level analyses. Section 7 reports the recomputed 10,000-draw model–task block intervals.

For double-blind review, local paths, revision identifiers and identifying references in comments or metadata have been removed or replaced. Revision aliases retain group membership. File hashes refer to the anonymized files. Model identifiers and public dataset references remain intact.
