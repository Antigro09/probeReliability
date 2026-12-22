# Anonymous data supplement

Extract EACL2027_Data.zip and EACL2027_Software.zip into the same directory. See README.md from the software archive for commands. The data archive contains the following records.

- data/phase1/records holds the original plan and 5,400 candidate records across 90 cells.
- data/phase2 holds the second plan and 3,360 retained candidates across 56 cells.
- data/controls contains the paired comparison of scoring evaluators.
- data/reported_code/results contains historical outputs from the paired control, synthetic validation, and Phase 2. The Phase 2 JSONL records and paired control duplicate the corresponding files above. Never pool the two copies.
- verification contains the recomputed analysis, inclusion matrix and follow-up checks. The CSV files at the top level hold the post hoc simulations.

The archive contains derived measurements. It excludes source sentences, checkpoint weights and hidden states. Local file paths and identifying revision metadata have been anonymized. The historical fields R_cand and R_v1_max denote the probe-specific score and the fixed maximum, respectively.
