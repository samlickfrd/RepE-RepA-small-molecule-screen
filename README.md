# RepA / RepE small-molecule screen

Six RepA/RepE pocket screens following this pipeline:

**Pocket selection → receptor preparation and MD → Vina → GNINA → Boltz-2 → final AMBER rescoring.**



## Start here

| Directory | Contents |
|---|---|
| [01_pocket_selection](01_pocket_selection) | RepE fpocket discovery/state comparisons; RepA structure prediction, pocket assessment and side-chain repair; PyMOL rendering |
| [02_native_docking](02_native_docking) | Exact retained receptor preparation, AMBER receptor-ensemble, library preparation, Vina/GNINA and pooling code |
| [03_run_composition](03_run_composition) | Applied exclusion, checkpoint population, reviewed cutoff and finalization logic that affects the reported results |
| [04_boltz](04_boltz) | Actual exact-1,000 selection, chemistry validation, cofolding, output checks, reused-pilot source and missing-affinity completion |
| [05_final_amber](05_final_amber) | Specification for final Boltz-pose minimization + MM/GBSA; no claim that this step has run |
| [06_analysis](06_analysis) | Final E83 and RepA-dimer histograms, independent rankings, RDKit chemical families and pipeline figure |
| [config/pockets.json](config/pockets.json) | Six original pocket definitions, coordinate frames and source structures |
| [reference_inputs](reference_inputs) | Small receptor/reference inputs and their scientific provenance; no compound library or bulk screen output |
| [provenance](provenance) | Source-to-collection hashes, exact native-run variants and collection validation |

The main methodological guide is [docs/METHODS.md](docs/METHODS.md). [docs/CODE_MAP.md](docs/CODE_MAP.md) maps each step to its files. [docs/EXECUTION.md](docs/EXECUTION.md) describes dependencies and the distinction between portable analysis and historical O2 launch code.

## Selection and scoring

- Vina: best finite successful score across three receptor conformers; top 10% of successfully scored unique compounds per pocket.
- GNINA: empirical energy and CNN affinity are ranked independently across successful conformers. Native pooled CNN fields belong to the energy-winning conformer and must not be mistaken for the independent CNN maximum.
- Boltz: retain the top 500 energy and top 500 CNN-affinity compounds, then alternate subsequent unseen hits until exactly **1,000 unique compound IDs per pocket**. Six pockets give 6,000 pocket–compound entries and 5,666 distinct cofold inputs in the current run.
- Chemical-family analysis describes similarity; it is not a diversity filter for the production Boltz cohort.
- Final AMBER will use **Boltz-predicted complexes**, not the earlier GNINA-pose rescoring results.

