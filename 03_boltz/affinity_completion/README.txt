Missing-only Boltz affinity recovery, 2026-12-14

The installed Boltz affinity input filter retains structure-only records
when mixed with affinity-enabled records. Structure-only records have no
pre_affinity NPZ, so the affinity DataLoader can abort partway through a
five-input batch. The original wrapper already retained every complete
prediction it could validate. This tool does not modify the installed
Boltz code, original worker scripts/plans, model weights, molecule selection,
or running jobs. It installs no global recovery supervisor.

ON O2:
  python3 "$HOME/boltz_affinity_tail_tool/recover.py" launch

The CPU audit waits after original report job 62667568 when it is still
live. If that job has finished, it verifies all original stage jobs are
inactive. It checks all original completed-result archives and preserves
their markers. It adopts complete raw predictions that were interrupted
before being committed, without a GPU calculation.

For remaining cases, it reuses all three saved structures and their exact
processed molecular inputs when the original full-precision pre_affinity
intermediate matches model 0 to PDB rounding. The recovery copy contains
exactly ONE affinity-enabled record, preventing the mixed-input failure.
The original Boltz CLI detects the existing complete prediction folder and
skips structure prediction. Input/structure checksums must be unchanged
after affinity prediction. This path was tested against the installed
process_inputs and structure/affinity filter implementations.

Only genuinely incomplete inputs without a fully reusable complex are
cofolded again, one input at a time, with the original model, sequence,
chemistry, alignment, seed and three-sample settings. Raw source files are
retained. A real single-input GPU recovery canary must commit a validated
result before the remaining finite array is submitted. Maximum two recovery
GPUs, after the original jobs finish. GPU tasks request three hours each.

No cohort is reduced and no molecule exclusions are added. Valid results
are committed to the original run's results folder under its task locks;
already completed results are never overwritten. An updated source report
composes all original and recovered results. Its previous summary is saved
in the recovery folder first. Final AMBER is not launched by this tool.

Durable recovery records:
  /home/sac2948/screen_boltz_affinity_tail_20261214
Scratch recovery attempts:
  /n/scratch/users/s/sac2948/screen_boltz_affinity_tail_20261214

ON O2:
  python3 "$HOME/boltz_affinity_tail_tool/recover.py" status

Local tests use real saved molecular inputs and a full-precision Boltz
intermediate, and reproduce the installed mixed-batch filtering bug.
Fixture model-0 files are duplicated only inside temporary unit-test
folders to exercise three-file copy logic; they are not new predictions.
A new real O2 recovery canary remains required before array submission.
