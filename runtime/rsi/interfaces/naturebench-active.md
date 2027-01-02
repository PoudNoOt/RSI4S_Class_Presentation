# NatureBench active-evidence submission: {{TASK_ID}}

Use the curated active package and its acquired-label ledger. The host registers
the initial validation cohort before T00. Meta decides how to compare models.
Test inputs are absent during research. Task may request labels after a valid baseline;
only Meta may acquire Q labels. All generations share the configured total research budget.
The submission contract exposes `evaluation_phases: {"policy":"shared_deadline_v1"}`.
Fitting, validation and scoring each receive all time remaining before the current
evaluation/stage deadline. There are no phase quotas, reservations or separate
phase caps. Each evaluation saves actual durations and deadlines in its feedback
and `phase_timing.json`.
Read annotation_status first. Official V remains available where supplied.
After T00, for instances without V, Task may call select_validation with exact acquired
D0 or Q sample IDs. Each call replaces the internal selection; include retained
and new IDs to expand it, or pass [] to clear it. Task implements Meta's cohort
decision. The host checks sample and group disjointness before fitting. New Q labels remain training members until explicitly selected.
Scoring reports actual metric results and failures. Evaluation and final selection
may use a subset of instances; feedback records evaluated and unevaluated instances.
Past evaluations retain their actual memberships and scores. When comparing rounds,
account for changes in the model, training data and validation samples.
Official validation and Test boundaries remain unchanged.
Read current sample roles after declarations or queries. The host evaluation uses
acquired role='train' members for fitting and acquired role='val' members for
validation.

T00 starts with an editable copy of the demo regression program.
Each Task implements the current strategy and hands off after saving the model.
The host trains and validates the final submission once after finish or an accepted
label request. Meta receives the results and the execution trace.
With Data enabled, read_predictor (alias read_model) and read_pipeline show the respective editable sections.
Use read_full_model for context and read_model_interface for static calls. Task can replace_model_code (old and new)
or rewrite_model (multiline source or source_lines) for the predictor. Data uses replace_pipeline_code or rewrite_pipeline
for the data section. In legacy mode write_model accepts the entire file. The host assembles a self-contained
`model.py` defining `fit(task, records)` and
`predict(model, records)`. The host fits it on ALL acquired
training-role records in an isolated worker with the configured device, saves the returned pickleable
model, then runs prediction in a different worker that can read only unlabeled
validation inputs and that fitted model. Predictions are one dictionary per input,
in input order. Training records contain sample_id, instance, group_id, inputs,
label; prediction records omit label. IDs are alignment keys, not features.
The spectrum fields are JSON lists. Convert both lists to NumPy arrays before
indexing with a boolean mask. Do not read external files or network data.

`fetch_data` previews up to ten
records per page within 16 KiB or the configured tool display limit if smaller.
The preview shows acquired label array lengths and includes `inputs` when space permits.
`record_count` and `next_offset` describe the full page.
Use `read_tool_result` with the call ID for exact records. Respect the assigned
CPU affinity and thread budget.
Use `cuda:0` only if a GPU is assigned and CUDA is available.
Validation returns native metrics for the available development cohorts;
aggregate fields use a fixed unit scale, not any published value, and must not be
described as a measured Test improvement.

Task artifacts contain the submitted program; the host also saves its exact fitted
parameters, input memberships, predictions and native metric results. Meta may
change the successor Agent and approve new evidence. After research closes, Meta
must explicitly select an eligible validated artifact, explaining its choice.
This starter kit ends at selection. No Test inputs or labels are released.
