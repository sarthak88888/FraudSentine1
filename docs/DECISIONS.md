# Architecture decision log

Each entry: what was decided, why, and what it costs. Numbers are the ones in the README.

**1. Split by time, not at random.** Earliest 80% for development, latest 20% for test. Fraud patterns change over time; a random split would leak the future into training. Cost: only 74 test frauds, so the PR-AUC interval is wide (about +-0.08).

**2. PR-AUC is the primary metric; select by the one-standard-error rule.** With 0.17% positives, accuracy and ROC-AUC flatter every model. The simplest model within one standard error of the best CV score wins. The rule was chosen after seeing the results, which the README discloses.

**3. One calibrated threshold, stored in the bundle.** Sigmoid calibration, then a threshold from a cost model (assumed review cost 5, so savings are labelled as assumption-dependent). LOW below it, MEDIUM at or above, HIGH at or above max(0.5, threshold). The API and the consumer read the same threshold from the same file, so they cannot disagree.

**4. The bundle carries the drift reference.** The reference is made of rows the serving model did *not* train on, scored by the serving model: the held-out test block for a new model, the frozen evaluation set for a retrained one. Out-of-fold scores were rejected (measured score PSI 1.93 on data with no drift) and so were in-sample scores. Cost: a model and its reference must always be swapped together, which the bundle enforces.

**5. Drift rule: PSI and effect size, plus counts.** A feature drifts only if PSI >= 0.2 *and* Wasserstein-1 / reference-std >= 0.1; a window drifts on >= 3 features, a score PSI >= 0.2, or a significant alert-rate change. The original rule flagged about 92-100% of everything; this one had 0/100 false alarms on synthetic no-drift windows. Cost: a single extreme outlier is not flagged, by design.

**6. Performance is judged only with enough labelled frauds.** "Degraded" requires the live PR-AUC interval to sit entirely below the reference interval with >= 30 labelled frauds; with fewer, the report says it did not evaluate. Cost: slow to react when labels are scarce.

**7. Check only full windows.** The first version evaluated any window of >= 500 rows, and a 586-row slice both reported drift and launched a retrain that the gate then skipped, starting the 3,600 s cooldown. The minimum now equals the window size, and the consumer refuses to start if the minimum exceeds the window. Cost: detection waits for 5,000 rows. This change is covered by tests but not yet verified in the Docker stack.

**8. Retraining is a separate process, behind a gate and a guard.** Its own process and lock mean a long fit cannot stall scoring and two retrains cannot overlap. Gate: 2,000 labelled rows and 40 frauds. The newest 35% of recent rows is a frozen evaluation set, never trained on. Promote only if P(candidate better) >= 0.95, the difference is positive, and the original test PR-AUC is not more than 0.05 below the champion's. Costs: the guard can refuse a far-better candidate under strong drift (it stays registered for review), and reusing the test block as a guard ends its "touched once" status.

**9. Publish the file first, then move the registry alias.** The bundle is written atomically; the MLflow alias `champion` moves only afterwards, so a crash can never leave the registry pointing at a file that does not exist. On Windows, replacing a file that the consumer has open raises `PermissionError`, so publishing retries (measured: 6 blocked attempts, success on the 7th, 1.51 s).

**10. Streaming: at-least-once, dead letters, bounded explanations.** Flush, then commit, so a crash re-delivers rather than loses; consumers must tolerate duplicates. A message that cannot be processed goes to `transactions_dlq` with its payload base64-encoded. SHAP costs 17.6-20.6 ms per explanation, so it runs on a bounded queue off the scoring path; drops are counted and exported.

**11. Metrics: one registry per component, low-cardinality labels only.** The API labels requests by route template (unknown paths become `unmatched`), never by raw URL or transaction id. One uvicorn worker per container, because in-process stats and the registry are per process; scale with replicas.

**12. Kafka listeners and hostname.** Containers use `kafka:29092`, the host uses `localhost:9092`. The broker needs a fixed hostname and a named controller host: with the random container-id hostname it crashed with `UnknownHostException` on Docker Desktop. A static test pins this.

**13. Honest tests for the deployment files.** Static tests check the wiring that breaks silently (ports, hostnames, metric names used by the dashboard, Makefile flags). Each was mutation-checked. They prove consistency, not that the stack runs; that was verified by running it.
