# Resume bullets and interview prep

Numbers below are from this repository's runs (see the README for how each was measured).

## Resume bullets (pick 4-5)

- Extended an open-source fraud-detection pipeline (XGBoost, FastAPI, Kafka) into a production-style system: calibrated model, cost-based threshold, Kafka consumer with SHAP explanations, MLflow registry, Prometheus/Grafana, Docker Compose. 617 passing tests.
- Replaced a drift rule that flagged 90% of no-drift 5,000-row windows with a PSI-plus-effect-size rule that flagged 0 of 100, and showed 0 of 5 flags on real held-out chunks.
- Designed gated retraining with a frozen evaluation set, a Bayesian promotion rule (P >= 0.95), atomic model publishing and hot reload without a restart; a demo run promoted a retrained model (PR-AUC 0.911 to 0.991 on a synthetic drifting stream) without restarting the consumer.
- Evaluated honestly on a time-split test set: PR-AUC 0.803 (95% CI 0.717-0.885), recall about 80%, precision about 68%, with the cost assumption and the post-hoc model selection disclosed in the README.
- Debugged a Kafka KRaft crash on Docker Desktop (unresolvable container hostname) from the stack trace, then added a mutation-tested static test so it cannot regress.

## Interview questions

**1. Why PR-AUC and a time split?** Fraud is 0.17% of rows, so accuracy and ROC-AUC hide failures; PR-AUC tracks precision at useful recall. A time split avoids training on the future.

**2. Your test PR-AUC has a wide interval. Why trust it at all?** I don't trust the point estimate: 74 frauds give about +-0.08. I report the interval, and the savings figure carries an explicit review-cost assumption.

**3. What did you get wrong, and how did you find out?** The first drift check ran on 586 rows and raised an alarm. I measured instead of assuming: windows of 5,000 rows and mid-file rows flagged too, so it was a real time shift in the data, but the 586-row check was also too small. I made checks wait for a full window.

**4. Why is out-of-fold scoring a bad drift reference?** Out-of-fold scores come from the fold models, not from the serving model, so their distribution differs from what the serving model produces: I measured a score PSI of 1.93 on data with no drift. A reference must be rows the serving model did not train on, scored by the serving model.

**5. How do you avoid a bad retrained model reaching production?** A gate (rows and frauds), a frozen evaluation set, a probabilistic comparison (P >= 0.95), a guard on the original test block, and the registry alias moving only after the file was published.

**6. What delivery guarantee does the consumer give?** At-least-once: flush, then commit. Duplicates are possible, nothing is lost silently, and failures go to a dead-letter topic with the payload.

**7. Why is SHAP off the scoring path?** About 18-20 ms per explanation: with SHAP, batch-100 throughput dropped 25% and batch-500 dropped 44%. A bounded queue keeps scoring fast and counts dropped explanations.

**8. Why one uvicorn worker per container?** Stats and the Prometheus registry live in the process; several workers would each report a fraction. Scale with replicas.

**9. What breaks if you deploy this on a free tier?** The API alone could run (once a model is baked in or downloaded; `models/` is not in the image). The streaming part needs a Kafka broker, Redis and a long-running process; I did not deploy it and say so.

**10. What would you do next?** Verify the full-window change in the Docker stack, run CI on GitHub, measure end-to-end latency through Kafka, replace the simulated card ids with a real entity key, and add authentication.
