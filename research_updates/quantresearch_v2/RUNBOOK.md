# Operating the project

The existing restored Colab runtime is required. Mount Drive and confirm the original DuckDB and frozen V1 model are present; use the existing selective restore if a new runtime lost those files. Do not reinstall or rerun historical research simply to refresh signals.

After 18:00 Asia/Kolkata on an actual completed market session, run:

```python
import runpy
_ = runpy.run_path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source/PR9_daily.py", run_name="__main__")
```

A waiting status on an ineligible session is expected. No incomplete data, stale provider price substitutes, historical signal registration or real-money orders. If coverage is below 228/240, the incumbent abstains from new signals. V2 remains shadow-only. The runner checks hashes, refreshes eligible market data, verifies new financial intelligence records, updates the paper ledger, and checks frozen prospective windows.

The workflow is manual and requires a running Colab session; no autonomous hosted scheduler is included. The fixed prospective economic window starts after the first registered, post-freeze rebalance and includes blocked executions. Price-index-relative metrics are diagnostic until a verified total-return benchmark exists.

The original data, database, models, source cache and checkpoint archives remain private in existing Drive storage. See lineage_manifest.json for the selected input hashes; exact reconstruction requires those matching artifacts. Never paste credentials into notebooks or the public repository. The release deliberately excludes raw financial data, pretrained weights, individual predictions, local caches and personal information.
