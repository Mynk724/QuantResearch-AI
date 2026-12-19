# QuantResearch AI — Live application and deployment

**[Open the public dashboard](https://mynk724.github.io/QuantResearch-AI/)** | **[Try the stock explorer](https://mynk724.github.io/QuantResearch-AI/#stock-explorer)**

## What the application does

QuantResearch AI is an end-to-end research prototype for Indian equities. It separates
frozen historical research, reference-only diagnostic outputs, and verified prospective
forecast registration. Interactive views cover data coverage, model comparisons,
individual equity research scores, target portfolio weights, and simulated monitoring.

### Try the explorer

1. Select **Historical reference**.
2. Search a ticker in the frozen 240-equity research universe (for example, RADICO.NS).
3. Inspect the research score, rank, optimizer classification, target weight,
   market regime, input lineage and 20-trading-session forecast horizon.
4. Use the screener's filters or switch to **Current verified** to inspect forecast availability.

A positive model target is a research optimizer output, not a personalized allocation
or buy/sell instruction. The forecast horizon is not a guaranteed return or mandatory
holding period. Portfolio volatility is a portfolio estimate, not individual-stock risk.

## Architecture

```mermaid
flowchart LR
  subgraph Private["Private Colab / Google Drive"]
    A[Market data and financial intelligence] --> B[Validation and frozen V1 inference]
    A --> C[V2 shadow evaluation]
    B --> D[Risk-optimized target portfolio]
    B --> E[Prospective forecast registry]
    E --> F[Simulated monitoring]
    D --> G[Verified public result exporter]
    C --> G
    F --> G
  end
  G --> H[Allowlisted static site bundle]
  H --> I[GitHub Pages - gh-pages]
  I --> J[Interactive public dashboard]
```

The public browser does not execute Python models, access private data, or place
orders. GitHub Pages serves static HTML, CSS, JavaScript and a verified output
snapshot. Refresh and publication are manually initiated in the existing private
Colab project. This remains an end-of-day research application, not an intraday feed.

## Audited release snapshot (2026-12-18 reference data)

| Metric | Value |
|---|---:|
| Searchable securities | 240 |
| Verified reference research scores | 228 |
| Optimizer candidates | 46 |
| Positive reference target weights | 29 |
| Negligible target weights | 17 |
| Ranked but outside optimizer set | 182 |
| Unavailable reference scores | 12 |
| Forecast horizon | 20 market sessions |
| Observed production coverage | 172/240 (228 required) |
| Prospective paper fills | 0 |

These are historical diagnostic outputs, not independently validated future returns.
V1 remains incumbent and V2 remains shadow-only. The last observed production
coverage gate failed; no current forecast is authorized. Some historical reference
inputs use an experimental bridge. Survivorship bias, complete corporate actions,
total-return benchmark and independent prospective performance remain open limitations.

## Deployment source and daily operation

The [source directory](source/) contains the exact verified D1–D5 deployment scripts
and D2/D5 daily entry points. The code assumes the original, already-restored private
Colab/Drive project and its frozen research artifacts. Fixed local-path references and
checksums are retained for source integrity; this is not a standalone reproducible
data/weight distribution.

The private-project operator runs the existing verified daily entry point after a
completed trading session (after 18:00 IST under the frozen protocol):

```python
import runpy

_ = runpy.run_path(
    "/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source/D5_daily.py",
    run_name="__main__"
)
```

The runner verifies frozen research inputs, refreshes permissible current data, and
exports a new public result bundle. It fails closed on insufficient data, and asks
for publication approval and a repository-scoped GitHub token when publishing.
Tokens are entered with hidden input and never written to files. Do not commit tokens,
raw vendor data, model binaries or private research caches.

Use the newest D5 daily workflow, not older D1–D4 publishing entry points, to preserve
the complete interactive explorer.

**Deployment branch:** [gh-pages](https://github.com/Mynk724/QuantResearch-AI/tree/gh-pages)  
**Audited deployment commit:** [`36dd38ba35d3444970df09b8902d6cad2f0e7e83`](https://github.com/Mynk724/QuantResearch-AI/tree/36dd38ba35d3444970df09b8902d6cad2f0e7e83)  
**Hosting:** GitHub Pages, zero additional hosting expenditure at the audited release.  
**Evidence:** [public_deployment_receipt.json](public_deployment_receipt.json) and [SHA256_manifest.json](SHA256_manifest.json).

Research and educational use only. No guaranteed returns, broker functionality, or
real-money trading. No unattended backend or independently proven profitability claim.
