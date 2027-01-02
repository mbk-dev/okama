# Okama and okama-API data loading implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal** — Reduce the time and traffic required to obtain usable financial results while preserving the public Python interface and the existing HTTP contract.

**Architecture** — Keep single-asset loading and the shared list loader as separate consumers of one transport and decoding layer. Add a versioned batch endpoint with metadata, optional history bounds and independent time series. Measure columnar JSON and Arrow IPC against corrected CSV before selecting defaults.

**Tech stack** — Python, pandas, NumPy, requests, PyArrow, pytest, FastAPI and PostgreSQL.

**Spec** — [Acceptance contract](#acceptance-contract) and [public workflows](#public-workflows) below. This proposal extends [scoped request reuse](../../performance/api-request-scope.md) and [the CSV study](../../../analytics/benchmark_csv_batch.md). All tasks below are pending. Paths prefixed with `API/` belong to `mbk-dev/okama-API`. Other paths belong to `mbk-dev/okama`.

Track the [library epic](https://github.com/mbk-dev/okama/issues/339) and its four stages in GitHub. The service tracker links each server deliverable to its library counterpart.

## Global constraints

- Support the library's Python 3.11–3.14 matrix and pandas 2.x/3.x. Use the server's own environment and test policy. Keep existing endpoints, constructor defaults, error precedence, warning categories and independent mutable outputs.
- Preserve the API's four-decimal CSV semantics, including rounding boundaries and signed zero. Compare against actual serialized values. Full precision would be a separate contract.
- Preserve individual calendars through decoding. Distinguish absent observations, explicit missing values, empty histories and unknown symbols. Apply the common window only where the current consumer does.
- Keep existing retry, TLS, timeout and freshness behavior by default. Avoid caching malformed data or failures. Never silently replay a failed batch against all individual endpoints.
- Use TDD for each executable change. Run the named test before and after the change, record the expected failure and passing result, then run adjacent regressions and both Ruff checks. Commit each reviewed task separately in its owning repository.

## Review focus

1. A real monthly response can silently bypass the optimized parser even when every value matches.
2. A short requested window can hide earlier returns. Classifier inception dates can differ from the first valid return.
3. A union calendar can invent observations for gaps, later listings and delayed inflation.
4. A failed currency or date reload can leave stale portfolio, DCF or frontier results.
5. A warm cache or an already solved frontier can make a network benchmark appear faster.

## Acceptance contract

The HTTP API serves independent clients including spreadsheets, scripts and older library releases. Keep every existing route and response format available without client changes. Restrict new representations and negotiation to explicit use of the versioned endpoint. Do not change defaults based on user agent, omitted headers or wildcard `Accept`. No legacy retirement is planned.

Before server changes, freeze the supported routes on a fixed snapshot. Compare baseline and candidate directly over HTTP without importing okama, including Excel Power Query imports, ordinary downloads, JSON consumers and plain-text live prices. Preserve methods, paths, query defaults, redirects, error priority, status codes, MIME types, encoding, filenames, CSV bytes, JSON fields and types. Include daily and monthly dates, empty responses and unsupported symbols. Block rollout on any unexplained difference and repeat after deployment and rollback.

Every change affecting loading requires a test from the public constructor through HTTP, server validation, source selection, serialization, decoding and assembly to the public result. Use a real FastAPI instance with controlled data for repeatable integration. Also run a bounded read-only smoke test against the deployed version before declaring live compatibility. Record both revisions, endpoint, request parameters, response format and outcome. An unavailable service leaves live verification pending.

Replay captured HTTP bytes in ordinary offline CI. Preserve the wire format, casing, line endings, precision and missing values. Record source, capture date and digest. Compare schema and semantics on refresh, allowing legitimate data revisions. Never regenerate expected fixtures with the candidate serializer.

For each optimization prove both output parity and path selection. Force the fallback once as a negative control and confirm the fast-path test fails. Test supported fallback inputs separately. Record the before/after distribution, traffic and resource cost for the public workflow. Synthetic microbenchmarks may explain an effect but cannot establish user-visible improvement.

## Public workflows

| Entry point and implementation | Exercise | Required evidence |
|---|---|---|
| `Asset` in `okama/asset.py` | One symbol, partial window, then lazy price, adjusted close, dividends and NAV calls where supported | Metadata, monthly `ror`, first/last dates, daily versus monthly index, distributions and missing-history behavior. Count lazy traffic separately. |
| `AssetList` in `okama/common/make_asset_list.py` and `okama/asset_list.py` | Strings, ready objects, mixed/custom assets, USD and RUB, FX conversion, inflation on/off, then both history-bound properties | Per-member Series and aligned `assets_ror`, exact labels and order, common window, missing periods, first error in input order. No full-history download solely for known bounds. |
| `Portfolio` in `okama/portfolios/core.py` and `history.py` | Construct with fixed weights and symbol, compute `ror`, `get_cagr()` and `risk_annual`. Change dates and currency, call `with_inflation(True)` on a nominal portfolio and `with_inflation(False)` on the returned portfolio, reload a nested portfolio | Compare with fresh construction. Preserve weights, rebalancing and DCF settings. Invalidate derived results on success, preserve prior state on failure. Turning inflation off requires no download. |
| `EfficientFrontier` in `okama/frontier/multi_period.py` | Build from tickers and ready assets. Evaluate annual rebalancing, bounds and `ef_points` twice | Compare inputs, point order, weights, risk and CAGR. Record construction, first solve and repeated access separately. No member downloads during the solve. |
| `EfficientFrontierSingle` in `okama/frontier/single_period.py` | Repeat with the single-period model, including `optimize_return()` | Compare against its own baseline, including constraints and short-history errors. No unexpected requests during optimization. |

Include a cross-class regression inside `okama.data_request_scope()`. Construct a frontier, pass `list(frontier.asset_obj_dict.values())` to `Portfolio`, and compare with a portfolio built from tickers over the same window. Assert zero repeat requests for those members. Account separately for currency and inflation requests with different ranges.

## Wave 1 — Restore representative coverage

- [ ] Establish the independent HTTP compatibility suite in `API/tests/api_contract_cases.py` and `API/tests/test_fastapi_market_data.py`. Run it for every later server change, including caching and compression. Retain an unchanged spreadsheet import and a standalone HTTP client as release checks.

### 1. Correct the monthly CSV path in the library

- [ ] Address [the monthly CSV fallback](https://github.com/mbk-dev/okama/issues/323) identified after [the original batching change](https://github.com/mbk-dev/okama/issues/316). Compare real response bytes with the synthetic inputs described in `analytics/benchmark_csv_batch.md`. Track live performance separately.
- [ ] Capture a small monthly response from `/api/ts/ror/SPY.US?period=M&first_date=2020-01-01&last_date=2020-05-31` and a second symbol under `tests/fixtures/api/`. Include the lowercase `date` header and `YYYY-MM` values. Preserve existing daily fixtures.
- [ ] Add `test_real_monthly_csv_uses_batch` in `tests/test_api_request_scope.py`. Replay the bytes through `AssetList`, spy on real parser calls and check that compatible members share a parse. Exclude the separately loaded base currency from the count. Compare every Series with independent decoding.
- [ ] Run `uv run pytest -q tests/test_api_request_scope.py -k real_monthly_csv`. Expect a path-selection failure on the old implementation. Update `QueryData._monthly_batch` and CSV dispatch in `okama/api/data_queries.py`. Keep bounded batches and safe handling of quoted, malformed, empty and nonstandard inputs.
- [ ] Rerun the test, `tests/test_asset.py` and the full request-scope module. Extend `analytics/benchmark_csv_batch.py` to replay captured bytes alongside generated cases. Verify the optimized route on a real request before closing the correction.

### 2. Establish cross-repository coverage and measurements

- [ ] Add one test per behavior in `tests/integration/test_data_loading.py` for every row above. Start with the cross-class regression and the forced-fallback control. Add a transport recorder that observes the real calls without changing their results.
- [ ] Extend `analytics/benchmark_api_request_scope.py` and `analytics/benchmark_frontier_workflow.py`. Report requests by endpoint, bytes on the wire and decoded, retries, batch size, cache hits, parser route, fallback reason, server source time, decoding, assembly and first computation. Keep optional diagnostics off by default. Identify unavailable metrics explicitly.
- [ ] Compare fresh and repeated calls separately for 1, 3 and 32 symbols where valid. Use liquid and sparse histories, fixed dates and a pinned data snapshot. Warm up, alternate baseline and candidate, report sample count, median, range, peak memory and failures. Keep live observations separate from controlled timing. Compare raw frames exactly and solver outputs with existing documented tolerances.
- [ ] Add `.github/workflows/data-loading.yml` and a matching API workflow. On either repository's relevant PRs run the candidate against its pinned counterpart and the supported older contract. Run scheduled live smoke tests nightly with request limits. Publish diagnostics for drift or outages. Block regressions on deterministic checks and request counts. Establish timing budgets from repeated controlled runs before enforcing them.

## Wave 2 — Reduce requests and backend work

### 3. Return trustworthy history bounds

- [ ] In `API/tests/test_fastapi_time_series.py` and `tests/integration/test_data_loading.py`, compare a bounded query with a complete reference for each source. Cover missing first prices, FX, inflation and the shift needed to compute the first return.
- [ ] Add optional `first_return` and `last_return` for monthly returns and equivalent observation bounds for macro series. Use verified source coverage or a cached index. Mark unknown bounds explicitly. Avoid fetching full upstream history on every bounded request.
- [ ] Update `ListMaker._load_history_dates` to fetch only unresolved bounds on demand. Verify repeated property reads add no requests and older servers still work.

### 4. Batch metadata and histories on the server

- [ ] Define `POST /api/v2/history` in `API/api/contracts/history.py` and `API/api_fastapi/routers/history.py`. Register it in `API/api_fastapi/app.py`. Start with ordered symbols, period, dates, requested fields, metadata and bounds. Return one result or typed error per input position, including duplicate symbols. Preserve all v1 routes.
- [ ] Add `API/tests/test_fastapi_history.py` for invalid inputs, mixed success, unknown symbols, unavailable providers and calendar gaps. Compare each item with its v1 equivalent. Verify OpenAPI and English/Russian documentation.
- [ ] Reuse existing resolution and transformations from `API/api/models/ts_model.py`. Batch classifier and compatible history reads in `API/okama_db/sql.py`. Compare vectorized date conversion with current behavior. Bound provider concurrency, request size and response size. Measure SQL calls and upstream requests separately from client traffic.

### 5. Integrate all public consumers

- [ ] Add a binary-capable transport alongside `API.connect` in `okama/api/api_methods.py`. Decode ordered results in `okama/api/data_queries.py`. Keep a single-symbol route for `Asset` and shared batching through `_load_symbols` and `ListMaker`. Avoid separate loaders in portfolio and frontier classes.
- [ ] Test old-client/new-server, new-client/old-server and new/new combinations. Permit fallback on confirmed lack of support. Surface malformed responses, timeouts and per-symbol errors. Test FX, macro and custom-asset routing independently.
- [ ] Run the entire public workflow matrix. Compare v1 and v2 for the same snapshot and prove fewer HTTP calls without increased provider traffic or changes to financial results.

## Wave 3 — Select the wire format

- [ ] Implement columnar JSON first, then Arrow IPC using `application/vnd.apache.arrow.stream` and HTTP `Accept` negotiation. Add PyArrow to the server through its dependency workflow. Keep CSV available. Test content type, schema version and truncated bodies in both repositories.
- [ ] Encode monthly ordinals with an explicit epoch and frequency. Preserve independent calendars, validity and per-symbol metadata. Test disjoint histories, negative zero, rounding ties, nulls and duplicate inputs against v1.
- [ ] Compare corrected CSV, batched CSV, JSON and Arrow on the same snapshot. Measure plain and gzip responses plus Arrow Zstd, without double compression. Evaluate HTTP/2 separately. Select defaults by public latency, CPU, peak memory and bytes for small and large requests. Retain v1 when gains are inconclusive.

## Wave 4 — Reuse data safely and roll out

- [ ] Test bounded server caching of normalized series with source-specific invalidation. Introduce validators for appropriate GET resources. Verify revised prices, splits and late dividends invalidate affected returns.
- [ ] Extend `okama/api/request_scope.py` with opt-in history reuse only after freshness tests pass. Separate keys by origin, version, symbol, field, period and window. Check mutation isolation, failed responses, scope exit and concurrent sessions.
- [ ] Evaluate an optional Parquet cache and incremental refresh against complete reloads. Reject stale revisions and cross-origin reuse. Leave persistent caching off by default until correction and eviction tests pass.
- [ ] Release server support first. Run the nightly matrix and compare cold and warm public workflows. Enable the new client transport by explicit opt-in, retain a v1 switch and verify rollback without changing existing clients. Record both SHAs, benchmark commands and artifacts, remaining omissions and the post-deployment result for each class before claiming a speedup.
