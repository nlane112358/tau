# Tau Databento ingestion — v0.1 implementation

Status: initial source implementation, not yet compiled or tested against Databento.
Use a current stable Rust toolchain for the new crates; the existing core and Python
crate retain their original declared MSRV. The existing Cargo.lock is intentionally
retained but must be updated by Cargo; do not use --locked on the first build.
Review the dependency resolution and commit the updated lockfile. Run rustfmt before
CI (new code has not been rustfmt-checked in the authoring environment).

## Architecture and scope

- `tau-data`: feed identity, exclusive writer locks, atomic directory publication,
  checksums, manifest and checkpoint helpers; no provider dependency.
- `tau-databento`: official Databento Rust SDK 0.64.0, live and historical adapters.
- `tau-ingest`: three executables (`tau-ingest`, `tau-backfill`, `tau-verify`).
- Original numerical engine and Python bindings remain unchanged.

Two deliberately separate namespaces: `historical/<feed SHA256>/<UTC date>/` is the
research archive; `live/<feed SHA256>/session-<start wall clock ns>/` is provisional.
A feed identity includes dataset, schema, symbology and sorted symbols. Every
published directory contains `data.dbn.zst` and `manifest.json` (source, requested
interval, message count, termination reason, byte length, SHA-256). DBN metadata and
records are retained using the SDK; not a conversion to floating-point prices.
Only published directories should be consumed. `.partial-*` directories can contain
incomplete compressed files and are retained for diagnosis. Never train on them.

Historical UTC day windows are half-open and based on Databento's schema-specific
query timestamp (typically ts_recv), not necessarily the exchange's session date.
Historical downloads are staged, decoded/count-checked for errors, checksummed, fsynced
and renamed. Existing historical partitions are verified and skipped; they are never
silently overwritten. No automatic paid downloads. The budget check is based on the
provider quote, not a guaranteed billing cap. Fees for retries, failed downloads,
licensing, other invocations, and price changes are outside this check.
A successful download is not a proof of exchange-level completeness, correct
symbology or absence of provider data quality issues. Check data conditions, contract
rolls and source counts before research.

Live v1 supports trades and MBP-1. It closes and reopens the session at the configured
interval so each compressed file contains the initial DBN metadata and symbol mapping
messages. Each reconnect requests a conservative overlap from the last successfully
rotated session's start (not a claim of exact event-level recovery). This intentionally
duplicates observations across sessions. A disconnected or interrupted session never
advances the checkpoint. Initial checkpoint is written before connecting. Replay is
clamped to 23 hours; older gaps require historical backfill. Systemd restarts a crashed
process; connection errors use a 2–60s backoff. The current segment may be lost on a
hard crash, but preceding published partitions remain intact. The recorder requires a provider replay-complete message before advancing the
checkpoint on scheduled rotation. Exchange sequence gaps, source event identity
deduplication and provider data-quality conditions are not independently validated. A live segment is never promoted to
historical automatically. Local receipt timestamps and Parquet conversion are not
implemented. No trade execution, no data deletion, no offsite backup yet.

## Build and verify locally

```sh
cargo fmt --all
cargo check --workspace --all-targets
cargo test -p tau-data -p tau-databento -p tau-ingest
cargo build --release -p tau-ingest --bins
```

Example config `configs/databento.toml` defaults to CME MBP-1 and volume-ranked
continuous symbols ES, NQ, GC, CL. Use raw contract symbols with `stype = "raw_symbol"`
if exact contract tracking is preferred. Continuous subscriptions remap at session
reconnect; use actual instrument IDs and mapping metadata rather than treating rolled
contracts as a single executable instrument. For a local test, copy the config and
change `archive` to a writable absolute path. Never put credentials in TOML or Git.
Load your API key into the shell without including it in shell history:

```bash
read -rsp 'Databento API key: ' DATABENTO_API_KEY; echo
export DATABENTO_API_KEY
```

Quote a small historical range first (example dates, change as desired):

```sh
target/release/tau-backfill --config configs/databento.local.toml --start 2025-01-06 --end 2025-01-07
```

Explicitly permit up to $5 in quoted charges for missing partitions:

```sh
target/release/tau-backfill --config configs/databento.local.toml --start 2025-01-06 --end 2025-01-07 --download --max-cost-usd 5
```

Then `tau-verify /path/to/archive/historical/<feed-id>/2025-01-06` checks the manifest
and hash, not data quality. Use Databento's DBN reader/CLI for direct analysis.
Run the live recorder with `target/release/tau-ingest --config configs/databento.local.toml`
only if your live subscription and non-display usage permissions allow it.

## VPS installation (Ubuntu/Debian with systemd)

Build on the target Linux architecture (or a compatible builder). Use a dedicated
volume, UTC/NTP time sync, firewall, automatic security updates and restricted SSH.

```sh
cargo build --release -p tau-ingest --bins
sudo bash deploy/systemd/install.sh
sudoedit /etc/tau/databento.env
sudoedit /etc/tau/databento.toml
sudo systemctl enable --now tau-ingest
sudo systemctl status tau-ingest
sudo journalctl -u tau-ingest -f
```

The installer does not start the service or overwrite existing credentials/config.
To run historical downloads on VPS with the same uid and credentials without exposing
secrets in process args, use a transient systemd unit:

```sh
sudo systemd-run --wait --pipe --collect --property=User=tau --property=Group=tau \
  --property=EnvironmentFile=/etc/tau/databento.env \
  /usr/local/bin/tau-backfill --config /etc/tau/databento.toml \
  --start 2025-01-06 --end 2025-01-07
```

Add `--download --max-cost-usd 5` only after reviewing the estimate. For a recurring
historical archive, schedule bounded day ranges with the same quote gate; no paid timer
is enabled by default. Backfill missing dates explicitly after outages. Do not store
API keys in command arguments or publish proprietary data.

## Before leaving unattended

- Confirm licence covers VPS storage, retention, training and backups; verify API access.
- Verify live subscription and expected records with a one-symbol trial.
- Inspect logs, session termination reasons, and available storage (`df -h`). Set up
  offsite checksummed backups and external alerts for stale captures, repeated restarts,
  low disk space and server outage. These services are not included in v0.1.
- Test SIGTERM, SIGKILL, reboot and network interruption; compare replay against
  historical data. Test with market closed and on contract rollover days.
- Test storage write failures and corruption. Review partial directories manually.
- Before using for ML/backtests, build a canonical replay iterator, point-in-time
  contract mapping, schema/version checks, time-aware splitting and cost-aware fills.

Official SDK: https://docs.rs/databento/ and https://github.com/databento/databento-rs

### Optional daily historical sync (paid; disabled by default)

After checking estimates and agreeing to recurring charges, create the root-owned
`/etc/tau/history-budget.env` with `TAU_HISTORY_MAX_COST_USD=5` (example cap on the
quoted total for each run, not a monthly or actual billing cap). Then enable:

```sh
sudo chmod 0600 /etc/tau/history-budget.env
sudo systemctl enable --now tau-history-sync.timer
systemctl list-timers tau-history-sync.timer
sudo journalctl -u tau-history-sync.service
```

The timer requests missing UTC days in a seven-day rolling lookback ending two
days before today. It runs at 06:00 UTC, with jitter; if the quote exceeds the budget,
no downloads are attempted. Disable with `sudo systemctl disable --now tau-history-sync.timer`.
This does not catch outages longer than the lookback. No automated retries for paid
requests within a run; failed requests may incur charges.
