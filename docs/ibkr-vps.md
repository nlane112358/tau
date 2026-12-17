# IBKR paper VPS: deployment and broker integration foundation

This is a **read-only paper deployment**, not a live execution backend. The
existing `tau::runtime` models atomic simulated baskets and `Outcome`; IBKR
reports asynchronous partial fills, commissions and account state. Treating a
submitted order as filled or deriving cash from an incomplete snapshot would
break that contract. There is no `tau-ml`, Burn model or production strategy in
this checkout. The two binaries below collect market observations and monitor
broker state; neither places/cancels an order. The research workspace and its
existing Cargo.lock remain unchanged. The new crate is an independent workspace
under `crates/tau-ibkr` so its dependencies do not disturb locked research CI.

## 1. Prerequisites and secure deployment

Use an x86-64 Linux VPS with Docker Engine >= 28 (older Docker versions had
localhost-publish exposure issues), Compose v2, synchronized UTC clock, NVMe
and a current stable Rust toolchain. Keep only SSH reachable in the VPS provider
firewall; do not permit 4001/4002/5900/9000/9009/8812 from outside. Docker may
bypass ordinary host firewall rules. Do not put untrusted processes/containers
on this host or its gateway network. Loopback is not per-user authorization.
Use a dedicated IBKR username and confirm paper permissions, market data
sharing/entitlements and the exact DU account in the portal. Do not assume a
second username inherits subscriptions. Verify current charges and limits with
IBKR. Use only permitted market data storage/retention and redistribution.

```sh
cp .env.example .env
chmod 600 .env
# Edit TWS_USERID and pin the image digests after qualification.
install -d -m 700 secrets
(umask 077; touch secrets/tws_password.txt secrets/vnc_password.txt)
# Enter passwords with a local editor; no shell history or command-line args.
chmod 600 secrets/*.txt
docker compose config --quiet
docker compose up -d
# Approve the IBKR Mobile prompt.
docker compose ps
ss -ltn | grep -E ':(4002|5900|9000|9009|8812)\b'
```

The image supports `TWS_PASSWORD_FILE` and `VNC_SERVER_PASSWORD_FILE`.
Compose file secrets are local bind mounts, not encrypted secret storage;
ensure the container's runtime UID can read the files, without opening them to
other host users. Verify there are no wildcard or public bindings, and check
from a separate machine that the ports cannot be reached. The compose health
check only tests the local relay. It does not prove login, upstream data farm
availability or account identity. Check API smoke test as well. The paper-only
stack intentionally does not expose the live port. VNC uses an SSH tunnel:

```sh
ssh -N -L 5900:127.0.0.1:5900 user@your-vps
# Connect VNC client to 127.0.0.1:5900 on your workstation.
```

The upstream image documents restart times in 12-hour AM/PM format. The compose
uses 11:45 PM New York time. IBKR can require interactive reauthentication after
weekly resets or other session failures; do not assume an exact weekly time or
maximum downtime. Never automate bypassing the 2FA approval.

## 2. Build, configure and run

```sh
cargo generate-lockfile --manifest-path crates/tau-ibkr/Cargo.toml
cargo fmt --manifest-path crates/tau-ibkr/Cargo.toml --all
cargo test --manifest-path crates/tau-ibkr/Cargo.toml --locked
cargo build --manifest-path crates/tau-ibkr/Cargo.toml --release --locked
# Archive the generated independent Cargo.lock with your deployed build;
# the root workspace lock is unaffected.
sudo useradd --system --no-create-home --shell /usr/sbin/nologin tau
sudo install -d -m 750 -o root -g tau /etc/tau
sudo install -m 640 -o root -g tau deploy/ibkr/host.env.example /etc/tau/host.env
sudo install -m 640 -o root -g tau deploy/ibkr/watchlist.example.json /etc/tau/watchlist.json
sudoedit /etc/tau/host.env /etc/tau/watchlist.json
sudo install -m 755 crates/tau-ibkr/target/release/{tau-ingest,tau-trader,ibkr-smoke} /usr/local/bin/
# Source the trusted config as root, then run smoke as service user.
sudo sh -c 'set -a; . /etc/tau/host.env; set +a; runuser -u tau --preserve-environment -- /usr/local/bin/ibkr-smoke'
sudo install -m 644 deploy/ibkr/tau-{ingest,trader}.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now tau-ingest tau-trader
journalctl -u tau-ingest -u tau-trader -f
```

Use the exact paper account (single managed DU account required). The example
watchlist contains one AAPL conId, not an option surface. Resolve exact qualified
option conIds and exchanges in TWS/IBKR contract details, set `option: true` for
options and keep a separate contract metadata manifest (symbol, expiry including
settlement time, strike, right, multiplier, currency and exercise/settlement
style). Do not guess conIds or mark options as equities. The collector accepts
only explicit contracts, no dynamic chain expansion. Budget is at most 100;
80 is the default, with each option conservatively counting as two lines and
each spot as one. E.g. 3 expiries x 6 strikes x 2 rights = 36 option contracts,
72 reserved lines plus spot. The budget is local to this process, not a broker
quota guarantee: reserve space for other usernames/clients as applicable. Trader
currently uses zero quote lines. The actual allocation, subscriptions, quote
booster availability and data farm errors must be verified with IBKR.

## 3. Data semantics and recovery

`tau-ingest` (ID 10) starts streaming market-data subscriptions and uses a
bounded channel. Flush at 1024 rows or every two seconds. Bronze Parquet files
are grouped by UTC epoch day; each shard is written to a `.partial` file,
closed, synced and published without overwriting previous data. Receipt ns,
conId, tick kind, numeric price/size (where present) and a debug representation
are retained. This is a decoded Bronze observation, not a raw IB wire recording.
Prices and sizes may include IBKR sentinel values or delayed/frozen tick types;
only a future Silver normalizer may interpret them. Option computations are
currently diagnostic payloads, not structured Greeks. No exchange time is
invented from local receipt time. There is no canonical `MarketEnvelope` or
`ChainBoundary` generation: the existing chain feed assumes independently valid
exchange times, complete reference data, exact expiry/settlement and quote
provenance. Use a separate vendor adapter for that or define a new explicitly
receipt-clock observation model with different execution semantics.

After Bronze commits, the collector posts ILP to QuestDB over HTTP loopback.
The `ibkr_ticks` table is auto-created. `received_ns` retains the original
nanoseconds independently of QuestDB designated timestamp precision. Use
`shard` and `row_index` to identify rows. QuestDB is a derived projection;
a failed or ambiguous HTTP write is logged and does not erase Parquet. There is
no automatic projection repair, deduplication or exactly-once guarantee. A
process/power loss can lose queued/in-flight rows; gaps during disconnects
are expected. Monitor disk space and projection errors, quarantine `.partial`
files, and reconcile/reload affected shards explicitly. Run only one ingestion
process for the watchlist; a clock rollback can make receipt times nonmonotonic.

```sh
curl --get http://127.0.0.1:9000/exec --data-urlencode \
  'query=select count() from ibkr_ticks'
sudo find /var/lib/tau/bronze/ibkr -name '*.parquet' | head
```

`tau-trader` (ID 20) checks authenticated API connectivity and queries positions
through PositionEnd and all open orders through subscription completion every
30 seconds and after reconnect. It atomically publishes the returned records and observation interval to
`/var/lib/tau/broker-snapshot.json` with `routing_enabled: false`. A failed
refresh leaves a stale file; never treat it as current. This is not a reconciliation
of execution IDs, commissions, local orders or margin. Never use a successful
count as permission to trade. Both daemons back off 1,2,4,...,60 seconds on
session failure, alert immediately and at most every five minutes per process
while failing. Optional Discord-compatible HTTPS webhook URL is read from a
file readable only by the tau service account; failures also go to journald.
An API heartbeat is not proof of upstream market data health; add external
freshness checks during expected market hours. Separate external monitoring is
needed for total VPS failure. Systemd sends SIGINT for best-effort ingest flush.

## 4. Acceptance checks (paper only)

- Test bad/duplicate conIds and over-budget watchlists; they must fail locally.
- Start Gateway, approve 2FA, verify the smoke test prints server time, and
  verify both separate client IDs connect. Verify the account guard rejects a
  wrong account. Inspect Parquet and QuestDB with valid market subscriptions.
- Restart with `docker compose restart ib-gateway`. Check that both daemons log
  loss, reconnect and recreate subscriptions / broker snapshots when login
  becomes available. No 60-second reconnect SLA is promised; timeouts, retry
  delay and human 2FA can make this longer. No orders should be emitted.
- Stop QuestDB temporarily; Bronze must continue, and projection failure must
  be logged. Restore it; explicitly repair missing derived rows from Bronze.
- Confirm the gateway remains read-only and no live port is listening.

## 5. Gates before real execution or ML

Implement and validate a broker execution state machine with durable order
intent IDs, account-scoped IB permIds, partial fills and commission accounting,
execution-history reconciliation, account/margin freshness, order status
callbacks, limit-price and tick validation, combo/hedge semantics, restart
recovery and independent kill switch. Adapt `tau::runtime::ExecutionBackend`
and `ExecutionEvent` instead of pretending asynchronous broker reports are
atomic simulated outcomes. Use `tau::risk` and `OptionsRisk` as research building
blocks, not as a substitute for live account/margin limits. Never resubmit an
uncertain order automatically. Resting protective orders, if appropriate, need
broker-side lifecycle verification; they are not implemented here. Test all
this in paper with partial fills, rejection, loss of connection and duplicate
callback cases before even considering a live override.

Silver Arrow/Parquet normalization, model features and training, Burn inference
and checkpoint validation, SVI integration and Databento OPRA ingestion are
separate work. They cannot be scheduled against a nonexistent `tau-ml` binary.
The focused IBKR watchlist is compatible with a future hybrid feed; do not try
to collect whole chains through it. For references see `docs/runtime.md`,
`docs/data-backends.md`, upstream [Gateway Docker](https://github.com/gnzsnz/ib-gateway-docker),
[ibapi 2.0 API](https://docs.rs/ibapi/2.0.0/ibapi/struct.Client.html), and
[QuestDB ILP](https://questdb.com/docs/connect/compatibility/ilp/overview/).
