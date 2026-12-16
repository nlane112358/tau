# Options-first research engine

`tau::options` adds contract-based European cash-settled options replay alongside the existing fixed-universe asset engine. `tau-synthetic` can now supply option frames directly. Both use the existing Black–Scholes/IV implementation. No new external dependencies.

## Quick start

```sh
cargo fmt --all
cargo test --locked -p tau -p tau-synthetic
cargo run --release --locked -p tau-synthetic --example options_replay > options_nav.csv
```

The example buys one synthetic ATM straddle and adjusts a hypothetical spot hedge using the currently observed aggregate Black–Scholes delta. It is a mechanical accounting and hedging experiment, not an alpha signal or a claim of profitability. The final sample allows a hedge unwind after expiration. Logs of rejected baskets and failed Greek calculations go to stderr.

## Replay contract

1. Advance the session with a timestamped `Frame` containing spot, rates, quotes, and official settlement payoffs.
2. Inspect the accepted frame and portfolio. Compute features and Greeks from observations available at that timestamp.
3. Submit one `Basket` of signed integer option trade quantities and a signed fractional spot-hedge trade.
4. The next valid frame settles expiring holdings, then attempts the whole pending basket. Buys pay ask, sells receive bid, and fees are charged per contract. All legs must be executable at displayed size, otherwise the entire basket is rejected. The synthetic hedge pays a configured half-spread. No trade may execute against the frame used to decide it.
5. Mark remaining positions at mid and record cash, NAV, settlement flows, execution outcome and risk-breach status. A missing mark for a held contract fails closed instead of silently discarding or carrying it forward.
6. Cancel any remaining pending order at the end of the sample. Open positions are marked, not automatically liquidated.

Each session handles one underlying and one currency. Contract IDs must be unique and definitions immutable within a session. Start a fresh session for every synthetic path. Settlement records must occur at the contract's exact expiry timestamp; a historical loader must normalize actual settlement availability to a consistent replay event convention before use. Never feed an official settlement value before it becomes known. No latent synthetic state is passed to the replay adapter. Quotes and settlement payoffs are in points; cash movements use the contract multiplier. Portfolio NAV is cash plus option mid marks plus the hedge's marked value.

## Analytics

`quote_greeks` inverts the observed quote mid to a Black–Scholes implied volatility, then calculates Greeks with that frozen IV. `Portfolio::exposure` aggregates delta, gamma, vega, daily theta and vanna using signed contract quantities and multipliers. Vega is per 1.0 annualised volatility change (divide by 100 for one volatility point). `Portfolio::scenario_pnl` reprices all held options under an instantaneous relative spot move and an absolute IV shift, with frozen-strike IVs and no elapsed time. Invalid/uninvertible quotes and nonpositive shocked volatility return errors. A zero-shock result may have a small numerical inversion residual.

## Quantitative research baseline

`EwmaVariance` updates an annualised variance estimate from observed spot log returns using elapsed calendar time and an exponential half-life. It never accepts non-increasing timestamps. Use a consistent sampling cadence and warm-up period. `model_edge` compares a caller-supplied Black–Scholes pricing variance against the current executable bid and ask, accounting for the multiplier and an entry fee. A positive model edge is not a forecast of trading profits; the physical variance forecast is not automatically a risk-neutral pricing variance. Future hedging costs, funding, exit costs and margin are excluded. Neither helper places orders. Validate any resulting signal out of sample.

## Risk and execution limitations

`Limits` caps gross contracts, short contracts, hedge notional, and minimum cash at order execution. Short options are disabled by default. These are simple research guardrails, not broker margin or a capital-at-risk model. A market movement can create a breach; reports flag it without force-liquidating. A trade must restore all limits to be accepted when already in breach. A real strategy needs risk-reducing execution policies, scenario limits, collateral, and margin before live use.

The spot hedge is an idealized tradeable instrument, not a representation of trading SPX itself or of ES futures. No dividends, interest on cash, borrow charges, futures variation margin, corporate actions, exercise/assignment, market impact or queue position are modeled. Simultaneous multi-leg top-of-book execution is an optimistic simplifying assumption, even with quote sizes. No latency model beyond one snapshot, no external broker and no OPRA reader are included. Mid NAV is not guaranteed liquidation value. The contract registry is retained for the life of a session and copied for transactional frame validation; this is a correctness-first implementation, not yet benchmarked for full OPRA throughput.

## Next steps

- Normalize real options definitions and consolidated bid/ask data into the same frame schema, including exchange calendars and delayed official settlement events.
- Add futures/ETF hedge accounting and realistic collateral/margin, plus portfolio stress constraints.
- Add variance and surface-factor forecasts, a Greeks/scenario-constrained integer allocation solver, and cost-aware rebalancing.
- Expose the options session to Python/PyO3; keep the existing Python volatility tools unchanged until then.
- Benchmark synthetic training, then validate on chronologically held-out real options data.
