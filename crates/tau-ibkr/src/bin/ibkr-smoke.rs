#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Distinct from the two daemon IDs.
    let client = tau_ibkr::connect(99).await?;
    println!("IB Gateway server time: {}", tau_ibkr::deadline(client.server_time()).await?);
    Ok(())
}
