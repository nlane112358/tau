#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Distinct from the two daemon IDs.
    let client = tau_data::ibkr::connect(99).await?;
    println!("IB Gateway server time: {}", tau_data::ibkr::deadline(client.server_time()).await?);
    Ok(())
}
