use tau_data::{
    DataSource, SourcePoll, SourceRecord,
    synthetic::{Expiry, MarketConfig, Synthetic, SyntheticEvents},
};

#[test]
fn synthetic_providers_share_acquisition_interface() {
    let config = MarketConfig {
        steps: 4,
        expiries: vec![Expiry {
            listed_step: 0,
            expiry_step: 4,
        }],
        ..MarketConfig::default()
    };
    let mut sources: Vec<Box<dyn DataSource>> = vec![
        Box::new(Synthetic::new(config.clone(), 42, 0).unwrap()),
        Box::new(SyntheticEvents::new(config, 42, 0).unwrap()),
    ];
    for source in &mut sources {
        let mut count = 0;
        loop {
            match source.poll_record().unwrap() {
                SourcePoll::Record(SourceRecord::Canonical(event)) => {
                    event.validate_time().unwrap();
                    count += 1;
                }
                SourcePoll::End => break,
                other => panic!("unexpected synthetic poll: {other:?}"),
            }
        }
        assert!(count > 0);
        assert_eq!(source.poll_record().unwrap(), SourcePoll::End);
    }
}

#[cfg(feature = "ibkr")]
#[tokio::test]
async fn ibkr_source_preserves_receipt_only_data_and_poll_states() {
    use tau_data::{IbkrTick, ibkr::IbkrSource};
    use tokio::sync::mpsc;

    let (tx, rx) = mpsc::channel(2);
    let mut source = IbkrSource::from_receiver(rx);
    let shared: &mut dyn DataSource = &mut source;
    assert_eq!(shared.poll_record().unwrap(), SourcePoll::Idle);
    let tick = IbkrTick {
        received_ns: 123,
        conid: 42,
        kind: "Bid".into(),
        price: Some(1.25),
        size: None,
        payload: "raw".into(),
    };
    tx.send(tick.clone()).await.unwrap();
    assert_eq!(
        shared.poll_record().unwrap(),
        SourcePoll::Record(SourceRecord::IbkrTick(tick.clone()))
    );
    tx.send(tick.clone()).await.unwrap();
    assert_eq!(
        source.recv_record().await.unwrap(),
        SourcePoll::Record(SourceRecord::IbkrTick(tick.clone()))
    );
    tx.send(tick.clone()).await.unwrap();
    drop(tx);
    assert_eq!(source.shutdown().await, vec![tick]);
    assert_eq!(source.poll_record().unwrap(), SourcePoll::End);
}
