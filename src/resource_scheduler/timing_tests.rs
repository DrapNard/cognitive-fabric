use super::*;
use rusqlite::OptionalExtension;

fn timing_pool() -> Arc<ResourcePool> {
    ResourcePool::new(
        "human-cli",
        Arc::new(Store::in_memory().unwrap()),
        Settings {
            label: "resource.timing".into(),
            capacity: Allocation {
                compute_slots: 1,
                host_memory_bytes: 64,
                device_memory_bytes: 0,
            },
            max_pending: 4,
            max_wait_ms: 2_000,
            max_execution_ms: 2_000,
            scheduling: None,
        },
    )
    .unwrap()
}

fn timing_event(pool: &ResourcePool, task: &str) -> Option<Value> {
    let db = pool.store.lock().unwrap();
    let payload: Option<String> = db
        .query_row(
            "SELECT payload FROM events WHERE task_id=?1 AND kind='resource_inference_timing' ORDER BY id DESC LIMIT 1",
            [task],
            |row| row.get(0),
        )
        .optional()
        .unwrap();
    payload.map(|raw| serde_json::from_str(&raw).unwrap())
}

fn small_allocation() -> Allocation {
    Allocation {
        compute_slots: 1,
        host_memory_bytes: 8,
        device_memory_bytes: 0,
    }
}

#[tokio::test]
async fn explicit_release_records_content_free_queue_reservation_and_dispatch_intervals() {
    let pool = timing_pool();
    let task = pool.store.create_task("timing fixture", "fast").unwrap();
    let blocker_task = pool.store.create_task("queue blocker", "fast").unwrap();
    let blocker = pool
        .acquire(
            &blocker_task,
            small_allocation(),
            uuid::Uuid::new_v4().to_string(),
        )
        .await
        .unwrap();
    let waiter_pool = pool.clone();
    let waiter_task = task.clone();
    let waiter = tokio::spawn(async move {
        waiter_pool
            .acquire(
                &waiter_task,
                small_allocation(),
                uuid::Uuid::new_v4().to_string(),
            )
            .await
    });
    tokio::time::timeout(Duration::from_secs(1), async {
        while pool.lock().unwrap().queue.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;
    blocker.release().unwrap();
    let lease = waiter.await.unwrap().unwrap();
    lease.dispatched().unwrap();
    lease.release().unwrap();

    let event = timing_event(&pool, &task).unwrap();
    assert_eq!(event["format_version"], 1);
    assert_eq!(event["pool_id"], pool.id);
    assert_eq!(event["outcome"], "released");
    assert_eq!(event["content_free"], true);
    assert!(event["queue_wait_ms"].as_u64().unwrap() >= 1);
    assert!(event["reservation_to_dispatch_ms"].as_u64().is_some());
    assert!(event["dispatch_to_release_or_quarantine_ms"]
        .as_u64()
        .is_some());
    assert_eq!(event["allocation"]["compute_slots"], 1);
    assert!(!event.to_string().contains("timing fixture"));
}

#[tokio::test]
async fn dropping_dispatched_lease_records_quarantine_age_without_releasing_capacity() {
    let pool = timing_pool();
    let task = pool.store.create_task("cancel fixture", "fast").unwrap();
    let lease = pool
        .acquire(&task, small_allocation(), uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    let reservation = lease.id.clone();
    lease.dispatched().unwrap();
    drop(lease);

    let event = timing_event(&pool, &task).unwrap();
    assert_eq!(event["outcome"], "quarantined_on_drop");
    assert!(event["dispatch_to_release_or_quarantine_ms"]
        .as_u64()
        .is_some());
    assert_eq!(
        pool.snapshot()
            .unwrap()
            .reservations
            .iter()
            .find(|entry| entry.reservation_id == reservation)
            .unwrap()
            .phase,
        Phase::Quarantined
    );
    assert_eq!(pool.snapshot().unwrap().allocated.compute_slots, 1);
}

#[tokio::test]
async fn cancelled_waiting_acquisition_emits_no_completed_timing_and_releases_queue_slot() {
    let pool = timing_pool();
    let holder_task = pool.store.create_task("holder", "fast").unwrap();
    let holder = pool
        .acquire(
            &holder_task,
            small_allocation(),
            uuid::Uuid::new_v4().to_string(),
        )
        .await
        .unwrap();
    let cancelled_task = pool.store.create_task("cancelled waiter", "fast").unwrap();
    let waiter_pool = pool.clone();
    let waiter_task = cancelled_task.clone();
    let waiter = tokio::spawn(async move {
        waiter_pool
            .acquire(
                &waiter_task,
                small_allocation(),
                uuid::Uuid::new_v4().to_string(),
            )
            .await
    });
    tokio::time::timeout(Duration::from_secs(1), async {
        while pool.lock().unwrap().queue.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    waiter.abort();
    assert!(waiter.await.is_err());
    assert!(timing_event(&pool, &cancelled_task).is_none());
    assert!(pool.lock().unwrap().queue.is_empty());
    assert_eq!(pool.snapshot().unwrap().allocated.compute_slots, 1);
    holder.release().unwrap();
}
