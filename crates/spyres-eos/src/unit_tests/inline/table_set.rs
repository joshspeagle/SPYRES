use super::*;

fn dummy_table() -> Arc<EosDtXzTable> {
    Arc::new(EosDtXzTable {
        version: 51,
        x: 0.70,
        z: 0.02,
        num_log_ts: 0,
        log_t_min: 0.0,
        log_t_max: 0.0,
        del_log_t: 0.02,
        num_log_qs: 0,
        log_q_min: 0.0,
        log_q_max: 0.0,
        del_log_q: 0.03,
        dense: None,
    })
}

#[test]
fn test_tl_slice_cache_uses_weak_refs_marks_referenced_and_deduplicates_keys() {
    let set_id = u64::MAX - 1;
    let key = (set_id, EosDtTableKind::FreeEos, 1, 1);
    let entry = CachedDtEntry::new(dummy_table());
    entry.referenced.store(false, Ordering::Relaxed);
    let probe = Arc::downgrade(&entry);

    EosDtTableSet::record_tl_slice(key, &entry);
    EosDtTableSet::record_tl_slice(key, &entry);
    let count_for_key = TL_SLICE_CACHE
        .with(|tl| tl.borrow().iter().filter(|(k, _)| *k == key).count());
    assert_eq!(count_for_key, 1);

    let hit = EosDtTableSet::lookup_tl_slice(key);
    assert!(hit.is_some());
    assert!(entry.referenced.load(Ordering::Relaxed));
    drop(hit);
    drop(entry);

    // Once all strong Arc owners are dropped, the thread-local Weak
    // handle must not keep the entry alive and lookup must return None.
    assert_eq!(probe.strong_count(), 0);
    assert!(EosDtTableSet::lookup_tl_slice(key).is_none());
}

#[test]
fn test_clock_lru_protects_tl_referenced_hot_slice_from_eviction() {
    let mut queue: VecDeque<(SliceKey, Arc<CachedDtEntry>)> = VecDeque::new();
    let k_cold_1 = (EosDtTableKind::FreeEos, 1, 1);
    let k_cold_2 = (EosDtTableKind::FreeEos, 2, 1);
    let k_hot = (EosDtTableKind::FreeEos, 3, 1);

    let e_cold_1 = CachedDtEntry::new(dummy_table());
    let e_cold_2 = CachedDtEntry::new(dummy_table());
    let e_hot = CachedDtEntry::new(dummy_table());

    // Clear initial referenced flags so only a subsequent TLS hit marks e_hot.
    e_cold_1.referenced.store(false, Ordering::Relaxed);
    e_cold_2.referenced.store(false, Ordering::Relaxed);
    e_hot.referenced.store(false, Ordering::Relaxed);

    // Place e_hot at the back of the global queue (oldest position).
    queue.push_front((k_hot, Arc::clone(&e_hot)));
    queue.push_front((k_cold_1, e_cold_1));
    queue.push_front((k_cold_2, e_cold_2));

    // Simulate a thread-local fast-path hit setting referenced without
    // mutating queue order.
    let tl_key = (u64::MAX - 2, EosDtTableKind::FreeEos, 3, 1);
    EosDtTableSet::record_tl_slice(tl_key, &e_hot);
    assert!(EosDtTableSet::lookup_tl_slice(tl_key).is_some());

    evict_clock_lru(&mut queue, 2);
    let remaining: Vec<SliceKey> = queue.iter().map(|(k, _)| *k).collect();
    assert_eq!(remaining.len(), 2);
    assert!(remaining.contains(&k_hot));
    assert!(!remaining.contains(&k_cold_1));

    // Clock sweep clears the second-chance bit on the surviving hot slice.
    assert!(!e_hot.referenced.load(Ordering::Relaxed));
}

#[test]
fn test_evict_cold_slice_before_load_drops_slot_below_capacity() {
    let slices: Mutex<VecDeque<(SliceKey, Arc<CachedDtEntry>)>> =
        Mutex::new(VecDeque::new());
    let k1 = (EosDtTableKind::FreeEos, 1, 1);
    let k2 = (EosDtTableKind::FreeEos, 2, 1);
    let mut t1 = (*dummy_table()).clone();
    t1.dense = Some(Vec::with_capacity(8));
    let e1 = CachedDtEntry::new(Arc::new(t1));
    let e2 = CachedDtEntry::new(dummy_table());
    e1.referenced.store(false, Ordering::Relaxed);
    e2.referenced.store(false, Ordering::Relaxed);
    let e1_probe = Arc::downgrade(&e1);

    {
        let mut guard = slices.lock().expect("lock");
        guard.push_front((k1, e1));
        guard.push_front((k2, e2));
    }

    let reclaimed = evict_cold_slice_before_load(&slices, 2);
    assert_eq!(e1_probe.strong_count(), 0);
    assert!(reclaimed.is_some_and(|v| v.capacity() >= 8));
    let guard = slices.lock().expect("lock");
    assert_eq!(guard.len(), 1);
    assert_eq!(guard[0].0, k2);
}

#[test]
fn validate_bundled_eosdt_table_controls_rejects_custom_prefix_and_suffix() {
    use crate::EosControlsState;

    let bad_prefix = EosControlsState {
        eosdt_file_prefix: String::from("custom"),
        ..Default::default()
    };
    let err_p = validate_bundled_eosdt_table_controls(
        &bad_prefix.eosdt_file_prefix,
        &bad_prefix.suffix_for_free_eos_z,
    )
    .expect_err("custom prefix must fail");
    assert!(
        err_p.to_string().contains("eosDT_file_prefix")
            && err_p.to_string().contains("#1921"),
        "{err_p}"
    );
    assert!(bad_prefix.validate_bundled_table_controls().is_err());

    let mut suffix = bad_prefix.suffix_for_free_eos_z.clone();
    suffix[12] = String::from("_WRONG");
    let bad_suffix = EosControlsState {
        suffix_for_free_eos_z: suffix,
        ..Default::default()
    };
    let err_s = validate_bundled_eosdt_table_controls(
        &bad_suffix.eosdt_file_prefix,
        &bad_suffix.suffix_for_free_eos_z,
    )
    .expect_err("custom suffix must fail");
    assert!(
        err_s.to_string().contains("suffix_for_FreeEOS_Z")
            && err_s.to_string().contains("#1921"),
        "{err_s}"
    );
    assert!(bad_suffix.validate_bundled_table_controls().is_err());

    EosControlsState::default()
        .validate_bundled_table_controls()
        .expect("default bundled table naming must pass");
}
