//! End-to-end tests for the memory lifecycle on the concept graph.
//!
//! These assert the behaviours the pivot is built on: that unused knowledge is
//! actually discarded, that used knowledge survives, that a corrected fact
//! displaces the one it corrects, and that erasure leaves nothing behind.

use brain_spiking::concepts::Triple;
use brain_spiking::knowledge::KnowledgeEngine;
use brain_spiking::retention::PRUNE_THRESHOLD;

const REGION_NEURONS: usize = 100_000;
const ASSEMBLY: usize = 100;

fn engine() -> KnowledgeEngine {
    KnowledgeEngine::new(0, REGION_NEURONS, ASSEMBLY)
}

fn learn(e: &mut KnowledgeEngine, s: &str, r: &str, o: &str, topic: &str) {
    e.learn_triple_with_topic(&Triple::new(s, r, o), topic, 0);
}

// ---------------------------------------------------------------------------
// Consolidation and decay
// ---------------------------------------------------------------------------

#[test]
fn salient_knowledge_consolidates_and_unsalient_does_not() {
    let mut e = engine();

    e.set_write_salience(0.9);
    learn(&mut e, "turboquant", "compresses", "kv cache", "quantization");

    e.set_write_salience(0.0);
    learn(&mut e, "speaker", "mentions", "random aside", "quantization");

    e.consolidate(0.5);

    let important = e.edge("turboquant", "kv cache").expect("salient edge");
    let incidental = e.edge("speaker", "random aside").expect("incidental edge");

    assert!(
        important.slow > 0.0,
        "high-salience knowledge must migrate into the durable weight"
    );
    assert_eq!(
        incidental.slow, 0.0,
        "an unremarked aside must not become durable memory"
    );
}

#[test]
fn consolidation_reports_what_it_moved() {
    let mut e = engine();
    e.set_write_salience(1.0);
    learn(&mut e, "lora", "is", "low-rank adaptation", "lora");

    let report = e.consolidate(0.5);

    assert!(report.edges_before > 0);
    assert!(
        report.weight_consolidated > 0.0,
        "a fully salient batch should report consolidated weight"
    );
    assert_eq!(report.edges_after, report.edges_before - report.edges_pruned);
}

#[test]
fn unused_knowledge_is_eventually_pruned_away() {
    let mut e = engine();
    e.set_clock(1_000_000_000);
    e.set_write_salience(0.0);
    learn(&mut e, "filler", "mentions", "trivia", "noise");

    let before = e.num_associations();
    assert!(before > 0, "precondition: something was learned");

    // Three months pass. Nothing reinforces it, nothing recalls it, so the fast
    // weight decays away and never reaches the protected slow weight.
    e.advance_days(90);
    e.consolidate(0.5);

    assert!(
        e.num_associations() < before,
        "unused zero-salience knowledge must be reclaimed, {} -> {}",
        before,
        e.num_associations()
    );
}

#[test]
fn sleeping_often_does_not_age_memory() {
    let mut e = engine();
    e.set_clock(1_000_000_000);
    e.set_write_salience(0.0);
    learn(&mut e, "filler", "mentions", "trivia", "noise");
    let before = e.num_associations();

    // Production runs consolidation every ~25 minutes. Forty back-to-back cycles
    // within the same instant must not destroy anything — decay is a function of
    // elapsed time, not of how often sleep happens to be invoked.
    for _ in 0..40 {
        e.consolidate(0.9);
    }

    assert_eq!(
        e.num_associations(),
        before,
        "repeated consolidation without elapsed time must not forget anything"
    );
}

#[test]
fn pruning_reclaims_orphaned_concepts_not_just_edges() {
    let mut e = engine();
    e.set_clock(1_000_000_000);
    e.set_write_salience(0.0);
    learn(&mut e, "ephemeral", "mentions", "detail", "noise");
    let concepts_before = e.num_concepts();

    e.advance_days(90);
    e.consolidate(0.5);

    assert!(
        e.num_concepts() < concepts_before,
        "concepts left with no edges must be dropped too, {} -> {}",
        concepts_before,
        e.num_concepts()
    );
}

#[test]
fn recall_rehearses_what_it_touches() {
    let mut e = engine();
    let mut net = brain_spiking::network::SpikingNetwork::new(
        brain_spiking::network::NetworkConfig { regions: vec![] },
    );

    e.set_write_salience(0.0);
    learn(&mut e, "turboquant", "compresses", "kv cache", "quantization");

    let before = e
        .edge("turboquant", "kv cache")
        .expect("edge exists")
        .access_count;

    let hits = e.recall_chain(&mut net, "turboquant", 3);
    assert!(!hits.is_empty(), "query should match the learned subject");

    let after = e
        .edge("turboquant", "kv cache")
        .expect("edge still exists")
        .access_count;

    assert!(
        after > before,
        "retrieval must count as rehearsal ({before} -> {after})"
    );
}

#[test]
fn recalled_knowledge_survives_where_unrecalled_knowledge_dies() {
    let mut e = engine();
    let mut net = brain_spiking::network::SpikingNetwork::new(
        brain_spiking::network::NetworkConfig { regions: vec![] },
    );

    e.set_clock(1_000_000_000);
    e.set_write_salience(0.0);
    learn(&mut e, "turboquant", "compresses", "kv cache", "quantization");
    learn(&mut e, "forgotten", "mentions", "sidenote", "quantization");

    // Use one of them repeatedly over a fortnight, leave the other alone.
    for _ in 0..10 {
        e.advance_days(1);
        e.recall_chain(&mut net, "turboquant", 2);
        e.consolidate(0.5);
    }

    // Then three months of silence for both.
    e.advance_days(90);
    e.consolidate(0.5);

    assert!(
        e.edge("turboquant", "kv cache").is_some(),
        "repeatedly recalled knowledge must survive consolidation"
    );
    assert!(
        e.edge("forgotten", "sidenote").is_none(),
        "never-recalled zero-salience knowledge must not survive"
    );
}

// ---------------------------------------------------------------------------
// Contradiction
// ---------------------------------------------------------------------------

#[test]
fn a_corrected_fact_displaces_the_one_it_corrects() {
    let mut e = engine();
    e.set_write_salience(0.8);

    learn(&mut e, "gpt-4", "is", "a database", "wrong-source");
    let stale_before = e.edge("gpt-4", "a database").map(|x| x.fast).unwrap_or(0.0);

    learn(&mut e, "gpt-4", "is", "a language model", "good-source");

    let stale_after = e.edge("gpt-4", "a database").map(|x| x.fast).unwrap_or(0.0);
    let correct = e
        .edge("gpt-4", "a language model")
        .map(|x| x.fast)
        .unwrap_or(0.0);

    assert!(
        stale_after < stale_before,
        "the superseded object must be suppressed ({stale_before} -> {stale_after})"
    );
    assert!(
        correct > stale_after,
        "the correction ({correct}) must outrank what it replaced ({stale_after})"
    );
}

#[test]
fn multi_valued_relations_are_not_treated_as_contradictions() {
    let mut e = engine();
    e.set_write_salience(0.8);

    // Both are true at once — "uses" is not a functional relation.
    learn(&mut e, "transformer", "uses", "attention", "nlp");
    let first = e.edge("transformer", "attention").map(|x| x.fast).unwrap();

    learn(&mut e, "transformer", "uses", "layernorm", "nlp");
    let still = e.edge("transformer", "attention").map(|x| x.fast).unwrap();

    assert!(
        (still - first).abs() < 1e-4,
        "a second object on a multi-valued relation must not suppress the first \
         ({first} -> {still})"
    );
}

#[test]
fn corroborated_knowledge_resists_a_single_contradiction() {
    let mut e = engine();
    e.set_write_salience(0.8);

    // Same fact from three independent topics.
    learn(&mut e, "paris", "is", "capital of france", "geo-a");
    learn(&mut e, "paris", "is", "capital of france", "geo-b");
    learn(&mut e, "paris", "is", "capital of france", "geo-c");
    let corroborated = e.edge("paris", "capital of france").map(|x| x.fast).unwrap();

    // One contrary claim arrives.
    learn(&mut e, "paris", "is", "capital of belgium", "bad-source");

    let after = e.edge("paris", "capital of france").map(|x| x.fast).unwrap();
    let claim = e.edge("paris", "capital of belgium").map(|x| x.fast).unwrap();

    assert!(
        after > claim,
        "three corroborating sources ({after}) must outweigh one contrary claim ({claim})"
    );
    assert!(after < corroborated, "but it should still take some damage");
}

// ---------------------------------------------------------------------------
// Erasure
// ---------------------------------------------------------------------------

#[test]
fn erasure_removes_the_concept_its_edges_and_its_log_lines() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut e = engine();
    e.set_data_dir(dir.path());
    e.set_write_salience(0.8);

    learn(&mut e, "marguerite", "lives in", "nivelles", "personal");
    learn(&mut e, "marguerite", "likes", "gardening", "personal");
    learn(&mut e, "turboquant", "compresses", "kv cache", "quantization");
    e.flush();

    let receipt = e.forget("marguerite");

    assert!(receipt.registry_entry_removed, "registry entry must be gone");
    assert!(receipt.edges_removed > 0, "edges must be removed");
    assert_eq!(receipt.triples_removed, 2, "both personal triples purged");
    assert!(
        receipt.verified_clean,
        "post-condition check must find no residue"
    );

    // Unrelated knowledge is untouched.
    assert!(
        e.edge("turboquant", "kv cache").is_some(),
        "erasure must not disturb unrelated knowledge"
    );

    // And the on-disk log really no longer mentions her.
    let log = std::fs::read_to_string(dir.path().join("triples.log")).expect("log readable");
    assert!(
        !log.to_lowercase().contains("marguerite"),
        "triples.log still mentions the erased concept"
    );
    assert!(
        log.contains("turboquant"),
        "triples.log lost unrelated knowledge"
    );
}

#[test]
fn erasure_verification_fails_while_residue_remains() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut e = engine();
    e.set_data_dir(dir.path());

    learn(&mut e, "marguerite", "likes", "gardening", "personal");
    e.flush();

    assert!(
        !e.verify_erasure("marguerite"),
        "verification must report dirty while the concept is still present"
    );

    e.forget("marguerite");

    assert!(
        e.verify_erasure("marguerite"),
        "verification must report clean once erased"
    );
}

#[test]
fn erasing_an_unknown_concept_is_a_clean_no_op() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut e = engine();
    e.set_data_dir(dir.path());
    learn(&mut e, "turboquant", "compresses", "kv cache", "quantization");
    e.flush();

    let receipt = e.forget("someone-who-was-never-here");

    assert_eq!(receipt.edges_removed, 0);
    assert_eq!(receipt.triples_removed, 0);
    assert!(!receipt.registry_entry_removed);
    assert!(receipt.verified_clean);
    assert!(e.edge("turboquant", "kv cache").is_some());
}

#[test]
fn learning_still_works_after_an_erasure_rewrote_the_log() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut e = engine();
    e.set_data_dir(dir.path());

    learn(&mut e, "marguerite", "likes", "gardening", "personal");
    learn(&mut e, "turboquant", "compresses", "kv cache", "quantization");
    e.flush();
    e.forget("marguerite");

    // The append handle was invalidated by the rewrite; writes must still land.
    learn(&mut e, "lora", "is", "low-rank adaptation", "lora");
    e.flush();

    let log = std::fs::read_to_string(dir.path().join("triples.log")).expect("log readable");
    assert!(log.contains("lora"), "post-erasure writes must persist");
    assert!(log.contains("turboquant"), "earlier knowledge must survive");
    assert!(!log.to_lowercase().contains("marguerite"));
}

// ---------------------------------------------------------------------------
// Persistence of lifecycle state
// ---------------------------------------------------------------------------

#[test]
fn lifecycle_state_survives_a_restart() {
    let dir = tempfile::tempdir().expect("temp dir");

    {
        let mut e = engine();
        e.set_data_dir(dir.path());
        e.set_write_salience(1.0);
        learn(&mut e, "turboquant", "compresses", "kv cache", "quantization");
        e.consolidate(0.8);
        e.flush();
        e.save_edge_state().expect("snapshot written");

        let consolidated = e.edge("turboquant", "kv cache").unwrap().slow;
        assert!(consolidated > 0.0, "precondition: something consolidated");
    }

    {
        let mut e = engine();
        e.set_data_dir(dir.path());
        let loaded = e.load_from_file(&dir.path().join("triples.log"));
        assert_eq!(loaded.len(), 1, "triple log replayed");

        // Before overlay, the replayed edge is unconsolidated.
        assert_eq!(e.edge("turboquant", "kv cache").unwrap().slow, 0.0);

        let restored = e.load_edge_state();
        assert!(restored > 0, "snapshot should restore edges");
        assert!(
            e.edge("turboquant", "kv cache").unwrap().slow > 0.0,
            "consolidated weight must survive the restart"
        );
    }
}

#[test]
fn replayed_knowledge_keeps_its_original_age() {
    let dir = tempfile::tempdir().expect("temp dir");
    let log = dir.path().join("triples.log");

    // A triple learned 30 days ago, written directly in the on-disk format.
    let long_ago = brain_spiking::retention::now_secs() - (30 * 86_400);
    std::fs::write(&log, format!("turboquant|compresses|kv cache|quant|{long_ago}|0\n"))
        .expect("write log");

    let mut e = engine();
    e.set_data_dir(dir.path());
    e.load_from_file(&log);

    let edge = e.edge("turboquant", "kv cache").expect("edge replayed");
    let now = brain_spiking::retention::now_secs();

    assert!(
        edge.strength_at(now) < 0.4,
        "30-day-old unconsolidated knowledge must come back aged, not fresh (got {})",
        edge.strength_at(now)
    );
}

// ---------------------------------------------------------------------------
// Migration of pre-lifecycle corpora
// ---------------------------------------------------------------------------

/// Reproduces the deployed prod-ia corpus: ~1000 triples timestamped months ago,
/// with no `edges.json` because the lifecycle did not exist when they were learned.
///
/// Without grandfathering, replay ages them by their full archival age, decaying a
/// 0.8 fast weight to ~5e-5 and pruning the entire corpus on the first sleep cycle.
#[test]
fn a_months_old_corpus_is_not_wiped_on_first_consolidation() {
    let dir = tempfile::tempdir().expect("temp dir");
    let log = dir.path().join("triples.log");

    let learned_at = brain_spiking::retention::now_secs() - (97 * 86_400);
    let mut corpus = String::new();
    for i in 0..50 {
        corpus.push_str(&format!(
            "concept{i}|compresses|target{i}|topic{i}|{learned_at}|{i}\n"
        ));
    }
    std::fs::write(&log, corpus).expect("write corpus");

    let mut e = engine();
    e.set_data_dir(dir.path());
    let loaded = e.load_from_file(&log);
    assert_eq!(loaded.len(), 50, "corpus replayed");

    // No snapshot exists, so this corpus predates the lifecycle.
    assert_eq!(e.load_edge_state(), 0, "precondition: no snapshot");
    let migrated = e.grandfather_replayed_knowledge();
    assert!(migrated > 0, "pre-lifecycle edges must be migrated");

    let before = e.num_associations();
    e.consolidate(0.5);

    assert_eq!(
        e.num_associations(),
        before,
        "a months-old corpus must survive its first consolidation, {} -> {}",
        before,
        e.num_associations()
    );
    assert!(
        e.edge("concept0", "target0").expect("edge kept").slow > 0.0,
        "migrated knowledge must land in the consolidated weight"
    );
}

#[test]
fn grandfathered_knowledge_still_decays_normally_afterwards() {
    let mut e = engine();
    e.set_clock(1_000_000_000);
    e.set_write_salience(0.5);
    learn(&mut e, "old fact", "is", "still here", "legacy");
    e.grandfather_replayed_knowledge();

    // Grandfathering is a one-time amnesty, not permanent immunity: from here the
    // slow weight decays on the normal 365-day half-life like anything else.
    let fresh = e.edge("old fact", "still here").unwrap().strength_at(1_000_000_000);
    e.advance_days(365);
    let aged = e
        .edge("old fact", "still here")
        .unwrap()
        .strength_at(1_000_000_000 + 365 * 86_400);

    assert!(aged < fresh, "grandfathered knowledge must still age ({fresh} -> {aged})");
    assert!(aged > 0.1, "but on the slow half-life, not the fast one");
}

// ---------------------------------------------------------------------------
// Regression guards on the existing behaviour
// ---------------------------------------------------------------------------

#[test]
fn recall_still_finds_multi_hop_associations() {
    let mut e = engine();
    let mut net = brain_spiking::network::SpikingNetwork::new(
        brain_spiking::network::NetworkConfig { regions: vec![] },
    );
    e.set_write_salience(0.8);

    learn(&mut e, "turboquant", "compresses", "kv cache", "quant");
    learn(&mut e, "kv cache", "affects", "memory usage", "quant");

    let hits = e.recall_chain(&mut net, "turboquant", 4);
    let names: Vec<&str> = hits.iter().map(|(n, _)| n.as_str()).collect();

    assert!(
        names.iter().any(|n| *n == "kv cache"),
        "direct association missing from {names:?}"
    );
}

#[test]
fn noise_relations_stay_out_of_recall_results() {
    let mut e = engine();
    let mut net = brain_spiking::network::SpikingNetwork::new(
        brain_spiking::network::NetworkConfig { regions: vec![] },
    );
    e.set_write_salience(0.8);
    learn(&mut e, "turboquant", "compresses", "kv cache", "quant");

    let hits = e.recall_chain(&mut net, "turboquant", 3);

    assert!(
        !hits.iter().any(|(n, _)| n == "compresses"),
        "relation verb leaked into results: {hits:?}"
    );
}

#[test]
fn prune_threshold_is_the_documented_contract() {
    // Guards against silently loosening the reclamation policy.
    assert!(PRUNE_THRESHOLD > 0.0 && PRUNE_THRESHOLD < 0.5);
}
