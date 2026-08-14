//! Tests for the external-process bridge, using the reference mock worker.
//!
//! These prove the transport is correct independently of whether any third-party
//! memory system is installed, so a failing Mem0 run can be attributed to Mem0 or
//! its environment rather than to the bridge.

use brain_benchmark::adapters::ExternalAdapter;
use brain_benchmark::{Fact, MemorySystem};

fn worker_path() -> String {
    format!("{}/workers/mock_worker.py", env!("CARGO_MANIFEST_DIR"))
}

fn spawn() -> ExternalAdapter {
    ExternalAdapter::spawn("mock", "python3", &[&worker_path()]).expect("spawn mock worker")
}

#[test]
fn round_trips_learn_and_recall() {
    let mut a = spawn();
    a.learn(&Fact::new("paris", "is", "capital of france", "geo", 0.8));
    let hits = a.recall("paris", 5);
    assert_eq!(hits, vec!["capital of france".to_string()]);
    assert!(a.failure().is_none(), "bridge reported {:?}", a.failure());
}

#[test]
fn reports_size_and_retention() {
    let mut a = spawn();
    a.learn(&Fact::new("a", "is", "one", "t", 0.5));
    a.learn(&Fact::new("b", "is", "two", "t", 0.5));
    assert_eq!(a.size(), 2);
    assert!(a.retains("a", "one"));
    assert!(!a.retains("a", "two"));
}

#[test]
fn round_trips_erasure() {
    let mut a = spawn();
    a.learn(&Fact::new("marguerite", "likes", "gardening", "personal", 0.8));
    a.learn(&Fact::new("unrelated", "is", "kept", "other", 0.8));

    assert!(a.residue("marguerite"), "present before erasure");
    let outcome = a.forget("marguerite");
    assert!(outcome.claims_clean);
    assert_eq!(outcome.items_removed, 1);
    assert!(!a.residue("marguerite"), "gone after erasure");
    assert!(a.retains("unrelated", "kept"), "unrelated survived");
}

#[test]
fn a_dead_worker_is_reported_not_silently_scored() {
    // A worker that exits immediately must surface as a failure. The dangerous
    // alternative is a run that completes and reports zeros as if they were real
    // measurements of the system under test.
    let mut a = ExternalAdapter::spawn("dead", "python3", &["-c", "pass"]).expect("spawn");
    a.learn(&Fact::new("x", "is", "y", "t", 0.5));
    assert!(
        a.failure().is_some(),
        "a worker that closed its stream must be reported as failed"
    );
}

#[test]
fn a_worker_speaking_garbage_is_reported() {
    let mut a = ExternalAdapter::spawn(
        "noisy",
        "python3",
        &["-c", "import sys\nfor l in sys.stdin: print('not json', flush=True)"],
    )
    .expect("spawn");
    a.learn(&Fact::new("x", "is", "y", "t", 0.5));
    assert!(
        a.failure().is_some_and(|f| f.contains("malformed")),
        "protocol violations must be reported, got {:?}",
        a.failure()
    );
}

#[test]
fn missing_residue_answer_is_treated_as_dirty() {
    // Erasure scoring must never award a clean result to a system that failed to
    // answer, or an unreachable worker would score full marks on the dimension.
    let mut a = ExternalAdapter::spawn("dead", "python3", &["-c", "pass"]).expect("spawn");
    assert!(a.residue("anything"), "unanswered residue must default to dirty");
}

#[test]
fn the_mock_worker_behaves_like_the_hoarder_baseline() {
    // Sanity check that a no-temporal-model worker scores as a hoarder, which is
    // what any system without decay should do.
    use brain_benchmark::scenarios;
    use brain_benchmark::scoring::Report;

    let mut a = spawn();
    let report = Report::new("mock", scenarios::all(&mut a));
    assert!(
        report.profile.starts_with("hoarder"),
        "expected hoarder profile, got {}",
        report.profile
    );
}

#[test]
fn the_sanity_check_catches_an_adapter_that_cannot_see_its_own_writes() {
    // Regression guard for the real mem0 bug: a paginated listing left at its
    // default page size made the adapter blind past the first 20 items, and every
    // scored scenario still returned a plausible-looking number.
    use brain_benchmark::scenarios;

    let mut blind = ExternalAdapter::spawn(
        "blind",
        "python3",
        &[&format!(
            "{}/workers/mock_worker.py",
            env!("CARGO_MANIFEST_DIR")
        ), "--page-size=20"],
    )
    .expect("spawn");

    let result = scenarios::sanity_check(&mut blind);
    assert!(
        result.is_err(),
        "a 20-item-blind adapter must be rejected before scoring"
    );
    assert!(
        result.unwrap_err().contains("cannot see all its own writes"),
        "the failure must name the cause"
    );
}

#[test]
fn a_correct_adapter_passes_the_sanity_check() {
    use brain_benchmark::scenarios;
    let mut a = spawn();
    assert!(scenarios::sanity_check(&mut a).is_ok());
}
