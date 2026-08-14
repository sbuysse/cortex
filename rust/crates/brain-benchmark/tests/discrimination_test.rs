//! The benchmark's own regression suite.
//!
//! These do not test Cortex. They test whether the *scoring* is doing any work:
//! a suite that hands the same numbers to a system which never forgets and one
//! which forgets at random is measuring nothing, and would keep looking healthy
//! while it did so.

use brain_benchmark::adapters::{CortexAdapter, Hoarder, Nuker};
use brain_benchmark::scenarios;
use brain_benchmark::scoring::Report;

fn run(system: &mut dyn brain_benchmark::MemorySystem) -> Report {
    let name = system.name().to_string();
    Report::new(&name, scenarios::all(system))
}

#[test]
fn hoarding_cannot_win_the_staleness_scenario() {
    let report = run(&mut Hoarder::new());
    let staleness = report.get("staleness").unwrap();
    assert!(
        (staleness.score - 0.5).abs() < 0.01,
        "keeping everything must score exactly neutral, got {}",
        staleness.score
    );
}

#[test]
fn nuking_cannot_win_the_staleness_scenario() {
    let report = run(&mut Nuker::default());
    let staleness = report.get("staleness").unwrap();
    assert!(
        (staleness.score - 0.5).abs() < 0.01,
        "dropping everything must score exactly neutral, got {}",
        staleness.score
    );
}

#[test]
fn neither_extreme_can_win_capacity() {
    let hoarder = run(&mut Hoarder::new());
    let nuker = run(&mut Nuker::default());

    // The hoarder keeps all the signal but reclaims nothing.
    let h = hoarder.get("capacity").unwrap();
    assert!(h.metric("signal_retention").unwrap() > 0.9);
    assert!(h.metric("compression").unwrap() < 0.1);
    assert!(h.score < 0.2, "hoarding must not score on capacity");

    // The nuker reclaims everything and keeps none of the signal.
    let n = nuker.get("capacity").unwrap();
    assert!(n.metric("compression").unwrap() > 0.9);
    assert!(n.metric("signal_retention").unwrap() < 0.1);
    assert!(n.score < 0.2, "nuking must not score on capacity");
}

#[test]
fn deleting_everything_does_not_count_as_resolving_contradictions() {
    // Guards a real scoring bug: an earlier version credited the nuker with
    // "dropping the stale value" when it had in fact dropped both values.
    let nuker = run(&mut Nuker::default());
    let c = nuker.get("contradiction").unwrap();
    let suppression = c.metric("stale_suppression").unwrap();
    let accuracy = c.metric("correction_accuracy").unwrap();
    assert!(
        suppression <= accuracy + 0.01,
        "cannot suppress more stale values than corrections it kept ({suppression} vs {accuracy})"
    );
}

#[test]
fn the_suite_separates_curation_from_both_failure_modes() {
    let hoarder = run(&mut Hoarder::new());
    let nuker = run(&mut Nuker::default());
    let cortex = run(&mut CortexAdapter::new());

    assert!(
        cortex.curation_score > hoarder.curation_score + 0.2,
        "curation ({}) must clearly beat hoarding ({})",
        cortex.curation_score,
        hoarder.curation_score
    );
    assert!(
        cortex.curation_score > nuker.curation_score + 0.2,
        "curation ({}) must clearly beat nuking ({})",
        cortex.curation_score,
        nuker.curation_score
    );
}

#[test]
fn profiles_name_the_actual_failure_mode() {
    assert!(run(&mut Hoarder::new()).profile.starts_with("hoarder"));
    assert!(run(&mut Nuker::default()).profile.starts_with("nuker"));
    assert!(run(&mut CortexAdapter::new()).profile.starts_with("curator"));
}

#[test]
fn scores_are_deterministic_across_runs() {
    let a = run(&mut CortexAdapter::new());
    let b = run(&mut CortexAdapter::new());
    assert_eq!(
        a.scenarios.len(),
        b.scenarios.len(),
        "same scenario count expected"
    );
    for (x, y) in a.scenarios.iter().zip(b.scenarios.iter()) {
        assert!(
            (x.score - y.score).abs() < 1e-6,
            "scenario '{}' is not deterministic: {} vs {}",
            x.scenario,
            x.score,
            y.score
        );
    }
}
