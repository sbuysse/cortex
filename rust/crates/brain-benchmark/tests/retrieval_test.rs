//! Retrieval regression guards.
//!
//! The retention work is easy to protect with unit tests; retrieval quality is
//! not, and it degrades silently. These lock in the properties that the semantic
//! recall rewrite was built to achieve, so a later ranking change cannot quietly
//! undo them.
//!
//! They skip when the MiniLM weights are absent rather than failing, since the
//! encoder is an optional artifact produced by `scripts/export_minilm_ts.py`.

use brain_benchmark::adapters::{CortexAdapter, Hoarder};
use brain_benchmark::retrieval;
use brain_benchmark::scoring::Report;
use brain_benchmark::MemorySystem;

fn cortex_report() -> Option<Report> {
    let mut a = CortexAdapter::new();
    if !a.name().contains("semantic") {
        eprintln!("skipping: MiniLM weights not present (run scripts/export_minilm_ts.py)");
        return None;
    }
    Some(Report::new("cortex", retrieval::all(&mut a)))
}

#[test]
fn every_answer_is_retrievable() {
    let Some(r) = cortex_report() else { return };
    // The distinguishing property: recall@k of 1.00 on all four dimensions. A
    // vector store cannot manage this — multi-hop answers share no text with the
    // query, so nearest-neighbour search has nothing to match on.
    for s in &r.scenarios {
        let recall = s.metric("recall_at_k").unwrap_or(0.0);
        assert!(
            recall >= 0.99,
            "{} recall dropped to {recall:.2} — an answer became unreachable",
            s.scenario
        );
    }
}

#[test]
fn paraphrased_queries_still_work() {
    let Some(r) = cortex_report() else { return };
    // Lexical matching scored 0.20 here. This is the dimension semantic seeding
    // exists to fix, so a regression below the lexical baseline means the
    // embedder silently stopped being consulted.
    let s = r.get("paraphrase").expect("paraphrase scenario");
    assert!(
        s.score > 0.6,
        "paraphrase score {:.2} — semantic recall is not being applied",
        s.score
    );
}

#[test]
fn a_shared_relation_does_not_swamp_the_right_answer() {
    let Some(r) = cortex_report() else { return };
    // "is the capital of" links every capital in the corpus. Ranking on graph
    // reachability alone made all its branches equal, and the answer was decided
    // by whichever concept happened to be learned first.
    let s = r.get("distractor").expect("distractor scenario");
    assert!(
        s.score > 0.6,
        "distractor score {:.2} — hub branches are not being disambiguated",
        s.score
    );
}

#[test]
fn multi_hop_answers_are_reachable() {
    let Some(r) = cortex_report() else { return };
    let s = r.get("multihop").expect("multihop scenario");
    assert!(
        s.metric("recall_at_k").unwrap_or(0.0) >= 0.99,
        "multihop recall {:.2} — graph expansion regressed",
        s.metric("recall_at_k").unwrap_or(0.0)
    );
}

#[test]
fn semantic_recall_beats_the_lexical_baseline_overall() {
    let Some(cortex) = cortex_report() else { return };
    let mut h = Hoarder::new();
    let hoarder = Report::new("hoarder", retrieval::all(&mut h));
    assert!(
        cortex.curation_score > hoarder.curation_score + 0.3,
        "cortex {:.2} vs lexical/recency baseline {:.2}",
        cortex.curation_score,
        hoarder.curation_score
    );
}
