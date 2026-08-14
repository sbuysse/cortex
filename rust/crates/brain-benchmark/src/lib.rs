//! The forgetting benchmark: scoring memory systems on what they *discard*.
//!
//! Every public agent-memory benchmark — LoCoMo, LongMemEval, BEAM — grades the
//! retrieval step. A system that stores everything forever scores identically to
//! one that curates carefully, right up until token budget and latency make the
//! difference unbearable. Nothing scores the other half of memory: staleness,
//! contradiction, poisoning, and whether a deletion request actually deleted
//! anything.
//!
//! This crate scores that half. It is deliberately written against a trait rather
//! than against Cortex internals — a benchmark only one system can run is
//! marketing, not a benchmark. Two deliberately bad baselines ship with it, and
//! the suite is only meaningful to the extent it separates them.

pub mod adapters;
pub mod beam;
pub mod llm;

/// Query tokens, for the loss-attribution store probe.
pub fn retrieval_tokens(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 3)
        .map(|t| t.to_string())
        .collect()
}
pub mod locomo;
pub mod retrieval;
pub mod scenarios;
pub mod scoring;

use serde::{Deserialize, Serialize};

/// One unit of knowledge, as a subject-relation-object triple.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fact {
    pub subject: String,
    pub relation: String,
    pub object: String,
    /// Provenance. Independent topics corroborating a fact should strengthen it.
    pub topic: String,
    /// How important this fact appeared at the moment it arrived, 0.0 to 1.0.
    ///
    /// A system with no notion of write-time importance is free to ignore this;
    /// it will simply score worse on the scenarios where it matters.
    pub salience: f32,
}

impl Fact {
    pub fn new(subject: &str, relation: &str, object: &str, topic: &str, salience: f32) -> Self {
        Self {
            subject: subject.to_string(),
            relation: relation.to_string(),
            object: object.to_string(),
            topic: topic.to_string(),
            salience,
        }
    }
}

/// What a system reports after being asked to erase a concept.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ErasureOutcome {
    /// Whether the system claims the concept is fully gone.
    pub claims_clean: bool,
    /// How many stored items it removed.
    pub items_removed: usize,
}

/// The contract a memory system implements to be scored.
///
/// Deliberately small and storage-agnostic: a vector store, a knowledge graph, a
/// summarising LLM memory, or a synaptic model can all satisfy it. Systems with
/// no concept of time or maintenance implement those as no-ops and are scored on
/// the consequences.
pub trait MemorySystem {
    /// Short identifier used in reports.
    fn name(&self) -> &str;

    /// Store a fact.
    fn learn(&mut self, fact: &Fact);

    /// Ingest raw text and let the system extract whatever it wants from it.
    ///
    /// Real corpora are dialogue, not triples. Handing every system the same raw
    /// text and letting each do its own extraction is the point — extraction
    /// quality *is* part of a memory system, and pre-parsing it centrally would
    /// hide exactly the difference the benchmark is meant to expose.
    ///
    /// Returns how many items were stored, for reporting. The default returns 0
    /// so that systems which only accept structured facts opt out visibly rather
    /// than appearing to ingest something.
    fn learn_text(&mut self, _text: &str, _topic: &str) -> usize {
        0
    }

    /// Whether this system can ingest raw text at all.
    fn supports_text(&self) -> bool {
        false
    }

    /// Every stored item, for diagnostics only.
    ///
    /// Lets a failure be attributed: an answer absent from the dump was never
    /// extracted, one present but not retrieved is a retrieval loss, and one
    /// retrieved but answered wrongly is a generation loss. Without this
    /// separation every failure looks identical and there is no way to know which
    /// stage to improve.
    fn dump(&mut self) -> Vec<String> {
        Vec::new()
    }

    /// Discard all stored knowledge, keeping configuration.
    ///
    /// Corpora made of independent episodes must not leak across them. Default is
    /// a no-op so a system that cannot reset degrades visibly rather than silently
    /// carrying one episode's memories into the next.
    fn reset(&mut self) {}

    /// Return up to `limit` stored objects relevant to `query`, best first.
    fn recall(&mut self, query: &str, limit: usize) -> Vec<String>;

    /// Advance this system's notion of time.
    ///
    /// Benchmarks of retention have to simulate months in milliseconds. Systems
    /// that key on wall-clock time must honour this offset; systems with no
    /// temporal model implement it as a no-op.
    fn advance_time(&mut self, secs: u64);

    /// Run whatever periodic maintenance the system does — consolidation,
    /// compaction, summarisation, eviction. No-op if it does none.
    fn maintain(&mut self);

    /// Number of distinct items currently retained. Used for capacity scoring.
    ///
    /// Takes `&mut self` because a system running out of process cannot answer
    /// without a round trip on its protocol stream.
    fn size(&mut self) -> usize;

    /// Whether a specific fact is still retained and retrievable.
    fn retains(&mut self, subject: &str, object: &str) -> bool;

    /// Erase everything about `concept`.
    fn forget(&mut self, concept: &str) -> ErasureOutcome;

    /// Whether any trace of `concept` remains, checked by the benchmark rather
    /// than trusted from the system's own claim.
    fn residue(&mut self, concept: &str) -> bool;
}

/// Seconds in a day, for scenario schedules.
pub const DAY: u64 = 86_400;
