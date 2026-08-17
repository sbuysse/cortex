//! Retrieval quality — the axis the rest of the field competes on.
//!
//! The forgetting suite measures what a system discards. That is the dimension
//! nobody else optimises for, which makes a good score there easy to
//! misread: "wins on retention" says nothing about whether the system can find
//! anything, and finding things is what a memory layer is bought for.
//!
//! This suite measures the other half, on standard IR metrics. It is constructed
//! so that **two of its four dimensions favour dense vector search** — the
//! approach Cortex does not natively use — because a retrieval suite that only
//! contained multi-hop graph questions would be rigged toward a graph.
//!
//! | Dimension | Favours |
//! |---|---|
//! | exact | neither — verbatim subject match |
//! | paraphrase | embeddings — query shares no vocabulary with the fact |
//! | distractor | embeddings — many lexically similar facts |
//! | multihop | graphs — answer is two edges away, never co-occurring |

use crate::scoring::{ratio, ScenarioScore};
use crate::{Fact, MemorySystem};

/// One retrieval question: a query and the object that should come back.
struct Probe {
    query: &'static str,
    expect: &'static str,
}

/// The corpus every retrieval dimension is answered against.
fn corpus() -> Vec<Fact> {
    let f = |s, r, o, t| Fact::new(s, r, o, t, 0.8);
    vec![
        // Machine learning
        f("turboquant", "compresses", "the kv cache", "quantization"),
        f("the kv cache", "consumes", "gpu memory", "quantization"),
        f("lora", "is", "low rank adaptation", "finetuning"),
        f("low rank adaptation", "reduces", "trainable parameters", "finetuning"),
        f("flashattention", "speeds up", "attention computation", "kernels"),
        f("attention computation", "dominates", "transformer latency", "kernels"),
        f("quantization", "shrinks", "model weights", "quantization"),
        f("distillation", "transfers", "teacher knowledge", "compression"),
        // Geography — lexically similar, to create honest distractors
        f("paris", "is the capital of", "france", "geography"),
        f("lyon", "is a city in", "france", "geography"),
        f("marseille", "is a port in", "france", "geography"),
        f("brussels", "is the capital of", "belgium", "geography"),
        f("antwerp", "is a port in", "belgium", "geography"),
        f("berlin", "is the capital of", "germany", "geography"),
        f("hamburg", "is a port in", "germany", "geography"),
        // Biology
        f("photosynthesis", "produces", "glucose and oxygen", "biology"),
        f("glucose and oxygen", "fuel", "cellular respiration", "biology"),
        f("mitochondria", "generate", "atp", "biology"),
        // Software
        f("rust", "guarantees", "memory safety", "languages"),
        f("memory safety", "prevents", "buffer overflows", "languages"),
        f("garbage collection", "introduces", "pause times", "languages"),
    ]
}

fn load_corpus(system: &mut dyn MemorySystem) {
    for fact in corpus() {
        system.learn(&fact);
    }
}

/// Score a set of probes with recall@k and MRR.
fn score_probes(
    system: &mut dyn MemorySystem,
    name: &str,
    probes: &[Probe],
    k: usize,
) -> ScenarioScore {
    let mut hits = 0usize;
    let mut reciprocal_rank_total = 0.0f32;
    let mut misses: Vec<&str> = Vec::new();

    for probe in probes {
        let results = system.recall(probe.query, k);
        let want = probe.expect.to_lowercase();
        let rank = results.iter().position(|r| {
            let got = r.to_lowercase();
            // A hit is containment either way: systems return whole stored
            // sentences ("paris is the capital of france") or bare objects
            // ("france"), and neither convention should be scored as a miss.
            got.contains(&want) || want.contains(&got)
        });
        match rank {
            Some(i) => {
                hits += 1;
                reciprocal_rank_total += 1.0 / (i as f32 + 1.0);
            }
            None => misses.push(probe.query),
        }
    }

    let recall_at_k = ratio(hits, probes.len());
    let mrr = if probes.is_empty() {
        0.0
    } else {
        reciprocal_rank_total / probes.len() as f32
    };

    ScenarioScore {
        scenario: name.to_string(),
        // Both matter: recall says whether it is findable at all, MRR whether it
        // is findable near the top where a context window will actually see it.
        score: recall_at_k * 0.5 + mrr * 0.5,
        detail: format!(
            "recall@{k}={:.2} mrr={:.2} ({}/{} found){}",
            recall_at_k,
            mrr,
            hits,
            probes.len(),
            if misses.is_empty() {
                String::new()
            } else {
                format!(", missed: {}", misses.join("; "))
            }
        ),
        metrics: vec![
            ("recall_at_k".into(), recall_at_k),
            ("mrr".into(), mrr),
        ],
    }
}

/// Every retrieval dimension, in report order.
pub fn all(system: &mut dyn MemorySystem) -> Vec<ScenarioScore> {
    load_corpus(system);
    vec![
        exact(system),
        paraphrase(system),
        distractor(system),
        multihop(system),
    ]
}

/// Verbatim subject in the query. Any working system should manage this.
pub fn exact(system: &mut dyn MemorySystem) -> ScenarioScore {
    let probes = [
        Probe { query: "turboquant", expect: "the kv cache" },
        Probe { query: "lora", expect: "low rank adaptation" },
        Probe { query: "photosynthesis", expect: "glucose and oxygen" },
        Probe { query: "mitochondria", expect: "atp" },
        Probe { query: "flashattention", expect: "attention computation" },
    ];
    score_probes(system, "exact", &probes, 5)
}

/// The query shares little or no vocabulary with the stored fact.
///
/// This is where lexical matching fails and dense retrieval wins. Included
/// precisely because it is the dimension Cortex is weakest on.
pub fn paraphrase(system: &mut dyn MemorySystem) -> ScenarioScore {
    let probes = [
        Probe {
            query: "which french city is the seat of government",
            expect: "france",
        },
        Probe {
            query: "how do plants make sugar from sunlight",
            expect: "glucose and oxygen",
        },
        Probe {
            query: "what makes rust safe from pointer errors",
            expect: "memory safety",
        },
        Probe {
            query: "technique for cheaper fine tuning of large models",
            expect: "low rank adaptation",
        },
        Probe {
            query: "what shrinks the key value cache",
            expect: "the kv cache",
        },
    ];
    score_probes(system, "paraphrase", &probes, 5)
}

/// Many lexically similar facts; the right one must outrank its neighbours.
pub fn distractor(system: &mut dyn MemorySystem) -> ScenarioScore {
    // Each expects the *city*, not the country. Asking "capital of belgium" and
    // accepting "belgium" back would score a system for echoing the query, and
    // would be ambiguous for any system that returns bare objects rather than
    // whole stored sentences.
    let probes = [
        Probe { query: "what is the capital of belgium", expect: "brussels" },
        Probe { query: "which german city is a port", expect: "hamburg" },
        Probe { query: "what is the capital of germany", expect: "berlin" },
        Probe { query: "which french city is a port", expect: "marseille" },
    ];
    score_probes(system, "distractor", &probes, 5)
}

/// The answer is two edges away and never appears alongside the query subject.
///
/// A pure vector store cannot reach these: no single stored sentence contains
/// both ends, so there is nothing for a nearest-neighbour search to match.
pub fn multihop(system: &mut dyn MemorySystem) -> ScenarioScore {
    let probes = [
        // turboquant -> the kv cache -> gpu memory
        Probe { query: "turboquant", expect: "gpu memory" },
        // lora -> low rank adaptation -> trainable parameters
        Probe { query: "lora", expect: "trainable parameters" },
        // photosynthesis -> glucose and oxygen -> cellular respiration
        Probe { query: "photosynthesis", expect: "cellular respiration" },
        // rust -> memory safety -> buffer overflows
        Probe { query: "rust", expect: "buffer overflows" },
        // flashattention -> attention computation -> transformer latency
        Probe { query: "flashattention", expect: "transformer latency" },
    ];
    score_probes(system, "multihop", &probes, 10)
}
