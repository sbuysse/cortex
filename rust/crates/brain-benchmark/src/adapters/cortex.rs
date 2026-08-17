//! Cortex adapter — the retention engine from `brain-spiking` behind the trait.

use brain_spiking::concepts::Triple;
use brain_spiking::knowledge::KnowledgeEngine;
use brain_spiking::network::{NetworkConfig, SpikingNetwork};

use crate::llm::{self, Llm};
use crate::{ErasureOutcome, Fact, MemorySystem};

/// 100 neurons per concept, so this caps the concept registry.
///
/// Was 200_000 — a 2_000-concept ceiling. A single LoCoMo conversation needs a
/// few thousand, and past the ceiling `get_or_create` returns None and every
/// subsequent triple is dropped silently. The run still reported thousands of
/// "items stored" because the adapter was counting extracted triples rather than
/// stored ones.
const REGION_NEURONS: usize = 20_000_000;
const ASSEMBLY: usize = 100;

pub struct CortexAdapter {
    label: String,
    /// Extraction LLM, only needed for raw-text corpora like LoCoMo.
    llm: Option<Llm>,
    engine: KnowledgeEngine,
    /// Recall takes a network for the emergent path; the concept graph does the
    /// work, so an empty one is sufficient and keeps the benchmark deterministic.
    net: SpikingNetwork,
    dir: std::path::PathBuf,
    _tmp: Option<tempfile::TempDir>,
}

impl CortexAdapter {
    pub fn new() -> Self {
        let tmp = tempfile::tempdir().expect("temp dir for benchmark run");
        let dir = tmp.path().to_path_buf();
        let mut engine = KnowledgeEngine::new(0, REGION_NEURONS, ASSEMBLY);
        engine.set_data_dir(&dir);
        // Pin the clock so scenario schedules drive time, not the wall clock.
        engine.set_clock(1_700_000_000);
        // Semantic recall if the encoder is available; the lexical path otherwise.
        if let Some(e) = super::embedder::MiniLmEmbedder::from_env() {
            engine.set_embedder(Box::new(e));
        }
        let label = if engine.has_embedder() {
            "cortex (retention engine, semantic)".to_string()
        } else {
            "cortex (retention engine, lexical)".to_string()
        };
        Self {
            label,
            llm: None,
            engine,
            net: SpikingNetwork::new(NetworkConfig { regions: vec![] }),
            dir,
            _tmp: Some(tmp),
        }
    }

    pub fn data_dir(&self) -> &std::path::Path {
        &self.dir
    }

    /// Give the adapter an LLM so it can extract triples from raw text.
    pub fn with_llm(mut self, llm: Llm) -> Self {
        self.llm = Some(llm);
        self
    }
}

impl Default for CortexAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl MemorySystem for CortexAdapter {
    fn name(&self) -> &str {
        &self.label
    }

    fn supports_text(&self) -> bool {
        self.llm.is_some()
    }

    fn learn_text(&mut self, text: &str, topic: &str) -> usize {
        let Some(llm) = &self.llm else { return 0 };
        // Cortex stores triples, so raw dialogue must be parsed first. This is
        // Cortex's own extraction step and part of what is being measured — mem0
        // does the equivalent internally with its own LLM layer.
        // One call yields triples, a session summary and key quotes. The summary
        // drives hierarchical retrieval; the quotes and raw turns cover what
        // triple decomposition loses. Still a single LLM round-trip per session.
        let extraction = llm::extract_all(llm, text, 80);
        self.engine.learn_passages(text, topic);
        if !extraction.summary.is_empty() {
            self.engine.learn_session_summary(topic, &extraction.summary);
            self.engine.learn_passage_text(&extraction.summary, topic);
        }
        for q in &extraction.quotes {
            self.engine.learn_passage_text(q, topic);
        }
        let triples = extraction.triples;
        let questions = extraction.questions.clone();
        // The raw speaker turns are the source sentences a fact came from.
        let source_sentences: Vec<String> = text
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| l.len() > 25 && !l.starts_with('['))
            .collect();
        // Ingested conversation carries no reward or attention signal, so it gets
        // a middling write salience rather than the maximum.
        self.engine.set_write_salience(0.5);
        // Count what was actually retained, not what was extracted. Reporting the
        // extracted total hid a full concept registry: ingestion looked healthy
        // while nothing was being stored.
        let before = self.engine.num_facts();
        for (s, r, o) in triples {
            self.engine
                .learn_triple_with_topic(&Triple::new(&s, &r, &o), topic, 0);
        }
        let stored = self.engine.num_facts().saturating_sub(before);
        // Index-time expansion: question forms and the source sentence, both
        // assigned locally by embedding similarity with a filter. No extra LLM
        // call — the questions came from the same extraction round-trip.
        self.engine.attach_verbalisations(&source_sentences);
        self.engine.attach_questions(&questions);
        stored
    }

    fn reset(&mut self) {
        self.engine.clear();
    }

    fn dump(&mut self) -> Vec<String> {
        self.engine.all_stored()
    }

    fn learn(&mut self, fact: &Fact) {
        // Write-time salience is the neuromodulator gate in production; here the
        // scenario supplies it directly so systems are compared on equal input.
        self.engine.set_write_salience(fact.salience);
        self.engine.learn_triple_with_topic(
            &Triple::new(&fact.subject, &fact.relation, &fact.object),
            &fact.topic,
            0,
        );
    }

    fn recall(&mut self, query: &str, limit: usize) -> Vec<String> {
        // Statements, not concept names: a question answerer cannot use a bare
        // noun, and every other system in the suite returns whole sentences.
        self.engine.recall_facts(&mut self.net, query, limit)
    }

    fn advance_time(&mut self, secs: u64) {
        self.engine.advance_clock(secs);
    }

    fn maintain(&mut self) {
        self.engine.consolidate(0.5);
    }

    fn size(&mut self) -> usize {
        self.engine.num_associations()
    }

    fn retains(&mut self, subject: &str, object: &str) -> bool {
        self.engine.edge(subject, object).is_some()
    }

    fn forget(&mut self, concept: &str) -> ErasureOutcome {
        let receipt = self.engine.forget(concept);
        ErasureOutcome {
            claims_clean: receipt.verified_clean,
            items_removed: receipt.edges_removed + receipt.triples_removed,
        }
    }

    fn residue(&mut self, concept: &str) -> bool {
        // The benchmark's own check, not the system's claim.
        !self.engine.verify_erasure(concept)
    }
}
