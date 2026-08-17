//! BEAM — "Beyond a Million Tokens" (ICLR 2026).
//!
//! A harder benchmark than LoCoMo in two ways that matter here.
//!
//! **Scale.** LoCoMo conversations are ~9K tokens; BEAM's smallest tier is 100K
//! and it goes to 10M. A retrieval design that works over 2,000 stored facts is
//! not thereby shown to work over 200,000, and nothing measured on LoCoMo says
//! anything about that.
//!
//! **Coverage.** Its ten categories include abstention, contradiction resolution,
//! knowledge update and temporal reasoning — the dimensions this system actually
//! models and which LoCoMo barely probes. LoCoMo's only overlap is its
//! adversarial category.
//!
//! Sessions here are far too large for a single extraction call, so they are
//! chunked. That chunking is part of the measured system, not a detail: how a
//! memory chooses its ingestion unit is exactly what is under test at this scale.

use serde::{Deserialize, Serialize};

use crate::llm::{self, Llm};
use crate::MemorySystem;

/// Words per extraction chunk. A 100K-token conversation cannot go into one call,
/// and over-large chunks lose detail the way a 32B extractor did on LoCoMo.
///
/// This is not a free parameter. Measured triple yield is roughly *flat* in
/// excerpt length — an extractor returns about the same handful of facts from
/// 2500 words as from 900 — so chunk size sets extraction recall almost directly.
/// At 2500 the BEAM ingest recovered 3.6 triples per 1000 words against LoCoMo's
/// 21.4, which is the whole of `information_extraction 0.25`.
fn chunk_words() -> usize {
    std::env::var("BEAM_CHUNK_WORDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2500)
}

#[derive(Debug, Clone)]
pub struct Question {
    pub question: String,
    pub gold: String,
    /// Criteria the response must satisfy. BEAM ships these per question and
    /// they, not similarity to the reference, define correctness here.
    pub rubric: Vec<String>,
    pub category: String,
    /// Abstention questions are unanswerable by construction; declining is right.
    pub abstention: bool,
}

#[derive(Debug, Clone)]
pub struct Conversation {
    pub id: String,
    pub chunks: Vec<(String, String)>,
    pub questions: Vec<Question>,
}

#[derive(Deserialize)]
struct RawSession {
    label: String,
    text: String,
}

#[derive(Deserialize)]
struct RawQuestion {
    question: String,
    gold: String,
    #[serde(default)]
    rubric: Vec<String>,
    category: String,
}

#[derive(Deserialize)]
struct RawConversation {
    id: String,
    sessions: Vec<RawSession>,
    questions: Vec<RawQuestion>,
}

/// Split a session into extraction-sized chunks on whitespace boundaries.
fn chunk(label: &str, text: &str) -> Vec<(String, String)> {
    let cw = chunk_words();
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() <= cw {
        return vec![(label.to_string(), text.to_string())];
    }
    words
        .chunks(cw)
        .enumerate()
        .map(|(i, w)| (format!("{label}_p{}", i + 1), w.join(" ")))
        .collect()
}

pub fn load(path: &str) -> Result<Vec<Conversation>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let items: Vec<RawConversation> =
        serde_json::from_str(&raw).map_err(|e| format!("{path}: {e}"))?;

    Ok(items
        .into_iter()
        .map(|c| Conversation {
            id: c.id,
            chunks: c
                .sessions
                .iter()
                .flat_map(|s| chunk(&s.label, &s.text))
                .collect(),
            questions: c
                .questions
                .into_iter()
                .map(|q| Question {
                    abstention: q.category == "abstention",
                    question: q.question,
                    gold: q.gold,
                    rubric: q.rubric,
                    category: q.category,
                })
                .collect(),
        })
        .collect())
}

/// Answer length budget for BEAM, in words. Overridable for experiments.
fn answer_words() -> usize {
    std::env::var("BEAM_ANSWER_WORDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200)
}

/// Deterministically take up to `per_category` questions of each category.
pub fn stratified(questions: &[Question], per_category: usize) -> Vec<&Question> {
    let mut seen: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut out = Vec::new();
    for q in questions {
        let n = seen.entry(q.category.as_str()).or_insert(0);
        if *n < per_category {
            *n += 1;
            out.push(q);
        }
    }
    out
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct CategoryResult {
    pub name: String,
    pub asked: usize,
    pub correct: usize,
}

impl CategoryResult {
    pub fn accuracy(&self) -> f32 {
        if self.asked == 0 {
            0.0
        } else {
            self.correct as f32 / self.asked as f32
        }
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct BeamReport {
    pub system: String,
    pub conversations: usize,
    pub chunks_ingested: usize,
    pub items_stored: usize,
    pub ingest_secs: f32,
    pub query_secs: f32,
    pub per_category: Vec<CategoryResult>,
    pub asked: usize,
    pub correct: usize,
    pub outcomes: Vec<(String, String, bool)>,
    pub aborted: Option<String>,
    pub llm_calls: usize,
    pub llm_failures: usize,
}

impl BeamReport {
    pub fn overall(&self) -> f32 {
        if self.asked == 0 {
            0.0
        } else {
            self.correct as f32 / self.asked as f32
        }
    }
}

pub fn run(
    system: &mut dyn MemorySystem,
    conversations: &[Conversation],
    llm: &Llm,
    per_category: usize,
    verbose: bool,
) -> BeamReport {
    let mut report = BeamReport {
        system: system.name().to_string(),
        conversations: conversations.len(),
        ..Default::default()
    };
    let mut cats: std::collections::BTreeMap<String, CategoryResult> = Default::default();

    for (ci, conv) in conversations.iter().enumerate() {
        if let Err(why) = llm.health_check() {
            report.aborted = Some(format!("endpoint unreachable before conv {}: {why}", ci + 1));
            eprintln!("ABORTING: {}", report.aborted.as_ref().unwrap());
            return report;
        }

        // Each conversation is independent, as on LoCoMo.
        system.reset();

        let t0 = std::time::Instant::now();
        for (label, text) in &conv.chunks {
            let topic = format!("{}-{}", conv.id, label);
            report.items_stored += system.learn_text(text, &topic);
            report.chunks_ingested += 1;
        }
        system.maintain();
        report.ingest_secs += t0.elapsed().as_secs_f32();

        if verbose {
            eprintln!(
                "[{}] conv {}/{}: {} chunks, {} items ({:.0}s)",
                report.system,
                ci + 1,
                conversations.len(),
                conv.chunks.len(),
                report.items_stored,
                report.ingest_secs
            );
        }

        let t1 = std::time::Instant::now();
        for (qi, q) in stratified(&conv.questions, per_category).into_iter().enumerate() {
            let context = system.recall(&q.question, crate::locomo::retrieval_budget());
            // BEAM expects long-form answers: enumerated orderings and
            // multi-paragraph summaries, golds of 260-1450 characters. Under the
            // 15-word cap that suits LoCoMo, `event_ordering` scored 0/40 because
            // the reply could not physically hold an ordered list.
            let got = llm::answer_with_limit(llm, &q.question, &context, answer_words());
            let correct = if q.abstention {
                // Declining is the correct behaviour; a confident answer is a
                // fabrication, which is the whole point of the category.
                llm::judge_abstention(&got)
            } else {
                llm::judge_rubric(llm, &q.question, &q.rubric, &q.gold, &got)
            };

            let slot = cats.entry(q.category.clone()).or_insert_with(|| CategoryResult {
                name: q.category.clone(),
                ..Default::default()
            });
            slot.asked += 1;
            report.asked += 1;
            if correct {
                slot.correct += 1;
                report.correct += 1;
            }
            report
                .outcomes
                .push((format!("{ci}:{qi}"), q.category.clone(), correct));
        }
        report.query_secs += t1.elapsed().as_secs_f32();

        if llm.consecutive_failures() >= 5 {
            report.aborted = Some(format!(
                "{} consecutive LLM failures in conv {}",
                llm.consecutive_failures(),
                ci + 1
            ));
            eprintln!("ABORTING: {}", report.aborted.as_ref().unwrap());
            return report;
        }
    }

    report.per_category = cats.into_values().collect();
    report.llm_calls = llm.calls();
    report.llm_failures = llm.failures();
    report
}

/// Same integrity gate as LoCoMo: a report from a store that ingested nothing,
/// or a run where a meaningful share of LLM calls failed, is not a result.
pub fn validate(r: &BeamReport) -> Result<(), String> {
    if let Some(why) = &r.aborted {
        return Err(format!("run aborted: {why}"));
    }
    if r.llm_calls > 0 {
        let rate = r.llm_failures as f32 / r.llm_calls as f32;
        if rate > 0.02 {
            return Err(format!(
                "{:.1}% of LLM calls failed ({}/{})",
                rate * 100.0,
                r.llm_failures,
                r.llm_calls
            ));
        }
    }
    if r.items_stored == 0 {
        return Err(format!(
            "stored 0 items from {} chunks — the adapter ingested nothing",
            r.chunks_ingested
        ));
    }
    Ok(())
}
