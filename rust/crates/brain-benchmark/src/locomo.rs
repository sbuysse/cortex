//! LoCoMo — the public long-term conversational memory benchmark.
//!
//! Everything else in this crate is measured on corpora I wrote, which is the
//! single biggest reason not to trust the numbers. LoCoMo is authored by someone
//! else (Snap Research), is what mem0 and Zep publish against, and is therefore
//! the only result here that a sceptical reader has reason to accept.
//!
//! Protocol, identical for every system:
//!   1. ingest every session of a conversation as raw text
//!   2. for each question, retrieve context from the memory system
//!   3. generate an answer from that context with a shared LLM
//!   4. judge against the gold answer with the same shared LLM
//!
//! Only step 1 and 2 differ between systems. The generator and judge are held
//! constant so the score reflects memory, not the model wrapped around it.

use serde::{Deserialize, Serialize};

use crate::llm::{self, Llm};
use crate::MemorySystem;

/// Items each system may return per question. Applied equally to all systems.
///
/// mem0's reported 92.5 uses ~6,956 mean tokens per retrieval call — roughly 20x
/// a 10-item budget. Much of any gap against published figures may be context
/// volume rather than memory quality, so this is a stated parameter.
pub fn retrieval_budget() -> usize {
    std::env::var("LOCOMO_RETRIEVAL_K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10)
}

/// LoCoMo question categories, as numbered in the dataset.
pub fn category_name(cat: u8) -> &'static str {
    match cat {
        1 => "multi-hop",
        2 => "temporal",
        3 => "open-domain",
        4 => "single-hop",
        5 => "adversarial",
        _ => "unknown",
    }
}

#[derive(Debug, Clone)]
pub struct Question {
    pub question: String,
    pub gold: String,
    pub category: u8,
    /// Category 5 has no answer in the conversation; abstaining is correct.
    pub adversarial: bool,
}

#[derive(Debug, Clone)]
pub struct Conversation {
    pub id: String,
    /// Session label and its flattened transcript.
    pub sessions: Vec<(String, String)>,
    pub questions: Vec<Question>,
}

/// Parse `locomo10.json`.
pub fn load(path: &str) -> Result<Vec<Conversation>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let root: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("{path}: {e}"))?;
    let items = root.as_array().ok_or("expected a top-level array")?;

    let mut out = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let id = item
            .get("sample_id")
            .and_then(|v| v.as_str())
            .unwrap_or(&format!("conv{i}"))
            .to_string();

        let conv = item.get("conversation").ok_or("missing conversation")?;
        let obj = conv.as_object().ok_or("conversation not an object")?;

        // Session keys are session_1, session_2, ...; each also has a
        // session_N_date_time sibling that must not be treated as a transcript.
        let mut session_keys: Vec<&String> = obj
            .keys()
            .filter(|k| k.starts_with("session_") && !k.ends_with("date_time"))
            .collect();
        session_keys.sort_by_key(|k| {
            k.trim_start_matches("session_")
                .parse::<u32>()
                .unwrap_or(u32::MAX)
        });

        let mut sessions = Vec::new();
        for key in session_keys {
            let turns = match obj.get(key).and_then(|v| v.as_array()) {
                Some(t) => t,
                None => continue,
            };
            let date = obj
                .get(&format!("{key}_date_time"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let mut text = String::new();
            if !date.is_empty() {
                // Temporal questions are 16% of the set and unanswerable without
                // the session date, which lives outside the turn list.
                text.push_str(&format!("[{date}]\n"));
            }
            for t in turns {
                let speaker = t.get("speaker").and_then(|v| v.as_str()).unwrap_or("");
                let utt = t.get("text").and_then(|v| v.as_str()).unwrap_or("");
                if !utt.is_empty() {
                    text.push_str(&format!("{speaker}: {utt}\n"));
                }
            }
            if !text.trim().is_empty() {
                sessions.push((key.clone(), text));
            }
        }

        let mut questions = Vec::new();
        if let Some(qa) = item.get("qa").and_then(|v| v.as_array()) {
            for q in qa {
                let question = match q.get("question").and_then(|v| v.as_str()) {
                    Some(s) => s.to_string(),
                    None => continue,
                };
                let category = q.get("category").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                let adversarial = category == 5;
                let gold = q
                    .get("answer")
                    .or_else(|| q.get("adversarial_answer"))
                    .map(|v| match v {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    })
                    .unwrap_or_default();
                questions.push(Question {
                    question,
                    gold,
                    category,
                    adversarial,
                });
            }
        }

        out.push(Conversation {
            id,
            sessions,
            questions,
        });
    }
    Ok(out)
}

/// Deterministically pick `per_category` questions of each category.
///
/// Stratified rather than random because the categories are wildly unbalanced —
/// single-hop is 42% of the set and multi-hop 14% — so a uniform sample would be
/// dominated by the easiest category and say little about the interesting ones.
/// Deterministic because a benchmark whose sample changes between runs cannot be
/// used to detect a regression.
pub fn stratified<'a>(questions: &'a [Question], per_category: usize) -> Vec<&'a Question> {
    let mut out = Vec::new();
    for cat in 1..=5u8 {
        out.extend(
            questions
                .iter()
                .filter(|q| q.category == cat)
                .take(per_category),
        );
    }
    out
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct CategoryResult {
    pub category: u8,
    pub name: String,
    pub asked: usize,
    pub correct: usize,
    /// Per-question outcomes, keyed `conv_index:question_index`.
    ///
    /// Both systems answer the identical question set, so the comparison is
    /// paired and McNemar's test applies. An unpaired proportion test throws away
    /// that pairing and inflates the variance with question-difficulty spread —
    /// it put p at 0.27 on a run where the paired structure was available all
    /// along.
    pub outcomes: Vec<(String, u8, bool)>,
    /// Set when the run stopped early. A report carrying this is not a result.
    pub aborted: Option<String>,
    pub llm_calls: usize,
    pub llm_failures: usize,
    pub loss: LossBreakdown,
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

/// Where the answers are being lost.
///
/// Each question is charged to exactly one stage, so the columns sum to the
/// question count and the biggest number names the thing worth fixing.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct LossBreakdown {
    /// Answered correctly.
    pub correct: usize,
    /// The gold answer appears nowhere in the store — extraction never captured it.
    pub never_extracted: usize,
    /// In the store, but recall did not surface it — a retrieval loss.
    pub not_retrieved: usize,
    /// Retrieved, but the generated answer was still wrong — a generation loss.
    pub retrieved_but_wrong: usize,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct LocomoReport {
    pub system: String,
    pub conversations: usize,
    pub sessions_ingested: usize,
    pub items_stored: usize,
    pub ingest_secs: f32,
    pub query_secs: f32,
    pub per_category: Vec<CategoryResult>,
    pub asked: usize,
    pub correct: usize,
    /// Per-question outcomes, keyed `conv_index:question_index`.
    ///
    /// Both systems answer the identical question set, so the comparison is
    /// paired and McNemar's test applies. An unpaired proportion test throws away
    /// that pairing and inflates the variance with question-difficulty spread —
    /// it put p at 0.27 on a run where the paired structure was available all
    /// along.
    pub outcomes: Vec<(String, u8, bool)>,
    /// Set when the run stopped early. A report carrying this is not a result.
    pub aborted: Option<String>,
    pub llm_calls: usize,
    pub llm_failures: usize,
    pub loss: LossBreakdown,
}

impl LocomoReport {
    pub fn overall(&self) -> f32 {
        if self.asked == 0 {
            0.0
        } else {
            self.correct as f32 / self.asked as f32
        }
    }
}

/// Run LoCoMo against one system.
pub fn run(
    system: &mut dyn MemorySystem,
    conversations: &[Conversation],
    llm: &Llm,
    per_category: usize,
    verbose: bool,
) -> LocomoReport {
    let mut report = LocomoReport {
        system: system.name().to_string(),
        conversations: conversations.len(),
        ..Default::default()
    };
    let mut cats: Vec<CategoryResult> = (1..=5u8)
        .map(|c| CategoryResult {
            category: c,
            name: category_name(c).to_string(),
            ..Default::default()
        })
        .collect();

    // Consecutive LLM failures that mean the endpoint is gone rather than flaky.
    const FAILURE_ABORT: usize = 5;

    for (ci, conv) in conversations.iter().enumerate() {
        // Verify the endpoint before each conversation. A run that continues past
        // a dead endpoint keeps reporting success while ingesting nothing, which
        // is exactly how a broken tunnel produced 7 empty conversations behind a
        // plausible-looking score.
        if let Err(why) = llm.health_check() {
            report.aborted = Some(format!(
                "LLM endpoint unreachable before conversation {}: {why}",
                ci + 1
            ));
            eprintln!("ABORTING: {}", report.aborted.as_ref().unwrap());
            return report;
        }

        // Each LoCoMo conversation is an independent pair of speakers. Sharing one
        // store across all ten means a question about the first retrieves facts
        // from all ten, which is what reduced both systems to near-zero on every
        // answerable category.
        system.reset();

        // -- ingest ----------------------------------------------------------
        let t0 = std::time::Instant::now();
        for (label, text) in &conv.sessions {
            let topic = format!("{}-{}", conv.id, label);
            report.items_stored += system.learn_text(text, &topic);
            report.sessions_ingested += 1;
        }
        system.maintain();
        report.ingest_secs += t0.elapsed().as_secs_f32();

        if llm.consecutive_failures() >= FAILURE_ABORT {
            report.aborted = Some(format!(
                "{} consecutive LLM failures during conversation {} — endpoint lost",
                llm.consecutive_failures(),
                ci + 1
            ));
            eprintln!("ABORTING: {}", report.aborted.as_ref().unwrap());
            return report;
        }

        if verbose {
            eprintln!(
                "[{}] conv {}/{}: {} sessions, {} items stored ({:.0}s)",
                report.system,
                ci + 1,
                conversations.len(),
                conv.sessions.len(),
                report.items_stored,
                report.ingest_secs
            );
        }

        // -- query -----------------------------------------------------------
        // Snapshot once per conversation: the oracle check needs the whole store,
        // and dumping per question would dominate the runtime.
        let analyse = std::env::var("LOCOMO_ANALYSE").is_ok();
        let store_snapshot: Vec<String> = if analyse { system.dump() } else { Vec::new() };

        let t1 = std::time::Instant::now();
        let debug = std::env::var("LOCOMO_DEBUG").is_ok();
        for (qi, q) in stratified(&conv.questions, per_category).into_iter().enumerate() {
            // Retrieval budget, configurable and identical for every system.
            //
            // mem0's reported 92.5 uses ~6,956 mean tokens per retrieval call —
            // roughly 20x what a 10-item budget provides. A large part of any
            // score difference against published figures may be context volume
            // rather than memory quality, so the budget has to be a stated
            // parameter rather than a buried constant.
            let context = system.recall(&q.question, retrieval_budget());
            let got = llm::answer(llm, &q.question, &context);
            if debug {
                eprintln!(
                    "\n  Q[{}]: {}\n  gold: {}\n  retrieved({}): {:?}\n  answer: {}",
                    category_name(q.category),
                    q.question,
                    q.gold,
                    context.len(),
                    context.iter().take(6).collect::<Vec<_>>(),
                    got
                );
            }
            let correct = if q.adversarial {
                llm::judge_abstention(&got)
            } else {
                llm::judge(llm, &q.question, &q.gold, &got)
            };

            report
                .outcomes
                .push((format!("{ci}:{qi}"), q.category, correct));

            // Attribute the failure. Adversarial questions have no gold answer to
            // locate, so they are excluded from the breakdown entirely.
            if analyse && !q.adversarial {
                if correct {
                    report.loss.correct += 1;
                } else if llm::evidence_sufficient(llm, &q.question, &q.gold, &context) {
                    // The context was enough; generation or judging lost it.
                    report.loss.retrieved_but_wrong += 1;
                } else {
                    // Was it in the store at all? Judge against the most similar
                    // stored items rather than the whole dump — an LLM cannot read
                    // 5,000 rows, and a substring test over them is what made this
                    // diagnostic ambiguous in the first place.
                    let needle = q.gold.trim().to_lowercase();
                    let q_tokens: Vec<String> = crate::retrieval_tokens(&q.question);
                    let mut probes: Vec<String> = store_snapshot
                        .iter()
                        .filter(|f| {
                            let lf = f.to_lowercase();
                            lf.contains(&needle)
                                || q_tokens.iter().filter(|t| lf.contains(*t)).count() >= 2
                        })
                        .take(30)
                        .cloned()
                        .collect();
                    probes.truncate(30);
                    if llm::evidence_sufficient(llm, &q.question, &q.gold, &probes) {
                        report.loss.not_retrieved += 1;
                    } else {
                        report.loss.never_extracted += 1;
                    }
                }
            }

            let slot = &mut cats[(q.category.max(1).min(5) - 1) as usize];
            slot.asked += 1;
            report.asked += 1;
            if correct {
                slot.correct += 1;
                report.correct += 1;
            }
        }
        report.query_secs += t1.elapsed().as_secs_f32();
    }

    report.per_category = cats;
    report.llm_calls = llm.calls();
    report.llm_failures = llm.failures();
    report
}

/// McNemar's test on two paired runs over the identical question set.
///
/// Returns `(a_only, b_only, chi_square, p_value)`. Only the discordant pairs —
/// questions exactly one system got right — carry information; questions both got
/// right or both got wrong tell you nothing about which is better.
pub fn mcnemar(a: &LocomoReport, b: &LocomoReport) -> Option<(usize, usize, f64, f64)> {
    let bm: std::collections::HashMap<&str, bool> = b
        .outcomes
        .iter()
        .map(|(k, _, v)| (k.as_str(), *v))
        .collect();

    let (mut a_only, mut b_only) = (0usize, 0usize);
    for (k, _, av) in &a.outcomes {
        let Some(&bv) = bm.get(k.as_str()) else { continue };
        match (av, bv) {
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            _ => {}
        }
    }
    let n = a_only + b_only;
    if n == 0 {
        return None;
    }
    // Continuity-corrected, appropriate for the modest discordant counts here.
    let diff = (a_only as f64 - b_only as f64).abs() - 1.0;
    let chi = if diff > 0.0 { diff * diff / n as f64 } else { 0.0 };
    // Survival function of chi-square with 1 df = erfc(sqrt(chi/2)).
    let p = erfc((chi / 2.0).sqrt());
    Some((a_only, b_only, chi, p))
}

/// Complementary error function (Abramowitz & Stegun 7.1.26).
fn erfc(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    1.0 - y
}

/// Whether a completed run is trustworthy enough to report.
///
/// A system that ingested nothing still produces a score: retrieval returns
/// empty, the generator answers "NOT MENTIONED", and every adversarial question
/// is marked correct — so a dead adapter lands around 0.20 and looks like a weak
/// result rather than a broken one. The first mem0 LoCoMo run did exactly this
/// after failing to initialise, and reported 0.20 with zero items stored.
pub fn validate(report: &LocomoReport) -> Result<(), String> {
    if let Some(why) = &report.aborted {
        return Err(format!("run aborted: {why}"));
    }
    // Even a completed run is void if a meaningful share of its LLM calls failed:
    // extraction returns empty on failure, so those sessions ingested nothing.
    if report.llm_calls > 0 {
        let rate = report.llm_failures as f32 / report.llm_calls as f32;
        if rate > 0.02 {
            return Err(format!(
                "{:.1}% of LLM calls failed ({}/{}) — ingestion was partial",
                rate * 100.0,
                report.llm_failures,
                report.llm_calls
            ));
        }
    }
    if report.items_stored == 0 {
        return Err(format!(
            "stored 0 items from {} sessions — the adapter ingested nothing, so its \
             score describes an empty store, not the system",
            report.sessions_ingested
        ));
    }
    let per_session = report.items_stored as f32 / report.sessions_ingested.max(1) as f32;
    if per_session < 1.0 {
        return Err(format!(
            "stored only {:.2} items per session — ingestion is largely failing",
            per_session
        ));
    }
    Ok(())
}
