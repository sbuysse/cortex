//! Minimal blocking Ollama client.
//!
//! Used for three distinct jobs in the LoCoMo run, all against the same endpoint
//! and the same model so no system gets a better one than another:
//!
//! * **extraction** — turning dialogue into triples, for systems that need it
//! * **answering** — generating an answer from retrieved context
//! * **judging** — deciding whether an answer matches the gold one
//!
//! Deliberately blocking. The benchmark harness is sequential by design: results
//! must be reproducible, and a shared remote endpoint is not something to hammer
//! with unbounded concurrency.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Shared call statistics.
///
/// Exists because a silent LLM failure is the most dangerous thing in this
/// harness: extraction returns an empty result, ingestion reports success, and
/// the run continues for hours producing scores that describe an empty store.
/// That happened — an SSH tunnel died mid-run and 7 of 10 conversations ingested
/// nothing while the report still looked plausible. Failures are now counted and
/// the runner aborts on them.
#[derive(Default)]
pub struct LlmStats {
    pub calls: AtomicUsize,
    pub failures: AtomicUsize,
    pub consecutive_failures: AtomicUsize,
}

/// Which API dialect to speak.
#[derive(Clone, Copy, PartialEq)]
pub enum Provider {
    Ollama,
    OpenAi,
}

#[derive(Clone)]
pub struct Llm {
    base_url: String,
    model: String,
    provider: Provider,
    /// Read from a file or env var, never logged.
    api_key: Option<String>,
    client: reqwest::blocking::Client,
    stats: Arc<LlmStats>,
}

/// Token spend, so a paid API cannot quietly run away with a long benchmark.
#[derive(Default)]
pub struct Spend {
    pub prompt_tokens: AtomicUsize,
    pub completion_tokens: AtomicUsize,
}

static SPEND: std::sync::OnceLock<Spend> = std::sync::OnceLock::new();

pub fn spend() -> &'static Spend {
    SPEND.get_or_init(Spend::default)
}

/// USD per million tokens (input, output) for the models this harness drives.
///
/// Unknown models fall back to the most expensive entry: a spend cap that
/// under-counts is worse than useless, and the failure is silent.
fn model_rate(model: &str) -> (f64, f64) {
    match model {
        m if m.starts_with("gpt-4o-mini") => (0.15, 0.60),
        m if m.starts_with("gpt-4o") => (2.50, 10.00),
        m if m.starts_with("gpt-4.1-mini") => (0.40, 1.60),
        m if m.starts_with("gpt-4.1") => (2.00, 8.00),
        m if m.starts_with("text-embedding") => (0.02, 0.0),
        // Local models via Ollama cost nothing.
        m if m.contains(':') => (0.0, 0.0),
        _ => (2.50, 10.00),
    }
}

/// Estimated USD spent so far, priced at the most expensive model in play.
///
/// Previously hardcoded to gpt-4o-mini rates. A run driven by gpt-4o therefore
/// reported $0.48 against ~$8 of real spend — a 16x under-count, which would
/// have let `LLM_SPEND_CAP_USD=30` authorise roughly $500. The cap exists to
/// protect a real budget, so it now prices against the dearest configured model
/// rather than a fixed assumption.
pub fn spend_usd() -> f64 {
    let s = spend();
    let pin = s.prompt_tokens.load(Ordering::Relaxed) as f64 / 1e6;
    let pout = s.completion_tokens.load(Ordering::Relaxed) as f64 / 1e6;
    let (rin, rout) = ["LOCOMO_MODEL", "LOCOMO_JUDGE_MODEL", "LOCOMO_EXTRACT_MODEL"]
        .iter()
        .filter_map(|k| std::env::var(k).ok())
        .map(|m| model_rate(&m))
        .fold((0.15f64, 0.60f64), |(ai, ao), (bi, bo)| (ai.max(bi), ao.max(bo)));
    pin * rin + pout * rout
}

/// Hard ceiling in USD; the run aborts rather than exceeding it.
fn spend_cap() -> f64 {
    std::env::var("LLM_SPEND_CAP_USD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5.0)
}

impl Llm {
    pub fn new(base_url: &str, model: &str, timeout_secs: u64) -> Self {
        // An OpenAI-style model name plus a readable key switches dialects. The
        // key is loaded from a file path or the environment and is never printed,
        // logged, or written into any artifact.
        let api_key = std::env::var("OPENAI_API_KEY").ok().or_else(|| {
            std::env::var("OPENAI_API_KEY_FILE")
                .ok()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .map(|k| k.trim().to_string())
        });
        let provider = if model.starts_with("gpt-") && api_key.is_some() {
            Provider::OpenAi
        } else {
            Provider::Ollama
        };
        let base_url = if provider == Provider::OpenAi {
            std::env::var("OPENAI_BASE_URL")
                .unwrap_or_else(|_| "https://api.openai.com/v1".into())
        } else {
            base_url.trim_end_matches('/').to_string()
        };
        Self {
            base_url,
            model: model.to_string(),
            provider,
            api_key,
            client: reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(timeout_secs))
                .build()
                .expect("http client"),
            stats: Arc::new(LlmStats::default()),
        }
    }

    /// Share counters with a clone, so an adapter holding its own handle still
    /// reports into the same failure budget the runner checks.
    pub fn sharing_stats_with(&self, other: &Llm) -> Llm {
        let mut c = self.clone();
        c.stats = Arc::clone(&other.stats);
        c
    }

    pub fn calls(&self) -> usize {
        self.stats.calls.load(Ordering::Relaxed)
    }
    pub fn failures(&self) -> usize {
        self.stats.failures.load(Ordering::Relaxed)
    }
    pub fn consecutive_failures(&self) -> usize {
        self.stats.consecutive_failures.load(Ordering::Relaxed)
    }

    /// Verify the endpoint answers before committing to a long run.
    ///
    /// Retries before declaring failure. The endpoint is reached over an SSH
    /// tunnel that drops occasionally; a momentary outage killed three multi-hour
    /// runs whose algorithms were fine. Persistent failure still aborts — this
    /// only distinguishes "briefly unreachable" from "gone".
    pub fn health_check(&self) -> Result<(), String> {
        // Provider-specific liveness endpoint.
        let url = match self.provider {
            Provider::OpenAi => format!("{}/models", self.base_url),
            Provider::Ollama => format!("{}/api/version", self.base_url),
        };
        let mut last = String::new();
        for attempt in 0..6u32 {
            let mut req = self.client.get(&url);
            if let (Provider::OpenAi, Some(k)) = (self.provider, self.api_key.as_deref()) {
                req = req.bearer_auth(k);
            }
            match req.send() {
                Ok(r) if r.status().is_success() => return Ok(()),
                Ok(r) => last = format!("{url} returned {}", r.status()),
                Err(e) => last = format!("{url}: {e}"),
            }
            if attempt < 5 {
                eprintln!("health check failed ({last}) — retry {}/5 in 15s", attempt + 1);
                // Re-establish the tunnel ourselves if one was configured. An
                // external watchdog does not survive in this environment, and a
                // dropped forward killed three multi-hour runs whose algorithms
                // were sound. Self-healing belongs in the process that depends
                // on the link.
                if let (Provider::Ollama, Ok(target)) =
                    (self.provider, std::env::var("LLM_SSH_TUNNEL"))
                {
                    let _ = std::process::Command::new("ssh")
                        .args([
                            "-o", "BatchMode=yes",
                            "-o", "ExitOnForwardFailure=yes",
                            "-o", "ServerAliveInterval=10",
                            "-o", "ConnectTimeout=10",
                            "-f", "-N", "-L", "11434:localhost:11434", &target,
                        ])
                        .status();
                }
                std::thread::sleep(Duration::from_secs(15));
            }
        }
        Err(last)
    }

    /// The extraction model, which may differ from the generator/judge.
    ///
    /// It has to be one every system under test can actually use. mem0 parses its
    /// fact-extraction output as JSON, and a reasoning model's preamble breaks
    /// that silently — qwen3 stored 0 memories where llama3.2 stored 16. Whatever
    /// is chosen here is used by *every* system, so the comparison stays fair even
    /// though the shared model is weaker than the best one available.
    pub fn extractor_from_env() -> Self {
        Self::new(
            &std::env::var("OLLAMA_URL").unwrap_or_else(|_| "http://localhost:11434".into()),
            &std::env::var("LOCOMO_EXTRACT_MODEL").unwrap_or_else(|_| "llama3.2:3b".into()),
            std::env::var("LOCOMO_TIMEOUT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(180),
        )
    }

    /// The judge, which may differ from the answer generator.
    ///
    /// Published LoCoMo figures are graded by frontier models. If this judge is
    /// systematically stricter, every score here is deflated by a constant that
    /// has nothing to do with the memory systems being compared — so it is
    /// configurable and its decisions are logged for auditing.
    pub fn judge_from_env() -> Self {
        Self::new(
            &std::env::var("OLLAMA_URL").unwrap_or_else(|_| "http://localhost:11434".into()),
            &std::env::var("LOCOMO_JUDGE_MODEL")
                .or_else(|_| std::env::var("LOCOMO_MODEL"))
                .unwrap_or_else(|_| "qwen3:30b-a3b".into()),
            std::env::var("LOCOMO_TIMEOUT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(180),
        )
    }

    pub fn from_env() -> Self {
        Self::new(
            &std::env::var("OLLAMA_URL").unwrap_or_else(|_| "http://localhost:11434".into()),
            &std::env::var("LOCOMO_MODEL").unwrap_or_else(|_| "qwen3:30b-a3b".into()),
            std::env::var("LOCOMO_TIMEOUT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(180),
        )
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// One chat completion. Returns None on transport or protocol failure, so a
    /// flaky call degrades into a recorded miss rather than a panic mid-run.
    pub fn chat(&self, system: &str, user: &str, max_tokens: usize) -> Option<String> {
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            "stream": false,
            "options": {
                // Greedy: the benchmark has to be reproducible across runs.
                "temperature": 0.0,
                "num_predict": max_tokens,
            }
        });

        self.stats.calls.fetch_add(1, Ordering::Relaxed);

        // Retry transport errors before giving up. The endpoint reaches the Spark
        // over an SSH tunnel that occasionally drops; a brief outage should cost a
        // few seconds, not a four-hour run. Persistent failure still trips the
        // abort guard, so this cannot mask a genuinely dead endpoint.
        // 6 attempts, backoff 2/4/8/16/32s. Three attempts capped at 4s was not
        // enough: a mem0 BEAM run lost 36 of 716 calls (5.0%) to transport errors
        // and was correctly rejected by `validate`, costing four hours. Transient
        // API trouble lasts longer than 6 seconds; a genuinely dead endpoint still
        // trips the consecutive-failure abort, so a wider envelope masks nothing.
        for attempt in 0..6u32 {
            match self.try_chat(&body) {
                Ok(text) => {
                    self.stats.consecutive_failures.store(0, Ordering::Relaxed);
                    return Some(text);
                }
                Err(why) if attempt < 5 => {
                    eprintln!("LLM call failed (attempt {}): {why} — retrying", attempt + 1);
                    std::thread::sleep(Duration::from_secs(2u64 << attempt));
                }
                Err(why) => {
                    self.stats.failures.fetch_add(1, Ordering::Relaxed);
                    self.stats.consecutive_failures.fetch_add(1, Ordering::Relaxed);
                    eprintln!("LLM CALL FAILED: {why}");
                    return None;
                }
            }
        }
        None
    }

    fn try_chat(&self, body: &serde_json::Value) -> Result<String, String> {
        if self.provider == Provider::OpenAi {
            return self.try_chat_openai(body);
        }

        let resp = self
            .client
            .post(format!("{}/api/chat", self.base_url))
            .json(body)
            .send()
            .map_err(|e| format!("transport: {e}"))?;
        let v: serde_json::Value = resp.json().map_err(|e| format!("bad json: {e}"))?;
        let message = v
            .get("message")
            .ok_or_else(|| format!("no message in response: {v}"))?;
        let content = message.get("content").and_then(|c| c.as_str()).unwrap_or("");
        // If the model spent its whole budget deliberating, the conclusion is at
        // the end of the reasoning rather than nowhere.
        let content = if content.trim().is_empty() {
            message
                .get("thinking")
                .and_then(|t| t.as_str())
                .and_then(|t| t.lines().rev().find(|l| !l.trim().is_empty()))
                .unwrap_or("")
        } else {
            content
        };
        if content.trim().is_empty() {
            return Err("model returned no content and no thinking".to_string());
        }
        Ok(strip_thinking(content).trim().to_string())
    }
}

/// Empty on purpose.
///
/// A `/no_think` suffix used to be appended here, and it was actively harmful:
/// with it, qwen3 returned entirely empty `content` (`done_reason: length`) while
/// burning the whole budget. Left alone, Ollama routes deliberation to a separate
/// `thinking` field and `content` holds just the answer. Setting `"think": false`
/// is the other trap — that pushes the reasoning back into `content` as prose.
const NO_THINK: &str = "";

impl Llm {
    fn try_chat_openai(&self, body: &serde_json::Value) -> Result<String, String> {
        if spend_usd() >= spend_cap() {
            return Err(format!(
                "spend cap reached (${:.2} of ${:.2}) — aborting rather than overspending",
                spend_usd(),
                spend_cap()
            ));
        }
        let msgs = body.get("messages").cloned().unwrap_or_default();
        let max_tok = body
            .get("options")
            .and_then(|o| o.get("num_predict"))
            .and_then(|v| v.as_u64())
            .unwrap_or(500);
        let req = serde_json::json!({
            "model": self.model,
            "messages": msgs,
            "temperature": 0.0,
            "max_tokens": max_tok,
        });
        let key = self.api_key.as_deref().ok_or("no API key")?;
        let resp = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(key)
            .json(&req)
            .send()
            .map_err(|e| format!("transport: {e}"))?;
        let v: serde_json::Value = resp.json().map_err(|e| format!("bad json: {e}"))?;
        if let Some(err) = v.get("error") {
            return Err(format!("api error: {}", err));
        }
        if let Some(u) = v.get("usage") {
            let s = spend();
            s.prompt_tokens.fetch_add(
                u.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
                Ordering::Relaxed,
            );
            s.completion_tokens.fetch_add(
                u.get("completion_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
                Ordering::Relaxed,
            );
        }
        v.get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty())
            .ok_or_else(|| "no content in response".to_string())
    }
}

/// Remove any `<think>...</think>` block a reasoning model emitted anyway.
///
/// Must never turn non-empty input into empty output. It used to: an unterminated
/// `<think>` — which is what happens when the model runs out of token budget
/// mid-deliberation — returned only the empty prefix. Downstream that looked like
/// an abstention, so every such failure was scored as a *correct* answer on
/// adversarial questions and a wrong one everywhere else.
fn strip_thinking(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    let mut unterminated = false;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        match rest[start..].find("</think>") {
            Some(end) => rest = &rest[start + end + "</think>".len()..],
            None => {
                // Salvage the reasoning tail rather than discarding everything —
                // the answer, if there is one, is at the end of it.
                rest = &rest[start + "<think>".len()..];
                unterminated = true;
                break;
            }
        }
    }
    out.push_str(rest);
    if out.trim().is_empty() && !s.trim().is_empty() {
        return s.replace("<think>", "").replace("</think>", "");
    }
    if unterminated {
        // Prefer the last non-empty line: reasoning first, conclusion last.
        if let Some(last) = out.lines().rev().find(|l| !l.trim().is_empty()) {
            return last.to_string();
        }
    }
    out
}

/// Everything one extraction call yields.
///
/// Triples alone are lossy in a way the LoCoMo data makes precise: 63% of gold
/// answers never appear verbatim anywhere in the source, so they cannot be
/// captured as a literal string by any extractor. Those answers have to be
/// *inferred* from surrounding material, which triples discard. Asking the same
/// single call for a summary and verbatim quotes supplies that material at no
/// extra LLM round-trip, so ingest speed is untouched.
#[derive(Debug, Default)]
pub struct Extraction {
    pub triples: Vec<(String, String, String)>,
    /// Questions this session's facts would answer.
    ///
    /// Embedded at write time and attached to their nearest fact as extra
    /// vectors, so retrieval matches question-to-question instead of
    /// question-to-terse-triple. Encoding specificity predicts the mismatch;
    /// doc2query and HyPE measure it (+45pp claim recall, zero query-time cost).
    pub questions: Vec<String>,
    /// One-paragraph gist of the session — the unit hierarchical retrieval uses.
    pub summary: String,
    /// Verbatim lines worth keeping whole.
    pub quotes: Vec<String>,
}

/// Stable key for an extraction result: same text, model and prompt → same output.
fn extraction_key(model: &str, text: &str, max_triples: usize) -> String {
    // FNV-1a is enough to key a local cache and avoids pulling in a hash crate.
    let mut h: u64 = 0xcbf29ce484222325;
    for b in model.as_bytes().iter().chain(text.as_bytes()).chain(&max_triples.to_le_bytes()) {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

/// Extract triples, a summary and key quotes in a single call.
///
/// Cached on disk when `LLM_CACHE_DIR` is set. Extraction output depends only on
/// the text, the model and the prompt — none of which change when retrieval or
/// ranking is being tuned — so every experiment after the first reuses it. Across
/// ~15 runs this session that is the difference between paying for extraction
/// once and paying fifteen times.
pub fn extract_all(llm: &Llm, text: &str, max_triples: usize) -> Extraction {
    let cache_path = std::env::var("LLM_CACHE_DIR").ok().map(|d| {
        let _ = std::fs::create_dir_all(&d);
        format!("{d}/{}.json", extraction_key(llm.model(), text, max_triples))
    });
    if let Some(p) = &cache_path {
        if let Ok(raw) = std::fs::read_to_string(p) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                return Extraction {
                    triples: v["triples"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|t| {
                                    Some((
                                        t[0].as_str()?.to_string(),
                                        t[1].as_str()?.to_string(),
                                        t[2].as_str()?.to_string(),
                                    ))
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                    summary: v["summary"].as_str().unwrap_or("").to_string(),
                    quotes: v["quotes"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|q| q.as_str().map(String::from)).collect())
                        .unwrap_or_default(),
                    questions: v["questions"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|q| q.as_str().map(String::from)).collect())
                        .unwrap_or_default(),
                };
            }
        }
    }
    let out = extract_all_uncached(llm, text, max_triples);
    if let Some(p) = &cache_path {
        if !out.triples.is_empty() || !out.summary.is_empty() {
            let v = serde_json::json!({
                "triples": out.triples.iter().map(|(a,b,c)| vec![a,b,c]).collect::<Vec<_>>(),
                "summary": out.summary,
                "quotes": out.quotes,
                "questions": out.questions,
            });
            let _ = std::fs::write(p, v.to_string());
        }
    }
    out
}

fn extract_all_uncached(llm: &Llm, text: &str, max_triples: usize) -> Extraction {
    // Triple yield is flat in excerpt length unless a number is named: every
    // section that states one saturates it (questions->20, quotes->6), and TRIPLES
    // stated none, so the extractor returned ~5.9 of an allowed 80 whether the
    // excerpt was 900 words or 2500.
    //
    // A blanket "emit more, do not stop early" fixes long excerpts and *hurts*
    // short ones — it cost 2.6 points on LoCoMo's ~900-word sessions while gaining
    // 6.3 on BEAM's chunks. So the target is derived from the excerpt itself.
    // ~1 triple per 45 words reproduces the density of the LoCoMo run that scored
    // best (21.4 per 1000 words) without demanding invention on short input.
    // Measured on LoCoMo (n=653), extraction volume vs score is *monotonically
    // bad*: 2038 items -> 0.602, 3007 -> 0.593, 3302 -> 0.576. Naming a target
    // only pays where the excerpt is genuinely under-extracted, as BEAM's
    // 2500-word chunks were. Off by default; `EXTRACT_SCALED_TARGET=1` enables it.
    let words = text.split_whitespace().count();
    let scaled = std::env::var("EXTRACT_SCALED_TARGET").is_ok_and(|v| v == "1");
    let header = if scaled {
        let target = (words / 45).clamp(6, max_triples);
        format!(
            "You read a conversation excerpt and output three labelled sections.\n\
            \n\
            TRIPLES\n\
            Emit about {target} triples for this excerpt — as many as it genuinely\n\
            supports, and no filler to reach the number. Longer excerpts carry more\n\
            detail and must yield proportionally more; a handful from a long excerpt\n\
            discards most of its content.\n"
        )
    } else {
        "You read a conversation excerpt and output three labelled sections.\n\
        \n\
        TRIPLES\n"
            .to_string()
    };
    let system = header + "\
        Lines of subject|relation|object capturing CONCRETE answerable detail:\n\
        names, places, numbers, objects, activities, events and when they happened.\n\
        Use the speaker's name as subject, never a pronoun. Resolve 'I'/'you'/'she'.\n\
        The excerpt begins with its date in brackets — for events, emit a triple\n\
        whose object ends with that date.\n\
        NEVER emit conversational-act triples — who thinks, feels, praises,\n\
        agrees, appreciates or supports whom. They discard the fact the turn\n\
        actually carried, and because they name both speakers they match every\n\
        later question and crowd out the real answer. Extract what the turn is\n\
        ABOUT, not the speaker's reaction to it.\n\
        BAD  melanie|appreciates|caroline's friendship\n\
        BAD  melanie|thinks|caroline is brave\n\
        BAD  caroline|praised|melanie's work\n\
        BAD  caroline|is|lucky\n\
        If a turn says 'I carve out me-time each day: running, reading, violin',\n\
        emit melanie|does for self-care|running, reading, violin — not that the\n\
        other speaker approved of it.\n\
        GOOD caroline|researched|adoption agencies\n\
        GOOD caroline|is|a transgender woman\n\
        GOOD caroline|attended|lgbtq support group on 7 May 2023\n\
        \n\
        SUMMARY\n\
        One paragraph, max 60 words, covering what happened and what it meant to\n\
        the speakers. Include feelings, motives and outcomes — the things a triple\n\
        cannot hold.\n\
        \n\
        QUOTES\n\
        Up to 6 verbatim lines that carry detail a triple would lose.\n\
        \n\
        QUESTIONS\n\
        Up to 20 short natural questions a reader could answer from this excerpt,\n\
        phrased as someone would actually ask them later. Cover the specific\n\
        details: who did what, when, where, which thing, how many.\n\
        \n\
        Output the three section headers exactly. No other commentary.";
    let user = format!("Excerpt:\n\n{text}");

    // Budget scales with excerpt length. A fixed 1400 was enough for the three
    // capped sections plus ~6 triples, which is why triple yield stayed flat at
    // ~5.9 whether the excerpt was a 900-word LoCoMo session or a 2500-word BEAM
    // chunk — the model had no reason, and eventually no room, to emit more.
    let budget = (1400 + text.split_whitespace().count()).min(4000);
    let raw = match llm.chat(&system, &user, budget) {
        Some(r) => r,
        None => return Extraction::default(),
    };

    let mut out = Extraction::default();
    let mut section = "";
    for line in raw.lines() {
        let t = line.trim();
        let upper = t.to_uppercase();
        if upper.starts_with("TRIPLES") {
            section = "t";
            continue;
        } else if upper.starts_with("SUMMARY") {
            section = "s";
            continue;
        } else if upper.starts_with("QUESTIONS") {
            section = "?";
            continue;
        } else if upper.starts_with("QUOTES") {
            section = "q";
            continue;
        }
        if t.is_empty() {
            continue;
        }
        let t = t.trim_start_matches(['-', '*', '•']).trim();
        match section {
            "t" => {
                let parts: Vec<&str> = t.split('|').map(|p| p.trim()).collect();
                if parts.len() == 3
                    && !parts.iter().any(|p| p.is_empty() || p.len() > 80)
                    && out.triples.len() < max_triples
                {
                    out.triples.push((
                        parts[0].to_lowercase(),
                        parts[1].to_lowercase(),
                        parts[2].to_lowercase(),
                    ));
                }
            }
            "s" => {
                if !out.summary.is_empty() {
                    out.summary.push(' ');
                }
                out.summary.push_str(t);
            }
            "q" => {
                let q = t.trim_matches('"').trim();
                if q.len() > 20 && out.quotes.len() < 6 {
                    out.quotes.push(q.to_string());
                }
            }
            "?" => {
                let q = t.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ')')
                    .trim();
                if q.len() > 8 && out.questions.len() < 20 {
                    out.questions.push(q.to_string());
                }
            }
            _ => {}
        }
    }
    out
}

/// Extract `subject|relation|object` triples from a passage.
pub fn extract_triples(llm: &Llm, text: &str, max_triples: usize) -> Vec<(String, String, String)> {
    // Extraction is where the answers are lost: the LoCoMo loss attribution put
    // ~55% of wrong answers on facts that were never captured, against ~9% on
    // ranking. The earlier prompt produced relational filler — "melanie|
    // appreciates|caroline's friendship" — which is true, retrievable, and
    // answers nothing. Few-shot examples cost no extra call, so extraction
    // quality is free to improve while ingest speed stays untouched.
    let system = "You extract factual triples from conversation transcripts.\n\
        Output ONLY lines of the form subject|relation|object.\n\
        \n\
        Capture CONCRETE, ANSWERABLE detail:\n\
        - specific things: names, places, numbers, objects, activities\n\
        - events and when they happened\n\
        - what someone did, owns, plans, prefers, or is\n\
        \n\
        Do NOT emit vague relational filler. These are useless:\n\
        NEVER emit conversational-act triples — who thinks, feels, praises,\n\
        agrees, appreciates or supports whom. They discard the fact the turn\n\
        actually carried, and because they name both speakers they match every\n\
        later question and crowd out the real answer. Extract what the turn is\n\
        ABOUT, not the speaker's reaction to it.\n\
        BAD  melanie|appreciates|caroline's friendship\n\
        BAD  melanie|thinks|caroline is brave\n\
        BAD  caroline|praised|melanie's work\n\
        BAD  caroline|is|lucky\n\
        If a turn says 'I carve out me-time each day: running, reading, violin',\n\
        emit melanie|does for self-care|running, reading, violin — not that the\n\
        other speaker approved of it.\n\
        BAD  melanie|thinks|caroline makes life easier\n\
        \n\
        These are useful:\n\
        GOOD caroline|researched|adoption agencies\n\
        GOOD caroline|is|a transgender woman\n\
        GOOD melanie|ran|charity race for mental health\n\
        GOOD melanie|painted|a lake sunrise\n\
        GOOD caroline|attended|lgbtq support group on 7 May 2023\n\
        \n\
        Rules: use the speaker's name as subject, never a pronoun. Resolve 'I',\n\
        'you', 'she' to names. The excerpt begins with its date in brackets — when\n\
        an event is described, emit a triple whose object ends with that date.\n\
        Prefer many specific triples over few general ones. No commentary.";
    let user = format!(
        "Extract up to {max_triples} factual triples from this conversation excerpt.\n\n{text}{NO_THINK}"
    );

    // A failed call must not look like "this passage contained no facts".
    let raw = match llm.chat(system, &user, 900) {
        Some(r) => r,
        None => return Vec::new(),
    };

    let mut out = Vec::new();
    for line in raw.lines() {
        let line = line.trim().trim_start_matches(['-', '*', '•']).trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('|').map(|p| p.trim()).collect();
        if parts.len() != 3 {
            continue;
        }
        if parts.iter().any(|p| p.is_empty() || p.len() > 80) {
            continue;
        }
        out.push((
            parts[0].to_lowercase(),
            parts[1].to_lowercase(),
            parts[2].to_lowercase(),
        ));
        if out.len() >= max_triples {
            break;
        }
    }
    out
}

/// Generate an answer to `question` using only `context`.
pub fn answer(llm: &Llm, question: &str, context: &[String]) -> String {
    answer_with_limit(llm, question, context, 15)
}

/// Grade a long-form answer against the benchmark's own rubric.
///
/// BEAM does not ship short reference strings: its golds run 260-1450 characters
/// — enumerated orderings, multi-paragraph summaries, a required "I notice
/// contradictory information" construction — and every question carries an
/// explicit `rubric` list naming what the response must contain. Similarity to
/// the reference is the wrong test for that; satisfying the criteria is the
/// benchmark's own definition of correct.
pub fn judge_rubric(llm: &Llm, question: &str, rubric: &[String], gold: &str, got: &str) -> bool {
    if got.trim().is_empty() || looks_truncated(got) {
        return false;
    }
    if rubric.is_empty() {
        return judge(llm, question, gold, got);
    }
    // Abstaining is never correct for a question that has criteria to satisfy.
    if judge_abstention(got) {
        return false;
    }
    let criteria = rubric
        .iter()
        .enumerate()
        .map(|(i, r)| format!("{}. {r}", i + 1))
        .collect::<Vec<_>>()
        .join("\n");
    let system = "You grade a response against explicit criteria. Reply with \
        exactly one word: CORRECT or WRONG.\n\
        CORRECT if the response satisfies the substance of most criteria — the \
        key facts, ordering, or judgement they require are present, in any wording.\n\
        WRONG if it misses or contradicts the essential content, or is too vague \
        to satisfy them.";
    let user = format!(
        "Question: {question}\n\nCriteria the response must satisfy:\n{criteria}\n\n\
         Response:\n{got}{NO_THINK}\n\nVerdict:"
    );
    let verdict = llm.chat(system, &user, 200).unwrap_or_default();
    let v = strip_thinking(&verdict).to_uppercase();
    v.contains("CORRECT") && !v.contains("INCORRECT")
}

/// As `answer`, with an explicit length budget.
///
/// 15 words is right for LoCoMo's short free-text golds and catastrophically
/// wrong for BEAM, where a five-item ordering or a multi-paragraph summary is
/// the expected answer — `event_ordering` scored 0/40 purely because the reply
/// could not physically contain an ordered list.
pub fn answer_with_limit(
    llm: &Llm,
    question: &str,
    context: &[String],
    max_words: usize,
) -> String {
    // Inference is permitted, abstention is still required when there is no basis.
    //
    // The previous instruction — answer "using ONLY the provided context" and say
    // NOT MENTIONED otherwise — forbade exactly what LoCoMo's open-domain category
    // asks for: reasoning beyond what is literally stored ("what fields would she
    // be likely to pursue?"). Both systems scored ~0.02-0.11 there against mem0's
    // published 0.729, a 6.6x gap that was the prompt, not the memory. Adversarial
    // questions still need abstention, so the licence is to *infer from* the
    // context, never to invent without it.
    // Abstention must key on *subject absence*, not on the question being
    // speculative. Debug dumps showed the failure precisely: "Would Caroline
    // likely have Dr. Seuss books?" was answered NOT MENTIONED while the
    // retrieved context said "I've got lots of kids' books - classics". Every
    // open-domain miss was a "Would X...?" judgment question whose evidence was
    // present; the open-ended "What fields would she pursue?" form answered fine.
    // The model would infer, but would not commit to a likelihood verdict.
    let system = format!("You answer questions about a conversation using the provided memory \
        context. Reply with the answer only, at most {max_words} words, with no reasoning shown.\n\
        You may infer and draw reasonable conclusions from the context, including \
        likely preferences, motives or implications it supports.\n\
        If the question asks what someone would likely do or prefer, or whether \
        something is likely true, COMMIT TO A VERDICT — 'Yes', 'No', 'Likely yes' \
        or 'Likely no' plus a few words of basis. Declining such a question is a \
        wrong answer, not a safe one.\n\
        A context line may begin with its session date in brackets. When the text \
        states time relatively — 'last year', 'next month', 'the week before' — \
        resolve it against that date and answer with the absolute date, not the \
        relative phrase.\n\
        If the context gives no basis whatsoever for an answer, reply exactly: \
        NOT MENTIONED");
    let ctx = if context.is_empty() {
        "(no memories retrieved)".to_string()
    } else {
        context.join("\n")
    };
    let user = format!("Memory context:\n{ctx}\n\nQuestion: {question}{NO_THINK}\nAnswer:");
    // Budget must leave room for any preamble the model emits before the answer.
    // At 60 tokens the reply was truncated mid-deliberation and came back empty,
    // which scored zero across every category.
    let budget = (max_words * 6).max(500);
    let first = llm.chat(&system, &user, budget).unwrap_or_default();
    if !first.trim().is_empty() {
        return first;
    }
    // A blank generation is a harness failure, not a wrong answer, and scoring it
    // as a miss silently understates whichever system triggered it. One retry with
    // a blunter instruction. Applied to every system equally.
    let retry_system = format!(
        "Answer the question from the context in at most {max_words} words. \
         Output the answer text only. If the context lacks it, output: NOT MENTIONED"
    );
    llm.chat(&retry_system, &user, budget).unwrap_or_default()
}

/// Judge whether `got` conveys the same fact as `gold`.
///
/// LoCoMo answers are short free text ("7 May 2023", "Adoption agencies"), so
/// exact match is far too strict and substring match too generous. This is the
/// protocol the published LoCoMo comparisons use.
pub fn judge(llm: &Llm, question: &str, gold: &str, got: &str) -> bool {
    if got.trim().is_empty() {
        return false;
    }
    // An abstention is never a correct answer to an answerable question, and no
    // judge model gets a vote on that. A local judge was found grading literal
    // "NOT MENTIONED" replies as CORRECT, which made an entire run's single-hop
    // score fictitious — every "correct" answer was an abstention or a truncated
    // fragment. A prompt cannot be trusted to hold this invariant; code can.
    if judge_abstention(got) || looks_truncated(got) {
        return false;
    }
    // Cheap exact/substring agreement short-circuits a model call.
    let g = gold.trim().to_lowercase();
    let a = got.trim().to_lowercase();
    if !g.is_empty() && (a == g || a.contains(&g)) {
        return true;
    }

    if let Ok(path) = std::env::var("LOCOMO_JUDGE_LOG") {
        use std::io::Write as _;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(
                f,
                "{}",
                serde_json::json!({"q": question, "gold": gold, "got": got})
            );
        }
    }
    // Partial credit, which is the standard published LoCoMo evaluations use.
    //
    // A strict-binary judge scored a sample at 12.4% where partial credit scored
    // the identical answers at 21.6% — the measured score nearly doubles from the
    // grading rule alone. Every disagreement was the same shape: a multi-item
    // reference ("beach, mountains, forest") answered with a correct subset
    // ("forest"). Comparing a strict internal score against partial-credit
    // published figures understates this system by ~9 points and makes the
    // comparison meaningless, so the standards are aligned deliberately and
    // stated wherever the number is reported.
    let system = "You grade answers against a reference. Reply with exactly one \
        word: CORRECT or WRONG.\n\
        CORRECT if the answer captures a substantive part of the reference and \
        contradicts nothing in it. A reference listing several items is CORRECT if \
        the answer gives at least one of them. Different wording, paraphrase, or \
        extra non-contradicting detail is CORRECT.\n\
        WRONG if the answer is factually different, unrelated, empty, or says the \
        information is not present.";
    let user =
        format!("Question: {question}\nReference answer: {gold}\nGiven answer: {got}{NO_THINK}");
    // Was 10 tokens. A reasoning model spends that before reaching its verdict, so
    // the word CORRECT never appeared and *every* answer was graded wrong —
    // producing a uniform 0.00 that looked like a real (catastrophic) result.
    llm.chat(system, &user, 200)
        .map(|r| r.to_uppercase().contains("CORRECT"))
        .unwrap_or(false)
}

/// Whether the supplied evidence is sufficient to answer the question.
///
/// Replaces a substring test that could not tell "extraction missed this" from
/// "this answer was never a literal string". 63% of LoCoMo gold answers appear
/// nowhere verbatim in the source dialogue, so a substring check charges every
/// inference-required question to the extraction stage. That ambiguity
/// misdirected four rounds of optimisation at retrieval, which held 16% of the
/// losses, while extraction held 52%.
pub fn evidence_sufficient(llm: &Llm, question: &str, gold: &str, evidence: &[String]) -> bool {
    if evidence.is_empty() {
        return false;
    }
    // Cheap agreement short-circuit before spending a model call.
    let g = gold.trim().to_lowercase();
    if !g.is_empty() && evidence.iter().any(|e| e.to_lowercase().contains(&g)) {
        return true;
    }
    let system = "You judge whether evidence is SUFFICIENT to answer a question. \
        Reply with exactly one word: YES or NO. \
        Answer YES if a careful reader could derive the reference answer from the \
        evidence, even by inference or paraphrase. NO if the evidence lacks it.";
    let user = format!(
        "Question: {question}\nReference answer: {gold}\nEvidence:\n{}",
        evidence.join("\n")
    );
    llm.chat(system, &user, 200)
        .map(|r| r.to_uppercase().contains("YES"))
        .unwrap_or(false)
}

/// Whether a reply is a truncated reasoning fragment rather than an answer.
///
/// Chain-of-thought that ran out of budget ends mid-clause and contains no
/// answer; grading it on content lets connectives like "Thus," score as correct.
fn looks_truncated(got: &str) -> bool {
    let t = got.trim();
    if t.is_empty() {
        return true;
    }
    let lower = t.to_lowercase();
    if lower.starts_with("thus,")
        || lower.starts_with("moreover,")
        || lower.starts_with("therefore,")
        || lower.starts_with("we must")
        || lower.starts_with("so the answer")
        || lower.starts_with("the user")
    {
        return true;
    }
    // Ends on a dangling connective or opening clause.
    t.ends_with(',') || t.ends_with("and") || t.ends_with("but") || t.ends_with("the")
}

/// Judge an adversarial question, where the correct behaviour is to abstain.
///
/// LoCoMo's category 5 has no answer in the conversation. Scoring it the same way
/// as the rest would reward a system that confabulates fluently, which is the
/// specific failure these questions exist to catch.
pub fn judge_abstention(got: &str) -> bool {
    let a = got.trim().to_lowercase();
    // An empty generation is a harness failure, not an abstention. Counting it as
    // one handed a perfect adversarial score to runs where the generator was
    // simply returning nothing — 100% on a category the system never answered.
    if a.is_empty() {
        return false;
    }
    a.contains("not mentioned")
        || a.contains("no information")
        || a.contains("does not")
        || a.contains("doesn't")
        || a.contains("cannot")
        || a.contains("can't")
        || a.contains("unknown")
}
