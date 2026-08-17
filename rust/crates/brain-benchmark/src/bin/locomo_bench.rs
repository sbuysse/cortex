//! LoCoMo runner.
//!
//! ```bash
//! LOCOMO_DATA=/path/to/locomo10.json \
//! OLLAMA_URL=http://localhost:11434 \
//! MEM0_PYTHON=/path/to/venv/bin/python \
//!   cargo run --release -p brain-benchmark --bin locomo-bench
//! ```
//!
//! Knobs: `LOCOMO_CONVS` (default 10), `LOCOMO_PER_CATEGORY` (default 6),
//! `LOCOMO_MODEL` (default qwen3:30b-a3b), `LOCOMO_SYSTEMS` (comma list).

use brain_benchmark::adapters::{CortexAdapter, ExternalAdapter};
use brain_benchmark::llm::Llm;
use brain_benchmark::locomo::{self, LocomoReport};
use brain_benchmark::MemorySystem;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let data = std::env::var("LOCOMO_DATA").unwrap_or_else(|_| "locomo10.json".into());
    let n_convs = env_usize("LOCOMO_CONVS", 10);
    let per_category = env_usize("LOCOMO_PER_CATEGORY", 6);
    let wanted: Vec<String> = std::env::var("LOCOMO_SYSTEMS")
        .unwrap_or_else(|_| "cortex,mem0".into())
        .split(',')
        .map(|s| s.trim().to_lowercase())
        .collect();

    let conversations = match locomo::load(&data) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("could not load LoCoMo data: {e}");
            std::process::exit(1);
        }
    };
    let conversations: Vec<_> = conversations.into_iter().take(n_convs).collect();

    let llm = Llm::from_env();
    if let Err(why) = llm.health_check() {
        eprintln!("LLM endpoint is not reachable: {why}");
        eprintln!("refusing to start — a run against a dead endpoint produces scores that describe an empty store");
        std::process::exit(1);
    }
    let total_q: usize = conversations
        .iter()
        .map(|c| locomo::stratified(&c.questions, per_category).len())
        .sum();

    eprintln!(
        "LoCoMo: {} conversations, {} sessions, {} questions sampled ({} per category per conv)",
        conversations.len(),
        conversations.iter().map(|c| c.sessions.len()).sum::<usize>(),
        total_q,
        per_category
    );
    let judge = Llm::judge_from_env();
    let extractor = Llm::extractor_from_env();
    eprintln!("judge: {}", judge.model());
    eprintln!(
        "extract: {} | answer+judge: {} @ {}",
        extractor.model(),
        llm.model(),
        std::env::var("OLLAMA_URL").unwrap_or_default()
    );

    let mut reports: Vec<LocomoReport> = Vec::new();

    if wanted.iter().any(|w| w == "cortex") {
        // Share failure counters so the runner's abort check sees the adapter's
        // extraction failures, not just its own answering/judging calls.
        let mut cortex = CortexAdapter::new()
            .with_llm(Llm::extractor_from_env().sharing_stats_with(&llm));
        eprintln!("\n=== {} ===", cortex.name());
        reports.push(locomo::run(
            &mut cortex,
            &conversations,
            &llm,
            per_category,
            true,
        ));
    }

    if wanted.iter().any(|w| w == "mem0") {
        match std::env::var("MEM0_PYTHON") {
            Ok(python) => {
                let path = format!("{}/workers/mem0_worker.py", env!("CARGO_MANIFEST_DIR"));
                // Raw-text ingestion always infers: switching mem0's LLM layer off
                // here would measure its vector store alone and understate it.
                unsafe {
                    std::env::set_var("MEM0_INFER", "1");
                    // Same extractor as Cortex — the comparison is only meaningful
                    // if neither system gets a better model than the other.
                    if extractor.model().starts_with("gpt-") {
                        std::env::set_var("MEM0_LLM", "openai");
                    } else {
                        std::env::set_var("MEM0_LLM", "ollama");
                    }
                    std::env::set_var("MEM0_LLM_MODEL", extractor.model());
                }
                match ExternalAdapter::spawn("mem0 2.0.14 [full]", &python, &[&path]) {
                    Ok(mut m) => {
                        eprintln!("\n=== {} ===", m.name());
                        reports.push(locomo::run(
                            &mut m,
                            &conversations,
                            &llm,
                            per_category,
                            true,
                        ));
                        if let Some(f) = m.failure() {
                            eprintln!("WARNING: mem0 worker failed during the run: {f}");
                        }
                    }
                    Err(e) => eprintln!("could not start mem0: {e}"),
                }
            }
            Err(_) => eprintln!("mem0 skipped — set MEM0_PYTHON"),
        }
    }

    // Refuse to publish a score from a system that did not actually ingest.
    let mut rejected: Vec<(String, String)> = Vec::new();
    reports.retain(|r| match locomo::validate(r) {
        Ok(()) => true,
        Err(why) => {
            rejected.push((r.system.clone(), why));
            false
        }
    });
    for (sys, why) in &rejected {
        eprintln!("REJECTED {sys}: {why}");
    }

    // -- report --------------------------------------------------------------
    println!("\nLOCOMO BENCHMARK");
    println!(
        "{} conversations, {} questions each system\nextract = {} (shared) | answer+judge = {} (shared)\n",
        conversations.len(),
        total_q,
        extractor.model(),
        llm.model()
    );

    print!("{:<38}", "system");
    for c in 1..=5u8 {
        print!("{:>13}", locomo::category_name(c));
    }
    println!("{:>10}{:>12}", "overall", "ingest(s)");
    println!("{}", "-".repeat(38 + 13 * 5 + 22));

    for r in &reports {
        print!("{:<38}", &r.system[..r.system.len().min(37)]);
        for c in 1..=5u8 {
            let acc = r
                .per_category
                .iter()
                .find(|x| x.category == c)
                .map(|x| x.accuracy())
                .unwrap_or(0.0);
            print!("{acc:>13.2}");
        }
        println!("{:>10.2}{:>12.0}", r.overall(), r.ingest_secs);
    }

    // Paired significance test — the only defensible way to compare two systems
    // answering an identical question set.
    if reports.len() >= 2 {
        let (a, b) = (&reports[0], &reports[1]);
        if let Some((a_only, b_only, chi, p)) = locomo::mcnemar(a, b) {
            println!(
                "\nMcNemar (paired): {} won {} questions the other missed, {} the reverse",
                a.system.split_whitespace().next().unwrap_or("A"),
                a_only,
                b_only
            );
            println!("  chi2 = {chi:.2}, p = {p:.4}");
            println!(
                "  {}",
                if p < 0.05 {
                    "significant at p<0.05"
                } else {
                    "NOT significant — the gap is within noise"
                }
            );
        }
    }

    if std::env::var("LOCOMO_ANALYSE").is_ok() {
        println!("\nloss attribution (non-adversarial questions)");
        println!(
            "{:<40}{:>10}{:>16}{:>15}{:>20}",
            "system", "correct", "never extracted", "not retrieved", "retrieved but wrong"
        );
        for r in &reports {
            let l = &r.loss;
            let total = (l.correct + l.never_extracted + l.not_retrieved + l.retrieved_but_wrong)
                .max(1) as f32;
            println!(
                "{:<40}{:>10}{:>16}{:>15}{:>20}",
                &r.system[..r.system.len().min(39)],
                format!("{} ({:.0}%)", l.correct, 100.0 * l.correct as f32 / total),
                format!("{} ({:.0}%)", l.never_extracted, 100.0 * l.never_extracted as f32 / total),
                format!("{} ({:.0}%)", l.not_retrieved, 100.0 * l.not_retrieved as f32 / total),
                format!("{} ({:.0}%)", l.retrieved_but_wrong, 100.0 * l.retrieved_but_wrong as f32 / total),
            );
        }
        println!("\n  never extracted -> extraction is the ceiling; retrieval work cannot help");
        println!("  not retrieved   -> the answer is stored; ranking is the bottleneck");
        println!("  retrieved+wrong -> context was sufficient; generation or judging lost it");
    }

    println!("\ndetail");
    for r in &reports {
        println!(
            "\n  {} — {}/{} correct, {} items stored from {} sessions",
            r.system, r.correct, r.asked, r.items_stored, r.sessions_ingested
        );
        for c in &r.per_category {
            println!(
                "    {:<13} {:>3}/{:<3} = {:.2}",
                c.name,
                c.correct,
                c.asked,
                c.accuracy()
            );
        }
        println!(
            "    ingest {:.0}s, query {:.0}s",
            r.ingest_secs, r.query_secs
        );
    }

    let usd = brain_benchmark::llm::spend_usd();
    if usd > 0.0 {
        println!("\napi spend this run: ${usd:.3}");
    }

    if let Ok(path) = std::env::var("LOCOMO_JSON_OUT") {
        if let Ok(j) = serde_json::to_string_pretty(&reports) {
            let _ = std::fs::write(&path, j);
            eprintln!("\nwrote {path}");
        }
    }
    println!();
}
