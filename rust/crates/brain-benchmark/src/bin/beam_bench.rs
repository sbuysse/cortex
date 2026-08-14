//! BEAM runner — long-horizon memory at 100K-10M token scale.
//!
//! `BEAM_DATA=beam_100k.json cargo run -p brain-benchmark --bin beam-bench`

use brain_benchmark::adapters::{CortexAdapter, ExternalAdapter};
use brain_benchmark::beam::{self, BeamReport};
use brain_benchmark::llm::Llm;
use brain_benchmark::MemorySystem;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let data = std::env::var("BEAM_DATA").unwrap_or_else(|_| "beam_100k.json".into());
    let n = env_usize("BEAM_CONVS", 20);
    let per_cat = env_usize("BEAM_PER_CATEGORY", 2);
    let wanted: Vec<String> = std::env::var("BEAM_SYSTEMS")
        .unwrap_or_else(|_| "cortex".into())
        .split(',')
        .map(|s| s.trim().to_lowercase())
        .collect();

    let conversations = match beam::load(&data) {
        Ok(c) => c.into_iter().take(n).collect::<Vec<_>>(),
        Err(e) => {
            eprintln!("could not load BEAM data: {e}");
            std::process::exit(1);
        }
    };

    let llm = Llm::from_env();
    if let Err(why) = llm.health_check() {
        eprintln!("LLM endpoint unreachable: {why}");
        std::process::exit(1);
    }
    let extractor = Llm::extractor_from_env();

    let chunks: usize = conversations.iter().map(|c| c.chunks.len()).sum();
    let qs: usize = conversations
        .iter()
        .map(|c| beam::stratified(&c.questions, per_cat).len())
        .sum();
    eprintln!(
        "BEAM: {} conversations, {} chunks, {} questions sampled",
        conversations.len(),
        chunks,
        qs
    );
    eprintln!("extract: {} | answer+judge: {}", extractor.model(), llm.model());

    let mut reports: Vec<BeamReport> = Vec::new();

    if wanted.iter().any(|w| w == "cortex") {
        let mut c = CortexAdapter::new()
            .with_llm(Llm::extractor_from_env().sharing_stats_with(&llm));
        eprintln!("\n=== {} ===", c.name());
        reports.push(beam::run(&mut c, &conversations, &llm, per_cat, true));
    }

    if wanted.iter().any(|w| w == "mem0") {
        if let Ok(python) = std::env::var("MEM0_PYTHON") {
            let path = format!("{}/workers/mem0_worker.py", env!("CARGO_MANIFEST_DIR"));
            unsafe {
                std::env::set_var("MEM0_INFER", "1");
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
                    reports.push(beam::run(&mut m, &conversations, &llm, per_cat, true));
                }
                Err(e) => eprintln!("could not start mem0: {e}"),
            }
        }
    }

    let mut rejected = Vec::new();
    reports.retain(|r| match beam::validate(r) {
        Ok(()) => true,
        Err(w) => {
            rejected.push((r.system.clone(), w));
            false
        }
    });
    for (s, w) in &rejected {
        eprintln!("REJECTED {s}: {w}");
    }

    println!("\nBEAM BENCHMARK ({} conversations, {} questions)", conversations.len(), qs);
    println!("extract = {} | answer+judge = {}\n", extractor.model(), llm.model());

    for r in &reports {
        println!("{} — {}/{} = {:.3}", r.system, r.correct, r.asked, r.overall());
        for c in &r.per_category {
            println!("    {:<26} {:>3}/{:<3} = {:.2}", c.name, c.correct, c.asked, c.accuracy());
        }
        println!(
            "    ingest {:.0}s ({} chunks, {} items), query {:.0}s",
            r.ingest_secs, r.chunks_ingested, r.items_stored, r.query_secs
        );
    }

    let usd = brain_benchmark::llm::spend_usd();
    if usd > 0.0 {
        println!("\napi spend this run: ${usd:.3}");
    }
    if let Ok(p) = std::env::var("BEAM_JSON_OUT") {
        if let Ok(j) = serde_json::to_string_pretty(&reports) {
            let _ = std::fs::write(&p, j);
        }
    }
}
