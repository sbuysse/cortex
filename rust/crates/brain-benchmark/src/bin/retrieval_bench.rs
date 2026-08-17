//! Retrieval-quality benchmark — the axis the field competes on.
//!
//! `cargo run -p brain-benchmark --bin retrieval-bench [-- --json]`

use brain_benchmark::adapters::{CortexAdapter, ExternalAdapter, Hoarder};
use brain_benchmark::scoring::Report;
use brain_benchmark::{retrieval, MemorySystem};

fn external(label: &str, env_var: &str, worker: &str) -> Option<Box<dyn MemorySystem>> {
    let python = std::env::var(env_var).ok()?;
    let path = format!("{}/workers/{}", env!("CARGO_MANIFEST_DIR"), worker);
    match ExternalAdapter::spawn(label, &python, &[&path]) {
        Ok(a) => Some(Box::new(a)),
        Err(e) => {
            eprintln!("could not start {label}: {e}");
            None
        }
    }
}

fn main() {
    let json = std::env::args().any(|a| a == "--json");

    let mut systems: Vec<Box<dyn MemorySystem>> = vec![
        Box::new(Hoarder::new()),
        Box::new(CortexAdapter::new()),
    ];
    if let Some(a) = external("mem0 2.0.14", "MEM0_PYTHON", "mem0_worker.py") {
        systems.push(a);
    } else {
        eprintln!("mem0 not scored — set MEM0_PYTHON to a python with mem0ai installed");
    }

    let reports: Vec<Report> = systems
        .iter_mut()
        .map(|s| {
            let name = s.name().to_string();
            Report::new(&name, retrieval::all(s.as_mut()))
        })
        .collect();

    if json {
        println!("{}", serde_json::to_string_pretty(&reports).unwrap());
        return;
    }

    println!("\nRETRIEVAL BENCHMARK");
    println!("recall@k and MRR. Two of four dimensions favour dense vector search.\n");

    let names: Vec<String> = reports
        .first()
        .map(|r| r.scenarios.iter().map(|s| s.scenario.clone()).collect())
        .unwrap_or_default();

    print!("{:<46}", "system");
    for n in &names {
        print!("{n:>13}");
    }
    println!("{:>10}", "mean");
    println!("{}", "-".repeat(46 + 13 * names.len() + 10));

    for r in &reports {
        print!("{:<46}", r.system);
        for n in &names {
            print!("{:>13.2}", r.get(n).map(|s| s.score).unwrap_or(0.0));
        }
        println!("{:>10.2}", r.curation_score);
    }

    println!("\ndetail");
    for r in &reports {
        println!("\n  {}", r.system);
        for s in &r.scenarios {
            println!("    {:<12} {:.2}  {}", s.scenario, s.score, s.detail);
        }
    }
    println!();
}
