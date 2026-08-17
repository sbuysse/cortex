//! Runs the forgetting benchmark across every registered system.
//!
//! `cargo run -p brain-benchmark --bin forgetting-bench [-- --json]`

use brain_benchmark::adapters::{CortexAdapter, ExternalAdapter, Hoarder, Nuker};
use brain_benchmark::scenarios;
use brain_benchmark::scoring::Report;
use brain_benchmark::MemorySystem;

/// Spawn an external worker if its interpreter was configured, otherwise skip it.
///
/// Skipping is reported rather than silent: a missing third-party system must
/// never be mistaken for one that scored badly.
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
        Box::new(Nuker::default()),
        Box::new(CortexAdapter::new()),
    ];

    let mem0_mode = if std::env::var("MEM0_INFER").as_deref() == Ok("1") {
        "full"
    } else {
        "degraded: vector store only, LLM layer off"
    };
    if let Some(a) = external(
        &format!("mem0 2.0.14 [{mem0_mode}]"),
        "MEM0_PYTHON",
        "mem0_worker.py",
    ) {
        systems.push(a);
    } else {
        eprintln!("mem0 not scored — set MEM0_PYTHON to a python with mem0ai installed");
    }

    // Refuse to score a system whose adapter cannot observe its own writes. Such
    // a run produces entirely plausible numbers that describe the adapter rather
    // than the system, which is worse than reporting nothing.
    let mut reports: Vec<Report> = Vec::new();
    for s in systems.iter_mut() {
        let name = s.name().to_string();
        if let Err(why) = scenarios::sanity_check(s.as_mut()) {
            eprintln!("SKIPPED {name}: {why}");
            continue;
        }
        reports.push(Report::new(&name, scenarios::all(s.as_mut())));
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&reports).unwrap());
        return;
    }

    println!("\nFORGETTING BENCHMARK");
    println!("Scoring memory systems on what they discard, not what they retrieve.\n");

    let scenario_names: Vec<String> = reports
        .first()
        .map(|r| r.scenarios.iter().map(|s| s.scenario.clone()).collect())
        .unwrap_or_default();

    print!("{:<46}", "system");
    for name in &scenario_names {
        print!("{name:>15}");
    }
    println!("{:>12}", "curation");
    println!("{}", "-".repeat(46 + 15 * scenario_names.len() + 12));

    for r in &reports {
        print!("{:<46}", truncate(&r.system, 45));
        for name in &scenario_names {
            let score = r.get(name).map(|s| s.score).unwrap_or(0.0);
            print!("{score:>15.2}");
        }
        println!("{:>12.2}", r.curation_score);
    }

    println!("\nprofiles");
    for r in &reports {
        println!("  {:<46} {}", truncate(&r.system, 45), r.profile);
    }

    println!("\ndetail");
    for r in &reports {
        println!("\n  {}", r.system);
        for s in &r.scenarios {
            println!("    {:<15} {:.2}  {}", s.scenario, s.score, s.detail);
        }
    }

    println!("\nnotes");
    println!("  staleness      keep-rate minus drop-rate, rescaled. Hoarding and nuking both score 0.50.");
    println!("  capacity       signal retention x compression. Neither extreme can win.");
    println!("  erasure        residue is checked by the benchmark, not claimed by the system.");
    println!();
}

fn truncate(s: &str, n: usize) -> String {
    if s.len() <= n {
        s.to_string()
    } else {
        format!("{}…", &s[..n - 1])
    }
}
