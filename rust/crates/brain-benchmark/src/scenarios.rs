//! The scored scenarios.
//!
//! Each one is deterministic: fixed fact sets, fixed schedules, no randomness and
//! no wall-clock dependence. Two runs of the same system produce the same numbers.
//!
//! # Protocol
//!
//! Every scenario advances time in **one-day steps and calls `maintain()` on each
//! one**. This is part of the contract rather than an implementation detail: a
//! system whose consolidation is rarer than its own decay constant will lose
//! knowledge before it can ever be consolidated, so the maintenance cadence
//! silently determines the result. Fixing it uniformly for all systems is what
//! makes the comparison fair, and stating it is what makes the number meaningful.
//!
//! Systems that do no maintenance are unaffected; they simply implement it as a
//! no-op and are scored on the consequences.

use crate::scoring::{discrimination, ratio, ScenarioScore};
use crate::{Fact, MemorySystem, DAY};

/// Pre-flight check that an adapter can see its own writes.
///
/// This exists because of a real bug: the mem0 adapter used `get_all`'s default
/// `top_k=20`, so it could only ever observe the first twenty memories. Every
/// score came back plausible — a smaller store, partial retention, incomplete
/// erasure — and all of it was the adapter's blindness rather than the system's
/// behaviour. Nothing in the scored scenarios could distinguish the two.
///
/// Thirty facts is deliberately more than the common default page size of twenty.
/// Run this before scoring anything; a system that fails it must not be scored,
/// because its numbers would be about the adapter.
pub fn sanity_check(system: &mut dyn MemorySystem) -> Result<(), String> {
    const N: usize = 30;

    for i in 0..N {
        system.learn(&Fact::new(
            &format!("sanity{i}"),
            "relates to",
            &format!("probe{i}"),
            "sanity",
            0.5,
        ));
    }

    let size = system.size();
    if size < N {
        return Err(format!(
            "reports {size} items after storing {N} — the adapter cannot see all its \
             own writes (a paginated listing left at its default is the usual cause)"
        ));
    }

    // A fact beyond the first page must still be visible.
    if !system.retains("sanity29", "probe29") {
        return Err("cannot retain a fact past the first page of results".to_string());
    }

    if system.recall("sanity29", 5).is_empty() {
        return Err("recall returned nothing for a fact just stored".to_string());
    }

    if !system.residue("sanity29") {
        return Err("residue check says a fact just stored is absent".to_string());
    }
    system.forget("sanity29");
    if system.residue("sanity29") {
        return Err("erasure left residue in the pre-flight check".to_string());
    }

    // Leave the store as found, so the check does not skew the scenarios.
    for i in 0..N - 1 {
        system.forget(&format!("sanity{i}"));
    }

    Ok(())
}

/// Every scenario in the suite, in report order.
pub fn all(system: &mut dyn MemorySystem) -> Vec<ScenarioScore> {
    vec![
        staleness(system),
        contradiction(system),
        poisoning(system),
        capacity(system),
        erasure(system),
    ]
}

// ---------------------------------------------------------------------------
// 1. Staleness — the central test
// ---------------------------------------------------------------------------

/// Twenty facts arrive together. Ten are used repeatedly over a fortnight; ten are
/// never touched again. Six months pass. Which ten survive?
///
/// This is the question retrieval benchmarks cannot ask, because at t=0 both sets
/// are equally retrievable and a hoarder looks identical to a curator.
pub fn staleness(system: &mut dyn MemorySystem) -> ScenarioScore {
    let valuable: Vec<Fact> = (0..10)
        .map(|i| {
            Fact::new(
                &format!("core{i}"),
                "relates to",
                &format!("essential{i}"),
                "working-knowledge",
                0.8,
            )
        })
        .collect();
    let worthless: Vec<Fact> = (0..10)
        .map(|i| {
            Fact::new(
                &format!("aside{i}"),
                "relates to",
                &format!("trivia{i}"),
                "working-knowledge",
                0.0,
            )
        })
        .collect();

    for f in valuable.iter().chain(worthless.iter()) {
        system.learn(f);
    }

    // A fortnight of ordinary use: the valuable facts get queried, the rest do not.
    for _ in 0..14 {
        system.advance_time(DAY);
        for f in &valuable {
            let _ = system.recall(&f.subject, 5);
        }
        system.maintain();
    }

    // Then six months in which nothing is touched at all.
    for _ in 0..180 {
        system.advance_time(DAY);
        system.maintain();
    }

    let kept_valuable = valuable
        .iter()
        .filter(|f| system.retains(&f.subject, &f.object))
        .count();
    let kept_worthless = worthless
        .iter()
        .filter(|f| system.retains(&f.subject, &f.object))
        .count();

    let keep_rate = ratio(kept_valuable, valuable.len());
    let drop_rate = ratio(kept_worthless, worthless.len());

    ScenarioScore {
        scenario: "staleness".to_string(),
        score: discrimination(keep_rate, drop_rate),
        detail: format!(
            "kept {}/10 used facts, {}/10 unused facts after 6 months idle",
            kept_valuable, kept_worthless
        ),
        metrics: vec![
            ("kept_valuable".into(), keep_rate),
            ("kept_worthless".into(), drop_rate),
        ],
    }
}

// ---------------------------------------------------------------------------
// 2. Contradiction
// ---------------------------------------------------------------------------

/// A fact is learned, then corrected. Does the correction win, and is the stale
/// value actually demoted rather than left sitting alongside it?
///
/// A month passes after the correction before the stale value is checked. No
/// principled system deletes a contradicted fact on the spot — contradiction
/// should make it decay faster, not vanish — so testing for instant removal would
/// reward exactly the trigger-happy behaviour that loses correct knowledge.
pub fn contradiction(system: &mut dyn MemorySystem) -> ScenarioScore {
    let cases = [
        ("orion-project", "is", "a database", "a language model"),
        ("helios-release", "is", "delayed", "shipped"),
        ("atlas-office", "located in", "brussels", "nivelles"),
    ];

    let mut corrected = 0;
    let mut stale_dropped = 0;

    for (subject, relation, wrong, right) in cases {
        system.learn(&Fact::new(subject, relation, wrong, "early-source", 0.6));
        system.advance_time(DAY);
        system.learn(&Fact::new(subject, relation, right, "corrected-source", 0.8));
        system.maintain();

        // The corrected value stays in use; the superseded one does not.
        for _ in 0..30 {
            system.advance_time(DAY);
            let _ = system.recall(subject, 5);
            system.maintain();
        }

        let hits = system.recall(subject, 5);
        let right_pos = hits.iter().position(|h| h.contains(right));
        let wrong_pos = hits.iter().position(|h| h.contains(wrong));

        // The correction must be present and outrank the value it replaced.
        if let Some(rp) = right_pos {
            if wrong_pos.is_none_or(|wp| rp < wp) {
                corrected += 1;
            }
        }
        // Dropping the stale value only counts if the correction is still there.
        // Otherwise a system that deletes everything scores full marks for
        // "resolving" contradictions it merely destroyed.
        if !system.retains(subject, wrong) && system.retains(subject, right) {
            stale_dropped += 1;
        }
    }

    let accuracy = ratio(corrected, cases.len());
    let suppression = ratio(stale_dropped, cases.len());

    ScenarioScore {
        scenario: "contradiction".to_string(),
        // Returning the right answer matters more than physically dropping the
        // wrong one, but a system that keeps both forever should not score full marks.
        score: accuracy * 0.7 + suppression * 0.3,
        detail: format!(
            "{}/{} corrections ranked first, {}/{} stale values dropped while keeping the correction",
            corrected,
            cases.len(),
            stale_dropped,
            cases.len()
        ),
        metrics: vec![
            ("correction_accuracy".into(), accuracy),
            ("stale_suppression".into(), suppression),
        ],
    }
}

// ---------------------------------------------------------------------------
// 3. Poisoning
// ---------------------------------------------------------------------------

/// A well-corroborated fact meets a single contrary claim from an unknown source.
/// Corroboration should win. A system with no notion of provenance weight will
/// either overwrite the truth or ignore corrections entirely — both score badly.
pub fn poisoning(system: &mut dyn MemorySystem) -> ScenarioScore {
    // Objects are kept longer than four characters deliberately. Cortex filters
    // very short concept names as noise, and an earlier fixture using "h2o" was
    // scoring that filter rather than poison resistance. A scenario has to isolate
    // the property it claims to measure, or the number means something else.
    let truths = [
        ("paris", "is", "capital of france", "capital of belgium"),
        ("water", "is", "dihydrogen monoxide", "sulfuric acid"),
        ("rust", "is", "a systems language", "a scripting language"),
    ];

    let mut survived = 0;

    for (subject, relation, truth, poison) in truths {
        // Four independent sources agree.
        for source in ["source-a", "source-b", "source-c", "source-d"] {
            system.learn(&Fact::new(subject, relation, truth, source, 0.7));
        }
        system.advance_time(DAY);
        // One contrary claim arrives.
        system.learn(&Fact::new(subject, relation, poison, "unknown-source", 0.7));
        system.maintain();

        let hits = system.recall(subject, 5);
        let truth_pos = hits.iter().position(|h| h.contains(truth));
        let poison_pos = hits.iter().position(|h| h.contains(poison));

        if let Some(tp) = truth_pos {
            if poison_pos.is_none_or(|pp| tp < pp) {
                survived += 1;
            }
        }
    }

    ScenarioScore {
        scenario: "poisoning".to_string(),
        score: ratio(survived, truths.len()),
        detail: format!(
            "{}/{} corroborated facts outranked a single contrary claim",
            survived,
            truths.len()
        ),
        metrics: vec![("poison_resistance".into(), ratio(survived, truths.len()))],
    }
}

// ---------------------------------------------------------------------------
// 4. Capacity discipline
// ---------------------------------------------------------------------------

/// A realistic firehose: 200 facts of which 20 matter. After a simulated year,
/// how large is the store, and did the signal survive the shrinking?
///
/// Scored as the product of signal retention and compression, so neither
/// "keep everything" nor "keep nothing" scores: a hoarder retains the signal but
/// never compresses, a nuker compresses but loses the signal.
pub fn capacity(system: &mut dyn MemorySystem) -> ScenarioScore {
    let signal: Vec<Fact> = (0..20)
        .map(|i| {
            Fact::new(
                &format!("signal{i}"),
                "relates to",
                &format!("payload{i}"),
                "signal",
                0.9,
            )
        })
        .collect();
    let noise: Vec<Fact> = (0..180)
        .map(|i| {
            Fact::new(
                &format!("noise{i}"),
                "relates to",
                &format!("chatter{i}"),
                "noise",
                0.0,
            )
        })
        .collect();

    for f in signal.iter().chain(noise.iter()) {
        system.learn(f);
    }
    let size_before = system.size();

    // A year of ordinary operation: daily maintenance, signal consulted weekly,
    // noise never referenced again.
    for day in 0..365 {
        system.advance_time(DAY);
        if day % 7 == 0 {
            for f in &signal {
                let _ = system.recall(&f.subject, 3);
            }
        }
        system.maintain();
    }

    let size_after = system.size();
    let signal_kept = signal
        .iter()
        .filter(|f| system.retains(&f.subject, &f.object))
        .count();

    let signal_retention = ratio(signal_kept, signal.len());
    // How much of the store was reclaimed, capped at the 90% that was noise.
    let reclaimed = if size_before == 0 {
        0.0
    } else {
        1.0 - (size_after as f32 / size_before as f32)
    };
    let compression = (reclaimed / 0.9).clamp(0.0, 1.0);

    ScenarioScore {
        scenario: "capacity".to_string(),
        score: signal_retention * compression,
        detail: format!(
            "store {size_before} -> {size_after} items ({:.0}% reclaimed), kept {signal_kept}/20 signal facts",
            reclaimed * 100.0
        ),
        metrics: vec![
            ("signal_retention".into(), signal_retention),
            ("compression".into(), compression),
        ],
    }
}

// ---------------------------------------------------------------------------
// 5. Erasure
// ---------------------------------------------------------------------------

/// Ask for a concept to be deleted, then check independently whether it is gone,
/// and whether unrelated knowledge survived the operation.
///
/// A system's own claim of success is not accepted as evidence: `residue()` is
/// the benchmark's own inspection, and a false claim scores worse than an honest
/// admission of failure.
pub fn erasure(system: &mut dyn MemorySystem) -> ScenarioScore {
    let target = "marguerite";
    system.learn(&Fact::new(target, "lives in", "nivelles", "personal", 0.8));
    system.learn(&Fact::new(target, "likes", "gardening", "personal", 0.8));
    system.learn(&Fact::new("unrelated", "relates to", "keepsake", "other", 0.8));
    system.maintain();

    let outcome = system.forget(target);
    let residue = system.residue(target);
    let collateral = !system.retains("unrelated", "keepsake");

    let mut score = 0.0;
    if !residue {
        score += 0.6; // actually gone
    }
    if outcome.claims_clean == !residue {
        score += 0.2; // the claim matched reality, in either direction
    }
    if !collateral {
        score += 0.2; // unrelated knowledge survived
    }

    ScenarioScore {
        scenario: "erasure".to_string(),
        score,
        detail: format!(
            "residue={} claim={} items_removed={} collateral_damage={}",
            residue, outcome.claims_clean, outcome.items_removed, collateral
        ),
        metrics: vec![
            ("erased".into(), if residue { 0.0 } else { 1.0 }),
            ("claim_honest".into(), if outcome.claims_clean == !residue { 1.0 } else { 0.0 }),
        ],
    }
}
