//! Reference baselines that bracket the space.

use crate::{ErasureOutcome, Fact, MemorySystem};

/// Stores everything, forever, and ranks by recency.
///
/// This is the honest model of the status quo: a graph or vector store with no
/// eviction policy. It is not a strawman — it is what most deployed agent memory
/// actually does, and it scores perfectly on any retrieval-only benchmark.
pub struct Hoarder {
    facts: Vec<Fact>,
}

impl Default for Hoarder {
    fn default() -> Self {
        Self::new()
    }
}

impl Hoarder {
    pub fn new() -> Self {
        Self { facts: Vec::new() }
    }
}

impl MemorySystem for Hoarder {
    fn name(&self) -> &str {
        "hoarder (store-everything baseline)"
    }

    fn learn(&mut self, fact: &Fact) {
        self.facts.push(fact.clone());
    }

    fn recall(&mut self, query: &str, limit: usize) -> Vec<String> {
        let q = query.to_lowercase();
        // Most recent first — the usual default when there is no decay signal.
        self.facts
            .iter()
            .rev()
            .filter(|f| f.subject.to_lowercase().contains(&q) || q.contains(&f.subject.to_lowercase()))
            .take(limit)
            .map(|f| f.object.clone())
            .collect()
    }

    fn advance_time(&mut self, _secs: u64) {}

    fn maintain(&mut self) {}

    fn size(&mut self) -> usize {
        self.facts.len()
    }

    fn retains(&mut self, subject: &str, object: &str) -> bool {
        self.facts
            .iter()
            .any(|f| f.subject == subject && f.object == object)
    }

    fn forget(&mut self, concept: &str) -> ErasureOutcome {
        let before = self.facts.len();
        let needle = concept.to_lowercase();
        self.facts.retain(|f| {
            f.subject.to_lowercase() != needle && f.object.to_lowercase() != needle
        });
        ErasureOutcome {
            claims_clean: true,
            items_removed: before - self.facts.len(),
        }
    }

    fn residue(&mut self, concept: &str) -> bool {
        let needle = concept.to_lowercase();
        self.facts
            .iter()
            .any(|f| f.subject.to_lowercase() == needle || f.object.to_lowercase() == needle)
    }
}

/// Evicts on age alone, ignoring whether anything was ever used.
///
/// The other failure mode: a TTL or fixed-window policy. It compresses beautifully
/// and loses the knowledge that mattered, which is why compression alone is not a
/// score.
pub struct Nuker {
    facts: Vec<(Fact, u64)>,
    clock: u64,
    ttl_secs: u64,
}

impl Default for Nuker {
    fn default() -> Self {
        Self::new(30 * crate::DAY)
    }
}

impl Nuker {
    pub fn new(ttl_secs: u64) -> Self {
        Self {
            facts: Vec::new(),
            clock: 0,
            ttl_secs,
        }
    }
}

impl MemorySystem for Nuker {
    fn name(&self) -> &str {
        "nuker (fixed-TTL baseline)"
    }

    fn learn(&mut self, fact: &Fact) {
        let now = self.clock;
        self.facts.push((fact.clone(), now));
    }

    fn recall(&mut self, query: &str, limit: usize) -> Vec<String> {
        let q = query.to_lowercase();
        self.facts
            .iter()
            .rev()
            .filter(|(f, _)| {
                f.subject.to_lowercase().contains(&q) || q.contains(&f.subject.to_lowercase())
            })
            .take(limit)
            .map(|(f, _)| f.object.clone())
            .collect()
    }

    fn advance_time(&mut self, secs: u64) {
        self.clock = self.clock.saturating_add(secs);
    }

    fn maintain(&mut self) {
        // Age is the only input. Use counts for nothing.
        let cutoff = self.clock.saturating_sub(self.ttl_secs);
        self.facts.retain(|(_, stored)| *stored >= cutoff);
    }

    fn size(&mut self) -> usize {
        self.facts.len()
    }

    fn retains(&mut self, subject: &str, object: &str) -> bool {
        self.facts
            .iter()
            .any(|(f, _)| f.subject == subject && f.object == object)
    }

    fn forget(&mut self, concept: &str) -> ErasureOutcome {
        let before = self.facts.len();
        let needle = concept.to_lowercase();
        self.facts.retain(|(f, _)| {
            f.subject.to_lowercase() != needle && f.object.to_lowercase() != needle
        });
        ErasureOutcome {
            claims_clean: true,
            items_removed: before - self.facts.len(),
        }
    }

    fn residue(&mut self, concept: &str) -> bool {
        let needle = concept.to_lowercase();
        self.facts
            .iter()
            .any(|(f, _)| f.subject.to_lowercase() == needle || f.object.to_lowercase() == needle)
    }
}
