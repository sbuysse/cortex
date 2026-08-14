//! Memory lifecycle: decay, consolidation, contradiction, erasure.
//!
//! This is where the biology earns its keep. A graph or vector store has no natural
//! notion of forgetting — every fact written stays equally true forever, and the only
//! lever is a retrieval score. Synaptic weights do have that notion, and this module
//! runs those dynamics on the concept association graph, where the knowledge actually
//! lives, rather than on randomly-wired neurons where it does not.
//!
//! Two weights per edge, after TACOS:
//!   * `fast` — learns immediately, decays in days. Every new triple lands here.
//!   * `slow` — consolidated. Only sleep can grow it, and it decays in years.
//!
//! Knowledge that is used, reinforced, or arrived flagged as salient migrates from
//! fast to slow during consolidation and becomes durable. Knowledge that arrives once
//! and is never touched again decays out of the fast weight and is pruned. That
//! asymmetry is the whole point: the system forgets noise without being told to.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Seconds in a day.
const DAY: f32 = 86_400.0;

/// Half-life of the fast (unconsolidated) weight, in days.
pub const FAST_HALF_LIFE_DAYS: f32 = 7.0;

/// Half-life of the slow (consolidated) weight, in days.
pub const SLOW_HALF_LIFE_DAYS: f32 = 365.0;

/// Edges whose total strength falls below this are pruned during sleep.
pub const PRUNE_THRESHOLD: f32 = 0.05;

/// Ceiling on either weight component.
pub const WEIGHT_CAP: f32 = 2.0;

/// Wall-clock seconds since the Unix epoch.
///
/// Decay is measured against real time rather than tick count so that a memory
/// left alone across a restart has genuinely aged when the process comes back.
pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Exponential decay factor for `elapsed` seconds at a given half-life in days.
fn decay_factor(elapsed_secs: u64, half_life_days: f32) -> f32 {
    if half_life_days <= 0.0 {
        return 0.0;
    }
    let elapsed_days = elapsed_secs as f32 / DAY;
    0.5_f32.powf(elapsed_days / half_life_days)
}

/// One directed association between two concepts, with its full lifecycle state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Edge {
    /// Unconsolidated weight — fast to learn, fast to fade.
    pub fast: f32,
    /// Consolidated weight — only sleep grows this, and it fades slowly.
    pub slow: f32,
    /// Unix seconds when this edge was last written to by learning.
    pub last_reinforced: u64,
    /// Unix seconds when recall last traversed this edge.
    pub last_accessed: u64,
    /// How many times recall has traversed this edge.
    pub access_count: u32,
    /// Write-time salience — how much this edge deserved to stick (neuromodulator-gated).
    pub salience: f32,
    /// Topics this edge was learned from. Multi-source edges resist contradiction.
    pub sources: Vec<String>,
    /// Times this edge has been suppressed by a contradicting fact.
    pub contradictions: u32,
}

impl Edge {
    /// A brand-new edge, written now, with everything in the fast weight.
    pub fn new(delta: f32, salience: f32, topic: &str, now: u64) -> Self {
        Self {
            fast: delta.min(WEIGHT_CAP),
            slow: 0.0,
            last_reinforced: now,
            last_accessed: 0,
            access_count: 0,
            salience: salience.clamp(0.0, 1.0),
            sources: if topic.is_empty() {
                Vec::new()
            } else {
                vec![topic.to_string()]
            },
            contradictions: 0,
        }
    }

    /// Reinforce an existing edge with another observation.
    ///
    /// Salience takes the max rather than an average: one high-stakes encounter
    /// should mark a memory as important permanently, not be diluted by a hundred
    /// incidental ones.
    pub fn reinforce(&mut self, delta: f32, salience: f32, topic: &str, now: u64) {
        // Age the fast weight before adding, so reinforcement composes with decay
        // rather than papering over it.
        self.fast = self.decayed_fast(now) + delta;
        self.fast = self.fast.min(WEIGHT_CAP);
        self.salience = self.salience.max(salience.clamp(0.0, 1.0));
        self.last_reinforced = now;
        // Re-corroboration restores standing. A fact that was disputed and then
        // independently confirmed should be allowed to consolidate again, and
        // should stop extinguishing on the shortened half-life.
        self.contradictions = self.contradictions.saturating_sub(1);
        if !topic.is_empty() && !self.sources.iter().any(|s| s == topic) {
            self.sources.push(topic.to_string());
        }
    }

    /// Effective fast half-life, shortened by each contradiction survived.
    ///
    /// A superseded fact should not merely be knocked down once and then kept
    /// alive by the same queries that surface its replacement — querying a
    /// subject traverses every edge leaving it, so without this a contradicted
    /// value gets rehearsed forever alongside the correction. Shortening its
    /// half-life instead makes it fade on its own unless something re-corroborates
    /// it, which is what extinction looks like.
    fn effective_fast_half_life(&self) -> f32 {
        FAST_HALF_LIFE_DAYS / (1.0 + self.contradictions as f32)
    }

    /// Fast weight after time-decay, without mutating.
    pub fn decayed_fast(&self, now: u64) -> f32 {
        let elapsed = now.saturating_sub(self.last_reinforced);
        self.fast * decay_factor(elapsed, self.effective_fast_half_life())
    }

    /// Slow weight after time-decay, without mutating.
    ///
    /// The clock for consolidated memory runs from the last time the edge was
    /// *touched at all* — reinforced or merely recalled. Retrieval is itself a
    /// rehearsal, which is why remembering something keeps it alive.
    pub fn decayed_slow(&self, now: u64) -> f32 {
        let touched = self.last_reinforced.max(self.last_accessed);
        let elapsed = now.saturating_sub(touched);
        self.slow * decay_factor(elapsed, SLOW_HALF_LIFE_DAYS)
    }

    /// Effective strength right now. This is what recall ranks on.
    pub fn strength_at(&self, now: u64) -> f32 {
        (self.decayed_fast(now) + self.decayed_slow(now)).min(WEIGHT_CAP * 2.0)
    }

    /// Mark that recall traversed this edge. Retrieval is rehearsal.
    pub fn touch(&mut self, now: u64) {
        self.last_accessed = now;
        self.access_count = self.access_count.saturating_add(1);
    }

    /// Materialise decay into the stored weights. Called during sleep.
    pub fn apply_decay(&mut self, now: u64) {
        self.fast = self.decayed_fast(now);
        self.slow = self.decayed_slow(now);
        self.last_reinforced = now;
        if self.last_accessed > 0 {
            self.last_accessed = now;
        }
    }

    /// NREM consolidation: migrate fast weight into slow weight.
    ///
    /// The migrated fraction rises with write-time salience and with how often the
    /// edge has actually been used. A fact that was flagged important *or* has been
    /// recalled repeatedly consolidates; a fact that was neither barely moves and
    /// will decay out of the fast weight on its own.
    ///
    /// Returns the amount transferred.
    pub fn consolidate(&mut self, now: u64, rate: f32) -> f32 {
        self.apply_decay(now);
        if self.fast <= 0.0 {
            return 0.0;
        }
        // A disputed fact does not get written into long-term store. Without this,
        // consolidation quietly launders a suppressed value into the protected slow
        // weight — the contradiction knocks the fast weight down, and the next sleep
        // moves what is left somewhere decay can no longer reach it, so the fact
        // survives indefinitely at reduced strength.
        //
        // Standing is restored by re-corroboration, not by time: see `reinforce`.
        if self.contradictions > 0 {
            return 0.0;
        }
        // Usage term saturates — 8 accesses is already "well rehearsed".
        let usage = (self.access_count as f32 / 8.0).min(1.0);
        // Salience and usage are independent routes to durability, hence max.
        let eligibility = self.salience.max(usage);
        let transfer = self.fast * rate * eligibility;
        self.fast -= transfer;
        self.slow = (self.slow + transfer).min(WEIGHT_CAP);
        transfer
    }

    /// Suppress this edge because a contradicting fact arrived.
    ///
    /// Multi-source edges resist: something five videos agreed on should not be
    /// overturned by a single contrary mention. Consolidated weight resists too,
    /// which is why long-held beliefs take repeated contradiction to shift.
    pub fn suppress(&mut self, force: f32, now: u64) {
        let corroboration = 1.0 + self.sources.len() as f32;
        let resistance = 1.0 / corroboration;
        let hit = force * resistance;
        self.fast = (self.decayed_fast(now) - hit).max(0.0);
        self.slow = (self.decayed_slow(now) - hit * 0.5).max(0.0);
        self.last_reinforced = now;
        self.contradictions = self.contradictions.saturating_add(1);
    }
}

/// Aggregate outcome of one consolidation pass, for logging and tests.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct SleepReport {
    pub edges_before: usize,
    pub edges_after: usize,
    pub edges_pruned: usize,
    pub concepts_pruned: usize,
    pub weight_consolidated: f32,
}

/// How salient a piece of incoming knowledge is, from the neuromodulator state.
///
/// Dopamine carries reward/importance and acetylcholine carries focused attention,
/// so both push knowledge toward durability. Left at defaults this returns a
/// middling value, which is the honest answer for a fact arriving with no context
/// marking it as worth keeping.
pub fn salience_from_modulators(dopamine: f32, acetylcholine: f32, novelty: f32) -> f32 {
    let drive = (dopamine + acetylcholine) / 2.0;
    // Novelty matters, but less than reward — surprising nonsense is still nonsense.
    (drive * 0.35 + novelty * 0.2).clamp(0.0, 1.0)
}

/// Snapshot of edge lifecycle state, persisted alongside the triple event log.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct EdgeSnapshot {
    /// `(from_concept_name, to_concept_name) -> Edge`.
    ///
    /// Keyed by name rather than by numeric id on purpose: ids are assigned by
    /// insertion order, so a snapshot keyed on them would silently corrupt if the
    /// triple log were ever replayed in a different order.
    pub edges: Vec<(String, String, Edge)>,
    pub saved_at: u64,
}

/// A read of the memory's health: how much of it is durable, how much is still
/// provisional, and how much is on its way out.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct RetentionStats {
    pub total_edges: usize,
    /// Edges with consolidated weight — knowledge that survived a night.
    pub consolidated_edges: usize,
    /// Edges still living entirely in the fast weight.
    pub volatile_edges: usize,
    /// Edges never once returned by recall.
    pub never_recalled: usize,
    /// Edges close enough to the prune threshold to be lost on the next sleep.
    pub at_risk: usize,
    /// Edges that have been suppressed by a contradicting fact at least once.
    pub contradicted_edges: usize,
    pub durable_weight: f32,
    pub volatile_weight: f32,
    pub mean_access_count: f32,
}

/// Result of erasing a concept — the evidence that it is actually gone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErasureReceipt {
    pub concept: String,
    /// Association edges removed.
    pub edges_removed: usize,
    /// Lines removed from the persisted triple log.
    pub triples_removed: usize,
    /// Whether the concept was present in the registry and has been removed.
    pub registry_entry_removed: bool,
    /// Concepts left with no remaining edges after the removal, also dropped.
    pub orphans_removed: Vec<String>,
    /// Post-condition check: no residue found anywhere on re-inspection.
    pub verified_clean: bool,
    pub erased_at: u64,
}

/// Shared noise filter for relation verbs and generic fragments.
///
/// Previously duplicated verbatim in three places, which meant fixing a bad
/// concept in one recall path silently left it in the others.
const NOISE_CONCEPTS: &[&str] = &[
    "is", "are", "was", "were", "relates-to", "has", "have", "uses", "use", "called",
    "known", "means", "works", "compresses", "reduces", "enables", "provides", "creates",
    "converts", "stores", "processes", "improves", "requires", "replaces", "achieves",
    "represents", "contains", "produces", "maintains", "generates", "supports",
    "implements", "optimizes", "transforms", "currently talking", "numbers relate",
    "these numbers", "employs", "includes", "affects", "relate to",
];

/// True if a concept name is a relation verb or generic fragment, not real content.
///
/// Length is deliberately not a criterion. A "four characters or fewer" rule used
/// to live here and was quietly discarding legitimate answers — "atp" is a real
/// concept, and a probe expecting it could never be satisfied. Relations are now
/// excluded by having been marked as relations when learned, which is a fact about
/// how a concept was used rather than a guess from its spelling.
pub fn is_noise_concept(name: &str) -> bool {
    let lower = name.to_lowercase();
    NOISE_CONCEPTS.contains(&lower.as_str()) || lower.trim().is_empty()
}

/// Keep only substantive concepts.
pub fn filter_noise(items: &mut Vec<(String, usize)>) {
    items.retain(|(name, _)| !is_noise_concept(name));
}

/// Bidirectional map between concept ids and names.
///
/// Replaces a linear scan over every registered concept that was previously run
/// once per result row, making recall quadratic in the size of the knowledge base.
#[derive(Debug, Default)]
pub struct ConceptIndex {
    id_to_name: HashMap<usize, String>,
}

impl ConceptIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, id: usize, name: &str) {
        self.id_to_name.insert(id, name.to_string());
    }

    pub fn name(&self, id: usize) -> Option<&str> {
        self.id_to_name.get(&id).map(|s| s.as_str())
    }

    pub fn remove(&mut self, id: usize) {
        self.id_to_name.remove(&id);
    }

    /// Every `(id, name)` currently registered.
    ///
    /// Ids are sparse once concepts have been pruned or erased, so callers must
    /// iterate this rather than sweep a numeric range and hope it covers them.
    pub fn entries(&self) -> impl Iterator<Item = (usize, &str)> {
        self.id_to_name.iter().map(|(&id, name)| (id, name.as_str()))
    }

    /// True if any registered concept has this name (case-insensitive).
    pub fn contains_name(&self, name: &str) -> bool {
        let needle = name.to_lowercase();
        self.id_to_name.values().any(|n| n.to_lowercase() == needle)
    }

    pub fn len(&self) -> usize {
        self.id_to_name.len()
    }

    pub fn is_empty(&self) -> bool {
        self.id_to_name.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_weight_halves_at_its_half_life() {
        let now = 1_000_000u64;
        let e = Edge::new(1.0, 0.5, "t", now);
        let later = now + (FAST_HALF_LIFE_DAYS * DAY) as u64;
        let decayed = e.decayed_fast(later);
        assert!(
            (decayed - 0.5).abs() < 0.01,
            "expected ~0.5 after one half-life, got {decayed}"
        );
    }

    #[test]
    fn slow_weight_outlives_fast_weight() {
        let now = 1_000_000u64;
        let mut e = Edge::new(1.0, 1.0, "t", now);
        e.consolidate(now, 1.0);
        let a_year = now + (365.0 * DAY) as u64;
        // Fast is essentially gone after a year; slow is at half.
        assert!(e.decayed_fast(a_year) < 0.001);
        assert!(e.decayed_slow(a_year) > 0.4);
    }

    #[test]
    fn unused_low_salience_knowledge_does_not_consolidate() {
        let now = 1_000_000u64;
        let mut e = Edge::new(1.0, 0.0, "t", now);
        e.consolidate(now, 0.5);
        assert_eq!(e.slow, 0.0, "zero salience, zero usage must not consolidate");
    }

    #[test]
    fn repeated_recall_makes_knowledge_durable() {
        let now = 1_000_000u64;
        let mut e = Edge::new(1.0, 0.0, "t", now);
        for _ in 0..8 {
            e.touch(now);
        }
        e.consolidate(now, 0.5);
        assert!(
            e.slow > 0.4,
            "8 recalls should consolidate even at zero write-salience, slow={}",
            e.slow
        );
    }

    #[test]
    fn a_contradicted_edge_fades_faster_than_an_uncontested_one() {
        let now = 1_000_000u64;
        let mut contested = Edge::new(1.0, 0.5, "t", now);
        let uncontested = Edge::new(1.0, 0.5, "t", now);
        contested.suppress(0.1, now);

        let a_fortnight = now + (14.0 * DAY) as u64;
        assert!(
            contested.decayed_fast(a_fortnight) < uncontested.decayed_fast(a_fortnight),
            "a contradicted fact must extinguish faster than one nothing disputed"
        );
    }

    #[test]
    fn a_disputed_fact_does_not_consolidate() {
        let now = 1_000_000u64;
        let mut e = Edge::new(1.0, 0.9, "t", now);
        e.suppress(0.2, now);
        let moved = e.consolidate(now, 0.5);
        assert_eq!(moved, 0.0, "a contradicted fact must not enter long-term store");
        assert_eq!(e.slow, 0.0);
    }

    #[test]
    fn re_corroboration_restores_standing() {
        let now = 1_000_000u64;
        let mut e = Edge::new(1.0, 0.9, "t", now);
        e.suppress(0.2, now);
        assert_eq!(e.consolidate(now, 0.5), 0.0, "disputed: blocked");

        // An independent source confirms it after all.
        e.reinforce(0.5, 0.9, "second-source", now);
        assert!(
            e.consolidate(now, 0.5) > 0.0,
            "a re-corroborated fact must be able to consolidate again"
        );
    }

    #[test]
    fn corroborated_edges_resist_contradiction() {
        let now = 1_000_000u64;
        let mut lonely = Edge::new(1.0, 0.5, "a", now);
        let mut corroborated = Edge::new(1.0, 0.5, "a", now);
        corroborated.reinforce(0.0, 0.5, "b", now);
        corroborated.reinforce(0.0, 0.5, "c", now);

        lonely.suppress(0.8, now);
        corroborated.suppress(0.8, now);

        assert!(
            corroborated.fast > lonely.fast,
            "3-source edge ({}) should resist better than 1-source ({})",
            corroborated.fast,
            lonely.fast
        );
    }

    #[test]
    fn touching_an_edge_defers_slow_decay() {
        let now = 1_000_000u64;
        let mut rehearsed = Edge::new(1.0, 1.0, "t", now);
        rehearsed.consolidate(now, 1.0);
        let mut neglected = rehearsed.clone();

        let a_year = now + (365.0 * DAY) as u64;
        rehearsed.touch(a_year);

        assert!(
            rehearsed.decayed_slow(a_year) > neglected.decayed_slow(a_year),
            "a rehearsed memory must outlast a neglected one"
        );
    }

    #[test]
    fn noise_filter_is_shared_and_catches_verbs() {
        assert!(is_noise_concept("compresses"));
        assert!(is_noise_concept("IS"));
        assert!(!is_noise_concept("atp"), "short real concepts must survive");
        assert!(!is_noise_concept("kv cache"));
        assert!(!is_noise_concept("turboquant"));
    }

    #[test]
    fn concept_index_round_trips() {
        let mut idx = ConceptIndex::new();
        idx.insert(3, "turboquant");
        assert_eq!(idx.name(3), Some("turboquant"));
        idx.remove(3);
        assert_eq!(idx.name(3), None);
    }

    #[test]
    fn salience_responds_to_reward_and_attention() {
        let flat = salience_from_modulators(1.0, 1.0, 0.0);
        let rewarded = salience_from_modulators(2.0, 1.5, 0.5);
        assert!(rewarded > flat);
        assert!((0.0..=1.0).contains(&rewarded));
    }
}
