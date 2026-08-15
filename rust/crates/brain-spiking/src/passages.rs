//! Verbatim passage memory, alongside the concept graph.
//!
//! Triple extraction is lossy in a way the LoCoMo loss attribution made concrete:
//! roughly 60% of wrong answers had no trace of the gold answer among the stored
//! triples, and only 9% were cases where the fact was stored but not retrieved.
//! Better ranking cannot fix a 60% coverage hole.
//!
//! But the answers are rarely absent from the *conversation* — they are absent
//! from the decomposition of it. `caroline researched three adoption agencies
//! before settling on one` becomes `caroline|researched|adoption agencies` at
//! best, and `melanie|appreciates|caroline's friendship` at worst. The sentence
//! carried enough to answer; the triple did not.
//!
//! So passages are kept verbatim next to the graph. The crucial property is that
//! this costs **no additional LLM calls** — the text is already in hand at ingest
//! time. Cortex's 3.5x ingest speed advantage over mem0 comes entirely from making
//! one extraction call per session where mem0 makes many, and that ratio is
//! untouched by storing strings it already has.
//!
//! Passages decay on the same lifecycle as edges, so retention behaviour is not
//! quietly traded away for coverage.

use serde::{Deserialize, Serialize};

use crate::retention::FAST_HALF_LIFE_DAYS;
use crate::semantic::{cosine, ConceptEmbedder};

/// One verbatim passage with its lifecycle state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Passage {
    pub text: String,
    pub topic: String,
    /// Session date, as written in the transcript's `[...]` header.
    ///
    /// Dialogue states time relatively — "last year", "next month", "the week
    /// before" — and those phrases only resolve against the date of the session
    /// that contains them. That header was previously skipped as noise, so the
    /// anchor was discarded at ingest and the generator could only echo the
    /// relative phrase back: gold "2022" answered "Last year", gold "June 2023"
    /// answered "Next month". Kept here and re-attached at retrieval time.
    #[serde(default)]
    pub date: String,
    pub stored_at: u64,
    pub last_accessed: u64,
    pub access_count: u32,
    #[serde(skip)]
    pub embedding: Vec<f32>,
}

impl Passage {
    /// The passage as it should reach a reader: date-anchored when known.
    ///
    /// Applied at output only — `text` stays verbatim so neighbourhood lookup
    /// by exact match keeps working.
    fn dated(&self) -> String {
        if self.date.is_empty() {
            self.text.clone()
        } else {
            format!("[{}] {}", self.date, self.text)
        }
    }
}

impl Passage {
    /// Decayed relevance weight, on the same half-life as an unconsolidated edge.
    ///
    /// A passage nobody ever retrieves fades exactly like a fact nobody uses —
    /// coverage must not become a licence to hoard.
    pub fn freshness(&self, now: u64) -> f32 {
        let touched = self.stored_at.max(self.last_accessed);
        let elapsed_days = now.saturating_sub(touched) as f32 / 86_400.0;
        0.5_f32.powf(elapsed_days / FAST_HALF_LIFE_DAYS)
    }
}

/// Verbatim passages, searchable by embedding.
#[derive(Default)]
pub struct PassageStore {
    passages: Vec<Passage>,
    /// Minimum characters for a passage to be worth keeping.
    min_len: usize,
}

impl PassageStore {
    pub fn new() -> Self {
        Self {
            passages: Vec::new(),
            min_len: 25,
        }
    }

    pub fn len(&self) -> usize {
        self.passages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.passages.is_empty()
    }

    pub fn clear(&mut self) {
        self.passages.clear();
    }

    /// Split raw text into passages and store them.
    ///
    /// Splits on speaker turns rather than sentences: a turn is the unit that
    /// holds a complete thought in dialogue, and splitting finer separates a
    /// statement from the question that gives it meaning.
    pub fn add_text(
        &mut self,
        text: &str,
        topic: &str,
        now: u64,
        embedder: Option<&dyn ConceptEmbedder>,
    ) -> usize {
        let mut added = 0;
        // A `[...]` line is the session's date header, not a turn. It is not
        // stored as a passage, but it dates every turn that follows it.
        let mut current_date = String::new();
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                current_date = line.trim_matches(['[', ']']).trim().to_string();
                continue;
            }
            if line.len() < self.min_len {
                continue;
            }
            if self.passages.iter().any(|p| p.text == line) {
                continue;
            }
            let embedding = embedder.and_then(|e| e.embed(line)).unwrap_or_default();
            self.passages.push(Passage {
                text: line.to_string(),
                topic: topic.to_string(),
                date: current_date.clone(),
                stored_at: now,
                last_accessed: 0,
                access_count: 0,
                embedding,
            });
            added += 1;
        }
        added
    }

    /// Passages most relevant to `query_vec`, best first.
    ///
    /// Ties break on index so the ranking cannot depend on iteration order.
    pub fn search(
        &mut self,
        query_vec: &[f32],
        limit: usize,
        now: u64,
        threshold: f32,
    ) -> Vec<String> {
        self.search_scored(query_vec, limit, now, threshold)
            .into_iter()
            .map(|(t, _)| t)
            .collect()
    }

    /// As `search`, but keeping the scores so callers can rank passages against
    /// other evidence rather than reserving slots for them.
    pub fn search_scored(
        &mut self,
        query_vec: &[f32],
        limit: usize,
        now: u64,
        threshold: f32,
    ) -> Vec<(String, f32)> {
        let mut scored: Vec<(usize, f32)> = self
            .passages
            .iter()
            .enumerate()
            .filter(|(_, p)| !p.embedding.is_empty())
            .map(|(i, p)| {
                let sim = cosine(query_vec, &p.embedding);
                // Freshness modulates rather than dominates: an old but highly
                // relevant passage should still outrank a fresh irrelevant one.
                (i, sim * (0.7 + 0.3 * p.freshness(now)))
            })
            .filter(|(_, s)| *s >= threshold)
            .collect();

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        scored.truncate(limit);

        for &(i, _) in &scored {
            // Retrieval is rehearsal here too.
            self.passages[i].last_accessed = now;
            self.passages[i].access_count = self.passages[i].access_count.saturating_add(1);
        }
        scored
            .into_iter()
            .map(|(i, sc)| (self.passages[i].dated(), sc))
            .collect()
    }

    /// Drop passages that have faded below usefulness and were never retrieved.
    pub fn prune(&mut self, now: u64, threshold: f32) -> usize {
        let before = self.passages.len();
        self.passages
            .retain(|p| p.access_count > 0 || p.freshness(now) >= threshold);
        before - self.passages.len()
    }

    /// Remove every passage mentioning `needle`, for erasure.
    pub fn purge(&mut self, needle: &str) -> usize {
        let n = needle.to_lowercase();
        let before = self.passages.len();
        self.passages
            .retain(|p| !p.text.to_lowercase().contains(&n));
        before - self.passages.len()
    }

    pub fn all(&self) -> Vec<String> {
        self.passages.iter().map(|p| p.text.clone()).collect()
    }

    /// A passage together with its neighbours in the same session.
    ///
    /// Small-to-big retrieval: match on the precise unit, return the surrounding
    /// context. Dialogue is adjacency-dependent — "yes, the forest one" only means
    /// something next to the question it answers — so returning an isolated turn
    /// discards what makes it interpretable. Reported as one of the cheapest
    /// retrieval wins available (sentence-window lifts context precision 6-12
    /// points), and it costs nothing but string joining.
    pub fn with_context(&self, text: &str, window: usize) -> String {
        let Some(idx) = self.passages.iter().position(|p| p.text == text) else {
            return text.to_string();
        };
        let topic = &self.passages[idx].topic;
        let lo = idx.saturating_sub(window);
        let hi = (idx + window + 1).min(self.passages.len());
        let joined: Vec<&str> = (lo..hi)
            .filter(|&i| &self.passages[i].topic == topic)
            .map(|i| self.passages[i].text.as_str())
            .collect();
        if joined.is_empty() {
            return text.to_string();
        }
        let body = joined.join(" ");
        let date = &self.passages[idx].date;
        if date.is_empty() {
            body
        } else {
            format!("[{date}] {body}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeEmbedder;
    impl ConceptEmbedder for FakeEmbedder {
        fn embed(&self, text: &str) -> Option<Vec<f32>> {
            // Crude bag-of-chars vector: enough to make similarity meaningful in
            // tests without pulling in a real model.
            let mut v = vec![0.0f32; 26];
            for c in text.to_lowercase().chars() {
                if c.is_ascii_lowercase() {
                    v[(c as u8 - b'a') as usize] += 1.0;
                }
            }
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for x in v.iter_mut() {
                    *x /= norm;
                }
            }
            Some(v)
        }
        fn dim(&self) -> usize {
            26
        }
    }

    #[test]
    fn stores_turns_and_skips_short_or_bracketed_lines() {
        let mut s = PassageStore::new();
        let n = s.add_text(
            "[2023-05-08]\nCaroline: I researched three adoption agencies last week.\nok\n",
            "t",
            1000,
            Some(&FakeEmbedder),
        );
        assert_eq!(n, 1, "date header and the short line are skipped");
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn does_not_store_the_same_passage_twice() {
        let mut s = PassageStore::new();
        let line = "Caroline: I researched three adoption agencies last week.\n";
        s.add_text(line, "t", 1000, Some(&FakeEmbedder));
        s.add_text(line, "t", 2000, Some(&FakeEmbedder));
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn search_finds_the_relevant_passage() {
        let mut s = PassageStore::new();
        s.add_text(
            "Caroline: I researched three adoption agencies last week.\n\
             Melanie: My pottery class was cancelled again this month.\n",
            "t",
            1000,
            Some(&FakeEmbedder),
        );
        let q = FakeEmbedder.embed("adoption agencies research").unwrap();
        let hits = s.search(&q, 1, 1000, 0.0);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].contains("adoption"), "got {:?}", hits[0]);
    }

    #[test]
    fn unused_passages_fade_and_are_pruned() {
        let mut s = PassageStore::new();
        s.add_text(
            "Caroline: I researched three adoption agencies last week.\n",
            "t",
            1_000_000,
            Some(&FakeEmbedder),
        );
        // A year later, never retrieved.
        let later = 1_000_000 + 365 * 86_400;
        assert!(s.passages[0].freshness(later) < 0.01);
        assert_eq!(s.prune(later, 0.05), 1);
        assert!(s.is_empty(), "coverage must not become licence to hoard");
    }

    #[test]
    fn retrieved_passages_survive_pruning() {
        let mut s = PassageStore::new();
        s.add_text(
            "Caroline: I researched three adoption agencies last week.\n",
            "t",
            1_000_000,
            Some(&FakeEmbedder),
        );
        let q = FakeEmbedder.embed("adoption").unwrap();
        s.search(&q, 1, 1_000_000, 0.0);
        let later = 1_000_000 + 365 * 86_400;
        assert_eq!(s.prune(later, 0.05), 0, "a used passage is kept");
    }

    #[test]
    fn purge_removes_every_mention() {
        let mut s = PassageStore::new();
        s.add_text(
            "Caroline: I researched three adoption agencies last week.\n\
             Melanie: My pottery class was cancelled again this month.\n",
            "t",
            1000,
            Some(&FakeEmbedder),
        );
        assert_eq!(s.purge("caroline"), 1);
        assert_eq!(s.len(), 1);
        assert!(!s.all().iter().any(|p| p.to_lowercase().contains("caroline")));
    }

    #[test]
    fn freshness_uses_the_unconsolidated_half_life() {
        let p = Passage {
            text: "x".into(),
            topic: "t".into(),
            date: String::new(),
            stored_at: 1_000_000,
            last_accessed: 0,
            access_count: 0,
            embedding: vec![],
        };
        let one_half_life = 1_000_000 + (FAST_HALF_LIFE_DAYS * 86_400.0) as u64;
        assert!((p.freshness(one_half_life) - 0.5).abs() < 0.01);
    }
}
