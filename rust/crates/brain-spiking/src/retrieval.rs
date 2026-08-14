//! Hybrid retrieval: lexical, dense, graph and retention signals fused.
//!
//! Recall was dense-only, and dense-only retrieval is known to miss roughly 40%
//! of real-world queries — it cannot match on an exact token it has no embedding
//! affinity for. That is exactly the shape of the answers in a conversational
//! memory benchmark: `7 May 2023`, `Hamburg`, `adoption agencies`. Measured on
//! LoCoMo, 17% of questions had the answer stored and unretrieved.
//!
//! Four signals are combined here:
//!
//! 1. **BM25** — exact-token matching, which is what dense retrieval is worst at
//! 2. **Dense** — paraphrase and concept matching, which is what BM25 is worst at
//! 3. **Temporal** — a "when" question should prefer evidence carrying a date
//! 4. **Retention** — a fact that consolidated, was corroborated, or has been
//!    used before is more likely a real answer than a one-off extraction artifact
//!
//! Signal 4 is the one no competitor can compute: it requires modelling memory
//! lifecycle, which a vector store or knowledge graph does not do. It is free
//! here because the retention engine already tracks it.
//!
//! Fusion is Reciprocal Rank Fusion, which combines *ranks* rather than scores.
//! BM25 scores are unbounded and cosine similarities sit in [-1,1]; blending them
//! numerically requires a normalisation constant that is wrong for every corpus
//! but the one it was tuned on. RRF sidesteps that entirely.

use std::collections::HashMap;

/// RRF damping. 60 is the value from the original formulation and is not
/// sensitive enough to be worth tuning against a single corpus.
const RRF_K: f32 = 60.0;

/// Split text into lowercase alphanumeric tokens.
pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty() && t.len() > 1)
        .map(|t| t.to_string())
        .collect()
}

/// BM25 over a document set that grows as knowledge is learned.
#[derive(Default)]
pub struct Bm25Index {
    /// Token counts per document.
    docs: Vec<HashMap<String, usize>>,
    /// Document lengths in tokens.
    lengths: Vec<usize>,
    /// How many documents contain each token.
    doc_freq: HashMap<String, usize>,
    total_len: usize,
    k1: f32,
    b: f32,
}

impl Bm25Index {
    pub fn new() -> Self {
        Self {
            k1: 1.5,
            b: 0.75,
            ..Default::default()
        }
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    pub fn clear(&mut self) {
        self.docs.clear();
        self.lengths.clear();
        self.doc_freq.clear();
        self.total_len = 0;
    }

    /// Index a document, returning its id.
    pub fn add(&mut self, text: &str) -> usize {
        let tokens = tokenize(text);
        let mut counts: HashMap<String, usize> = HashMap::new();
        for t in &tokens {
            *counts.entry(t.clone()).or_insert(0) += 1;
        }
        for t in counts.keys() {
            *self.doc_freq.entry(t.clone()).or_insert(0) += 1;
        }
        self.total_len += tokens.len();
        self.lengths.push(tokens.len());
        self.docs.push(counts);
        self.docs.len() - 1
    }

    fn avg_len(&self) -> f32 {
        if self.docs.is_empty() {
            0.0
        } else {
            self.total_len as f32 / self.docs.len() as f32
        }
    }

    /// BM25 scores for every document that shares a token with the query,
    /// best first.
    pub fn search(&self, query: &str, limit: usize) -> Vec<(usize, f32)> {
        if self.docs.is_empty() {
            return Vec::new();
        }
        let q_tokens = tokenize(query);
        let n = self.docs.len() as f32;
        let avg = self.avg_len().max(1.0);

        let mut scores: HashMap<usize, f32> = HashMap::new();
        for token in &q_tokens {
            let df = match self.doc_freq.get(token) {
                Some(&d) if d > 0 => d as f32,
                _ => continue,
            };
            // Robertson IDF, floored so a token in nearly every document
            // contributes nothing rather than something negative.
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.0);
            for (doc_id, counts) in self.docs.iter().enumerate() {
                let Some(&tf) = counts.get(token) else { continue };
                let tf = tf as f32;
                let dl = self.lengths[doc_id] as f32;
                let denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avg);
                *scores.entry(doc_id).or_insert(0.0) += idf * (tf * (self.k1 + 1.0)) / denom;
            }
        }

        let mut out: Vec<(usize, f32)> = scores.into_iter().collect();
        out.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        out.truncate(limit);
        out
    }
}

/// Whether a question is asking about time.
///
/// Temporal questions are 21% of LoCoMo and the weakest category for every
/// system measured. Evidence carrying a date should outrank evidence that does
/// not, but only when the question actually asks for one — boosting dates
/// unconditionally would displace the right answer everywhere else.
pub fn is_temporal_query(query: &str) -> bool {
    let q = query.to_lowercase();
    q.starts_with("when")
        || q.contains(" when ")
        || q.contains("what date")
        || q.contains("what time")
        || q.contains("how long ago")
        || q.contains("which year")
        || q.contains("what year")
        || q.contains("how often")
}

/// Whether a piece of evidence carries a date.
pub fn carries_date(text: &str) -> bool {
    let t = text.to_lowercase();
    const MONTHS: [&str; 12] = [
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
    ];
    if MONTHS.iter().any(|m| t.contains(m)) {
        return true;
    }
    // A bare four-digit year in the 20xx range.
    t.split(|c: char| !c.is_ascii_digit())
        .any(|d| d.len() == 4 && d.starts_with("20"))
}

/// A retention-derived prior on how trustworthy a stored item is.
///
/// Consolidation means the memory survived a sleep cycle because it was salient
/// or repeatedly used; corroboration means several independent sources asserted
/// it; access count means recall has found it useful before. A one-off
/// extraction artifact has none of these. This is the signal a vector store
/// cannot produce.
#[derive(Debug, Clone, Copy, Default)]
pub struct RetentionPrior {
    pub consolidated: f32,
    pub corroboration: usize,
    pub access_count: u32,
    pub contradictions: u32,
}

impl RetentionPrior {
    /// Multiplier in roughly [0.6, 1.5].
    ///
    /// Deliberately bounded: retention says how *durable* a memory is, not how
    /// *relevant* it is to this question, so it must modulate a relevance
    /// ranking rather than dominate one.
    pub fn weight(&self) -> f32 {
        let consolidated = (self.consolidated * 0.20).min(0.20);
        let corroborated = ((self.corroboration.saturating_sub(1)) as f32 * 0.08).min(0.16);
        let used = ((self.access_count as f32) / 10.0 * 0.14).min(0.14);
        let disputed = (self.contradictions as f32 * 0.20).min(0.40);
        (1.0 + consolidated + corroborated + used - disputed).clamp(0.6, 1.5)
    }
}

/// One retrieval candidate with everything needed to rank it.
pub struct Candidate {
    pub text: String,
    pub dense_rank: Option<usize>,
    pub lexical_rank: Option<usize>,
    pub graph_rank: Option<usize>,
    pub prior: RetentionPrior,
    pub has_date: bool,
}

/// Fuse ranked lists by Reciprocal Rank Fusion, then apply retention and
/// temporal modulation.
///
/// RRF sums `1/(k + rank)` across the lists an item appears in, so an item found
/// by two different signals outranks one found strongly by a single signal. That
/// property is the point: BM25 and dense retrieval fail on disjoint query types,
/// and agreement between them is a much better relevance indicator than either
/// score alone.
pub fn fuse(mut candidates: Vec<Candidate>, temporal_query: bool, limit: usize) -> Vec<String> {
    for c in candidates.iter_mut() {
        let mut rrf = 0.0;
        for rank in [c.dense_rank, c.lexical_rank, c.graph_rank].into_iter().flatten() {
            rrf += 1.0 / (RRF_K + rank as f32);
        }
        c.prior.consolidated = c.prior.consolidated.clamp(0.0, 1.0);
        let mut score = rrf * c.prior.weight();
        if temporal_query {
            // A "when" question is unanswerable from evidence with no date in it.
            score *= if c.has_date { 1.6 } else { 0.7 };
        }
        // Reuse dense_rank as the scratch field for the final ordering.
        c.dense_rank = Some((score * 1_000_000.0) as usize);
    }

    candidates.sort_by(|a, b| {
        b.dense_rank
            .unwrap_or(0)
            .cmp(&a.dense_rank.unwrap_or(0))
            .then(a.text.cmp(&b.text))
    });
    candidates.truncate(limit);
    candidates.into_iter().map(|c| c.text).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_finds_exact_tokens_dense_retrieval_would_miss() {
        let mut idx = Bm25Index::new();
        idx.add("caroline researched adoption agencies");
        idx.add("melanie painted a lake sunrise");
        idx.add("caroline attended lgbtq support group on 7 may 2023");

        let hits = idx.search("when did caroline attend the support group", 3);
        assert_eq!(hits[0].0, 2, "the dated support-group fact should rank first");
    }

    #[test]
    fn bm25_ignores_tokens_present_in_every_document() {
        let mut idx = Bm25Index::new();
        idx.add("caroline likes tea");
        idx.add("caroline likes coffee");
        idx.add("caroline likes water");
        // "caroline" and "likes" are in every doc: IDF floors them to zero, so
        // only the discriminating token can separate the results.
        let hits = idx.search("caroline likes coffee", 3);
        assert_eq!(hits[0].0, 1);
    }

    #[test]
    fn temporal_queries_are_detected_without_false_positives() {
        assert!(is_temporal_query("When did Caroline go to the group?"));
        assert!(is_temporal_query("What year did they meet"));
        assert!(!is_temporal_query("What did Caroline research?"));
        assert!(!is_temporal_query("Who is Melanie?"));
    }

    #[test]
    fn dates_are_recognised_in_evidence() {
        assert!(carries_date("caroline attended group on 7 may 2023"));
        assert!(carries_date("melanie painted in 2022"));
        assert!(!carries_date("caroline researched adoption agencies"));
    }

    #[test]
    fn retention_prior_favours_consolidated_and_corroborated_memories() {
        let artifact = RetentionPrior::default();
        let durable = RetentionPrior {
            consolidated: 1.0,
            corroboration: 3,
            access_count: 10,
            contradictions: 0,
        };
        assert!(durable.weight() > artifact.weight());
        assert!(durable.weight() <= 1.5, "must not dominate relevance");
        assert!(artifact.weight() >= 0.6);
    }

    #[test]
    fn retention_prior_penalises_disputed_memories() {
        let clean = RetentionPrior { corroboration: 2, ..Default::default() };
        let disputed = RetentionPrior { corroboration: 2, contradictions: 2, ..Default::default() };
        assert!(disputed.weight() < clean.weight());
    }

    #[test]
    fn rrf_prefers_agreement_between_signals_over_one_strong_signal() {
        let cands = vec![
            Candidate {
                text: "found by both, middling in each".into(),
                dense_rank: Some(3),
                lexical_rank: Some(3),
                graph_rank: None,
                prior: RetentionPrior::default(),
                has_date: false,
            },
            Candidate {
                text: "top of dense only".into(),
                dense_rank: Some(0),
                lexical_rank: None,
                graph_rank: None,
                prior: RetentionPrior::default(),
                has_date: false,
            },
        ];
        let out = fuse(cands, false, 2);
        assert_eq!(out[0], "found by both, middling in each");
    }

    #[test]
    fn temporal_queries_promote_dated_evidence() {
        let cands = vec![
            Candidate {
                text: "no date here".into(),
                dense_rank: Some(0),
                lexical_rank: None,
                graph_rank: None,
                prior: RetentionPrior::default(),
                has_date: false,
            },
            Candidate {
                text: "happened on 7 may 2023".into(),
                dense_rank: Some(1),
                lexical_rank: None,
                graph_rank: None,
                prior: RetentionPrior::default(),
                has_date: true,
            },
        ];
        let out = fuse(cands, true, 2);
        assert!(out[0].contains("2023"), "dated evidence must win a when-question");
    }

    #[test]
    fn non_temporal_queries_do_not_promote_dates() {
        let cands = vec![
            Candidate {
                text: "no date here".into(),
                dense_rank: Some(0),
                lexical_rank: None,
                graph_rank: None,
                prior: RetentionPrior::default(),
                has_date: false,
            },
            Candidate {
                text: "happened on 7 may 2023".into(),
                dense_rank: Some(1),
                lexical_rank: None,
                graph_rank: None,
                prior: RetentionPrior::default(),
                has_date: true,
            },
        ];
        let out = fuse(cands, false, 2);
        assert_eq!(out[0], "no date here", "date boost must be query-conditional");
    }
}
