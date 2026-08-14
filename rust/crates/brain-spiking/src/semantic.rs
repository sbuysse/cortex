//! Semantic concept matching.
//!
//! Recall used to find its starting concepts by substring: a query word matched a
//! concept if either string contained the other. That is simultaneously too loose
//! and too tight — "car" matches "cardiology", while "automobile" matches nothing
//! — and it means a question phrased in different words than the stored fact
//! retrieves nothing at all. Measured against a dense vector store on paraphrased
//! queries, it scored 0.20 to their 1.00.
//!
//! The fix is to let concepts carry embeddings and match on cosine similarity.
//! The embedder is a trait rather than a dependency so that `brain-spiking` keeps
//! building without libtorch; callers that have a sentence encoder install one,
//! and callers that do not fall back to the lexical path.

use std::collections::HashMap;

/// Anything that can turn text into a fixed-width vector.
pub trait ConceptEmbedder: Send + Sync {
    /// Embed one string. Implementations should L2-normalise, so that a dot
    /// product is a cosine similarity.
    fn embed(&self, text: &str) -> Option<Vec<f32>>;

    /// Dimensionality, for sanity checks.
    fn dim(&self) -> usize;
}

/// Cosine similarity of two L2-normalised vectors.
///
/// Falls back to a full cosine when the inputs are not normalised, so a
/// non-conforming embedder degrades in quality rather than silently producing
/// nonsense rankings.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na <= f32::EPSILON || nb <= f32::EPSILON {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Concept embeddings, kept alongside the association graph.
#[derive(Default)]
pub struct SemanticIndex {
    vectors: HashMap<usize, Vec<f32>>,
}

impl SemanticIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, concept_id: usize, vector: Vec<f32>) {
        self.vectors.insert(concept_id, vector);
    }

    pub fn remove(&mut self, concept_id: usize) {
        self.vectors.remove(&concept_id);
    }

    pub fn get(&self, concept_id: usize) -> Option<&[f32]> {
        self.vectors.get(&concept_id).map(|v| v.as_slice())
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// Concepts most similar to `query_vec`, above `threshold`, best first.
    ///
    /// Ties break on concept id so the ranking cannot depend on hash iteration
    /// order — the same failure that made recall non-deterministic before.
    pub fn nearest(&self, query_vec: &[f32], top_k: usize, threshold: f32) -> Vec<(usize, f32)> {
        let mut scored: Vec<(usize, f32)> = self
            .vectors
            .iter()
            .map(|(&id, v)| (id, cosine(query_vec, v)))
            .filter(|(_, s)| *s >= threshold)
            .collect();
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        scored.truncate(top_k);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_is_one_for_identical_vectors() {
        let v = vec![0.6, 0.8];
        assert!((cosine(&v, &v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_is_zero_for_orthogonal_vectors() {
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
    }

    #[test]
    fn cosine_handles_mismatched_and_empty_input() {
        assert_eq!(cosine(&[1.0], &[1.0, 2.0]), 0.0);
        assert_eq!(cosine(&[], &[]), 0.0);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn nearest_ranks_by_similarity_and_respects_the_threshold() {
        let mut idx = SemanticIndex::new();
        idx.insert(1, vec![1.0, 0.0]);
        idx.insert(2, vec![0.7, 0.7]);
        idx.insert(3, vec![0.0, 1.0]);

        let hits = idx.nearest(&[1.0, 0.0], 5, 0.5);
        assert_eq!(hits[0].0, 1, "exact match first");
        assert_eq!(hits[1].0, 2);
        assert_eq!(hits.len(), 2, "the orthogonal vector is below threshold");
    }

    #[test]
    fn nearest_is_deterministic_under_ties() {
        let mut idx = SemanticIndex::new();
        for id in 0..50 {
            idx.insert(id, vec![1.0, 0.0]);
        }
        let a: Vec<usize> = idx.nearest(&[1.0, 0.0], 10, 0.0).iter().map(|x| x.0).collect();
        let b: Vec<usize> = idx.nearest(&[1.0, 0.0], 10, 0.0).iter().map(|x| x.0).collect();
        assert_eq!(a, b);
        assert_eq!(a, (0..10).collect::<Vec<_>>(), "ties break on id");
    }
}
