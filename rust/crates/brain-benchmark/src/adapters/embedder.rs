//! MiniLM sentence embedder for the Cortex adapter.
//!
//! Deliberately the same checkpoint mem0 uses by default
//! (`sentence-transformers/all-MiniLM-L6-v2`). Giving both systems the identical
//! encoder is what makes the retrieval comparison mean anything: whatever
//! difference remains is attributable to what each builds on top of the
//! embeddings, not to one of them having a better sentence model.
//!
//! Export the weights with `scripts/export_minilm_ts.py`.

use std::path::Path;
use std::sync::Mutex;

use brain_spiking::semantic::ConceptEmbedder;

pub struct MiniLmEmbedder {
    encoder: brain_inference::text::TextEncoder,
    /// Concept names repeat heavily across scenarios; re-encoding them dominates
    /// runtime otherwise.
    cache: Mutex<std::collections::HashMap<String, Vec<f32>>>,
}

impl MiniLmEmbedder {
    /// Load from a directory containing `minilm_ts.pt` and `tokenizer/tokenizer.json`.
    pub fn load(dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let encoder = brain_inference::text::TextEncoder::load(dir)?;
        Ok(Self {
            encoder,
            cache: Mutex::new(std::collections::HashMap::new()),
        })
    }

    /// Load from `MINILM_DIR`, or the repo default, if the weights are present.
    pub fn from_env() -> Option<Self> {
        let dir = std::env::var("MINILM_DIR").unwrap_or_else(|_| {
            format!("{}/../../../models/minilm", env!("CARGO_MANIFEST_DIR"))
        });
        let path = Path::new(&dir);
        if !path.join("minilm_ts.pt").exists() {
            return None;
        }
        match Self::load(path) {
            Ok(e) => Some(e),
            Err(err) => {
                eprintln!("MiniLM embedder unavailable ({dir}): {err}");
                None
            }
        }
    }
}

impl ConceptEmbedder for MiniLmEmbedder {
    fn embed(&self, text: &str) -> Option<Vec<f32>> {
        if let Some(v) = self.cache.lock().ok()?.get(text) {
            return Some(v.clone());
        }
        let v = self.encoder.encode(text).ok()?;
        if let Ok(mut c) = self.cache.lock() {
            c.insert(text.to_string(), v.clone());
        }
        Some(v)
    }

    fn dim(&self) -> usize {
        384
    }
}
