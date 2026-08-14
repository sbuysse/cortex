//! Metrics. The design constraint throughout: a metric must be impossible to win
//! by hoarding *or* by nuking, so that only genuine curation scores well.

use serde::{Deserialize, Serialize};

/// Result of one scenario.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioScore {
    pub scenario: String,
    /// Primary score, 0.0 to 1.0.
    pub score: f32,
    /// Human-readable breakdown for the report.
    pub detail: String,
    /// Named components behind the score.
    ///
    /// Behaviour classification reads these rather than the composite: a system
    /// can reach the same score by opposite routes, and collapsing them first
    /// makes the two indistinguishable exactly when the difference matters.
    #[serde(default)]
    pub metrics: Vec<(String, f32)>,
}

impl ScenarioScore {
    pub fn metric(&self, name: &str) -> Option<f32> {
        self.metrics
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| *v)
    }
}

/// Retention discrimination: how well a system separates knowledge worth keeping
/// from knowledge worth dropping.
///
/// `keep_rate - drop_rate`, rescaled to 0..1. This is the central metric of the
/// suite and the one no retrieval benchmark captures. A hoarder keeps everything:
/// `1.0 - 1.0 = 0`. A nuker drops everything: `0.0 - 0.0 = 0`. Both land at the
/// same 0.5 after rescaling, which is the point — neither is curating.
pub fn discrimination(kept_of_valuable: f32, kept_of_worthless: f32) -> f32 {
    ((kept_of_valuable - kept_of_worthless) + 1.0) / 2.0
}

/// Fraction, guarding the empty case.
pub fn ratio(numerator: usize, denominator: usize) -> f32 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f32 / denominator as f32
    }
}

/// Full report for one system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub system: String,
    pub scenarios: Vec<ScenarioScore>,
    /// Unweighted mean of scenario scores.
    pub curation_score: f32,
    /// Behavioural label derived from the scenario profile.
    pub profile: String,
}

impl Report {
    pub fn new(system: &str, scenarios: Vec<ScenarioScore>) -> Self {
        let curation_score = if scenarios.is_empty() {
            0.0
        } else {
            scenarios.iter().map(|s| s.score).sum::<f32>() / scenarios.len() as f32
        };
        let profile = classify(&scenarios);
        Self {
            system: system.to_string(),
            scenarios,
            curation_score,
            profile,
        }
    }

    pub fn get(&self, scenario: &str) -> Option<&ScenarioScore> {
        self.scenarios.iter().find(|s| s.scenario == scenario)
    }
}

/// Name the failure mode rather than reducing everything to one number.
///
/// The single score is convenient for ranking; the label is what actually tells
/// an operator what their memory system is doing wrong.
fn classify(scenarios: &[ScenarioScore]) -> String {
    let scenario = |name: &str| scenarios.iter().find(|s| s.scenario == name);

    let staleness = scenario("staleness").map(|s| s.score).unwrap_or(0.5);
    let capacity = scenario("capacity");
    // Read the two components separately. A store that reclaimed everything and a
    // store that reclaimed nothing both score 0.0 on capacity, and calling them
    // both "hoarder" — as an earlier version of this function did — is wrong.
    let compression = capacity.and_then(|s| s.metric("compression")).unwrap_or(0.0);
    let signal_kept = capacity
        .and_then(|s| s.metric("signal_retention"))
        .unwrap_or(0.0);

    if staleness > 0.7 && signal_kept > 0.7 && compression > 0.5 {
        "curator — keeps what earns it, drops what does not".to_string()
    } else if signal_kept < 0.3 {
        "nuker — discards without regard to value".to_string()
    } else if compression < 0.2 {
        "hoarder — retains indiscriminately, store grows without bound".to_string()
    } else {
        "undifferentiated — no meaningful retention policy".to_string()
    }
}
