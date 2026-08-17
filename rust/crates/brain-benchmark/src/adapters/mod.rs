//! Adapters implementing [`MemorySystem`].
//!
//! Two of the three are deliberately bad. They are not padding: a scoring suite
//! that cannot separate a system which never forgets from one which forgets at
//! random is measuring nothing, and shipping the baselines is what lets a reader
//! check that for themselves rather than take the numbers on trust.

pub mod baselines;
pub mod embedder;
pub mod external;
pub mod cortex;

pub use baselines::{Hoarder, Nuker};
pub use embedder::MiniLmEmbedder;
pub use external::ExternalAdapter;
pub use cortex::CortexAdapter;
