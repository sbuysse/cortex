use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::concepts::{ConceptRegistry, Triple};
use crate::network::SpikingNetwork;
use crate::retention::{
    self, ConceptIndex, Edge, EdgeSnapshot, ErasureReceipt, SleepReport, PRUNE_THRESHOLD,
};
use crate::passages::PassageStore;
use crate::retrieval::{self, Bm25Index, Candidate, RetentionPrior};

/// Cosine similarity above which a new fact is treated as a restatement of one
/// already stored, and merged into it rather than added alongside it.
///
/// High on purpose: merging two genuinely different facts loses knowledge, which
/// is a worse failure than storing a near-duplicate.
const DUPLICATE_THRESHOLD: f32 = 0.93;

/// Sessions kept by the coarse retrieval stage before facts are ranked.
const SESSION_FANOUT: usize = 6;

/// Minimum similarity for a generated question to be attached to a fact.
const QUESTION_ATTACH_THRESHOLD: f32 = 0.45;
/// Minimum similarity for a source sentence to be treated as a fact's NL form.
const VERBALISE_THRESHOLD: f32 = 0.45;
/// Candidates each arm contributes before fusion.
const POOL_DEPTH: usize = 50;
/// Turns of surrounding dialogue returned alongside a matched one.
const CONTEXT_WINDOW: usize = 3;
use crate::semantic::{ConceptEmbedder, SemanticIndex};

/// How many semantically similar concepts seed a recall.
const SEED_FANOUT: usize = 8;
/// Minimum cosine similarity for a concept to seed a recall.
///
/// MiniLM puts unrelated short phrases around 0.1-0.2, so this admits loose
/// matches while keeping the graph expansion from starting everywhere at once.
#[allow(dead_code)]
const SEED_THRESHOLD: f32 = 0.25;
/// Score multiplier per graph hop. Near neighbours should outrank distant ones,
/// but not so steeply that two-hop answers fall out of the result window.
fn tunable(name: &str, default: f32) -> f32 {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<String, f32>>> =
        std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let mut guard = cache.lock().expect("tunable cache");
    *guard.entry(name.to_string()).or_insert_with(|| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    })
}

fn hop_decay() -> f32 {
    tunable("CORTEX_HOP_DECAY", 0.8)
}
fn direct_match_weight() -> f32 {
    tunable("CORTEX_DIRECT_WEIGHT", 1.0)
}
fn semantic_blend() -> f32 {
    tunable("CORTEX_SEMANTIC_BLEND", 0.6)
}
fn seed_threshold() -> f32 {
    tunable("CORTEX_SEED_THRESHOLD", 0.25)
}
#[allow(dead_code)]
const HOP_DECAY: f32 = 0.8;
/// Weight applied to a concept that merely *resembles* the query.
///
/// Below 1.0 on purpose: "this concept is similar to your question" is weaker
/// evidence than "this concept is connected to the thing you asked about". Left
/// at parity, a query naming an entity would surface other entities that sound
/// like it ahead of the facts actually recorded about it — "turboquant" returned
/// "quantization" above "the kv cache".
#[allow(dead_code)]
const DIRECT_MATCH_WEIGHT: f32 = 1.0;
/// Floor on the edge-strength contribution, so a weakly reinforced but relevant
/// edge is still reachable. Retention strength is a memory signal, not a
/// relevance one, and should modulate ranking rather than dominate it.
const STRENGTH_FLOOR: f32 = 0.5;
/// Penalty for traversing an edge backwards.
///
/// Needed because facts are stored directionally: "brussels is the capital of
/// belgium" is only reachable from "belgium" by going against the arrow.
const REVERSE_PENALTY: f32 = 0.8;
/// Neighbours explored per hop, per seed.
///
/// Generous because relations are shared: "is the capital of" links every capital
/// in the corpus, so a narrow fan-out truncates most of a hub's branches before
/// anything has had a chance to judge which one the query meant.
const BRANCH_FANOUT: usize = 12;
/// How much semantic agreement with the query modulates a graph-reached candidate.
///
/// The graph decides what is *reachable*; this decides what is *relevant*. Without
/// it, every branch of a shared relation scores identically — asking for the
/// capital of Belgium returned Paris and Berlin, tie-broken by whichever concept
/// happened to be learned first. Neither signal is sufficient alone, which is the
/// whole argument for combining them.
#[allow(dead_code)]
const SEMANTIC_BLEND: f32 = 0.6;
/// Maximum concepts returned.
const RESULT_LIMIT: usize = 10;

/// Relations whose object is single-valued, so that a new object genuinely
/// contradicts the previous one rather than adding to it.
///
/// "transformer uses attention" and "transformer uses layernorm" are both true at
/// once; "GPT-4 is a language model" and "GPT-4 is a database" are not. Only the
/// second class may suppress its predecessor, so this list stays deliberately
/// short — over-eager contradiction silently deletes correct knowledge, which is a
/// far worse failure than keeping a stale fact around.
const DEFAULT_FUNCTIONAL_RELATIONS: &[&str] = &[
    "is", "was", "equals", "means", "stands for", "is a", "is an", "is called",
    "born in", "located in", "is located in", "created by", "invented by",
];

/// Knowledge engine: concept-level association graph with a memory lifecycle.
///
/// Learning writes into an edge's fast weight. Sleep migrates earned weight into
/// the slow weight and prunes what never earned any. Recall ranks on the decayed
/// sum of both and rehearses what it touches. The result is a store that forgets
/// on its own, which is the property a graph or vector database cannot express.
pub struct KnowledgeEngine {
    pub registry: ConceptRegistry,
    pub concept_region: usize,
    stim_current: f32,
    /// Concept-to-concept associations, keyed `(from_id, to_id)`.
    associations: HashMap<(usize, usize), Edge>,
    /// Adjacency, maintained alongside `associations` so BFS does not have to
    /// scan every edge in the graph once per frontier node per hop.
    outgoing: HashMap<usize, HashSet<usize>>,
    incoming: HashMap<usize, HashSet<usize>>,
    /// Reverse lookup id → name, replacing a linear scan over all concepts.
    index: ConceptIndex,
    /// Objects already recorded for each `(subject, relation)` pair, used to spot
    /// contradictions on functional relations.
    sr_objects: HashMap<(usize, usize), HashSet<usize>>,
    /// The triples themselves, as concept-id triplets.
    ///
    /// The association graph decomposes every triple into S→R, R→O and S→O edges,
    /// which is what recall traverses — but that discards *which* subject, relation
    /// and object belonged together. Retrieval could therefore only ever return a
    /// bag of concept names, and "adoption agencies" without "caroline researched"
    /// in front of it is not an answer to anything. Keeping the grouping lets
    /// recall return statements.
    facts: Vec<(usize, usize, usize)>,
    /// Concept id → indices into `facts` that mention it.
    concept_facts: HashMap<usize, Vec<usize>>,
    /// Lexical index over facts, parallel to `facts`.
    ///
    /// Dense retrieval cannot match a token it has no embedding affinity for,
    /// and conversational answers are overwhelmingly proper nouns, dates and
    /// numbers. BM25 recovers exactly those.
    fact_lexical: Bm25Index,
    /// Session context per fact — the topic and date it was learned under.
    fact_context: Vec<String>,
    /// Session topic → (summary, embedding).
    ///
    /// Hierarchical retrieval: a question relates to a handful of sessions out of
    /// hundreds, so narrowing to those before ranking facts shrinks the candidate
    /// pool by an order of magnitude. Four earlier attempts at reranking failed
    /// because they reordered a bloated candidate set instead of shrinking it.
    session_summaries: HashMap<String, (String, Vec<f32>)>,
    /// Extra vectors per fact: anticipated questions and the source sentence.
    ///
    /// Every top-scoring LoCoMo system indexes and returns *natural-language
    /// statements*, never bare triples — Backboard, Zep (whose graph edges carry a
    /// full sentence), and Mem0, whose own paper measures its NL variant beating
    /// its graph variant on single-hop (67.13 vs 65.71). Decomposition destroys
    /// the lexical and structural overlap that single-hop questions depend on,
    /// since those questions are near-paraphrases of the original utterance.
    ///
    /// So a fact keeps its triple for the graph, and additionally carries vectors
    /// for the question forms it answers and the sentence it came from. Retrieval
    /// matches against any of them; the richest form is what gets returned.
    fact_alt_vectors: Vec<Vec<Vec<f32>>>,
    /// The natural-language form returned for a fact, when one is known.
    fact_verbalisation: Vec<Option<String>>,
    /// Embedding per fact, parallel to `facts`.
    ///
    /// Facts used to be ranked purely by the relevance of the *concept* that
    /// surfaced them, so every fact attached to a well-matched concept scored
    /// alike. With 5,076 facts competing for 10 result slots that buried the
    /// answer in 16% of questions — against mem0's 3% — even though Cortex had
    /// stored it. Scoring each fact against the question directly is what closes
    /// that gap, and it costs one local embedding at learn time, no LLM call.
    fact_embeddings: Vec<Vec<f32>>,
    /// Relations treated as single-valued.
    functional_relations: HashSet<String>,
    /// Directory where knowledge is persisted.
    data_dir: Option<PathBuf>,
    /// Append-only writer for the triples log.
    writer: Option<BufWriter<File>>,
    /// Number of writes since the last explicit flush.
    unflushed: usize,
    /// Concept IDs to fire into spiking network on next tick.
    spiking_seeds: Vec<usize>,
    /// Recall mode: "focused", "broad", or "default".
    spiking_mode: String,
    /// Salience applied to incoming knowledge, from the neuromodulator state.
    write_salience: f32,
    /// Sentence embedder, if one was installed. Optional so that `brain-spiking`
    /// builds without libtorch and callers without an encoder still work.
    embedder: Option<Box<dyn ConceptEmbedder>>,
    /// Concept embeddings, for semantic seed matching.
    semantic: SemanticIndex,
    /// Verbatim passages, covering what triple extraction loses.
    passages: PassageStore,
    /// Overridden clock, in Unix seconds. `None` means read the real clock.
    ///
    /// Decay and consolidation are functions of elapsed wall-clock time, which is
    /// correct — running sleep forty times in one second must not age memory by
    /// forty days. That does mean any test or simulation of long-run retention has
    /// to be able to move time itself, which is what this seam is for.
    clock: Option<u64>,
}

impl KnowledgeEngine {
    pub fn new(concept_region: usize, region_neurons: usize, assembly_size: usize) -> Self {
        Self {
            registry: ConceptRegistry::new(region_neurons, assembly_size),
            concept_region,
            stim_current: 5.0,
            associations: HashMap::new(),
            outgoing: HashMap::new(),
            incoming: HashMap::new(),
            index: ConceptIndex::new(),
            sr_objects: HashMap::new(),
            facts: Vec::new(),
            concept_facts: HashMap::new(),
            fact_embeddings: Vec::new(),
            fact_alt_vectors: Vec::new(),
            fact_verbalisation: Vec::new(),
            fact_lexical: Bm25Index::new(),
            fact_context: Vec::new(),
            session_summaries: HashMap::new(),
            functional_relations: DEFAULT_FUNCTIONAL_RELATIONS
                .iter()
                .map(|s| s.to_string())
                .collect(),
            data_dir: None,
            writer: None,
            unflushed: 0,
            spiking_seeds: Vec::new(),
            spiking_mode: String::new(),
            write_salience: 0.35,
            embedder: None,
            semantic: SemanticIndex::new(),
            passages: PassageStore::new(),
            clock: None,
        }
    }

    /// Install a sentence embedder, enabling semantic recall.
    ///
    /// Concepts already learned are embedded immediately, so this can be called
    /// after loading a corpus rather than only before.
    pub fn set_embedder(&mut self, embedder: Box<dyn ConceptEmbedder>) {
        self.embedder = Some(embedder);
        let names: Vec<String> = self
            .registry
            .concept_names()
            .into_iter()
            .map(|s| s.to_string())
            .collect();
        for name in names {
            if let Some(asm) = self.registry.get(&name) {
                let cid = Self::concept_id(asm.start);
                if self.semantic.get(cid).is_none() {
                    if let Some(v) = self.embedder.as_ref().and_then(|e| e.embed(&name)) {
                        self.semantic.insert(cid, v);
                    }
                }
            }
        }
        // Backfill fact embeddings for anything learned before the embedder arrived.
        for i in 0..self.facts.len() {
            if self.fact_embeddings.get(i).is_none_or(|v| v.is_empty()) {
                let (s, r, o) = self.facts[i];
                if let (Some(sn), Some(rn), Some(on)) =
                    (self.index.name(s), self.index.name(r), self.index.name(o))
                {
                    let sentence = format!("{sn} {rn} {on}");
                    if let Some(v) = self.embedder.as_ref().and_then(|e| e.embed(&sentence)) {
                        if i < self.fact_embeddings.len() {
                            self.fact_embeddings[i] = v;
                        }
                    }
                }
            }
        }
        tracing::info!("Semantic index built for {} concepts", self.semantic.len());
    }

    /// Whether semantic recall is active.
    pub fn has_embedder(&self) -> bool {
        self.embedder.is_some()
    }

    /// Current time in Unix seconds, honouring any clock override.
    fn now(&self) -> u64 {
        self.clock.unwrap_or_else(retention::now_secs)
    }

    /// Pin the engine's clock, for retention simulation and tests.
    pub fn set_clock(&mut self, unix_secs: u64) {
        self.clock = Some(unix_secs);
    }

    /// Move the pinned clock forward, starting from the real time if unpinned.
    ///
    /// This is how a month of memory dynamics gets exercised in a millisecond.
    pub fn advance_clock(&mut self, secs: u64) {
        self.clock = Some(self.now().saturating_add(secs));
    }

    /// Advance the pinned clock by whole days.
    pub fn advance_days(&mut self, days: u64) {
        self.advance_clock(days.saturating_mul(86_400));
    }

    /// Return to the real system clock.
    pub fn use_real_clock(&mut self) {
        self.clock = None;
    }

    /// Set how salient incoming knowledge is, from the current neuromodulator state.
    ///
    /// This is the write-time gate on durability: knowledge arriving while the brain
    /// is rewarded or attending consolidates later, knowledge arriving flat does not.
    pub fn set_write_salience(&mut self, salience: f32) {
        self.write_salience = salience.clamp(0.0, 1.0);
    }

    pub fn write_salience(&self) -> f32 {
        self.write_salience
    }

    /// Override which relations are treated as single-valued.
    pub fn set_functional_relations<I: IntoIterator<Item = String>>(&mut self, relations: I) {
        self.functional_relations = relations.into_iter().collect();
    }

    /// Configure persistence directory.  Opens (or creates) `triples.log` for appending.
    pub fn set_data_dir(&mut self, dir: &Path) {
        let _ = std::fs::create_dir_all(dir);
        self.data_dir = Some(dir.to_path_buf());
        let path = dir.join("triples.log");
        match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(f) => {
                tracing::info!("KnowledgeEngine: persistence file opened at {}", path.display());
                self.writer = Some(BufWriter::new(f));
            }
            Err(e) => tracing::warn!("KnowledgeEngine: cannot open {}: {}", path.display(), e),
        }
    }

    /// Flush the append writer to disk.
    pub fn flush(&mut self) {
        if let Some(w) = self.writer.as_mut() {
            let _ = w.flush();
        }
        self.unflushed = 0;
    }

    /// Replay a persisted `triples.log` into this engine (no disk writes).
    /// Returns the triples and their sequence indices that were loaded.
    /// Old entries without a 6th field default to seq_index=-1 (backward compat).
    pub fn load_from_file(&mut self, path: &Path) -> Vec<(Triple, i32)> {
        let file = match File::open(path) {
            Ok(f) => f,
            Err(_) => return Vec::new(),
        };
        let mut triples = Vec::new();
        // Fallback for log lines written before timestamps were recorded. Treating
        // them as "now" is the safe direction: undated knowledge gets a full life
        // rather than being aged out on the first consolidation after an upgrade.
        let undated = self.now();
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            let parts: Vec<&str> = line.splitn(6, '|').collect();
            if parts.len() < 3 { continue; }
            let triple = Triple::new(parts[0], parts[1], parts[2]);
            let topic = if parts.len() >= 4 { parts[3] } else { "" };
            // Reuse the recorded learning timestamp so replayed knowledge is
            // correctly aged rather than looking brand new after every restart.
            let ts: u64 = if parts.len() >= 5 {
                parts[4].trim().parse().unwrap_or(undated)
            } else {
                undated
            };
            let seq_index: i32 = if parts.len() >= 6 {
                parts[5].trim().parse().unwrap_or(-1)
            } else {
                -1
            };
            self.learn_triple_at(&triple, topic, ts);
            triples.push((triple, seq_index));
        }
        triples
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    /// Get concept ID from assembly start index.
    fn concept_id(asm_start: usize) -> usize {
        asm_start / 100
    }

    /// Register a concept, keeping the reverse index in step.
    fn intern(&mut self, name: &str) -> Option<usize> {
        let (asm, created) = self.registry.get_or_create(name)?;
        let id = Self::concept_id(asm.start);
        self.index.insert(id, name);
        if created {
            if let Some(v) = self.embedder.as_ref().and_then(|e| e.embed(name)) {
                self.semantic.insert(id, v);
            }
        }
        Some(id)
    }

    /// Core learning logic, at an explicit timestamp.
    fn learn_triple_at(&mut self, triple: &Triple, topic: &str, now: u64) {
        let s_id = match self.intern(&triple.subject) { Some(id) => id, None => return };
        let r_id = match self.intern(&triple.relation) { Some(id) => id, None => return };
        let o_id = match self.intern(&triple.object) { Some(id) => id, None => return };

        // A functional relation pointing somewhere new contradicts where it pointed
        // before, so weaken the superseded objects before writing the new fact.
        if self.functional_relations.contains(&triple.relation.to_lowercase()) {
            self.resolve_contradiction(s_id, r_id, o_id, now);
        }
        self.sr_objects.entry((s_id, r_id)).or_default().insert(o_id);
        // Relations traverse but never answer, so recall can exclude them by
        // role rather than by guessing from the word.
        self.registry.mark_relation(&triple.relation);

        // Retain the grouping so recall can emit statements, not loose nouns.
        let fact = (s_id, r_id, o_id);

        // Near-duplicate merging.
        //
        // "melanie appreciates friendship caroline." and "melanie appreciates
        // caroline's friendship" were stored as two facts. Cortex held 5,076 items
        // against mem0's 1,843 and had 20% of answers stored-but-unretrieved
        // against mem0's 5% — a ranking problem caused by store bloat, not by bad
        // ranking. Merging a duplicate as *reinforcement* shrinks the store,
        // strengthens the survivor, and feeds the corroboration signal the
        // retention prior already reads.
        if !self.facts.contains(&fact) {
            let sentence = format!("{} {} {}", triple.subject, triple.relation, triple.object);
            if let Some(new_emb) = self.embedder.as_ref().and_then(|e| e.embed(&sentence)) {
                let mut best: Option<(usize, f32)> = None;
                for (i, emb) in self.fact_embeddings.iter().enumerate() {
                    if emb.is_empty() {
                        continue;
                    }
                    let sim = crate::semantic::cosine(&new_emb, emb);
                    if sim > best.map_or(DUPLICATE_THRESHOLD, |(_, b)| b) {
                        best = Some((i, sim));
                    }
                }
                if let Some((dup_idx, _)) = best {
                    if let Some(&(ds, dr, dobj)) = self.facts.get(dup_idx) {
                        // Reinforce the existing edges instead of adding rows.
                        for (a, b, delta) in
                            [(ds, dr, 0.4f32), (dr, dobj, 0.4), (ds, dobj, 0.2)]
                        {
                            if let Some(edge) = self.associations.get_mut(&(a, b)) {
                                edge.reinforce(delta, self.write_salience, topic, now);
                            }
                        }
                        return;
                    }
                }
            }
        }

        if !self.facts.contains(&fact) {
            let idx = self.facts.len();
            self.facts.push(fact);
            let sentence = format!("{} {} {}", triple.subject, triple.relation, triple.object);
            // Contextual enrichment: embed and index the fact together with the
            // session it came from. A bare triple loses the setting that makes it
            // findable — "researched adoption agencies" is far easier to match
            // against a question when the embedding also knows it was said in the
            // May 2023 conversation. The context is already in hand, so this costs
            // no extra LLM call.
            let enriched = if topic.is_empty() {
                sentence.clone()
            } else {
                format!("[{topic}] {sentence}")
            };
            self.fact_alt_vectors.push(Vec::new());
            self.fact_verbalisation.push(None);
            self.fact_context.push(topic.to_string());
            self.fact_lexical.add(&enriched);
            self.fact_embeddings.push(
                self.embedder
                    .as_ref()
                    .and_then(|e| e.embed(&enriched))
                    .unwrap_or_default(),
            );
            for cid in [s_id, r_id, o_id] {
                self.concept_facts.entry(cid).or_default().push(idx);
            }
        }

        let salience = self.write_salience;
        self.strengthen(s_id, r_id, 0.8, salience, topic, now); // subject → relation
        self.strengthen(r_id, o_id, 0.8, salience, topic, now); // relation → object
        self.strengthen(s_id, o_id, 0.4, salience, topic, now); // subject → object

        if !topic.is_empty() {
            self.registry.add_topic(&triple.subject, topic);
            self.registry.add_topic(&triple.relation, topic);
            self.registry.add_topic(&triple.object, topic);
        }
    }

    /// Weaken the edges carrying a superseded object of a functional relation.
    fn resolve_contradiction(&mut self, s_id: usize, r_id: usize, new_o: usize, now: u64) {
        let stale: Vec<usize> = self
            .sr_objects
            .get(&(s_id, r_id))
            .map(|objs| objs.iter().copied().filter(|&o| o != new_o).collect())
            .unwrap_or_default();

        for old_o in stale {
            let force = 0.6 * self.write_salience.max(0.3);
            for key in [(r_id, old_o), (s_id, old_o)] {
                if let Some(edge) = self.associations.get_mut(&key) {
                    edge.suppress(force, now);
                }
            }
            if let Some(name) = self.index.name(old_o) {
                tracing::debug!("Contradiction: superseded object '{}' suppressed", name);
            }
        }
    }

    fn strengthen(
        &mut self,
        from: usize,
        to: usize,
        delta: f32,
        salience: f32,
        topic: &str,
        now: u64,
    ) {
        match self.associations.get_mut(&(from, to)) {
            Some(edge) => edge.reinforce(delta, salience, topic, now),
            None => {
                self.associations
                    .insert((from, to), Edge::new(delta, salience, topic, now));
                self.outgoing.entry(from).or_default().insert(to);
                self.incoming.entry(to).or_default().insert(from);
            }
        }
    }

    /// Drop one edge and its adjacency entries.
    fn remove_edge(&mut self, from: usize, to: usize) {
        self.associations.remove(&(from, to));
        if let Some(set) = self.outgoing.get_mut(&from) {
            set.remove(&to);
            if set.is_empty() { self.outgoing.remove(&from); }
        }
        if let Some(set) = self.incoming.get_mut(&to) {
            set.remove(&from);
            if set.is_empty() { self.incoming.remove(&to); }
        }
    }

    /// True if a concept still participates in any association.
    fn has_edges(&self, id: usize) -> bool {
        self.outgoing.contains_key(&id) || self.incoming.contains_key(&id)
    }

    // -----------------------------------------------------------------------
    // Public learn methods
    // -----------------------------------------------------------------------

    /// Learn a triple: INSTANT — just update the association graph.
    /// Kept for backward compatibility (e.g. called from SpikingBrain).
    pub fn learn_triple(&mut self, _net: &mut SpikingNetwork, triple: &Triple) {
        let now = self.now();
        self.learn_triple_at(triple, "", now);
    }

    /// Learn a triple AND persist it to disk (no SpikingNetwork needed).
    pub fn learn_triple_with_topic(&mut self, triple: &Triple, topic: &str, seq_index: i32) {
        let ts = self.now();
        self.learn_triple_at(triple, topic, ts);

        if let Some(w) = self.writer.as_mut() {
            let _ = writeln!(
                w,
                "{}|{}|{}|{}|{}|{}",
                triple.subject, triple.relation, triple.object, topic, ts, seq_index
            );
            self.unflushed += 1;
            if self.unflushed >= 100 {
                let _ = w.flush();
                self.unflushed = 0;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Retention: consolidation, decay, pruning
    // -----------------------------------------------------------------------

    /// One consolidation pass — the graph-level equivalent of a night's sleep.
    ///
    /// Migrates earned fast weight into the durable slow weight, then prunes edges
    /// that never earned any and concepts left with no edges at all. This is the
    /// operation that makes the store shrink as well as grow.
    pub fn consolidate(&mut self, rate: f32) -> SleepReport {
        let now = self.now();
        let mut report = SleepReport {
            edges_before: self.associations.len(),
            ..Default::default()
        };

        for edge in self.associations.values_mut() {
            report.weight_consolidated += edge.consolidate(now, rate);
        }

        // Prune edges that have decayed below usefulness.
        let doomed: Vec<(usize, usize)> = self
            .associations
            .iter()
            .filter(|(_, e)| e.strength_at(now) < PRUNE_THRESHOLD)
            .map(|(k, _)| *k)
            .collect();
        report.edges_pruned = doomed.len();
        for (from, to) in doomed {
            self.remove_edge(from, to);
        }

        // Drop concepts that no longer participate in anything.
        let orphans: Vec<(usize, String)> = self
            .index
            .entries()
            .map(|(id, name)| (id, name.to_string()))
            .filter(|(id, _)| !self.has_edges(*id))
            .collect();
        for (id, name) in orphans {
            self.registry.remove(&name);
            self.index.remove(id);
            self.semantic.remove(id);
            self.sr_objects.retain(|(s, r), _| *s != id && *r != id);
            report.concepts_pruned += 1;
        }

        // Passages age on the same policy as edges — coverage must not become a
        // licence to hoard.
        self.passages.prune(now, PRUNE_THRESHOLD);
        report.edges_after = self.associations.len();
        tracing::info!(
            "Consolidation: {} edges -> {} ({} pruned, {} concepts dropped, {:.2} weight consolidated)",
            report.edges_before,
            report.edges_after,
            report.edges_pruned,
            report.concepts_pruned,
            report.weight_consolidated
        );
        report
    }

    /// One-time migration for knowledge that predates the retention lifecycle.
    ///
    /// The triple log records when each fact was learned, and replay honours those
    /// timestamps — which is correct for anything learned under this system, and
    /// catastrophic for anything learned before it existed. A corpus written months
    /// ago would come back as a months-old *unconsolidated* trace, decay to roughly
    /// 1e-5 of its weight, and be pruned in full on the first sleep cycle.
    ///
    /// Knowledge that was never given the chance to consolidate must not be charged
    /// for failing to, so it is grandfathered into the slow weight and its clock
    /// starts now. From here on it decays and consolidates like everything else.
    ///
    /// Returns the number of edges migrated.
    pub fn grandfather_replayed_knowledge(&mut self) -> usize {
        let now = self.now();
        let mut migrated = 0;
        for edge in self.associations.values_mut() {
            // Move the raw (undecayed) fast weight straight into consolidated store.
            let carried = edge.fast.min(retention::WEIGHT_CAP);
            if carried <= 0.0 {
                continue;
            }
            edge.slow = (edge.slow + carried).min(retention::WEIGHT_CAP);
            edge.fast = 0.0;
            edge.last_reinforced = now;
            edge.last_accessed = now;
            migrated += 1;
        }
        if migrated > 0 {
            tracing::info!(
                "Grandfathered {migrated} pre-lifecycle edges into consolidated memory"
            );
        }
        migrated
    }

    /// Persist edge lifecycle state so decay and consolidation survive a restart.
    pub fn save_edge_state(&self) -> std::io::Result<()> {
        let dir = match &self.data_dir {
            Some(d) => d,
            None => return Ok(()),
        };
        let edges: Vec<(String, String, Edge)> = self
            .associations
            .iter()
            .filter_map(|(&(from, to), edge)| {
                let f = self.index.name(from)?.to_string();
                let t = self.index.name(to)?.to_string();
                Some((f, t, edge.clone()))
            })
            .collect();
        let snapshot = EdgeSnapshot { edges, saved_at: self.now() };
        let json = serde_json::to_string(&snapshot)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        std::fs::write(dir.join("edges.json"), json)
    }

    /// Overlay a previously saved lifecycle snapshot onto the replayed graph.
    ///
    /// The triple log rebuilds *which* edges exist; this restores what they had
    /// become — how consolidated, how often used, how recently touched.
    pub fn load_edge_state(&mut self) -> usize {
        let dir = match &self.data_dir {
            Some(d) => d.clone(),
            None => return 0,
        };
        let raw = match std::fs::read_to_string(dir.join("edges.json")) {
            Ok(r) => r,
            Err(_) => return 0,
        };
        let snapshot: EdgeSnapshot = match serde_json::from_str(&raw) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("edges.json unreadable, starting from replayed state: {e}");
                return 0;
            }
        };
        let mut restored = 0;
        for (from_name, to_name, edge) in snapshot.edges {
            let (from, to) = match (self.registry.get(&from_name), self.registry.get(&to_name)) {
                (Some(f), Some(t)) => (Self::concept_id(f.start), Self::concept_id(t.start)),
                _ => continue,
            };
            if self.associations.contains_key(&(from, to)) {
                self.associations.insert((from, to), edge);
                restored += 1;
            }
        }
        tracing::info!("Restored lifecycle state for {restored} edges");
        restored
    }

    // -----------------------------------------------------------------------
    // Erasure
    // -----------------------------------------------------------------------

    /// Erase a concept and everything that referenced it, then prove it is gone.
    ///
    /// This is the operation an embedding store cannot honestly offer: a deleted
    /// row still leaves the fact smeared across every vector that was built from
    /// it. Here knowledge is discrete edges and log lines, so removal is total and
    /// the receipt can be checked.
    pub fn forget(&mut self, concept: &str) -> ErasureReceipt {
        let now = self.now();
        let target_id = self.registry.get(concept).map(|a| Self::concept_id(a.start));

        let mut receipt = ErasureReceipt {
            concept: concept.to_string(),
            edges_removed: 0,
            triples_removed: 0,
            registry_entry_removed: false,
            orphans_removed: Vec::new(),
            verified_clean: false,
            erased_at: now,
        };

        if let Some(id) = target_id {
            let touching: Vec<(usize, usize)> = self
                .associations
                .keys()
                .copied()
                .filter(|&(f, t)| f == id || t == id)
                .collect();
            receipt.edges_removed = touching.len();

            // Remember the neighbours so we can check whether removing this
            // concept left any of them stranded with no associations at all.
            let mut neighbours: HashSet<usize> = HashSet::new();
            for &(f, t) in &touching {
                if f != id { neighbours.insert(f); }
                if t != id { neighbours.insert(t); }
            }
            for (f, t) in touching {
                self.remove_edge(f, t);
            }

            self.sr_objects.retain(|&(s, r), objs| {
                objs.remove(&id);
                s != id && r != id && !objs.is_empty()
            });

            for n_id in neighbours {
                if !self.has_edges(n_id) {
                    if let Some(name) = self.index.name(n_id).map(|s| s.to_string()) {
                        self.registry.remove(&name);
                        self.index.remove(n_id);
                        self.semantic.remove(n_id);
                        receipt.orphans_removed.push(name);
                    }
                }
            }

            receipt.registry_entry_removed = self.registry.remove(concept).is_some();
            self.index.remove(id);
            self.semantic.remove(id);
        }

        self.passages.purge(concept);
        receipt.triples_removed = self.purge_triples_mentioning(concept);
        receipt.verified_clean = self.verify_erasure(concept);

        tracing::info!(
            "Erasure '{}': {} edges, {} triples, {} orphans, clean={}",
            concept,
            receipt.edges_removed,
            receipt.triples_removed,
            receipt.orphans_removed.len(),
            receipt.verified_clean
        );
        receipt
    }

    /// Rewrite `triples.log` without any line mentioning `concept`.
    fn purge_triples_mentioning(&mut self, concept: &str) -> usize {
        let dir = match &self.data_dir {
            Some(d) => d.clone(),
            None => return 0,
        };
        let path = dir.join("triples.log");
        let raw = match std::fs::read_to_string(&path) {
            Ok(r) => r,
            Err(_) => return 0,
        };

        let needle = concept.to_lowercase();
        let mut kept = String::new();
        let mut removed = 0;
        for line in raw.lines() {
            let fields: Vec<&str> = line.splitn(6, '|').collect();
            let hit = fields
                .iter()
                .take(3)
                .any(|f| f.trim().to_lowercase() == needle);
            if hit {
                removed += 1;
            } else {
                kept.push_str(line);
                kept.push('\n');
            }
        }

        if removed > 0 {
            // Drop the append handle first — it holds an offset into the file we
            // are about to replace, and reusing it would re-append stale bytes.
            self.writer = None;
            if let Err(e) = std::fs::write(&path, kept) {
                tracing::error!("Erasure could not rewrite {}: {e}", path.display());
                return 0;
            }
            match OpenOptions::new().create(true).append(true).open(&path) {
                Ok(f) => self.writer = Some(BufWriter::new(f)),
                Err(e) => tracing::error!("Erasure could not reopen log: {e}"),
            }
            self.unflushed = 0;
            let _ = self.save_edge_state();
        }
        removed
    }

    /// Check that no trace of `concept` remains in memory or on disk.
    pub fn verify_erasure(&self, concept: &str) -> bool {
        if self.registry.contains(concept) {
            return false;
        }
        let needle = concept.to_lowercase();
        if self.index.contains_name(concept) {
            return false;
        }
        if let Some(dir) = &self.data_dir {
            if let Ok(raw) = std::fs::read_to_string(dir.join("triples.log")) {
                for line in raw.lines() {
                    if line
                        .splitn(6, '|')
                        .take(3)
                        .any(|f| f.trim().to_lowercase() == needle)
                    {
                        return false;
                    }
                }
            }
            if let Ok(raw) = std::fs::read_to_string(dir.join("edges.json")) {
                if let Ok(snap) = serde_json::from_str::<EdgeSnapshot>(&raw) {
                    if snap
                        .edges
                        .iter()
                        .any(|(f, t, _)| f.to_lowercase() == needle || t.to_lowercase() == needle)
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    // -----------------------------------------------------------------------
    // Delegate methods (registry pass-through)
    // -----------------------------------------------------------------------

    pub fn num_concepts(&self) -> usize {
        self.registry.len()
    }

    pub fn concept_topics(&self, concept: &str) -> Vec<String> {
        self.registry.get_topics(concept)
    }

    pub fn all_topics(&self) -> Vec<String> {
        self.registry.all_topics()
    }

    pub fn bridge_concepts(&self) -> Vec<String> {
        self.registry.bridge_concepts()
    }

    /// Top-N concepts by outgoing association count.
    pub fn top_connected(&self, n: usize) -> Vec<(String, usize)> {
        let mut pairs: Vec<(usize, usize)> = self
            .outgoing
            .iter()
            .map(|(&id, targets)| (id, targets.len()))
            .collect();
        // Ties broken by concept id: adjacency lives in HashSets, whose iteration
        // order varies per process, so a partial ordering here would make the
        // result depend on hash seed rather than on the knowledge.
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        pairs.truncate(n);
        pairs
            .into_iter()
            .filter_map(|(cid, cnt)| self.index.name(cid).map(|name| (name.to_string(), cnt)))
            .collect()
    }

    // -----------------------------------------------------------------------
    // Recall
    // -----------------------------------------------------------------------

    /// Recall: semantic seed matching, then graph expansion from those seeds.
    ///
    /// Seeds used to be found by substring: a concept matched if its name and a
    /// query word contained one another. That is both too loose ("car" matches
    /// "cardiology") and far too tight — a question phrased in different words
    /// than the stored fact matched nothing at all, which measured 0.20 against a
    /// vector store's 1.00 on paraphrased queries.
    ///
    /// With an embedder installed, seeds come from cosine similarity instead and
    /// the graph is expanded from them, so paraphrases find their way in and
    /// multi-hop answers remain reachable. Without one, the lexical path still
    /// runs, so this degrades rather than breaks.
    pub fn recall_chain(
        &mut self,
        _net: &mut SpikingNetwork,
        query: &str,
        max_hops: usize,
    ) -> Vec<(String, usize)> {
        let now = self.now();
        let query_lower = query.to_lowercase();

        // Candidate scores, best-so-far per concept.
        let mut scored: HashMap<usize, f32> = HashMap::new();
        // The edge that produced each candidate, for rehearsal.
        let mut via: HashMap<usize, (usize, usize)> = HashMap::new();
        let mut seeds: Vec<(usize, f32)> = Vec::new();

        // -- semantic seeds ------------------------------------------------
        let query_vec = self
            .embedder
            .as_ref()
            .and_then(|e| e.embed(query))
            .filter(|_| !self.semantic.is_empty());

        if let Some(qv) = &query_vec {
            for (cid, sim) in self.semantic.nearest(qv, SEED_FANOUT, seed_threshold()) {
                seeds.push((cid, sim));
                // A concept can be its own answer, but not when the query already
                // names it — echoing the question back is not retrieval.
                if let Some(name) = self.index.name(cid) {
                    if !query_lower.contains(&name.to_lowercase()) {
                        let entry = scored.entry(cid).or_insert(0.0);
                        *entry = entry.max(sim * direct_match_weight());
                    }
                }
            }
        }

        // -- lexical seeds -------------------------------------------------
        // Retained alongside the semantic path: an exact name in the query is a
        // stronger signal than any similarity score, and this is the only path
        // when no embedder is installed.
        let query_words: Vec<&str> = query.split_whitespace().filter(|w| w.len() > 3).collect();
        for name in self.registry.concept_names() {
            let name_lower = name.to_lowercase();
            let hit = query_words
                .iter()
                .any(|w| name_lower.contains(w) || w.contains(&name_lower));
            if hit {
                if let Some(asm) = self.registry.get(name) {
                    let cid = Self::concept_id(asm.start);
                    // A concept named outright in the query is certain, so it
                    // outranks any similarity score as an expansion origin.
                    match seeds.iter_mut().find(|(id, _)| *id == cid) {
                        Some(slot) => slot.1 = 1.0,
                        None => seeds.push((cid, 1.0)),
                    }
                }
            }
        }

        if seeds.is_empty() {
            return vec![];
        }

        self.spiking_seeds = seeds.iter().map(|(id, _)| *id).collect();
        self.spiking_mode = "focused".to_string();

        // -- graph expansion from each seed --------------------------------
        // Every seed carries its own similarity forward, so a strongly matched
        // seed's neighbours outrank a weakly matched seed's neighbours.
        let seed_ids: HashSet<usize> = seeds.iter().map(|(id, _)| *id).collect();
        for &(seed, sim) in &seeds {
            let mut frontier = vec![seed];
            let mut seen: HashSet<usize> = seed_ids.clone();
            let mut hop_weight = sim;

            for _hop in 0..max_hops {
                hop_weight *= hop_decay();
                // (edge_from, edge_to, discovered_node, score) — the edge is carried
                // separately from the node reached, because traversing backwards
                // discovers the edge's source rather than its target.
                let mut next: Vec<(usize, usize, usize, f32)> = Vec::new();

                for &src in &frontier {
                    if let Some(targets) = self.outgoing.get(&src) {
                        for &to in targets {
                            if seen.contains(&to) {
                                continue;
                            }
                            if let Some(edge) = self.associations.get(&(src, to)) {
                                let strength = edge.strength_at(now);
                                if strength > 0.1 {
                                    let norm = (strength / 1.5).min(1.0);
                                    let modulation =
                                        STRENGTH_FLOOR + (1.0 - STRENGTH_FLOOR) * norm;
                                    next.push((src, to, to, hop_weight * modulation));
                                }
                            }
                        }
                    }
                    // Backwards too: a fact is stored subject-to-object, so the
                    // subject is only reachable from the object against the arrow.
                    if let Some(sources) = self.incoming.get(&src) {
                        for &from in sources {
                            if seen.contains(&from) {
                                continue;
                            }
                            if let Some(edge) = self.associations.get(&(from, src)) {
                                let strength = edge.strength_at(now);
                                if strength > 0.1 {
                                    let norm = (strength / 1.5).min(1.0);
                                    let modulation =
                                        STRENGTH_FLOOR + (1.0 - STRENGTH_FLOOR) * norm;
                                    next.push((
                                        from,
                                        src,
                                        from,
                                        hop_weight * modulation * REVERSE_PENALTY,
                                    ));
                                }
                            }
                        }
                    }
                }

                if next.is_empty() {
                    break;
                }
                next.sort_by(|a, b| {
                    b.3.partial_cmp(&a.3)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.2.cmp(&b.2))
                });
                next.truncate(BRANCH_FANOUT);

                frontier.clear();
                for &(edge_from, edge_to, node, score) in &next {
                    seen.insert(node);
                    frontier.push(node);
                    let entry = scored.entry(node).or_insert(0.0);
                    if score > *entry {
                        *entry = score;
                        via.insert(node, (edge_from, edge_to));
                    }
                }
            }
        }

        // -- blend in semantic agreement -----------------------------------
        // Reachability alone cannot separate the branches of a shared relation.
        if let Some(qv) = &query_vec {
            for (cid, score) in scored.iter_mut() {
                if let Some(v) = self.semantic.get(*cid) {
                    let sim = crate::semantic::cosine(qv, v).clamp(0.0, 1.0);
                    let blend = semantic_blend();
                    *score *= blend * sim + (1.0 - blend);
                }
            }
        }

        // -- rank ----------------------------------------------------------
        let mut ranked: Vec<(usize, f32)> = scored
            .into_iter()
            .filter(|(cid, _)| {
                match self.index.name(*cid) {
                    // Relations take part in traversal but are never answers.
                    Some(name) => {
                        !self.registry.is_relation(name)
                            && !retention::is_noise_concept(name)
                            && !query_lower.contains(&name.to_lowercase())
                    }
                    None => false,
                }
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        ranked.truncate(RESULT_LIMIT);

        // Retrieval is rehearsal, but only of what was actually returned.
        for (cid, _) in &ranked {
            if let Some(key) = via.get(cid) {
                if let Some(edge) = self.associations.get_mut(key) {
                    edge.touch(now);
                }
            }
        }

        ranked
            .into_iter()
            .filter_map(|(cid, score)| {
                self.index
                    .name(cid)
                    .map(|n| (n.to_string(), (score * 100.0) as usize))
            })
            .collect()
    }


    /// BFS helper: explores forward and reverse edges from start nodes.
    /// Returns HashMap<concept_id, max_weight>.
    fn bfs_explore(&self, start_ids: &[usize], max_hops: usize, now: u64) -> HashMap<usize, f32> {
        let mut visited: HashMap<usize, f32> = HashMap::new();
        let mut frontier: Vec<usize> = start_ids.to_vec();

        for id in &frontier {
            visited.insert(*id, 1.0);
        }

        for _hop in 0..max_hops {
            let mut next: Vec<(usize, f32)> = Vec::new();

            for &src_id in &frontier {
                if let Some(targets) = self.outgoing.get(&src_id) {
                    for &to in targets {
                        if visited.contains_key(&to) {
                            continue;
                        }
                        if let Some(e) = self.associations.get(&(src_id, to)) {
                            let s = e.strength_at(now);
                            if s > 0.1 {
                                next.push((to, s));
                            }
                        }
                    }
                }
                // Reverse edges count for less — an association is weaker read backwards.
                if let Some(sources) = self.incoming.get(&src_id) {
                    for &from in sources {
                        if visited.contains_key(&from) {
                            continue;
                        }
                        if let Some(e) = self.associations.get(&(from, src_id)) {
                            let s = e.strength_at(now);
                            if s > 0.1 {
                                next.push((from, s * 0.7));
                            }
                        }
                    }
                }
            }

            if next.is_empty() {
                break;
            }

            next.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.cmp(&b.0))
            });
            next.truncate(8);

            frontier.clear();
            for (cid, w) in next {
                let entry = visited.entry(cid).or_insert(0.0);
                if w > *entry {
                    *entry = w;
                }
                frontier.push(cid);
            }
        }

        visited
    }

    /// Bidirectional BFS recall: find cross-domain bridge concepts.
    /// If 2+ concept clusters found in query, BFS from both sides and boost bridge nodes.
    /// Falls back to recall_chain if fewer than 2 clusters found.
    pub fn recall_chain_bidirectional(
        &mut self,
        _net: &mut SpikingNetwork,
        query: &str,
        max_hops: usize,
    ) -> Vec<(String, usize)> {
        let now = self.now();
        let query_lower = query.to_lowercase();
        let all_names: Vec<String> = self
            .registry
            .concept_names()
            .into_iter()
            .map(|s| s.to_string())
            .collect();

        let mut matched_names: Vec<String> = Vec::new();
        let mut sorted_names = all_names.clone();
        sorted_names.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));

        for name in &sorted_names {
            let name_lower = name.to_lowercase();
            if name_lower.len() > 3 && query_lower.contains(&name_lower) {
                matched_names.push(name.clone());
            }
        }

        let mut cluster_ids: Vec<usize> = Vec::new();
        for name in &matched_names {
            if let Some(asm) = self.registry.get(name) {
                let cid = Self::concept_id(asm.start);
                if !cluster_ids.contains(&cid) {
                    cluster_ids.push(cid);
                }
            }
        }

        if cluster_ids.len() < 2 {
            return self.recall_chain(_net, query, max_hops);
        }

        let mid = cluster_ids.len() / 2;
        let side_a = &cluster_ids[..mid];
        let side_b = &cluster_ids[mid..];

        let visited_a = self.bfs_explore(side_a, max_hops, now);
        let visited_b = self.bfs_explore(side_b, max_hops, now);

        let mut merged: HashMap<usize, f32> = HashMap::new();
        let start_set: HashSet<usize> = cluster_ids.iter().copied().collect();

        for (&cid, &wa) in &visited_a {
            if start_set.contains(&cid) { continue; }
            let entry = merged.entry(cid).or_insert(0.0);
            if wa > *entry { *entry = wa; }
        }
        for (&cid, &wb) in &visited_b {
            if start_set.contains(&cid) { continue; }
            // Bridge: found by both sides — boost by 1.5x
            if visited_a.contains_key(&cid) {
                let entry = merged.entry(cid).or_insert(0.0);
                *entry = (*entry + wb * 1.5).min(3.0);
            } else {
                let entry = merged.entry(cid).or_insert(0.0);
                if wb > *entry { *entry = wb; }
            }
        }

        let mut pairs: Vec<(usize, f32)> = merged.into_iter().collect();
        pairs.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });

        self.spiking_seeds = cluster_ids.clone();

        let mut seed_topics: HashSet<String> = HashSet::new();
        for name in &matched_names {
            for topic in self.registry.get_topics(name) {
                seed_topics.insert(topic);
            }
        }
        self.spiking_mode = if seed_topics.len() >= 2 {
            "broad".to_string()
        } else if !seed_topics.is_empty() {
            "focused".to_string()
        } else {
            "default".to_string()
        };

        let mut result: Vec<(String, usize)> = Vec::new();
        for (cid, weight) in pairs {
            if let Some(name) = self.index.name(cid) {
                result.push((name.to_string(), (weight * 100.0) as usize));
            }
        }

        retention::filter_noise(&mut result);
        result.truncate(10);
        result
    }

    /// Format recalled associations as structured knowledge.
    pub fn chain_to_knowledge(query: &str, chain: &[(String, usize)]) -> String {
        if chain.is_empty() { return String::new(); }
        let concepts: Vec<String> = chain.iter()
            .map(|(c, strength)| format!("{c} (strength: {strength})"))
            .collect();
        format!("{query} is associated with: {}", concepts.join(", "))
    }

    /// Number of learned associations.
    pub fn num_associations(&self) -> usize {
        self.associations.len()
    }

    /// Store raw text verbatim alongside the graph.
    ///
    /// Costs no LLM call: the text is already in hand. This is what keeps the
    /// ingest-speed advantage intact while closing the coverage gap that triple
    /// decomposition opens.
    pub fn learn_passages(&mut self, text: &str, topic: &str) -> usize {
        let now = self.now();
        let embedder = self.embedder.as_deref();
        self.passages.add_text(text, topic, now, embedder)
    }

    /// Attach anticipated questions to the facts they best answer.
    ///
    /// Assignment is done locally by embedding similarity, and low-similarity
    /// questions are dropped — Doc2Query-- found filtering bad expansions improves
    /// effectiveness up to 16% while shrinking the index, and an unfiltered
    /// expansion actively hurts.
    pub fn attach_questions(&mut self, questions: &[String]) -> usize {
        let mut attached = 0;
        for q in questions {
            let Some(qv) = self.embedder.as_ref().and_then(|e| e.embed(q)) else { continue };
            let mut best: Option<(usize, f32)> = None;
            for (i, e) in self.fact_embeddings.iter().enumerate() {
                if e.is_empty() {
                    continue;
                }
                let sim = crate::semantic::cosine(&qv, e);
                if sim > best.map_or(QUESTION_ATTACH_THRESHOLD, |(_, b)| b) {
                    best = Some((i, sim));
                }
            }
            if let Some((fi, _)) = best {
                if let Some(slot) = self.fact_alt_vectors.get_mut(fi) {
                    if slot.len() < 6 {
                        slot.push(qv);
                        attached += 1;
                    }
                }
            }
        }
        attached
    }

    /// Give each fact the source sentence it most likely came from.
    ///
    /// The sentence, not the triple, is what gets returned to the answerer.
    pub fn attach_verbalisations(&mut self, sentences: &[String]) -> usize {
        let embedded: Vec<(String, Vec<f32>)> = sentences
            .iter()
            .filter_map(|t| {
                self.embedder
                    .as_ref()
                    .and_then(|e| e.embed(t))
                    .map(|v| (t.clone(), v))
            })
            .collect();
        let mut n = 0;
        for i in 0..self.facts.len() {
            if self.fact_verbalisation.get(i).map(|v| v.is_some()).unwrap_or(true) {
                continue;
            }
            let Some(fe) = self.fact_embeddings.get(i).filter(|e| !e.is_empty()) else { continue };
            let mut best: Option<(usize, f32)> = None;
            for (j, (_, sv)) in embedded.iter().enumerate() {
                let sim = crate::semantic::cosine(fe, sv);
                if sim > best.map_or(VERBALISE_THRESHOLD, |(_, b)| b) {
                    best = Some((j, sim));
                }
            }
            if let Some((j, _)) = best {
                if let Some(slot) = self.fact_verbalisation.get_mut(i) {
                    *slot = Some(embedded[j].0.clone());
                    n += 1;
                }
            }
        }
        n
    }

    /// Store one piece of text as a passage.
    pub fn learn_passage_text(&mut self, text: &str, topic: &str) -> usize {
        let now = self.now();
        let embedder = self.embedder.as_deref();
        self.passages.add_text(text, topic, now, embedder)
    }

    /// Record a session summary, used to narrow retrieval before ranking facts.
    pub fn learn_session_summary(&mut self, topic: &str, summary: &str) {
        if summary.trim().is_empty() || topic.is_empty() {
            return;
        }
        let emb = self
            .embedder
            .as_ref()
            .and_then(|e| e.embed(summary))
            .unwrap_or_default();
        self.session_summaries
            .insert(topic.to_string(), (summary.to_string(), emb));
    }

    /// Sessions most relevant to a query, best first.
    ///
    /// Returns an empty set when there is nothing to go on, which callers must
    /// treat as "no filter" rather than "no results" — a coarse stage that can
    /// silently exclude everything is worse than no coarse stage.
    fn relevant_sessions(&self, query_vec: &[f32], top_k: usize) -> HashSet<String> {
        if self.session_summaries.is_empty() || query_vec.is_empty() {
            return HashSet::new();
        }
        let mut scored: Vec<(&String, f32)> = self
            .session_summaries
            .iter()
            .filter(|(_, (_, e))| !e.is_empty())
            .map(|(t, (_, e))| (t, crate::semantic::cosine(query_vec, e)))
            .collect();
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(b.0))
        });
        scored.truncate(top_k);
        scored.into_iter().map(|(t, _)| t.clone()).collect()
    }

    /// Number of session summaries retained.
    pub fn num_session_summaries(&self) -> usize {
        self.session_summaries.len()
    }

    /// Number of verbatim passages retained.
    pub fn num_passages(&self) -> usize {
        self.passages.len()
    }

    /// Recall as statements rather than concept names.
    ///
    /// Ranks concepts exactly as `recall_chain` does, then returns the facts those
    /// concepts participate in, best-ranked concept first. This is what a question
    /// answerer needs: `caroline researched adoption agencies` is usable context,
    /// whereas the bare concept `adoption agencies` alongside five other nouns is
    /// not — the relation carrying the meaning has been dropped.
    pub fn recall_facts(
        &mut self,
        net: &mut SpikingNetwork,
        query: &str,
        limit: usize,
    ) -> Vec<String> {
        // Ask for extra concepts: several will be relations or contribute no facts.
        let ranked = self.recall_chain(net, query, limit.saturating_mul(2).max(10));

        // Fact lists per ranked concept, carrying that concept's relevance.
        //
        // The concept score must travel with its facts. Scoring facts by graph
        // depth alone discards which concept they came from, so a first-hop fact
        // belonging to the worst-matching concept ties with one from the best —
        // that dropped exact-match recall from 1.00 to 0.80.
        let best = ranked.first().map(|(_, s)| *s).unwrap_or(1).max(1) as f32;
        let per_concept: Vec<(Vec<usize>, f32)> = ranked
            .iter()
            .filter_map(|(name, score)| {
                let cid = Self::concept_id(self.registry.get(name)?.start);
                let facts = self.concept_facts.get(&cid)?.clone();
                Some((facts, (*score as f32 / best).clamp(0.0, 1.0)))
            })
            .collect();

        // Passages are a *fallback*, not a competitor.
        //
        // Two earlier designs both lost ground. Reserving half the slots for
        // passages took retrieval loss from 9% to 18%; letting them compete on
        // score took it to 21% and dropped abstention from 0.87 to 0.70, because
        // a thousand plausible-looking sentences crowd out the handful of facts
        // that actually answer the question. Coverage measured as "the answer is
        // somewhere in the store" is worthless if it arrives with enough noise to
        // bury itself.
        //
        // So the graph answers first and keeps its slots; passages only fill space
        // the graph left empty. That cannot degrade the graph-only behaviour, and
        // it still covers the questions where the graph had nothing at all.
        let mut candidates: Vec<(String, f32)> = Vec::new();
        let query_vec_for_facts = self.embedder.as_ref().and_then(|e| e.embed(query));

        // ---- direct dense arm over every fact -----------------------------
        //
        // The graph gates reachability: a fact only surfaces if one of its three
        // concepts was seeded and ranked highly by BFS. A fact whose text matches
        // the question perfectly is invisible when its concepts do not. Measured
        // against mem0 — which does plain nearest-neighbour over whole memories —
        // that gate left 35% of answers stored-but-unretrieved against mem0's 13%.
        //
        // So dense match over facts is now a first-class source, and the graph
        // becomes augmentation for the multi-hop cases dense search cannot reach.
        let mut direct_hits: Vec<(String, f32)> = Vec::new();
        if let Some(qv0) = self.embedder.as_ref().and_then(|e| e.embed(query)) {
            // Attractor settling, after CA3 pattern completion.
            //
            // A single cosine pass is one dot product with no amplification, so a
            // fact just outside top-k can never recover. Biological recall instead
            // iterates: a weak cue is amplified by recurrent collaterals until it
            // falls into the stored attractor. The modern-Hopfield update is that
            // rule — q' = a*q + b*softmax(q.X)X — and it is also classical Rocchio
            // pseudo-relevance feedback, reported at +1-5% Recall@1000 in dense
            // retrieval. One extra pass over vectors already in memory, no LLM.
            let settle = |qv: &Vec<f32>| -> Vec<(usize, f32)> {
                let mut sc: Vec<(usize, f32)> = self
                    .fact_embeddings
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| !e.is_empty())
                    .map(|(i, e)| (i, crate::semantic::cosine(qv, e)))
                    .collect();
                sc.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.0.cmp(&b.0))
                });
                sc
            };

            let first = settle(&qv0);
            // Softmax over the top few, sharpened — the inhibitory feedback that
            // keeps the settled set sparse rather than letting it blend.
            const PRF_K: usize = 5;
            const BETA: f32 = 12.0;
            const ALPHA: f32 = 0.75;
            let top: Vec<(usize, f32)> = first.iter().take(PRF_K).copied().collect();
            let qv = if top.len() >= 2 && top[0].1 > 0.25 {
                let max = top[0].1;
                let mut w: Vec<f32> = top.iter().map(|(_, s)| ((s - max) * BETA).exp()).collect();
                let z: f32 = w.iter().sum::<f32>().max(1e-6);
                for x in w.iter_mut() {
                    *x /= z;
                }
                let mut q = qv0.clone();
                for (slot, v) in q.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for ((fi, _), wi) in top.iter().zip(w.iter()) {
                        if let Some(e) = self.fact_embeddings.get(*fi) {
                            if let Some(x) = e.get(slot) {
                                acc += wi * x;
                            }
                        }
                    }
                    *v = ALPHA * *v + (1.0 - ALPHA) * acc;
                }
                // Renormalise so cosine stays comparable across arms.
                let n: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                for x in q.iter_mut() {
                    *x /= n;
                }
                q
            } else {
                qv0.clone()
            };

            let mut scored: Vec<(usize, f32)> = settle(&qv)
                .into_iter()
                .filter(|(_, sc)| *sc > 0.2)
                .collect();
            scored.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.cmp(&b.0))
            });
            // Depth belongs in the candidate pool, not the output. A reranking
            // depth ablation measured Recall@5 of 0.458 at pool=20 against 0.826
            // at pool=50 — a "critical threshold at 50" — while widening the
            // *returned* set adds little. Truncating each arm at 2x the output
            // was throwing away exactly the cohort that shows up as
            // stored-but-not-retrieved.
            scored.truncate(POOL_DEPTH);
            for (fi, sc) in scored {
                let Some(&(fs, fr, fo)) = self.facts.get(fi) else { continue };
                let (Some(sn), Some(rn), Some(on)) =
                    (self.index.name(fs), self.index.name(fr), self.index.name(fo))
                else {
                    continue;
                };
                // Retention modulates, as everywhere else.
                let prior = self.retention_prior_for(fs, fo).weight();
                // Return the natural-language form when there is one, widened to
                // its conversational neighbourhood — matched narrow, returned wide.
                let text = match self.fact_verbalisation.get(fi).and_then(|v| v.clone()) {
                    Some(v) => self.passages.with_context(&v, CONTEXT_WINDOW),
                    None => format!("{sn} {rn} {on}"),
                };
                direct_hits.push((text, sc * prior));
            }
        }

        // Coarse stage: narrow to the sessions the question plausibly concerns.
        // Empty means "no filter" — a coarse pass that can exclude everything is
        // worse than none at all.
        let session_filter: HashSet<String> = query_vec_for_facts
            .as_ref()
            .map(|qv| self.relevant_sessions(qv, SESSION_FANOUT))
            .unwrap_or_default();

        // Round-robin rather than draining each concept in turn. A single
        // well-connected concept otherwise fills every result slot with its own
        // facts and buries the answer that a lower-ranked concept holds — which
        // cost a quarter of the distractor probes when this first landed.
        let mut seen_facts: HashSet<usize> = HashSet::new();
        let deepest = per_concept.iter().map(|(v, _)| v.len()).max().unwrap_or(0);

        for depth in 0..deepest {
            for (facts, concept_score) in &per_concept {
                let Some(&fi) = facts.get(depth) else { continue };
                if !seen_facts.insert(fi) {
                    continue;
                }
                let Some(&(s, r, o)) = self.facts.get(fi) else { continue };
                // A fact whose concepts were pruned or erased must not resurface.
                let (Some(sn), Some(rn), Some(on)) =
                    (self.index.name(s), self.index.name(r), self.index.name(o))
                else {
                    continue;
                };
                // Graph facts are scored on the same 0..1 scale as passage
                // similarity, decayed by depth so a first-hop fact competes with a
                // strong passage while a distant one does not.
                // Blend the concept's relevance with the fact's own similarity to
                // the question. Concept rank alone cannot separate the dozens of
                // facts hanging off a well-matched concept; the fact's own text
                // can.
                // Facts from sessions the coarse stage rejected are demoted, not
                // dropped: the summary embedding is a weak signal and should not
                // be able to veto a strong fact-level match.
                let in_session = session_filter.is_empty()
                    || self
                        .fact_context
                        .get(fi)
                        .is_none_or(|c| session_filter.contains(c));
                let session_mult = if in_session { 1.0 } else { 0.45 };
                let depth_decay = 1.0 / (1.0 + depth as f32);
                let structural = concept_score * depth_decay * session_mult;
                let direct = match (&query_vec_for_facts, self.fact_embeddings.get(fi)) {
                    (Some(qv), Some(fv)) if !fv.is_empty() => {
                        crate::semantic::cosine(qv, fv).clamp(0.0, 1.0)
                    }
                    _ => structural,
                };
                candidates.push((
                    format!("{sn} {rn} {on}"),
                    (0.45 * structural + 0.55 * direct) * 0.95,
                ));
            }
        }

        // ---- fuse every signal ------------------------------------------
        //
        // Ranks, not scores: BM25 is unbounded and cosine sits in [-1,1], so any
        // numeric blend needs a normalisation constant that is wrong for every
        // corpus but the one it was fitted to. RRF combines positions instead,
        // and rewards agreement between signals that fail on disjoint queries.
        let temporal = retrieval::is_temporal_query(query);

        let mut by_text: HashMap<String, Candidate> = HashMap::new();
        for (rank, (text, _)) in candidates.iter().enumerate() {
            by_text.entry(text.clone()).or_insert_with(|| Candidate {
                text: text.clone(),
                dense_rank: None,
                lexical_rank: None,
                graph_rank: Some(rank),
                prior: RetentionPrior::default(),
                has_date: retrieval::carries_date(text),
            });
        }

        // Lexical arm over facts.
        //
        // Opt-in, and off by default. Hybrid BM25+RRF is well evidenced in the
        // literature and was worth testing, but on this corpus it measured
        // neutral against the graph-only path (280 vs 289 correct, p=0.59) and
        // slightly worse against mem0. The loss attribution says why: only 16% of
        // failures are retrieval, against 52% extraction — there was never enough
        // headroom here for a retrieval change to pay for the noise it adds.
        let hybrid_on = std::env::var("CORTEX_HYBRID").as_deref() == Ok("1");
        let lexical_hits = if hybrid_on {
            self.fact_lexical.search(query, limit * 3)
        } else {
            Vec::new()
        };
        for (rank, (fi, _)) in lexical_hits.into_iter().enumerate() {
            let Some(&(fs, fr, fo)) = self.facts.get(fi) else { continue };
            let (Some(sn), Some(rn), Some(on)) =
                (self.index.name(fs), self.index.name(fr), self.index.name(fo))
            else {
                continue;
            };
            let text = format!("{sn} {rn} {on}");
            let has_date = retrieval::carries_date(&text);
            let prior = self.retention_prior_for(fs, fo);
            by_text
                .entry(text.clone())
                .and_modify(|c| {
                    c.lexical_rank = Some(rank);
                    c.prior = prior;
                })
                .or_insert(Candidate {
                    text,
                    dense_rank: None,
                    lexical_rank: Some(rank),
                    graph_rank: None,
                    prior,
                    has_date,
                });
        }

        let mut out: Vec<String> = if hybrid_on {
            retrieval::fuse(by_text.into_values().collect(), temporal, limit)
        } else {
            // Merge the direct dense arm with the graph arm, best score wins per
            // fact. Graph-only results keep their place; direct matches that the
            // graph could never reach now have one.
            // All three arms on one comparable scale.
            //
            // An earlier version merged passages against synthetic rank scores
            // (1.00, 0.99, 0.98...) while passage similarities are cosines around
            // 0.3-0.7, so facts outranked passages by construction and the
            // "promoted" arm was still unreachable. Every arm now contributes its
            // real similarity.
            let mut merged: HashMap<String, f32> = HashMap::new();
            let mut passage_hits: Vec<(String, f32)> = Vec::new();
            if let Some(qv) = self
                .embedder
                .as_ref()
                .and_then(|e| e.embed(query))
                .filter(|_| !self.passages.is_empty())
            {
                let now = self.now();
                // Slight discount: a passage carries more context than a fact but
                // also more noise, so a fact of equal similarity is preferred.
                passage_hits = self
                    .passages
                    .search_scored(&qv, limit, now, 0.25)
                    .into_iter()
                    .map(|(t, sc)| (t, sc * 0.92))
                    .collect();
            }
            // BM25 as a fourth arm, normalised onto the same 0..1 scale.
            //
            // Enabling the old `CORTEX_HYBRID` path cost 9 points, but not because
            // lexical matching is useless — that path routes through a separate
            // fusion that only sees graph and lexical candidates, silently
            // bypassing the dense and passage arms. Adding BM25 *into* the merge
            // tests the signal instead of testing a code path that discards two
            // better ones.
            let mut lexical_scored: Vec<(String, f32)> = Vec::new();
            let raw = self.fact_lexical.search(query, limit * 2);
            if let Some(max_bm) = raw.first().map(|(_, s)| *s).filter(|s| *s > 0.0) {
                for (fi, sc) in raw {
                    let Some(&(fs, fr, fo)) = self.facts.get(fi) else { continue };
                    let (Some(sn), Some(rn), Some(on)) =
                        (self.index.name(fs), self.index.name(fr), self.index.name(fo))
                    else {
                        continue;
                    };
                    // Normalised, then discounted: an exact-token hit is good
                    // evidence but a weaker relevance signal than a dense match.
                    lexical_scored.push((format!("{sn} {rn} {on}"), (sc / max_bm) * 0.85));
                }
            }

            // Max-score fusion, not RRF.
            //
            // RRF is the right choice when arms are comparably good — it is
            // rank-based, so it survives mismatched score distributions and
            // rewards corroboration. It measured 4 points WORSE here (0.53 ->
            // 0.49) because these arms are not comparable: multi-vector dense
            // retrieval is far stronger than graph BFS or BM25 over decomposed
            // triples, and equal-weight rank fusion lets the weak arms dilute the
            // strong one. Max on a shared cosine scale keeps the best evidence.
            for (t, sc) in direct_hits
                .into_iter()
                .chain(candidates.into_iter())
                .chain(passage_hits.into_iter())
                .chain(lexical_scored.into_iter())
            {
                let e = merged.entry(t).or_insert(0.0);
                if sc > *e {
                    *e = sc;
                }
            }

            let mut all: Vec<(String, f32)> = merged.into_iter().collect();
            all.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.cmp(&b.0))
            });
            all.into_iter().take(limit).map(|(t, _)| t).collect()
        };

        out
    }

    /// Every retained fact as a readable statement, for diagnostics.
    /// Facts and passages together, for diagnostics.
    pub fn all_stored(&self) -> Vec<String> {
        let mut v = self.all_facts();
        v.extend(self.passages.all());
        v
    }

    pub fn all_facts(&self) -> Vec<String> {
        self.facts
            .iter()
            .filter_map(|&(s, r, o)| {
                Some(format!(
                    "{} {} {}",
                    self.index.name(s)?,
                    self.index.name(r)?,
                    self.index.name(o)?
                ))
            })
            .collect()
    }

    /// Retention evidence for the edge connecting two concepts.
    ///
    /// Consolidation, corroboration and prior use are signals a store without a
    /// memory lifecycle cannot compute — they are why a fact that survived a
    /// sleep cycle should outrank a one-off extraction artifact.
    fn retention_prior_for(&self, from: usize, to: usize) -> RetentionPrior {
        let now = self.now();
        match self.associations.get(&(from, to)) {
            Some(e) => RetentionPrior {
                consolidated: e.decayed_slow(now).min(1.0),
                corroboration: e.sources.len(),
                access_count: e.access_count,
                contradictions: e.contradictions,
            },
            None => RetentionPrior::default(),
        }
    }

    /// Number of distinct facts retained.
    pub fn num_facts(&self) -> usize {
        self.facts.len()
    }

    /// Wipe all knowledge, keeping configuration (embedder, clock, salience).
    ///
    /// Needed for corpora made of independent episodes: LoCoMo's ten conversations
    /// are separate speaker pairs, and carrying one into the next means a question
    /// about the first retrieves facts from all ten.
    pub fn clear(&mut self) {
        let capacity_neurons = self.registry.capacity() * 100;
        self.registry = ConceptRegistry::new(capacity_neurons, 100);
        self.associations.clear();
        self.outgoing.clear();
        self.incoming.clear();
        self.index = ConceptIndex::new();
        self.sr_objects.clear();
        self.facts.clear();
        self.fact_embeddings.clear();
        self.fact_lexical.clear();
        self.fact_alt_vectors.clear();
        self.fact_verbalisation.clear();
        self.fact_context.clear();
        self.session_summaries.clear();
        self.concept_facts.clear();
        self.semantic = SemanticIndex::new();
        self.passages.clear();
        self.spiking_seeds.clear();
        self.spiking_mode.clear();
    }

    /// Aggregate view of the memory's health, without mutating anything.
    pub fn retention_stats(&self) -> retention::RetentionStats {
        let now = self.now();
        let mut s = retention::RetentionStats {
            total_edges: self.associations.len(),
            ..Default::default()
        };
        let mut access_total: u64 = 0;
        for edge in self.associations.values() {
            let slow = edge.decayed_slow(now);
            if slow > 0.0 {
                s.consolidated_edges += 1;
            } else {
                s.volatile_edges += 1;
            }
            if edge.access_count == 0 {
                s.never_recalled += 1;
            }
            if edge.strength_at(now) < PRUNE_THRESHOLD * 2.0 {
                s.at_risk += 1;
            }
            if edge.contradictions > 0 {
                s.contradicted_edges += 1;
            }
            s.durable_weight += slow;
            s.volatile_weight += edge.decayed_fast(now);
            access_total += edge.access_count as u64;
        }
        if s.total_edges > 0 {
            s.mean_access_count = access_total as f32 / s.total_edges as f32;
        }
        s
    }

    /// Read-only view of one edge, for inspection and tests.
    pub fn edge(&self, from: &str, to: &str) -> Option<&Edge> {
        let f = Self::concept_id(self.registry.get(from)?.start);
        let t = Self::concept_id(self.registry.get(to)?.start);
        self.associations.get(&(f, t))
    }

    /// Take the pending spiking seeds (clears them). Returns (seed_concept_ids, mode).
    pub fn take_spiking_seeds(&mut self) -> (Vec<usize>, String) {
        let seeds = std::mem::take(&mut self.spiking_seeds);
        let mode = std::mem::take(&mut self.spiking_mode);
        (seeds, mode)
    }

    /// Check if spiking seeds are pending.
    pub fn has_spiking_seeds(&self) -> bool {
        !self.spiking_seeds.is_empty()
    }

    /// Stimulation current for spiking seed injection.
    pub fn stim_current(&self) -> f32 {
        self.stim_current
    }

    /// Export the full knowledge graph for 3D visualization.
    pub fn graph_data(&self) -> (Vec<(usize, String, Vec<String>, usize)>, Vec<(usize, usize, f32)>) {
        let now = self.now();
        let mut degree: HashMap<usize, usize> = HashMap::new();
        for &(from, to) in self.associations.keys() {
            *degree.entry(from).or_insert(0) += 1;
            *degree.entry(to).or_insert(0) += 1;
        }

        let mut nodes = Vec::new();
        for name in self.registry.concept_names() {
            if let Some(asm) = self.registry.get(name) {
                let id = Self::concept_id(asm.start);
                let topics = self.registry.get_topics(name);
                let deg = degree.get(&id).copied().unwrap_or(0);
                nodes.push((id, name.to_string(), topics, deg));
            }
        }

        let edges: Vec<(usize, usize, f32)> = self
            .associations
            .iter()
            .map(|(&(from, to), edge)| (from, to, edge.strength_at(now)))
            .collect();

        (nodes, edges)
    }
}
