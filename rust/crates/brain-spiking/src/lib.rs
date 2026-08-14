pub mod config;
pub mod concepts;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod knowledge;
pub mod neuromodulation;
pub mod passages;
pub mod network;
pub mod neuron;
pub mod plasticity;
pub mod region;
pub mod regions;
pub mod retention;
pub mod retrieval;
pub mod semantic;
pub mod sleep;
pub mod spike_decoder;
pub mod structural;
pub mod spike_encoder;
pub mod synapse;
pub mod synapse_mmap;

use network::{SpikingNetwork, NetworkStats};
pub use concepts::{Triple, extract_triples, extract_triples_with_topic};
pub use knowledge::KnowledgeEngine;
use spike_encoder::LatencyEncoder;
use spike_decoder::RateDecoder;

/// Result of associative recall — what the brain associates with a query.
pub struct AssociativeRecall {
    /// Per-region spike counts during propagation (which regions activated).
    pub region_activity: Vec<(String, usize)>,
    /// Decoded embedding from association cortex output neurons.
    pub output_embedding: Vec<f32>,
    /// Number of propagation steps.
    pub propagation_steps: usize,
    /// Concept labels from the neuron-to-concept map (actual associations).
    pub associated_labels: Vec<String>,
}

/// Latest brain state snapshot — updated by the background brain thread,
/// read by the dialogue route without blocking.
#[derive(Clone, Default)]
pub struct BrainSnapshot {
    /// Decoded association cortex embedding from last recall.
    pub last_association_embedding: Vec<f32>,
    /// Per-region spike counts from last recall.
    pub region_activity: Vec<(String, usize)>,
    /// Concept labels whose neurons fired during recall (the actual associations).
    pub associated_labels: Vec<String>,
    /// Whether the brain has run at least one recall.
    pub has_data: bool,
    /// Concepts activated by spiking propagation (emergent associations).
    pub spiking_associations: Vec<(String, usize)>,
    /// Concepts predicted via chain propagation (window 2 only).
    pub predicted_associations: Vec<(String, usize)>,
    /// Recall mode used: "focused", "broad", "default", or empty.
    pub recall_mode: String,
}

/// High-level facade for the spiking brain.
pub struct SpikingBrain {
    pub network: SpikingNetwork,
    pub visual_encoder: LatencyEncoder,
    pub audio_encoder: LatencyEncoder,
    pub decoder: RateDecoder,
    encoding_window: u16,
    /// Latest brain snapshot — updated after each associate() call.
    pub snapshot: BrainSnapshot,
    /// Knowledge engine: learns triples, recalls chains. Uses association cortex.
    pub knowledge: KnowledgeEngine,
    /// Pending query concept for chain recall (set by dialogue, consumed by tick).
    pending_recall: Option<String>,
    /// Pending query embedding to process (set by dialogue, consumed by background tick).
    pending_query: Option<Vec<f32>>,
    /// Queue of embeddings to learn (5 STDP repetitions each, processed by tick thread).
    learn_queue: Vec<Vec<f32>>,
    /// Queue of knowledge triples — uses crossbeam for lock-free enqueue.
    triple_sender: crossbeam::channel::Sender<Triple>,
    triple_receiver: crossbeam::channel::Receiver<Triple>,
}

impl SpikingBrain {
    /// Create a spiking brain with all 10 regions.
    /// `scale`: neuron count multiplier (0.01 = tiny test, 1.0 = full ~2M neurons).
    /// `data_dir`: optional directory for knowledge persistence (triples.log).
    pub fn new(scale: f32, data_dir: Option<std::path::PathBuf>) -> Self {
        let net = regions::full_brain::build_full_brain(scale, 0.05, 0.1);
        let vis_n = net.region(regions::full_brain::VISUAL).num_neurons();
        let aud_n = net.region(regions::full_brain::AUDITORY).num_neurons();
        let total_n: usize = (0..net.num_regions()).map(|i| net.region(i).num_neurons()).sum();
        // Encoder dims match input sources, not region sizes:
        // Visual/text input: DINOv2 = 384-dim, MiniLM = 384-dim
        // Audio input: Whisper = 512-dim
        // Decoder reads from first 384 neurons of association cortex (matches input dim)
        // Knowledge engine uses the association cortex for concept cell assemblies.
        // 100 neurons per concept, capacity = assoc_neurons / 100 concepts.
        let assoc_region = if net.num_regions() >= 10 { regions::full_brain::ASSOCIATION } else { 0 };
        let assoc_neurons = net.region(assoc_region).num_neurons();
        let mut knowledge = KnowledgeEngine::new(assoc_region, assoc_neurons, 100);
        let loaded_triples = if let Some(ref dir) = data_dir {
            knowledge.set_data_dir(dir);
            let triples = knowledge.load_from_file(&dir.join("triples.log"));
            // The log rebuilds which edges exist; the snapshot restores what they
            // had become — how consolidated, how used, how recently touched.
            let restored = knowledge.load_edge_state();
            if restored == 0 && !triples.is_empty() {
                // No snapshot: this corpus predates the retention lifecycle. Without
                // this it would be aged by its full archival age and pruned entire.
                knowledge.grandfather_replayed_knowledge();
            }
            if !triples.is_empty() {
                tracing::info!("Spiking brain loaded {} persisted triples ({} associations, {} concepts)",
                    triples.len(), knowledge.num_associations(), knowledge.num_concepts());
            }
            triples
        } else {
            Vec::new()
        };

        let (triple_sender, triple_receiver) = crossbeam::channel::unbounded();

        let mut brain = Self {
            network: net,
            visual_encoder: LatencyEncoder::new(384, 20),
            audio_encoder: LatencyEncoder::new(512, 20),
            decoder: RateDecoder::new(384, 50),
            encoding_window: 20,
            snapshot: BrainSnapshot::default(),
            knowledge,
            pending_recall: None,
            pending_query: None,
            learn_queue: Vec::new(),
            triple_sender,
            triple_receiver,
        };

        let mut total_imprinted = 0usize;
        for (triple, _seq) in &loaded_triples {
            total_imprinted += brain.imprint_synapses(triple);
        }
        if total_imprinted > 0 {
            tracing::info!("Imprinted {} synapses from {} loaded triples", total_imprinted, loaded_triples.len());
        }

        // STDP chain imprint loaded triples
        if !loaded_triples.is_empty() {
            let as_tuples: Vec<(Triple, String, i32)> = loaded_triples.iter()
                .map(|(t, seq)| (t.clone(), String::new(), *seq))
                .collect();
            let chain_links = brain.imprint_chain_stdp(&as_tuples);
            if chain_links > 0 {
                tracing::info!("STDP chain imprinted {} links from persisted triples", chain_links);
            }
        }

        brain
    }

    /// Create with just the association cortex (backward compat).
    pub fn new_association_only(n_assoc: usize, data_dir: Option<std::path::PathBuf>) -> Self {
        let net = regions::association::build_association_cortex(n_assoc, 0.05);
        let half = n_assoc / 2;
        let mut knowledge = KnowledgeEngine::new(0, n_assoc, 100);
        let loaded_triples = if let Some(ref dir) = data_dir {
            knowledge.set_data_dir(dir);
            let triples = knowledge.load_from_file(&dir.join("triples.log"));
            // The log rebuilds which edges exist; the snapshot restores what they
            // had become — how consolidated, how used, how recently touched.
            let restored = knowledge.load_edge_state();
            if restored == 0 && !triples.is_empty() {
                // No snapshot: this corpus predates the retention lifecycle. Without
                // this it would be aged by its full archival age and pruned entire.
                knowledge.grandfather_replayed_knowledge();
            }
            if !triples.is_empty() {
                tracing::info!("Spiking brain loaded {} persisted triples ({} associations, {} concepts)",
                    triples.len(), knowledge.num_associations(), knowledge.num_concepts());
            }
            triples
        } else {
            Vec::new()
        };
        let (triple_sender, triple_receiver) = crossbeam::channel::unbounded();
        let mut brain = Self {
            network: net,
            visual_encoder: LatencyEncoder::new(half.min(512), 20),
            audio_encoder: LatencyEncoder::new(half.min(512), 20),
            decoder: RateDecoder::new(n_assoc, 50),
            encoding_window: 20,
            snapshot: BrainSnapshot::default(),
            knowledge,
            pending_recall: None,
            pending_query: None,
            learn_queue: Vec::new(),
            triple_sender,
            triple_receiver,
        };

        let mut total_imprinted = 0usize;
        for (triple, _seq) in &loaded_triples {
            total_imprinted += brain.imprint_synapses(triple);
        }
        if total_imprinted > 0 {
            tracing::info!("Imprinted {} synapses from {} loaded triples", total_imprinted, loaded_triples.len());
        }

        // STDP chain imprint loaded triples
        if !loaded_triples.is_empty() {
            let as_tuples: Vec<(Triple, String, i32)> = loaded_triples.iter()
                .map(|(t, seq)| (t.clone(), String::new(), *seq))
                .collect();
            let chain_links = brain.imprint_chain_stdp(&as_tuples);
            if chain_links > 0 {
                tracing::info!("STDP chain imprinted {} links from persisted triples", chain_links);
            }
        }

        brain
    }

    pub fn process_visual(&mut self, embedding: &[f32]) {
        let region_id = if self.network.num_regions() >= 10 {
            regions::full_brain::VISUAL
        } else {
            0
        };
        let spike_times = self.visual_encoder.encode(embedding);
        for step in 0..self.encoding_window {
            for (i, &t) in spike_times.iter().enumerate() {
                if t == step { self.network.inject_current(region_id, i, 3.0); }
            }
            self.network.step();
        }
    }

    pub fn process_audio(&mut self, embedding: &[f32]) {
        let region_id = if self.network.num_regions() >= 10 {
            regions::full_brain::AUDITORY
        } else {
            0
        };
        let offset = if self.network.num_regions() < 10 {
            self.network.region(0).num_neurons() / 2
        } else {
            0
        };
        let spike_times = self.audio_encoder.encode(embedding);
        for step in 0..self.encoding_window {
            for (i, &t) in spike_times.iter().enumerate() {
                if t == step { self.network.inject_current(region_id, offset + i, 3.0); }
            }
            self.network.step();
        }
    }

    pub fn reward(&mut self, magnitude: f32) { self.network.modulators.reward(magnitude); }
    pub fn novelty(&mut self, magnitude: f32) { self.network.modulators.novelty(magnitude); }

    /// Enqueue a concept for learning (old embedding-based, kept for compatibility).
    pub fn enqueue_learn(&mut self, embedding: Vec<f32>) {
        self.learn_queue.push(embedding);
    }

    /// Learn a knowledge triple synchronously (use enqueue_triple for async).
    pub fn learn_triple(&mut self, triple: &Triple) {
        self.knowledge.learn_triple(&mut self.network, triple);
    }

    /// Enqueue a triple for background learning. Uses a lock-free channel —
    /// can be called from any thread WITHOUT acquiring the brain mutex.
    pub fn enqueue_triple(&self, triple: Triple) {
        let _ = self.triple_sender.send(triple);
    }

    /// Get a clone of the sender for external use (doesn't need brain lock).
    pub fn triple_sender(&self) -> crossbeam::channel::Sender<Triple> {
        self.triple_sender.clone()
    }

    /// Enqueue a concept name for chain recall (non-blocking).
    pub fn enqueue_recall(&mut self, concept: String) {
        self.pending_recall = Some(concept);
    }

    /// Recall knowledge chain and format as text.
    pub fn recall_knowledge(&mut self, query: &str) -> (Vec<(String, usize)>, String) {
        let chain = self.knowledge.recall_chain_bidirectional(&mut self.network, query, 10);
        let knowledge = KnowledgeEngine::chain_to_knowledge(query, &chain);
        (chain, knowledge)
    }

    /// Check pending work.
    pub fn has_pending_recall(&self) -> bool {
        self.pending_recall.is_some()
    }

    /// Process one learning item: run it through 5 STDP repetitions.
    /// Called by the tick thread, not the request thread.
    fn learn_one(&mut self, embedding: &[f32]) {
        for _ in 0..5 {
            self.associate(embedding);
        }
    }

    /// Enqueue a query for associative recall. Non-blocking — the background tick
    /// will process it and update the snapshot.
    pub fn enqueue_query(&mut self, embedding: Vec<f32>) {
        self.pending_query = Some(embedding);
    }

    /// Check if there's a pending query to process.
    pub fn has_pending_query(&self) -> bool {
        self.pending_query.is_some()
    }

    /// Get the latest brain snapshot (non-blocking read).
    pub fn get_snapshot(&self) -> &BrainSnapshot {
        &self.snapshot
    }

    /// Background tick — called periodically from a background thread.
    /// Processes pending queries and updates the snapshot.
    pub fn tick(&mut self) {
        // Process one triple from channel (if any) — sequential STDP learning
        let pending_triples = self.triple_receiver.len();
        if pending_triples > 0 {
            tracing::info!("Triple queue has {} pending triples", pending_triples);
        }
        if let Ok(triple) = self.triple_receiver.try_recv() {
            tracing::info!("Learning triple: ({}, {}, {})", triple.subject, triple.relation, triple.object);
            self.knowledge.learn_triple(&mut self.network, &triple);
            return;
        }
        // Process one embedding learning item (if any)
        if let Some(emb) = self.learn_queue.pop() {
            self.learn_one(&emb);
            return;
        }
        // Process chain recall (knowledge-based)
        if let Some(concept) = self.pending_recall.take() {
            let chain = self.knowledge.recall_chain(&mut self.network, &concept, 6);
            let knowledge_text = KnowledgeEngine::chain_to_knowledge(&concept, &chain);
            let labels: Vec<String> = std::iter::once(concept.clone())
                .chain(chain.iter().map(|(name, _)| name.clone()))
                .collect();
            self.snapshot = BrainSnapshot {
                last_association_embedding: Vec::new(), // not used for chain recall
                region_activity: Vec::new(),
                associated_labels: labels,
                has_data: true,
                spiking_associations: Vec::new(),
                predicted_associations: Vec::new(),
                recall_mode: String::new(),
            };
            // Store the formatted knowledge in associated_labels[0] as a special entry
            if !knowledge_text.is_empty() {
                self.snapshot.associated_labels.insert(0, format!("KNOWLEDGE: {knowledge_text}"));
            }
            return;
        }
        // Process pending embedding query (old path)
        if let Some(emb) = self.pending_query.take() {
            let recall = self.associate(&emb);
            self.snapshot = BrainSnapshot {
                last_association_embedding: recall.output_embedding,
                region_activity: recall.region_activity,
                associated_labels: recall.associated_labels,
                has_data: true,
                spiking_associations: Vec::new(),
                predicted_associations: Vec::new(),
                recall_mode: String::new(),
            };
        }
    }

    /// Check if there's pending work.
    pub fn has_pending_work(&self) -> bool {
        self.pending_query.is_some() || !self.learn_queue.is_empty() || self.pending_recall.is_some() || !self.triple_receiver.is_empty()
    }

    /// Associative recall: encode a query, let activity propagate through
    /// learned connections, read out what the brain associates.
    /// Returns per-region spike counts (which regions activated) and
    /// the association cortex output as a decoded embedding.
    pub fn associate(&mut self, embedding: &[f32]) -> AssociativeRecall {
        let is_full = self.network.num_regions() >= 10;
        let vis_region = if is_full { regions::full_brain::VISUAL } else { 0 };
        let assoc_region = if is_full { regions::full_brain::ASSOCIATION } else { 0 };
        let pfc_region = if is_full { regions::full_brain::PREFRONTAL } else { 0 };
        let hippo_region = if is_full { regions::full_brain::HIPPOCAMPUS } else { 0 };

        // Reset neuron state — each recall starts clean.
        // Synaptic weights (learned via STDP) are preserved; only membrane voltages reset.
        for r in 0..self.network.num_regions() {
            self.network.region_mut(r).neurons_mut().reset();
        }

        // Only step the 4 regions in the association pathway — saves 60% CPU
        let active_regions = if is_full {
            vec![vis_region, assoc_region, pfc_region, hippo_region]
        } else {
            vec![0]
        };

        // Phase 1: Encode the query into visual cortex
        let spike_times = self.visual_encoder.encode(embedding);
        for step in 0..self.encoding_window {
            for (i, &t) in spike_times.iter().enumerate() {
                if t == step {
                    self.network.inject_current(vis_region, i, 3.0);
                }
            }
            self.network.step_selective(&active_regions);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        // Phase 2: Free propagation — NO new input, let learned connections activate.
        // Read from DOWNSTREAM regions (PFC, hippocampus) — not the input regions.
        // Whatever fires in PFC/hippocampus is pure association, not echo.
        // Early stopping: stop when no new spikes (activity settled).
        let max_propagation_steps = 30;
        let num_regions = self.network.num_regions();
        let mut per_region_total = vec![0usize; num_regions];

        // Decoders for downstream regions (384-dim each, reading first 384 neurons)
        let mut pfc_decoder = RateDecoder::new(384, max_propagation_steps);
        let mut hippo_decoder = RateDecoder::new(384, max_propagation_steps);
        self.decoder.reset();

        let mut actual_steps = 0;
        let mut consecutive_silent = 0;

        for _ in 0..max_propagation_steps {
            self.network.step_selective(&active_regions);
            actual_steps += 1;
            std::thread::sleep(std::time::Duration::from_millis(10));

            let mut step_spikes = 0;
            // Read PFC output — hash neuron index to decoder slot.
            // PFC has 200K neurons but decoder has 384 dims. neuron_idx % 384
            // maps ANY neuron to a decoder slot (projection readout).
            for &idx in self.network.region(pfc_region).last_spikes() {
                pfc_decoder.record_spike(idx % 384, 0);
                step_spikes += 1;
            }
            // Same for hippocampus
            for &idx in self.network.region(hippo_region).last_spikes() {
                hippo_decoder.record_spike(idx % 384, 0);
                step_spikes += 1;
            }
            // Count active regions only
            for &r in &active_regions {
                let n = self.network.region(r).last_spikes().len();
                per_region_total[r] += n;
                step_spikes += n;
            }

            // Early stopping: if no spikes for 3 consecutive steps, activity has settled
            if step_spikes == 0 {
                consecutive_silent += 1;
                if consecutive_silent >= 3 { break; }
            } else {
                consecutive_silent = 0;
            }
        }

        let region_spike_counts: Vec<(String, usize)> = (0..num_regions)
            .map(|r| (self.network.region(r).name().to_string(), per_region_total[r]))
            .collect();

        // Combine PFC + hippocampus decodings
        let pfc_emb = pfc_decoder.decode();
        let hippo_emb = hippo_decoder.decode();
        let output_embedding: Vec<f32> = pfc_emb.iter().zip(hippo_emb.iter())
            .map(|(p, h)| (p + h) / 2.0)
            .collect();

        // The output embedding IS the brain's recall — no stored text lookup.
        // associated_labels is empty here; the route will match output_embedding
        // against the text encoder's label database to translate spikes → words.
        let associated_labels = Vec::new();

        AssociativeRecall {
            region_activity: region_spike_counts,
            output_embedding,
            propagation_steps: actual_steps,
            associated_labels,
        }
    }

    /// Fire seed concepts into the spiking network and collect activated concepts.
    /// Returns (direct_associations, predicted_associations, mode_used). Resets neurons after propagation.
    pub fn run_spiking_recall(&mut self) -> Option<(Vec<(String, usize)>, Vec<(String, usize)>, String)> {
        let (seeds, mode) = self.knowledge.take_spiking_seeds();
        tracing::info!("Spiking recall: {} seeds, mode={}", seeds.len(), mode);
        if seeds.is_empty() {
            return None;
        }

        let assoc_region = self.knowledge.concept_region;

        // Save and set neuromodulators based on mode
        let saved_mods = self.network.modulators.clone();
        match mode.as_str() {
            "focused" => {
                self.network.modulators.acetylcholine = 2.0;
                self.network.modulators.norepinephrine = 0.8;
            }
            "broad" => {
                self.network.modulators.norepinephrine = 2.0;
                self.network.modulators.acetylcholine = 0.8;
            }
            _ => {}
        }

        // Inject current into seed concept assemblies
        let stim = self.knowledge.stim_current();
        for &seed_id in &seeds {
            let asm_start = seed_id * 100; // concept_id * assembly_size
            let region_neurons = self.network.region(assoc_region).num_neurons();
            for neuron in asm_start..(asm_start + 100).min(region_neurons) {
                self.network.inject_current(assoc_region, neuron, stim);
            }
        }

        // Window 1 (steps 1-10): Direct associations
        // Using step_with_clamp(1.5) — multiplicative synaptic scaling at higher target
        // preserves relative weight ratios while letting imprinted connections
        // (0.8-1.0) drive target assemblies above activation threshold.
        let mut fired_window1: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for _step in 0..10 {
            let spikes = self.network.region_mut(assoc_region).step_with_clamp(1.5);
            for &neuron_idx in spikes {
                *fired_window1.entry(neuron_idx).or_insert(0) += 1;
            }
        }

        // Window 2 (steps 11-30): Chain predictions (traveled through forward temporal links)
        let mut fired_window2: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for _step in 0..20 {
            let spikes = self.network.region_mut(assoc_region).step_with_clamp(1.5);
            for &neuron_idx in spikes {
                *fired_window2.entry(neuron_idx).or_insert(0) += 1;
            }
        }

        // Combine for total activation
        let mut fired_in_assoc: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for (k, v) in &fired_window1 { *fired_in_assoc.entry(*k).or_insert(0) += v; }
        for (k, v) in &fired_window2 { *fired_in_assoc.entry(*k).or_insert(0) += v; }

        // Scan concept assemblies for activation
        let mut activated: Vec<(String, usize)> = Vec::new();
        let seed_set: std::collections::HashSet<usize> = seeds.iter().copied().collect();

        for name in self.knowledge.registry.concept_names() {
            if let Some(asm) = self.knowledge.registry.get(name) {
                let concept_id = asm.start / 100;
                if seed_set.contains(&concept_id) { continue; }

                let fire_count: usize = (asm.start..asm.start + asm.size)
                    .filter(|n| fired_in_assoc.contains_key(n))
                    .count();

                // Threshold: 5% of assembly must fire (at least 5 neurons out of 100)
                if fire_count >= (asm.size / 20).max(3) {
                    let strength = (fire_count as f32 / asm.size as f32 * 100.0) as usize;
                    activated.push((name.to_string(), strength));
                }
            }
        }

        // Filter noise concepts (relation verbs, short generic terms)
        let noise_concepts = ["is", "are", "was", "were", "relates-to", "has", "have",
            "uses", "use", "called", "known", "means", "works",
            "compresses", "reduces", "enables", "provides", "creates",
            "converts", "stores", "processes", "improves", "requires",
            "replaces", "achieves", "represents", "contains", "produces",
            "maintains", "generates", "supports", "implements", "optimizes",
            "transforms", "currently talking", "numbers relate", "these numbers",
            "employs", "includes", "affects", "relate to"];
        activated.retain(|(name, _)| {
            let lower = name.to_lowercase();
            !noise_concepts.contains(&lower.as_str()) && lower.len() > 3
        });

        // Classify concepts into direct (window 1) vs predicted (window 2 only)
        let mut direct: Vec<(String, usize)> = Vec::new();
        let mut predicted: Vec<(String, usize)> = Vec::new();

        for (name, strength) in &activated {
            let asm = self.knowledge.registry.get(name);
            let in_window1 = if let Some(asm) = asm {
                (asm.start..asm.start + asm.size).any(|n| fired_window1.contains_key(&n))
            } else {
                false
            };

            if in_window1 {
                direct.push((name.clone(), *strength));
            } else {
                predicted.push((name.clone(), *strength));
            }
        }

        direct.sort_by(|a, b| b.1.cmp(&a.1));
        predicted.sort_by(|a, b| b.1.cmp(&a.1));
        direct.truncate(8);
        predicted.truncate(5);

        // Reset neurons to avoid interference with future ticks
        for i in 0..self.network.num_regions() {
            self.network.region_mut(i).neurons_mut().reset();
        }

        // Restore neuromodulators
        self.network.modulators = saved_mods;

        tracing::info!("Spiking recall ({} mode): {} seeds fired, {} direct + {} predicted concepts",
            mode, seeds.len(), direct.len(), predicted.len());

        Some((direct, predicted, mode))
    }

    /// Strengthen CSR synaptic weights between two concept assemblies.
    /// Returns the count of synapses that were strengthened.
    pub fn strengthen_assembly_synapses(
        &mut self,
        region_id: usize,
        src_start: usize,
        src_size: usize,
        tgt_start: usize,
        tgt_size: usize,
        delta: f32,
    ) -> usize {
        // Auto-finalize the region if it hasn't been yet (builder → CSR).
        {
            let region = self.network.region_mut(region_id);
            if region.synapses_mut().is_none() {
                region.finalize();
            }
        }
        let synapses = match self.network.region_mut(region_id).synapses_mut() {
            Some(s) => s,
            None => return 0,
        };
        let row_len = synapses.row_ptr.len();
        let mut count = 0usize;
        for neuron in src_start..src_start + src_size {
            if neuron >= row_len.saturating_sub(1) {
                continue;
            }
            let row_start = synapses.row_ptr[neuron] as usize;
            let row_end = synapses.row_ptr[neuron + 1] as usize;
            for syn_i in row_start..row_end {
                let tgt = synapses.col_idx[syn_i] as usize;
                if tgt >= tgt_start && tgt < tgt_start + tgt_size {
                    let w = synapse::weight_from_i16(synapses.weights[syn_i]);
                    synapses.weights[syn_i] = synapse::weight_to_i16((w + delta).min(1.0));
                    count += 1;
                }
            }
        }
        count
    }

    /// Imprint a knowledge triple into the CSR synaptic weights.
    /// Strengthens S→R (delta 0.8), R→O (delta 0.8), S→O (delta 0.4).
    /// Returns total number of synapses strengthened.
    pub fn imprint_synapses(&mut self, triple: &Triple) -> usize {
        let region_id = self.knowledge.concept_region;

        let s_asm = self.knowledge.registry.get(&triple.subject).cloned();
        let r_asm = self.knowledge.registry.get(&triple.relation).cloned();
        let o_asm = self.knowledge.registry.get(&triple.object).cloned();

        let (s_asm, r_asm, o_asm) = match (s_asm, r_asm, o_asm) {
            (Some(s), Some(r), Some(o)) => (s, r, o),
            _ => return 0,
        };

        let mut total = 0usize;

        // S → R
        total += self.strengthen_assembly_synapses(
            region_id,
            s_asm.start, s_asm.size,
            r_asm.start, r_asm.size,
            0.8,
        );
        // R → O
        total += self.strengthen_assembly_synapses(
            region_id,
            r_asm.start, r_asm.size,
            o_asm.start, o_asm.size,
            0.8,
        );
        // S → O
        total += self.strengthen_assembly_synapses(
            region_id,
            s_asm.start, s_asm.size,
            o_asm.start, o_asm.size,
            0.4,
        );

        tracing::info!(
            "Imprinted {} synapses for triple ({}, {}, {})",
            total, triple.subject, triple.relation, triple.object
        );
        total
    }

    /// STDP-timed chain imprinting: for consecutive triples (by seq_index),
    /// fire the object assembly of triple N, wait 5 steps, fire the subject
    /// assembly of triple N+1. STDP strengthens forward connections naturally.
    /// Returns number of chain links created.
    pub fn imprint_chain_stdp(&mut self, triples: &[(Triple, String, i32)]) -> usize {
        let mut ordered: Vec<&(Triple, String, i32)> = triples.iter()
            .filter(|(_, _, seq)| *seq >= 0)
            .collect();
        ordered.sort_by_key(|(_, _, seq)| *seq);

        if ordered.len() < 2 {
            return 0;
        }

        let assoc_region = self.knowledge.concept_region;
        let stim = self.knowledge.stim_current();
        let mut chain_count = 0;

        // Enable learning on association cortex for STDP
        self.network.region_mut(assoc_region).learning_enabled = true;

        for i in 0..ordered.len() - 1 {
            let (triple_n, _, seq_n) = ordered[i];
            let (triple_n1, _, seq_n1) = ordered[i + 1];

            // Only chain consecutive seq indices
            if *seq_n1 != *seq_n + 1 {
                continue;
            }

            // Get assemblies: object of triple N → subject of triple N+1
            let obj_asm = self.knowledge.registry.get(&triple_n.object).cloned();
            let subj_asm = self.knowledge.registry.get(&triple_n1.subject).cloned();

            let (obj_asm, subj_asm) = match (obj_asm, subj_asm) {
                (Some(o), Some(s)) => (o, s),
                _ => continue,
            };

            let region_neurons = self.network.region(assoc_region).num_neurons();

            // Phase 1: Fire object assembly of triple N (pre-synaptic)
            for neuron in obj_asm.start..(obj_asm.start + obj_asm.size).min(region_neurons) {
                self.network.inject_current(assoc_region, neuron, stim);
            }
            // Run 5 steps — pre-synaptic neurons fire
            for _ in 0..5 {
                self.network.region_mut(assoc_region).step_with_clamp(1.5);
            }

            // Phase 2: Fire subject assembly of triple N+1 (post-synaptic)
            for neuron in subj_asm.start..(subj_asm.start + subj_asm.size).min(region_neurons) {
                self.network.inject_current(assoc_region, neuron, stim);
            }
            // Run 5 more steps — STDP fires on pre-before-post timing
            for _ in 0..5 {
                self.network.region_mut(assoc_region).step_with_clamp(1.5);
            }

            chain_count += 1;
        }

        // Disable learning and reset neurons (keep weight changes)
        self.network.region_mut(assoc_region).learning_enabled = false;
        self.network.region_mut(assoc_region).neurons_mut().reset();

        if chain_count > 0 {
            tracing::info!("STDP chain imprinted {} temporal links", chain_count);
        }

        chain_count
    }

    pub fn stats(&self) -> NetworkStats { self.network.stats() }

    /// Save all region synapses to disk for persistence across restarts.
    pub fn save(&self, base_dir: &std::path::Path) -> std::io::Result<()> {
        let dir = base_dir.join("spiking_brain");
        std::fs::create_dir_all(&dir)?;
        for i in 0..self.network.num_regions() {
            let region = self.network.region(i);
            if let Some(synapses) = region.synapses() {
                let region_dir = dir.join(region.name());
                synapses.save_to_dir(&region_dir)?;
                tracing::info!("Saved {} synapses for region '{}'", synapses.num_synapses(), region.name());
            }
        }
        Ok(())
    }

    /// Try to load previously saved synaptic weights into existing regions.
    /// Only loads weights/weight_refs/eligibilities/structural_scores — connectivity (col_idx, row_ptr, delays) stays as initialized.
    /// Returns number of regions successfully loaded.
    pub fn load(&mut self, base_dir: &std::path::Path) -> usize {
        let dir = base_dir.join("spiking_brain");
        if !dir.exists() { return 0; }
        let mut loaded = 0;
        for i in 0..self.network.num_regions() {
            let region_name = self.network.region(i).name().to_string();
            let region_dir = dir.join(&region_name);
            let weights_path = region_dir.join("weights.bin");
            if !weights_path.exists() { continue; }

            // Read saved weights and apply to current synapses
            if let Some(synapses) = self.network.region_mut(i).synapses_mut() {
                match load_weights_into_csr(synapses, &region_dir) {
                    Ok(()) => {
                        tracing::info!("Loaded saved weights for region '{}' ({} synapses)", region_name, synapses.num_synapses());
                        loaded += 1;
                    }
                    Err(e) => {
                        tracing::warn!("Failed to load weights for region '{}': {}", region_name, e);
                    }
                }
            }
        }
        loaded
    }
}

/// Load saved weight arrays into an existing CSR.
/// Only loads learnable fields (weights, weight_refs, eligibilities, structural_scores).
/// Connectivity (row_ptr, col_idx, delays) is NOT loaded — it's regenerated each startup.
/// If the saved synapse count doesn't match current, skip (topology changed).
fn load_weights_into_csr(csr: &mut synapse::SynapseCSR, dir: &std::path::Path) -> std::io::Result<()> {
    let saved_n = {
        let meta = std::fs::read(dir.join("meta.bin"))?;
        if meta.len() < 16 { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "meta too short")); }
        u64::from_le_bytes(meta[8..16].try_into().unwrap()) as usize
    };

    if saved_n != csr.num_synapses() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("synapse count mismatch: saved={saved_n}, current={}", csr.num_synapses()),
        ));
    }

    // Load weights (i16 = 2 bytes each)
    let weight_bytes = std::fs::read(dir.join("weights.bin"))?;
    if weight_bytes.len() == saved_n * 2 {
        for i in 0..saved_n {
            csr.weights[i] = i16::from_le_bytes(weight_bytes[i*2..i*2+2].try_into().unwrap());
        }
    }

    // Load weight_refs
    let ref_path = dir.join("weight_refs.bin");
    if ref_path.exists() {
        let ref_bytes = std::fs::read(&ref_path)?;
        if ref_bytes.len() == saved_n * 2 {
            for i in 0..saved_n {
                csr.weight_refs[i] = i16::from_le_bytes(ref_bytes[i*2..i*2+2].try_into().unwrap());
            }
        }
    }

    // Load eligibilities
    let elig_path = dir.join("eligibilities.bin");
    if elig_path.exists() {
        let elig_bytes = std::fs::read(&elig_path)?;
        if elig_bytes.len() == saved_n * 2 {
            for i in 0..saved_n {
                csr.eligibilities[i] = i16::from_le_bytes(elig_bytes[i*2..i*2+2].try_into().unwrap());
            }
        }
    }

    // Load structural scores
    let struct_path = dir.join("structural_scores.bin");
    if struct_path.exists() {
        let struct_bytes = std::fs::read(&struct_path)?;
        if struct_bytes.len() == saved_n {
            csr.structural_scores.copy_from_slice(&struct_bytes);
        }
    }

    Ok(())
}
