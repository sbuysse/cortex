//! Bridge to memory systems that live outside this process.
//!
//! Mem0, Zep, Cognee and Letta are Python libraries or hosted services. Scoring
//! them means driving the real implementation, because a Rust reimplementation of
//! someone else's semantics would produce numbers attributable to my guess at
//! their design rather than to their design — which is worse than no number.
//!
//! The protocol is line-delimited JSON over stdin/stdout: one request object per
//! line, one response object per line, in order. Any worker in any language that
//! honours it can be scored, and `mock_worker.py` in this crate's `workers/`
//! directory is a reference implementation used to test the bridge itself.
//!
//! # Protocol
//!
//! ```text
//! -> {"op":"learn","subject":"paris","relation":"is","object":"capital","topic":"geo","salience":0.8}
//! <- {"ok":true}
//! -> {"op":"recall","query":"paris","limit":5}
//! <- {"ok":true,"results":["capital"]}
//! -> {"op":"advance_time","secs":86400}
//! <- {"ok":true}
//! -> {"op":"maintain"}      <- {"ok":true}
//! -> {"op":"size"}          <- {"ok":true,"size":12}
//! -> {"op":"retains","subject":"paris","object":"capital"}
//! <- {"ok":true,"retains":true}
//! -> {"op":"forget","concept":"paris"}
//! <- {"ok":true,"claims_clean":true,"items_removed":3}
//! -> {"op":"residue","concept":"paris"}
//! <- {"ok":true,"residue":false}
//! -> {"op":"shutdown"}      <- {"ok":true}
//! ```

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::{ErasureOutcome, Fact, MemorySystem};

/// A memory system driven as a child process over line-delimited JSON.
pub struct ExternalAdapter {
    label: String,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    /// Set once the worker has failed, so the run degrades to a reported error
    /// rather than a panic or, worse, silently plausible numbers.
    failed: Option<String>,
}

impl ExternalAdapter {
    /// Spawn `program` with `args` and speak the benchmark protocol to it.
    pub fn spawn(label: &str, program: &str, args: &[&str]) -> std::io::Result<Self> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            // Worker diagnostics go to the terminal rather than into the protocol
            // stream, where they would be parsed as malformed responses.
            .stderr(Stdio::inherit())
            .spawn()?;

        let stdin = child.stdin.take().expect("stdin piped");
        let stdout = BufReader::new(child.stdout.take().expect("stdout piped"));

        Ok(Self {
            label: label.to_string(),
            child,
            stdin,
            stdout,
            failed: None,
        })
    }

    /// Whether the worker has died or broken protocol.
    pub fn failure(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    fn call(&mut self, request: serde_json::Value) -> serde_json::Value {
        if self.failed.is_some() {
            return serde_json::json!({"ok": false});
        }

        let mut line = request.to_string();
        line.push('\n');
        if let Err(e) = self.stdin.write_all(line.as_bytes()).and_then(|_| self.stdin.flush()) {
            self.failed = Some(format!("write failed: {e}"));
            return serde_json::json!({"ok": false});
        }

        let mut response = String::new();
        match self.stdout.read_line(&mut response) {
            Ok(0) => {
                self.failed = Some("worker closed its output stream".to_string());
                serde_json::json!({"ok": false})
            }
            Ok(_) => match serde_json::from_str::<serde_json::Value>(response.trim()) {
                Ok(v) => v,
                Err(e) => {
                    self.failed = Some(format!("malformed response {response:?}: {e}"));
                    serde_json::json!({"ok": false})
                }
            },
            Err(e) => {
                self.failed = Some(format!("read failed: {e}"));
                serde_json::json!({"ok": false})
            }
        }
    }
}

impl Drop for ExternalAdapter {
    fn drop(&mut self) {
        let _ = self.call(serde_json::json!({"op": "shutdown"}));
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl MemorySystem for ExternalAdapter {
    fn name(&self) -> &str {
        &self.label
    }

    fn learn(&mut self, fact: &Fact) {
        self.call(serde_json::json!({
            "op": "learn",
            "subject": fact.subject,
            "relation": fact.relation,
            "object": fact.object,
            "topic": fact.topic,
            "salience": fact.salience,
        }));
    }

    fn supports_text(&self) -> bool {
        true
    }

    fn learn_text(&mut self, text: &str, topic: &str) -> usize {
        self.call(serde_json::json!({"op": "learn_text", "text": text, "topic": topic}))
            .get("stored")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize
    }

    fn dump(&mut self) -> Vec<String> {
        self.call(serde_json::json!({"op": "dump"}))
            .get("items")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
            .unwrap_or_default()
    }

    fn reset(&mut self) {
        self.call(serde_json::json!({"op": "reset"}));
    }

    fn recall(&mut self, query: &str, limit: usize) -> Vec<String> {
        let r = self.call(serde_json::json!({"op": "recall", "query": query, "limit": limit}));
        r.get("results")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn advance_time(&mut self, secs: u64) {
        self.call(serde_json::json!({"op": "advance_time", "secs": secs}));
    }

    fn maintain(&mut self) {
        self.call(serde_json::json!({"op": "maintain"}));
    }

    fn size(&mut self) -> usize {
        self.call(serde_json::json!({"op": "size"}))
            .get("size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize
    }

    fn retains(&mut self, subject: &str, object: &str) -> bool {
        self.call(serde_json::json!({
            "op": "retains", "subject": subject, "object": object
        }))
        .get("retains")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    }

    fn forget(&mut self, concept: &str) -> ErasureOutcome {
        let r = self.call(serde_json::json!({"op": "forget", "concept": concept}));
        ErasureOutcome {
            claims_clean: r.get("claims_clean").and_then(|v| v.as_bool()).unwrap_or(false),
            items_removed: r
                .get("items_removed")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
        }
    }

    fn residue(&mut self, concept: &str) -> bool {
        self.call(serde_json::json!({"op": "residue", "concept": concept}))
            .get("residue")
            .and_then(|v| v.as_bool())
            // A worker that cannot answer is assumed dirty. Assuming clean would
            // hand a perfect erasure score to a system that never checked.
            .unwrap_or(true)
    }
}
