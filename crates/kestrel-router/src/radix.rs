//! Radix Prefix Tree for Zero-GIL KV-Cache Affinity Routing.
//!
//! Tracks which inference workers (`vLLM`, `SGLang`, `llama.cpp`) hold hot KV
//! prefixes for each prompt segment / mid-trajectory tree-fork branch. Longest-
//! prefix matching runs in O(depth) with zero Python GIL contention.

use std::collections::{HashMap, HashSet};

#[derive(Debug, Default)]
struct RadixNode {
    children: HashMap<String, RadixNode>,
    /// Workers known to have warm KV cache for the prefix ending at this node.
    workers: HashSet<String>,
    /// Last logical tick this prefix was accessed.
    last_tick: u64,
}

#[derive(Debug, Default)]
pub struct PrefixRadixTree {
    root: RadixNode,
    tick: u64,
    node_count: usize,
}

impl PrefixRadixTree {
    pub fn new() -> Self {
        Self {
            root: RadixNode::default(),
            tick: 0,
            node_count: 1,
        }
    }

    /// Record that `worker_id` now holds hot KV cache along every prefix of `segments`.
    pub fn insert(&mut self, segments: &[String], worker_id: &str) {
        self.tick += 1;
        let tick = self.tick;
        let mut node = &mut self.root;
        node.last_tick = tick;
        for seg in segments {
            let existed = node.children.contains_key(seg);
            node = node.children.entry(seg.clone()).or_default();
            if !existed {
                self.node_count += 1;
            }
            node.workers.insert(worker_id.to_string());
            node.last_tick = tick;
        }
    }

    /// Find the deepest matching prefix whose worker set intersects `healthy_workers`.
    /// Returns `(matched_depth, candidate_worker_ids)`.
    pub fn longest_match(
        &self,
        segments: &[String],
        healthy_workers: &HashSet<String>,
    ) -> (usize, Vec<String>) {
        let mut node = &self.root;
        let mut best_depth = 0usize;
        let mut best_workers: Vec<String> = Vec::new();

        for (i, seg) in segments.iter().enumerate() {
            match node.children.get(seg) {
                Some(child) => {
                    node = child;
                    let valid: Vec<String> = node
                        .workers
                        .iter()
                        .filter(|w| healthy_workers.contains(*w))
                        .cloned()
                        .collect();
                    if !valid.is_empty() {
                        best_depth = i + 1;
                        best_workers = valid;
                    }
                }
                None => break,
            }
        }
        (best_depth, best_workers)
    }

    /// Evict a dead/preempted spot worker from all prefix nodes in the tree.
    pub fn evict_worker(&mut self, worker_id: &str) {
        fn remove_rec(node: &mut RadixNode, wid: &str) {
            node.workers.remove(wid);
            for child in node.children.values_mut() {
                remove_rec(child, wid);
            }
        }
        remove_rec(&mut self.root, worker_id);
    }

    pub fn node_count(&self) -> usize {
        self.node_count
    }
}
