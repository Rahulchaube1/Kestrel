//! Zero-GIL Async Session Router, Elastic Worker Pool, and Straggler Killer.
//!
//! Replaces heavyweight Ray + Python session servers with an ultra-lightweight,
//! lock-sharded Rust router supporting:
//! - Radix Prefix-Tree KV-cache affinity routing (SGLang RadixAttention / vLLM APC)
//! - Spot-node preemption detection & seamless in-flight session failover
//! - Adaptive GRPO straggler killer with partial-trajectory checkpoint preservation

pub mod radix;

use anyhow::Result;
use kestrel_protocol::{
    PartialCheckpoint, RegisterWorkerRequest, RouteSessionDecision, RouteSessionRequest,
    RouterStats, StragglerPolicy, WorkerNode, WorkerStatus,
};
use parking_lot::RwLock;
use radix::PrefixRadixTree;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupEvalResult {
    pub group_id: String,
    pub finished_count: usize,
    pub active_count: usize,
    pub quorum_met: bool,
    pub median_finished_ms: f64,
    pub adaptive_cutoff_ms: f64,
    pub straggler_session_ids: Vec<String>,
}

struct GroupSessionState {
    started_at_ms: u64,
    finished_ms: Option<f64>,
    cut: bool,
    completed_turns: u32,
    sandbox_id: Option<String>,
    partial_reward: Option<f64>,
}

struct GroupTracker {
    policy: StragglerPolicy,
    sessions: HashMap<String, GroupSessionState>,
}

const MAX_STORED_CHECKPOINTS: usize = 2_000;
const CIRCUIT_BREAKER_ERROR_THRESHOLD: u32 = 3;
const DEFAULT_CIRCUIT_COOLDOWN_MS: u64 = 15_000;

struct RouterInner {
    workers: HashMap<String, WorkerNode>,
    radix: PrefixRadixTree,
    /// Map active session_id -> assigned worker_id (for failover & release).
    active_sessions: HashMap<String, String>,
    groups: HashMap<String, GroupTracker>,
    checkpoints: Vec<PartialCheckpoint>,
    total_routed: u64,
    total_prefix_hits: u64,
    estimated_kv_tokens_saved: u64,
    spot_failovers: u64,
    circuit_breakers_tripped: u64,
    stragglers_cut: u64,
    cumulative_router_us: u64,
    heartbeat_timeout_ms: u64,
}

pub struct SessionRouter {
    inner: RwLock<RouterInner>,
}

impl SessionRouter {
    pub fn new(heartbeat_timeout_ms: u64) -> Self {
        Self {
            inner: RwLock::new(RouterInner {
                workers: HashMap::new(),
                radix: PrefixRadixTree::new(),
                active_sessions: HashMap::new(),
                groups: HashMap::new(),
                checkpoints: Vec::new(),
                total_routed: 0,
                total_prefix_hits: 0,
                estimated_kv_tokens_saved: 0,
                spot_failovers: 0,
                circuit_breakers_tripped: 0,
                stragglers_cut: 0,
                cumulative_router_us: 0,
                heartbeat_timeout_ms: heartbeat_timeout_ms.max(1_000),
            }),
        }
    }

    /// Register or re-register an inference worker (vLLM / SGLang / llama.cpp).
    pub fn register_worker(&self, req: RegisterWorkerRequest) -> WorkerNode {
        let mut inner = self.inner.write();
        let node = WorkerNode {
            worker_id: req.worker_id.clone(),
            endpoint: req.endpoint,
            engine: req.engine,
            status: WorkerStatus::Healthy,
            max_concurrent: req.max_concurrent.max(1),
            active_requests: 0,
            spot_instance: req.spot_instance,
            last_heartbeat_ms: now_ms(),
            total_routed: 0,
            prefix_hits: 0,
            failovers: 0,
            avg_latency_ms: 0.0,
            consecutive_errors: 0,
            circuit_open_until_ms: None,
        };
        inner.workers.insert(req.worker_id, node.clone());
        node
    }

    pub fn heartbeat(&self, worker_id: &str) -> Result<WorkerNode> {
        let mut inner = self.inner.write();
        let w = inner
            .workers
            .get_mut(worker_id)
            .ok_or_else(|| anyhow::anyhow!("worker not found: {}", worker_id))?;
        w.last_heartbeat_ms = now_ms();
        w.consecutive_errors = 0;
        w.circuit_open_until_ms = None;
        if w.status == WorkerStatus::Evicted {
            w.status = WorkerStatus::Healthy;
        }
        Ok(w.clone())
    }

    /// Put a worker into `Draining` mode: in-flight requests finish cleanly while new traffic is diverted.
    pub fn drain_worker(&self, worker_id: &str) -> Result<WorkerNode> {
        let mut inner = self.inner.write();
        let w = inner
            .workers
            .get_mut(worker_id)
            .ok_or_else(|| anyhow::anyhow!("worker not found: {}", worker_id))?;
        w.status = WorkerStatus::Draining;
        let out = w.clone();
        inner.radix.evict_worker(worker_id);
        Ok(out)
    }

    /// Report a worker request failure; trips a temporary anti-cascade circuit breaker after repeated errors.
    pub fn report_worker_error(
        &self,
        worker_id: &str,
        cooldown_ms: Option<u64>,
    ) -> Result<WorkerNode> {
        let mut inner = self.inner.write();
        let now = now_ms();
        let mut tripped = false;
        let out = {
            let w = inner
                .workers
                .get_mut(worker_id)
                .ok_or_else(|| anyhow::anyhow!("worker not found: {}", worker_id))?;
            w.consecutive_errors = w.consecutive_errors.saturating_add(1);
            w.failovers = w.failovers.saturating_add(1);
            if w.consecutive_errors >= CIRCUIT_BREAKER_ERROR_THRESHOLD {
                let cd = cooldown_ms.unwrap_or(DEFAULT_CIRCUIT_COOLDOWN_MS).max(50);
                w.circuit_open_until_ms = Some(now.saturating_add(cd));
                tripped = true;
            }
            w.clone()
        };
        if tripped {
            inner.circuit_breakers_tripped = inner.circuit_breakers_tripped.saturating_add(1);
        }
        Ok(out)
    }

    /// Evict a preempted or failed spot worker and transparently mark in-flight sessions for failover.
    pub fn evict_worker(&self, worker_id: &str) -> Vec<String> {
        let mut inner = self.inner.write();
        if let Some(w) = inner.workers.get_mut(worker_id) {
            w.status = WorkerStatus::Evicted;
            w.active_requests = 0;
        }
        inner.radix.evict_worker(worker_id);

        let affected: Vec<String> = inner
            .active_sessions
            .iter()
            .filter(|(_, wid)| wid.as_str() == worker_id)
            .map(|(sid, _)| sid.clone())
            .collect();
        for sid in &affected {
            inner.active_sessions.remove(sid);
        }
        if !affected.is_empty() {
            inner.spot_failovers += affected.len() as u64;
        }
        affected
    }

    /// Sweep expired heartbeats to automatically survive silent spot-node drops.
    pub fn sweep_stale_workers(&self) -> Vec<String> {
        let now = now_ms();
        let stale: Vec<String> = {
            let inner = self.inner.read();
            inner
                .workers
                .values()
                .filter(|w| {
                    w.status == WorkerStatus::Healthy
                        && now.saturating_sub(w.last_heartbeat_ms) > inner.heartbeat_timeout_ms
                })
                .map(|w| w.worker_id.clone())
                .collect()
        };
        for wid in &stale {
            self.evict_worker(wid);
        }
        stale
    }

    /// Route an agent rollout session using Radix Prefix-Tree KV affinity + load-aware tie breaking.
    pub fn route_session(&self, req: &RouteSessionRequest) -> Result<RouteSessionDecision> {
        let t0 = Instant::now();
        let now = now_ms();
        let mut inner = self.inner.write();

        // Auto-recover workers whose circuit breaker cooldown has elapsed (half-open probe).
        for w in inner.workers.values_mut() {
            if let Some(until) = w.circuit_open_until_ms {
                if now >= until {
                    w.circuit_open_until_ms = None;
                    w.consecutive_errors = 0;
                }
            }
        }

        // Prefer healthy workers with closed circuit breakers; fall back to any healthy worker
        // if ALL workers are tripped (prevents global cascading blackout).
        let mut healthy_ids: HashSet<String> = inner
            .workers
            .values()
            .filter(|w| w.status == WorkerStatus::Healthy && w.circuit_open_until_ms.is_none())
            .map(|w| w.worker_id.clone())
            .collect();

        if healthy_ids.is_empty() {
            healthy_ids = inner
                .workers
                .values()
                .filter(|w| w.status == WorkerStatus::Healthy)
                .map(|w| w.worker_id.clone())
                .collect();
        }

        if healthy_ids.is_empty() {
            anyhow::bail!("no healthy inference workers registered in Kestrel router");
        }

        // 1. Check Radix Prefix Tree for hottest KV cache match among healthy workers.
        let (matched_depth, candidates) = inner.radix.longest_match(&req.prefix_key, &healthy_ids);

        // Pick least-saturated candidate with available capacity; fallback to globally least-loaded worker.
        let pick_best = |pool: &HashMap<String, WorkerNode>, ids: &[String]| -> Option<String> {
            ids.iter()
                .filter_map(|id| pool.get(id))
                .min_by(|a, b| {
                    let load_a = a.active_requests as f64 / a.max_concurrent.max(1) as f64;
                    let load_b = b.active_requests as f64 / b.max_concurrent.max(1) as f64;
                    load_a
                        .partial_cmp(&load_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.worker_id.cmp(&b.worker_id))
                })
                .map(|w| w.worker_id.clone())
        };

        let (chosen_id, cache_hit, eff_depth) = if !candidates.is_empty() {
            let cand = pick_best(&inner.workers, &candidates).unwrap();
            let w = &inner.workers[&cand];
            // Only overflow off an affinity worker if it is completely saturated AND another worker is idle
            if w.active_requests >= w.max_concurrent {
                let all_ids: Vec<String> = healthy_ids.iter().cloned().collect();
                let least = pick_best(&inner.workers, &all_ids).unwrap();
                if least != cand && inner.workers[&least].active_requests < inner.workers[&least].max_concurrent {
                    (least, false, 0)
                } else {
                    (cand, true, matched_depth)
                }
            } else {
                (cand, true, matched_depth)
            }
        } else {
            let all_ids: Vec<String> = healthy_ids.iter().cloned().collect();
            let least = pick_best(&inner.workers, &all_ids).unwrap();
            (least, false, 0)
        };

        // Estimate KV prefill tokens saved proportional to matched prefix depth.
        let kv_saved = if cache_hit && !req.prefix_key.is_empty() {
            let frac = (eff_depth as f64 / req.prefix_key.len() as f64).min(1.0);
            ((req.estimated_prefix_tokens as f64) * frac).round() as u64
        } else {
            0
        };

        // Update radix tree & worker load
        if !req.prefix_key.is_empty() {
            inner.radix.insert(&req.prefix_key, &chosen_id);
        }
        inner
            .active_sessions
            .insert(req.session_id.clone(), chosen_id.clone());

        let endpoint = {
            let w = inner.workers.get_mut(&chosen_id).unwrap();
            w.active_requests += 1;
            w.total_routed += 1;
            if cache_hit {
                w.prefix_hits += 1;
            }
            w.endpoint.clone()
        };

        if let Some(ref gid) = req.group_id {
            let grp = inner
                .groups
                .entry(gid.clone())
                .or_insert_with(|| GroupTracker {
                    policy: StragglerPolicy::default(),
                    sessions: HashMap::new(),
                });
            grp.sessions
                .entry(req.session_id.clone())
                .or_insert_with(|| GroupSessionState {
                    started_at_ms: now_ms(),
                    finished_ms: None,
                    cut: false,
                    completed_turns: 0,
                    sandbox_id: None,
                    partial_reward: None,
                });
        }

        let overhead_us = t0.elapsed().as_micros() as u64;
        inner.total_routed += 1;
        if cache_hit {
            inner.total_prefix_hits += 1;
            inner.estimated_kv_tokens_saved += kv_saved;
        }
        inner.cumulative_router_us += overhead_us;

        Ok(RouteSessionDecision {
            session_id: req.session_id.clone(),
            worker_id: chosen_id,
            endpoint,
            prefix_cache_hit: cache_hit,
            matched_prefix_depth: eff_depth,
            estimated_kv_tokens_saved: kv_saved,
            router_overhead_us: overhead_us,
        })
    }

    /// Release an active session once its inference request completes (or fails over).
    pub fn complete_session(
        &self,
        session_id: &str,
        latency_ms: f64,
        group_id: Option<&str>,
    ) {
        let mut inner = self.inner.write();
        if let Some(wid) = inner.active_sessions.remove(session_id) {
            if let Some(w) = inner.workers.get_mut(&wid) {
                w.active_requests = w.active_requests.saturating_sub(1);
                w.consecutive_errors = 0;
                if w.avg_latency_ms <= 0.0 {
                    w.avg_latency_ms = latency_ms;
                } else {
                    w.avg_latency_ms = 0.85 * w.avg_latency_ms + 0.15 * latency_ms;
                }
            }
        }
        if let Some(gid) = group_id {
            if let Some(grp) = inner.groups.get_mut(gid) {
                if let Some(st) = grp.sessions.get_mut(session_id) {
                    st.finished_ms = Some(latency_ms);
                }
            }
        }
    }

    /// Configure a GRPO rollout group for straggler monitoring.
    pub fn register_group(&self, group_id: String, policy: StragglerPolicy) {
        let mut inner = self.inner.write();
        inner.groups.insert(
            group_id,
            GroupTracker {
                policy,
                sessions: HashMap::new(),
            },
        );
    }

    /// Update live progress of a session (turns completed, sandbox_id, partial reward)
    /// so if it is later cut as a straggler, its partial trajectory checkpoint is preserved.
    pub fn report_session_progress(
        &self,
        group_id: &str,
        session_id: &str,
        completed_turns: u32,
        sandbox_id: Option<String>,
        partial_reward: Option<f64>,
    ) {
        let mut inner = self.inner.write();
        if let Some(grp) = inner.groups.get_mut(group_id) {
            let st = grp
                .sessions
                .entry(session_id.to_string())
                .or_insert_with(|| GroupSessionState {
                    started_at_ms: now_ms(),
                    finished_ms: None,
                    cut: false,
                    completed_turns: 0,
                    sandbox_id: None,
                    partial_reward: None,
                });
            st.completed_turns = completed_turns;
            if sandbox_id.is_some() {
                st.sandbox_id = sandbox_id;
            }
            if partial_reward.is_some() {
                st.partial_reward = partial_reward;
            }
        }
    }

    /// Evaluate a GRPO group and cut tail stragglers once quorum + adaptive cutoff trigger.
    pub fn evaluate_stragglers(&self, group_id: &str) -> Result<GroupEvalResult> {
        let mut inner = self.inner.write();
        let now = now_ms();

        let (finished_count, active_count, quorum_met, median_ms, cutoff_ms, to_cut) = {
            let grp = inner
                .groups
                .get_mut(group_id)
                .ok_or_else(|| anyhow::anyhow!("group not found: {}", group_id))?;

            let mut finished_times: Vec<f64> = grp
                .sessions
                .values()
                .filter_map(|s| s.finished_ms)
                .collect();
            finished_times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

            let finished_count = finished_times.len();
            let active_count = grp
                .sessions
                .values()
                .filter(|s| s.finished_ms.is_none() && !s.cut)
                .count();
            let total_known = grp.sessions.len().max(grp.policy.group_size).max(1);
            let quorum_target = ((total_known as f64) * grp.policy.quorum_ratio).ceil() as usize;
            let quorum_met = finished_count >= quorum_target.max(1);

            let median_ms = if finished_times.is_empty() {
                0.0
            } else {
                finished_times[finished_times.len() / 2]
            };

            let cutoff_ms = if quorum_met {
                (median_ms * grp.policy.median_multiplier)
                    .max(grp.policy.min_grace_ms as f64)
                    .min(grp.policy.hard_cap_ms as f64)
            } else {
                grp.policy.hard_cap_ms as f64
            };

            let mut to_cut: Vec<(String, PartialCheckpoint)> = Vec::new();
            for (sid, st) in grp.sessions.iter_mut() {
                if st.finished_ms.is_none() && !st.cut {
                    let elapsed = now.saturating_sub(st.started_at_ms) as f64;
                    if elapsed >= cutoff_ms {
                        st.cut = true;
                        let reason = if quorum_met {
                            format!(
                                "adaptive straggler cutoff ({:.0} ms > {:.0} ms, quorum {}/{})",
                                elapsed, cutoff_ms, finished_count, total_known
                            )
                        } else {
                            format!("hard cap timeout ({:.0} ms)", elapsed)
                        };
                        to_cut.push((
                            sid.clone(),
                            PartialCheckpoint {
                                session_id: sid.clone(),
                                group_id: group_id.to_string(),
                                sandbox_id: st.sandbox_id.clone(),
                                completed_turns: st.completed_turns,
                                partial_reward: st.partial_reward,
                                elapsed_ms: elapsed,
                                reason,
                                created_at_ms: now,
                            },
                        ));
                    }
                }
            }

            (
                finished_count,
                active_count.saturating_sub(to_cut.len()),
                quorum_met,
                median_ms,
                cutoff_ms,
                to_cut,
            )
        };

        let mut cut_ids = Vec::with_capacity(to_cut.len());
        for (sid, ckpt) in to_cut {
            if let Some(wid) = inner.active_sessions.remove(&sid) {
                if let Some(w) = inner.workers.get_mut(&wid) {
                    w.active_requests = w.active_requests.saturating_sub(1);
                }
            }
            inner.stragglers_cut += 1;
            inner.checkpoints.push(ckpt);
            if inner.checkpoints.len() > MAX_STORED_CHECKPOINTS {
                let overflow = inner.checkpoints.len() - MAX_STORED_CHECKPOINTS;
                inner.checkpoints.drain(..overflow);
            }
            cut_ids.push(sid);
        }

        Ok(GroupEvalResult {
            group_id: group_id.to_string(),
            finished_count,
            active_count,
            quorum_met,
            median_finished_ms: (median_ms * 100.0).round() / 100.0,
            adaptive_cutoff_ms: (cutoff_ms * 100.0).round() / 100.0,
            straggler_session_ids: cut_ids,
        })
    }

    pub fn list_workers(&self) -> Vec<WorkerNode> {
        let mut out: Vec<WorkerNode> = self.inner.read().workers.values().cloned().collect();
        out.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));
        out
    }

    pub fn list_checkpoints(&self) -> Vec<PartialCheckpoint> {
        self.inner.read().checkpoints.clone()
    }

    pub fn stats(&self) -> RouterStats {
        let inner = self.inner.read();
        let total_workers = inner.workers.len();
        let healthy_workers = inner
            .workers
            .values()
            .filter(|w| w.status == WorkerStatus::Healthy)
            .count();
        let draining_workers = inner
            .workers
            .values()
            .filter(|w| w.status == WorkerStatus::Draining)
            .count();
        let evicted_workers = inner
            .workers
            .values()
            .filter(|w| w.status == WorkerStatus::Evicted)
            .count();
        let hit_rate = if inner.total_routed > 0 {
            inner.total_prefix_hits as f64 / inner.total_routed as f64
        } else {
            0.0
        };
        let mean_us = if inner.total_routed > 0 {
            inner.cumulative_router_us as f64 / inner.total_routed as f64
        } else {
            0.0
        };
        RouterStats {
            total_workers,
            healthy_workers,
            draining_workers,
            evicted_workers,
            total_routed: inner.total_routed,
            total_prefix_hits: inner.total_prefix_hits,
            prefix_hit_rate: (hit_rate * 10_000.0).round() / 10_000.0,
            estimated_kv_tokens_saved: inner.estimated_kv_tokens_saved,
            spot_failovers: inner.spot_failovers,
            circuit_breakers_tripped: inner.circuit_breakers_tripped,
            stragglers_cut: inner.stragglers_cut,
            partial_checkpoints_saved: inner.checkpoints.len(),
            radix_nodes: inner.radix.node_count(),
            mean_router_overhead_us: (mean_us * 100.0).round() / 100.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix_prefix_affinity_and_spot_failover() {
        let router = SessionRouter::new(10_000);
        router.register_worker(RegisterWorkerRequest {
            worker_id: "gpu-spot-1".into(),
            endpoint: "http://10.0.0.1:8000".into(),
            engine: "sglang".into(),
            max_concurrent: 32,
            spot_instance: true,
            tags: vec![],
        });
        router.register_worker(RegisterWorkerRequest {
            worker_id: "gpu-spot-2".into(),
            endpoint: "http://10.0.0.2:8000".into(),
            engine: "sglang".into(),
            max_concurrent: 32,
            spot_instance: true,
            tags: vec![],
        });

        let prefix = vec!["sys_v1".into(), "task_swe_42".into(), "turn_1".into()];
        let d1 = router
            .route_session(&RouteSessionRequest {
                session_id: "s1".into(),
                prefix_key: prefix.clone(),
                estimated_prefix_tokens: 4096,
                group_id: Some("g1".into()),
            })
            .unwrap();
        assert!(!d1.prefix_cache_hit);

        // Second sibling rollout with same prefix should hit the EXACT SAME worker's KV cache!
        let d2 = router
            .route_session(&RouteSessionRequest {
                session_id: "s2".into(),
                prefix_key: prefix.clone(),
                estimated_prefix_tokens: 4096,
                group_id: Some("g1".into()),
            })
            .unwrap();
        assert!(d2.prefix_cache_hit);
        assert_eq!(d2.worker_id, d1.worker_id);
        assert_eq!(d2.matched_prefix_depth, 3);
        assert_eq!(d2.estimated_kv_tokens_saved, 4096);

        // Simulate spot-node preemption of d1.worker_id!
        let affected = router.evict_worker(&d1.worker_id);
        assert_eq!(affected.len(), 2);

        // New rollout routes cleanly to surviving worker with zero crash!
        let d3 = router
            .route_session(&RouteSessionRequest {
                session_id: "s3".into(),
                prefix_key: prefix,
                estimated_prefix_tokens: 4096,
                group_id: Some("g1".into()),
            })
            .unwrap();
        assert_ne!(d3.worker_id, d1.worker_id);
        assert_eq!(router.stats().spot_failovers, 2);
    }

    #[test]
    fn straggler_killer_preserves_partial_checkpoint() {
        let router = SessionRouter::new(10_000);
        router.register_worker(RegisterWorkerRequest {
            worker_id: "w1".into(),
            endpoint: "http://127.0.0.1:8000".into(),
            engine: "vllm".into(),
            max_concurrent: 32,
            spot_instance: false,
            tags: vec![],
        });
        router.register_group(
            "grp_strag".into(),
            StragglerPolicy {
                group_size: 4,
                quorum_ratio: 0.75,
                median_multiplier: 1.5,
                min_grace_ms: 10,
                hard_cap_ms: 5000,
            },
        );
        for i in 0..4 {
            let sid = format!("sess_{}", i);
            router
                .route_session(&RouteSessionRequest {
                    session_id: sid.clone(),
                    prefix_key: vec!["sys".into()],
                    estimated_prefix_tokens: 512,
                    group_id: Some("grp_strag".into()),
                })
                .unwrap();
            if i < 3 {
                router.complete_session(&sid, 12.0, Some("grp_strag"));
            } else {
                router.report_session_progress(
                    "grp_strag",
                    &sid,
                    2,
                    Some("sb_abc".into()),
                    Some(0.4),
                );
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
        let eval = router.evaluate_stragglers("grp_strag").unwrap();
        assert!(eval.quorum_met);
        assert_eq!(eval.straggler_session_ids, vec!["sess_3".to_string()]);
        let ckpts = router.list_checkpoints();
        assert_eq!(ckpts.len(), 1);
        assert_eq!(ckpts[0].completed_turns, 2);
        assert_eq!(ckpts[0].sandbox_id.as_deref(), Some("sb_abc"));
    }

    #[test]
    fn worker_drain_and_anti_cascade_circuit_breaker() {
        let router = SessionRouter::new(10_000);
        for id in ["w1", "w2"] {
            router.register_worker(RegisterWorkerRequest {
                worker_id: id.into(),
                endpoint: format!("http://10.0.0.{}:8000", id),
                engine: "sglang".into(),
                max_concurrent: 16,
                spot_instance: true,
                tags: vec![],
            });
        }

        // Trip circuit breaker on w1 with 3 consecutive errors
        for _ in 0..3 {
            router.report_worker_error("w1", Some(60)).unwrap();
        }
        assert_eq!(router.stats().circuit_breakers_tripped, 1);

        // Traffic must divert to w2 while w1 breaker is open
        let d = router
            .route_session(&RouteSessionRequest {
                session_id: "cb_s1".into(),
                prefix_key: vec!["sys".into()],
                estimated_prefix_tokens: 1024,
                group_id: None,
            })
            .unwrap();
        assert_eq!(d.worker_id, "w2");

        // Drain w2 cleanly and let w1 cooldown expire -> w1 recovers and takes traffic!
        let drained = router.drain_worker("w2").unwrap();
        assert_eq!(drained.status, WorkerStatus::Draining);
        assert_eq!(router.stats().draining_workers, 1);

        std::thread::sleep(std::time::Duration::from_millis(75));
        let d2 = router
            .route_session(&RouteSessionRequest {
                session_id: "cb_s2".into(),
                prefix_key: vec!["sys".into()],
                estimated_prefix_tokens: 1024,
                group_id: None,
            })
            .unwrap();
        assert_eq!(d2.worker_id, "w1");
    }
}
