//! Live 5-Stage Agentic RL Bottleneck Profiler & Closed-Loop Auto-Tuner.
//!
//! Continuously profiles all 5 stages of an RL post-training step:
//! 1. `Trainer` (forward/backward/optimizer on GPU)
//! 2. `WeightSync` (trainer -> inference engine weight broadcast)
//! 3. `PrefillDecode` (LLM generation rollouts)
//! 4. `CpuRouter` (tokenization, batch queueing, session routing)
//! 5. `SandboxEnv` (environment reset, tool exec, hidden test evaluation)
//!
//! Computes exact sliding-window percentiles (`p50`, `p95`, `p99`), GPU efficiency
//! ratio, dominant bottleneck stage, and closed-loop auto-tuner directives (concurrency,
//! async staleness budget, straggler kill cutoff, mid-turn tree forking trigger, and
//! trainer-vs-rollout worker split).

use kestrel_protocol::{
    AutoTuneRecommendation, BottleneckReport, StageKind, StageSample, StageSummary,
};
use parking_lot::RwLock;
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone)]
pub struct ProfilerConfig {
    pub window_size: usize,
    pub base_sandbox_concurrency: usize,
    pub max_sandbox_concurrency: usize,
    pub max_async_staleness: u32,
    pub straggler_multiplier: f64,
    pub min_straggler_cutoff_ms: u64,
    pub max_straggler_cutoff_ms: u64,
}

impl Default for ProfilerConfig {
    fn default() -> Self {
        Self {
            window_size: 512,
            base_sandbox_concurrency: 16,
            max_sandbox_concurrency: 128,
            max_async_staleness: 4,
            straggler_multiplier: 2.2,
            min_straggler_cutoff_ms: 500,
            max_straggler_cutoff_ms: 60_000,
        }
    }
}

pub struct BottleneckProfiler {
    config: ProfilerConfig,
    windows: RwLock<HashMap<StageKind, VecDeque<f64>>>,
    total_samples: RwLock<u64>,
}

impl BottleneckProfiler {
    pub fn new(config: ProfilerConfig) -> Self {
        let mut map = HashMap::new();
        for stage in StageKind::ALL {
            map.insert(stage, VecDeque::with_capacity(config.window_size));
        }
        Self {
            config,
            windows: RwLock::new(map),
            total_samples: RwLock::new(0),
        }
    }

    pub fn record(&self, sample: StageSample) {
        let dur = sample.duration_ms.max(0.0);
        let mut windows = self.windows.write();
        let dq = windows
            .entry(sample.stage)
            .or_insert_with(|| VecDeque::with_capacity(self.config.window_size));
        if dq.len() >= self.config.window_size {
            dq.pop_front();
        }
        dq.push_back(dur);
        *self.total_samples.write() += 1;
    }

    pub fn record_batch(&self, samples: Vec<StageSample>) {
        let mut windows = self.windows.write();
        let mut total = self.total_samples.write();
        for sample in samples {
            let dur = sample.duration_ms.max(0.0);
            let dq = windows
                .entry(sample.stage)
                .or_insert_with(|| VecDeque::with_capacity(self.config.window_size));
            if dq.len() >= self.config.window_size {
                dq.pop_front();
            }
            dq.push_back(dur);
            *total += 1;
        }
    }

    pub fn reset(&self) {
        let mut windows = self.windows.write();
        for dq in windows.values_mut() {
            dq.clear();
        }
        *self.total_samples.write() = 0;
    }

    /// Generate a live 5-stage bottleneck report + closed-loop auto-tune directives.
    pub fn report(&self) -> BottleneckReport {
        let windows = self.windows.read();
        let mut raw_summaries: Vec<(StageKind, Vec<f64>, f64)> = Vec::with_capacity(5);
        let mut grand_total_ms = 0.0f64;

        for stage in StageKind::ALL {
            let mut vals: Vec<f64> = windows
                .get(&stage)
                .map(|dq| dq.iter().copied().collect())
                .unwrap_or_default();
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let sum: f64 = vals.iter().sum();
            grand_total_ms += sum;
            raw_summaries.push((stage, vals, sum));
        }

        let mut stages = Vec::with_capacity(5);
        let mut by_stage: HashMap<StageKind, StageSummary> = HashMap::new();

        for (stage, sorted, sum) in raw_summaries {
            let n = sorted.len();
            let mean = if n > 0 { sum / n as f64 } else { 0.0 };
            let p50 = percentile(&sorted, 0.50);
            let p95 = percentile(&sorted, 0.95);
            let p99 = percentile(&sorted, 0.99);
            let max = sorted.last().copied().unwrap_or(0.0);
            let share_pct = if grand_total_ms > 0.0 {
                (sum / grand_total_ms) * 100.0
            } else {
                0.0
            };
            let summary = StageSummary {
                stage,
                display_name: stage.display_name().to_string(),
                sample_count: n,
                total_ms: round2(sum),
                mean_ms: round2(mean),
                p50_ms: round2(p50),
                p95_ms: round2(p95),
                p99_ms: round2(p99),
                max_ms: round2(max),
                share_pct: round2(share_pct),
            };
            by_stage.insert(stage, summary.clone());
            stages.push(summary);
        }

        // Useful GPU compute = Trainer + PrefillDecode; overhead = WeightSync + CpuRouter + SandboxEnv
        let gpu_useful_ms = by_stage
            .get(&StageKind::Trainer)
            .map(|s| s.total_ms)
            .unwrap_or(0.0)
            + by_stage
                .get(&StageKind::PrefillDecode)
                .map(|s| s.total_ms)
                .unwrap_or(0.0);
        let gpu_eff_pct = if grand_total_ms > 0.0 {
            round2((gpu_useful_ms / grand_total_ms) * 100.0)
        } else {
            100.0
        };

        let recommendation = self.compute_recommendation(&stages, &by_stage, grand_total_ms);

        BottleneckReport {
            stages,
            total_profiled_ms: round2(grand_total_ms),
            gpu_utilization_efficiency_pct: gpu_eff_pct,
            recommendation,
        }
    }

    fn compute_recommendation(
        &self,
        stages: &[StageSummary],
        by_stage: &HashMap<StageKind, StageSummary>,
        grand_total_ms: f64,
    ) -> AutoTuneRecommendation {
        if grand_total_ms <= 0.0 {
            return AutoTuneRecommendation {
                dominant_stage: StageKind::Trainer,
                dominant_share_pct: 0.0,
                severity: "idle".to_string(),
                summary: "Awaiting stage timing samples from RL loop.".to_string(),
                actions: vec!["Wrap step stages with kestrel.StageProfiler to activate live auto-tuning.".to_string()],
                recommended_sandbox_concurrency: self.config.base_sandbox_concurrency,
                recommended_async_staleness: 1,
                recommended_straggler_cutoff_ms: 5_000,
                enable_tree_forking: false,
                target_trainer_worker_ratio: 0.5,
            };
        }

        let dominant = stages
            .iter()
            .max_by(|a, b| {
                a.share_pct
                    .partial_cmp(&b.share_pct)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .cloned()
            .unwrap();

        let env_stats = by_stage.get(&StageKind::SandboxEnv).unwrap();
        let decode_stats = by_stage.get(&StageKind::PrefillDecode).unwrap();

        // Adaptive straggler cutoff derived from observed SandboxEnv + Decode median latency
        let rollout_p50 = (env_stats.p50_ms + decode_stats.p50_ms).max(100.0);
        let adaptive_cutoff = ((rollout_p50 * self.config.straggler_multiplier) as u64)
            .clamp(self.config.min_straggler_cutoff_ms, self.config.max_straggler_cutoff_ms);

        let tail_ratio = if env_stats.p50_ms > 1.0 {
            env_stats.p99_ms / env_stats.p50_ms
        } else {
            1.0
        };

        let (severity, summary, actions, conc, staleness, tree_fork, ratio) = match dominant.stage {
            StageKind::SandboxEnv => {
                let sev = if dominant.share_pct >= 45.0 { "critical" } else { "elevated" };
                let scaled_conc = (self.config.base_sandbox_concurrency * 2)
                    .min(self.config.max_sandbox_concurrency);
                let mut acts = vec![
                    format!(
                        "Scale CoW sandbox worker concurrency to {} and enable batch pre-forking.",
                        scaled_conc
                    ),
                    format!(
                        "Activate straggler killer at {} ms cutoff (p99/p50 tail ratio = {:.2}x) with partial trajectory checkpointing.",
                        adaptive_cutoff, tail_ratio
                    ),
                ];
                if tail_ratio > 2.5 {
                    acts.push(
                        "High sandbox tail variance detected: cap per-tool timeout and isolate flaky test harnesses."
                            .to_string(),
                    );
                }
                (
                    sev,
                    format!(
                        "Environment execution consumes {:.1}% of RL step wall-clock time.",
                        dominant.share_pct
                    ),
                    acts,
                    scaled_conc,
                    2.min(self.config.max_async_staleness),
                    true,
                    0.35,
                )
            }
            StageKind::PrefillDecode => {
                let sev = if dominant.share_pct >= 55.0 { "elevated" } else { "optimal" };
                let acts = vec![
                    "Enable mid-trajectory FS + KV-prefix tree forking at high-entropy turns to share multi-turn prefill compute."
                        .to_string(),
                    "Route rollouts through Kestrel Radix Prefix Router to maximize SGLang/vLLM KV cache hits."
                        .to_string(),
                    format!(
                        "Increase async rollout staleness window to {} steps to overlap generation with backward passes.",
                        self.config.max_async_staleness.min(3)
                    ),
                ];
                (
                    sev,
                    format!(
                        "Inference prefill/decode dominates ({:.1}% of step time).",
                        dominant.share_pct
                    ),
                    acts,
                    self.config.base_sandbox_concurrency,
                    self.config.max_async_staleness.min(3),
                    true,
                    0.30,
                )
            }
            StageKind::CpuRouter => {
                let sev = if dominant.share_pct >= 20.0 { "critical" } else { "elevated" };
                let acts = vec![
                    "Offload session queueing and prefix matching from Python GIL threads to Kestrel's async Rust router."
                        .to_string(),
                    "Increase rollout micro-batch coalescing and enable persistent HTTP keep-alive pools."
                        .to_string(),
                ];
                (
                    sev,
                    format!(
                        "CPU session queueing/routing wastes {:.1}% of wall-clock time.",
                        dominant.share_pct
                    ),
                    acts,
                    self.config.base_sandbox_concurrency,
                    2.min(self.config.max_async_staleness),
                    false,
                    0.45,
                )
            }
            StageKind::WeightSync => {
                let sev = if dominant.share_pct >= 25.0 { "critical" } else { "elevated" };
                let acts = vec![
                    "Overlap NCCL/RDMA weight broadcast with in-flight sandbox tool executions (async staleness = 1)."
                        .to_string(),
                    "Verify Kestrel Per-Layer Mismatch Compiler FP8/FP4 rollout config to halve weight transfer bytes."
                        .to_string(),
                ];
                (
                    sev,
                    format!(
                        "Trainer-to-inference weight sync consumes {:.1}% of step time.",
                        dominant.share_pct
                    ),
                    acts,
                    self.config.base_sandbox_concurrency,
                    2.min(self.config.max_async_staleness),
                    false,
                    0.50,
                )
            }
            StageKind::Trainer => {
                let acts = vec![
                    "System is healthy & GPU-compute bound! Trainer math dominates step wall-clock time."
                        .to_string(),
                    "Keep CoW sandbox pre-forking active and maintain async staleness = 1 for maximum on-policy freshness."
                        .to_string(),
                ];
                (
                    "optimal",
                    format!(
                        "Trainer GPU compute dominates ({:.1}% of step time) — minimal runtime overhead.",
                        dominant.share_pct
                    ),
                    acts,
                    self.config.base_sandbox_concurrency,
                    1,
                    false,
                    0.65,
                )
            }
        };

        AutoTuneRecommendation {
            dominant_stage: dominant.stage,
            dominant_share_pct: dominant.share_pct,
            severity: severity.to_string(),
            summary,
            actions,
            recommended_sandbox_concurrency: conc,
            recommended_async_staleness: staleness,
            recommended_straggler_cutoff_ms: adaptive_cutoff,
            enable_tree_forking: tree_fork,
            target_trainer_worker_ratio: ratio,
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn detects_sandbox_bottleneck_and_recommends_scaling() {
        let prof = BottleneckProfiler::new(ProfilerConfig::default());
        for i in 0..20 {
            prof.record(StageSample {
                stage: StageKind::Trainer,
                duration_ms: 120.0,
                step: Some(i),
                tokens: None,
                metadata: BTreeMap::new(),
            });
            prof.record(StageSample {
                stage: StageKind::SandboxEnv,
                duration_ms: if i == 19 { 2400.0 } else { 500.0 },
                step: Some(i),
                tokens: None,
                metadata: BTreeMap::new(),
            });
        }
        let rep = prof.report();
        assert_eq!(rep.recommendation.dominant_stage, StageKind::SandboxEnv);
        assert!(rep.recommendation.dominant_share_pct > 70.0);
        assert_eq!(rep.recommendation.severity, "critical");
        assert!(rep.recommendation.recommended_sandbox_concurrency >= 32);
        assert!(rep.recommendation.enable_tree_forking);
    }

    #[test]
    fn detects_healthy_trainer_bound_loop() {
        let prof = BottleneckProfiler::new(ProfilerConfig::default());
        for i in 0..10 {
            prof.record(StageSample {
                stage: StageKind::Trainer,
                duration_ms: 800.0,
                step: Some(i),
                tokens: None,
                metadata: BTreeMap::new(),
            });
            prof.record(StageSample {
                stage: StageKind::SandboxEnv,
                duration_ms: 15.0,
                step: Some(i),
                tokens: None,
                metadata: BTreeMap::new(),
            });
            prof.record(StageSample {
                stage: StageKind::CpuRouter,
                duration_ms: 5.0,
                step: Some(i),
                tokens: None,
                metadata: BTreeMap::new(),
            });
        }
        let rep = prof.report();
        assert_eq!(rep.recommendation.dominant_stage, StageKind::Trainer);
        assert_eq!(rep.recommendation.severity, "optimal");
        assert!(rep.gpu_utilization_efficiency_pct > 95.0);
    }
}
