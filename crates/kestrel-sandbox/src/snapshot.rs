//! Content-addressed immutable snapshot store.
//!
//! Prepares a task environment ONCE on disk, computes its SHA-256 content hash,
//! and stores both the immutable workspace root and optional hidden evaluation
//! test suite so thousands of GRPO rollouts can CoW-fork from it in milliseconds.

use anyhow::{Context, Result};
use kestrel_protocol::{PrepareSnapshotRequest, SnapshotInfo};
use parking_lot::RwLock;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use walkdir::WalkDir;

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug)]
pub struct SnapshotStore {
    root_dir: PathBuf,
    by_id: RwLock<HashMap<String, SnapshotInfo>>,
    by_hash: RwLock<HashMap<String, String>>,
}

impl SnapshotStore {
    pub fn new(data_dir: impl AsRef<Path>) -> Result<Self> {
        let root_dir = data_dir.as_ref().join("snapshots");
        fs::create_dir_all(&root_dir).context("create snapshot store directory")?;
        Ok(Self {
            root_dir,
            by_id: RwLock::new(HashMap::new()),
            by_hash: RwLock::new(HashMap::new()),
        })
    }

    /// Prepare an immutable base snapshot from `source_dir` (and optional `hidden_tests_dir`).
    pub fn prepare(&self, req: &PrepareSnapshotRequest) -> Result<SnapshotInfo> {
        let start = Instant::now();
        let src = PathBuf::from(&req.source_dir);
        if !src.exists() || !src.is_dir() {
            anyhow::bail!("source_dir does not exist or is not a directory: {}", req.source_dir);
        }

        let hidden_src = match &req.hidden_tests_dir {
            Some(p) if !p.is_empty() => {
                let hp = PathBuf::from(p);
                if !hp.exists() || !hp.is_dir() {
                    anyhow::bail!("hidden_tests_dir does not exist or is not a directory: {}", p);
                }
                Some(hp)
            }
            _ => None,
        };

        // Compute deterministic content digest over workspace (+ optional hidden tests).
        let (digest, file_count, total_bytes) = hash_directory(&src, hidden_src.as_deref())?;

        // Deduplicate if identical immutable snapshot is already prepared.
        if let Some(existing_id) = self.by_hash.read().get(&digest).cloned() {
            if let Some(info) = self.by_id.read().get(&existing_id).cloned() {
                if Path::new(&info.snapshot_path).exists() {
                    return Ok(info);
                }
            }
        }

        let short_hash = &digest[..16];
        let safe_name: String = req
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .take(40)
            .collect();
        let snapshot_id = format!("snap_{}_{}", safe_name, short_hash);
        let snap_base = self.root_dir.join(&snapshot_id);
        let snap_root = snap_base.join("root");
        let snap_hidden = snap_base.join("hidden_tests");

        if snap_base.exists() {
            let _ = fs::remove_dir_all(&snap_base);
        }
        fs::create_dir_all(&snap_root).context("create snapshot root")?;
        copy_tree(&src, &snap_root).context("copy task workspace into snapshot")?;

        let hidden_tests_path = if let Some(hsrc) = hidden_src {
            fs::create_dir_all(&snap_hidden).context("create hidden tests dir")?;
            copy_tree(&hsrc, &snap_hidden).context("copy hidden tests into snapshot")?;
            Some(snap_hidden.to_string_lossy().to_string())
        } else {
            None
        };

        let info = SnapshotInfo {
            snapshot_id: snapshot_id.clone(),
            name: req.name.clone(),
            content_sha256: digest.clone(),
            snapshot_path: snap_root.to_string_lossy().to_string(),
            hidden_tests_path,
            file_count,
            total_bytes,
            prepare_ms: start.elapsed().as_secs_f64() * 1000.0,
            created_at_ms: now_ms(),
        };

        self.by_id.write().insert(snapshot_id.clone(), info.clone());
        self.by_hash.write().insert(digest, snapshot_id);
        Ok(info)
    }

    pub fn get(&self, snapshot_id: &str) -> Option<SnapshotInfo> {
        self.by_id.read().get(snapshot_id).cloned()
    }

    pub fn list(&self) -> Vec<SnapshotInfo> {
        self.by_id.read().values().cloned().collect()
    }

    pub fn count(&self) -> usize {
        self.by_id.read().len()
    }
}

fn hash_directory(src: &Path, hidden: Option<&Path>) -> Result<(String, u64, u64)> {
    let mut hasher = Sha256::new();
    let mut file_count = 0u64;
    let mut total_bytes = 0u64;

    let mut hash_tree = |root: &Path, tag: &[u8]| -> Result<()> {
        hasher.update(tag);
        let mut entries: Vec<PathBuf> = WalkDir::new(root)
            .follow_links(false)
            .into_iter()
            .filter_map(|e| e.ok())
            .map(|e| e.into_path())
            .collect();
        entries.sort();

        for path in entries {
            let rel = path.strip_prefix(root).unwrap_or(&path);
            let rel_str = rel.to_string_lossy();
            if rel_str.is_empty() {
                continue;
            }
            let meta = fs::symlink_metadata(&path)?;
            hasher.update(rel_str.as_bytes());
            if meta.file_type().is_symlink() {
                let target = fs::read_link(&path)?;
                hasher.update(b"L:");
                hasher.update(target.to_string_lossy().as_bytes());
                file_count += 1;
            } else if meta.is_file() {
                hasher.update(b"F:");
                let bytes = fs::read(&path)?;
                total_bytes += bytes.len() as u64;
                hasher.update(&bytes);
                file_count += 1;
            } else if meta.is_dir() {
                hasher.update(b"D:");
            }
        }
        Ok(())
    };

    hash_tree(src, b"ROOT:")?;
    if let Some(h) = hidden {
        hash_tree(h, b"HIDDEN:")?;
    }

    let hex = hasher
        .finalize()
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect::<String>();
    Ok((hex, file_count, total_bytes))
}

pub fn copy_tree(src: &Path, dst: &Path) -> Result<()> {
    for entry in WalkDir::new(src).follow_links(false) {
        let entry = entry?;
        let rel = entry.path().strip_prefix(src)?;
        if rel.as_os_str().is_empty() {
            continue;
        }
        let target = dst.join(rel);
        let ft = entry.file_type();
        if ft.is_dir() {
            fs::create_dir_all(&target)?;
        } else if ft.is_symlink() {
            let link_target = fs::read_link(entry.path())?;
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            #[cfg(unix)]
            {
                let _ = fs::remove_file(&target);
                std::os::unix::fs::symlink(&link_target, &target)?;
            }
        } else if ft.is_file() {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}
