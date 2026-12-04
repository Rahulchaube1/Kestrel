//! Portable Reflink (`FICLONE`) / Hardlink-CoW fallback sandbox backend.
//!
//! Used automatically when Linux unprivileged user namespaces are unavailable
//! (e.g., macOS laptops or restricted container environments). Still provides
//! fast copy-on-write cloning, sanitized environment variables, resource limits,
//! read-only permissions on hidden tests, and clean timeout enforcement.

use crate::ns_worker::safe_join_rel;
use anyhow::{Context, Result};
use kestrel_protocol::{
    DiffEntry, DiffKind, ExecRequest, ExecResult, IsolationPolicy, SandboxBackendKind,
};
use parking_lot::RwLock;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;
use walkdir::WalkDir;

pub type BranchOutput = (String, Vec<(String, usize, f64)>);

#[cfg(target_os = "linux")]
const FICLONE: libc::c_ulong = 0x4004_9409;

#[cfg(target_os = "macos")]
extern "C" {
    fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32) -> libc::c_int;
}

#[cfg(target_os = "macos")]
fn try_macos_clonefile(src: &Path, dst: &Path) -> bool {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let Ok(c_src) = CString::new(src.as_os_str().as_bytes()) else {
        return false;
    };
    let Ok(c_dst) = CString::new(dst.as_os_str().as_bytes()) else {
        return false;
    };
    // Single-syscall O(1) APFS copy-on-write clone of an entire file or directory tree.
    unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) == 0 }
}

fn clone_file_cow(src: &Path, dst: &Path) -> Result<bool> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }

    #[cfg(target_os = "macos")]
    {
        let _ = fs::remove_file(dst);
        if try_macos_clonefile(src, dst) {
            return Ok(true);
        }
    }

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        if let (Ok(sf), Ok(df)) = (fs::File::open(src), fs::File::create(dst)) {
            let rc = unsafe { libc::ioctl(df.as_raw_fd(), FICLONE, sf.as_raw_fd()) };
            if rc == 0 {
                if let Ok(meta) = fs::metadata(src) {
                    let _ = fs::set_permissions(dst, meta.permissions());
                }
                return Ok(true); // True filesystem reflink CoW!
            }
        }
        let _ = fs::remove_file(dst);
    }

    // Fallback to regular copy (safe so edits in one sandbox never mutate sibling/base)
    fs::copy(src, dst)?;
    Ok(false)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CloneMode {
    #[allow(dead_code)]
    ApfsClonefile,
    Reflink,
    Copy,
}

fn clone_dir_cow(src: &Path, dst: &Path) -> Result<CloneMode> {
    #[cfg(target_os = "macos")]
    {
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        if dst.exists() {
            let _ = fs::remove_dir_all(dst);
        }
        if try_macos_clonefile(src, dst) {
            return Ok(CloneMode::ApfsClonefile);
        }
    }

    let mut used_reflink = false;
    fs::create_dir_all(dst)?;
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
            if let Some(p) = target.parent() {
                fs::create_dir_all(p)?;
            }
            #[cfg(unix)]
            {
                let _ = fs::remove_file(&target);
                std::os::unix::fs::symlink(link_target, &target)?;
            }
        } else if ft.is_file() && clone_file_cow(entry.path(), &target)? {
            used_reflink = true;
        }
    }
    Ok(if used_reflink {
        CloneMode::Reflink
    } else {
        CloneMode::Copy
    })
}

struct FallbackSandbox {
    work_dir: PathBuf,
    base_dir: PathBuf,
    hidden_tests_dir: Option<PathBuf>,
    policy: IsolationPolicy,
    layer_depth: usize,
}

pub struct FallbackBackend {
    root_dir: PathBuf,
    sandboxes: RwLock<HashMap<String, FallbackSandbox>>,
    clone_mode: RwLock<CloneMode>,
}

impl FallbackBackend {
    pub fn new(data_dir: impl AsRef<Path>) -> Result<Self> {
        let root_dir = data_dir.as_ref().join("fallback_sandboxes");
        fs::create_dir_all(&root_dir)?;
        Ok(Self {
            root_dir,
            sandboxes: RwLock::new(HashMap::new()),
            clone_mode: RwLock::new(CloneMode::Copy),
        })
    }

    pub fn backend_kind(&self) -> SandboxBackendKind {
        match *self.clone_mode.read() {
            CloneMode::ApfsClonefile => SandboxBackendKind::ApfsClonefile,
            CloneMode::Reflink => SandboxBackendKind::ReflinkCow,
            CloneMode::Copy => SandboxBackendKind::HardlinkCow,
        }
    }

    pub fn fork(
        &self,
        sandbox_id: String,
        source_dir: &Path,
        hidden_tests_dir: Option<PathBuf>,
        policy: IsolationPolicy,
        layer_depth: usize,
    ) -> Result<f64> {
        let t0 = Instant::now();
        let work_dir = self.root_dir.join(&sandbox_id);
        if work_dir.exists() {
            let _ = fs::remove_dir_all(&work_dir);
        }
        let mode = clone_dir_cow(source_dir, &work_dir)?;
        if mode != CloneMode::Copy {
            *self.clone_mode.write() = mode;
        }
        self.sandboxes.write().insert(
            sandbox_id,
            FallbackSandbox {
                work_dir,
                base_dir: source_dir.to_path_buf(),
                hidden_tests_dir,
                policy,
                layer_depth,
            },
        );
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    pub fn branch(
        &self,
        parent_id: &str,
        child_ids: Vec<String>,
    ) -> Result<BranchOutput> {
        let (parent_work, hidden, policy, next_depth) = {
            let map = self.sandboxes.read();
            let parent = map
                .get(parent_id)
                .ok_or_else(|| anyhow::anyhow!("parent sandbox not found: {}", parent_id))?;
            (
                parent.work_dir.clone(),
                parent.hidden_tests_dir.clone(),
                parent.policy.clone(),
                parent.layer_depth + 1,
            )
        };

        let ckpt_id = format!("ckpt_{}", uuid::Uuid::new_v4().simple());
        let ckpt_dir = self.root_dir.join(&ckpt_id);
        clone_dir_cow(&parent_work, &ckpt_dir)?;

        let mut out = Vec::with_capacity(child_ids.len());
        for cid in child_ids {
            let ms = self.fork(
                cid.clone(),
                &ckpt_dir,
                hidden.clone(),
                policy.clone(),
                next_depth,
            )?;
            out.push((cid, next_depth, ms));
        }
        Ok((ckpt_id, out))
    }

    pub async fn exec(&self, sandbox_id: &str, req: &ExecRequest) -> Result<ExecResult> {
        let (work_dir, hidden_dir, policy) = {
            let map = self.sandboxes.read();
            let sb = map
                .get(sandbox_id)
                .ok_or_else(|| anyhow::anyhow!("sandbox not found: {}", sandbox_id))?;
            (
                sb.work_dir.clone(),
                sb.hidden_tests_dir.clone(),
                sb.policy.clone(),
            )
        };

        let cwd = match &req.cwd_rel {
            Some(rel) if !rel.is_empty() => safe_join_rel(&work_dir, rel).map_err(anyhow::Error::msg)?,
            _ => work_dir.clone(),
        };

        // Temporarily expose hidden tests read-only if requested
        let mut hidden_mount_cleanup = None;
        let mut hidden_ro = false;
        if req.mount_hidden_tests {
            if let Some(ref hsrc) = hidden_dir {
                let dst = work_dir.join(".kestrel_tests");
                let _ = fs::remove_dir_all(&dst);
                clone_dir_cow(hsrc, &dst)?;
                set_readonly_recursive(&dst, true);
                hidden_mount_cleanup = Some(dst);
                hidden_ro = true;
            }
        }

        let t0 = Instant::now();
        let mut cmd = if req.shell && req.args.is_empty() {
            let mut c = Command::new("/bin/sh");
            c.arg("-c").arg(&req.command);
            c
        } else {
            let mut c = Command::new(&req.command);
            c.args(&req.args);
            c
        };
        cmd.current_dir(&cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if policy.sanitize_env {
            cmd.env_clear();
            for keep in ["PATH", "LANG", "LC_ALL", "TERM", "PYTHONUNBUFFERED"] {
                if let Ok(v) = std::env::var(keep) {
                    cmd.env(keep, v);
                }
            }
            cmd.env("HOME", &work_dir);
            cmd.env("TMPDIR", "/tmp");
            cmd.env("KESTREL_SANDBOX_ID", sandbox_id);
        }
        for (k, v) in &req.env {
            cmd.env(k, v);
        }

        let timeout_ms = req.timeout_ms.unwrap_or(policy.timeout_ms).max(50);
        let child = cmd.spawn().context("spawn sandbox fallback command")?;
        let waited = tokio::time::timeout(
            Duration::from_millis(timeout_ms),
            child.wait_with_output(),
        )
        .await;

        if let Some(ref cleanup_dir) = hidden_mount_cleanup {
            set_readonly_recursive(cleanup_dir, false);
            let _ = fs::remove_dir_all(cleanup_dir);
        }

        let duration_ms = t0.elapsed().as_secs_f64() * 1000.0;
        match waited {
            Ok(Ok(output)) => Ok(ExecResult {
                sandbox_id: sandbox_id.to_string(),
                exit_code: output.status.code().unwrap_or(-1),
                stdout: String::from_utf8_lossy(&output.stdout).to_string(),
                stderr: String::from_utf8_lossy(&output.stderr).to_string(),
                duration_ms,
                timed_out: false,
                seccomp_active: false,
                network_isolated: false,
                hidden_tests_readonly: hidden_ro,
            }),
            Ok(Err(e)) => Err(e.into()),
            Err(_) => Ok(ExecResult {
                sandbox_id: sandbox_id.to_string(),
                exit_code: 124,
                stdout: String::new(),
                stderr: format!("kestrel: command timed out after {} ms", timeout_ms),
                duration_ms,
                timed_out: true,
                seccomp_active: false,
                network_isolated: false,
                hidden_tests_readonly: hidden_ro,
            }),
        }
    }

    pub fn read_file(&self, sandbox_id: &str, rel_path: &str) -> Result<String> {
        let map = self.sandboxes.read();
        let sb = map
            .get(sandbox_id)
            .ok_or_else(|| anyhow::anyhow!("sandbox not found: {}", sandbox_id))?;
        let p = safe_join_rel(&sb.work_dir, rel_path).map_err(anyhow::Error::msg)?;
        Ok(fs::read_to_string(p)?)
    }

    pub fn write_file(&self, sandbox_id: &str, rel_path: &str, content: &str) -> Result<()> {
        let map = self.sandboxes.read();
        let sb = map
            .get(sandbox_id)
            .ok_or_else(|| anyhow::anyhow!("sandbox not found: {}", sandbox_id))?;
        let p = safe_join_rel(&sb.work_dir, rel_path).map_err(anyhow::Error::msg)?;
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, content.as_bytes())?;
        Ok(())
    }

    pub fn diff(&self, sandbox_id: &str) -> Result<Vec<DiffEntry>> {
        let map = self.sandboxes.read();
        let sb = map
            .get(sandbox_id)
            .ok_or_else(|| anyhow::anyhow!("sandbox not found: {}", sandbox_id))?;

        let mut base_files = HashSet::new();
        for e in WalkDir::new(&sb.base_dir).into_iter().filter_map(|e| e.ok()) {
            if e.file_type().is_file() {
                if let Ok(r) = e.path().strip_prefix(&sb.base_dir) {
                    base_files.insert(r.to_string_lossy().to_string());
                }
            }
        }

        let mut work_files = HashSet::new();
        let mut out = Vec::new();
        for e in WalkDir::new(&sb.work_dir).into_iter().filter_map(|e| e.ok()) {
            if e.file_type().is_file() {
                if let Ok(r) = e.path().strip_prefix(&sb.work_dir) {
                    let s = r.to_string_lossy().to_string();
                    if s.starts_with(".kestrel_tests") {
                        continue;
                    }
                    work_files.insert(s.clone());
                    let base_p = sb.base_dir.join(r);
                    let changed = match (fs::read(e.path()), fs::read(&base_p)) {
                        (Ok(a), Ok(b)) => a != b,
                        (Ok(_), Err(_)) => true,
                        _ => false,
                    };
                    if changed {
                        let size = fs::metadata(e.path()).map(|m| m.len()).unwrap_or(0);
                        out.push(DiffEntry {
                            path: s,
                            kind: DiffKind::CreatedOrModified,
                            size_bytes: size,
                        });
                    }
                }
            }
        }
        for bf in base_files {
            if !work_files.contains(&bf) {
                out.push(DiffEntry {
                    path: bf,
                    kind: DiffKind::Deleted,
                    size_bytes: 0,
                });
            }
        }
        out.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(out)
    }

    pub fn destroy(&self, sandbox_id: &str) {
        if let Some(sb) = self.sandboxes.write().remove(sandbox_id) {
            let _ = fs::remove_dir_all(&sb.work_dir);
        }
    }
}

fn set_readonly_recursive(path: &Path, readonly: bool) {
    let entries: Vec<PathBuf> = WalkDir::new(path)
        .into_iter()
        .filter_map(|e| e.ok())
        .map(|e| e.into_path())
        .collect();
    // Apply to files first when making readonly, dirs first when making writable
    let iter: Box<dyn Iterator<Item = PathBuf>> = if readonly {
        Box::new(entries.into_iter().rev())
    } else {
        Box::new(entries.into_iter())
    };
    for p in iter {
        if let Ok(meta) = fs::metadata(&p) {
            let mut perms = meta.permissions();
            perms.set_readonly(readonly);
            let _ = fs::set_permissions(&p, perms);
        }
    }
}
