//! Persistent single-threaded Linux Namespace + Kernel OverlayFS Worker.
//!
//! Runs via `kestrel __ns-worker <runtime_dir>` inside an unprivileged user + mount
//! namespace (`CLONE_NEWUSER | CLONE_NEWNS`) with a private `tmpfs` backing OverlayFS
//! upper/work layers. Because it stays single-threaded and uses a `poll(2)` event
//! loop for concurrent child executions:
//! - `libc::mount("overlay", ...)` takes ~0.1–0.4 ms per sandbox fork
//! - `libc::fork()` is 100% async-signal-safe and supports dozens of parallel `exec`s
//! - Hidden evaluation tests are bind-mounted strictly read-only (`MS_RDONLY`) inside
//!   a per-exec private mount namespace so agents can never see or tamper with them
//! - Network (`CLONE_NEWNET`), PID (`CLONE_NEWPID`), UTS, IPC, rlimits, env sanitization,
//!   and seccomp-BPF are all enforced natively in the Linux kernel.

use kestrel_protocol::{
    DiffEntry, DiffKind, ExecRequest, ExecResult, IsolationPolicy, SandboxBackendKind,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Serialize, Deserialize)]
pub struct WorkerEnvelope {
    pub id: u64,
    pub cmd: WorkerCommand,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerCommand {
    Ping,
    Fork {
        sandbox_id: String,
        lowerdirs: Vec<String>,
        hidden_tests_path: Option<String>,
        policy: IsolationPolicy,
    },
    ForkBatch {
        items: Vec<ForkItem>,
    },
    FreezeAndBranch {
        parent_sandbox_id: String,
        child_ids: Vec<String>,
        keep_parent_active: bool,
    },
    Exec {
        sandbox_id: String,
        request: ExecRequest,
    },
    ReadFile {
        sandbox_id: String,
        rel_path: String,
    },
    WriteFile {
        sandbox_id: String,
        rel_path: String,
        content: String,
    },
    Diff {
        sandbox_id: String,
    },
    Destroy {
        sandbox_id: String,
    },
    Shutdown,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ForkItem {
    pub sandbox_id: String,
    pub lowerdirs: Vec<String>,
    pub hidden_tests_path: Option<String>,
    pub policy: IsolationPolicy,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WorkerReply {
    pub id: u64,
    pub ok: bool,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub payload: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ForkReplyItem {
    pub sandbox_id: String,
    pub layer_depth: usize,
    pub fork_ms: f64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BranchReplyPayload {
    pub checkpoint_layer_id: String,
    pub children: Vec<ForkReplyItem>,
    pub total_fork_ms: f64,
}

/// Sanitize a relative path inside a sandbox so `..` traversal cannot escape the workspace.
pub fn safe_join_rel(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    let mut out = root.to_path_buf();
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => out.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("invalid sandbox relative path: {}", rel));
            }
        }
    }
    Ok(out)
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use crate::seccomp::install_seccomp_filter;
    use std::ffi::CString;
    use std::io::{self, Write};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;
    use walkdir::WalkDir;

    struct ActiveSandbox {
        lowerdirs: Vec<PathBuf>,
        upperdir: PathBuf,
        workdir: PathBuf,
        mergeddir: PathBuf,
        hidden_tests_path: Option<PathBuf>,
        policy: IsolationPolicy,
    }

    struct ActiveExec {
        req_id: u64,
        sandbox_id: String,
        child_pid: libc::pid_t,
        stdout_fd: i32,
        stderr_fd: i32,
        meta_fd: i32,
        stdout_buf: Vec<u8>,
        stderr_buf: Vec<u8>,
        meta_buf: Vec<u8>,
        started_at: Instant,
        timeout: Duration,
        timed_out: bool,
        exited: bool,
        exit_code: i32,
    }

    fn cstr(s: &str) -> Result<CString, String> {
        CString::new(s).map_err(|e| format!("CString error: {}", e))
    }

    fn path_cstr(p: &Path) -> Result<CString, String> {
        CString::new(p.as_os_str().as_bytes()).map_err(|e| format!("path CString error: {}", e))
    }

    fn mount_overlay(
        lowerdirs: &[PathBuf],
        upper: &Path,
        work: &Path,
        merged: &Path,
    ) -> Result<(), String> {
        let lower_joined = lowerdirs
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect::<Vec<_>>()
            .join(":");
        let opts = format!(
            "lowerdir={},upperdir={},workdir={}",
            lower_joined,
            upper.display(),
            work.display()
        );
        let src_c = cstr("overlay")?;
        let target_c = path_cstr(merged)?;
        let fstype_c = cstr("overlay")?;
        let opts_c = cstr(&opts)?;

        let rc = unsafe {
            libc::mount(
                src_c.as_ptr(),
                target_c.as_ptr(),
                fstype_c.as_ptr(),
                0,
                opts_c.as_ptr() as *const libc::c_void,
            )
        };
        if rc != 0 {
            return Err(format!(
                "mount(overlay, {}) failed: {}",
                merged.display(),
                io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    fn umount_detached(target: &Path) {
        if let Ok(target_c) = path_cstr(target) {
            unsafe {
                libc::umount2(target_c.as_ptr(), libc::MNT_DETACH);
            }
        }
    }

    fn bind_mount_readonly(source: &Path, target: &Path) -> Result<(), String> {
        fs::create_dir_all(target)
            .map_err(|e| format!("create ro mountpoint {}: {}", target.display(), e))?;
        let src_c = path_cstr(source)?;
        let dst_c = path_cstr(target)?;

        let rc = unsafe {
            libc::mount(
                src_c.as_ptr(),
                dst_c.as_ptr(),
                std::ptr::null(),
                libc::MS_BIND | libc::MS_REC,
                std::ptr::null(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "bind mount {} -> {} failed: {}",
                source.display(),
                target.display(),
                io::Error::last_os_error()
            ));
        }

        // Preserve existing mount flags (required inside unprivileged user namespaces).
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        let existing_flags = unsafe {
            if libc::statvfs(dst_c.as_ptr(), &mut st) == 0 {
                st.f_flag
            } else {
                0
            }
        };

        let remount_flags = existing_flags | libc::MS_REMOUNT | libc::MS_BIND | libc::MS_RDONLY;
        let rc2 = unsafe {
            libc::mount(
                std::ptr::null(),
                dst_c.as_ptr(),
                std::ptr::null(),
                remount_flags,
                std::ptr::null(),
            )
        };
        if rc2 != 0 {
            return Err(format!(
                "remount ro {} failed: {}",
                target.display(),
                io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    fn setup_user_and_mount_ns(runtime_dir: &Path) -> Result<PathBuf, String> {
        let uid = unsafe { libc::geteuid() };
        let gid = unsafe { libc::getegid() };

        fs::create_dir_all(runtime_dir)
            .map_err(|e| format!("create runtime_dir {}: {}", runtime_dir.display(), e))?;

        let rc = unsafe { libc::unshare(libc::CLONE_NEWUSER | libc::CLONE_NEWNS) };
        if rc != 0 {
            return Err(format!(
                "unshare(CLONE_NEWUSER|CLONE_NEWNS) failed: {}",
                io::Error::last_os_error()
            ));
        }

        // Map current user to uid/gid 0 inside our private user namespace.
        let _ = fs::write("/proc/self/setgroups", "deny\n");
        fs::write("/proc/self/uid_map", format!("0 {} 1\n", uid))
            .map_err(|e| format!("write uid_map: {}", e))?;
        fs::write("/proc/self/gid_map", format!("0 {} 1\n", gid))
            .map_err(|e| format!("write gid_map: {}", e))?;

        // Make mounts private so nothing propagates back to host.
        let slash = cstr("/")?;
        unsafe {
            libc::mount(
                std::ptr::null(),
                slash.as_ptr(),
                std::ptr::null(),
                libc::MS_REC | libc::MS_PRIVATE,
                std::ptr::null(),
            );
        }

        // Mount a private tmpfs for all OverlayFS upperdir/workdir layers.
        // This guarantees OverlayFS works even when the host root filesystem is itself overlayfs!
        let layers_dir = runtime_dir.join("layers");
        fs::create_dir_all(&layers_dir).map_err(|e| format!("create layers dir: {}", e))?;
        let src_c = cstr("tmpfs")?;
        let dst_c = path_cstr(&layers_dir)?;
        let fs_c = cstr("tmpfs")?;
        let opts_c = cstr("size=1024m,mode=0755")?;
        let mrc = unsafe {
            libc::mount(
                src_c.as_ptr(),
                dst_c.as_ptr(),
                fs_c.as_ptr(),
                0,
                opts_c.as_ptr() as *const libc::c_void,
            )
        };
        if mrc != 0 {
            return Err(format!(
                "mount tmpfs on {} failed: {}",
                layers_dir.display(),
                io::Error::last_os_error()
            ));
        }
        Ok(layers_dir)
    }

    fn set_nonblocking(fd: i32) {
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFL);
            if flags >= 0 {
                libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }
    }

    fn is_sensitive_env_key(key: &str) -> bool {
        let up = key.to_ascii_uppercase();
        up.contains("SECRET")
            || up.contains("TOKEN")
            || up.contains("PASSWORD")
            || up.contains("PASSWD")
            || up.contains("API_KEY")
            || up.contains("APIKEY")
            || up.contains("PRIVATE_KEY")
            || up.starts_with("AWS_")
            || up.starts_with("OPENAI_")
            || up.starts_with("ANTHROPIC_")
            || up.starts_with("GEMINI_")
            || up.starts_with("GOOGLE_")
            || up.starts_with("GITHUB_")
            || up.starts_with("GH_")
            || up.starts_with("HF_")
            || up.starts_with("HUGGING_FACE")
            || up.starts_with("WANDB_")
    }

    fn apply_rlimits(policy: &IsolationPolicy) {
        unsafe {
            if policy.cpu_limit_secs > 0 {
                let lim = libc::rlimit {
                    rlim_cur: policy.cpu_limit_secs,
                    rlim_max: policy.cpu_limit_secs + 1,
                };
                libc::setrlimit(libc::RLIMIT_CPU, &lim);
            }
            if policy.max_file_size_mb > 0 {
                let bytes = policy.max_file_size_mb.saturating_mul(1024 * 1024);
                let lim = libc::rlimit {
                    rlim_cur: bytes,
                    rlim_max: bytes,
                };
                libc::setrlimit(libc::RLIMIT_FSIZE, &lim);
            }
            if policy.max_open_files > 0 {
                let lim = libc::rlimit {
                    rlim_cur: policy.max_open_files,
                    rlim_max: policy.max_open_files,
                };
                libc::setrlimit(libc::RLIMIT_NOFILE, &lim);
            }
            if policy.memory_limit_mb > 0 {
                let bytes = policy.memory_limit_mb.saturating_mul(1024 * 1024);
                let lim = libc::rlimit {
                    rlim_cur: bytes,
                    rlim_max: bytes,
                };
                libc::setrlimit(libc::RLIMIT_AS, &lim);
            }
        }
    }

    fn spawn_isolated_exec(
        req_id: u64,
        sandbox_id: &str,
        sb: &ActiveSandbox,
        req: &ExecRequest,
    ) -> Result<ActiveExec, String> {
        let mut out_pipe = [0i32; 2];
        let mut err_pipe = [0i32; 2];
        let mut meta_pipe = [0i32; 2];

        unsafe {
            if libc::pipe(out_pipe.as_mut_ptr()) != 0 {
                return Err(format!("pipe stdout failed: {}", io::Error::last_os_error()));
            }
            if libc::pipe(err_pipe.as_mut_ptr()) != 0 {
                libc::close(out_pipe[0]);
                libc::close(out_pipe[1]);
                return Err(format!("pipe stderr failed: {}", io::Error::last_os_error()));
            }
            if libc::pipe(meta_pipe.as_mut_ptr()) != 0 {
                libc::close(out_pipe[0]);
                libc::close(out_pipe[1]);
                libc::close(err_pipe[0]);
                libc::close(err_pipe[1]);
                return Err(format!("pipe meta failed: {}", io::Error::last_os_error()));
            }
        }

        let work_dir = match &req.cwd_rel {
            Some(rel) if !rel.is_empty() => safe_join_rel(&sb.mergeddir, rel)?,
            _ => sb.mergeddir.clone(),
        };

        // Pre-build command arguments and sanitized environment before fork (zero allocations in child!).
        let mut argv_c: Vec<CString> = Vec::new();
        if req.shell && req.args.is_empty() {
            argv_c.push(cstr("/bin/sh")?);
            argv_c.push(cstr("-c")?);
            argv_c.push(cstr(&req.command)?);
        } else {
            argv_c.push(cstr(&req.command)?);
            for a in &req.args {
                argv_c.push(cstr(a)?);
            }
        }
        let mut argv_ptrs: Vec<*const libc::c_char> =
            argv_c.iter().map(|s| s.as_ptr()).collect();
        argv_ptrs.push(std::ptr::null());

        let mut env_map: HashMap<String, String> = HashMap::new();
        if sb.policy.sanitize_env {
            for keep in ["PATH", "LANG", "LC_ALL", "TERM", "TZ", "PYTHONUNBUFFERED"] {
                if let Ok(v) = std::env::var(keep) {
                    env_map.insert(keep.to_string(), v);
                }
            }
            env_map
                .entry("PATH".to_string())
                .or_insert_with(|| "/usr/local/bin:/usr/bin:/bin".to_string());
        } else {
            for (k, v) in std::env::vars() {
                if !is_sensitive_env_key(&k) {
                    env_map.insert(k, v);
                }
            }
        }
        env_map.insert("HOME".to_string(), sb.mergeddir.to_string_lossy().to_string());
        env_map.insert("TMPDIR".to_string(), "/tmp".to_string());
        env_map.insert("KESTREL_SANDBOX_ID".to_string(), sandbox_id.to_string());
        for (k, v) in &req.env {
            env_map.insert(k.clone(), v.clone());
        }

        let mut env_c: Vec<CString> = Vec::with_capacity(env_map.len());
        for (k, v) in &env_map {
            env_c.push(cstr(&format!("{}={}", k, v))?);
        }
        let mut env_ptrs: Vec<*const libc::c_char> = env_c.iter().map(|s| s.as_ptr()).collect();
        env_ptrs.push(std::ptr::null());

        let work_dir_c = path_cstr(&work_dir)?;
        let hostname_str = format!(
            "kestrel-{}",
            sandbox_id.chars().take(12).collect::<String>()
        );
        let hidden_mount_target = sb.mergeddir.join(".kestrel_tests");
        let hidden_src = sb.hidden_tests_path.clone();
        let mount_hidden = req.mount_hidden_tests && hidden_src.is_some();
        let policy = sb.policy.clone();

        let pid = unsafe { libc::fork() };
        if pid < 0 {
            unsafe {
                libc::close(out_pipe[0]);
                libc::close(out_pipe[1]);
                libc::close(err_pipe[0]);
                libc::close(err_pipe[1]);
                libc::close(meta_pipe[0]);
                libc::close(meta_pipe[1]);
            }
            return Err(format!("fork() failed: {}", io::Error::last_os_error()));
        }

        if pid == 0 {
            // === CHILD PROCESS ===
            unsafe {
                libc::setsid();
                libc::close(out_pipe[0]);
                libc::close(err_pipe[0]);
                libc::close(meta_pipe[0]);
                libc::dup2(out_pipe[1], libc::STDOUT_FILENO);
                libc::dup2(err_pipe[1], libc::STDERR_FILENO);
                libc::close(out_pipe[1]);
                libc::close(err_pipe[1]);
                // Redirect stdin to /dev/null
                let devnull = libc::open(c"/dev/null".as_ptr(), libc::O_RDONLY);
                if devnull >= 0 {
                    libc::dup2(devnull, libc::STDIN_FILENO);
                    libc::close(devnull);
                }
            }

            // Per-exec mount namespace so hidden read-only mounts never leak to other turns.
            unsafe {
                libc::unshare(libc::CLONE_NEWNS);
            }

            let mut hidden_ro_ok = false;
            if mount_hidden {
                if let Some(ref hsrc) = hidden_src {
                    if bind_mount_readonly(hsrc, &hidden_mount_target).is_ok() {
                        hidden_ro_ok = true;
                    } else {
                        let msg = b"kestrel: failed to mount read-only hidden tests\n";
                        unsafe {
                            libc::write(
                                libc::STDERR_FILENO,
                                msg.as_ptr() as *const libc::c_void,
                                msg.len(),
                            );
                            libc::_exit(125);
                        }
                    }
                }
            }

            // Network isolation
            let mut net_iso_ok = false;
            if policy.isolate_network && unsafe { libc::unshare(libc::CLONE_NEWNET) } == 0 {
                net_iso_ok = true;
            }

            // UTS & IPC isolation
            unsafe {
                if libc::unshare(libc::CLONE_NEWUTS | libc::CLONE_NEWIPC) == 0 {
                    let h = hostname_str.as_bytes();
                    libc::sethostname(h.as_ptr() as *const libc::c_char, h.len());
                }
            }

            // PID isolation via grandchild so sandbox process is PID 1 in its own PID namespace.
            if policy.isolate_pid && unsafe { libc::unshare(libc::CLONE_NEWPID) } == 0 {
                let gpid = unsafe { libc::fork() };
                if gpid > 0 {
                    // Close meta pipe in intermediate reaper
                    unsafe { libc::close(meta_pipe[1]) };
                    let mut status: libc::c_int = 0;
                    loop {
                        let w = unsafe { libc::waitpid(gpid, &mut status, 0) };
                        if w == gpid || (w < 0 && io::Error::last_os_error().raw_os_error() != Some(libc::EINTR)) {
                            break;
                        }
                    }
                    let code = if libc::WIFEXITED(status) {
                        libc::WEXITSTATUS(status)
                    } else if libc::WIFSIGNALED(status) {
                        128 + libc::WTERMSIG(status)
                    } else {
                        1
                    };
                    unsafe { libc::_exit(code) };
                }
            }

            // Change directory into sandbox workspace
            if unsafe { libc::chdir(work_dir_c.as_ptr()) } != 0 {
                let msg = b"kestrel: chdir into sandbox workspace failed\n";
                unsafe {
                    libc::write(
                        libc::STDERR_FILENO,
                        msg.as_ptr() as *const libc::c_void,
                        msg.len(),
                    );
                    libc::_exit(126);
                }
            }

            // Resource limits
            apply_rlimits(&policy);

            // Install Seccomp-BPF filter right before exec
            let seccomp_ok = if policy.enable_seccomp {
                install_seccomp_filter().is_ok()
            } else {
                false
            };

            // Report kernel isolation flags back to ns_worker via meta_pipe
            let meta_bytes = [
                if seccomp_ok { b'1' } else { b'0' },
                if net_iso_ok { b'1' } else { b'0' },
                if hidden_ro_ok { b'1' } else { b'0' },
            ];
            unsafe {
                libc::write(
                    meta_pipe[1],
                    meta_bytes.as_ptr() as *const libc::c_void,
                    meta_bytes.len(),
                );
                libc::close(meta_pipe[1]);
            }

            // Exec target binary directly (with sanitized environment)
            unsafe {
                // Use execvpe on Linux so PATH lookup works with sanitized envp!
                libc::execvpe(argv_ptrs[0], argv_ptrs.as_ptr(), env_ptrs.as_ptr());
                let msg = b"kestrel: execvpe failed\n";
                libc::write(
                    libc::STDERR_FILENO,
                    msg.as_ptr() as *const libc::c_void,
                    msg.len(),
                );
                libc::_exit(127);
            }
        }

        // === PARENT (ns_worker) ===
        unsafe {
            libc::close(out_pipe[1]);
            libc::close(err_pipe[1]);
            libc::close(meta_pipe[1]);
        }
        set_nonblocking(out_pipe[0]);
        set_nonblocking(err_pipe[0]);
        set_nonblocking(meta_pipe[0]);

        let timeout_ms = req.timeout_ms.unwrap_or(sb.policy.timeout_ms).max(50);
        Ok(ActiveExec {
            req_id,
            sandbox_id: sandbox_id.to_string(),
            child_pid: pid,
            stdout_fd: out_pipe[0],
            stderr_fd: err_pipe[0],
            meta_fd: meta_pipe[0],
            stdout_buf: Vec::with_capacity(4096),
            stderr_buf: Vec::with_capacity(1024),
            meta_buf: Vec::with_capacity(8),
            started_at: Instant::now(),
            timeout: Duration::from_millis(timeout_ms),
            timed_out: false,
            exited: false,
            exit_code: -1,
        })
    }

    fn drain_fd(fd: &mut i32, buf: &mut Vec<u8>, max_bytes: usize) {
        if *fd < 0 {
            return;
        }
        let mut tmp = [0u8; 8192];
        loop {
            let n = unsafe { libc::read(*fd, tmp.as_mut_ptr() as *mut libc::c_void, tmp.len()) };
            if n > 0 {
                let take = (n as usize).min(max_bytes.saturating_sub(buf.len()));
                if take > 0 {
                    buf.extend_from_slice(&tmp[..take]);
                }
            } else if n == 0 {
                unsafe { libc::close(*fd) };
                *fd = -1;
                break;
            } else {
                let err = io::Error::last_os_error().raw_os_error();
                if err == Some(libc::EAGAIN) || err == Some(libc::EWOULDBLOCK) {
                    break;
                }
                if err == Some(libc::EINTR) {
                    continue;
                }
                unsafe { libc::close(*fd) };
                *fd = -1;
                break;
            }
        }
    }

    fn write_reply(reply: &WorkerReply) {
        if let Ok(mut line) = serde_json::to_string(reply) {
            line.push('\n');
            let stdout = io::stdout();
            let mut lock = stdout.lock();
            let _ = lock.write_all(line.as_bytes());
            let _ = lock.flush();
        }
    }

    fn compute_upperdir_diff(upperdir: &Path) -> Vec<DiffEntry> {
        let mut entries = Vec::new();
        for entry in WalkDir::new(upperdir).follow_links(false).into_iter().filter_map(|e| e.ok()) {
            let rel = match entry.path().strip_prefix(upperdir) {
                Ok(r) if !r.as_os_str().is_empty() => r,
                _ => continue,
            };
            let rel_str = rel.to_string_lossy().to_string();
            if rel_str == ".kestrel_tests" || rel_str.starts_with(".kestrel_tests/") {
                continue;
            }
            if let Ok(meta) = fs::symlink_metadata(entry.path()) {
                let mode = meta.mode();
                let ftype = mode & libc::S_IFMT;
                if ftype == libc::S_IFCHR && meta.rdev() == 0 {
                    // OverlayFS whiteout (char device 0/0) marks a deleted file!
                    entries.push(DiffEntry {
                        path: rel_str,
                        kind: DiffKind::Deleted,
                        size_bytes: 0,
                    });
                } else if meta.is_file() || meta.file_type().is_symlink() {
                    entries.push(DiffEntry {
                        path: rel_str,
                        kind: DiffKind::CreatedOrModified,
                        size_bytes: meta.len(),
                    });
                }
            }
        }
        entries.sort_by(|a, b| a.path.cmp(&b.path));
        entries
    }

    fn do_fork_one(
        layers_dir: &Path,
        sandboxes: &mut HashMap<String, ActiveSandbox>,
        sandbox_id: String,
        lowerdirs: Vec<String>,
        hidden_tests_path: Option<String>,
        policy: IsolationPolicy,
    ) -> Result<ForkReplyItem, String> {
        let t0 = Instant::now();
        let sb_dir = layers_dir.join(&sandbox_id);
        let upper = sb_dir.join("upper");
        let work = sb_dir.join("work");
        let merged = sb_dir.join("merged");
        fs::create_dir_all(&upper).map_err(|e| format!("mkdir upper: {}", e))?;
        fs::create_dir_all(&work).map_err(|e| format!("mkdir work: {}", e))?;
        fs::create_dir_all(&merged).map_err(|e| format!("mkdir merged: {}", e))?;

        let lower_paths: Vec<PathBuf> = lowerdirs.into_iter().map(PathBuf::from).collect();
        mount_overlay(&lower_paths, &upper, &work, &merged)?;

        let layer_depth = lower_paths.len();
        sandboxes.insert(
            sandbox_id.clone(),
            ActiveSandbox {
                lowerdirs: lower_paths,
                upperdir: upper,
                workdir: work,
                mergeddir: merged,
                hidden_tests_path: hidden_tests_path.map(PathBuf::from),
                policy,
            },
        );
        Ok(ForkReplyItem {
            sandbox_id,
            layer_depth,
            fork_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn run_ns_worker_linux(runtime_dir: &Path) -> Result<(), String> {
        let layers_dir = setup_user_and_mount_ns(runtime_dir)?;
        set_nonblocking(libc::STDIN_FILENO);

        let mut sandboxes: HashMap<String, ActiveSandbox> = HashMap::new();
        let mut active_execs: Vec<ActiveExec> = Vec::new();
        let mut stdin_buf: Vec<u8> = Vec::with_capacity(8192);
        let mut stdin_eof = false;
        let mut ckpt_counter: u64 = 0;

        // Announce readiness with a single handshake line.
        write_reply(&WorkerReply {
            id: 0,
            ok: true,
            error: None,
            payload: serde_json::json!({
                "ready": true,
                "backend": SandboxBackendKind::OverlayFsKernel,
                "layers_dir": layers_dir.to_string_lossy(),
            }),
        });

        let mut running = true;
        while running || !active_execs.is_empty() {
            let mut fds: Vec<libc::pollfd> = Vec::with_capacity(1 + active_execs.len() * 3);
            if !stdin_eof && running {
                fds.push(libc::pollfd {
                    fd: libc::STDIN_FILENO,
                    events: libc::POLLIN,
                    revents: 0,
                });
            }
            for ex in &active_execs {
                if ex.stdout_fd >= 0 {
                    fds.push(libc::pollfd {
                        fd: ex.stdout_fd,
                        events: libc::POLLIN,
                        revents: 0,
                    });
                }
                if ex.stderr_fd >= 0 {
                    fds.push(libc::pollfd {
                        fd: ex.stderr_fd,
                        events: libc::POLLIN,
                        revents: 0,
                    });
                }
                if ex.meta_fd >= 0 {
                    fds.push(libc::pollfd {
                        fd: ex.meta_fd,
                        events: libc::POLLIN,
                        revents: 0,
                    });
                }
            }

            let timeout_ms = if active_execs.is_empty() { 100 } else { 5 };
            unsafe {
                libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, timeout_ms);
            }

            // 1. Read incoming commands from stdin
            if !stdin_eof && running {
                let mut tmp = [0u8; 8192];
                loop {
                    let n = unsafe {
                        libc::read(
                            libc::STDIN_FILENO,
                            tmp.as_mut_ptr() as *mut libc::c_void,
                            tmp.len(),
                        )
                    };
                    if n > 0 {
                        stdin_buf.extend_from_slice(&tmp[..n as usize]);
                    } else if n == 0 {
                        stdin_eof = true;
                        running = false;
                        break;
                    } else {
                        let e = io::Error::last_os_error().raw_os_error();
                        if e == Some(libc::EAGAIN) || e == Some(libc::EWOULDBLOCK) {
                            break;
                        }
                        if e == Some(libc::EINTR) {
                            continue;
                        }
                        stdin_eof = true;
                        running = false;
                        break;
                    }
                }

                // Process complete JSON lines
                while let Some(pos) = stdin_buf.iter().position(|&b| b == b'\n') {
                    let line_bytes: Vec<u8> = stdin_buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&line_bytes);
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let env: WorkerEnvelope = match serde_json::from_str(trimmed) {
                        Ok(v) => v,
                        Err(e) => {
                            write_reply(&WorkerReply {
                                id: 0,
                                ok: false,
                                error: Some(format!("malformed worker command: {}", e)),
                                payload: serde_json::Value::Null,
                            });
                            continue;
                        }
                    };

                    match env.cmd {
                        WorkerCommand::Ping => {
                            write_reply(&WorkerReply {
                                id: env.id,
                                ok: true,
                                error: None,
                                payload: serde_json::json!({"pong": true}),
                            });
                        }
                        WorkerCommand::Shutdown => {
                            running = false;
                            write_reply(&WorkerReply {
                                id: env.id,
                                ok: true,
                                error: None,
                                payload: serde_json::json!({"shutdown": true}),
                            });
                        }
                        WorkerCommand::Fork {
                            sandbox_id,
                            lowerdirs,
                            hidden_tests_path,
                            policy,
                        } => match do_fork_one(
                            &layers_dir,
                            &mut sandboxes,
                            sandbox_id,
                            lowerdirs,
                            hidden_tests_path,
                            policy,
                        ) {
                            Ok(item) => write_reply(&WorkerReply {
                                id: env.id,
                                ok: true,
                                error: None,
                                payload: serde_json::to_value(item).unwrap_or_default(),
                            }),
                            Err(e) => write_reply(&WorkerReply {
                                id: env.id,
                                ok: false,
                                error: Some(e),
                                payload: serde_json::Value::Null,
                            }),
                        },
                        WorkerCommand::ForkBatch { items } => {
                            let mut results = Vec::with_capacity(items.len());
                            let mut err_opt = None;
                            for it in items {
                                match do_fork_one(
                                    &layers_dir,
                                    &mut sandboxes,
                                    it.sandbox_id,
                                    it.lowerdirs,
                                    it.hidden_tests_path,
                                    it.policy,
                                ) {
                                    Ok(r) => results.push(r),
                                    Err(e) => {
                                        err_opt = Some(e);
                                        break;
                                    }
                                }
                            }
                            if let Some(e) = err_opt {
                                write_reply(&WorkerReply {
                                    id: env.id,
                                    ok: false,
                                    error: Some(e),
                                    payload: serde_json::Value::Null,
                                });
                            } else {
                                write_reply(&WorkerReply {
                                    id: env.id,
                                    ok: true,
                                    error: None,
                                    payload: serde_json::to_value(results).unwrap_or_default(),
                                });
                            }
                        }
                        WorkerCommand::FreezeAndBranch {
                            parent_sandbox_id,
                            child_ids,
                            keep_parent_active,
                        } => {
                            let t0 = Instant::now();
                            match sandboxes.remove(&parent_sandbox_id) {
                                None => write_reply(&WorkerReply {
                                    id: env.id,
                                    ok: false,
                                    error: Some(format!(
                                        "parent sandbox not found: {}",
                                        parent_sandbox_id
                                    )),
                                    payload: serde_json::Value::Null,
                                }),
                                Some(parent) => {
                                    // Freeze parent: unmount merged so parent.upperdir is immutable!
                                    umount_detached(&parent.mergeddir);
                                    ckpt_counter += 1;
                                    let ckpt_id = format!("ckpt_{}_{}", parent_sandbox_id, ckpt_counter);
                                    let mut stacked_lowers = Vec::with_capacity(parent.lowerdirs.len() + 1);
                                    stacked_lowers.push(parent.upperdir.clone());
                                    stacked_lowers.extend(parent.lowerdirs.clone());

                                    let lower_strs: Vec<String> = stacked_lowers
                                        .iter()
                                        .map(|p| p.to_string_lossy().to_string())
                                        .collect();
                                    let hidden_str = parent
                                        .hidden_tests_path
                                        .as_ref()
                                        .map(|p| p.to_string_lossy().to_string());

                                    // Optionally keep parent active on a fresh upper layer on top of frozen checkpoint
                                    let mut parent_err = None;
                                    if keep_parent_active {
                                        let gen_dir = layers_dir.join(format!("{}_gen{}", parent_sandbox_id, ckpt_counter));
                                        let new_upper = gen_dir.join("upper");
                                        let new_work = gen_dir.join("work");
                                        let new_merged = parent.mergeddir.clone();
                                        if let Err(e) = fs::create_dir_all(&new_upper)
                                            .and_then(|_| fs::create_dir_all(&new_work))
                                            .map_err(|e| e.to_string())
                                            .and_then(|_| {
                                                mount_overlay(
                                                    &stacked_lowers,
                                                    &new_upper,
                                                    &new_work,
                                                    &new_merged,
                                                )
                                            })
                                        {
                                            parent_err = Some(e);
                                        } else {
                                            sandboxes.insert(
                                                parent_sandbox_id.clone(),
                                                ActiveSandbox {
                                                    lowerdirs: stacked_lowers.clone(),
                                                    upperdir: new_upper,
                                                    workdir: new_work,
                                                    mergeddir: new_merged,
                                                    hidden_tests_path: parent.hidden_tests_path.clone(),
                                                    policy: parent.policy.clone(),
                                                },
                                            );
                                        }
                                    }

                                    let mut children = Vec::with_capacity(child_ids.len());
                                    let mut branch_err = parent_err;
                                    if branch_err.is_none() {
                                        for cid in child_ids {
                                            match do_fork_one(
                                                &layers_dir,
                                                &mut sandboxes,
                                                cid,
                                                lower_strs.clone(),
                                                hidden_str.clone(),
                                                parent.policy.clone(),
                                            ) {
                                                Ok(item) => children.push(item),
                                                Err(e) => {
                                                    branch_err = Some(e);
                                                    break;
                                                }
                                            }
                                        }
                                    }

                                    if let Some(e) = branch_err {
                                        write_reply(&WorkerReply {
                                            id: env.id,
                                            ok: false,
                                            error: Some(e),
                                            payload: serde_json::Value::Null,
                                        });
                                    } else {
                                        let payload = BranchReplyPayload {
                                            checkpoint_layer_id: ckpt_id,
                                            children,
                                            total_fork_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        };
                                        write_reply(&WorkerReply {
                                            id: env.id,
                                            ok: true,
                                            error: None,
                                            payload: serde_json::to_value(payload).unwrap_or_default(),
                                        });
                                    }
                                }
                            }
                        }
                        WorkerCommand::Exec {
                            sandbox_id,
                            request,
                        } => match sandboxes.get(&sandbox_id) {
                            None => write_reply(&WorkerReply {
                                id: env.id,
                                ok: false,
                                error: Some(format!("sandbox not found: {}", sandbox_id)),
                                payload: serde_json::Value::Null,
                            }),
                            Some(sb) => match spawn_isolated_exec(env.id, &sandbox_id, sb, &request) {
                                Ok(ex) => active_execs.push(ex),
                                Err(e) => write_reply(&WorkerReply {
                                    id: env.id,
                                    ok: false,
                                    error: Some(e),
                                    payload: serde_json::Value::Null,
                                }),
                            },
                        },
                        WorkerCommand::ReadFile {
                            sandbox_id,
                            rel_path,
                        } => match sandboxes.get(&sandbox_id) {
                            None => write_reply(&WorkerReply {
                                id: env.id,
                                ok: false,
                                error: Some(format!("sandbox not found: {}", sandbox_id)),
                                payload: serde_json::Value::Null,
                            }),
                            Some(sb) => match safe_join_rel(&sb.mergeddir, &rel_path)
                                .and_then(|p| fs::read_to_string(&p).map_err(|e| e.to_string()))
                            {
                                Ok(content) => write_reply(&WorkerReply {
                                    id: env.id,
                                    ok: true,
                                    error: None,
                                    payload: serde_json::json!({
                                        "rel_path": rel_path,
                                        "bytes": content.len(),
                                        "content": content,
                                    }),
                                }),
                                Err(e) => write_reply(&WorkerReply {
                                    id: env.id,
                                    ok: false,
                                    error: Some(e),
                                    payload: serde_json::Value::Null,
                                }),
                            },
                        },
                        WorkerCommand::WriteFile {
                            sandbox_id,
                            rel_path,
                            content,
                        } => match sandboxes.get(&sandbox_id) {
                            None => write_reply(&WorkerReply {
                                id: env.id,
                                ok: false,
                                error: Some(format!("sandbox not found: {}", sandbox_id)),
                                payload: serde_json::Value::Null,
                            }),
                            Some(sb) => {
                                let res = safe_join_rel(&sb.mergeddir, &rel_path).and_then(|p| {
                                    if let Some(parent) = p.parent() {
                                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                                    }
                                    fs::write(&p, content.as_bytes()).map_err(|e| e.to_string())
                                });
                                match res {
                                    Ok(()) => write_reply(&WorkerReply {
                                        id: env.id,
                                        ok: true,
                                        error: None,
                                        payload: serde_json::json!({"written": true}),
                                    }),
                                    Err(e) => write_reply(&WorkerReply {
                                        id: env.id,
                                        ok: false,
                                        error: Some(e),
                                        payload: serde_json::Value::Null,
                                    }),
                                }
                            }
                        },
                        WorkerCommand::Diff { sandbox_id } => match sandboxes.get(&sandbox_id) {
                            None => write_reply(&WorkerReply {
                                id: env.id,
                                ok: false,
                                error: Some(format!("sandbox not found: {}", sandbox_id)),
                                payload: serde_json::Value::Null,
                            }),
                            Some(sb) => {
                                let entries = compute_upperdir_diff(&sb.upperdir);
                                write_reply(&WorkerReply {
                                    id: env.id,
                                    ok: true,
                                    error: None,
                                    payload: serde_json::to_value(entries).unwrap_or_default(),
                                });
                            }
                        },
                        WorkerCommand::Destroy { sandbox_id } => {
                            if let Some(sb) = sandboxes.remove(&sandbox_id) {
                                umount_detached(&sb.mergeddir);
                                let _ = fs::remove_dir_all(&sb.workdir);
                                let _ = fs::remove_dir_all(&sb.mergeddir);
                            }
                            write_reply(&WorkerReply {
                                id: env.id,
                                ok: true,
                                error: None,
                                payload: serde_json::json!({"destroyed": true}),
                            });
                        }
                    }
                }
            }

            // 2. Service all active concurrent Exec children (drain pipes, enforce timeouts, reap)
            let mut completed_indices = Vec::new();
            for (idx, ex) in active_execs.iter_mut().enumerate() {
                drain_fd(&mut ex.stdout_fd, &mut ex.stdout_buf, 1024 * 1024);
                drain_fd(&mut ex.stderr_fd, &mut ex.stderr_buf, 1024 * 1024);
                drain_fd(&mut ex.meta_fd, &mut ex.meta_buf, 16);

                if !ex.exited && !ex.timed_out && ex.started_at.elapsed() >= ex.timeout {
                    ex.timed_out = true;
                    unsafe {
                        libc::kill(-ex.child_pid, libc::SIGKILL);
                        libc::kill(ex.child_pid, libc::SIGKILL);
                    }
                }

                if !ex.exited {
                    let mut status: libc::c_int = 0;
                    let w = unsafe { libc::waitpid(ex.child_pid, &mut status, libc::WNOHANG) };
                    if w == ex.child_pid {
                        ex.exited = true;
                        ex.exit_code = if libc::WIFEXITED(status) {
                            libc::WEXITSTATUS(status)
                        } else if libc::WIFSIGNALED(status) {
                            128 + libc::WTERMSIG(status)
                        } else {
                            -1
                        };
                    }
                }

                if ex.exited {
                    drain_fd(&mut ex.stdout_fd, &mut ex.stdout_buf, 1024 * 1024);
                    drain_fd(&mut ex.stderr_fd, &mut ex.stderr_buf, 1024 * 1024);
                    drain_fd(&mut ex.meta_fd, &mut ex.meta_buf, 16);
                    if ex.stdout_fd < 0 && ex.stderr_fd < 0 {
                        completed_indices.push(idx);
                    } else if ex.started_at.elapsed() >= ex.timeout + Duration::from_millis(250) {
                        // Force-close lingering inherited FDs after timeout
                        unsafe {
                            if ex.stdout_fd >= 0 {
                                libc::close(ex.stdout_fd);
                                ex.stdout_fd = -1;
                            }
                            if ex.stderr_fd >= 0 {
                                libc::close(ex.stderr_fd);
                                ex.stderr_fd = -1;
                            }
                            if ex.meta_fd >= 0 {
                                libc::close(ex.meta_fd);
                                ex.meta_fd = -1;
                            }
                        }
                        completed_indices.push(idx);
                    }
                }
            }

            // Emit completed Exec replies in reverse index order to safely swap/remove
            for idx in completed_indices.into_iter().rev() {
                let ex = active_execs.swap_remove(idx);
                let seccomp_active = ex.meta_buf.first().copied() == Some(b'1');
                let network_isolated = ex.meta_buf.get(1).copied() == Some(b'1');
                let hidden_tests_readonly = ex.meta_buf.get(2).copied() == Some(b'1');
                let res = ExecResult {
                    sandbox_id: ex.sandbox_id,
                    exit_code: if ex.timed_out { 124 } else { ex.exit_code },
                    stdout: String::from_utf8_lossy(&ex.stdout_buf).to_string(),
                    stderr: String::from_utf8_lossy(&ex.stderr_buf).to_string(),
                    duration_ms: ex.started_at.elapsed().as_secs_f64() * 1000.0,
                    timed_out: ex.timed_out,
                    seccomp_active,
                    network_isolated,
                    hidden_tests_readonly,
                };
                write_reply(&WorkerReply {
                    id: ex.req_id,
                    ok: true,
                    error: None,
                    payload: serde_json::to_value(res).unwrap_or_default(),
                });
            }
        }

        // Clean unmount on shutdown
        for (_, sb) in sandboxes.drain() {
            umount_detached(&sb.mergeddir);
        }
        Ok(())
    }
}

/// Entrypoint for `kestrel __ns-worker <runtime_dir>`.
/// Must be called from a single-threaded process BEFORE creating any async runtime.
pub fn run_ns_worker_entrypoint(runtime_dir: &Path) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    {
        linux_impl::run_ns_worker_linux(runtime_dir)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = runtime_dir;
        Err("Linux kernel OverlayFS ns-worker is only supported on Linux".to_string())
    }
}
