//! Firecracker microVM Snapshot-Fork Driver for multi-tenant cloud GPU clusters.
//!
//! Speaks the native Firecracker HTTP/1.1-over-Unix-Domain-Socket control API
//! (`PUT /machine-config`, `PUT /boot-source`, `PUT /drives/rootfs`, `PUT /actions`,
//! `PATCH /vm`, `PUT /snapshot/create`, `PUT /snapshot/load`) so Kestrel scales
//! seamlessly from local Linux OverlayFS namespaces to hardware-virtualized KVM microVMs.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirecrackerConfig {
    pub binary_path: PathBuf,
    pub kernel_image_path: PathBuf,
    pub rootfs_image_path: PathBuf,
    pub vcpu_count: u8,
    pub mem_size_mib: u32,
}

impl Default for FirecrackerConfig {
    fn default() -> Self {
        Self {
            binary_path: PathBuf::from("firecracker"),
            kernel_image_path: PathBuf::from("/var/lib/kestrel/vmlinux.bin"),
            rootfs_image_path: PathBuf::from("/var/lib/kestrel/rootfs.ext4"),
            vcpu_count: 2,
            mem_size_mib: 512,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirecrackerSnapshot {
    pub snapshot_path: PathBuf,
    pub mem_file_path: PathBuf,
    pub create_ms: f64,
}

/// Returns true if KVM hardware virtualization and the `firecracker` binary are available.
pub fn is_firecracker_available() -> bool {
    let kvm_ok = Path::new("/dev/kvm").exists();
    if !kvm_ok {
        return false;
    }
    Command::new("firecracker")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Minimal zero-dependency HTTP/1.1-over-Unix-Socket client for Firecracker's API socket.
pub struct FirecrackerApiClient {
    socket_path: PathBuf,
}

impl FirecrackerApiClient {
    pub fn new(socket_path: impl AsRef<Path>) -> Self {
        Self {
            socket_path: socket_path.as_ref().to_path_buf(),
        }
    }

    pub fn request(
        &self,
        method: &str,
        path: &str,
        body: &serde_json::Value,
    ) -> Result<(u16, String)> {
        let mut stream = UnixStream::connect(&self.socket_path)
            .with_context(|| format!("connect firecracker socket {}", self.socket_path.display()))?;
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        stream.set_write_timeout(Some(Duration::from_secs(10)))?;

        let payload = serde_json::to_string(body)?;
        let req = format!(
            "{} {} HTTP/1.1\r\nHost: localhost\r\nAccept: application/json\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            method,
            path,
            payload.len(),
            payload
        );
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut resp = String::new();
        stream.read_to_string(&mut resp)?;

        let status_code = resp
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(500);
        let resp_body = resp
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();

        if status_code >= 400 {
            anyhow::bail!(
                "firecracker {} {} returned HTTP {}: {}",
                method,
                path,
                status_code,
                resp_body
            );
        }
        Ok((status_code, resp_body))
    }

    /// Configure a fresh microVM and boot it.
    pub fn configure_and_boot(&self, cfg: &FirecrackerConfig) -> Result<()> {
        self.request(
            "PUT",
            "/machine-config",
            &serde_json::json!({
                "vcpu_count": cfg.vcpu_count,
                "mem_size_mib": cfg.mem_size_mib,
                "smt": false,
                "track_dirty_pages": true
            }),
        )?;
        self.request(
            "PUT",
            "/boot-source",
            &serde_json::json!({
                "kernel_image_path": cfg.kernel_image_path,
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off"
            }),
        )?;
        self.request(
            "PUT",
            "/drives/rootfs",
            &serde_json::json!({
                "drive_id": "rootfs",
                "path_on_host": cfg.rootfs_image_path,
                "is_root_device": true,
                "is_read_only": false
            }),
        )?;
        self.request(
            "PUT",
            "/actions",
            &serde_json::json!({ "action_type": "InstanceStart" }),
        )?;
        Ok(())
    }

    /// Pause microVM and capture a full memory + VM-state snapshot for instant CoW forks.
    pub fn create_snapshot(
        &self,
        snapshot_path: &Path,
        mem_file_path: &Path,
    ) -> Result<FirecrackerSnapshot> {
        let t0 = Instant::now();
        self.request("PATCH", "/vm", &serde_json::json!({ "state": "Paused" }))?;
        self.request(
            "PUT",
            "/snapshot/create",
            &serde_json::json!({
                "snapshot_type": "Full",
                "snapshot_path": snapshot_path,
                "mem_file_path": mem_file_path
            }),
        )?;
        Ok(FirecrackerSnapshot {
            snapshot_path: snapshot_path.to_path_buf(),
            mem_file_path: mem_file_path.to_path_buf(),
            create_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Restore a forked microVM from a memory + state snapshot using demand-paged CoW memory.
    pub fn restore_snapshot(&self, snap: &FirecrackerSnapshot) -> Result<f64> {
        let t0 = Instant::now();
        self.request(
            "PUT",
            "/snapshot/load",
            &serde_json::json!({
                "snapshot_path": snap.snapshot_path,
                "mem_backend": {
                    "backend_path": snap.mem_file_path,
                    "backend_type": "File"
                },
                "enable_diff_snapshots": true,
                "resume_vm": true
            }),
        )?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }
}

/// Managed Firecracker child process handle.
pub struct FirecrackerInstance {
    pub socket_path: PathBuf,
    pub child: Child,
}

impl FirecrackerInstance {
    pub fn spawn(binary: &Path, socket_path: &Path) -> Result<Self> {
        if socket_path.exists() {
            let _ = std::fs::remove_file(socket_path);
        }
        let child = Command::new(binary)
            .arg("--api-sock")
            .arg(socket_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("spawn firecracker binary {}", binary.display()))?;

        // Wait up to 2s for API socket readiness
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if socket_path.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(Self {
            socket_path: socket_path.to_path_buf(),
            child,
        })
    }

    pub fn api(&self) -> FirecrackerApiClient {
        FirecrackerApiClient::new(&self.socket_path)
    }
}

impl Drop for FirecrackerInstance {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.socket_path);
    }
}
