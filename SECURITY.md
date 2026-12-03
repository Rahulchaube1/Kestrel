# Security Policy

## Sandbox Isolation Model

Kestrel executes untrusted agent-generated code inside isolated Linux kernel sandboxes with defense-in-depth:

1. **Filesystem Isolation:** Copy-on-Write Linux Kernel OverlayFS (`lowerdir` immutable snapshot, private `tmpfs` upper/work layers) with strict path-traversal rejection (`..` / absolute paths blocked).
2. **Hidden Test Immutability:** Evaluation harnesses are absent during agent tool turns and mounted strictly read-only (`MS_BIND | MS_RDONLY`) inside a per-execution private mount namespace during reward grading.
3. **Network & Process Isolation:** `CLONE_NEWNET` (fail-closed zero outbound network), `CLONE_NEWPID`, `CLONE_NEWUTS`, and `CLONE_NEWIPC`.
4. **Syscall Filtering:** Native Linux Seccomp-BPF (`PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER`) returning `EPERM` for privilege-escalation and escape syscalls (`ptrace`, `mount`, `umount2`, `pivot_root`, `unshare`, `setns`, `bpf`, `kexec_load`, `init_module`, `reboot`, `userfaultfd`, etc.).
5. **Credential Sanitization & Resource Limits:** Strips `*_KEY`, `*_TOKEN`, `*_SECRET`, `AWS_*`, `OPENAI_*`, `ANTHROPIC_*`, `HF_*`, and `GITHUB_*` variables by default; enforces `RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, and hard process-group `SIGKILL` timeouts.
6. **Multi-Tenant Cloud Option:** Use the Firecracker microVM driver (`kestrel-sandbox::firecracker`) when hardware KVM boundary isolation is required across untrusted tenants.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories at `https://github.com/Rahulchaube1/Kestrel/security/advisories/new` rather than opening a public issue. We respond within 48 hours.
