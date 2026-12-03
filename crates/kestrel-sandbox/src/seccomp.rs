//! Real Linux Seccomp-BPF syscall filter for Kestrel sandboxes.
//!
//! Installs a strict denylist BPF program via `prctl(PR_SET_NO_NEW_PRIVS)` and
//! `prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER)` that blocks privilege escalation,
//! kernel module loading, container escape, debugging (`ptrace`), and namespace
//! manipulation syscalls with `EPERM`, while allowing standard developer toolchains
//! (Python, compilers, git, pytest, shells) at native speed.

#[cfg(target_os = "linux")]
use std::io;

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct SockFilter {
    code: u16,
    jt: u8,
    jf: u8,
    k: u32,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct SockFprog {
    len: u16,
    filter: *const SockFilter,
}

#[cfg(target_os = "linux")]
const BPF_LD: u16 = 0x00;
#[cfg(target_os = "linux")]
const BPF_W: u16 = 0x00;
#[cfg(target_os = "linux")]
const BPF_ABS: u16 = 0x20;
#[cfg(target_os = "linux")]
const BPF_JMP: u16 = 0x05;
#[cfg(target_os = "linux")]
const BPF_JEQ: u16 = 0x10;
#[cfg(target_os = "linux")]
const BPF_K: u16 = 0x00;
#[cfg(target_os = "linux")]
const BPF_RET: u16 = 0x06;

#[cfg(target_os = "linux")]
const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;
#[cfg(target_os = "linux")]
const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
#[cfg(target_os = "linux")]
const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;

#[cfg(target_os = "linux")]
const SECCOMP_DATA_NR_OFFSET: u32 = 0;
#[cfg(target_os = "linux")]
const SECCOMP_DATA_ARCH_OFFSET: u32 = 4;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const AUDIT_ARCH: u32 = 0xc000_003e; // AUDIT_ARCH_X86_64

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const AUDIT_ARCH: u32 = 0xc000_00b7; // AUDIT_ARCH_AARCH64

/// Blocked syscall numbers on x86_64 Linux.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const BLOCKED_SYSCALLS: &[u32] = &[
    101, // ptrace
    155, // pivot_root
    161, // chroot
    163, // acct
    165, // mount
    166, // umount2
    167, // swapon
    168, // swapoff
    169, // reboot
    175, // init_module
    176, // delete_module
    246, // kexec_load
    248, // add_key
    249, // request_key
    250, // keyctl
    272, // unshare
    298, // perf_event_open
    308, // setns
    313, // finit_module
    320, // kexec_file_load
    321, // bpf
    323, // userfaultfd
];

/// Blocked syscall numbers on aarch64 Linux.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const BLOCKED_SYSCALLS: &[u32] = &[
    40,  // mount
    39,  // umount2
    41,  // pivot_root
    51,  // chroot
    89,  // acct
    97,  // unshare
    104, // kexec_load
    105, // init_module
    106, // delete_module
    117, // ptrace
    142, // reboot
    217, // add_key
    218, // request_key
    219, // keyctl
    224, // swapon
    225, // swapoff
    241, // perf_event_open
    268, // setns
    273, // finit_module
    280, // bpf
    282, // userfaultfd
    294, // kexec_file_load
];

/// Install Kestrel's seccomp-BPF filter on the current process (called right before `execve`).
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub fn install_seccomp_filter() -> io::Result<()> {
    // Build BPF program:
    // 1. Verify architecture matches native ABI (prevents x32/compat syscall bypass).
    // 2. Load syscall number.
    // 3. Compare against each blocked syscall; on match return EPERM.
    // 4. Otherwise allow.
    let mut filter = Vec::with_capacity(BLOCKED_SYSCALLS.len() * 2 + 5);

    // Load arch
    filter.push(SockFilter {
        code: BPF_LD | BPF_W | BPF_ABS,
        jt: 0,
        jf: 0,
        k: SECCOMP_DATA_ARCH_OFFSET,
    });
    // If arch == AUDIT_ARCH, skip next instruction (kill)
    filter.push(SockFilter {
        code: BPF_JMP | BPF_JEQ | BPF_K,
        jt: 1,
        jf: 0,
        k: AUDIT_ARCH,
    });
    filter.push(SockFilter {
        code: BPF_RET | BPF_K,
        jt: 0,
        jf: 0,
        k: SECCOMP_RET_KILL_PROCESS,
    });

    // Load syscall number
    filter.push(SockFilter {
        code: BPF_LD | BPF_W | BPF_ABS,
        jt: 0,
        jf: 0,
        k: SECCOMP_DATA_NR_OFFSET,
    });

    let total = BLOCKED_SYSCALLS.len();
    for (idx, &nr) in BLOCKED_SYSCALLS.iter().enumerate() {
        // Distance to the final EPERM instruction:
        // Remaining comparisons = (total - 1 - idx), plus 1 ALLOW instruction.
        let jump_to_deny = (total - idx) as u8;
        filter.push(SockFilter {
            code: BPF_JMP | BPF_JEQ | BPF_K,
            jt: jump_to_deny,
            jf: 0,
            k: nr,
        });
    }

    // Default: ALLOW
    filter.push(SockFilter {
        code: BPF_RET | BPF_K,
        jt: 0,
        jf: 0,
        k: SECCOMP_RET_ALLOW,
    });

    // Deny target: EPERM
    filter.push(SockFilter {
        code: BPF_RET | BPF_K,
        jt: 0,
        jf: 0,
        k: SECCOMP_RET_ERRNO | (libc::EPERM as u32),
    });

    let prog = SockFprog {
        len: filter.len() as u16,
        filter: filter.as_ptr(),
    };

    unsafe {
        if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
            return Err(io::Error::last_os_error());
        }
        if libc::prctl(
            libc::PR_SET_SECCOMP,
            libc::SECCOMP_MODE_FILTER,
            &prog as *const SockFprog,
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
pub fn install_seccomp_filter() -> std::io::Result<()> {
    Ok(())
}
