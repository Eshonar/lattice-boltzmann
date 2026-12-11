//! NUMA nodes of the host (Linux): the CPUs of a node, binding the calling thread to a node, and
//! asking that the pages of a buffer live on a node. A CPU device of the pool on a node
//! (`devices.cpu_nodes`) runs its passes on the CPUs of that node and keeps its fields in the
//! memory of that node (`docs/spec/amr_pool.md` 14.53).
//!
//! The threads that a thread starts inherit its CPUs and its memory policy (Linux), so a
//! device's step thread binds itself and the threads of its passes follow.
//!
//! On other systems, and on Linux targets other than x86-64 and AArch64, every function
//! reports [`io::ErrorKind::Unsupported`]. A container with the default seccomp profile of
//! Docker refuses the memory policy calls (`EPERM`) unless it has `CAP_SYS_NICE`; the CPUs
//! can be bound there all the same.

use std::io;

/// Slices shorter than this are left where they are: a buffer that small may share its pages
/// with other allocations.
pub const MIN_BIND_BYTES: usize = 64 << 10;

/// The CPU numbers of a list in the kernel's format (`0-3,8,10-11`), in increasing order
/// without repeats; `None` for a malformed list. An empty string is an empty list.
pub fn parse_cpu_list(s: &str) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.trim().is_empty()) {
        let part = part.trim();
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (
                a.trim().parse::<usize>().ok()?,
                b.trim().parse::<usize>().ok()?,
            ),
            None => {
                let v = part.parse::<usize>().ok()?;
                (v, v)
            }
        };
        if b < a {
            return None;
        }
        out.extend(a..=b);
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}

/// The NUMA nodes of the host that are online.
pub fn nodes() -> io::Result<Vec<u32>> {
    sys::nodes()
}

/// The CPUs of NUMA node `node` that this process may run on (its CPUs at the time of the
/// first call, from `/proc/self/status`), in increasing order. An error when the node does not
/// exist or none of its CPUs is allowed.
pub fn node_cpus(node: u32) -> io::Result<Vec<usize>> {
    sys::node_cpus(node)
}

/// The binding of a thread to a node; dropping it gives the thread back the CPUs it had and the
/// default memory policy.
#[must_use = "the thread is unbound when the binding drops"]
pub struct ThreadBinding {
    #[cfg_attr(
        not(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )),
        allow(dead_code)
    )]
    before: Vec<u64>,
    #[cfg_attr(
        not(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )),
        allow(dead_code)
    )]
    policy: bool,
}

impl ThreadBinding {
    /// Whether the memory policy of the thread was set too (it is not in a container without
    /// `CAP_SYS_NICE`).
    pub fn memory(&self) -> bool {
        self.policy
    }
}

impl Drop for ThreadBinding {
    fn drop(&mut self) {
        sys::unbind(self);
    }
}

/// Binds the calling thread to the CPUs of `node` ([`node_cpus`]) and asks that its new pages
/// live there (preferred, not required: a full node gives pages of another). Fails when the
/// CPUs cannot be bound; a memory policy the system refuses only shows in
/// [`ThreadBinding::memory`].
pub fn bind_thread(node: u32) -> io::Result<ThreadBinding> {
    sys::bind_thread(node)
}

/// Asks that the pages of `data` live on `node`, moving those that are elsewhere (preferred,
/// not required). Only the whole pages inside the slice are bound; a slice under
/// [`MIN_BIND_BYTES`] is left alone.
pub fn prefer_node<T>(data: &[T], node: u32) -> io::Result<()> {
    let bytes = std::mem::size_of_val(data);
    if bytes < MIN_BIND_BYTES {
        return Ok(());
    }
    sys::prefer(data.as_ptr() as usize, bytes, node)
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod sys {
    use std::io;
    use std::sync::OnceLock;

    use super::{ThreadBinding, parse_cpu_list};

    unsafe extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
        fn sysconf(name: i32) -> i64;
        fn syscall(number: i64, ...) -> i64;
    }

    #[cfg(target_arch = "x86_64")]
    const SYS_MBIND: i64 = 237;
    #[cfg(target_arch = "x86_64")]
    const SYS_SET_MEMPOLICY: i64 = 238;
    #[cfg(target_arch = "aarch64")]
    const SYS_MBIND: i64 = 235;
    #[cfg(target_arch = "aarch64")]
    const SYS_SET_MEMPOLICY: i64 = 237;

    const MPOL_DEFAULT: i64 = 0;
    const MPOL_PREFERRED: i64 = 1;
    const MPOL_MF_MOVE: i64 = 1 << 1;
    const SC_PAGESIZE: i32 = 30;

    fn read(path: &str) -> io::Result<String> {
        std::fs::read_to_string(path)
    }

    fn malformed(what: &str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, format!("malformed {what}"))
    }

    pub(super) fn nodes() -> io::Result<Vec<u32>> {
        let list = read("/sys/devices/system/node/online")?;
        let v =
            parse_cpu_list(&list).ok_or_else(|| malformed("/sys/devices/system/node/online"))?;
        Ok(v.into_iter().map(|n| n as u32).collect())
    }

    /// The CPUs this process may run on, read once.
    fn allowed() -> &'static io::Result<Vec<usize>> {
        static ALLOWED: OnceLock<io::Result<Vec<usize>>> = OnceLock::new();
        ALLOWED.get_or_init(|| {
            let status = read("/proc/self/status")?;
            let line = status
                .lines()
                .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
                .ok_or_else(|| malformed("/proc/self/status (no Cpus_allowed_list)"))?;
            parse_cpu_list(line).ok_or_else(|| malformed("Cpus_allowed_list"))
        })
    }

    pub(super) fn node_cpus(node: u32) -> io::Result<Vec<usize>> {
        let path = format!("/sys/devices/system/node/node{node}/cpulist");
        let list = read(&path).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("NUMA node {node} is not a node of this machine ({path}: {e})"),
            )
        })?;
        let cpus = parse_cpu_list(&list).ok_or_else(|| malformed(&path))?;
        let allowed = match allowed() {
            Ok(a) => a,
            Err(e) => return Err(io::Error::new(e.kind(), e.to_string())),
        };
        let mine: Vec<usize> = cpus
            .into_iter()
            .filter(|c| allowed.binary_search(c).is_ok())
            .collect();
        if mine.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("NUMA node {node} has no CPU this process may run on"),
            ));
        }
        Ok(mine)
    }

    /// The affinity mask of the calling thread, in as many 64-bit words as the kernel wants.
    fn affinity() -> io::Result<Vec<u64>> {
        let mut words = 16usize;
        loop {
            let mut mask = vec![0u64; words];
            // SAFETY: the mask has `words * 8` writable bytes.
            if unsafe { sched_getaffinity(0, words * 8, mask.as_mut_ptr()) } == 0 {
                return Ok(mask);
            }
            let e = io::Error::last_os_error();
            if e.raw_os_error() == Some(22) && words < 1 << 12 {
                words *= 2;
                continue;
            }
            return Err(e);
        }
    }

    fn set_affinity(mask: &[u64]) -> io::Result<()> {
        // SAFETY: the mask has `mask.len() * 8` readable bytes.
        if unsafe { sched_setaffinity(0, mask.len() * 8, mask.as_ptr()) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// The node mask of `node` and the `maxnode` argument that goes with it (the kernel reads
    /// `maxnode - 1` bits).
    fn node_mask(node: u32) -> (Vec<u64>, i64) {
        let words = node as usize / 64 + 1;
        let mut mask = vec![0u64; words];
        mask[node as usize / 64] |= 1 << (node % 64);
        (mask, (words * 64 + 1) as i64)
    }

    pub(super) fn bind_thread(node: u32) -> io::Result<ThreadBinding> {
        let cpus = node_cpus(node)?;
        let before = affinity()?;
        let words = before.len().max(cpus.last().map_or(0, |c| c / 64 + 1));
        let mut mask = vec![0u64; words];
        for c in cpus {
            mask[c / 64] |= 1 << (c % 64);
        }
        set_affinity(&mask)?;
        let (nodes, maxnode) = node_mask(node);
        // SAFETY: set_mempolicy(mode, nodemask, maxnode) reads `maxnode - 1` bits of the mask.
        let policy =
            unsafe { syscall(SYS_SET_MEMPOLICY, MPOL_PREFERRED, nodes.as_ptr(), maxnode) } == 0;
        Ok(ThreadBinding { before, policy })
    }

    pub(super) fn unbind(b: &ThreadBinding) {
        let _ = set_affinity(&b.before);
        if b.policy {
            // SAFETY: MPOL_DEFAULT takes no node mask.
            unsafe {
                syscall(
                    SYS_SET_MEMPOLICY,
                    MPOL_DEFAULT,
                    std::ptr::null::<u64>(),
                    0i64,
                )
            };
        }
    }

    pub(super) fn prefer(addr: usize, bytes: usize, node: u32) -> io::Result<()> {
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { sysconf(SC_PAGESIZE) }.max(4096) as usize;
        let start = addr.div_ceil(page) * page;
        let end = (addr + bytes) / page * page;
        if end <= start {
            return Ok(());
        }
        let (nodes, maxnode) = node_mask(node);
        // SAFETY: mbind(addr, len, mode, nodemask, maxnode, flags) on whole pages of a live
        // allocation of this process; it changes where the pages live, not their contents.
        let r = unsafe {
            syscall(
                SYS_MBIND,
                start as i64,
                (end - start) as i64,
                MPOL_PREFERRED,
                nodes.as_ptr(),
                maxnode,
                MPOL_MF_MOVE,
            )
        };
        if r == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod sys {
    use std::io;

    use super::ThreadBinding;

    fn unsupported() -> io::Error {
        io::Error::new(
            io::ErrorKind::Unsupported,
            "NUMA nodes are supported on Linux (x86-64, AArch64) only",
        )
    }

    pub(super) fn nodes() -> io::Result<Vec<u32>> {
        Err(unsupported())
    }

    pub(super) fn node_cpus(_node: u32) -> io::Result<Vec<usize>> {
        Err(unsupported())
    }

    pub(super) fn bind_thread(_node: u32) -> io::Result<ThreadBinding> {
        Err(unsupported())
    }

    pub(super) fn unbind(_b: &ThreadBinding) {}

    pub(super) fn prefer(_addr: usize, _bytes: usize, _node: u32) -> io::Result<()> {
        Err(unsupported())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lists_are_read_as_the_kernel_writes_them() {
        assert_eq!(
            parse_cpu_list("0-3,8,10-11\n"),
            Some(vec![0, 1, 2, 3, 8, 10, 11])
        );
        assert_eq!(parse_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_cpu_list(""), Some(vec![]));
        assert_eq!(parse_cpu_list("4-2"), None);
        assert_eq!(parse_cpu_list("a"), None);
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn a_thread_bound_to_node_0_runs_on_its_cpus_and_gets_its_cpus_back() {
        let nodes = nodes().expect("the nodes of a Linux host");
        assert!(nodes.contains(&0), "{nodes:?}");
        let cpus = node_cpus(0).expect("the CPUs of node 0");
        assert!(node_cpus(1 << 20).is_err());
        std::thread::spawn(move || {
            let before = sys_affinity();
            {
                let b = bind_thread(0).expect("binding to node 0");
                let now = sys_affinity();
                assert!(
                    now.iter().all(|c| cpus.binary_search(c).is_ok()),
                    "{now:?} not in {cpus:?}"
                );
                // a thread started now inherits the binding
                let child = std::thread::spawn(sys_affinity).join().unwrap();
                assert_eq!(child, now);
                println!(
                    "node 0: {} CPUs, memory policy set: {}",
                    now.len(),
                    b.memory()
                );
            }
            assert_eq!(sys_affinity(), before);
        })
        .join()
        .unwrap();
        // memory: Ok, or refused by the system (a container without CAP_SYS_NICE)
        let v = vec![1u64; 1 << 20];
        match prefer_node(&v, 0) {
            Ok(()) => println!("8 MiB preferred on node 0"),
            Err(e) => {
                println!("the system refuses the memory policy: {e}");
                assert_eq!(e.raw_os_error(), Some(1), "only EPERM is expected: {e}");
            }
        }
        assert!(
            prefer_node(&v[..8], 1 << 20).is_ok(),
            "a short slice is left alone"
        );
    }

    /// The CPUs of the calling thread, from `/proc/thread-self/status`.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn sys_affinity() -> Vec<usize> {
        let s = std::fs::read_to_string("/proc/thread-self/status").unwrap();
        let line = s
            .lines()
            .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
            .unwrap();
        parse_cpu_list(line).unwrap()
    }
}
