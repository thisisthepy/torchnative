//! How much memory the system can still hand out (issue #608).

use pyo3::prelude::*;

/// `_C._memory_available()` -- the bytes that can be allocated before the system
/// has to swap or end a process, as it says itself, or None where it does not.
#[pyfunction]
#[pyo3(name = "_memory_available")]
pub fn memory_available() -> Option<u64> {
    available()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn available() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find_map(|line| line.strip_prefix("MemAvailable:"))?;
    line.split_whitespace().next()?.parse::<u64>().ok().map(|kib| kib * 1024)
}

/// Free pages and those not used lately: `vm_statistics64` starts with the
/// numbers of free, active and inactive pages.
#[cfg(target_os = "macos")]
fn available() -> Option<u64> {
    extern "C" {
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, size: *mut usize) -> i32;
        fn host_statistics64(host: u32, flavor: i32, info: *mut u32, count: *mut u32) -> i32;
    }
    const HOST_VM_INFO64: i32 = 4;
    let (mut info, mut page) = ([0u32; 64], 0usize);
    let mut count = info.len() as u32;
    // SAFETY: the call writes at most `count` words.
    let failed = unsafe {
        let host = mach_host_self();
        host_page_size(host, &mut page) != 0
            || host_statistics64(host, HOST_VM_INFO64, info.as_mut_ptr(), &mut count) != 0
    };
    (!failed && count >= 3).then(|| (info[0] as u64 + info[2] as u64) * page as u64)
}

#[cfg(target_os = "ios")]
fn available() -> Option<u64> {
    extern "C" {
        fn os_proc_available_memory() -> usize;
    }
    // SAFETY: no arguments, and in every iOS since 13. 0 where there is no limit.
    match unsafe { os_proc_available_memory() } {
        0 => None,
        bytes => Some(bytes as u64),
    }
}

#[cfg(windows)]
fn available() -> Option<u64> {
    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut [u64; 8]) -> i32;
    }
    // MEMORYSTATUSEX: its size and the load in the first eight bytes, then the
    // physical memory in all and what is available of it.
    let mut status = [0u64; 8];
    status[0] = std::mem::size_of_val(&status) as u64;
    // SAFETY: 64 bytes, as the size says.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status[2])
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios", windows)))]
fn available() -> Option<u64> {
    None
}
