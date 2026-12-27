//! Large host buffers are kept for the next tensor of their size (issue #572).
//!
//! Every operator returns a new buffer. Android's allocator hands one of a few
//! hundred kilobytes back to the kernel when it is freed, so the next operator
//! gets untouched pages and pays a page fault for each: a 128-token prompt of
//! SmolLM2-135M took 51,513 faults, 200 MB zeroed by the kernel and then
//! overwritten. Here a freed buffer of `MIN` bytes or more goes to a short list,
//! at most `CAP` bytes in all, and the next request of its size class takes it
//! from there.
//!
//! Requests of `SMALL` bytes or less are kept too, each size class on a list of
//! its own of at most `SMALL_BYTES`: a token of the same model makes thousands
//! of shapes, strides and tensor headers, and Android's allocator, which checks
//! and quarantines every block, took 9% of the token. What lies between goes
//! straight to the system allocator.
//!
//! It is the crate's allocator on Android only; elsewhere the C library already
//! keeps such buffers.
//!
//! # Zeroed memory on Apple systems and Linux takes no pages until it is written
//!
//! A `StaticCache` is zeroed for as many tokens as a session may reach, and
//! most of it is never written (issue #586). Fresh memory from the kernel is zero
//! without being touched, but Apple's `calloc` also serves a large request from a
//! block freed before, and then writes every byte of it: a second session in a
//! room of 40,000 tokens took 2.4 GB for 8 layers of cache. `Untouched` maps new
//! pages over such a block instead. glibc does the same for blocks of up to
//! 32 MB: once one of them has been freed, it takes that size from its heap. There
//! `Untouched` gives the pages back, and the next touch finds them zero.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

const MIN: usize = 64 * 1024;
/// The largest buffer kept, and the most bytes kept.
const CAP: usize = 16 * 1024 * 1024;
const SLOTS: usize = 32;

const SMALL: usize = 1024;
/// The bytes kept of one small size class: all of them, at most 1 MB.
const SMALL_BYTES: usize = 16 * 1024;

/// Free blocks of one small class, linked through their first word.
struct Small {
    held: AtomicBool,
    /// The first block and how many there are.
    list: UnsafeCell<(*mut u8, usize)>,
}

impl Small {
    /// As `Reusing::with`.
    fn with<R>(&self, f: impl FnOnce(&mut (*mut u8, usize)) -> R) -> Option<R> {
        if self.held.swap(true, Ordering::Acquire) {
            return None;
        }
        // SAFETY: `held` was clear, so this thread alone has the list.
        let out = f(unsafe { &mut *self.list.get() });
        self.held.store(false, Ordering::Release);
        Some(out)
    }

    fn take(&self) -> Option<*mut u8> {
        self.with(|(first, len)| {
            if *len == 0 {
                return None;
            }
            let at = *first;
            // SAFETY: a listed block is free, 16-aligned and at least 16 bytes;
            // `keep` wrote its first word.
            *first = unsafe { at.cast::<*mut u8>().read() };
            *len -= 1;
            Some(at)
        })
        .flatten()
    }

    /// Whether the list took the block, which holds `size` bytes.
    fn keep(&self, at: *mut u8, size: usize) -> bool {
        self.with(|(first, len)| {
            if (*len + 1) * size > SMALL_BYTES {
                return false;
            }
            // SAFETY: the block is being freed, and is 16-aligned and at least
            // 16 bytes (`rounded`).
            unsafe { at.cast::<*mut u8>().write(*first) };
            *first = at;
            *len += 1;
            true
        })
        .unwrap_or(false)
    }
}

#[derive(Clone, Copy)]
struct Kept {
    at: *mut u8,
    size: usize,
}

struct List {
    kept: [Kept; SLOTS],
    len: usize,
    bytes: usize,
}

pub struct Reusing {
    held: AtomicBool,
    list: UnsafeCell<List>,
    /// Class `i` holds blocks of `16 * (i + 1)` bytes.
    small: [Small; SMALL / 16],
}

// SAFETY: a list is touched only by the thread that set its `held` (`with`).
unsafe impl Sync for Reusing {}

/// The size a request is served with: a multiple of an eighth of its leading
/// power of two, so that nearly equal shapes share buffers and at most an
/// eighth is unused. A function of the request alone, so freeing agrees.
fn class(size: usize) -> usize {
    let step = (1usize << (usize::BITS - 1 - size.leading_zeros())) / 8;
    size.div_ceil(step) * step
}

/// The layout to ask the system for, or `None` for a request not handled here.
fn rounded(layout: Layout) -> Option<Layout> {
    if layout.size() <= SMALL && layout.align() <= 16 {
        return Layout::from_size_align(layout.size().next_multiple_of(16), 16).ok();
    }
    if layout.size() < MIN || layout.size() > CAP || layout.align() > 16 {
        return None;
    }
    Layout::from_size_align(class(layout.size()), 16).ok()
}

impl Reusing {
    pub const fn new() -> Self {
        let none = Kept { at: std::ptr::null_mut(), size: 0 };
        Self {
            held: AtomicBool::new(false),
            list: UnsafeCell::new(List { kept: [none; SLOTS], len: 0, bytes: 0 }),
            small: [const { Small { held: AtomicBool::new(false), list: UnsafeCell::new((std::ptr::null_mut(), 0)) } };
                SMALL / 16],
        }
    }

    /// `f` on the list, or `None` when another thread has it: the caller then
    /// asks the system, and nothing here ever waits.
    fn with<R>(&self, f: impl FnOnce(&mut List) -> R) -> Option<R> {
        if self.held.swap(true, Ordering::Acquire) {
            return None;
        }
        // SAFETY: `held` was clear, so this thread alone has the list.
        let out = f(unsafe { &mut *self.list.get() });
        self.held.store(false, Ordering::Release);
        Some(out)
    }

    fn take(&self, size: usize) -> Option<*mut u8> {
        if size <= SMALL {
            return self.small[size / 16 - 1].take();
        }
        self.with(|list| {
            let i = (0..list.len).rev().find(|&i| list.kept[i].size == size)?;
            let found = list.kept[i];
            list.len -= 1;
            list.kept.copy_within(i + 1..list.len + 1, i);
            list.bytes -= size;
            Some(found.at)
        })
        .flatten()
    }
}

// SAFETY: a handled request is always served, kept and freed with the layout
// `rounded` gives for it, which depends on the request only and is at least as
// large and as aligned; a kept buffer is on the list once and belongs to no one.
unsafe impl GlobalAlloc for Reusing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(real) = rounded(layout) else { return unsafe { System.alloc(layout) } };
        self.take(real.size()).unwrap_or_else(|| unsafe { System.alloc(real) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let Some(real) = rounded(layout) else { return unsafe { System.alloc_zeroed(layout) } };
        match self.take(real.size()) {
            Some(at) => {
                unsafe { at.write_bytes(0, layout.size()) };
                at
            }
            None => unsafe { System.alloc_zeroed(real) },
        }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        let Some(real) = rounded(layout) else { return unsafe { System.dealloc(at, layout) } };
        let size = real.size();
        if size <= SMALL {
            if !self.small[size / 16 - 1].keep(at, size) {
                unsafe { System.dealloc(at, real) };
            }
            return;
        }
        // Make room by letting the oldest go, so that the list follows the
        // sizes in use.
        let mut old = [Kept { at: std::ptr::null_mut(), size: 0 }; SLOTS];
        let mut dropped = 0;
        let kept = self.with(|list| {
            while list.len > 0 && (list.len == SLOTS || list.bytes + size > CAP) {
                old[dropped] = list.kept[0];
                list.bytes -= list.kept[0].size;
                dropped += 1;
                list.kept.copy_within(1..list.len, 0);
                list.len -= 1;
            }
            list.kept[list.len] = Kept { at, size };
            list.len += 1;
            list.bytes += size;
        });
        for k in &old[..dropped] {
            unsafe { System.dealloc(k.at, Layout::from_size_align_unchecked(k.size, 16)) };
        }
        if kept.is_none() {
            unsafe { System.dealloc(at, real) };
        }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's `size` is valid for `layout.align()`.
        let new = unsafe { Layout::from_size_align_unchecked(size, layout.align()) };
        let (from, to) = (rounded(layout), rounded(new));
        if from.is_none() && to.is_none() {
            return unsafe { System.realloc(at, layout, size) };
        }
        if from == to {
            return at;
        }
        let out = unsafe { self.alloc(new) };
        if !out.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(at, out, layout.size().min(size));
                self.dealloc(at, layout);
            }
        }
        out
    }
}

#[cfg(target_os = "android")]
#[global_allocator]
static ALLOCATOR: Reusing = Reusing::new();

/// The system's allocator, but for zeroed requests of `Untouched::MIN` bytes or more.
#[cfg(any(target_vendor = "apple", target_os = "linux"))]
pub struct Untouched;

#[cfg(any(target_vendor = "apple", target_os = "linux"))]
impl Untouched {
    const MIN: usize = 4 * 1024 * 1024;
    /// The largest page of any of these systems: Linux on arm64 can have 64 KB.
    const PAGE: usize = 64 * 1024;

    /// Make whole pages of private anonymous memory zero without touching them.
    ///
    /// # Safety
    /// The range must be the caller's alone, and hold nothing that is still needed.
    unsafe fn renew(first: *mut u8, len: usize) -> bool {
        #[cfg(target_vendor = "apple")]
        {
            extern "C" {
                fn mmap(at: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
            }
            // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED | MAP_ANON.
            unsafe { mmap(first, len, 1 | 2, 0x0002 | 0x0010 | 0x1000, -1, 0) == first }
        }
        #[cfg(target_os = "linux")]
        {
            extern "C" {
                fn madvise(at: *mut u8, len: usize, advice: i32) -> i32;
            }
            // MADV_DONTNEED. Not `mmap`, which would cut a hole into the heap `brk` grows.
            unsafe { madvise(first, len, 4) == 0 }
        }
    }
}

// SAFETY: every block comes from `System` and goes back to it with its own layout.
#[cfg(any(target_vendor = "apple", target_os = "linux"))]
unsafe impl GlobalAlloc for Untouched {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() < Self::MIN {
            return unsafe { System.alloc_zeroed(layout) };
        }
        let at = unsafe { System.alloc(layout) };
        if at.is_null() {
            return at;
        }
        // The whole pages inside the block; its ends are written.
        let (start, end) = (at as usize, at as usize + layout.size());
        let (first, last) = (start.next_multiple_of(Self::PAGE), end / Self::PAGE * Self::PAGE);
        // SAFETY: the range lies inside a block that belongs to this call alone.
        unsafe {
            if !Self::renew(first as *mut u8, last - first) {
                at.write_bytes(0, layout.size());
                return at;
            }
            at.write_bytes(0, first - start);
            (last as *mut u8).write_bytes(0, end - last);
        }
        at
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        unsafe { System.dealloc(at, layout) }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        unsafe { System.realloc(at, layout, size) }
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux"))]
#[global_allocator]
static ALLOCATOR: Untouched = Untouched;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_class_holds_its_request_and_wastes_at_most_an_eighth() {
        for size in (MIN..4 * MIN).step_by(97).chain([CAP - 1, CAP]) {
            let c = class(size);
            assert!(c >= size && c - size <= size / 8 && class(c) == c, "{size} -> {c}");
        }
    }

    #[test]
    fn a_freed_buffer_comes_back_zeroed_when_asked_and_the_list_stays_within_its_cap() {
        let a = Reusing::new();
        let layout = Layout::from_size_align(300_000, 4).unwrap();
        unsafe {
            let first = a.alloc(layout);
            first.write_bytes(7, layout.size());
            a.dealloc(first, layout);
            let near = Layout::from_size_align(299_000, 4).unwrap();
            let again = a.alloc_zeroed(near);
            assert_eq!(again, first, "a buffer of the same class was not reused");
            assert!(std::slice::from_raw_parts(again, near.size()).iter().all(|&b| b == 0));
            a.dealloc(again, near);
            let big = Layout::from_size_align(CAP / 3, 4).unwrap();
            let all: Vec<_> = (0..5).map(|_| a.alloc(big)).collect();
            all.into_iter().for_each(|p| a.dealloc(p, big));
            let (len, bytes) = a.with(|l| (l.len, l.bytes)).unwrap();
            assert!(bytes <= CAP && len > 0, "{len} buffers, {bytes} bytes");
            a.with(|l| (0..l.len).for_each(|i| System.dealloc(l.kept[i].at, Layout::from_size_align_unchecked(l.kept[i].size, 16))));
        }
    }

    fn empty_small(a: &Reusing) -> usize {
        let mut bytes = 0;
        for (i, class) in a.small.iter().enumerate() {
            while let Some(p) = class.take() {
                bytes += 16 * (i + 1);
                unsafe { System.dealloc(p, Layout::from_size_align_unchecked(16 * (i + 1), 16)) };
            }
        }
        bytes
    }

    #[test]
    fn small_blocks_come_back_apart_zeroed_when_asked_and_within_their_cap() {
        let a = Reusing::new();
        for size in 1..=SMALL {
            let layout = Layout::from_size_align(size, 8).unwrap();
            unsafe {
                let mut seen: Vec<_> = (0..40).map(|_| a.alloc(layout)).collect();
                seen.iter().for_each(|p| p.write_bytes(7, size));
                seen.iter().for_each(|&p| a.dealloc(p, layout));
                let again: Vec<_> = (0..40).map(|_| a.alloc_zeroed(layout)).collect();
                assert!(again.iter().any(|p| seen.contains(p)), "nothing of {size} bytes was reused");
                assert!(again.iter().all(|&p| std::slice::from_raw_parts(p, size).iter().all(|&b| b == 0)));
                seen.clone_from(&again);
                seen.sort();
                assert!(seen.windows(2).all(|w| w[1] as usize - w[0] as usize >= size), "{size}: two blocks overlap");
                again.into_iter().for_each(|p| a.dealloc(p, layout));
            }
        }
        let bytes = empty_small(&a);
        assert!(bytes > 0 && bytes <= SMALL / 16 * SMALL_BYTES, "{bytes}");
    }

    #[test]
    fn a_growing_vector_keeps_its_bytes_across_every_size() {
        let a = Reusing::new();
        let mut size = 1;
        unsafe {
            let mut p = a.alloc(Layout::from_size_align(size, 8).unwrap());
            (0..size).for_each(|i| p.add(i).write(i as u8));
            while size < 2 * CAP {
                let next = size * 3 / 2 + 1;
                p = a.realloc(p, Layout::from_size_align(size, 8).unwrap(), next);
                assert!((0..size.min(1000)).all(|i| p.add(i).read() == i as u8), "{size} -> {next}");
                (size..next.min(1000)).for_each(|i| p.add(i).write(i as u8));
                size = next;
            }
            p = a.realloc(p, Layout::from_size_align(size, 8).unwrap(), 1000);
            assert!((0..1000).all(|i| p.add(i).read() == i as u8));
            a.dealloc(p, Layout::from_size_align(1000, 8).unwrap());
        }
        empty_small(&a);
        a.with(|l| (0..l.len).for_each(|i| unsafe { System.dealloc(l.kept[i].at, Layout::from_size_align_unchecked(l.kept[i].size, 16)) }));
    }

    #[test]
    fn threads_never_share_a_buffer() {
        let a = Reusing::new();
        std::thread::scope(|s| {
            for id in 1..=4u8 {
                let a = &a;
                s.spawn(move || {
                    for i in 0..2000usize {
                        let layout = Layout::from_size_align([MIN, 90_000, 24, 200, 1000][i % 5], 8).unwrap();
                        unsafe {
                            let p = a.alloc(layout);
                            p.write(id);
                            p.add(layout.size() - 1).write(id);
                            std::thread::yield_now();
                            assert!(p.read() == id && p.add(layout.size() - 1).read() == id);
                            a.dealloc(p, layout);
                        }
                    }
                });
            }
        });
        empty_small(&a);
        a.with(|l| (0..l.len).for_each(|i| unsafe { System.dealloc(l.kept[i].at, Layout::from_size_align_unchecked(l.kept[i].size, 16)) }));
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn a_zeroed_block_is_zero_when_it_was_used_before() {
        let layout = Layout::from_size_align(Untouched::MIN + 12_345, 64).unwrap();
        for _ in 0..4 {
            unsafe {
                let at = Untouched.alloc_zeroed(layout);
                let block = std::slice::from_raw_parts_mut(at, layout.size());
                assert!(block.iter().all(|&b| b == 0));
                block.fill(7);
                Untouched.dealloc(at, layout);
            }
        }
    }
}
