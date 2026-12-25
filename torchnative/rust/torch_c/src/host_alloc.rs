//! Large host buffers are kept for the next tensor of their size (issue #572).
//!
//! Every operator returns a new buffer. Android's allocator hands one of a few
//! hundred kilobytes back to the kernel when it is freed, so the next operator
//! gets untouched pages and pays a page fault for each: a 128-token prompt of
//! SmolLM2-135M took 51,513 faults, 200 MB zeroed by the kernel and then
//! overwritten. Here a freed buffer of `MIN` bytes or more goes to a short list,
//! at most `CAP` bytes in all, and the next request of its size class takes it
//! from there. Smaller requests go straight to the system allocator.
//!
//! It is the crate's allocator on Android only; elsewhere the C library already
//! keeps such buffers.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

const MIN: usize = 64 * 1024;
/// The largest buffer kept, and the most bytes kept.
const CAP: usize = 16 * 1024 * 1024;
const SLOTS: usize = 32;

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
}

// SAFETY: `list` is touched only by the thread that set `held` (`with`).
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

    #[test]
    fn a_growing_vector_keeps_its_bytes_across_every_size() {
        let a = Reusing::new();
        let mut size = 1000;
        unsafe {
            let mut p = a.alloc(Layout::from_size_align(size, 8).unwrap());
            (0..size).for_each(|i| p.add(i).write(i as u8));
            while size < 2 * CAP {
                let next = size * 3 / 2;
                p = a.realloc(p, Layout::from_size_align(size, 8).unwrap(), next);
                assert!((0..1000).all(|i| p.add(i).read() == i as u8), "{size} -> {next}");
                size = next;
            }
            p = a.realloc(p, Layout::from_size_align(size, 8).unwrap(), 1000);
            assert!((0..1000).all(|i| p.add(i).read() == i as u8));
            a.dealloc(p, Layout::from_size_align(1000, 8).unwrap());
        }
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
                        let layout = Layout::from_size_align(MIN + (i % 5) * 20_000, 8).unwrap();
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
        a.with(|l| (0..l.len).for_each(|i| unsafe { System.dealloc(l.kept[i].at, Layout::from_size_align_unchecked(l.kept[i].size, 16)) }));
    }
}
