//! The functions that a program without Python calls (issue #710, step 4; agent proposal, the names are not confirmed by the owner).
//!
//! They follow what `typedpython.extern` says of a native library: a str is `const char *, int64_t` (UTF-8, no NUL after it), a
//! `list[int]` is `const int64_t *, int64_t`, an `extern.Data` is `const void *, int64_t`, a function that can fail returns `int32_t` (0 for success) and gives its result
//! through its last parameter, and `tn_native_last_error` tells the error of the calling thread. `typedpython.extern` loads them
//! in CPython from the shared library and links them in a compiled program from the static one.
//!
//! One conversation is used by one thread at a time; `typedpython.extern` sees to that.

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CString};
use std::path::Path;
use std::sync::Arc;

use crate::run::{Model, Session};

/// A model and one conversation with it.
pub struct Conversation(Session<Arc<Model>>);

thread_local! {
    static LAST: RefCell<Option<CString>> = const { RefCell::new(None) };
}

pub(crate) type Made<T> = Result<T, String>;

/// Writes what was made to `out`, or keeps the error for `tn_native_last_error`.
pub(crate) fn give<T>(made: Made<T>, out: *mut T) -> i32 {
    match made {
        // SAFETY: the caller gives a place for the result.
        Ok(value) => unsafe { out.write(value); 0 },
        Err(why) => {
            LAST.set(CString::new(why.replace('\0', " ")).ok());
            -1
        }
    }
}

/// # Safety
/// `data` points to `count` values, or `count` is 0.
pub(crate) unsafe fn slice<'a, T>(data: *const T, count: i64) -> &'a [T] {
    match usize::try_from(count) {
        Ok(count) if count > 0 && !data.is_null() => std::slice::from_raw_parts(data, count),
        _ => &[],
    }
}

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(memory: *mut c_void);
}

/// Writes a copy of the values and their number; the caller gives it back with `tn_native_free`.
pub(crate) unsafe fn give_array<T: Copy>(made: Made<Vec<T>>, out: *mut *mut T, count: *mut i64) -> i32 {
    let made = made.and_then(|values| {
        if values.is_empty() {
            return Ok((std::ptr::null_mut(), 0));
        }
        let memory = malloc(std::mem::size_of_val(&values[..])).cast::<T>();
        if memory.is_null() {
            return Err("there is no memory for the result".to_string());
        }
        memory.copy_from_nonoverlapping(values.as_ptr(), values.len());
        Ok((memory, values.len() as i64))
    });
    match made {
        Ok((memory, length)) => {
            count.write(length);
            give(Ok(memory), out)
        }
        Err(why) => give(Err(why), out),
    }
}

/// # Safety
/// `memory` is a result of a function here that says so, and is not used after this.
#[no_mangle]
pub unsafe extern "C" fn tn_native_free(memory: *mut c_void) {
    free(memory);
}

pub(crate) unsafe fn string<'a>(text: *const c_char, length: i64) -> Made<&'a str> {
    std::str::from_utf8(slice(text.cast(), length)).map_err(|_| "the text is not UTF-8".to_string())
}

fn begin(room: i64, open: impl FnOnce() -> Made<Model>) -> Made<*mut Conversation> {
    let room = usize::try_from(room).ok().filter(|&r| r > 0).ok_or_else(|| format!("a cache with room for {room} tokens"))?;
    Ok(Box::into_raw(Box::new(Conversation(Arc::new(open()?).owned_session(room)))))
}

fn open(plan: &[u8], weights: &[u8]) -> Made<Model> {
    let path = |bytes| std::str::from_utf8(bytes).map_err(|_| "a path is not UTF-8".to_string());
    let (plan, weights) = (path(plan)?, path(weights)?);
    for file in [plan, weights] {
        if !Path::new(file).is_file() {
            return Err(format!("there is no file {file}"));
        }
    }
    Model::open(Path::new(plan), Path::new(weights)).map_err(|e| e.to_string())
}

/// Opens a plan and its weights file for one conversation of at most `room` tokens. `tn_native_close` takes it back.
///
/// # Safety
/// The pointers hold as many bytes as the numbers after them say, and `out` is a place for a pointer.
#[no_mangle]
pub unsafe extern "C" fn tn_native_open(
    plan: *const c_char, plan_length: i64, weights: *const c_char, weights_length: i64, room: i64, out: *mut *mut Conversation,
) -> i32 {
    give(begin(room, || open(slice(plan.cast(), plan_length), slice(weights.cast(), weights_length))), out)
}

/// The same of the bytes of the two files. The weights are not copied.
///
/// # Safety
/// As above, and the weights stay where they are, unchanged, until the program ends.
#[no_mangle]
pub unsafe extern "C" fn tn_native_open_data(
    plan: *const c_void, plan_length: i64, weights: *const c_void, weights_length: i64, room: i64, out: *mut *mut Conversation,
) -> i32 {
    let open = || Model::open_bytes(slice(plan.cast(), plan_length), slice(weights.cast(), weights_length)).map_err(|e| e.to_string());
    give(begin(room, open), out)
}

/// Appends `tokens` to the conversation and gives the likeliest next one, the first of equal ones as torch does.
///
/// # Safety
/// `conversation` is one of `tn_native_open`, `tokens` holds `count` numbers, and `out` is a place for a number.
#[no_mangle]
pub unsafe extern "C" fn tn_native_next(conversation: *mut Conversation, tokens: *const i64, count: i64, out: *mut i64) -> i32 {
    let next = |tokens: &[i64]| -> Made<i64> {
        let logits = (*conversation).0.step(tokens).and_then(|t| t.flatten_all()?.to_vec1::<f32>()).map_err(|e| e.to_string())?;
        let mut best = 0;
        logits.iter().enumerate().for_each(|(at, x)| if *x > logits[best] { best = at });
        Ok(best as i64)
    };
    give(next(slice(tokens, count)), out)
}

/// How many tokens the conversation holds.
///
/// # Safety
/// `conversation` is one of `tn_native_open`.
#[no_mangle]
pub unsafe extern "C" fn tn_native_length(conversation: *const Conversation) -> i64 {
    (*conversation).0.length() as i64
}

/// The most tokens that one `tn_native_next` takes now.
///
/// # Safety
/// `conversation` is one of `tn_native_open`.
#[no_mangle]
pub unsafe extern "C" fn tn_native_most(conversation: *const Conversation) -> i64 {
    (*conversation).0.max_rows() as i64
}

/// # Safety
/// `conversation` is one of `tn_native_open`, and is not used after this.
#[no_mangle]
pub unsafe extern "C" fn tn_native_close(conversation: *mut Conversation) {
    if !conversation.is_null() {
        drop(Box::from_raw(conversation));
    }
}

/// The class and the message of the last error of this thread; good until its next one.
///
/// # Safety
/// Both are places for a pointer.
#[no_mangle]
pub unsafe extern "C" fn tn_native_last_error(class_name: *mut *const c_char, message: *mut *const c_char) -> i32 {
    LAST.with_borrow(|last| match last {
        Some(text) => {
            class_name.write(c"ValueError".as_ptr());
            message.write(text.as_ptr());
            0
        }
        None => -1,
    })
}
