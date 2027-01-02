//! Text and tokens for a program without Python (issue #710; agent proposal, the names are not confirmed by the owner): the
//! `tokenizer.json` of a model, read with Hugging Face's `tokenizers`, which `transformers` uses too. The rules of the
//! functions are those of `c.rs`.

use std::ffi::{c_char, c_void};

use tokenizers::{step_decode_stream, Tokenizer};

use crate::c::{give, give_array, slice, string, Made};

/// A tokenizer and one answer that is turned into text.
pub struct Words {
    tokenizer: Tokenizer,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl Words {
    fn encode(&mut self, text: &str, special: bool) -> Made<Vec<i64>> {
        self.tokenizer.set_encode_special_tokens(!special);
        let found = self.tokenizer.encode(text, false).map_err(|e| e.to_string())?;
        Ok(found.get_ids().iter().map(|&id| i64::from(id)).collect())
    }

    fn add(&mut self, token: i64) -> Made<String> {
        let id = u32::try_from(token).ok().filter(|&id| self.tokenizer.id_to_token(id).is_some());
        let id = id.ok_or_else(|| format!("{token} is no token of this tokenizer"))?;
        step_decode_stream(&self.tokenizer, vec![id], true, &mut self.ids, &mut self.prefix, &mut self.prefix_index)
            .map(Option::unwrap_or_default)
            .map_err(|e| e.to_string())
    }
}

/// Reads the bytes of a `tokenizer.json`. `tn_native_words_close` takes it back.
///
/// # Safety
/// `data` holds `length` bytes, and `out` is a place for a pointer.
#[no_mangle]
pub unsafe extern "C" fn tn_native_words_open(data: *const c_void, length: i64, out: *mut *mut Words) -> i32 {
    let made = Tokenizer::from_bytes(slice::<u8>(data.cast(), length)).map_err(|e| format!("this is no tokenizer.json: {e}"));
    give(made.map(|tokenizer| Box::into_raw(Box::new(Words { tokenizer, ids: Vec::new(), prefix: String::new(), prefix_index: 0 }))), out)
}

/// The tokens of `text`, without any that the tokenizer puts around a text. With `special` not 0 the name of a special token in it, as
/// `<|im_start|>`, is that token; with 0 it is text like any other, which is right for what a user wrote.
///
/// # Safety
/// `words` is one of `tn_native_words_open`, `text` holds `length` bytes, and `out` and `count` are places for the result, which
/// `tn_native_free` takes back.
#[no_mangle]
pub unsafe extern "C" fn tn_native_encode(
    words: *mut Words, text: *const c_char, length: i64, special: u8, out: *mut *mut i64, count: *mut i64,
) -> i32 {
    give_array(string(text, length).and_then(|text| (*words).encode(text, special != 0)), out, count)
}

/// The id of the token that is called `name`, as `<|im_end|>`.
///
/// # Safety
/// `words` is one of `tn_native_words_open`, `name` holds `length` bytes, and `out` is a place for a number.
#[no_mangle]
pub unsafe extern "C" fn tn_native_token(words: *const Words, name: *const c_char, length: i64, out: *mut i64) -> i32 {
    let find = |name: &str| (*words).tokenizer.token_to_id(name).map(i64::from).ok_or_else(|| format!("there is no token {name:?}"));
    give(string(name, length).and_then(find), out)
}

/// The text that `token` adds to the answer: empty for a special token, and while a character is not complete.
///
/// # Safety
/// `words` is one of `tn_native_words_open`, and `out` and `count` are places for the result, which `tn_native_free` takes back.
#[no_mangle]
pub unsafe extern "C" fn tn_native_add(words: *mut Words, token: i64, out: *mut *mut u8, count: *mut i64) -> i32 {
    give_array((*words).add(token).map(String::into_bytes), out, count)
}

/// Begins a new answer: the next token is the first of its text.
///
/// # Safety
/// `words` is one of `tn_native_words_open`.
#[no_mangle]
pub unsafe extern "C" fn tn_native_begin(words: *mut Words) {
    let words = &mut *words;
    words.ids.clear();
    words.prefix.clear();
    words.prefix_index = 0;
}

/// # Safety
/// `words` is one of `tn_native_words_open`, and is not used after this.
#[no_mangle]
pub unsafe extern "C" fn tn_native_words_close(words: *mut Words) {
    if !words.is_null() {
        drop(Box::from_raw(words));
    }
}
