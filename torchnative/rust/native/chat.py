"""A question and its answer in a program without Python (issue #710; agent proposal, the names are not confirmed by the owner).

The commands are those of `answer.py` with this file, and with one file more:

    typedpython aot-build chat.py -o out/chat --beside model.tnplan --beside model.tnweights --beside model.tokenizer.json
    out/chat "Why is the sky blue?"

The marks around the question are those of Qwen3 and of other models with `<|im_start|>`; another family has its own.
"""
import sys

from typedpython import extern

tn = extern.library("tn_native")


@tn.handle(release="tn_native_close")
class Conversation: ...


@tn.handle(release="tn_native_words_close")
class Words: ...


@tn.function("tn_native_open_data", fallible=True, raises=(ValueError,))
def open_conversation(plan: extern.Data, weights: extern.Data, room: int) -> Conversation: ...


@tn.function("tn_native_next", fallible=True, raises=(ValueError,))
def next_token(talk: Conversation, tokens: list[int]) -> int: ...


@tn.function("tn_native_words_open", fallible=True, raises=(ValueError,))
def open_words(tokenizer: extern.Data) -> Words: ...


@tn.function("tn_native_encode", fallible=True, raises=(ValueError,))
def encode(words: Words, text: str, special: bool) -> list[int]: ...


@tn.function("tn_native_token", fallible=True, raises=(ValueError,))
def token_of(words: Words, name: str) -> int: ...


@tn.function("tn_native_add", fallible=True, raises=(ValueError,))
def text_of(words: Words, token: int) -> str: ...


def main() -> None:
    words = open_words(extern.data("model.tokenizer.json"))
    talk = open_conversation(extern.data("model.tnplan"), extern.data("model.tnweights"), 1024)
    question = encode(words, sys.argv[1], False)                # what a user writes is text, whatever it looks like
    after = encode(words, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", True)
    tokens = encode(words, "<|im_start|>user\n", True)
    tokens += question
    tokens += after
    end = token_of(words, "<|im_end|>")
    for _ in range(1024 - len(tokens)):
        token = next_token(talk, tokens)
        if token == end:
            break
        print(text_of(words, token), end="", flush=True)
        tokens = [token]
    print()


if __name__ == "__main__":
    main()
