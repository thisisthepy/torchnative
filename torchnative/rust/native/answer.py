"""A model answers in a program without Python (issue #710, step 4; agent proposal, the names are not confirmed by the owner).

The text is Python and runs in CPython too. In this folder, with PythonMultiplatform's TypedPython:

    cargo build --release
    python -m torchnative.compile.program Qwen/Qwen3-0.6B --quantize q8_0 -o .
    typedpython aot-build answer.py -o out/answer --beside model.tnplan --beside model.tnweights
    out/answer 16 9707 11 1879 0                  # 16 tokens after the ids of a prompt, one id a line

With `--inside` in place of `--beside` the program is one file. `answer.link.toml` names the library. In CPython,
TYPEDPYTHON_EXTERN_PATH names the folder of the shared one.
"""
import sys

from typedpython import extern

tn = extern.library("tn_native")


@tn.handle(release="tn_native_close")
class Conversation: ...


@tn.function("tn_native_open_data", fallible=True, raises=(ValueError,))
def open_conversation(plan: extern.Data, weights: extern.Data, room: int) -> Conversation: ...


@tn.function("tn_native_next", fallible=True, raises=(ValueError,))
def next_token(talk: Conversation, tokens: list[int]) -> int: ...


def main() -> None:
    talk = open_conversation(extern.data("model.tnplan"), extern.data("model.tnweights"), 1024)
    tokens = [int(sys.argv[i]) for i in range(2, len(sys.argv))]
    for _ in range(int(sys.argv[1])):
        token = next_token(talk, tokens)
        print(token)
        tokens = [token]


if __name__ == "__main__":
    main()
