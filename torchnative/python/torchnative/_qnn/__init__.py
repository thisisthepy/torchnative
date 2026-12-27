"""Where the Qualcomm back end's ahead-of-time extension is installed (issue #21).

`PyQnnManagerAdaptor.<tag>.so` is built for aarch64 Android, once per Python
version, by `scripts/vendor/build_qnn_adaptor.py`, and placed in this directory
by the Android wheel build. It is not in the repository and not in any other
wheel, so elsewhere this package is empty and
`torchnative.export.et_qnn.refusal()` says the extension does not import.

The generated exir tree reaches it through
`torchnative._vendor.executorch.backends.qualcomm.python.PyQnnManagerAdaptor`,
a module written by `scripts/vendor/vendor_exir.py` that stands for this one,
so the tree itself holds no binary and still matches its manifest.
"""
