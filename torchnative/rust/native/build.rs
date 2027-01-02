//! `tn_native`: these files are compiled for a program without Python.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(tn_native)");
    println!("cargo::rustc-check-cfg=cfg(torch_c_no_accelerate)");
    println!("cargo::rustc-cfg=tn_native");
}
