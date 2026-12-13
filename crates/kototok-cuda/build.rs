use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/opt/cuda".into()));
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=../../cuda/dp.cu");
    let status = Command::new(cuda.join("bin/nvcc"))
        .args([
            "-O3",
            "-arch=sm_86",
            "-Xcompiler",
            "-fPIC",
            "--lib",
            "../../cuda/dp.cu",
            "-o",
        ])
        .arg(out.join("libkototok_cuda.a"))
        .status()
        .expect("nvcc required for cuda feature");
    assert!(status.success(), "CUDA build failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}/lib64", cuda.display());
    println!("cargo:rustc-link-lib=static=kototok_cuda");
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=stdc++");
}
