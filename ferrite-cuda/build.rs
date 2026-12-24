//! Link the CUDA libraries, and only when the `cuda` feature is on: the default build must work on a
//! machine with no CUDA toolkit (CI, the laptop).
//!
//! - `libcublas` and `libnvrtc` come from the toolkit: `$CUDA_PATH` (or `$CUDA_HOME`), then
//!   `/usr/local/cuda`, directory `lib64` (`lib/x64` on Windows). That directory is also put on the
//!   rpath of this crate's test and example binaries, so they run without `LD_LIBRARY_PATH`.
//! - `libcuda` is the *driver*, which lives outside the toolkit and is not always on the default
//!   linker path. On Kaggle (2026-12-25 probe) the image has no `lib64/stubs` and no `libcuda` known
//!   to `ldconfig`; the driver's library is mounted into a directory listed in `LD_LIBRARY_PATH`.
//!   So: `$FERRITE_LIBCUDA_DIR` if set, then the toolkit's `lib64/stubs`, then every
//!   `LD_LIBRARY_PATH` entry, then the usual driver directories. The first directory holding
//!   `libcuda.so` is used; if one holds only `libcuda.so.1` (no development symlink), it is linked
//!   by exact file name (`+verbatim`).

use std::env;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for var in [
        "CUDA_PATH",
        "CUDA_HOME",
        "FERRITE_LIBCUDA_DIR",
        "LD_LIBRARY_PATH",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let windows = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
    let mut roots: Vec<PathBuf> = ["CUDA_PATH", "CUDA_HOME"]
        .iter()
        .filter_map(|v| env::var_os(v).map(PathBuf::from))
        .collect();
    roots.push(PathBuf::from("/usr/local/cuda"));

    if windows {
        for root in &roots {
            let lib = root.join("lib").join("x64");
            if lib.is_dir() {
                println!("cargo:rustc-link-search=native={}", lib.display());
            }
        }
        for lib in ["cuda", "cublas", "nvrtc"] {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
        return;
    }

    let mut libcuda_dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = env::var_os("FERRITE_LIBCUDA_DIR") {
        libcuda_dirs.push(PathBuf::from(d));
    }
    for root in &roots {
        let lib = root.join("lib64");
        if lib.is_dir() {
            println!("cargo:rustc-link-search=native={}", lib.display());
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
        }
        libcuda_dirs.push(lib.join("stubs"));
    }
    if let Some(p) = env::var_os("LD_LIBRARY_PATH") {
        libcuda_dirs.extend(env::split_paths(&p));
    }
    for d in [
        "/usr/local/nvidia/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64-nvidia",
        "/usr/lib64",
        "/usr/lib/wsl/lib",
    ] {
        libcuda_dirs.push(PathBuf::from(d));
    }

    match find_libcuda(&libcuda_dirs) {
        Some((dir, unversioned)) => {
            println!("cargo:rustc-link-search=native={}", dir.display());
            if unversioned {
                println!("cargo:rustc-link-lib=dylib=cuda");
            } else {
                println!("cargo:rustc-link-lib=dylib:+verbatim=libcuda.so.1");
            }
        }
        // let the linker report it, with the usual "cannot find -lcuda"
        None => {
            println!(
                "cargo:warning=libcuda.so not found (set FERRITE_LIBCUDA_DIR to the driver's directory)"
            );
            println!("cargo:rustc-link-lib=dylib=cuda");
        }
    }
    for lib in ["cublas", "nvrtc"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
}

/// The first directory with `libcuda.so` (→ `true`) or only `libcuda.so.1` (→ `false`).
fn find_libcuda(dirs: &[PathBuf]) -> Option<(PathBuf, bool)> {
    dirs.iter().find_map(|d: &PathBuf| {
        let has = |f: &str| Path::new(d).join(f).exists();
        if has("libcuda.so") {
            Some((d.clone(), true))
        } else if has("libcuda.so.1") {
            Some((d.clone(), false))
        } else {
            None
        }
    })
}
