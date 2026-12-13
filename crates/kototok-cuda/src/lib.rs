//! Exact batch DP on sm_86. Enable the cuda feature to build the GPU backend.
#[cfg(feature = "cuda")]
mod gpu;
#[cfg(feature = "cuda")]
pub use gpu::*;

#[cfg(any(test, feature = "cuda"))]
mod trie;
