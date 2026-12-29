//! The number of lanes the compiled code uses on this CPU.

use inkwell::targets::TargetMachine;

// ============================================================================
// Error Type
// ============================================================================

/// Error when no supported SIMD instruction set is available.
#[derive(Debug)]
pub enum SimdError {
    /// No supported SIMD instruction set (AVX2, SSE4, or NEON)
    UnsupportedPlatform,
}

// ============================================================================
// SIMD Configuration
// ============================================================================

/// How many features the compiled code computes at once.
#[derive(Clone, Copy, Debug)]
pub struct SimdConfig {
    /// Number of f64 elements per vector (2 for SSE4/NEON, 4 for AVX2)
    pub lanes: u32,
}

impl SimdConfig {
    /// Choose the lanes for the CPU this runs on.
    pub fn detect() -> Result<Self, SimdError> {
        let features = TargetMachine::get_host_cpu_features();
        let features_str = features.to_str().unwrap_or("");

        #[cfg(target_arch = "x86_64")]
        {
            if features_str.contains("+avx2") {
                return Ok(SimdConfig { lanes: 4 });
            }
            if features_str.contains("+sse4") {
                return Ok(SimdConfig { lanes: 2 });
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            // Every AArch64 CPU has NEON, also where LLVM reports no features.
            if features_str.contains("+neon") || features_str.is_empty() {
                return Ok(SimdConfig { lanes: 2 });
            }
        }

        Err(SimdError::UnsupportedPlatform)
    }
}
