# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-29

### Added

- **`AlignedBuf<const ALIGN: usize>` (`src/aligned.rs`)**: compile-time power-of-two aligned heap byte buffer gated under the new `alloc` feature (`std = ["alloc"]`).
  - Added type aliases `CacheLineBuf = AlignedBuf<64>` and `PageBuf = AlignedBuf<4096>`.
  - Solves `Vec<u8>` alignment limitations so `zerocopy::FromBytes::ref_from_bytes` works safely on `#[repr(C, align(64))]` nodes.
- **ARM64 `CpuCaps` detection (`src/caps.rs`)**: added `CpuCaps::NEON`, `CpuCaps::ARM_CRC`, `has_neon()`, and `has_arm_crc()` with runtime (`std`) and compile-time (`no_std`) feature detection.

### Changed

- Bumped version from `0.1.1` to `0.2.0`.
