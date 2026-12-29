# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-30

### Added

- **Optional `align-kit` integration (`feature = "align-kit"`, off by default)**: added `streaming::stream_copy_aligned(src, AlignedSliceMut<'_, 32>)` eliminating the runtime alignment check and scalar head prologue.

### Changed

- Bumped version from `0.2.0` to `0.3.0`.

## [0.2.0] - 2026-12-29

### Added

- **ARM64 `CpuCaps` detection (`src/caps.rs`)**: added `CpuCaps::NEON`, `CpuCaps::ARM_CRC`, `has_neon()`, and `has_arm_crc()` with runtime (`std`) and compile-time (`no_std`) feature detection.

### Changed

- Kept `silicon-kit` strictly allocator-free `#![no_std]`. Aligned heap buffers (`AlignedBuf`, `CacheLineBuf`, `PageBuf`) were extracted into the dedicated `align-kit` crate.
- Bumped version from `0.1.1` to `0.2.0`.
