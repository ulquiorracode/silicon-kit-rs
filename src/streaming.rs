//! Cache Hierarchy & Non-Temporal Streaming Stores.
//!
//! Provides streaming writes directly into system memory controller / PCIe write-combining (WC) buffers,
//! completely bypassing L1/L2/L3 CPU caches to eliminate cache thrashing during multi-megabyte transfers.
//! Automatically aligns arbitrary unaligned destination slices (head align -> streaming AVX2/NEON body -> tail).

use crate::caps::CpuCaps;

/// Minimum byte length before switching from temporal `copy_from_slice` to non-temporal
/// streaming stores (`vmovntdq`). Below ~512 KiB (1 MiB combined read+write working set),
/// L1/L2 cache-resident copies outperform streaming stores by 2x-6x.
const STREAM_COPY_THRESHOLD_BYTES: usize = 512 * 1024;

/// High-throughput non-temporal copy bypassing CPU caches.
///
/// Automatically handles arbitrary slice alignment:
/// 1. Copies unaligned head bytes until `dst` reaches a 32-byte alignment boundary.
/// 2. Executes vectorized non-temporal streaming stores across the bulk 128-byte / 32-byte body.
/// 3. Copies remainder tail bytes.
/// 4. Emits an explicit store fence (`sfence` / `dmb`).
#[inline]
pub fn stream_copy(src: &[u8], dst: &mut [u8]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "Source and destination slices must have identical length"
    );

    // Fast-path for cache-resident buffers: L1/L2 cache is 2x-6x faster than NT stores
    if src.len() < STREAM_COPY_THRESHOLD_BYTES {
        dst.copy_from_slice(src);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(target_feature = "avx2")]
        {
            return unsafe { stream_copy_auto_aligned_avx2(src, dst) };
        }

        #[cfg(all(feature = "std", not(target_feature = "avx2")))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { stream_copy_auto_aligned_avx2(src, dst) };
            }
        }
    }

    dst.copy_from_slice(src);
}

/// High-throughput non-temporal copy into a statically 32-byte-aligned destination slice.
///
/// Because [`align_kit::AlignedSliceMut`] guarantees `(dst.as_ptr() as usize) % 32 == 0` at the
/// type level, this path eliminates the runtime alignment check and scalar head prologue.
#[cfg(feature = "align-kit")]
#[inline]
pub fn stream_copy_aligned(src: &[u8], mut dst: align_kit::AlignedSliceMut<'_, 32>) {
    let dst_slice = dst.as_mut_slice();
    assert_eq!(
        src.len(),
        dst_slice.len(),
        "Source and destination slices must have identical length"
    );

    if src.len() < STREAM_COPY_THRESHOLD_BYTES {
        dst_slice.copy_from_slice(src);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: `AlignedSliceMut<32>` guarantees 32-byte alignment of `dst_slice`.
            return unsafe { stream_copy_prealigned_avx2(src, dst_slice) };
        }

        #[cfg(all(feature = "std", not(target_feature = "avx2")))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime and `AlignedSliceMut<32>` guarantees alignment.
                return unsafe { stream_copy_prealigned_avx2(src, dst_slice) };
            }
        }
    }

    dst_slice.copy_from_slice(src);
}

#[cfg(all(target_arch = "x86_64", feature = "align-kit"))]
#[target_feature(enable = "avx2")]
unsafe fn stream_copy_prealigned_avx2(src: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;

    let len = src.len();
    let mut offset = 0usize;
    let aligned_end_128 = len & !127;
    let aligned_end_32 = len & !31;
    let src_ptr = src.as_ptr();
    let dst_raw = dst.as_mut_ptr();

    while offset < aligned_end_128 {
        // SAFETY: `offset + 128 <= len`, and caller guarantees `dst_raw` is 32-byte aligned.
        let c0 = unsafe { _mm256_loadu_si256(src_ptr.add(offset) as *const __m256i) };
        let c1 = unsafe { _mm256_loadu_si256(src_ptr.add(offset + 32) as *const __m256i) };
        let c2 = unsafe { _mm256_loadu_si256(src_ptr.add(offset + 64) as *const __m256i) };
        let c3 = unsafe { _mm256_loadu_si256(src_ptr.add(offset + 96) as *const __m256i) };
        unsafe {
            _mm256_stream_si256(dst_raw.add(offset) as *mut __m256i, c0);
            _mm256_stream_si256(dst_raw.add(offset + 32) as *mut __m256i, c1);
            _mm256_stream_si256(dst_raw.add(offset + 64) as *mut __m256i, c2);
            _mm256_stream_si256(dst_raw.add(offset + 96) as *mut __m256i, c3);
        }
        offset += 128;
    }

    while offset < aligned_end_32 {
        // SAFETY: `offset + 32 <= len`, and caller guarantees `dst_raw` is 32-byte aligned.
        let c = unsafe { _mm256_loadu_si256(src_ptr.add(offset) as *const __m256i) };
        unsafe {
            _mm256_stream_si256(dst_raw.add(offset) as *mut __m256i, c);
        }
        offset += 32;
    }

    if offset < len {
        dst[offset..].copy_from_slice(&src[offset..]);
    }

    _mm_sfence();
}

/// Explicit memory store fence (`sfence`) ensuring all prior streaming stores are globally visible.
#[inline(always)]
pub fn sfence() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_sfence();
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("dmb ishst", options(nostack, preserves_flags));
    }
}

/// Prefetch memory into CPU cache hierarchy.
#[inline(always)]
pub fn prefetch_read_l1<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{0}]",
            in(reg) ptr,
            options(nostack, preserves_flags, readonly),
        );
    }
}

/// Prefetch memory line for write/prepare (RFO - Request For Ownership).
#[inline(always)]
pub fn prefetch_write_l1<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_ET0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!(
            "prfm pstl1keep, [{0}]",
            in(reg) ptr,
            options(nostack, preserves_flags, readonly),
        );
    }
}

impl CpuCaps {
    /// Zero-overhead streaming copy using pre-detected capability token.
    #[inline(always)]
    pub fn stream_copy(&self, src: &[u8], dst: &mut [u8]) {
        assert_eq!(src.len(), dst.len());
        if src.len() < STREAM_COPY_THRESHOLD_BYTES {
            dst.copy_from_slice(src);
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if self.has_avx2() {
            unsafe {
                stream_copy_auto_aligned_avx2(src, dst);
            }
            return;
        }
        dst.copy_from_slice(src);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_copy_auto_aligned_avx2(src: &[u8], dst: &mut [u8]) {
    use core::arch::x86_64::*;

    let len = src.len();
    let dst_ptr = dst.as_mut_ptr() as usize;

    // 1. Calculate bytes required to reach 32-byte alignment on dst
    let unaligned_prefix = (32 - (dst_ptr & 31)) & 31;
    let prefix = unaligned_prefix.min(len);

    if prefix > 0 {
        dst[..prefix].copy_from_slice(&src[..prefix]);
    }

    let mut offset = prefix;
    let aligned_end_128 = prefix + ((len - prefix) & !127);
    let aligned_end_32 = prefix + ((len - prefix) & !31);
    let src_ptr = src.as_ptr();
    let dst_raw = dst.as_mut_ptr();

    // 2a. Stream 128-byte (2 full cache lines) unrolled chunks for peak WC buffer saturation
    while offset < aligned_end_128 {
        // SAFETY: Pointer math and loads bounded by aligned_end_128 <= len; dst + offset is 32B aligned.
        let c0 = unsafe { _mm256_loadu_si256(src_ptr.add(offset) as *const __m256i) };
        let c1 = unsafe { _mm256_loadu_si256(src_ptr.add(offset + 32) as *const __m256i) };
        let c2 = unsafe { _mm256_loadu_si256(src_ptr.add(offset + 64) as *const __m256i) };
        let c3 = unsafe { _mm256_loadu_si256(src_ptr.add(offset + 96) as *const __m256i) };
        unsafe {
            _mm256_stream_si256(dst_raw.add(offset) as *mut __m256i, c0);
            _mm256_stream_si256(dst_raw.add(offset + 32) as *mut __m256i, c1);
            _mm256_stream_si256(dst_raw.add(offset + 64) as *mut __m256i, c2);
            _mm256_stream_si256(dst_raw.add(offset + 96) as *mut __m256i, c3);
        }
        offset += 128;
    }

    // 2b. Stream remaining 32-byte chunks
    while offset < aligned_end_32 {
        // SAFETY: Pointer math and loads bounded by aligned_end_32 <= len; dst + offset is 32B aligned.
        let chunk = unsafe { _mm256_loadu_si256(src_ptr.add(offset) as *const __m256i) };
        unsafe { _mm256_stream_si256(dst_raw.add(offset) as *mut __m256i, chunk) };
        offset += 32;
    }

    // 3. Process remainder tail
    if offset < len {
        dst[offset..].copy_from_slice(&src[offset..]);
    }

    // SAFETY: sfence drains store buffers after streaming stores.
    _mm_sfence();
}
