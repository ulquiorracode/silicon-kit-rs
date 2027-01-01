//! Hardware-Accelerated CRC32-C (Castagnoli / SSE 4.2 / ARMv8 CRC32).

use crate::caps::CpuCaps;

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[inline]
fn has_pclmulqdq() -> bool {
    std::is_x86_feature_detected!("pclmulqdq")
}

#[cfg(all(target_arch = "x86_64", not(feature = "std")))]
#[inline]
fn has_pclmulqdq() -> bool {
    cfg!(target_feature = "pclmulqdq")
}

/// Calculate CRC32-C using hardware instructions when available (`_mm_crc32_u64` / ARM `__crc32cd`),
/// falling back to software bitwise implementation.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_append(0, data)
}

/// Continues a CRC32-C calculation from `prev_crc` over `data` using hardware acceleration when available.
///
/// Guarantees `crc32c_append(crc32c(a), b) == crc32c(a || b)` across all chunk boundaries.
#[inline]
pub fn crc32c_append(prev_crc: u32, data: &[u8]) -> u32 {
    let init = !prev_crc;
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(target_feature = "sse4.2")]
        {
            return unsafe { crc32c_hw_x86(data, init) };
        }
        #[cfg(not(target_feature = "sse4.2"))]
        {
            if CpuCaps::detect().has_sse42() {
                return unsafe { crc32c_hw_x86(data, init) };
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(target_feature = "crc")]
        {
            return unsafe { crc32c_hw_arm(data, init) };
        }
    }

    crc32c_scalar(data, init)
}

/// Calculate CRC32-C with pre-detected capability token.
#[inline]
pub fn crc32c_with_caps(data: &[u8], caps: CpuCaps) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if caps.has_sse42() {
            return unsafe { crc32c_hw_x86(data, 0xFFFF_FFFFu32) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(target_feature = "crc")]
        {
            return unsafe { crc32c_hw_arm(data, 0xFFFF_FFFFu32) };
        }
    }

    crc32c_scalar(data, 0xFFFF_FFFFu32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_hw_x86(data: &[u8], init: u32) -> u32 {
    // Three independent crc32 chains hide the 3-cycle dependency latency; the
    // PCLMULQDQ merge only pays off once a whole 4 KiB block is available.
    if data.len() >= 4096 && has_pclmulqdq() {
        return unsafe { crc32c_hw_x86_4k(data, init) };
    }
    unsafe { crc32c_hw_x86_serial(data, init) }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_u64(ptr: *const u8) -> u64 {
    // SAFETY: Callers guarantee that eight readable bytes follow `ptr`.
    unsafe { core::ptr::read_unaligned(ptr.cast::<u64>()) }
}

/// Full 4 KiB blocks run three crc32 stripes in parallel; the leftovers stay on
/// the serial hardware chain.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn crc32c_hw_x86_4k(data: &[u8], init: u32) -> u32 {
    use core::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};

    let mut crc = u64::from(init);
    let mut offset = 0;

    while offset + 4096 <= data.len() {
        // SAFETY: `offset + 4096 <= data.len()`, so the block is in bounds.
        crc = u64::from(unsafe { crc32c_block_4096(crc as u32, data.as_ptr().add(offset)) });
        offset += 4096;
    }

    while offset + 8 <= data.len() {
        // SAFETY: `offset + 8 <= data.len()`.
        crc = _mm_crc32_u64(crc, unsafe { read_u64(data.as_ptr().add(offset)) });
        offset += 8;
    }

    while offset < data.len() {
        crc = u64::from(_mm_crc32_u8(crc as u32, data[offset]));
        offset += 1;
    }

    (!crc) as u32
}

/// CRC32-C of one 4096-byte block, continuing from `acc`.
///
/// Layout A=1360, B=1360, C=1368, D=8 bytes. Three independent chains run over
/// A/B/C; `magic` constants shift A and B past the bytes that follow them, then
/// the folded value is XOR-injected into the final `crc32` of D (linearity).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn crc32c_block_4096(acc: u32, buf: *const u8) -> u32 {
    use core::arch::x86_64::{
        _mm_clmulepi64_si128, _mm_crc32_u64, _mm_cvtsi32_si128, _mm_cvtsi128_si64, _mm_setr_epi32,
        _mm_xor_si128,
    };

    let mut acc_a = acc;
    let mut acc_b = 0u32;
    let mut acc_c = 0u32;

    let mut offset = 0;
    while offset < 1360 {
        // SAFETY: All three stripes span 1360 bytes of the 4096-byte block.
        let (a, b, c) = unsafe {
            (
                read_u64(buf.add(offset)),
                read_u64(buf.add(1360 + offset)),
                read_u64(buf.add(2720 + offset)),
            )
        };
        acc_a = _mm_crc32_u64(u64::from(acc_a), a) as u32;
        acc_b = _mm_crc32_u64(u64::from(acc_b), b) as u32;
        acc_c = _mm_crc32_u64(u64::from(acc_c), c) as u32;
        offset += 8;
    }

    // kA == magic((1360 + 1368 + 8) * 8 - 33), kB == magic((1368 + 8) * 8 - 33).
    let k_ab = _mm_setr_epi32(0x8A07_4012u32 as i32, 0, 0x93E1_06A4u32 as i32, 0);
    let vec_a = _mm_clmulepi64_si128(_mm_cvtsi32_si128(acc_a as i32), k_ab, 0x00);
    let vec_b = _mm_clmulepi64_si128(_mm_cvtsi32_si128(acc_b as i32), k_ab, 0x10);
    let ab = _mm_cvtsi128_si64(_mm_xor_si128(vec_a, vec_b));

    // Last 8 bytes of C, then D with the folded A/B contribution XORed in.
    // SAFETY: Offsets 4080 and 4088 are the final 16 bytes of the block.
    acc_c = _mm_crc32_u64(u64::from(acc_c), unsafe { read_u64(buf.add(4080)) }) as u32;
    _mm_crc32_u64(
        u64::from(acc_c),
        (ab as u64) ^ unsafe { read_u64(buf.add(4088)) },
    ) as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_hw_x86_serial(data: &[u8], init: u32) -> u32 {
    use core::arch::x86_64::*;
    let mut crc = u64::from(init);
    let mut offset = 0;
    let len = data.len();

    while offset + 8 <= len {
        // SAFETY: Pointer math and read bounded by offset + 8 <= len.
        let val = unsafe { core::ptr::read_unaligned(data.as_ptr().add(offset) as *const u64) };
        crc = _mm_crc32_u64(crc, val);
        offset += 8;
    }

    while offset < len {
        crc = _mm_crc32_u8(crc as u32, data[offset]) as u64;
        offset += 1;
    }

    (!crc) as u32
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_hw_arm(data: &[u8], init: u32) -> u32 {
    use core::arch::aarch64::*;
    let mut crc = init;
    let mut offset = 0;
    let len = data.len();

    while offset + 8 <= len {
        let val = unsafe { core::ptr::read_unaligned(data.as_ptr().add(offset) as *const u64) };
        crc = __crc32cd(crc, val);
        offset += 8;
    }

    while offset < len {
        crc = __crc32cb(crc, data[offset]);
        offset += 1;
    }

    !crc
}

#[inline]
fn crc32c_scalar(data: &[u8], mut crc: u32) -> u32 {
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(data: &[u8]) -> u32 {
        crc32c_scalar(data, 0xFFFF_FFFFu32)
    }

    #[test]
    fn known_vector() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(reference(b"123456789"), 0xE306_9283);
        // Streaming append parity across split boundaries
        assert_eq!(crc32c_append(crc32c(b"1234"), b"56789"), 0xE306_9283);
        assert_eq!(crc32c_append(crc32c(b""), b"123456789"), 0xE306_9283);
    }

    #[test]
    fn parallel_path_matches_scalar() {
        let mut data = [0u8; 256 * 1024];
        let mut x = 0x1234_5678u32;
        for byte in data.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (x >> 24) as u8;
        }
        for len in [
            0,
            1,
            7,
            8,
            31,
            255,
            4095,
            4096,
            4097,
            8189,
            24_575,
            24_576,
            24_577,
            64 * 1024,
            64 * 1024 + 3,
            100_000,
            200_000,
            256 * 1024,
        ] {
            let slice = &data[..len];
            assert_eq!(reference(slice), crc32c(slice), "length {len}");
        }
    }
}
