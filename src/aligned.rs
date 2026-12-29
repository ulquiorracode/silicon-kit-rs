//! Compile-time aligned heap buffer for cache-line and page-aligned binary containers.
//!
//! Solves the standard `Vec<u8>` alignment limitation where heap allocations are only guaranteed
//! to match `align_of::<u8>()` (or allocator minimum 8/16 bytes), enabling safe zero-copy
//! `zerocopy` casts to `#[repr(C, align(64))]` and page-aligned structures.

extern crate alloc;

use alloc::alloc::{Layout, alloc, alloc_zeroed, dealloc, handle_alloc_error, realloc};
use core::fmt;
use core::ops::{Deref, DerefMut};
use core::ptr::{self, NonNull};
use core::slice;

/// A contiguous, growable byte buffer whose base pointer is guaranteed to be aligned to `ALIGN`.
///
/// `ALIGN` must be a non-zero power of two (enforced at compile time).
pub struct AlignedBuf<const ALIGN: usize> {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
}

/// 64-byte cache-line aligned byte buffer (ideal for `#[repr(C, align(64))]` nodes).
pub type CacheLineBuf = AlignedBuf<64>;

/// 4096-byte page aligned byte buffer (ideal for DMA, `mmap`, and huge-page-adjacent I/O).
pub type PageBuf = AlignedBuf<4096>;

// SAFETY: `AlignedBuf` owns its heap allocation exclusively, identical to `Vec<u8>`.
unsafe impl<const ALIGN: usize> Send for AlignedBuf<ALIGN> {}
// SAFETY: Shared references only expose immutable byte slices, identical to `Vec<u8>`.
unsafe impl<const ALIGN: usize> Sync for AlignedBuf<ALIGN> {}

impl<const ALIGN: usize> AlignedBuf<ALIGN> {
    const CHECK_ALIGN: () = assert!(
        ALIGN > 0 && ALIGN.is_power_of_two(),
        "AlignedBuf ALIGN must be a non-zero power of two"
    );

    #[inline(always)]
    fn dangling() -> NonNull<u8> {
        let () = Self::CHECK_ALIGN;
        // SAFETY: `CHECK_ALIGN` guarantees `ALIGN > 0`, so `ALIGN as *mut u8` is non-null and aligned.
        unsafe { NonNull::new_unchecked(ALIGN as *mut u8) }
    }

    #[inline(always)]
    fn layout(cap: usize) -> Layout {
        let () = Self::CHECK_ALIGN;
        Layout::from_size_align(cap, ALIGN).expect("AlignedBuf layout overflow")
    }

    /// Creates an empty aligned buffer without allocating.
    #[inline]
    pub const fn new() -> Self {
        let () = Self::CHECK_ALIGN;
        // SAFETY: `CHECK_ALIGN` guarantees `ALIGN > 0`, so `ALIGN as *mut u8` is non-null and aligned.
        Self {
            ptr: unsafe { NonNull::new_unchecked(ALIGN as *mut u8) },
            len: 0,
            cap: 0,
        }
    }

    /// Creates an empty aligned buffer with at least `cap` bytes of capacity.
    pub fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::new();
        }
        let layout = Self::layout(cap);
        // SAFETY: `layout.size() == cap > 0` and `ALIGN` is a valid power of two.
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw).unwrap_or_else(|| handle_alloc_error(layout));
        Self { ptr, len: 0, cap }
    }

    /// Creates a zero-initialized aligned buffer of exactly `len` bytes.
    pub fn zeroed(len: usize) -> Self {
        if len == 0 {
            return Self::new();
        }
        let layout = Self::layout(len);
        // SAFETY: `layout.size() == len > 0` and `ALIGN` is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).unwrap_or_else(|| handle_alloc_error(layout));
        Self { ptr, len, cap: len }
    }

    /// Creates an aligned buffer initialized by copying `data`.
    pub fn from_slice(data: &[u8]) -> Self {
        let mut buf = Self::with_capacity(data.len());
        buf.extend_from_slice(data);
        buf
    }

    /// Returns the number of initialized bytes.
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the buffer contains no initialized bytes.
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the allocated capacity in bytes.
    #[inline(always)]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns a raw pointer to the buffer (guaranteed aligned to `ALIGN`).
    #[inline(always)]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Returns a mutable raw pointer to the buffer (guaranteed aligned to `ALIGN`).
    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Returns an immutable slice of initialized bytes.
    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid and aligned for `self.len` initialized bytes.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns a mutable slice of initialized bytes.
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is uniquely owned, valid, and aligned for `self.len` initialized bytes.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Clears the buffer, setting its length to 0 without deallocating.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Reserves capacity for at least `additional` more bytes.
    pub fn reserve(&mut self, additional: usize) {
        let required = self
            .len
            .checked_add(additional)
            .expect("AlignedBuf capacity overflow");
        if required <= self.cap {
            return;
        }
        let new_cap = required.max(self.cap.saturating_mul(2)).max(ALIGN);
        let new_layout = Self::layout(new_cap);

        let raw = if self.cap == 0 {
            // SAFETY: `new_layout.size() > 0` and `ALIGN` is a valid power of two.
            unsafe { alloc(new_layout) }
        } else {
            let old_layout = Self::layout(self.cap);
            // SAFETY: `self.ptr` was allocated with `old_layout` and `new_cap > self.cap > 0`.
            unsafe { realloc(self.ptr.as_ptr(), old_layout, new_cap) }
        };

        self.ptr = NonNull::new(raw).unwrap_or_else(|| handle_alloc_error(new_layout));
        self.cap = new_cap;
    }

    /// Appends all bytes from `data` to the buffer.
    pub fn extend_from_slice(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.reserve(data.len());
        // SAFETY: `reserve` guarantees `self.len + data.len() <= self.cap`, and `data` cannot overlap `self`.
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.as_ptr().add(self.len), data.len());
        }
        self.len += data.len();
    }
}

impl<const ALIGN: usize> Default for AlignedBuf<ALIGN> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const ALIGN: usize> Drop for AlignedBuf<ALIGN> {
    fn drop(&mut self) {
        if self.cap != 0 {
            let layout = Self::layout(self.cap);
            // SAFETY: `self.ptr` was allocated with the exact same `layout` when `self.cap != 0`.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
            self.ptr = Self::dangling();
            self.cap = 0;
            self.len = 0;
        }
    }
}

impl<const ALIGN: usize> Clone for AlignedBuf<ALIGN> {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl<const ALIGN: usize> Deref for AlignedBuf<ALIGN> {
    type Target = [u8];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<const ALIGN: usize> DerefMut for AlignedBuf<ALIGN> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<const ALIGN: usize> AsRef<[u8]> for AlignedBuf<ALIGN> {
    #[inline(always)]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl<const ALIGN: usize> AsMut<[u8]> for AlignedBuf<ALIGN> {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl<const ALIGN: usize> PartialEq for AlignedBuf<ALIGN> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<const ALIGN: usize> Eq for AlignedBuf<ALIGN> {}

impl<const ALIGN: usize> fmt::Debug for AlignedBuf<ALIGN> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("align", &ALIGN)
            .field("len", &self.len)
            .field("cap", &self.cap)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aligned_buf_zero_and_growth() {
        let mut b = CacheLineBuf::new();
        assert!(b.is_empty());
        assert_eq!(b.capacity(), 0);
        assert_eq!((b.as_ptr() as usize) % 64, 0);

        b.extend_from_slice(b"hello world");
        assert_eq!(&b[..], b"hello world");
        assert_eq!((b.as_ptr() as usize) % 64, 0);

        let extra = [0xABu8; 512];
        b.extend_from_slice(&extra);
        assert_eq!(b.len(), 11 + 512);
        assert_eq!((b.as_ptr() as usize) % 64, 0);

        let c = b.clone();
        assert_eq!(b, c);
        assert_eq!((c.as_ptr() as usize) % 64, 0);
    }

    #[test]
    fn test_page_buf_alignment_and_zeroed() {
        let p = PageBuf::zeroed(128);
        assert_eq!(p.len(), 128);
        assert_eq!((p.as_ptr() as usize) % 4096, 0);
        assert!(p.iter().all(|&x| x == 0));
    }

    #[cfg(feature = "zerocopy")]
    #[test]
    fn test_cache_line_buf_zerocopy_align64() {
        use zerocopy::{FromBytes, Immutable, KnownLayout};

        #[repr(C, align(64))]
        #[derive(Debug, Clone, Copy, FromBytes, KnownLayout, Immutable)]
        struct Node64 {
            data: [u32; 16],
        }

        let buf = CacheLineBuf::zeroed(64);
        let node = Node64::ref_from_bytes(&buf).expect("64B aligned zerocopy cast");
        assert_eq!((node as *const Node64 as usize) % 64, 0);
        assert_eq!(node.data[0], 0);
    }
}
