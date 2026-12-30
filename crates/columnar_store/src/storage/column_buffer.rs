use std::fs::File;
use std::io;
use std::sync::Arc;

use arrow::buffer::Buffer;
use memmap2::MmapMut;
use ndarray::{ArcArray, Dimension};

use crate::error::{Error, Result};
use crate::storage::MmapPolicy;
use crate::storage::arrow_backed_array::{ArrowBackedArray, ArrowElement};

enum BufferBacking<A> {
    Heap(Vec<A>),
    Mmap(MmapMut),
    /// Shared external allocation kept alive by an Arc drop guard.
    /// Used by `from_arc_array` — the ArcArray's heap data is referenced
    /// directly without copying.
    Shared(Arc<dyn arrow::alloc::Allocation>),
}

/// Give `file` its size, and take the space for it where the file system can.
///
/// Without the space, a later write to a memory map of the file can fail without an
/// error in Python. On Linux the process ends, and on macOS the values are lost.
fn reserve_space(file: &File, byte_size: u64) -> io::Result<()> {
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    {
        use rustix::fs::{FallocateFlags, fallocate};
        use rustix::io::{Errno, retry_on_intr};
        // The errors below say that there is no space. Any other says that the file
        // system cannot reserve it: GPFS without the fix IJ27247 gives ENOENT for an
        // unlinked open file, which a temp file is.
        match retry_on_intr(|| fallocate(file, FallocateFlags::empty(), 0, byte_size)) {
            Ok(()) => return Ok(()),
            Err(errno @ (Errno::NOSPC | Errno::DQUOT | Errno::NOMEM | Errno::FBIG)) => {
                return Err(errno.into());
            }
            Err(_) => {}
        }
    }
    file.set_len(byte_size)
}

/// Wrapper to make `ArcArray` implement [`arrow::alloc::Allocation`].
///
/// `Allocation` requires `RefUnwindSafe + Send + Sync`.  `ArcArray` is `Send + Sync`
/// (via `ArrayBase`'s explicit impls) but the compiler cannot prove `RefUnwindSafe` in
/// generic context because `ArrayBase` contains a raw pointer.  We assert it manually:
/// `ArrowElement` requires `Copy` (no interior mutability) and `Dimension` types are
/// plain `usize` tuples.
struct SharedOwner<A: ArrowElement, D: Dimension>(ArcArray<A, D>);

// ArrowElement requires Copy (no interior mutability) + Send + Sync + 'static.
// All concrete Dimension types (Ix1, Ix2, ..., IxDyn) contain only usize values
// with no UnsafeCell.  Together these guarantee no interior mutability in the
// wrapped ArcArray, so RefUnwindSafe holds.
impl<A: ArrowElement, D: Dimension> std::panic::RefUnwindSafe for SharedOwner<A, D> {}

/// Pre-allocated write buffer for building columns directly into the
/// final backing store (heap or mmap).
pub struct ColumnBuffer<A: ArrowElement> {
    buf: *mut A,
    len: usize,
    capacity: usize,
    /// The number of values in one row, for the errors.
    row_len: usize,
    backing: BufferBacking<A>,
    used_mut_slice: bool,
}

// SAFETY: `buf` points into `backing`, which is Send + Sync itself: ArrowElement
// and Allocation both require it. Writes need `&mut self`, and `Shared` memory is
// never written. Numpy arrays can point to the same memory, see `as_mut_slice`.
unsafe impl<A: ArrowElement> Send for ColumnBuffer<A> {}
unsafe impl<A: ArrowElement> Sync for ColumnBuffer<A> {}

impl<A: ArrowElement> ColumnBuffer<A> {
    pub fn new(shape: &[usize], policy: Option<&MmapPolicy>) -> Result<Self> {
        let too_large = || Error::ShapeTooLarge {
            shape: shape.to_vec(),
        };
        let (capacity, byte_size) = shape
            .iter()
            .try_fold(1usize, |size, &len| size.checked_mul(len))
            .and_then(|capacity| Some((capacity, capacity.checked_mul(size_of::<A>())?)))
            .filter(|&(_, byte_size)| byte_size <= isize::MAX as usize)
            .ok_or_else(too_large)?;
        let row_len = shape.iter().skip(1).product();
        let should_mmap = policy.map(|p| p.should_mmap(byte_size)).unwrap_or(false);

        if should_mmap {
            let (dir, setting) = match policy.and_then(|p| p.scratch_dir.clone()) {
                Some(dir) => (dir, "scratch_dir"),
                None => (
                    tempfile::env::temp_dir(),
                    "the environment variable TMPDIR or scratch_dir",
                ),
            };
            let refused = |action: String, err: io::Error| {
                Error::Io(format!(
                    "cannot {action} in '{}' for a memory-mapped column: {err}; \
                     choose another directory with {setting}",
                    dir.display()
                ))
            };
            let file = tempfile::tempfile_in(&dir)
                .map_err(|err| refused("create a temp file".into(), err))?;
            reserve_space(&file, byte_size as u64)
                .map_err(|err| refused(format!("reserve {byte_size} bytes"), err))?;
            let mmap = unsafe { MmapMut::map_mut(&file) }
                .map_err(|err| refused("map a temp file".into(), err))?;
            let ptr = mmap.as_ptr() as *mut A;
            Ok(Self {
                buf: ptr,
                len: 0,
                capacity,
                row_len,
                backing: BufferBacking::Mmap(mmap),
                used_mut_slice: false,
            })
        } else {
            // `vec!` aborts the process where the allocator has no memory. It
            // also takes pages that are zero already and cost nothing until
            // they are written, which filling a reserved `Vec` does not.
            let mut probe = Vec::<A>::new();
            probe.try_reserve_exact(capacity).map_err(|_| too_large())?;
            // The compiler may remove an allocation that nothing uses.
            drop(std::hint::black_box(probe));
            let mut data = vec![A::zero(); capacity];
            let ptr = data.as_mut_ptr();
            Ok(Self {
                buf: ptr,
                len: 0,
                capacity,
                row_len,
                backing: BufferBacking::Heap(data),
                used_mut_slice: false,
            })
        }
    }

    /// Adopt an existing `Vec` as the backing store.
    ///
    /// The buffer is immediately full (`len == capacity`), ready to
    /// `finish` or `into_column`. This is the zero-copy path for
    /// callers that already have a complete `Vec`.
    pub fn from_vec(mut data: Vec<A>) -> Self {
        let capacity = data.len();
        let ptr = data.as_mut_ptr();
        Self {
            buf: ptr,
            len: capacity,
            capacity,
            row_len: 1,
            backing: BufferBacking::Heap(data),
            used_mut_slice: false,
        }
    }

    /// Adopt an existing [`ArcArray`] as the backing store (zero-copy).
    ///
    /// The buffer is immediately full (`len == capacity`), like [`from_vec`](Self::from_vec).
    /// The `ArcArray`'s underlying heap allocation is shared via its internal `Arc` —
    /// no data is copied. The `Arc` drop guard keeps the allocation alive until the
    /// resulting `ArrowBackedArray` (and any clones) are dropped.
    ///
    /// The array must be in standard (C-contiguous) layout. Returns
    /// [`Error::NonContiguousArray`] if not.
    ///
    /// `D` must be `'static` because the drop guard is heap-allocated as a
    /// type-erased `Arc<dyn Allocation>`.
    pub fn from_arc_array<D: Dimension + 'static>(array: ArcArray<A, D>) -> Result<Self> {
        if !array.is_standard_layout() {
            return Err(Error::NonContiguousArray);
        }
        let capacity = array.len();
        // Cast to *mut: ColumnBuffer::buf is typed *mut A for Heap/Mmap write paths.
        // For the Shared variant this pointer is never written through — all write
        // methods fail because len == capacity, and as_mut_slice returns Err.
        let ptr = array.as_ptr() as *mut A;
        let owner: Arc<dyn arrow::alloc::Allocation> = Arc::new(SharedOwner(array));
        Ok(Self {
            buf: ptr,
            len: capacity,
            capacity,
            row_len: 1,
            backing: BufferBacking::Shared(owner),
            used_mut_slice: false,
        })
    }

    pub fn push(&mut self, value: A) -> Result<()> {
        if self.len >= self.capacity {
            return Err(self.full(1));
        }
        // SAFETY: self.len < self.capacity guarantees the offset is in bounds.
        unsafe { *self.buf.add(self.len) = value };
        self.len += 1;
        Ok(())
    }

    pub fn extend_from_slice(&mut self, values: &[A]) -> Result<()> {
        if values.len() > self.remaining() {
            return Err(self.full(values.len()));
        }
        // SAFETY: we checked that values.len() <= self.capacity - self.len,
        // so the destination range is within the allocated backing buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), self.buf.add(self.len), values.len());
        }
        self.len += values.len();
        Ok(())
    }

    /// Fill the buffer by repeating `pattern` exactly `count` times.
    ///
    /// Writes `pattern.len() * count` elements. Returns an error if that
    /// would exceed the buffer's remaining capacity.
    pub fn fill_repeating(&mut self, pattern: &[A], count: usize) -> Result<()> {
        let total = pattern.len().saturating_mul(count);
        if total == 0 {
            return Ok(());
        }
        if total > self.remaining() {
            return Err(self.full(total));
        }
        for _ in 0..count {
            // SAFETY: we verified above that total <= self.capacity - self.len,
            // so each iteration's copy is within bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pattern.as_ptr(),
                    self.buf.add(self.len),
                    pattern.len(),
                );
            }
            self.len += pattern.len();
        }
        Ok(())
    }

    pub fn as_mut_slice(&mut self) -> Result<&mut [A]> {
        if matches!(self.backing, BufferBacking::Shared(_)) {
            return Err(Error::SharedBufferMutation);
        }
        self.used_mut_slice = true;
        // SAFETY: self.buf points to self.capacity valid, initialized elements
        // (zeroed in new()), and `&mut self` excludes every other Rust reference.
        // The numpy arrays of the Python binding hold raw pointers to the memory.
        // The binding uses the slice only while it is attached to the interpreter,
        // where no Python code writes. As for any array that threads share, a numpy
        // loop of another thread that has released the interpreter is not excluded.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.buf, self.capacity) })
    }

    pub fn remaining(&self) -> usize {
        self.capacity - self.len
    }

    fn full(&self, requested: usize) -> Error {
        let (unit, [written, capacity, requested]) =
            self.in_rows([self.len, self.capacity, requested]);
        Error::BufferFull {
            unit,
            written,
            capacity,
            requested,
        }
    }

    /// Numbers of values as numbers of rows, with the name of the unit. If one of them
    /// ends within a row, they stay numbers of values.
    fn in_rows<const N: usize>(&self, counts: [usize; N]) -> (&'static str, [usize; N]) {
        if self.row_len > 0 && counts.iter().all(|count| count % self.row_len == 0) {
            ("rows", counts.map(|count| count / self.row_len))
        } else {
            ("values", counts)
        }
    }

    /// Copy the buffer, with everything written to it so far, into memory of
    /// its own.
    #[cfg(feature = "python")]
    pub(crate) fn duplicate(&self, policy: Option<&MmapPolicy>) -> Result<Self> {
        let mut copy = Self::new(&[self.capacity], policy)?;
        // SAFETY: self.buf points to self.capacity initialized elements. The numpy
        // arrays that make the copy necessary can write to them, under the
        // conditions that `as_mut_slice` states.
        copy.extend_from_slice(unsafe { std::slice::from_raw_parts(self.buf, self.capacity) })?;
        copy.len = self.len;
        copy.row_len = self.row_len;
        copy.used_mut_slice = self.used_mut_slice;
        Ok(copy)
    }

    pub(crate) fn finish<D: Dimension>(self, shape: D) -> Result<ArrowBackedArray<A, D>> {
        let shape_product = shape.size();
        if shape_product != self.capacity {
            return Err(Error::ShapeProductMismatch {
                shape_product,
                capacity: self.capacity,
            });
        }
        if !self.used_mut_slice && self.len < self.capacity {
            let (unit, [written, capacity]) = self.in_rows([self.len, self.capacity]);
            return Err(Error::BufferIncomplete {
                unit,
                written,
                capacity,
            });
        }
        match self.backing {
            BufferBacking::Heap(data) => {
                let buffer = Buffer::from_vec(data);
                let ptr = buffer.as_ptr() as *const A;
                let strides = shape.default_strides();
                Ok(ArrowBackedArray::from_parts(
                    Arc::new(buffer),
                    ptr,
                    shape,
                    strides,
                    false,
                ))
            }
            BufferBacking::Mmap(mmap) => Ok(ArrowBackedArray::from_mmap_mut(mmap, shape)),
            BufferBacking::Shared(owner) => {
                let byte_len = self.capacity * std::mem::size_of::<A>();
                // SAFETY: The owner (ArcArray wrapped in Arc) keeps the heap
                // allocation alive. The pointer was obtained from as_ptr() on a
                // standard-layout array, so it spans `byte_len` contiguous bytes.
                // For zero-length arrays, ndarray returns a non-null dangling
                // pointer (from Vec's allocator), so NonNull::new succeeds.
                let buffer = unsafe {
                    Buffer::from_custom_allocation(
                        std::ptr::NonNull::new(self.buf as *mut u8)
                            .expect("shared backing pointer is non-null"),
                        byte_len,
                        owner,
                    )
                };
                let ptr = buffer.as_ptr() as *const A;
                let strides = shape.default_strides();
                Ok(ArrowBackedArray::from_parts(
                    Arc::new(buffer),
                    ptr,
                    shape,
                    strides,
                    false,
                ))
            }
        }
    }
}

use crate::categorical::CategoricalDtype;
use crate::storage::column_writer::ColumnWriter;
use crate::types::Column;

impl ColumnWriter for ColumnBuffer<f64> {
    fn into_column<D: Dimension>(self, shape: D) -> Result<Column> {
        self.finish(shape).map(|arr| Column::F64(arr.into_dyn()))
    }
}

impl ColumnWriter for ColumnBuffer<i64> {
    fn into_column<D: Dimension>(self, shape: D) -> Result<Column> {
        self.finish(shape).map(|arr| Column::I64(arr.into_dyn()))
    }
}

impl ColumnBuffer<u8> {
    pub fn into_categorical_column<D: Dimension>(
        self,
        shape: D,
        dtype: Arc<CategoricalDtype>,
    ) -> Result<Column> {
        self.finish(shape).map(|arr| Column::Categorical {
            codes: arr.into_dyn(),
            dtype,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::IxDyn;

    /// Without bytes to reserve, `fallocate` fails and `ftruncate` does not.
    #[test]
    fn reserve_space_falls_back_if_the_call_is_refused() {
        let file = tempfile::tempfile().unwrap();
        file.set_len(8).unwrap();
        reserve_space(&file, 0).unwrap();
        assert_eq!(file.metadata().unwrap().len(), 0);
    }

    #[test]
    fn push_and_finish_1d() {
        let mut buf = ColumnBuffer::<f64>::new(&[3], None).unwrap();
        buf.push(1.0).unwrap();
        buf.push(2.0).unwrap();
        buf.push(3.0).unwrap();
        let arr = buf.finish(IxDyn(&[3])).unwrap();
        assert_eq!(arr.view().as_slice().unwrap(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn extend_from_slice_2d() {
        let mut buf = ColumnBuffer::<f64>::new(&[2, 3], None).unwrap();
        buf.extend_from_slice(&[1.0, 2.0, 3.0]).unwrap();
        buf.extend_from_slice(&[4.0, 5.0, 6.0]).unwrap();
        let arr = buf.finish(IxDyn(&[2, 3])).unwrap();
        assert_eq!(arr.view()[[1, 2]], 6.0);
    }

    #[test]
    fn as_mut_slice_random_access() {
        let mut buf = ColumnBuffer::<f64>::new(&[4], None).unwrap();
        let slice = buf.as_mut_slice().expect("buffer is not shared-backed");
        slice[2] = 99.0;
        slice[0] = 11.0;
        slice[1] = 22.0;
        slice[3] = 44.0;
        let arr = buf.finish(IxDyn(&[4])).unwrap();
        assert_eq!(arr.view().as_slice().unwrap(), &[11.0, 22.0, 99.0, 44.0]);
    }

    #[test]
    fn finish_errors_when_incomplete() {
        let mut buf = ColumnBuffer::<f64>::new(&[3], None).unwrap();
        buf.push(1.0).unwrap();
        let err = buf.finish(IxDyn(&[3])).unwrap_err();
        assert!(matches!(err, crate::Error::BufferIncomplete { .. }));
    }

    #[test]
    fn finish_errors_shape_mismatch() {
        let mut buf = ColumnBuffer::<f64>::new(&[6], None).unwrap();
        let slice = buf.as_mut_slice().expect("buffer is not shared-backed");
        for (i, cell) in slice.iter_mut().enumerate() {
            *cell = i as f64;
        }
        let err = buf.finish(IxDyn(&[2, 2])).unwrap_err();
        assert!(matches!(err, crate::Error::ShapeProductMismatch { .. }));
    }

    #[test]
    fn empty_buffer() {
        let buf = ColumnBuffer::<f64>::new(&[0], None).unwrap();
        assert_eq!(buf.remaining(), 0);
        let arr = buf.finish(IxDyn(&[0])).unwrap();
        assert!(arr.is_empty());
    }

    #[test]
    fn u8_buffer() {
        let mut buf = ColumnBuffer::<u8>::new(&[3], None).unwrap();
        buf.extend_from_slice(&[0, 1, 2]).unwrap();
        let arr = buf.finish(IxDyn(&[3])).unwrap();
        assert_eq!(arr.view().as_slice().unwrap(), &[0, 1, 2]);
    }

    #[test]
    fn as_mut_slice_then_finish_skips_len_check() {
        let mut buf = ColumnBuffer::<f64>::new(&[3], None).unwrap();
        let slice = buf.as_mut_slice().expect("buffer is not shared-backed");
        slice[0] = 1.0;
        slice[1] = 2.0;
        slice[2] = 3.0;
        let arr = buf.finish(IxDyn(&[3])).unwrap();
        assert_eq!(arr.view().as_slice().unwrap(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn mmap_backed_buffer_above_threshold() {
        use crate::storage::MmapPolicy;
        let policy = MmapPolicy {
            threshold_bytes: 10, // low threshold for testing
            scratch_dir: None,
        };
        // 3 * 8 bytes = 24 > threshold of 10
        let mut buf = ColumnBuffer::<f64>::new(&[3], Some(&policy)).unwrap();
        buf.extend_from_slice(&[1.0, 2.0, 3.0]).unwrap();
        let arr = buf.finish(IxDyn(&[3])).unwrap();
        assert!(arr.is_mmap());
        assert_eq!(arr.view().as_slice().unwrap(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn heap_backed_buffer_below_threshold() {
        use crate::storage::MmapPolicy;
        let policy = MmapPolicy {
            threshold_bytes: 1000,
            scratch_dir: None,
        };
        let mut buf = ColumnBuffer::<f64>::new(&[3], Some(&policy)).unwrap();
        buf.extend_from_slice(&[1.0, 2.0, 3.0]).unwrap();
        let arr = buf.finish(IxDyn(&[3])).unwrap();
        assert!(!arr.is_mmap());
    }

    #[test]
    fn mmap_backed_as_mut_slice_parallel_write() {
        use crate::storage::MmapPolicy;
        let policy = MmapPolicy {
            threshold_bytes: 10,
            scratch_dir: None,
        };
        let mut buf = ColumnBuffer::<f64>::new(&[4], Some(&policy)).unwrap();
        let slice = buf.as_mut_slice().expect("buffer is not shared-backed");
        slice[0] = 10.0;
        slice[1] = 20.0;
        slice[2] = 30.0;
        slice[3] = 40.0;
        let arr = buf.finish(IxDyn(&[4])).unwrap();
        assert!(arr.is_mmap());
        assert_eq!(arr.view().as_slice().unwrap(), &[10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn mmap_to_heap_roundtrip() {
        use crate::storage::MmapPolicy;
        let policy = MmapPolicy {
            threshold_bytes: 10,
            scratch_dir: None,
        };
        let mut buf = ColumnBuffer::<f64>::new(&[3], Some(&policy)).unwrap();
        buf.extend_from_slice(&[1.0, 2.0, 3.0]).unwrap();
        let arr = buf.finish(IxDyn(&[3])).unwrap();
        assert!(arr.is_mmap());
        let heap_arr = arr.to_heap().unwrap();
        assert!(!heap_arr.is_mmap());
        assert_eq!(heap_arr.view().as_slice().unwrap(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn mmap_backed_buffer_accepts_valid_scratch_dir() {
        let scratch = tempfile::tempdir().unwrap();
        let policy = MmapPolicy {
            threshold_bytes: 10,
            scratch_dir: Some(scratch.path().to_path_buf()),
        };
        // 3 * 8 = 24 bytes > threshold of 10 → mmap path in scratch_dir
        let mut buf = ColumnBuffer::<f64>::new(&[3], Some(&policy)).unwrap();
        buf.extend_from_slice(&[1.0, 2.0, 3.0]).unwrap();
        let arr = buf.finish(IxDyn(&[3])).unwrap();
        assert!(arr.is_mmap());
        assert_eq!(arr.view().as_slice().unwrap(), &[1.0, 2.0, 3.0]);
    }

    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    #[test]
    fn a_mapped_buffer_beyond_the_space_of_its_directory_is_refused() {
        // A tmpfs and APFS refuse a request beyond their size before they take any space.
        #[cfg(target_os = "linux")]
        let directory = std::path::PathBuf::from("/dev/shm");
        #[cfg(target_vendor = "apple")]
        let directory = tempfile::env::temp_dir();
        let Ok(space) = rustix::fs::statfs(&directory) else {
            return;
        };
        #[cfg(target_os = "linux")]
        if space.f_type != 0x0102_1994 {
            return;
        }
        if space.f_blocks == 0 {
            return;
        }
        let byte_size = (space.f_blocks as usize + 1) * space.f_bsize as usize;
        let policy = MmapPolicy {
            threshold_bytes: 0,
            scratch_dir: Some(directory.clone()),
        };
        let Err(Error::Io(message)) = ColumnBuffer::<u8>::new(&[byte_size], Some(&policy)) else {
            panic!("a buffer without space for its data was created");
        };
        let directory = directory.display().to_string();
        for part in [&format!("{byte_size} bytes"), &directory, "scratch_dir"] {
            assert!(message.contains(part), "{message}");
        }
    }

    #[test]
    fn fill_repeating_from_slice() {
        let mut buf = ColumnBuffer::<f64>::new(&[6], None).unwrap();
        buf.fill_repeating(&[1.0, 2.0, 3.0], 2).unwrap();
        let arr = buf.finish(IxDyn(&[6])).unwrap();
        assert_eq!(
            arr.view().as_slice().unwrap(),
            &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn fill_repeating_single_element() {
        let mut buf = ColumnBuffer::<i64>::new(&[4], None).unwrap();
        buf.fill_repeating(&[42], 4).unwrap();
        let arr = buf.finish(IxDyn(&[4])).unwrap();
        assert_eq!(arr.view().as_slice().unwrap(), &[42, 42, 42, 42]);
    }

    #[test]
    fn fill_repeating_overflow_errors() {
        let mut buf = ColumnBuffer::<f64>::new(&[3], None).unwrap();
        let err = buf.fill_repeating(&[1.0, 2.0], 2).unwrap_err();
        assert!(matches!(err, crate::Error::BufferFull { .. }));
    }

    #[test]
    fn fill_repeating_refuses_a_count_that_wraps_around() {
        let mut buf = ColumnBuffer::<f64>::new(&[8], None).unwrap();
        let err = buf.fill_repeating(&[0.0; 8], 1 << 61).unwrap_err();
        assert!(matches!(err, crate::Error::BufferFull { .. }));
    }

    #[test]
    fn a_shape_beyond_the_address_space_is_refused() {
        for shape in [[1 << 40, 1 << 40], [1 << 62, 1]] {
            let result = ColumnBuffer::<f64>::new(&shape, None);
            assert!(matches!(result, Err(Error::ShapeTooLarge { .. })));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_new_buffer_takes_memory_only_where_it_is_written() {
        let resident_kib = || -> usize {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            let line = status.lines().find(|line| line.starts_with("VmRSS"));
            let mut fields = line.unwrap().split_whitespace();
            fields.nth(1).unwrap().parse().unwrap()
        };
        let before = resident_kib();
        let buf = ColumnBuffer::<u8>::new(&[1 << 30], None).unwrap();
        // The other tests of this process take far less than half a gibibyte.
        assert!(resident_kib() < before + (1 << 19));
        drop(buf);
    }

    #[test]
    fn a_shape_beyond_the_memory_is_refused() {
        let result = ColumnBuffer::<f64>::new(&[1 << 50], None);
        assert!(matches!(result, Err(Error::ShapeTooLarge { .. })));
    }

    #[test]
    fn fill_repeating_mmap_backed() {
        use crate::storage::MmapPolicy;
        let policy = MmapPolicy {
            threshold_bytes: 10,
            scratch_dir: None,
        };
        let mut buf = ColumnBuffer::<f64>::new(&[6], Some(&policy)).unwrap();
        buf.fill_repeating(&[1.0, 2.0], 3).unwrap();
        let arr = buf.finish(IxDyn(&[6])).unwrap();
        assert!(arr.is_mmap());
        assert_eq!(
            arr.view().as_slice().unwrap(),
            &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
        );
    }

    #[test]
    fn from_vec_finish_preserves_data() {
        let buf = ColumnBuffer::from_vec(vec![1.0_f64, 2.0, 3.0]);
        assert_eq!(buf.remaining(), 0);
        let arr = buf.finish(IxDyn(&[3])).unwrap();
        assert_eq!(arr.view().as_slice().unwrap(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn from_vec_empty() {
        let buf = ColumnBuffer::from_vec(Vec::<f64>::new());
        assert_eq!(buf.remaining(), 0);
        let arr = buf.finish(IxDyn(&[0])).unwrap();
        assert!(arr.is_empty());
    }

    #[test]
    fn from_vec_shape_mismatch() {
        let buf = ColumnBuffer::from_vec(vec![1.0_f64, 2.0, 3.0]);
        let err = buf.finish(IxDyn(&[2])).unwrap_err();
        assert!(matches!(err, crate::Error::ShapeProductMismatch { .. }));
    }

    #[test]
    fn from_arc_array_1d_finish_preserves_data() {
        use ndarray::Array;
        let arc = Array::from_vec(vec![1.0_f64, 2.0, 3.0])
            .into_dyn()
            .into_shared();
        let buf = ColumnBuffer::from_arc_array(arc).unwrap();
        assert_eq!(buf.remaining(), 0);
        let arr = buf.finish(IxDyn(&[3])).unwrap();
        assert_eq!(arr.view().as_slice().unwrap(), &[1.0, 2.0, 3.0]);
        assert!(!arr.is_mmap());
    }

    #[test]
    fn from_arc_array_2d() {
        use ndarray::Array;
        let arc = Array::from_shape_vec((2, 3), vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("valid shape")
            .into_shared();
        let buf = ColumnBuffer::from_arc_array(arc).unwrap();
        let arr = buf.finish(IxDyn(&[2, 3])).unwrap();
        assert_eq!(arr.view()[[1, 2]], 6.0);
    }

    #[test]
    fn from_arc_array_shared_ref_no_copy() {
        use ndarray::Array;
        let arc = Array::from_vec(vec![10.0_f64, 20.0, 30.0])
            .into_dyn()
            .into_shared();
        let arc2 = arc.clone(); // refcount = 2
        let original_ptr = arc.as_ptr();
        let buf = ColumnBuffer::from_arc_array(arc).unwrap();
        let arr = buf.finish(IxDyn(&[3])).unwrap();
        // Verify zero-copy: ArrowBackedArray points to the same allocation
        assert_eq!(arr.view().as_ptr(), original_ptr);
        // arc2 still valid — data was shared, not moved
        assert_eq!(arc2.as_slice().unwrap(), &[10.0, 20.0, 30.0]);
        assert_eq!(arr.view().as_slice().unwrap(), &[10.0, 20.0, 30.0]);
    }

    #[test]
    fn from_arc_array_non_contiguous_rejected() {
        use ndarray::{Array, ShapeBuilder};
        // Fortran (column-major) order → not standard (C-contiguous) layout.
        let arr = Array::from_shape_vec((3, 2).f(), vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("valid shape")
            .into_dyn()
            .into_shared();
        assert!(!arr.is_standard_layout());
        let result = ColumnBuffer::from_arc_array(arr);
        assert!(matches!(result, Err(crate::Error::NonContiguousArray)));
    }

    #[test]
    fn from_arc_array_push_rejected() {
        use ndarray::Array;
        let arc = Array::from_vec(vec![1.0_f64]).into_dyn().into_shared();
        let mut buf = ColumnBuffer::from_arc_array(arc).unwrap();
        let err = buf.push(2.0).unwrap_err();
        assert!(matches!(err, crate::Error::BufferFull { .. }));
    }

    #[test]
    fn from_arc_array_empty() {
        use ndarray::Array;
        let arc = Array::from_vec(Vec::<f64>::new()).into_dyn().into_shared();
        let buf = ColumnBuffer::from_arc_array(arc).unwrap();
        assert_eq!(buf.remaining(), 0);
        let arr = buf.finish(IxDyn(&[0])).unwrap();
        assert!(arr.is_empty());
    }

    #[test]
    fn from_arc_array_shape_mismatch() {
        use ndarray::Array;
        let arc = Array::from_vec(vec![1.0_f64, 2.0, 3.0])
            .into_dyn()
            .into_shared();
        let buf = ColumnBuffer::from_arc_array(arc).unwrap();
        let err = buf.finish(IxDyn(&[2])).unwrap_err();
        assert!(matches!(err, crate::Error::ShapeProductMismatch { .. }));
    }

    #[test]
    fn from_arc_array_as_mut_slice_returns_error() {
        use ndarray::Array;
        let arc = Array::from_vec(vec![1.0_f64, 2.0, 3.0])
            .into_dyn()
            .into_shared();
        let mut buf = ColumnBuffer::from_arc_array(arc).unwrap();
        let err = buf.as_mut_slice().unwrap_err();
        assert!(matches!(err, crate::Error::SharedBufferMutation));
    }
}
