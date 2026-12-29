use std::sync::Arc;

use ndarray::Dimension;

use crate::categorical::CategoricalDtype;
use crate::error::Result;
use crate::storage::MmapPolicy;
use crate::storage::column_buffer::ColumnBuffer;
use crate::storage::column_writer::ColumnWriter;
use crate::types::Column;

/// Column buffer for building categorical columns. Wraps a `ColumnBuffer<u8>`
/// and carries the `CategoricalDtype` metadata.
pub struct CategoricalColumnBuffer {
    inner: ColumnBuffer<u8>,
    dtype: Arc<CategoricalDtype>,
}

impl CategoricalColumnBuffer {
    pub fn new(
        shape: &[usize],
        dtype: Arc<CategoricalDtype>,
        policy: Option<&MmapPolicy>,
    ) -> Result<Self> {
        let inner = ColumnBuffer::new(shape, policy)?;
        Ok(Self { inner, dtype })
    }

    /// Push a category value (string), encoding it to a u8 code.
    pub fn push_value(&mut self, value: &str) -> Result<()> {
        let code = self.dtype.encode(value)?;
        self.inner.push(code)
    }

    /// Push a raw u8 code.
    ///
    /// Like every write of codes, returns `Err(InvalidCategoricalCode)` for a
    /// code without a category.
    pub fn push(&mut self, code: u8) -> Result<()> {
        self.dtype.check_codes(&[code])?;
        self.inner.push(code)
    }

    /// Push a slice of raw u8 codes.
    pub fn extend_from_slice(&mut self, codes: &[u8]) -> Result<()> {
        self.dtype.check_codes(codes)?;
        self.inner.extend_from_slice(codes)
    }

    /// Repeat `pattern`, a slice of raw u8 codes, exactly `count` times.
    pub fn fill_repeating(&mut self, pattern: &[u8], count: usize) -> Result<()> {
        self.dtype.check_codes(pattern)?;
        self.inner.fill_repeating(pattern, count)
    }

    /// Direct mutable access to the code buffer. The codes are checked by
    /// `into_column`.
    pub fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        self.inner.as_mut_slice()
    }

    /// Number of elements that can still be pushed.
    pub fn remaining(&self) -> usize {
        self.inner.remaining()
    }

    /// Copy the buffer into memory of its own.
    #[cfg(feature = "python")]
    pub(crate) fn duplicate(&self, policy: Option<&MmapPolicy>) -> Result<Self> {
        Ok(Self {
            inner: self.inner.duplicate(policy)?,
            dtype: Arc::clone(&self.dtype),
        })
    }
}

impl ColumnWriter for CategoricalColumnBuffer {
    fn into_column<D: Dimension>(self, shape: D) -> Result<Column> {
        let codes = self.inner.finish(shape)?;
        self.dtype.check_codes(codes.view())?;
        Ok(Column::Categorical {
            codes: codes.into_dyn(),
            dtype: self.dtype,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DType;
    use ndarray::IxDyn;

    fn test_dtype() -> Arc<CategoricalDtype> {
        Arc::new(CategoricalDtype::new(vec!["left".into(), "right".into()]).unwrap())
    }

    #[test]
    fn push_value_encodes_and_stores() {
        let dtype = test_dtype();
        let mut buf = CategoricalColumnBuffer::new(&[3], dtype, None).unwrap();
        buf.push_value("left").unwrap();
        buf.push_value("right").unwrap();
        buf.push_value("left").unwrap();
        let col = buf.into_column(IxDyn(&[3])).unwrap();
        match col.dtype() {
            DType::Categorical(_) => {}
            other => panic!("expected Categorical, got {other:?}"),
        }
        let (codes, cat_dtype) = col.as_categorical().unwrap();
        assert_eq!(codes.as_slice().unwrap(), &[0, 1, 0]);
        assert_eq!(cat_dtype.categories(), &["left", "right"]);
    }

    #[test]
    fn push_raw_code() {
        let dtype = test_dtype();
        let mut buf = CategoricalColumnBuffer::new(&[2], dtype, None).unwrap();
        buf.push(0).unwrap();
        buf.push(1).unwrap();
        let col = buf.into_column(IxDyn(&[2])).unwrap();
        let (codes, _) = col.as_categorical().unwrap();
        assert_eq!(codes.as_slice().unwrap(), &[0, 1]);
    }

    #[test]
    fn extend_from_slice_codes() {
        let dtype = test_dtype();
        let mut buf = CategoricalColumnBuffer::new(&[3], dtype, None).unwrap();
        buf.extend_from_slice(&[1, 0, 1]).unwrap();
        let col = buf.into_column(IxDyn(&[3])).unwrap();
        let (codes, _) = col.as_categorical().unwrap();
        assert_eq!(codes.as_slice().unwrap(), &[1, 0, 1]);
    }

    #[test]
    fn as_mut_slice_random_access() {
        let dtype = test_dtype();
        let mut buf = CategoricalColumnBuffer::new(&[3], dtype, None).unwrap();
        let slice = buf.as_mut_slice().expect("buffer is not shared-backed");
        slice[0] = 1;
        slice[1] = 0;
        slice[2] = 1;
        let col = buf.into_column(IxDyn(&[3])).unwrap();
        let (codes, _) = col.as_categorical().unwrap();
        assert_eq!(codes.as_slice().unwrap(), &[1, 0, 1]);
    }

    #[test]
    fn push_value_unknown_category_errors() {
        let dtype = test_dtype();
        let mut buf = CategoricalColumnBuffer::new(&[1], dtype, None).unwrap();
        let err = buf.push_value("unknown").unwrap_err();
        assert!(matches!(err, crate::Error::UnknownCategory(_)));
    }

    #[test]
    fn a_code_without_a_category_is_refused() {
        let invalid = crate::Error::InvalidCategoricalCode {
            key: None,
            code: 2,
            categories: 2,
        };
        let mut buf = CategoricalColumnBuffer::new(&[2], test_dtype(), None).unwrap();
        assert_eq!(buf.push(2).unwrap_err(), invalid);
        assert_eq!(buf.extend_from_slice(&[0, 2]).unwrap_err(), invalid);
        assert_eq!(buf.fill_repeating(&[2], 2).unwrap_err(), invalid);
        assert_eq!(buf.remaining(), 2);
        buf.as_mut_slice().unwrap()[1] = 2;
        assert_eq!(buf.into_column(IxDyn(&[2])).unwrap_err(), invalid);
    }

    #[test]
    fn remaining_tracks_push() {
        let dtype = test_dtype();
        let mut buf = CategoricalColumnBuffer::new(&[3], dtype, None).unwrap();
        assert_eq!(buf.remaining(), 3);
        buf.push_value("left").unwrap();
        assert_eq!(buf.remaining(), 2);
    }

    #[test]
    fn mmap_backed_categorical() {
        use crate::storage::MmapPolicy;
        let dtype = test_dtype();
        let policy = MmapPolicy {
            threshold_bytes: 1, // very low
            scratch_dir: None,
        };
        let mut buf = CategoricalColumnBuffer::new(&[3], dtype, Some(&policy)).unwrap();
        buf.push_value("left").unwrap();
        buf.push_value("right").unwrap();
        buf.push_value("left").unwrap();
        let col = buf.into_column(IxDyn(&[3])).unwrap();
        assert!(col.is_mmap());
    }
}
