//! Storage for compressible slot rows. Addresses are local to one allocation.
//! Copies are blocking. The caller finishes any outstanding kernel before moving rows.

use std::alloc::Layout;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Arc;

use lbm_kernels::gpu::Plain;
use lbm_kernels::{KernelError, PinnedBuf};

pub use crate::devbuf::DeviceBuf as CudaBuffer;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Access {
    Coherent,
    Flush,
    Explicit(i32),
}

impl Access {
    pub fn host_visible(self) -> bool {
        !matches!(self, Self::Explicit(_))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Handoff {
    ToDevice,
    ToHost,
}

/// The byte operations of an allocation. Offsets are in bytes, including for CUDA.
pub trait Buffer: Send {
    fn bytes(&self) -> usize;
    fn host(&self) -> Option<&[u8]>;
    fn read_at(&self, offset: usize, out: &mut [u8]) -> Result<(), KernelError>;
    fn write_at(&mut self, offset: usize, data: &[u8]) -> Result<(), KernelError>;
}

/// One allocation domain. A mapped allocation starts zeroed. CUDA callers initialize
/// device storage explicitly. Growth preserves the old prefix.
pub trait Memory: Send + Sync {
    type Buffer: Buffer;
    fn access(&self) -> Access;

    /// Additional placement limit for a mapped pool, in bytes.
    fn capacity(&self) -> Option<u64> {
        None
    }

    fn allocate(&self, layout: Layout) -> Result<Self::Buffer, KernelError>;

    /// Build a larger replacement without invalidating the original on failure.
    fn grow(&self, old: &Self::Buffer, layout: Layout) -> Result<Self::Buffer, KernelError> {
        if layout.size() < old.bytes() {
            return Err(KernelError::invalid("cannot shrink a buffer during growth"));
        }
        let mut new = self.allocate(layout)?;
        self.copy(&mut new, 0, old, 0, old.bytes())?;
        Ok(new)
    }

    /// Copy between distinct allocations. Host-visible sources need no staging.
    fn copy(
        &self,
        dst: &mut Self::Buffer,
        to: usize,
        src: &dyn Buffer,
        from: usize,
        bytes: usize,
    ) -> Result<(), KernelError> {
        check_range(dst.bytes(), to, bytes)?;
        check_range(src.bytes(), from, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        if let Some(data) = src.host() {
            return dst.write_at(to, &data[from..from + bytes]);
        }
        let mut stage = self.staging(bytes.min(8 << 20))?;
        if stage.is_empty() {
            return Err(KernelError::invalid("empty staging buffer"));
        }
        let mut at = 0;
        while at < bytes {
            let n = (bytes - at).min(stage.len());
            src.read_at(from + at, &mut stage[..n])?;
            dst.write_at(to + at, &stage[..n])?;
            at += n;
        }
        Ok(())
    }

    fn staging(&self, bytes: usize) -> Result<Staging, KernelError> {
        Ok(Staging::Host(vec![0; bytes]))
    }

    /// Publish or invalidate the domain's mapped rows at an exclusive pass boundary.
    /// A noncoherent implementation must handle both directions, including fences.
    /// ToHost must also accept a failed ToDevice. The view is valid only for
    /// this call. Keep the host range word up to date in the engine itself.
    fn handoff(
        &self,
        _direction: Handoff,
        _pass: &crate::compute::MappedPass<'_>,
    ) -> Result<(), KernelError> {
        if self.access() == Access::Flush {
            return Err(KernelError::invalid(
                "mapped memory requires cache maintenance",
            ));
        }
        Ok(())
    }
}

pub(crate) fn check_range(len: usize, at: usize, bytes: usize) -> Result<(), KernelError> {
    if at > len || bytes > len - at {
        return Err(KernelError::invalid("buffer range out of bounds"));
    }
    Ok(())
}

pub enum Staging {
    Host(Vec<u8>),
    Pinned(PinnedBuf<u8>),
}

impl Deref for Staging {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Host(b) => b,
            Self::Pinned(b) => b,
        }
    }
}

impl DerefMut for Staging {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Host(b) => b,
            Self::Pinned(b) => b,
        }
    }
}

/// An exclusive, stable mapping. The owner releases the underlying allocation.
pub struct Mapping {
    ptr: NonNull<u8>,
    len: usize,
    _owner: Box<dyn Send + Sync>,
}

// SAFETY: the constructor requires exclusive ownership and thread-safe storage.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    /// # Safety
    /// The owner must keep the zeroed range valid for shared reads and exclusive
    /// writes on any thread until drop. No other user may alias it. The address
    /// must remain stable when the owner moves. The range must be within
    /// one allocation and its length must not exceed isize::MAX.
    pub unsafe fn from_raw(
        ptr: NonNull<u8>,
        len: usize,
        owner: impl Send + Sync + 'static,
    ) -> Self {
        Self {
            ptr,
            len,
            _owner: Box::new(owner),
        }
    }

    fn check(&self, layout: Layout) -> Result<(), KernelError> {
        if self.len != layout.size() || self.ptr.as_ptr().align_offset(layout.align()) != 0 {
            return Err(KernelError::invalid("wrong mapping size or alignment"));
        }
        Ok(())
    }
}

impl Buffer for Mapping {
    fn bytes(&self) -> usize {
        self.len
    }
    fn host(&self) -> Option<&[u8]> {
        // SAFETY: the mapping owns this initialized range for the whole borrow.
        Some(unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) })
    }
    fn read_at(&self, offset: usize, out: &mut [u8]) -> Result<(), KernelError> {
        check_range(self.len, offset, out.len())?;
        out.copy_from_slice(&self.host().expect("mapped")[offset..offset + out.len()]);
        Ok(())
    }
    fn write_at(&mut self, offset: usize, data: &[u8]) -> Result<(), KernelError> {
        check_range(self.len, offset, data.len())?;
        // SAFETY: exclusive access and checked range.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.as_ptr().add(offset), data.len());
        }
        Ok(())
    }
}

pub type Visible = Arc<dyn Memory<Buffer = Mapping>>;

#[derive(Clone, Copy, Default)]
pub struct Host {
    pub node: Option<u32>,
}

impl Memory for Host {
    type Buffer = Mapping;
    fn access(&self) -> Access {
        Access::Coherent
    }

    fn allocate(&self, layout: Layout) -> Result<Mapping, KernelError> {
        let size = layout
            .size()
            .max(1)
            .checked_add(layout.align() - 1)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| KernelError::invalid("host allocation size overflow"))?;
        let mut bytes = vec![0u8; size];
        let at = bytes.as_ptr().align_offset(layout.align());
        let data = &mut bytes[at..at + layout.size()];
        if let Some(node) = self.node {
            // The run reports refusal of the NUMA policy at startup.
            let _ = crate::numa::prefer_node(data, node);
        }
        let ptr = NonNull::from(data).cast();
        // SAFETY: moving the Vec preserves its allocation. Mapping is its only owner.
        Ok(unsafe { Mapping::from_raw(ptr, layout.size(), bytes) })
    }
}

#[derive(Clone, Copy)]
pub struct Cuda(pub i32);

impl Memory for Cuda {
    type Buffer = CudaBuffer;
    fn access(&self) -> Access {
        Access::Explicit(self.0)
    }

    fn allocate(&self, layout: Layout) -> Result<CudaBuffer, KernelError> {
        let buf = CudaBuffer::allocate(self.0, layout.size())?;
        if !(buf.ptr() as usize).is_multiple_of(layout.align()) {
            return Err(KernelError::invalid("CUDA allocation alignment"));
        }
        Ok(buf)
    }

    fn staging(&self, bytes: usize) -> Result<Staging, KernelError> {
        if bytes == 0 {
            return Ok(Staging::Host(Vec::new()));
        }
        Ok(Staging::Pinned(PinnedBuf::new(self.0, bytes)?))
    }
}

/// Typed slot rows. Only sealed, plain numeric types can view the mapping.
pub struct Field<T: Plain> {
    data: Mapping,
    memory: Visible,
    marker: std::marker::PhantomData<T>,
}

impl<T: Plain> Field<T> {
    fn layout(n: usize) -> Result<Layout, KernelError> {
        Layout::array::<T>(n).map_err(|_| KernelError::invalid("field size overflow"))
    }

    pub(crate) fn new(memory: &Visible, n: usize) -> Result<Self, KernelError> {
        let layout = Self::layout(n)?;
        // An absent AA buffer has no backing allocation on the accelerator.
        let data = if n == 0 {
            Host::default().allocate(layout)?
        } else {
            memory.allocate(layout)?
        };
        data.check(layout)?;
        Ok(Self {
            memory: memory.clone(),
            data,
            marker: std::marker::PhantomData,
        })
    }

    pub(crate) fn grown(&self, n: usize) -> Result<Self, KernelError> {
        let layout = Self::layout(n)?;
        let data = self.memory.grow(&self.data, layout)?;
        data.check(layout)?;
        Ok(Self {
            memory: self.memory.clone(),
            data,
            marker: std::marker::PhantomData,
        })
    }

    pub(crate) fn memory(&self) -> &Visible {
        &self.memory
    }

    // Row transfers can run on unused slots. Taking a pointer must not create
    // an exclusive slice over all slots while that thread holds row pointers.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.data.ptr.as_ptr().cast()
    }

    pub fn as_ptr(&self) -> *const T {
        self.data.ptr.as_ptr().cast()
    }

    pub fn len(&self) -> usize {
        self.data.len / size_of::<T>()
    }

    pub fn is_empty(&self) -> bool {
        self.data.len == 0
    }
}

impl<T: Plain> Deref for Field<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        let n = self.data.len / size_of::<T>();
        // SAFETY: Mapping is initialized, T admits all bits and alignment is checked.
        unsafe { std::slice::from_raw_parts(self.data.ptr.as_ptr().cast(), n) }
    }
}

impl<T: Plain> DerefMut for Field<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        let n = self.data.len / size_of::<T>();
        // SAFETY: as for deref, with exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.data.ptr.as_ptr().cast(), n) }
    }
}

impl<T: Plain> Clone for Field<T> {
    fn clone(&self) -> Self {
        let mut copy = Self::new(&self.memory, self.len()).expect("clone slot field");
        copy.copy_from_slice(self);
        copy
    }
}

impl<T: Plain + std::fmt::Debug> std::fmt::Debug for Field<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.deref().fmt(f)
    }
}

impl<T: Plain + PartialEq> PartialEq for Field<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<'a, T: Plain> IntoIterator for &'a Field<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
