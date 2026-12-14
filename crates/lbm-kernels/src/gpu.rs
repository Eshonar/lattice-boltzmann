//! One level on a CUDA device: buffers, transfers, the two phases, swap, synchronisation
//! and timing. Kernel launches are queued on the level's stream and return at once; `sync`,
//! a download or `timer_stop` waits for them.
//!
//! For a level shared with another device (`docs/DESIGN.md` section 7.2) there are patch
//! lists ([`GpuPatchList`]: the phases on a set of patches that is not a range) and exchange
//! links ([`GpuSendLink`], [`GpuRecvLink`]: pack, copy over the bus on a stream of its own,
//! unpack), plus marks in the queue to tell compute time from waiting.

use std::ffi::CStr;
use std::ops::{Deref, DerefMut, Range};
use std::os::raw::{c_char, c_void};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use lbm_core::{NBR, PATCH_CELLS};

use crate::error::{KernelError, check};
use crate::ffi::{self, LBM_NBR_MAX, NbrIx};
use crate::level::{F_PER_PATCH, HostLevel, M_PER_PATCH, check_flags, check_nbr, isolated_nbr};
use crate::params::{Kernels, Params, Storage};
use crate::patchlist::{PatchList, SlotList};

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub device_index: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multiprocessor_count: i32,
    pub warp_size: i32,
}

pub fn gpu_count() -> Result<i32, KernelError> {
    let mut n = 0i32;
    // SAFETY: valid out pointer.
    check(unsafe { ffi::lbm_gpu_count(&mut n) })?;
    Ok(n)
}

pub fn gpu_info(device: i32) -> Result<GpuInfo, KernelError> {
    let mut raw = ffi::LbmGpuInfo {
        name: [0 as c_char; 128],
        total_bytes: 0,
        free_bytes: 0,
        device_index: 0,
        sm_major: 0,
        sm_minor: 0,
        multiprocessor_count: 0,
        warp_size: 0,
        reserved: 0,
    };
    // SAFETY: valid out pointer to a struct with the C layout.
    check(unsafe { ffi::lbm_gpu_get_info(device, &mut raw) })?;
    // SAFETY: the library NUL-terminates the name.
    let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(GpuInfo {
        name,
        total_bytes: raw.total_bytes,
        free_bytes: raw.free_bytes,
        device_index: raw.device_index,
        sm_major: raw.sm_major,
        sm_minor: raw.sm_minor,
        multiprocessor_count: raw.multiprocessor_count,
        warp_size: raw.warp_size,
    })
}

/// True if the GPU kernels were built with FMA contraction (`LBM_FMAD=1`). CPU and GPU
/// results then agree to rounding error only.
pub fn gpu_fmad_enabled() -> bool {
    let mut v = 0i32;
    // SAFETY: valid out pointer. The call fails only on a null pointer.
    let rc = unsafe { ffi::lbm_gpu_fmad_enabled(&mut v) };
    debug_assert_eq!(rc, ffi::LBM_OK);
    v != 0
}

/// False when the kernels were built without CUDA (`LBM_GPU=0`, or no CUDA Toolkit where
/// that is allowed: see `build.rs`). [`gpu_count`] then gives 0 and every other GPU function
/// fails with `LBM_ERR_NO_DEVICE`.
pub const fn gpu_built() -> bool {
    cfg!(not(lbm_cpu_only))
}

/// For a test, or the part of one, that cannot do without a CUDA device: whether it can
/// go on. Built without CUDA there is nothing to test; the function says so and the test
/// is to leave that part out. Built with CUDA, a machine without a device fails the test
/// here, so that a GPU that has gone missing does not pass as a skipped test.
pub fn gpu_for_test() -> bool {
    if !gpu_built() {
        println!("built without CUDA: what needs a GPU is skipped");
        return false;
    }
    assert!(gpu_count().is_ok_and(|n| n >= 1), "no CUDA device found");
    true
}

/// A device buffer of a level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Buffer {
    FSrc,
    FDst,
    M,
    Flags,
    Nbr,
    Wall,
}

impl Buffer {
    fn code(self) -> i32 {
        match self {
            Buffer::FSrc => ffi::LBM_BUF_F_SRC,
            Buffer::FDst => ffi::LBM_BUF_F_DST,
            Buffer::M => ffi::LBM_BUF_M,
            Buffer::Flags => ffi::LBM_BUF_FLAGS,
            Buffer::Nbr => ffi::LBM_BUF_NBR,
            Buffer::Wall => ffi::LBM_BUF_WALL,
        }
    }

    /// Bytes per patch (per row for the wall table).
    fn stride_bytes(self) -> usize {
        match self {
            Buffer::FSrc | Buffer::FDst => F_PER_PATCH * 8,
            Buffer::M => M_PER_PATCH * 8,
            Buffer::Flags => PATCH_CELLS,
            Buffer::Nbr => NBR * size_of::<NbrIx>(),
            Buffer::Wall => 24,
        }
    }
}

/// How GPU threads map to cells (`docs/spec/layout.md` section 7). The results do not
/// depend on the layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuLayout {
    /// One patch per block: 64 threads, thread index = cell index.
    PatchPerBlock,
    /// Four patches per block: 256 threads.
    FourPatchesPerBlock,
    /// One warp per patch: 32 threads per block, each thread handles two cells.
    WarpPerPatch,
    /// Four patches per block, one warp each: 128 threads.
    FourWarpsPerBlock,
}

impl GpuLayout {
    pub const ALL: [GpuLayout; 4] = [
        GpuLayout::PatchPerBlock,
        GpuLayout::FourPatchesPerBlock,
        GpuLayout::WarpPerPatch,
        GpuLayout::FourWarpsPerBlock,
    ];

    fn code(self) -> i32 {
        match self {
            GpuLayout::PatchPerBlock => ffi::LBM_LAYOUT_PATCH_BLOCK,
            GpuLayout::FourPatchesPerBlock => ffi::LBM_LAYOUT_4PATCH_BLOCK,
            GpuLayout::WarpPerPatch => ffi::LBM_LAYOUT_WARP_PATCH,
            GpuLayout::FourWarpsPerBlock => ffi::LBM_LAYOUT_4WARP_BLOCK,
        }
    }
}

/// Element types that may be copied to and from device buffers as raw bytes.
pub trait Plain: Copy + Send + Sync + 'static + private::Sealed {}
mod private {
    pub trait Sealed {}
}
macro_rules! plain {
    ($($t:ty),*) => { $(impl private::Sealed for $t {} impl Plain for $t {})* };
}
plain!(u8, u32, i32, u64, i64, f64, f32, [f64; 3]);

/// Gives every [`GpuLevel`] a number, so that a list or link handle is accepted only by the
/// level it was made for.
static NEXT_LEVEL_TAG: AtomicU64 = AtomicU64::new(1);

/// A [`PatchList`] on the device of one [`GpuLevel`]. The level owns the device memory; the
/// handle only names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuPatchList {
    id: i32,
    level: u64,
    len: usize,
}

impl GpuPatchList {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// The buffer kind an exchange link packs from or unpacks into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkData {
    /// Elements of the macroscopic buffer.
    M,
    /// Slots of a distribution buffer; `F_src` or `F_dst` is chosen at each use.
    F,
}

impl LinkData {
    fn code(self) -> i32 {
        match self {
            LinkData::M => ffi::LBM_BUF_M,
            LinkData::F => ffi::LBM_BUF_F_DST,
        }
    }
}

/// A device-to-host exchange link of one [`GpuLevel`]: [`GpuLevel::link_send`] packs on the
/// device and copies to a pinned host buffer on the link's own stream,
/// [`GpuLevel::link_wait`] hands the buffer out once the copy has arrived.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSendLink {
    id: i32,
    level: u64,
    len: usize,
}

/// A host-to-device exchange link of one [`GpuLevel`]: fill [`GpuLevel::link_buffer_mut`],
/// start the copy with [`GpuLevel::link_upload`], queue the unpack with
/// [`GpuLevel::link_unpack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuRecvLink {
    id: i32,
    level: u64,
    len: usize,
}

macro_rules! link_size {
    ($($t:ty),*) => { $(impl $t {
        /// Elements the link moves per use.
        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        /// Bytes the link moves per use.
        pub fn bytes(&self) -> u64 {
            self.len as u64 * 8
        }
    })* };
}
link_size!(GpuSendLink, GpuRecvLink);

/// Device-side times of the last use of a link, in seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinkTimes {
    /// The copy over the bus.
    pub copy: f64,
    /// How long the level's stream stood at the unpack before the data had arrived (receive
    /// links; 0 for send links).
    pub stream_wait: f64,
}

/// Number of marks of a level ([`GpuLevel::mark`]).
pub const GPU_MARKS: usize = ffi::LBM_GPU_MARKS as usize;

/// The buffers of one level on a GPU. Dropping the handle waits for queued work and frees
/// the device memory.
pub struct GpuLevel {
    raw: NonNull<ffi::LbmGpuLevel>,
    device: i32,
    n_patches: usize,
    n_wall: usize,
    storage: Storage,
    tag: u64,
}

// SAFETY: the handle owns its device resources; every library call selects the device for
// the calling thread first. `&mut self` on all mutating calls prevents overlapping use.
unsafe impl Send for GpuLevel {}

impl GpuLevel {
    /// Allocates zero-filled buffers for `n_patches` patches and `n_wall` wall rows. The
    /// neighbour table starts with no neighbours.
    pub fn new(
        device: i32,
        n_patches: usize,
        n_wall: usize,
        storage: Storage,
    ) -> Result<Self, KernelError> {
        if n_patches == 0 || n_patches > LBM_NBR_MAX as usize {
            return Err(KernelError::invalid(format!(
                "GpuLevel: {n_patches} patches"
            )));
        }
        if n_wall > 254 {
            return Err(KernelError::invalid(
                "GpuLevel: more than 254 wall-velocity rows",
            ));
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check(unsafe {
            ffi::lbm_gpu_level_create(device, n_patches as u64, n_wall as u32, &mut raw)
        })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| KernelError::invalid("GpuLevel: library returned a null handle"))?;
        let mut level = GpuLevel {
            raw,
            device,
            n_patches,
            n_wall,
            storage,
            tag: NEXT_LEVEL_TAG.fetch_add(1, Ordering::Relaxed),
        };
        // The library leaves the table all -1; the kernels need the centre entries.
        level.upload(Buffer::Nbr, 0, &isolated_nbr(n_patches))?;
        Ok(level)
    }

    /// A device copy of a host level: same sizes, all buffers uploaded.
    pub fn from_host(device: i32, host: &mut HostLevel) -> Result<Self, KernelError> {
        let mut level = GpuLevel::new(
            device,
            host.n_patches(),
            host.wall_u().len(),
            host.storage(),
        )?;
        level.upload_level(host)?;
        Ok(level)
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn n_patches(&self) -> usize {
        self.n_patches
    }

    pub fn storage(&self) -> Storage {
        self.storage
    }

    /// Device memory held by the level in bytes.
    pub fn bytes(&self) -> Result<u64, KernelError> {
        let mut b = 0u64;
        // SAFETY: live handle, valid out pointer.
        check(unsafe { ffi::lbm_gpu_level_bytes(self.raw.as_ptr(), &mut b) })?;
        Ok(b)
    }

    pub fn set_layout(&mut self, layout: GpuLayout) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_level_set_layout(self.raw.as_ptr(), layout.code()) })
    }

    /// Selects the compiled copies of phase (b); the default is [`Kernels::Specialised`].
    /// All choices give the same bits. The specialised copies serve the layouts with 64
    /// threads per patch, fp64 slots, and integers up to [`crate::RangeCheck::On`]; other
    /// runs take the generic copy. [`Kernels::SubgridPass`] allocates 8 bytes per cell at
    /// the first phase (b) with the subgrid model and keeps them until another choice.
    /// [`Kernels::Shared`] applies to the integer runs with those layouts and checks.
    pub fn set_kernels(&mut self, kernels: Kernels) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_level_set_kernels(self.raw.as_ptr(), kernels.code()) })
    }

    /// The interior test of every patch as the device computes it from the flags and the
    /// neighbour table it holds (see [`HostLevel::interior_mask`]). Waits for the level's
    /// stream.
    pub fn interior_mask(&mut self) -> Result<Vec<u8>, KernelError> {
        let mut out = vec![0u8; self.n_patches];
        // SAFETY: live handle; `out` holds n_patches bytes.
        check(unsafe { ffi::lbm_gpu_interior_mask(self.raw.as_ptr(), out.as_mut_ptr()) })?;
        Ok(out)
    }

    // ------------------------------------------------------------------------ transfers

    /// Uploads every buffer of `host` (both F buffers, M, flags, neighbours, wall table,
    /// wall-node bits).
    pub fn upload_level(&mut self, host: &mut HostLevel) -> Result<(), KernelError> {
        self.same_shape(host)?;
        host.validate()?;
        self.upload(Buffer::FSrc, 0, host.f_src_bits())?;
        self.upload(Buffer::FDst, 0, host.f_dst_bits())?;
        self.upload(Buffer::M, 0, host.m())?;
        self.upload(Buffer::Flags, 0, host.flags())?;
        self.upload(Buffer::Nbr, 0, host.nbr())?;
        self.upload(Buffer::Wall, 0, host.wall_u())?;
        // wall nodes (wall_kernel.md W2): an empty host mask removes the device's
        let mask = host.wall_mask();
        self.set_wall_mask((!mask.is_empty()).then_some(mask))?;
        self.set_origin(host.origin())
    }

    /// Sets or removes the patch origins on the device (`[P][3]`, see
    /// [`HostLevel::set_origin`]).
    pub fn set_origin(&mut self, origin: Option<&[i32]>) -> Result<(), KernelError> {
        let ptr = match origin {
            Some(o) if o.len() != 3 * self.n_patches => {
                return Err(KernelError::invalid(format!(
                    "GpuLevel::set_origin: {} entries for {} patches",
                    o.len(),
                    self.n_patches
                )));
            }
            Some(o) => o.as_ptr(),
            None => std::ptr::null(),
        };
        // SAFETY: live handle; the origins hold 3 n_patches entries or are null.
        check(unsafe { ffi::lbm_gpu_level_set_origin(self.raw.as_ptr(), ptr) })
    }

    /// Uploads `F_src` of a patch range from the host level.
    pub fn upload_f(&mut self, host: &HostLevel, patches: Range<usize>) -> Result<(), KernelError> {
        self.same_shape(host)?;
        let data = slice_of(host.f_src_bits(), &patches, F_PER_PATCH)?;
        self.upload(Buffer::FSrc, patches.start, data)
    }

    /// Downloads `F_src` of a patch range into the host level's `F_src`.
    pub fn download_f(
        &mut self,
        host: &mut HostLevel,
        patches: Range<usize>,
    ) -> Result<(), KernelError> {
        self.same_shape(host)?;
        let data = slice_of_mut(host.f_src_bits_mut(), &patches, F_PER_PATCH)?;
        self.download(Buffer::FSrc, patches.start, data)
    }

    /// Downloads M of a patch range into the host level.
    pub fn download_m(
        &mut self,
        host: &mut HostLevel,
        patches: Range<usize>,
    ) -> Result<(), KernelError> {
        self.same_shape(host)?;
        let data = slice_of_mut(host.m_mut(), &patches, M_PER_PATCH)?;
        self.download(Buffer::M, patches.start, data)
    }

    /// Uploads the wall-velocity table (for walls whose velocity changes in time).
    pub fn upload_wall(&mut self, wall_u: &[[f64; 3]]) -> Result<(), KernelError> {
        self.upload(Buffer::Wall, 0, wall_u)
    }

    /// Copies `data` into a device buffer starting at patch (or wall row) `first` and waits
    /// for the copy. `data` must hold whole patches. Flags and neighbour entries are checked,
    /// because the kernels index device memory with them.
    pub fn upload<T: Plain>(
        &mut self,
        buffer: Buffer,
        first: usize,
        data: &[T],
    ) -> Result<(), KernelError> {
        let count = self.count_of::<T>(buffer, first, data.len())?;
        match buffer {
            Buffer::Flags => check_flags(cast_slice::<T, u8>(data), self.n_wall)?,
            Buffer::Nbr => check_nbr(cast_slice::<T, NbrIx>(data), first, self.n_patches)?,
            _ => {}
        }
        // SAFETY: `data` covers `count` patches of this buffer (checked by count_of) and the
        // copy has completed when the call returns.
        unsafe { self.upload_raw(buffer, first, count, data.as_ptr().cast(), true) }
    }

    /// Copies a device buffer range starting at patch (or wall row) `first` into `data` and
    /// waits for the copy and for everything queued before it.
    pub fn download<T: Plain>(
        &mut self,
        buffer: Buffer,
        first: usize,
        data: &mut [T],
    ) -> Result<(), KernelError> {
        let count = self.count_of::<T>(buffer, first, data.len())?;
        // SAFETY: as in upload.
        unsafe { self.download_raw(buffer, first, count, data.as_mut_ptr().cast(), true) }
    }

    /// Queues a host-to-device copy of `count` patches (rows) on the level's stream.
    ///
    /// # Safety
    /// `host` must point at `count` patches of the buffer's element type. With
    /// `blocking == false` it must be pinned memory ([`PinnedBuf`]) and stay valid and
    /// unmodified until [`GpuLevel::sync`] returns. Flags and neighbour entries must be
    /// valid for this level (`-1` or a patch index; solid flags within the wall table).
    pub unsafe fn upload_raw(
        &mut self,
        buffer: Buffer,
        first: usize,
        count: usize,
        host: *const c_void,
        blocking: bool,
    ) -> Result<(), KernelError> {
        let (first, count) = (first as u64, count as u64);
        // SAFETY: live handle; the caller guarantees `host`. The library checks the range.
        check(unsafe {
            ffi::lbm_gpu_upload(
                self.raw.as_ptr(),
                buffer.code(),
                first,
                count,
                host,
                blocking as i32,
            )
        })
    }

    /// Queues a device-to-host copy of `count` patches (rows) on the level's stream.
    ///
    /// # Safety
    /// `host` must point at writable memory for `count` patches of the buffer's element
    /// type. With `blocking == false` it must be pinned memory and must not be read or
    /// freed until [`GpuLevel::sync`] returns.
    pub unsafe fn download_raw(
        &mut self,
        buffer: Buffer,
        first: usize,
        count: usize,
        host: *mut c_void,
        blocking: bool,
    ) -> Result<(), KernelError> {
        let (first, count) = (first as u64, count as u64);
        // SAFETY: live handle; the caller guarantees `host`. The library checks the range.
        check(unsafe {
            ffi::lbm_gpu_download(
                self.raw.as_ptr(),
                buffer.code(),
                first,
                count,
                host,
                blocking as i32,
            )
        })
    }

    // --------------------------------------------------------------------------- phases

    /// Phase (a) on all patches: density and velocity into M.
    pub fn macro_pass(&mut self, params: &Params) -> Result<(), KernelError> {
        self.macro_range(params, 0..self.n_patches)
    }

    /// Phase (a) on a patch range.
    pub fn macro_range(
        &mut self,
        params: &Params,
        patches: Range<usize>,
    ) -> Result<(), KernelError> {
        let prm = params.to_ffi(self.storage)?;
        let (b, e) = (patches.start as u64, patches.end as u64);
        // SAFETY: live handle, valid params pointer. The library checks the range.
        check(unsafe { ffi::lbm_gpu_macro(self.raw.as_ptr(), &prm.prm, b, e) })
    }

    /// Phase (b) on all patches: gradient, collision, push into `F_dst`.
    pub fn collide_push(&mut self, params: &Params) -> Result<(), KernelError> {
        self.collide_push_range(params, 0..self.n_patches)
    }

    /// Phase (b) on a patch range.
    pub fn collide_push_range(
        &mut self,
        params: &Params,
        patches: Range<usize>,
    ) -> Result<(), KernelError> {
        let prm = params.to_ffi(self.storage)?;
        let (b, e) = (patches.start as u64, patches.end as u64);
        // SAFETY: live handle, valid params pointer. The library checks the range.
        check(unsafe { ffi::lbm_gpu_collide_push(self.raw.as_ptr(), &prm.prm, b, e) })
    }

    /// Range flags ([`crate::range`]) of all integer phases run on this level since it was
    /// created or the flags were cleared; zero when every cell stayed in range. Waits for
    /// the queued work.
    pub fn range_flags(&mut self) -> Result<u32, KernelError> {
        let mut flags = 0u32;
        // SAFETY: live handle, valid out pointer.
        check(unsafe { ffi::lbm_gpu_range_flags(self.raw.as_ptr(), &mut flags) })?;
        Ok(flags)
    }

    /// Waits for the queued work and sets the range flags to zero.
    pub fn clear_range_flags(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_range_flags_clear(self.raw.as_ptr()) })
    }

    /// Exchanges the roles of `F_src` and `F_dst`.
    pub fn swap(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_swap(self.raw.as_ptr()) })
    }

    /// One time step: phase (a), phase (b), swap. Does not wait for the device.
    pub fn step(&mut self, params: &Params) -> Result<(), KernelError> {
        self.macro_pass(params)?;
        self.collide_push(params)?;
        self.swap()
    }

    /// Waits for everything queued on the level's stream; reports errors raised meanwhile.
    pub fn sync(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_sync(self.raw.as_ptr()) })
    }

    /// Marks the start of a timed section in the level's queue.
    pub fn timer_start(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_timer_start(self.raw.as_ptr()) })
    }

    /// Waits for everything queued since [`GpuLevel::timer_start`] and returns the seconds
    /// the device spent on it.
    pub fn timer_stop(&mut self) -> Result<f64, KernelError> {
        let mut s = 0.0f64;
        // SAFETY: live handle, valid out pointer.
        check(unsafe { ffi::lbm_gpu_timer_stop(self.raw.as_ptr(), &mut s) })?;
        Ok(s)
    }

    // ---------------------------------------------------------------------- patch lists

    /// Copies a patch list to the device. The list stays valid until it is destroyed or the
    /// level is dropped.
    pub fn create_patch_list(&mut self, patches: &PatchList) -> Result<GpuPatchList, KernelError> {
        if patches.bound() > self.n_patches {
            return Err(KernelError::invalid(format!(
                "GpuLevel: patch list reaches patch {}, outside 0..{}",
                patches.bound() - 1,
                self.n_patches
            )));
        }
        let mut id = -1i32;
        // SAFETY: live handle; the slice holds `len` entries, which the library copies.
        check(unsafe {
            ffi::lbm_gpu_patch_list_create(
                self.raw.as_ptr(),
                patches.as_slice().as_ptr(),
                patches.len() as u64,
                &mut id,
            )
        })?;
        Ok(GpuPatchList {
            id,
            level: self.tag,
            len: patches.len(),
        })
    }

    /// Frees a patch list after waiting for the level's queue.
    pub fn destroy_patch_list(&mut self, list: GpuPatchList) -> Result<(), KernelError> {
        self.owns(list.level, "patch list")?;
        // SAFETY: live handle. The library checks the list number.
        check(unsafe { ffi::lbm_gpu_patch_list_destroy(self.raw.as_ptr(), list.id) })
    }

    /// Phase (a) on the patches of a list.
    pub fn macro_list(&mut self, params: &Params, list: &GpuPatchList) -> Result<(), KernelError> {
        self.owns(list.level, "patch list")?;
        let prm = params.to_ffi(self.storage)?;
        // SAFETY: live handle, valid params pointer. The library checks the list number.
        check(unsafe { ffi::lbm_gpu_macro_list(self.raw.as_ptr(), &prm.prm, list.id) })
    }

    /// Phase (b) on the patches of a list.
    pub fn collide_push_list(
        &mut self,
        params: &Params,
        list: &GpuPatchList,
    ) -> Result<(), KernelError> {
        self.owns(list.level, "patch list")?;
        let prm = params.to_ffi(self.storage)?;
        // SAFETY: live handle, valid params pointer. The library checks the list number.
        check(unsafe { ffi::lbm_gpu_collide_push_list(self.raw.as_ptr(), &prm.prm, list.id) })
    }

    // ------------------------------------------------------------------- exchange links

    /// A link that packs the elements `index` of M or F on the device and copies them to a
    /// pinned host buffer.
    pub fn create_send_link(
        &mut self,
        data: LinkData,
        index: &SlotList,
    ) -> Result<GpuSendLink, KernelError> {
        let id = self.create_link(ffi::LBM_LINK_SEND, data, index)?;
        Ok(GpuSendLink {
            id,
            level: self.tag,
            len: index.len(),
        })
    }

    /// A link that copies a pinned host buffer to the device and unpacks it into the
    /// elements `index` of M or F. The elements must be distinct.
    pub fn create_recv_link(
        &mut self,
        data: LinkData,
        index: &SlotList,
    ) -> Result<GpuRecvLink, KernelError> {
        if !index.is_distinct() {
            return Err(KernelError::invalid(
                "GpuLevel: a receive link names an element twice",
            ));
        }
        let id = self.create_link(ffi::LBM_LINK_RECV, data, index)?;
        Ok(GpuRecvLink {
            id,
            level: self.tag,
            len: index.len(),
        })
    }

    fn create_link(
        &mut self,
        dir: i32,
        data: LinkData,
        index: &SlotList,
    ) -> Result<i32, KernelError> {
        let mut id = -1i32;
        // SAFETY: live handle; the slice holds `len` indices, which the library checks
        // against the buffer size and copies.
        check(unsafe {
            ffi::lbm_gpu_link_create(
                self.raw.as_ptr(),
                dir,
                data.code(),
                index.as_slice().as_ptr(),
                index.len() as u64,
                &mut id,
            )
        })?;
        Ok(id)
    }

    /// Frees a send link after waiting for the level's queue and the link's copy.
    pub fn destroy_send_link(&mut self, link: GpuSendLink) -> Result<(), KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle. The library checks the link number.
        check(unsafe { ffi::lbm_gpu_link_destroy(self.raw.as_ptr(), link.id) })
    }

    /// Frees a receive link after waiting for the level's queue and the link's copy.
    pub fn destroy_recv_link(&mut self, link: GpuRecvLink) -> Result<(), KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle. The library checks the link number.
        check(unsafe { ffi::lbm_gpu_link_destroy(self.raw.as_ptr(), link.id) })
    }

    /// Packs the link's elements from `buffer` as it is after everything queued so far and
    /// starts the copy to the host on the link's stream. Returns at once.
    pub fn link_send(&mut self, link: &GpuSendLink, buffer: Buffer) -> Result<(), KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle. The library checks the link number and the buffer kind.
        check(unsafe { ffi::lbm_gpu_link_send(self.raw.as_ptr(), link.id, buffer.code()) })
    }

    /// True if the data of the last [`GpuLevel::link_send`] has arrived on the host.
    pub fn link_ready(&mut self, link: &GpuSendLink) -> Result<bool, KernelError> {
        self.owns(link.level, "link")?;
        let mut ready = 0i32;
        // SAFETY: live handle, valid out pointer.
        check(unsafe { ffi::lbm_gpu_link_ready(self.raw.as_ptr(), link.id, &mut ready) })?;
        Ok(ready != 0)
    }

    /// The data of the last [`GpuLevel::link_send`], in the order of the link's index list,
    /// and the seconds this call had to wait for it (0 if it had arrived).
    pub fn link_wait(&mut self, link: &GpuSendLink) -> Result<(&[u64], f64), KernelError> {
        let waited = if self.link_ready(link)? {
            0.0
        } else {
            let start = Instant::now();
            // SAFETY: live handle. The library checks the link number.
            check(unsafe { ffi::lbm_gpu_link_wait(self.raw.as_ptr(), link.id) })?;
            start.elapsed().as_secs_f64()
        };
        let (ptr, len) = self.link_host(link.id)?;
        // SAFETY: the link's host buffer holds `len` initialised elements and lives as long
        // as the link, which cannot be destroyed while `self` is borrowed. The copy into it
        // has finished, and a new one needs `&mut self`.
        Ok((unsafe { std::slice::from_raw_parts(ptr, len) }, waited))
    }

    /// The host buffer of a receive link, to be filled in the order of the link's index
    /// list. Waits for a copy that is still reading the buffer.
    pub fn link_buffer_mut(&mut self, link: &GpuRecvLink) -> Result<&mut [u64], KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle. The library checks the link number.
        check(unsafe { ffi::lbm_gpu_link_wait(self.raw.as_ptr(), link.id) })?;
        let (ptr, len) = self.link_host(link.id)?;
        // SAFETY: as in link_wait; no copy is reading the buffer, and the next upload needs
        // `&mut self`.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    /// Starts the copy of the link's host buffer to the device on the link's stream.
    /// Returns at once.
    pub fn link_upload(&mut self, link: &GpuRecvLink) -> Result<(), KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle; the host buffer belongs to the link and cannot be touched
        // from safe code while the copy runs (link_buffer_mut waits for it).
        check(unsafe { ffi::lbm_gpu_link_upload(self.raw.as_ptr(), link.id) })
    }

    /// Queues the unpack of the uploaded data into `buffer` on the level's stream, after
    /// everything queued so far. The stream waits for the copy only if it has not arrived
    /// by then. Returns at once. One unpack per upload.
    pub fn link_unpack(&mut self, link: &GpuRecvLink, buffer: Buffer) -> Result<(), KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle. The library checks the link number, the buffer kind and that
        // an upload is pending; the indices were checked when the link was made.
        check(unsafe { ffi::lbm_gpu_link_unpack(self.raw.as_ptr(), link.id, buffer.code()) })
    }

    /// Device-side times of the last use of a send link. Waits for it to finish.
    pub fn send_times(&mut self, link: &GpuSendLink) -> Result<LinkTimes, KernelError> {
        self.owns(link.level, "link")?;
        self.link_times(link.id)
    }

    /// Device-side times of the last use of a receive link. Waits for it to finish.
    pub fn recv_times(&mut self, link: &GpuRecvLink) -> Result<LinkTimes, KernelError> {
        self.owns(link.level, "link")?;
        self.link_times(link.id)
    }

    fn link_times(&mut self, id: i32) -> Result<LinkTimes, KernelError> {
        let mut t = LinkTimes::default();
        // SAFETY: live handle, valid out pointers.
        check(unsafe {
            ffi::lbm_gpu_link_times(self.raw.as_ptr(), id, &mut t.copy, &mut t.stream_wait)
        })?;
        Ok(t)
    }

    fn link_host(&mut self, id: i32) -> Result<(*mut u64, usize), KernelError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut count = 0u64;
        // SAFETY: live handle, valid out pointers.
        check(unsafe { ffi::lbm_gpu_link_host(self.raw.as_ptr(), id, &mut ptr, &mut count) })?;
        if ptr.is_null() {
            return Err(KernelError::invalid(
                "GpuLevel: library returned a null link buffer",
            ));
        }
        Ok((ptr.cast::<u64>(), count as usize))
    }

    // ---------------------------------------------------------------------------- marks

    /// Records mark `mark` (below [`GPU_MARKS`]) in the level's queue: it takes its time
    /// stamp when everything queued before it has finished.
    pub fn mark(&mut self, mark: usize) -> Result<(), KernelError> {
        // SAFETY: live handle. The library checks the mark number.
        check(unsafe { ffi::lbm_gpu_mark(self.raw.as_ptr(), mark.min(GPU_MARKS) as i32) })
    }

    /// Waits for both marks and returns the device seconds from `from` to `to`.
    pub fn mark_elapsed(&mut self, from: usize, to: usize) -> Result<f64, KernelError> {
        let mut s = 0.0f64;
        // SAFETY: live handle, valid out pointer. The library checks the mark numbers.
        check(unsafe {
            ffi::lbm_gpu_mark_elapsed(
                self.raw.as_ptr(),
                from.min(GPU_MARKS) as i32,
                to.min(GPU_MARKS) as i32,
                &mut s,
            )
        })?;
        Ok(s)
    }

    /// Hands everything queued on the level's stream and its links to the device now, for a
    /// host thread that goes on to compute instead of calling the library again.
    pub fn flush(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_flush(self.raw.as_ptr()) })
    }

    // -------------------------------------------------------------------------- helpers

    fn owns(&self, tag: u64, what: &str) -> Result<(), KernelError> {
        if tag != self.tag {
            return Err(KernelError::invalid(format!(
                "GpuLevel: the {what} belongs to another level"
            )));
        }
        Ok(())
    }

    fn same_shape(&self, host: &HostLevel) -> Result<(), KernelError> {
        if host.n_patches() != self.n_patches
            || host.wall_u().len() != self.n_wall
            || host.storage() != self.storage
        {
            return Err(KernelError::invalid(
                "GpuLevel: host level differs in patch count, wall rows or storage",
            ));
        }
        Ok(())
    }

    /// Number of patches (rows) that `len` elements of `T` make in `buffer`, after checking
    /// the element type and the range.
    fn count_of<T: Plain>(
        &self,
        buffer: Buffer,
        first: usize,
        len: usize,
    ) -> Result<usize, KernelError> {
        let elem = match buffer {
            Buffer::FSrc | Buffer::FDst => 8,
            Buffer::M => 8,
            Buffer::Flags => 1,
            Buffer::Nbr => size_of::<NbrIx>(),
            Buffer::Wall => 24,
        };
        let type_ok = match buffer {
            Buffer::FSrc | Buffer::FDst => is::<T, u64>() || is::<T, i64>() || is::<T, f64>(),
            Buffer::M => is::<T, f64>(),
            Buffer::Flags => is::<T, u8>(),
            Buffer::Nbr => is::<T, NbrIx>(),
            Buffer::Wall => is::<T, [f64; 3]>(),
        };
        if !type_ok || std::mem::size_of::<T>() != elem {
            return Err(KernelError::invalid(format!(
                "GpuLevel: element type {} does not fit buffer {buffer:?}",
                std::any::type_name::<T>()
            )));
        }
        let bytes = len * elem;
        let stride = buffer.stride_bytes();
        let limit = if buffer == Buffer::Wall {
            self.n_wall
        } else {
            self.n_patches
        };
        if !bytes.is_multiple_of(stride) || first > limit || bytes / stride > limit - first {
            return Err(KernelError::invalid(format!(
                "GpuLevel: {len} elements at {first} do not fit buffer {buffer:?} ({limit} patches or rows)"
            )));
        }
        Ok(bytes / stride)
    }
}

impl Drop for GpuLevel {
    fn drop(&mut self) {
        // SAFETY: the handle is live and is not used after this call. An error cannot be
        // returned from drop; the device memory is released by the driver at process exit.
        let _ = unsafe { ffi::lbm_gpu_level_destroy(self.raw.as_ptr()) };
    }
}

fn is<T: 'static, U: 'static>() -> bool {
    std::any::TypeId::of::<T>() == std::any::TypeId::of::<U>()
}

/// Reinterprets a slice whose element type was checked to be `U`.
fn cast_slice<T: Plain, U: Plain>(data: &[T]) -> &[U] {
    assert!(is::<T, U>());
    // SAFETY: T and U are the same type.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len()) }
}

fn slice_of<'a, T>(
    data: &'a [T],
    patches: &Range<usize>,
    per_patch: usize,
) -> Result<&'a [T], KernelError> {
    if patches.start > patches.end || patches.end * per_patch > data.len() {
        return Err(KernelError::invalid(
            "GpuLevel: patch range outside the level",
        ));
    }
    Ok(&data[patches.start * per_patch..patches.end * per_patch])
}

fn slice_of_mut<'a, T>(
    data: &'a mut [T],
    patches: &Range<usize>,
    per_patch: usize,
) -> Result<&'a mut [T], KernelError> {
    if patches.start > patches.end || patches.end * per_patch > data.len() {
        return Err(KernelError::invalid(
            "GpuLevel: patch range outside the level",
        ));
    }
    Ok(&mut data[patches.start * per_patch..patches.end * per_patch])
}

/// Page-locked host memory, zero-filled, for transfers that should not block
/// ([`GpuLevel::upload_raw`] and [`GpuLevel::download_raw`] with `blocking == false`).
pub struct PinnedBuf<T: Plain> {
    ptr: NonNull<T>,
    len: usize,
}

// SAFETY: the buffer owns plain data.
unsafe impl<T: Plain> Send for PinnedBuf<T> {}
unsafe impl<T: Plain> Sync for PinnedBuf<T> {}

impl<T: Plain> PinnedBuf<T> {
    pub fn new(device: i32, len: usize) -> Result<Self, KernelError> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .filter(|&b| b > 0)
            .ok_or_else(|| KernelError::invalid("PinnedBuf: empty or too large"))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check(unsafe { ffi::lbm_gpu_alloc_pinned(device, bytes as u64, &mut raw) })?;
        let ptr = NonNull::new(raw.cast::<T>())
            .ok_or_else(|| KernelError::invalid("PinnedBuf: library returned null"))?;
        // SAFETY: the allocation holds `bytes` bytes; zero is a valid value of every Plain type.
        unsafe { std::ptr::write_bytes(ptr.as_ptr().cast::<u8>(), 0, bytes) };
        Ok(PinnedBuf { ptr, len })
    }
}

impl<T: Plain> Deref for PinnedBuf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `ptr` points at `len` initialised elements owned by self.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Plain> DerefMut for PinnedBuf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in deref, with exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Plain> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        // SAFETY: the pointer came from lbm_gpu_alloc_pinned and is not used again.
        let _ = unsafe { ffi::lbm_gpu_free_pinned(self.ptr.as_ptr().cast()) };
    }
}

// ==================== GPU level view: begin (boundary passes, level coupling)
impl GpuLevel {
    /// The device buffers and the stream of the level as they are now
    /// (`lbm_gpu_level_get_view`). `f_src` and `f_dst` follow [`GpuLevel::swap`]: take the
    /// view again after a swap. The pointers are device pointers, valid while the level
    /// lives; work queued on the stream is ordered with the level's phases.
    pub fn view(&mut self) -> Result<ffi::LbmGpuLevelView, KernelError> {
        let mut view = std::mem::MaybeUninit::<ffi::LbmGpuLevelView>::uninit();
        // SAFETY: the handle is live; the out pointer is valid for one view.
        check(unsafe { ffi::lbm_gpu_level_get_view(self.raw.as_ptr(), view.as_mut_ptr()) })?;
        // SAFETY: the call succeeded and wrote every field.
        Ok(unsafe { view.assume_init() })
    }

    /// The handle, for the entry points of this crate that run on the level's buffers and
    /// stream (boundary passes, level coupling). `&mut self` keeps calls from overlapping.
    pub(crate) fn raw_handle(&mut self) -> *mut ffi::LbmGpuLevel {
        self.raw.as_ptr()
    }
}
// ==================== GPU level view: end
