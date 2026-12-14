//! Allocation, movement and compute compatibility (amr_pool.md 14.55).

use std::alloc::Layout;
use std::sync::Arc;

use lbm_pool::KernelError;
use lbm_pool::comp_step::{CompStepFields, ENERGY_NONE};
use lbm_pool::compute::{self, Compute, Cpu, SharedDevice};
use lbm_pool::memory::{Access, Buffer, Cuda, Host, Mapping, Memory};

fn layout(bytes: usize) -> Layout {
    Layout::from_size_align(bytes, 64).unwrap()
}

#[test]
fn aligned_growth_preserves_the_prefix_and_checks_both_ends() {
    let host = Host::default();
    for size in [0, 1, 129] {
        let b = host.allocate(layout(size)).unwrap();
        assert_eq!(b.host().unwrap().as_ptr().align_offset(64), 0);
        assert_eq!(b.bytes(), size);
    }
    let mut a = host.allocate(layout(15)).unwrap();
    a.write_at(11, &[1, 2, 3, 4]).unwrap();
    let mut b = host.grow(&a, layout(31)).unwrap();
    assert_eq!(&b.host().unwrap()[11..16], &[1, 2, 3, 4, 0]);
    host.copy(&mut b, 28, &a, 12, 3).unwrap();
    assert_eq!(&b.host().unwrap()[28..], &[2, 3, 4]);
    assert!(host.copy(&mut b, 29, &a, 0, 3).is_err());
    assert!(host.copy(&mut b, 0, &a, usize::MAX, 3).is_err());
    assert!(host.grow(&a, layout(14)).is_err());
    assert!(a.write_at(usize::MAX, &[]).is_err());
    assert!(a.read_at(15, &mut [0]).is_err());
    assert!(Cpu.can_access(host.access()));
    assert!(Cpu.can_access(Access::Flush));
    assert!(!Cpu.can_access(Cuda(0).access()));
    assert!(compute::Cuda(0).can_access(Cuda(0).access()));
    assert!(!compute::Cuda(0).can_access(Cuda(1).access()));
    assert!(SharedDevice::new(Arc::new(host), Arc::new(compute::Cuda(0))).is_err());
}

struct Limited;

impl Memory for Limited {
    type Buffer = Mapping;

    fn access(&self) -> Access {
        Access::Flush
    }

    fn allocate(&self, layout: Layout) -> Result<Mapping, KernelError> {
        if layout.size() > 2 * 27 * 64 * 8 {
            return Err(KernelError::invalid("out of memory"));
        }
        Host::default().allocate(layout)
    }
}

#[test]
fn failed_growth_leaves_the_shared_pool_intact() {
    let memory = Arc::new(Limited);
    let mut f = CompStepFields::in_memory(1, true, memory).unwrap();
    f.f[0][3] = 47;
    f.comp.e[0] = 11;
    f.try_grow(2).unwrap();
    assert!(f.f[1].is_empty());
    assert_eq!(f.comp.e[64], ENERGY_NONE);
    let ptr = f.comp.e.as_ptr();
    assert!(f.try_grow(3).is_err());
    assert_eq!(f.n_slots(), 2);
    assert_eq!(f.comp.e.as_ptr(), ptr);
    assert_eq!(f.comp.e[0], 11);
    assert_eq!(f.f[0][3], 47);
    assert!(f.try_grow(u64::MAX).is_err());
}

#[test]
fn cuda_staging_round_trip() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let host = Host::default();
    let gpu = Cuda(0);
    let mut a = host.allocate(layout(12)).unwrap();
    a.write_at(3, &[6, 5, 4]).unwrap();
    let mut b = gpu.allocate(layout(12)).unwrap();
    assert!(b.host().is_none());
    gpu.copy(&mut b, 0, &a, 0, 12).unwrap();
    let c = gpu.grow(&b, layout(24)).unwrap();
    host.copy(&mut a, 9, &c, 3, 3).unwrap();
    assert_eq!(&a.host().unwrap()[9..], &[6, 5, 4]);
}

/// An opaque source exercises the staged path on machines without CUDA.
struct Remote(Vec<u8>);

impl Buffer for Remote {
    fn bytes(&self) -> usize {
        self.0.len()
    }

    fn host(&self) -> Option<&[u8]> {
        None
    }

    fn read_at(&self, offset: usize, out: &mut [u8]) -> Result<(), KernelError> {
        assert!(out.len() <= 8 << 20);
        out.copy_from_slice(&self.0[offset..offset + out.len()]);
        Ok(())
    }

    fn write_at(&mut self, _: usize, _: &[u8]) -> Result<(), KernelError> {
        Err(KernelError::invalid("read-only source"))
    }
}

#[test]
fn staged_copy_crosses_the_piece_boundary() {
    let host = Host::default();
    let n = (8 << 20) + 13;
    let mut remote = Remote(vec![7; n + 5]);
    remote.0[8 << 20] = 23;
    remote.0[n + 4] = 42;
    let mut b = host.allocate(layout(n + 2)).unwrap();
    host.copy(&mut b, 1, &remote, 5, n).unwrap();
    let data = b.host().unwrap();
    assert_eq!(data[0], 0);
    assert_eq!(&data[1..=n], &remote.0[5..]);
    assert_eq!(data[n + 1], 0);
}
