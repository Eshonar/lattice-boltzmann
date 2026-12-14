//! The external engine uses the CPU kernel as a bit-exact stand-in.

use std::alloc::Layout;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use lbm_pool::KernelError;
use lbm_pool::comp_step::LBM_POOL_COMP_MACRO;
use lbm_pool::compute::{Compute, Cpu, MappedPass, Pass, SharedDevice};
use lbm_pool::memory::{Access, Handoff, Mapping, Memory};
use lbm_sim::SimError;
use lbm_sim::comp::pool::register_adapter;

use super::*;

#[derive(Default)]
struct Mapped {
    active: AtomicBool,
    addresses: Arc<Mutex<Vec<usize>>>,
    id: u32,
}

// Deregister each address when the associated mapping is dropped. A stale
// address from measurement, a regrid or a previous checkpoint must not pass.
struct Lease {
    data: Vec<u64>,
    live: Arc<Mutex<Vec<usize>>>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let ptr = self.data.as_ptr() as usize;
        self.live.lock().unwrap().retain(|p| *p != ptr);
    }
}

static CALLS: AtomicUsize = AtomicUsize::new(0);
static FALLBACKS: AtomicUsize = AtomicUsize::new(0);
static RECOVERED: AtomicBool = AtomicBool::new(false);

impl Memory for Mapped {
    type Buffer = Mapping;

    fn access(&self) -> Access {
        Access::Flush
    }

    fn allocate(&self, layout: Layout) -> Result<Mapping, KernelError> {
        assert!(!self.active.load(Ordering::SeqCst));
        assert!(layout.align() <= align_of::<u64>() && layout.size() > 0);
        let mut lease = Lease {
            data: vec![0; layout.size().div_ceil(8)],
            live: self.addresses.clone(),
        };
        let ptr = std::ptr::NonNull::new(lease.data.as_mut_ptr().cast::<u8>()).unwrap();
        self.addresses.lock().unwrap().push(ptr.as_ptr() as usize);
        // SAFETY: the lease owns at least layout.size() zero bytes, never
        // resizes the vector and removes the address at release.
        Ok(unsafe { Mapping::from_raw(ptr, layout.size(), lease) })
    }

    fn capacity(&self) -> Option<u64> {
        Some(if self.id == 96 { 1 } else { 256 << 20 })
    }

    fn handoff(&self, direction: Handoff, pass: &MappedPass<'_>) -> Result<(), KernelError> {
        assert_eq!(pass.op, LBM_POOL_COMP_MACRO);
        assert!(pass.slots.iter().all(|s| *s < pass.fields.n_slots));
        let enter = direction == Handoff::ToDevice;
        assert_ne!(self.active.swap(enter, Ordering::SeqCst), enter);
        if self.id == 99 && !enter {
            RECOVERED.store(true, Ordering::SeqCst);
        }
        if self.id == 98 && !enter {
            return Err(KernelError::invalid("mock invalidate failed"));
        }
        if self.id == 97 && enter {
            return Err(KernelError::invalid("mock publish failed"));
        }
        Ok(())
    }
}

impl Compute for Mapped {
    fn can_access(&self, access: Access) -> bool {
        access == Access::Flush
    }

    fn supports(&self, op: i32, _: &lbm_kernels::comp::CompParams) -> bool {
        assert!(!self.active.load(Ordering::SeqCst));
        if op != LBM_POOL_COMP_MACRO {
            FALLBACKS.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    }

    fn execute(&self, pass: Pass<'_>) -> Result<(), KernelError> {
        assert!(self.active.load(Ordering::SeqCst));
        assert_eq!(pass.op(), LBM_POOL_COMP_MACRO);
        let fields = pass.host().unwrap().fields;
        assert!(fields.f[1].is_null());
        let addresses = self.addresses.lock().unwrap();
        assert_eq!(addresses.len(), 7, "one AA field set per owner");
        for ptr in [
            fields.f[0] as usize,
            fields.m as usize,
            fields.a as usize,
            fields.e as usize,
            fields.r as usize,
            fields.flux as usize,
            fields.flags as usize,
        ] {
            assert!(addresses.contains(&ptr), "pass used a host mirror");
        }
        if self.id >= 98 {
            return Err(KernelError::invalid("mock launch failed"));
        }
        CALLS.fetch_add(1, Ordering::Relaxed);
        Cpu.execute(pass)
    }
}

fn mapped(id: u32) -> Result<SharedDevice, SimError> {
    let m = Arc::new(Mapped {
        id,
        ..Default::default()
    });
    Ok(SharedDevice::new(m.clone(), m)?)
}

#[test]
fn configured_engines_share_slots_through_regrids_and_restart() {
    register_adapter("mock", mapped).unwrap();
    assert!(register_adapter("mock", mapped).is_err());
    assert!(register_adapter("cpu", mapped).is_err());
    let dir = fresh_dir("pool_adapters");
    let text = wave_text(&dir.join("o"), 1000, "[devices]\npool = [\"mock:0\"]");
    let mut lists = vec![
        vec!["mock:0"],
        vec!["cpu", "mock:0"],
        vec!["mock:1", "mock:0"],
    ];
    if gpu_present() {
        lists.extend([
            vec!["gpu:0"],
            vec!["gpu:0", "cpu"],
            vec!["cpu", "gpu:0", "mock:0"],
        ]);
    }
    for case in [&text, &fp64_wave(&text)] {
        let mut config = Config::from_toml_str(case).unwrap();
        let mut reference = one_device(&config, &dir);
        let mut want = Vec::new();
        advance(&mut reference, &config, 6, &mut want);
        let checkpoint = reference
            .write_checkpoint(&CheckpointStore::new(dir.join("reference")), &config, false)
            .unwrap();
        for list in &lists {
            config.devices.pool = Some(list.iter().map(|s| s.to_string()).collect());
            let devices = PoolDevice::of_run(Owner::Both, &config).unwrap();
            assert_eq!(devices.len(), list.len());
            let before = CALLS.load(Ordering::Relaxed);
            let mut run = CompPoolRun::new_on(
                &config,
                &devices,
                Some(&vec![1.; devices.len()]),
                Some(2),
                &dir,
            )
            .unwrap();
            let mut got = Vec::new();
            advance(&mut run, &config, 4, &mut got);
            let file = run
                .write_checkpoint(&CheckpointStore::new(dir.join("restart")), &config, false)
                .unwrap();
            run.restore(&file.path).unwrap();
            advance(&mut run, &config, 2, &mut got);
            for (a, b) in got.iter().zip(&want) {
                same(a, b, &format!("{list:?}"));
            }
            let file = run
                .write_checkpoint(&CheckpointStore::new(dir.join("actual")), &config, false)
                .unwrap();
            same_packed(&checkpoint.path, &file.path, &format!("{list:?}"));
            if list.contains(&"mock:0") {
                assert!(CALLS.load(Ordering::Relaxed) > before);
                let d = list.iter().position(|s| *s == "mock:0").unwrap();
                assert!(run.set_transit(d, 0, 128, None).is_err());
            }
        }
    }
    assert!(FALLBACKS.load(Ordering::Relaxed) > 0);
    let config = Config::from_toml_str(&text.replace("mock:0", "mock:99")).unwrap();
    let mut run = CompPoolRun::new(&config, Owner::Both, Some(2)).unwrap();
    assert!(
        run.step()
            .unwrap_err()
            .to_string()
            .contains("mock launch failed")
    );
    assert!(RECOVERED.load(Ordering::SeqCst));
    assert!(run.step().is_err());
    assert!(
        run.write_checkpoint(&CheckpointStore::new(dir.join("failed")), &config, false)
            .is_err()
    );
    for id in [97, 98] {
        let config = Config::from_toml_str(&text.replace("mock:0", &format!("mock:{id}"))).unwrap();
        let mut run = CompPoolRun::new(&config, Owner::Both, Some(2)).unwrap();
        let error = run.step().unwrap_err().to_string();
        if id == 97 {
            assert!(error.contains("mock publish failed"), "{error}");
        } else {
            assert!(
                error.contains("mock launch failed") && error.contains("mock invalidate failed"),
                "{error}"
            );
        }
        assert!(run.sample().is_err());
    }
    let small = [PoolDevice::Adapter("mock", 96)];
    assert!(CompPoolRun::new_on(&config, &small, Some(&[1.]), Some(2), &dir).is_err());
    let mut config = config;
    config.devices.pool = Some(vec!["mock:0".into(), "cpu".into()]);
    let mut run = CompPoolRun::new(&config, Owner::Both, Some(2)).unwrap();
    assert_eq!(
        run.devices(),
        [PoolDevice::Adapter("mock", 0), PoolDevice::Cpu]
    );
    assert!(
        CompCase::take_notes(&mut run)
            .iter()
            .any(|n| n.contains("mapping limit"))
    );
    run.step().unwrap();
}

#[test]
fn pool_list_checks_indices_and_keeps_owner_override() {
    let dir = fresh_dir("pool_list");
    let text = wave_text(&dir.join("o"), 1000, "[devices]\npool = [\"cpu\"]");
    for bad in [
        "[]",
        "[\"gpu:0\", \"gpu:0\"]",
        "[\"cpu:4096\"]",
        "[\"gpu:-1\"]",
    ] {
        assert!(Config::from_toml_str(&text.replace("[\"cpu\"]", bad)).is_err());
    }
    let mut config = Config::from_toml_str(&text).unwrap();
    assert_eq!(
        PoolDevice::of_run(Owner::Both, &config).unwrap(),
        [PoolDevice::Cpu]
    );
    config.devices.pool = Some(vec!["absent:0".into()]);
    assert!(PoolDevice::of_run(Owner::Both, &config).is_err());
    assert_eq!(
        PoolDevice::of_run(Owner::Cpu, &config).unwrap(),
        [PoolDevice::Cpu]
    );
    config.devices.pool = Some(vec!["gpu:2147483647".into()]);
    assert!(PoolDevice::of_run(Owner::Both, &config).is_err());
}
