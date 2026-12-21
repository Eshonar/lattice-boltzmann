//! The node pool on a CUDA device: a handle of `lbm_pool.h` that keeps the node arrays, the
//! two allocators, the work lists and the kernel tables on the device. Only counts and error
//! counts come back to the host between passes. Every call waits for its work.

use std::ptr::NonNull;

use lbm_kernels::pool_ffi as ffi;
use lbm_kernels::{KernelError, check};

use crate::Alloc;
use crate::tree::{List, MapArgs, Nodes, Pool, Table, TreeExec};

/// The node pool of one CUDA device.
pub struct GpuTree {
    raw: NonNull<ffi::LbmPoolTreeGpu>,
    device: i32,
    placement: crate::multi::Placement,
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    own: Option<crate::multi::OwnSet>,
    // ==================== own set of a level: end
    /// The data slots are a pool of fixed size (amr_pool.md 14.39, C-D49).
    slots_fixed: bool,
    /// The sibling groups are a pool of fixed size (amr_pool.md 14.39, C-D49).
    groups_fixed: bool,
    /// The memory the rows of the exchanges go through, made at the first one
    /// (`docs/spec/load_queue.md` Q-D11).
    stage: Option<crate::stage::RowStage>,
}

// SAFETY: the handle owns its device resources and every library call selects the device for
// the calling thread first; `&mut self` on every call that queues work keeps calls apart.
unsafe impl Send for GpuTree {}

impl GpuTree {
    /// A tree of `groups` groups of unused nodes and `slots` data slots on `device`.
    pub fn new(device: i32, groups: u64, slots: u64) -> Result<Self, KernelError> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check(unsafe { ffi::lbm_pool_tree_gpu_create(device, groups, slots, &mut raw) })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| KernelError::invalid("GpuTree: library returned a null handle"))?;
        Ok(GpuTree {
            raw,
            device,
            placement: crate::multi::Placement::single(),
            own: None,
            slots_fixed: false,
            groups_fixed: false,
            stage: None,
        })
    }

    /// The memory the rows of the exchanges go through (load_queue.md Q-D11).
    fn stage(&mut self) -> Result<&mut crate::stage::RowStage, KernelError> {
        if self.stage.is_none() {
            self.stage = Some(crate::stage::RowStage::new(self.device)?);
        }
        self.stage.as_mut().ok_or_else(|| KernelError::invalid("GpuTree: no row stage"))
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    fn state(&self, pool: Pool) -> Result<(u64, u64), KernelError> {
        let (mut c, mut h) = (0u64, 0u64);
        // SAFETY: live handle, valid out pointers.
        check(unsafe { ffi::lbm_pool_tree_gpu_pool_state(self.raw.as_ptr(), pool.id(), &mut c, &mut h) })?;
        Ok((c, h))
    }
}

impl Drop for GpuTree {
    fn drop(&mut self) {
        // SAFETY: the handle is live and not used after this.
        unsafe { ffi::lbm_pool_tree_gpu_destroy(self.raw.as_ptr()) };
    }
}

fn host_view(n: &mut Nodes) -> ffi::LbmPoolTreeView {
    // The GPU copies read and write the host arrays through this view only.
    n.view()
}

impl TreeExec for GpuTree {
    fn capacity(&self, pool: Pool) -> Result<u64, KernelError> {
        Ok(self.state(pool)?.0)
    }

    fn hwm(&self, pool: Pool) -> Result<u64, KernelError> {
        Ok(self.state(pool)?.1)
    }

    fn grow(&mut self, pool: Pool, capacity: u64) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_pool_tree_gpu_grow(self.raw.as_ptr(), pool.id(), capacity) })
    }

    fn restore(&mut self, pool: Pool, live: &[u8]) -> Result<(), KernelError> {
        // SAFETY: live handle; `live` holds live.len() flags.
        check(unsafe {
            ffi::lbm_pool_tree_gpu_restore(self.raw.as_ptr(), pool.id(), live.as_ptr(), live.len() as u64)
        })
    }

    fn live(&mut self, pool: Pool) -> Result<Vec<u8>, KernelError> {
        let cap = self.capacity(pool)?;
        let mut out = vec![0u8; cap as usize];
        // SAFETY: live handle; `out` holds cap flags.
        check(unsafe { ffi::lbm_pool_tree_gpu_live(self.raw.as_ptr(), pool.id(), out.as_mut_ptr(), 0, cap) })?;
        Ok(out)
    }

    fn put_groups(&mut self, nodes: &Nodes, first: u64) -> Result<(), KernelError> {
        nodes.check("GpuTree::put_groups")?;
        // The library only reads through this view; the clone keeps `nodes` borrowed shared.
        let mut src = nodes.clone();
        let view = host_view(&mut src);
        // SAFETY: live handle; the view's arrays hold nodes.groups() whole groups.
        check(unsafe { ffi::lbm_pool_tree_gpu_put_groups(self.raw.as_ptr(), &view, first, nodes.groups()) })
    }

    fn get_groups(&mut self, first: u64, count: u64) -> Result<Nodes, KernelError> {
        let mut out = Nodes::unused(count);
        let view = host_view(&mut out);
        // SAFETY: live handle; the view's arrays hold `count` whole groups.
        check(unsafe { ffi::lbm_pool_tree_gpu_get_groups(self.raw.as_ptr(), &view, first, count) })?;
        Ok(out)
    }

    fn put_list(&mut self, list: List, at: u64, src: &[u64]) -> Result<(), KernelError> {
        // SAFETY: live handle; `src` holds src.len() entries.
        check(unsafe {
            ffi::lbm_pool_tree_gpu_put_list(self.raw.as_ptr(), list.id(), at, src.as_ptr(), src.len() as u64)
        })
    }

    fn get_list(&mut self, list: List, at: u64, n: u64) -> Result<Vec<u64>, KernelError> {
        let mut out = vec![0u64; n as usize];
        // SAFETY: live handle; `out` holds n entries.
        check(unsafe { ffi::lbm_pool_tree_gpu_get_list(self.raw.as_ptr(), list.id(), at, out.as_mut_ptr(), n) })?;
        Ok(out)
    }

    fn get_table(&mut self, table: Table, at: u64, n: u64) -> Result<Vec<i64>, KernelError> {
        let mut out = vec![0i64; n as usize];
        // SAFETY: live handle; `out` holds n entries.
        check(unsafe {
            ffi::lbm_pool_tree_gpu_get_table(self.raw.as_ptr(), table.id(), at, out.as_mut_ptr(), n)
        })?;
        Ok(out)
    }

    fn select(
        &mut self,
        pass: i32,
        src: List,
        begin: u64,
        n: u64,
        dst: List,
        at: u64,
    ) -> Result<u64, KernelError> {
        let mut count = 0u64;
        // SAFETY: live handle, valid out pointer.
        check(unsafe {
            ffi::lbm_pool_tree_gpu_select(self.raw.as_ptr(), pass, src.id(), begin, n, dst.id(), at, &mut count)
        })?;
        Ok(count)
    }

    fn map(
        &mut self,
        pass: i32,
        list: List,
        begin: u64,
        n: u64,
        args: &MapArgs,
    ) -> Result<u64, KernelError> {
        let a = ffi::LbmPoolGpuTreeArgs {
            round: args.round.map_or(-1, Pool::id),
            out_u64: args.out.map_or(-1, List::id),
            table: args.table.map_or(-1, Table::id),
            has_next: args.has_next as i32,
            out_base: args.out_base,
            max_level: args.decide.max_level as i32,
            min_level: args.decide.min_level as i32,
            buffer: args.decide.buffer as i32,
            target: args.target as i32,
            from: args.from as i32,
            need_mask: args.need_mask as i32,
        };
        let mut errors = 0u64;
        // SAFETY: live handle, valid pointers.
        check(unsafe {
            ffi::lbm_pool_tree_gpu_map(self.raw.as_ptr(), pass, list.id(), begin, n, &a, &mut errors)
        })?;
        Ok(errors)
    }

    fn allocate(
        &mut self,
        pool: Pool,
        count_pass: i32,
        list: List,
        begin: u64,
        n: u64,
    ) -> Result<Alloc, KernelError> {
        let (mut total, mut available, mut done) = (0u64, 0u64, 0i32);
        // SAFETY: live handle, valid out pointers.
        check(unsafe {
            ffi::lbm_pool_tree_gpu_allocate(
                self.raw.as_ptr(),
                pool.id(),
                count_pass,
                list.id(),
                begin,
                n,
                &mut total,
                &mut available,
                &mut done,
            )
        })?;
        Ok(if done != 0 {
            Alloc::Done { total }
        } else {
            Alloc::Short {
                needed: total,
                available,
            }
        })
    }

    fn release(&mut self, pool: Pool, list: List, begin: u64, n: u64) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_pool_tree_gpu_release(self.raw.as_ptr(), pool.id(), list.id(), begin, n) })
    }

    fn placement(&self) -> &crate::multi::Placement {
        &self.placement
    }

    fn set_placement(&mut self, p: crate::multi::Placement) -> Result<(), KernelError> {
        p.check()?;
        crate::multi::check_own(&p, self.own.as_ref())?;
        let (cuts, old) = p.flat();
        let n = p.cuts.n_devices();
        let levels = p.cuts.levels() as u32;
        let old_ptr = if p.old.is_some() { old.as_ptr() } else { std::ptr::null() };
        // SAFETY: live handle; the cut arrays hold levels * (n - 1) keys each.
        check(unsafe {
            ffi::lbm_pool_tree_gpu_set_cuts(
                self.raw.as_ptr(),
                n,
                levels,
                if n > 1 { cuts.as_ptr() } else { std::ptr::null() },
                old_ptr,
            )
        })?;
        self.placement = p;
        Ok(())
    }

    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    fn own(&self) -> Option<&crate::multi::OwnSet> {
        self.own.as_ref()
    }

    fn set_own(&mut self, own: Option<crate::multi::OwnSet>) -> Result<(), KernelError> {
        let (level, top, keys) = own.as_ref().map_or((0, 0, &[][..]), |o| (o.level() as u32, u32::from(o.top()), o.keys()));
        // SAFETY: live handle; `keys` holds `keys.len()` keys.
        check(unsafe { ffi::lbm_pool_tree_gpu_set_own(self.raw.as_ptr(), level, top, keys.len() as u64, keys.as_ptr()) })?;
        self.own = own;
        Ok(())
    }
    // ==================== own set of a level: end

    fn slots_fixed(&self) -> bool {
        self.slots_fixed
    }

    fn fix_slots(&mut self, fixed: bool) {
        self.slots_fixed = fixed;
    }

    fn groups_fixed(&self) -> bool {
        self.groups_fixed
    }

    fn fix_groups(&mut self, fixed: bool) {
        self.groups_fixed = fixed;
    }
}

// ==================== data move (data_move.rs)

impl crate::data_move::MoveExec for GpuTree {
    type Fields = crate::data_move::GpuSlotFields;

    fn save_rows(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_kernels::pool_move_ffi::lbm_pool_tree_gpu_save_rows(self.raw.as_ptr()) })
    }

    fn move_list(
        &mut self,
        fields: &mut Self::Fields,
        n: u64,
        own: &lbm_kernels::ffi::LbmParams,
        coarse: &lbm_kernels::ffi::LbmParams,
        finer: &lbm_kernels::ffi::LbmParams,
    ) -> Result<u64, KernelError> {
        if fields.device() != self.device {
            return Err(KernelError::invalid(format!(
                "GpuTree::move_list: fields on device {}, tree on device {}",
                fields.device(),
                self.device
            )));
        }
        let raw = fields.raw();
        let mut fallback = 0u64;
        // SAFETY: live handle; the fields are device buffers of `n_slots` slots on this device.
        check(unsafe {
            lbm_kernels::pool_move_ffi::lbm_pool_tree_gpu_move(
                self.raw.as_ptr(),
                &raw,
                List::Moves.id(),
                0,
                n,
                own,
                coarse,
                finer,
                &mut fallback,
            )
        })?;
        Ok(fallback)
    }
}

// ==================== threshold search (plan.rs)

impl GpuTree {
    fn check_values(&self, v: &crate::plan::GpuValues, begin: u64, n: u64, who: &str) -> Result<(), KernelError> {
        if v.device != self.device {
            return Err(KernelError::invalid(format!(
                "{who}: values on device {}, tree on device {}",
                v.device, self.device
            )));
        }
        if begin > v.n || n > v.n - begin {
            return Err(KernelError::invalid(format!(
                "{who}: entries [{begin}, +{n}) of {} indicator values",
                v.n
            )));
        }
        Ok(())
    }
}

impl crate::plan::PlanExec for GpuTree {
    type Values = crate::plan::GpuValues;

    fn new_values(&self, n: u64) -> Result<Self::Values, KernelError> {
        let host = vec![crate::plan::no_request(); (n as usize).max(1)];
        Ok(crate::plan::GpuValues {
            device: self.device,
            n,
            buf: crate::devbuf::DeviceBuf::with(self.device, &host)?,
        })
    }

    fn values_len(&self, v: &Self::Values) -> u64 {
        v.n
    }

    fn read_values(&self, v: &Self::Values) -> Result<Vec<crate::indicator::PatchIndicator>, KernelError> {
        let mut h = vec![crate::plan::no_request(); v.n as usize];
        v.buf.read(&mut h)?;
        Ok(h)
    }

    fn write_values(
        &self,
        v: &mut Self::Values,
        at: u64,
        src: &[crate::indicator::PatchIndicator],
    ) -> Result<(), KernelError> {
        self.check_values(v, at, src.len() as u64, "GpuTree::write_values")?;
        v.buf.write(at as usize, src)
    }

    fn indicate(
        &mut self,
        fields: &Self::Fields,
        derived: &crate::tree::Derived,
        params: &crate::indicator::IndicatorParams,
        v: &mut Self::Values,
    ) -> Result<(), KernelError> {
        let who = "GpuTree::indicate";
        let n = derived.n_patches();
        self.check_values(v, 0, n, who)?;
        if fields.device() != self.device {
            return Err(KernelError::invalid(format!(
                "{who}: fields on device {}, tree on device {}",
                fields.device(),
                self.device
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let raw = fields.raw();
        let slots = raw.n_slots;
        let (mut nbr, mut nbr_len) = (std::ptr::null(), 0u64);
        let (mut list, mut list_len) = (std::ptr::null(), 0u64);
        // SAFETY: live handle, valid out pointers.
        check(unsafe {
            lbm_kernels::pool_plan_ffi::lbm_pool_tree_gpu_table_ptr(
                self.raw.as_ptr(),
                Table::Nbr.id(),
                &mut nbr,
                &mut nbr_len,
            )
        })?;
        // SAFETY: as above.
        check(unsafe {
            lbm_kernels::pool_plan_ffi::lbm_pool_tree_gpu_list_ptr(
                self.raw.as_ptr(),
                List::PatchSlots.id(),
                &mut list,
                &mut list_len,
            )
        })?;
        if nbr_len < slots * 27 || list_len < n {
            return Err(KernelError::invalid(format!(
                "{who}: fields of {slots} slots, kernel rows for {}, a patch list of {list_len}",
                nbr_len / 27
            )));
        }
        let cells = slots as usize * 64;
        let lap = crate::devbuf::DeviceBuf::new(self.device, cells * 8)?;
        let lap_ok = crate::devbuf::DeviceBuf::new(self.device, cells)?;
        let view = lbm_kernels::indicator_ffi::LbmIndicatorView {
            m: raw.m,
            flags: raw.flags,
            nbr: nbr as *const lbm_kernels::ffi::NbrIx,
            lap: lap.ptr() as *mut f64,
            lap_ok: lap_ok.ptr() as *mut u8,
            n_patches: slots,
            n_macro: 4,
            reserved: 0,
        };
        // SAFETY: device buffers of this device: the fields of `slots` slots, the kernel rows
        // and the patch slots of the tree, scratch for every cell, values for n patches.
        unsafe {
            crate::indicator::gpu_indicator_resident(
                self.device,
                &view,
                params,
                list,
                n,
                v.buf.ptr() as *mut crate::indicator::PatchIndicator,
            )
        }
    }

    fn plan_mask(&mut self, v: &mut Self::Values, begin: u64, n: u64) -> Result<u64, KernelError> {
        self.check_values(v, begin, n, "GpuTree::plan_mask")?;
        let mut c = 0u64;
        // SAFETY: live handle; the values are device memory of this device with begin + n
        // entries.
        check(unsafe {
            lbm_kernels::pool_plan_ffi::lbm_pool_tree_gpu_plan_mask(
                self.raw.as_ptr(),
                List::Patches.id(),
                begin,
                n,
                v.buf.ptr() as *mut crate::indicator::PatchIndicator,
                &mut c,
            )
        })?;
        Ok(c)
    }

    fn plan_seed(
        &mut self,
        v: &Self::Values,
        begin: u64,
        n: u64,
        a: &crate::plan::PlanArgs,
    ) -> Result<(), KernelError> {
        self.check_values(v, begin, n, "GpuTree::plan_seed")?;
        // SAFETY: as in `plan_mask`; the pass only reads the values.
        check(unsafe {
            lbm_kernels::pool_plan_ffi::lbm_pool_tree_gpu_plan_seed(
                self.raw.as_ptr(),
                List::Patches.id(),
                begin,
                n,
                v.buf.ptr() as *const crate::indicator::PatchIndicator,
                a,
            )
        })
    }

    fn copy_nodes_from(&mut self, src: &Self) -> Result<(), KernelError> {
        // SAFETY: two live handles; the library checks that they share a device.
        check(unsafe { lbm_kernels::pool_plan_ffi::lbm_pool_tree_gpu_copy_nodes(self.raw.as_ptr(), src.raw.as_ptr()) })
    }
}

// ==================== compressible data move (comp_move.rs)

impl crate::comp_move::CompMoveExec for GpuTree {
    type CompFields = crate::comp_move::GpuCompSlotFields;

    fn move_comp_list(&mut self, fields: &mut Self::CompFields, n: u64, levels_below: i32) -> Result<(), KernelError> {
        if fields.device() != self.device {
            return Err(KernelError::invalid(format!(
                "GpuTree::move_comp_list: fields on device {}, tree on device {}",
                fields.device(),
                self.device
            )));
        }
        let raw = fields.raw(levels_below);
        // SAFETY: live handle; the fields are device buffers of `n_slots` slots on this device.
        check(unsafe {
            lbm_kernels::pool_move_comp_ffi::lbm_pool_tree_gpu_move_comp(self.raw.as_ptr(), &raw, List::Moves.id(), 0, n)
        })
    }
}

// ==================== multi-level step (step.rs)

impl GpuTree {
    fn step_fields(&self, f: &crate::step::GpuStepFields, who: &str) -> Result<lbm_kernels::pool_step_ffi::LbmPoolStepFields, KernelError> {
        if f.device() != self.device {
            return Err(KernelError::invalid(format!(
                "{who}: fields on device {}, tree on device {}",
                f.device(),
                self.device
            )));
        }
        Ok(f.raw())
    }
}

impl GpuTree {
    /// Waits for the queued step passes; their fallback cells wait in `f.carry` for the next
    /// [`crate::step::StepExec::step_sync`].
    fn step_wait(&mut self, f: &mut crate::step::GpuStepFields) -> Result<(), KernelError> {
        let c = crate::step::StepExec::step_sync(self, f)?;
        f.carry += c;
        Ok(())
    }
}

/// One buffer of the step fields as rows of slots.
fn dev_rows(f: &crate::step::GpuStepFields, rows: crate::step::Rows) -> crate::multi::DevRows {
    let r = f.raw();
    let base = match rows {
        crate::step::Rows::M => r.m as *mut std::ffi::c_void,
        crate::step::Rows::F(p) => r.f[p as usize & 1],
    };
    crate::multi::DevRows {
        base,
        row_bytes: rows.bytes() as u64,
        n_rows: f.n_slots(),
    }
}

impl crate::step::StepExec for GpuTree {
    type StepFields = crate::step::GpuStepFields;

    fn step_prepare(
        &mut self,
        f: &mut Self::StepFields,
        derived: &crate::tree::Derived,
        interfaces: &[u64],
    ) -> Result<(), KernelError> {
        let who = "GpuTree::step_prepare";
        f.fit()?;
        self.step_fields(f, who)?;
        let ranges: Vec<u64> = derived.ranges.iter().flatten().copied().collect();
        // SAFETY: live handle; a device role buffer of n_slots entries; host ranges of
        // 4 n_levels entries.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_roles(
                self.raw.as_ptr(),
                f.role.ptr() as *mut u8,
                f.n_slots(),
                ranges.as_ptr(),
                derived.ranges.len() as u32,
            )
        })?;
        // SAFETY: live handle; a device owner buffer of at least n_slots entries.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_owners(
                self.raw.as_ptr(),
                f.owner.ptr() as *mut u8,
                f.n_slots(),
                derived.n_patches(),
            )
        })?;
        f.acc = interfaces
            .iter()
            .map(|&k| crate::devbuf::DeviceBuf::new(self.device, (k as usize * crate::step::REFLUX_K * 64 * 8).max(8)))
            .collect::<Result<_, _>>()?;
        crate::step::StepExec::step_sync(self, f)?;
        Ok(())
    }

    fn step_macro(&mut self, f: &mut Self::StepFields, begin: u64, n: u64, parity: u8, prm: &lbm_kernels::ffi::LbmParams) -> Result<(), KernelError> {
        let raw = self.step_fields(f, "GpuTree::step_macro")?;
        // SAFETY: live handle; device fields of n_slots slots on this device.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_macro(
                self.raw.as_ptr(),
                &raw,
                parity as i32,
                begin,
                n,
                prm,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn step_collide(&mut self, f: &mut Self::StepFields, begin: u64, n: u64, parity: u8, prm: &lbm_kernels::ffi::LbmParams) -> Result<(), KernelError> {
        let raw = self.step_fields(f, "GpuTree::step_collide")?;
        // SAFETY: as for the macro pass.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_collide(
                self.raw.as_ptr(),
                &raw,
                parity as i32,
                begin,
                n,
                prm,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn step_prolong(
        &mut self,
        f: &mut Self::StepFields,
        begin: u64,
        n: u64,
        table: u64,
        fine_parity: u8,
        fine: &lbm_kernels::ffi::LbmParams,
        coarse: &lbm_kernels::ffi::LbmParams,
    ) -> Result<(), KernelError> {
        let raw = self.step_fields(f, "GpuTree::step_prolong")?;
        // SAFETY: as for the macro pass.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_prolong(
                self.raw.as_ptr(),
                &raw,
                fine_parity as i32,
                begin,
                n,
                table,
                fine,
                coarse,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn step_restrict(
        &mut self,
        f: &mut Self::StepFields,
        begin: u64,
        n: u64,
        table: u64,
        fine_parity: u8,
        coarse_parity: u8,
        fine: &lbm_kernels::ffi::LbmParams,
        coarse: &lbm_kernels::ffi::LbmParams,
    ) -> Result<(), KernelError> {
        let raw = self.step_fields(f, "GpuTree::step_restrict")?;
        // SAFETY: as for the macro pass.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_restrict(
                self.raw.as_ptr(),
                &raw,
                fine_parity as i32,
                coarse_parity as i32,
                begin,
                n,
                table,
                fine,
                coarse,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn step_reflux(
        &mut self,
        f: &mut Self::StepFields,
        pair: usize,
        begin: u64,
        n: u64,
        pass: i32,
        arg: i32,
        coarse_parity: u8,
        fine_parity: u8,
        prm: &lbm_kernels::ffi::LbmParams,
    ) -> Result<(), KernelError> {
        let who = "GpuTree::step_reflux";
        let raw = self.step_fields(f, who)?;
        let acc = f
            .acc
            .get(pair)
            .ok_or_else(|| KernelError::invalid(format!("{who}: no accumulators for pair {pair}")))?
            .ptr() as *mut f64;
        // SAFETY: as for the macro pass; the accumulators were made for the n interface
        // patches of this pair by the prepare.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_reflux(
                self.raw.as_ptr(),
                &raw,
                pass,
                arg,
                coarse_parity as i32,
                fine_parity as i32,
                begin,
                n,
                acc,
                prm,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn step_copy(&mut self, f: &mut Self::StepFields, begin: u64, n: u64, from: u8, to: u8) -> Result<(), KernelError> {
        let raw = self.step_fields(f, "GpuTree::step_copy")?;
        // SAFETY: as for the macro pass.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_copy(
                self.raw.as_ptr(),
                &raw,
                from as i32,
                to as i32,
                begin,
                n,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn step_conserve(
        &mut self,
        f: &mut Self::StepFields,
        n: u64,
        fine: &lbm_kernels::ffi::LbmParams,
        coarse: &lbm_kernels::ffi::LbmParams,
    ) -> Result<(), KernelError> {
        let raw = self.step_fields(f, "GpuTree::step_conserve")?;
        // SAFETY: live handle, device fields of this device, the tree's own move list.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_conserve(
                self.raw.as_ptr(),
                &raw,
                0,
                0,
                n,
                fine,
                coarse,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn step_sync(&mut self, f: &mut Self::StepFields) -> Result<u64, KernelError> {
        let mut count = 0u64;
        // SAFETY: live handle; the counter is one device u64.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_sync(
                self.raw.as_ptr(),
                f.counter.ptr() as *mut u64,
                &mut count,
            )
        })?;
        if count >= 1 << 40 {
            return Err(KernelError::invalid(format!(
                "GpuTree::step_sync: {} elements read or wrote outside the fields",
                count >> 40
            )));
        }
        Ok(count + std::mem::take(&mut f.carry))
    }

    fn step_gather(&mut self, f: &mut Self::StepFields, rows: crate::step::Rows, slots: &[u64]) -> Result<Vec<u8>, KernelError> {
        self.step_wait(f)?;
        let b = dev_rows(f, rows);
        self.stage()?.gather(&[b], slots)
    }

    fn step_scatter(
        &mut self,
        f: &mut Self::StepFields,
        rows: crate::step::Rows,
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError> {
        self.step_wait(f)?;
        let b = dev_rows(f, rows);
        self.stage()?.scatter(&[b], slots, packed)
    }

    fn step_merge(
        &mut self,
        f: &mut Self::StepFields,
        parity: u8,
        sender: u32,
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError> {
        let who = "GpuTree::step_merge";
        if packed.len() != slots.len() * crate::step::Rows::F(parity).bytes() {
            return Err(KernelError::invalid(format!(
                "{who}: {} packed bytes for {} rows",
                packed.len(),
                slots.len()
            )));
        }
        if slots.is_empty() {
            return Ok(());
        }
        self.step_wait(f)?;
        let raw = self.step_fields(f, who)?;
        let d_slots = crate::devbuf::DeviceBuf::with(self.device, slots)?;
        let d_rows = crate::devbuf::DeviceBuf::with(self.device, packed)?;
        // SAFETY: live handle; device fields, owner table, list and rows of this device, kept
        // until the wait below.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_merge(
                self.raw.as_ptr(),
                &raw,
                f.owner.ptr() as *const u8,
                parity as i32,
                sender,
                d_slots.ptr() as *const u64,
                slots.len() as u64,
                d_rows.ptr() as *const std::ffi::c_void,
                f.counter.ptr() as *mut u64,
            )
        })?;
        self.step_wait(f)
    }

    fn move_fields(f: &mut Self::StepFields) -> &mut crate::data_move::GpuSlotFields {
        &mut f.slots
    }
}

// ==================== compressible multi-level step (comp_step.rs)

impl GpuTree {
    fn comp_fields(
        &self,
        f: &crate::comp_step::GpuCompStepFields,
        who: &str,
    ) -> Result<lbm_kernels::pool_comp_step_ffi::LbmPoolCompFields, KernelError> {
        if f.device() != self.device {
            return Err(KernelError::invalid(format!(
                "{who}: fields on device {}, tree on device {}",
                f.device(),
                self.device
            )));
        }
        Ok(f.raw())
    }

    /// Waits for the queued compressible passes; their fallback cells wait in `f.carry` for
    /// the next [`crate::comp_step::CompStepExec::comp_sync`].
    fn comp_wait(&mut self, f: &mut crate::comp_step::GpuCompStepFields) -> Result<(), KernelError> {
        let c = crate::comp_step::CompStepExec::comp_sync(self, f)?;
        f.carry += c;
        Ok(())
    }
}

impl crate::comp_step::CompStepExec for GpuTree {
    type CompStepFields = crate::comp_step::GpuCompStepFields;

    fn comp_aa(f: &Self::CompStepFields) -> bool {
        f.aa()
    }

    fn comp_range(&mut self, f: &mut Self::CompStepFields) -> Result<u32, KernelError> {
        self.comp_wait(f)?;
        let mut r = [0u32];
        f.range.read(&mut r)?;
        Ok(r[0])
    }

    fn comp_clear_range(&mut self, f: &mut Self::CompStepFields) -> Result<(), KernelError> {
        self.comp_wait(f)?;
        f.range.write(0, &[0u32])
    }

    fn comp_mask(&mut self, f: &mut Self::CompStepFields) -> Result<Vec<u64>, KernelError> {
        self.comp_fields(f, "GpuTree::comp_mask")?;
        self.comp_wait(f)?;
        let Some(w) = &f.wall_mask else {
            return Ok(Vec::new());
        };
        let mut out = vec![0u64; f.n_slots() as usize];
        w.read(&mut out)?;
        Ok(out)
    }

    fn comp_mask_or(&mut self, f: &mut Self::CompStepFields, bits: &[u64], inactive: &[u64]) -> Result<(), KernelError> {
        let who = "GpuTree::comp_mask_or";
        let mut w = self.comp_mask(f)?;
        let n = f.n_slots() as usize;
        if bits.len() > n {
            return Err(KernelError::invalid(format!("{who}: a mask of {} slots, {n} slots", bits.len())));
        }
        if let Some(&x) = inactive.iter().find(|&&x| x >= n as u64 * 64) {
            return Err(KernelError::invalid(format!("{who}: cell {x} outside {n} slots")));
        }
        if w.is_empty() {
            w = vec![0; n];
        }
        for (a, &b) in w.iter_mut().zip(bits) {
            *a |= b;
        }
        // the copies below do not wait for the tree's stream (comp_mask waited)
        match &f.wall_mask {
            Some(d) => d.write(0, &w)?,
            None if n > 0 => f.wall_mask = Some(crate::devbuf::DeviceBuf::with(self.device, &w)?),
            None => {}
        }
        if !inactive.is_empty() {
            let mut flags = vec![0u8; n * 64];
            f.comp.flags.read(&mut flags)?;
            for &x in inactive {
                flags[x as usize] = crate::comp_wall::FLAG_INACTIVE;
            }
            f.comp.flags.write(0, &flags)?;
        }
        Ok(())
    }

    fn comp_mask_clear(&mut self, f: &mut Self::CompStepFields, keep: &[u64]) -> Result<(), KernelError> {
        let mut w = self.comp_mask(f)?;
        let n = f.n_slots() as usize;
        if keep.len() > n {
            return Err(KernelError::invalid(format!(
                "GpuTree::comp_mask_clear: a mask of {} slots, {n} slots",
                keep.len()
            )));
        }
        let mut flags = vec![0u8; n * 64];
        f.comp.flags.read(&mut flags)?;
        // the copies below do not wait for the tree's stream (comp_mask waited)
        if crate::comp_wall::mask_clear(&mut w, &mut flags, keep) {
            f.comp.flags.write(0, &flags)?;
        }
        match &f.wall_mask {
            Some(d) => d.write(0, &w),
            None => Ok(()),
        }
    }

    fn comp_prepare(
        &mut self,
        f: &mut Self::CompStepFields,
        derived: &crate::tree::Derived,
        interfaces: &[u64],
    ) -> Result<(), KernelError> {
        let who = "GpuTree::comp_prepare";
        let cap = self.capacity(Pool::Slots)?;
        f.fit(cap)?;
        self.comp_fields(f, who)?;
        let ranges: Vec<u64> = derived.ranges.iter().flatten().copied().collect();
        // SAFETY: live handle; a device role buffer of n_slots entries; host ranges of
        // 4 n_levels entries.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_roles(
                self.raw.as_ptr(),
                f.role.ptr() as *mut u8,
                f.n_slots(),
                ranges.as_ptr(),
                derived.ranges.len() as u32,
            )
        })?;
        // SAFETY: live handle; a device owner buffer of at least n_slots entries.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_owners(
                self.raw.as_ptr(),
                f.owner.ptr() as *mut u8,
                f.n_slots(),
                derived.n_patches(),
            )
        })?;
        let dev = self.device;
        f.acc = interfaces
            .iter()
            .map(|&k| crate::devbuf::DeviceBuf::new(dev, (crate::comp_step::acc_len(k).0 * 8).max(8)))
            .collect::<Result<_, _>>()?;
        f.eacc = interfaces
            .iter()
            .map(|&k| crate::devbuf::DeviceBuf::new(dev, (crate::comp_step::acc_len(k).1 * 8).max(8)))
            .collect::<Result<_, _>>()?;
        let c = crate::comp_step::CompStepExec::comp_sync(self, f)?;
        f.carry += c;
        // the roles of a window were those of the old patch list (14.40)
        f.windows = crate::comp_step::Windows::none();
        Ok(())
    }

    fn comp_pass(
        &mut self,
        f: &mut Self::CompStepFields,
        pass: i32,
        arg: i32,
        begin: u64,
        n: u64,
        parity: u8,
        prm: &lbm_kernels::comp::CompParams,
    ) -> Result<(), KernelError> {
        let mut raw = self.comp_fields(f, "GpuTree::comp_pass")?;
        // inside a window of load movement the passes take its roles (14.40)
        if let Some(w) = f.windows.open() {
            if (w.role.bytes() as u64) < raw.n_slots {
                return Err(KernelError::invalid("GpuTree::comp_pass: a window without roles for the fields' slots"));
            }
            raw.slot_role = w.role.ptr() as *const u8;
        }
        // SAFETY: live handle; device fields of n_slots slots on this device.
        check(unsafe {
            lbm_kernels::pool_comp_step_ffi::lbm_pool_tree_gpu_comp_pass(
                self.raw.as_ptr(),
                &raw,
                pass,
                arg,
                parity as i32,
                begin,
                n,
                prm,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn comp_prolong(
        &mut self,
        f: &mut Self::CompStepFields,
        begin: u64,
        n: u64,
        table: u64,
        fine_parity: u8,
        fine: &lbm_kernels::comp::CompParams,
        coarse: &lbm_kernels::comp::CompParams,
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_prolong")?;
        // SAFETY: as for the passes.
        check(unsafe {
            lbm_kernels::pool_comp_step_ffi::lbm_pool_tree_gpu_comp_prolong(
                self.raw.as_ptr(),
                &raw,
                fine_parity as i32,
                begin,
                n,
                table,
                fine,
                coarse,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn comp_restrict(
        &mut self,
        f: &mut Self::CompStepFields,
        begin: u64,
        n: u64,
        table: u64,
        fine_parity: u8,
        coarse_parity: u8,
        fine: &lbm_kernels::comp::CompParams,
        coarse: &lbm_kernels::comp::CompParams,
        n_child: u32,
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_restrict")?;
        // SAFETY: as for the passes.
        check(unsafe {
            lbm_kernels::pool_comp_step_ffi::lbm_pool_tree_gpu_comp_restrict(
                self.raw.as_ptr(),
                &raw,
                fine_parity as i32,
                coarse_parity as i32,
                begin,
                n,
                table,
                fine,
                coarse,
                n_child,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn comp_reflux(
        &mut self,
        f: &mut Self::CompStepFields,
        pair: usize,
        begin: u64,
        n: u64,
        pass: i32,
        arg: i32,
        coarse_parity: u8,
        fine_parity: u8,
        prm: &lbm_kernels::comp::CompParams,
        n_child: u32,
    ) -> Result<(), KernelError> {
        let who = "GpuTree::comp_reflux";
        let raw = self.comp_fields(f, who)?;
        let (Some(acc), Some(eacc)) = (f.acc.get(pair), f.eacc.get(pair)) else {
            return Err(KernelError::invalid(format!("{who}: no accumulators for pair {pair}")));
        };
        let (na, ne) = crate::comp_step::acc_len(n);
        if acc.bytes() < na * 8 || eacc.bytes() < ne * 8 {
            return Err(KernelError::invalid(format!(
                "{who}: accumulators of pair {pair} hold fewer than {n} interface patches"
            )));
        }
        // inside a window the interfaces a transit buffer counts are left out
        let fine = pass == lbm_kernels::pool_step_ffi::LBM_POOL_REFLUX_FINE;
        let (at, n_at) = match f.windows.of_sums(pass, pair).and_then(|w| if fine { w.fine.as_ref() } else { w.coarse.as_ref() }) {
            Some((kept, n_kept)) => {
                if *n_kept == 0 {
                    return Ok(());
                }
                (kept.ptr() as *const u64, *n_kept)
            }
            _ => (std::ptr::null(), n),
        };
        // SAFETY: live handle; device fields and accumulators of this device.
        check(unsafe {
            lbm_kernels::pool_comp_step_ffi::lbm_pool_tree_gpu_comp_reflux(
                self.raw.as_ptr(),
                &raw,
                pass,
                arg,
                coarse_parity as i32,
                fine_parity as i32,
                begin,
                n,
                at,
                n_at,
                acc.ptr() as *mut f64,
                eacc.ptr() as *mut i64,
                prm,
                n_child,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn comp_sync(&mut self, f: &mut Self::CompStepFields) -> Result<u64, KernelError> {
        let mut count = 0u64;
        // SAFETY: live handle; the counter is one device u64.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_sync(
                self.raw.as_ptr(),
                f.counter.ptr() as *mut u64,
                &mut count,
            )
        })?;
        if count >= 1 << 40 {
            return Err(KernelError::invalid(format!(
                "GpuTree::comp_sync: {} elements read or wrote outside the fields",
                count >> 40
            )));
        }
        Ok(count + std::mem::take(&mut f.carry))
    }

    fn comp_fit(&mut self, f: &mut Self::CompStepFields) -> Result<(), KernelError> {
        let cap = self.capacity(Pool::Slots)?;
        f.fit(cap)
    }

    // ==================== load movement: begin (amr_pool.md 14.40)
    fn comp_window_roles(&mut self, f: &mut Self::CompStepFields, roles: Option<&crate::transit::WindowRoles>) -> Result<(), KernelError> {
        let who = "GpuTree::comp_window_roles";
        self.comp_fields(f, who)?;
        self.comp_wait(f)?;
        let Some(roles) = roles else {
            f.windows = crate::comp_step::Windows::none();
            return Ok(());
        };
        let mut role = vec![0u8; f.n_slots() as usize];
        if !role.is_empty() {
            f.role.read(&mut role)?;
        }
        // (the accumulators of a pair without interfaces are one element long)
        let acc = &f.acc;
        let n_of = |pair: usize| acc.get(pair).map_or(0, |a| crate::comp_step::acc_patches(a.bytes() / 8));
        let (fine, coarse) = roles.ifaces_kept(n_of, who)?;
        let device = self.device;
        let list = |k: Option<Vec<u64>>| -> Result<Option<(crate::devbuf::DeviceBuf, u64)>, KernelError> {
            k.map(|k| {
                let buf = if k.is_empty() { crate::devbuf::DeviceBuf::with(device, &[0u64])? } else { crate::devbuf::DeviceBuf::with(device, &k)? };
                Ok((buf, k.len() as u64))
            })
            .transpose()
        };
        let w = match roles.slot_roles(&role, who)? {
            Some(role) => Some(crate::comp_step::DevWindow {
                role: crate::devbuf::DeviceBuf::with(device, &role)?,
                fine: list(fine)?,
                coarse: list(coarse)?,
            }),
            None => None,
        };
        f.windows.set(roles.level, w);
        Ok(())
    }

    fn comp_iface_access(&mut self, f: &mut Self::CompStepFields, pair: usize) -> Result<crate::transit::RowsAccess, KernelError> {
        self.comp_wait(f)?;
        let (Some(acc), Some(eacc)) = (f.acc.get(pair), f.eacc.get(pair)) else {
            return Err(KernelError::invalid(format!("GpuTree::comp_iface_access: no accumulators for pair {pair}")));
        };
        let n = crate::comp_step::acc_patches(acc.bytes() / 8);
        let row = |base: *mut std::ffi::c_void, k: usize| crate::multi::DevRows {
            base,
            row_bytes: crate::transit::ACC_BYTES[k] as u64,
            n_rows: 2 * n,
        };
        Ok(crate::transit::RowsAccess::dev(self.device, &[row(acc.ptr(), 0), row(eacc.ptr(), 1)]))
    }

    fn comp_window(&mut self, f: &mut Self::CompStepFields, at: crate::comp_step::WindowAt) -> Result<(), KernelError> {
        f.windows.at(at, "GpuTree::comp_window")
    }

    fn comp_rows_access(
        &mut self,
        f: &mut Self::CompStepFields,
        rows: &[crate::comp_step::CompRows],
    ) -> Result<crate::transit::RowsAccess, KernelError> {
        self.comp_fields(f, "GpuTree::comp_rows_access")?;
        self.comp_wait(f)?;
        Ok(crate::transit::RowsAccess::dev(self.device, &f.dev_rows(rows)?))
    }

    fn comp_free_slots(&mut self, f: &mut Self::CompStepFields) -> Result<Vec<u64>, KernelError> {
        let live = self.live(Pool::Slots)?;
        Ok((0..f.n_slots()).filter(|&s| live.get(s as usize).is_none_or(|&b| b == 0)).collect())
    }

    fn comp_range_or(&mut self, f: &mut Self::CompStepFields, bits: u32) -> Result<(), KernelError> {
        if bits == 0 {
            return Ok(());
        }
        self.comp_wait(f)?;
        let mut r = [0u32];
        f.range.read(&mut r)?;
        f.range.write(0, &[r[0] | bits])
    }
    // ==================== load movement: end

    fn comp_move_fields(f: &mut Self::CompStepFields) -> &mut crate::comp_move::GpuCompSlotFields {
        &mut f.comp
    }

    fn comp_move(
        &mut self,
        f: &mut Self::CompStepFields,
        n: u64,
        own: &lbm_kernels::comp::CompParams,
        coarse: &lbm_kernels::comp::CompParams,
        finer: &lbm_kernels::comp::CompParams,
        n_child: u32,
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_move")?;
        // SAFETY: live handle; device fields of this device; the tree's own move list and saved
        // rows.
        check(unsafe {
            lbm_kernels::pool_comp_step_ffi::lbm_pool_tree_gpu_comp_move(
                self.raw.as_ptr(),
                &raw,
                List::Moves.id(),
                0,
                n,
                own,
                coarse,
                finer,
                n_child,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn comp_conserve(
        &mut self,
        f: &mut Self::CompStepFields,
        n: u64,
        fine: &lbm_kernels::comp::CompParams,
        coarse: &lbm_kernels::comp::CompParams,
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_conserve")?;
        // SAFETY: as for the move.
        check(unsafe {
            lbm_kernels::pool_comp_step_ffi::lbm_pool_tree_gpu_comp_conserve(
                self.raw.as_ptr(),
                &raw,
                List::Moves.id(),
                0,
                n,
                fine,
                coarse,
                f.counter.ptr() as *mut u64,
            )
        })
    }

    fn comp_gather(
        &mut self,
        f: &mut Self::CompStepFields,
        rows: &[crate::comp_step::CompRows],
        slots: &[u64],
    ) -> Result<Vec<u8>, KernelError> {
        self.comp_fields(f, "GpuTree::comp_gather")?;
        self.comp_wait(f)?;
        self.stage()?.gather(&f.dev_rows(rows)?, slots)
    }

    fn comp_scatter(
        &mut self,
        f: &mut Self::CompStepFields,
        rows: &[crate::comp_step::CompRows],
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError> {
        self.comp_fields(f, "GpuTree::comp_scatter")?;
        self.comp_wait(f)?;
        self.stage()?.scatter(&f.dev_rows(rows)?, slots, packed)
    }

    fn comp_merge(
        &mut self,
        f: &mut Self::CompStepFields,
        parity: u8,
        sender: u32,
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError> {
        let who = "GpuTree::comp_merge";
        if packed.len() != slots.len() * crate::comp_step::CompRows::F(parity).bytes() {
            return Err(KernelError::invalid(format!(
                "{who}: {} packed bytes for {} rows",
                packed.len(),
                slots.len()
            )));
        }
        let raw = self.comp_fields(f, who)?;
        if slots.is_empty() {
            return Ok(());
        }
        self.comp_wait(f)?;
        // the merge's flags: every cell fluid (comp_step::merge_view, 14.29)
        let cells = raw.n_slots as usize * crate::comp_step::CELLS;
        if f.all_fluid.as_ref().is_none_or(|b| b.bytes() < cells.max(1)) {
            f.all_fluid = Some(crate::devbuf::DeviceBuf::with(self.device, &vec![0u8; cells.max(1)])?);
        }
        let all_fluid = f.all_fluid.as_ref().map_or(std::ptr::null(), |b| b.ptr() as *const u8);
        let view = crate::comp_step::merge_view(&raw, parity, all_fluid, who)?;
        // the rows piece by piece through the kept memory (load_queue.md Q-D11)
        self.stage()?;
        let Some(mut stage) = self.stage.take() else {
            return Err(KernelError::invalid(format!("{who}: no row stage")));
        };
        let (tree, owner, counter) = (self.raw.as_ptr(), f.owner.ptr() as *const u8, f.counter.ptr() as *mut u64);
        let r = stage.each_piece(
            crate::comp_step::CompRows::F(parity).bytes(),
            slots,
            packed,
            |d_slots, d_rows, n| {
                // SAFETY: live handle; device fields, owner table, list and rows of this
                // device, kept until the wait after the piece.
                check(unsafe {
                    lbm_kernels::pool_step_ffi::lbm_pool_tree_gpu_step_merge(tree, &view, owner, parity as i32, sender, d_slots, n, d_rows, counter)
                })
            },
            || self.comp_wait(f),
        );
        self.stage = Some(stage);
        r
    }
}

// ==================== compressible wall stages (comp_wall.rs)

impl crate::comp_wall::CompWallExec for GpuTree {
    type CompWall = lbm_kernels::pool_wall::PoolGpuCompWall;

    unsafe fn comp_wall_new(
        &mut self,
        table: &crate::comp_wall::LbmWallTable,
        comp: &crate::comp_wall::LbmWallCompTable,
        aa: bool,
    ) -> Result<Self::CompWall, KernelError> {
        // SAFETY: the caller vouches for the tables.
        unsafe { lbm_kernels::pool_wall::PoolGpuCompWall::new(self.device, table, comp, aa) }
    }

    fn comp_wall_stage(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        stage: i32,
        prm: &crate::comp_wall::LbmWallCompParams,
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_stage")?;
        // SAFETY: live tree; device fields of n_slots slots on its device.
        unsafe { w.stage(self.raw.as_ptr(), &raw, parity, stage, prm) }
    }

    fn comp_wall_set(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32, data: &[f64]) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_set")?;
        // SAFETY: as comp_wall_stage.
        unsafe { w.set(self.raw.as_ptr(), &raw, parity, buf, data) }
    }

    fn comp_wall_set_i64(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32, data: &[i64]) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_set_i64")?;
        // SAFETY: as comp_wall_stage.
        unsafe { w.set_i64(self.raw.as_ptr(), &raw, parity, buf, data) }
    }

    fn comp_wall_get(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32) -> Result<Vec<f64>, KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_get")?;
        // SAFETY: as comp_wall_stage.
        unsafe { w.get(self.raw.as_ptr(), &raw, parity, buf) }
    }

    fn comp_wall_get_i64(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32) -> Result<Vec<i64>, KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_get_i64")?;
        // SAFETY: as comp_wall_stage.
        unsafe { w.get_i64(self.raw.as_ptr(), &raw, parity, buf) }
    }

    // ==================== wall columns: begin (docs/spec/wall_column.md)
    fn comp_wall_set_columns(&mut self, w: &mut Self::CompWall, table: &crate::comp_wall::ColumnTable, refs: &[i64]) -> Result<(), KernelError> {
        w.set_columns(self.device, table, refs)
    }

    fn comp_wall_read_columns(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        prm: &crate::comp_wall::LbmWallCompParams,
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_read_columns")?;
        // SAFETY: as comp_wall_stage.
        unsafe { w.read_columns(self.raw.as_ptr(), &raw, parity, prm) }
    }

    fn comp_wall_step_columns(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, first: bool) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_step_columns")?;
        // SAFETY: as comp_wall_stage.
        unsafe { w.step_columns(self.raw.as_ptr(), &raw, parity, first) }
    }

    fn comp_wall_write_columns(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        prm: &crate::comp_wall::LbmWallCompParams,
        cells: [u64; 2],
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_write_columns")?;
        // SAFETY: as comp_wall_stage.
        unsafe { w.write_columns(self.raw.as_ptr(), &raw, parity, prm, cells) }
    }

    fn comp_wall_get_columns(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        sites: &[u32],
        cells: &[u32],
    ) -> Result<(Vec<f64>, Vec<f64>), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_get_columns")?;
        // SAFETY: as comp_wall_stage.
        unsafe { w.get_columns(self.raw.as_ptr(), &raw, parity, sites, cells) }
    }

    fn comp_wall_put_columns(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        sites: &[u32],
        rows: &[f64],
        cells: &[u32],
        values: &[f64],
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_put_columns")?;
        // SAFETY: as comp_wall_stage.
        unsafe { w.put_columns(self.raw.as_ptr(), &raw, parity, sites, rows, cells, values) }
    }
    // ==================== wall columns: end
}

// ==================== compressible walls on devices: begin (comp_wall.rs)

impl crate::comp_wall::CompWallPartExec for GpuTree {
    fn comp_wall_set_tiers(&mut self, w: &mut Self::CompWall, t: crate::comp_wall::WallTiers) -> Result<(), KernelError> {
        w.set_tiers(t)
    }

    fn comp_wall_get_rows(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32, rows: &[i64]) -> Result<Vec<u64>, KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_get_rows")?;
        // SAFETY: live tree; device fields of n_slots slots on its device.
        unsafe { w.get_rows(self.raw.as_ptr(), &raw, parity, buf, rows) }
    }

    fn comp_wall_set_rows(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        buf: i32,
        rows: &[i64],
        data: &[u64],
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_wall_set_rows")?;
        // SAFETY: as comp_wall_get_rows.
        unsafe { w.set_rows(self.raw.as_ptr(), &raw, parity, buf, rows, data) }
    }
}

// ==================== compressible walls on devices: end

// ==================== compressible open boundaries (comp_open.rs)

impl crate::comp_open::CompOpenExec for GpuTree {
    type CompOpen = lbm_kernels::pool_open::PoolGpuOpen;

    fn comp_open_new(
        &mut self,
        f: &mut Self::CompStepFields,
        t: lbm_kernels::pool_open::PoolOpenTables,
    ) -> Result<Self::CompOpen, KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_open_new")?;
        self.comp_wait(f)?;
        // SAFETY: live tree; device fields of n_slots slots on its device.
        unsafe { lbm_kernels::pool_open::PoolGpuOpen::new(self.raw.as_ptr(), &raw, t, None) }
    }

    fn comp_open_stages(
        &mut self,
        o: &mut Self::CompOpen,
        f: &mut Self::CompStepFields,
        parity: u8,
        params: &lbm_kernels::comp::CompParams,
        op: &crate::comp_open::OpenParams,
        stages: &[(i32, i32)],
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_open_stages")?;
        // SAFETY: live tree; device fields of n_slots slots on its device.
        unsafe { o.stages(self.raw.as_ptr(), &raw, parity, params, op, stages) }
    }

    fn comp_open_snapshot(
        &mut self,
        o: &mut Self::CompOpen,
        f: &mut Self::CompStepFields,
    ) -> Result<crate::comp_open::OpenSnapshot, KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_open_snapshot")?;
        self.comp_wait(f)?;
        // SAFETY: live tree; device fields of n_slots slots on its device.
        unsafe { o.snapshot(self.raw.as_ptr(), &raw) }
    }

    fn comp_open_restore(
        &mut self,
        o: &mut Self::CompOpen,
        f: &mut Self::CompStepFields,
        s: &crate::comp_open::OpenSnapshot,
    ) -> Result<(), KernelError> {
        let raw = self.comp_fields(f, "GpuTree::comp_open_restore")?;
        self.comp_wait(f)?;
        // SAFETY: live tree; device fields of n_slots slots on its device.
        unsafe { o.restore(self.raw.as_ptr(), &raw, s) }
    }
}

// ------------------------------------------------------------------ the indicator (14.25)

impl crate::comp_indicate::CompIndicateExec for GpuTree {
    fn comp_indicate(
        &mut self,
        f: &mut crate::comp_step::GpuCompStepFields,
        derived: &crate::tree::Derived,
        params: &crate::indicator::IndicatorParams,
    ) -> Result<Vec<crate::indicator::PatchIndicator>, KernelError> {
        use crate::devbuf::DeviceBuf;
        use crate::indicator::PatchIndicator;
        use crate::tree::{Pool, TreeExec};
        let who = "GpuTree::comp_indicate";
        let raw = self.comp_fields(f, who)?;
        let a = params.raw()?;
        let n = derived.n_patches();
        if n == 0 {
            return Ok(Vec::new());
        }
        let used = self.hwm(Pool::Slots)?;
        if used == 0 {
            // a device that holds no patch (its pool is kept for levels the grid does not
            // have yet, 14.39): no value of its own; every patch has its owner's (C-D43)
            return Ok(vec![PatchIndicator::default(); n as usize]);
        }
        self.comp_wait(f)?;
        let lap = DeviceBuf::new(self.device, used as usize * 64 * 8)?;
        let lap_ok = DeviceBuf::new(self.device, used as usize * 64)?;
        let out = DeviceBuf::new(self.device, n as usize * std::mem::size_of::<PatchIndicator>())?;
        // SAFETY: live tree; device fields of n_slots slots on its device (checked by the
        // entry against `used`); scratch and output of the sizes passed.
        check(unsafe {
            lbm_kernels::pool_comp_step_ffi::lbm_pool_tree_gpu_comp_indicator(
                self.raw.as_ptr(),
                &raw,
                &a,
                used,
                n,
                lap.ptr() as *mut f64,
                lap_ok.ptr() as *mut u8,
                out.ptr() as *mut PatchIndicator,
            )
        })?;
        let mut host = vec![PatchIndicator::default(); n as usize];
        out.read(&mut host)?;
        Ok(host)
    }
}
