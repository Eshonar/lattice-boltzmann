//! The node pool on the CPU: host arrays, every pass split over threads (`split.rs`), each
//! range a call of the C entry points of `lbm_pool.h`; range results are joined in range
//! order, so the bits equal the GPU's.

use lbm_kernels::pool_ffi as ffi;
use lbm_kernels::{KernelError, check};

use crate::split::{Shared, Split, run};
use crate::tree::{CHILDREN, List, MapArgs, NBR, Nodes, Pool, Table, TreeExec};
use crate::{Alloc, CpuSlots, Round, SlotPool};

/// Lists other than the identity.
const LISTS: usize = 8;

/// The node pool of the CPU.
pub struct CpuTree {
    nodes: Nodes,
    pools: [CpuSlots; 2],
    rounds: [Option<Round>; 2],
    lists: [Vec<u64>; LISTS],
    tables: [Vec<i64>; 5],
    split: Split,
    placement: crate::multi::Placement,
    /// The placement's cuts in the view's layout.
    cuts: Vec<u64>,
    cuts_old: Vec<u64>,
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    own: Option<crate::multi::OwnSet>,
    // ==================== own set of a level: end
    /// The data slots are a pool of fixed size (amr_pool.md 14.39, C-D49).
    slots_fixed: bool,
    /// The sibling groups are a pool of fixed size (amr_pool.md 14.39, C-D49).
    groups_fixed: bool,
    /// The NUMA node of this device (amr_pool.md 14.53): its step fields are asked to live
    /// there and its step thread is bound there.
    numa_node: Option<u32>,
    /// One zero per cell of the slots of the compressible fields: the flags of the merge of
    /// pushed rows (`comp_merge`), made at the first merge and never written.
    all_fluid: Vec<u8>,
}

/// A node view that the ranges of one pass share; each range writes its own elements.
#[derive(Clone, Copy)]
struct View(ffi::LbmPoolTreeView);
// SAFETY: the ranges of one pass write disjoint nodes and outputs (element functions write
// only their own), and the pass ends before the arrays are used otherwise.
unsafe impl Send for View {}
unsafe impl Sync for View {}

#[derive(Clone, Copy)]
struct Args(ffi::LbmPoolTreeArgs);
// SAFETY: as for `View`.
unsafe impl Send for Args {}
unsafe impl Sync for Args {}

#[derive(Clone, Copy)]
struct ConstPtr(*const u64);
// SAFETY: read only during the pass.
unsafe impl Send for ConstPtr {}
unsafe impl Sync for ConstPtr {}

impl ConstPtr {
    fn get(self) -> *const u64 {
        self.0
    }
}

// Closures reach the wrapped values through these methods: a closure that named the field
// would capture the field alone (disjoint capture), without the wrappers' Sync.
impl View {
    fn raw(&self) -> &ffi::LbmPoolTreeView {
        &self.0
    }
}

impl Args {
    fn raw(&self) -> &ffi::LbmPoolTreeArgs {
        &self.0
    }
}

fn list_index(list: List, who: &str) -> Result<usize, KernelError> {
    match list {
        List::Nodes => Err(KernelError::invalid(format!("{who}: the identity is not a stored list"))),
        l => Ok(l.id() as usize),
    }
}

impl CpuTree {
    /// A tree of `groups` groups of unused nodes and `slots` data slots, both allocators
    /// empty, whose passes are split as `split`.
    pub fn new(groups: u64, slots: u64, split: Split) -> Result<Self, KernelError> {
        let n = (groups * CHILDREN) as usize;
        Ok(CpuTree {
            nodes: Nodes::unused(groups),
            pools: [CpuSlots::new(groups, split)?, CpuSlots::new(slots, split)?],
            rounds: [None, None],
            lists: std::array::from_fn(|_| vec![0u64; n]),
            tables: [
                vec![-1i64; slots as usize * NBR],
                vec![-1i64; n],
                vec![-1i64; n * CHILDREN as usize],
                vec![-1i64; slots as usize * NBR],
                vec![-1i64; crate::tree::origin_entries(slots) as usize],
            ],
            split,
            placement: crate::multi::Placement::single(),
            cuts: Vec::new(),
            cuts_old: Vec::new(),
            own: None,
            slots_fixed: false,
            groups_fixed: false,
            numa_node: None,
            all_fluid: Vec::new(),
        })
    }

    /// This tree as the tree of a device on NUMA node `node` (amr_pool.md 14.53).
    pub fn on_numa_node(mut self, node: u32) -> Self {
        self.numa_node = Some(node);
        self
    }

    /// The NUMA node of this device, if it has one.
    pub fn numa_node(&self) -> Option<u32> {
        self.numa_node
    }

    /// The node view with the placement's cuts.
    fn view(&mut self) -> ffi::LbmPoolTreeView {
        let mut v = self.nodes.view();
        let n = self.placement.cuts.n_devices();
        if n > 1 {
            v.cuts = self.cuts.as_ptr();
            v.cuts_old = if self.placement.old.is_some() {
                self.cuts_old.as_ptr()
            } else {
                std::ptr::null()
            };
            v.n_devices = n;
            v.cut_levels = self.placement.cuts.levels() as u32;
        }
        // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
        if let Some(o) = &self.own {
            v.own_keys = o.keys().as_ptr();
            v.n_own = o.keys().len() as u64;
            v.own_level = o.level() as u32;
            v.own_top = u32::from(o.top());
        }
        // ==================== own set of a level: end
        v
    }

    /// The node arrays (all groups of the capacity).
    pub fn nodes(&self) -> &Nodes {
        &self.nodes
    }

    /// The input pointer of `list` from `begin`, null for the identity (which must start at 0).
    fn input(&self, list: List, begin: u64, who: &str) -> Result<ConstPtr, KernelError> {
        match list {
            List::Nodes if begin == 0 => Ok(ConstPtr(std::ptr::null())),
            List::Nodes => Err(KernelError::invalid(format!(
                "{who}: the identity list starts at element 0"
            ))),
            l => {
                let v = &self.lists[l.id() as usize];
                if begin as usize > v.len() {
                    return Err(KernelError::invalid(format!("{who}: element {begin} past the list")));
                }
                // SAFETY: begin <= len.
                Ok(ConstPtr(unsafe { v.as_ptr().add(begin as usize) }))
            }
        }
    }

    fn check_span(&self, list: List, begin: u64, n: u64, who: &str) -> Result<(), KernelError> {
        let len = match list {
            List::Nodes => self.nodes.len(),
            l => self.lists[l.id() as usize].len() as u64,
        };
        if begin > len || n > len - begin {
            return Err(KernelError::invalid(format!(
                "{who}: [{begin}, +{n}) outside {len} entries"
            )));
        }
        Ok(())
    }
}

impl TreeExec for CpuTree {
    fn capacity(&self, pool: Pool) -> Result<u64, KernelError> {
        Ok(self.pools[pool.index()].capacity())
    }

    fn hwm(&self, pool: Pool) -> Result<u64, KernelError> {
        Ok(self.pools[pool.index()].hwm())
    }

    fn grow(&mut self, pool: Pool, capacity: u64) -> Result<(), KernelError> {
        if capacity <= self.pools[pool.index()].capacity() {
            return Ok(());
        }
        self.pools[pool.index()].grow(capacity)?;
        match pool {
            Pool::Groups => {
                self.nodes.resize(capacity);
                let n = (capacity * CHILDREN) as usize;
                for l in &mut self.lists {
                    l.resize(n, 0);
                }
                self.tables[1].resize(n, -1);
                self.tables[2].resize(n * CHILDREN as usize, -1);
            }
            Pool::Slots => {
                self.tables[0].resize(capacity as usize * NBR, -1);
                self.tables[3].resize(capacity as usize * NBR, -1);
                self.tables[4].resize(crate::tree::origin_entries(capacity) as usize, -1);
            }
        }
        Ok(())
    }

    fn restore(&mut self, pool: Pool, live: &[u8]) -> Result<(), KernelError> {
        self.rounds[pool.index()] = None;
        self.pools[pool.index()].restore(live)
    }

    fn live(&mut self, pool: Pool) -> Result<Vec<u8>, KernelError> {
        self.pools[pool.index()].live()
    }

    fn put_groups(&mut self, nodes: &Nodes, first: u64) -> Result<(), KernelError> {
        nodes.check("CpuTree::put_groups")?;
        if first + nodes.groups() > self.nodes.groups() {
            return Err(KernelError::invalid(format!(
                "CpuTree::put_groups: groups [{first}, +{}) outside {}",
                nodes.groups(),
                self.nodes.groups()
            )));
        }
        self.nodes.set_groups(nodes, first);
        Ok(())
    }

    fn get_groups(&mut self, first: u64, count: u64) -> Result<Nodes, KernelError> {
        if first + count > self.nodes.groups() {
            return Err(KernelError::invalid(format!(
                "CpuTree::get_groups: groups [{first}, +{count}) outside {}",
                self.nodes.groups()
            )));
        }
        Ok(self.nodes.groups_range(first, count))
    }

    fn put_list(&mut self, list: List, at: u64, src: &[u64]) -> Result<(), KernelError> {
        let who = "CpuTree::put_list";
        let k = list_index(list, who)?;
        self.check_span(list, at, src.len() as u64, who)?;
        self.lists[k][at as usize..at as usize + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn get_list(&mut self, list: List, at: u64, n: u64) -> Result<Vec<u64>, KernelError> {
        let who = "CpuTree::get_list";
        let k = list_index(list, who)?;
        self.check_span(list, at, n, who)?;
        Ok(self.lists[k][at as usize..(at + n) as usize].to_vec())
    }

    fn get_table(&mut self, table: Table, at: u64, n: u64) -> Result<Vec<i64>, KernelError> {
        let t = &self.tables[table.id() as usize];
        if at > t.len() as u64 || n > t.len() as u64 - at {
            return Err(KernelError::invalid(format!(
                "CpuTree::get_table: [{at}, +{n}) outside {} entries",
                t.len()
            )));
        }
        Ok(t[at as usize..(at + n) as usize].to_vec())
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
        let who = "CpuTree::select";
        self.check_span(src, begin, n, who)?;
        let d = list_index(dst, who)?;
        let view = View(self.view());
        let input = self.input(src, begin, who)?;
        let sums = run(n, self.split, |_, b, e| {
            let mut c = 0u64;
            // SAFETY: [b, e) lies in the input list (checked span); valid view.
            check(unsafe { ffi::lbm_pool_cpu_tree_count(view.raw(), pass, input.get(), b, e, &mut c) })?;
            Ok(c)
        })?;
        let mut bases = Vec::with_capacity(sums.len());
        let mut total = 0u64;
        for s in sums {
            bases.push(total);
            total += s;
        }
        let len = self.lists[d].len() as u64;
        if at > len || total > len - at {
            return Err(KernelError::invalid(format!(
                "{who}: {total} entries from {at} exceed the list of {len}"
            )));
        }
        // The output pointer comes from the same borrow as the input when both are one list;
        // the input range ends before `at` in the driver's use, and outputs never overlap it.
        let out = Shared::new(self.lists[d].as_mut_ptr());
        let input = if src == dst {
            // SAFETY: begin <= len, as checked.
            ConstPtr(unsafe { out.get().add(begin as usize) as *const u64 })
        } else {
            input
        };
        run(n, self.split, |k, b, e| {
            // SAFETY: range k writes out[at + bases[k] ..] up to the next range's base, inside
            // the list (checked) and written by no other range.
            check(unsafe {
                ffi::lbm_pool_cpu_tree_scatter(view.raw(), pass, input.get(), b, e, at + bases[k], out.get())
            })
        })?;
        Ok(total)
    }

    fn map(
        &mut self,
        pass: i32,
        list: List,
        begin: u64,
        n: u64,
        args: &MapArgs,
    ) -> Result<u64, KernelError> {
        let who = "CpuTree::map";
        self.check_span(list, begin, n, who)?;
        let mut a = ffi::LbmPoolTreeArgs {
            has_next: args.has_next as i32,
            out_base: args.out_base,
            max_level: args.decide.max_level as i32,
            min_level: args.decide.min_level as i32,
            buffer: args.decide.buffer as i32,
            target: args.target as i32,
            from: args.from as i32,
            need_mask: args.need_mask as i32,
            ..Default::default()
        };
        if let Some(p) = args.round {
            let r = self.rounds[p.index()]
                .as_ref()
                .ok_or_else(|| KernelError::invalid(format!("{who}: no round of {p:?}")))?;
            if r.offsets.len() as u64 != n + 1 {
                return Err(KernelError::invalid(format!(
                    "{who}: the round has {} requesters, the list {n}",
                    r.offsets.len().saturating_sub(1)
                )));
            }
            a.round_offsets = r.offsets.as_ptr();
            a.round_slots = r.slots.as_ptr();
        }
        if let Some(o) = args.out {
            if o == list {
                return Err(KernelError::invalid(format!("{who}: {o:?} is input and output")));
            }
            let k = list_index(o, who)?;
            if (self.lists[k].len() as u64) < n {
                return Err(KernelError::invalid(format!("{who}: {o:?} is shorter than the list")));
            }
            a.out_u64 = self.lists[k].as_mut_ptr();
        }
        if let Some(t) = args.table {
            let t = &mut self.tables[t.id() as usize];
            a.out_i64 = t.as_mut_ptr();
            a.out_len = t.len() as u64;
        }
        let view = View(self.view());
        let input = self.input(list, begin, who)?;
        let a = Args(a);
        let errors = run(n, self.split, |_, b, e| {
            let mut c = 0u64;
            // SAFETY: [b, e) lies in the list (checked span); every element writes its own
            // nodes and outputs; the outputs are as long as the list or bound-checked.
            check(unsafe { ffi::lbm_pool_cpu_tree_map(view.raw(), pass, input.get(), b, e, a.raw(), &mut c) })?;
            Ok(c)
        })?;
        Ok(errors.into_iter().sum())
    }

    fn allocate(
        &mut self,
        pool: Pool,
        count_pass: i32,
        list: List,
        begin: u64,
        n: u64,
    ) -> Result<Alloc, KernelError> {
        let who = "CpuTree::allocate";
        self.check_span(list, begin, n, who)?;
        let mut counts = vec![0u64; n as usize];
        let a = Args(ffi::LbmPoolTreeArgs {
            out_u64: counts.as_mut_ptr(),
            ..Default::default()
        });
        let view = View(self.view());
        let input = self.input(list, begin, who)?;
        run(n, self.split, |_, b, e| {
            let mut c = 0u64;
            // SAFETY: as in `map`; the counts have one entry per element.
            check(unsafe { ffi::lbm_pool_cpu_tree_map(view.raw(), count_pass, input.get(), b, e, a.raw(), &mut c) })
        })?;
        self.rounds[pool.index()] = None;
        let r = self.pools[pool.index()].allocate(&counts)?;
        if let Alloc::Done { .. } = r {
            self.rounds[pool.index()] = Some(self.pools[pool.index()].round()?);
        }
        Ok(r)
    }

    fn release(&mut self, pool: Pool, list: List, begin: u64, n: u64) -> Result<(), KernelError> {
        let who = "CpuTree::release";
        let k = list_index(list, who)?;
        self.check_span(list, begin, n, who)?;
        let values = self.lists[k][begin as usize..(begin + n) as usize].to_vec();
        self.pools[pool.index()].release(&values)
    }

    fn placement(&self) -> &crate::multi::Placement {
        &self.placement
    }

    fn set_placement(&mut self, p: crate::multi::Placement) -> Result<(), KernelError> {
        p.check()?;
        crate::multi::check_own(&p, self.own.as_ref())?;
        let (cuts, old) = p.flat();
        self.cuts = cuts;
        self.cuts_old = old;
        self.placement = p;
        Ok(())
    }

    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    fn own(&self) -> Option<&crate::multi::OwnSet> {
        self.own.as_ref()
    }

    fn set_own(&mut self, own: Option<crate::multi::OwnSet>) -> Result<(), KernelError> {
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

/// Move fields and parameters that the ranges of one move share; each range writes the F of
/// its own patches only.
#[derive(Clone, Copy)]
struct MoveArgs {
    fields: lbm_kernels::pool_move_ffi::LbmPoolMoveFields,
    own: lbm_kernels::ffi::LbmParams,
    coarse: lbm_kernels::ffi::LbmParams,
    finer: lbm_kernels::ffi::LbmParams,
}
// SAFETY: as for `View`: disjoint writes, the move ends before the buffers are used otherwise.
unsafe impl Send for MoveArgs {}
unsafe impl Sync for MoveArgs {}

impl MoveArgs {
    fn get(&self) -> &MoveArgs {
        self
    }
}

impl crate::data_move::MoveExec for CpuTree {
    type Fields = crate::data_move::SlotFields;

    fn save_rows(&mut self) -> Result<(), KernelError> {
        let n = self.pools[Pool::Slots.index()].hwm() as usize * NBR;
        let [nbr, _, _, old, _] = &mut self.tables;
        old[..n].copy_from_slice(&nbr[..n]);
        Ok(())
    }

    fn move_list(
        &mut self,
        fields: &mut Self::Fields,
        n: u64,
        own: &lbm_kernels::ffi::LbmParams,
        coarse: &lbm_kernels::ffi::LbmParams,
        finer: &lbm_kernels::ffi::LbmParams,
    ) -> Result<u64, KernelError> {
        let who = "CpuTree::move_list";
        self.check_span(List::Moves, 0, n, who)?;
        let raw = fields.raw(
            &self.tables[Table::NbrOld.id() as usize],
            &self.tables[Table::Origin.id() as usize],
            who,
        )?;
        let args = MoveArgs {
            fields: raw,
            own: *own,
            coarse: *coarse,
            finer: *finer,
        };
        let view = View(self.view());
        let list = ConstPtr(self.lists[List::Moves.id() as usize].as_ptr());
        let parts = run(n, self.split, |_, b, e| {
            let a = args.get();
            let mut fallback = 0u64;
            // SAFETY: valid node arrays, a list of n nodes, fields of `n_slots` slots and saved
            // rows for them; this range writes the F of its own patches only.
            check(unsafe {
                lbm_kernels::pool_move_ffi::lbm_pool_cpu_move(
                    view.raw(),
                    &a.fields,
                    list.get(),
                    b,
                    e,
                    &a.own,
                    &a.coarse,
                    &a.finer,
                    &mut fallback,
                )
            })?;
            Ok(fallback)
        })?;
        Ok(parts.iter().sum())
    }
}

// ==================== threshold search (plan.rs)

/// The indicator values that the ranges of one plan pass share; each range touches its own
/// entries only.
#[derive(Clone, Copy)]
struct ValuesPtr(*mut crate::indicator::PatchIndicator);
// SAFETY: as for `View`.
unsafe impl Send for ValuesPtr {}
unsafe impl Sync for ValuesPtr {}

impl ValuesPtr {
    fn get(self) -> *mut crate::indicator::PatchIndicator {
        self.0
    }
}

impl CpuTree {
    fn check_values(&self, len: usize, begin: u64, n: u64, who: &str) -> Result<(), KernelError> {
        self.check_span(List::Patches, begin, n, who)?;
        if begin + n > len as u64 {
            return Err(KernelError::invalid(format!(
                "{who}: entries [{begin}, +{n}) of {len} indicator values"
            )));
        }
        Ok(())
    }
}

impl crate::plan::PlanExec for CpuTree {
    type Values = Vec<crate::indicator::PatchIndicator>;

    fn new_values(&self, n: u64) -> Result<Self::Values, KernelError> {
        Ok(vec![crate::plan::no_request(); n as usize])
    }

    fn values_len(&self, v: &Self::Values) -> u64 {
        v.len() as u64
    }

    fn read_values(&self, v: &Self::Values) -> Result<Vec<crate::indicator::PatchIndicator>, KernelError> {
        Ok(v.clone())
    }

    fn write_values(
        &self,
        v: &mut Self::Values,
        at: u64,
        src: &[crate::indicator::PatchIndicator],
    ) -> Result<(), KernelError> {
        let at = at as usize;
        if at > v.len() || src.len() > v.len() - at {
            return Err(KernelError::invalid(format!(
                "CpuTree::write_values: {} entries at {at} of {}",
                src.len(),
                v.len()
            )));
        }
        v[at..at + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn indicate(
        &mut self,
        fields: &Self::Fields,
        derived: &crate::tree::Derived,
        params: &crate::indicator::IndicatorParams,
        v: &mut Self::Values,
    ) -> Result<(), KernelError> {
        let who = "CpuTree::indicate";
        let n = derived.n_patches();
        self.check_values(v.len(), 0, n, who)?;
        if n == 0 {
            return Ok(());
        }
        let slots = fields.slots() as usize;
        let nbr = &self.tables[Table::Nbr.id() as usize];
        if nbr.len() < slots * NBR {
            return Err(KernelError::invalid(format!(
                "{who}: fields of {slots} slots, kernel rows for {}",
                nbr.len() / NBR
            )));
        }
        let level = crate::indicator::LevelFields {
            m: &fields.m,
            flags: &fields.flags,
            nbr: &nbr[..slots * NBR],
            n_macro: 4,
        };
        let list = &self.lists[List::PatchSlots.id() as usize][..n as usize];
        let out = crate::indicator::cpu_indicator(&level, params, Some(list), 0, self.split)?;
        v[..n as usize].copy_from_slice(&out);
        Ok(())
    }

    fn plan_mask(&mut self, v: &mut Self::Values, begin: u64, n: u64) -> Result<u64, KernelError> {
        let who = "CpuTree::plan_mask";
        self.check_values(v.len(), begin, n, who)?;
        let view = View(self.view());
        let input = self.input(List::Patches, begin, who)?;
        // SAFETY: begin + n <= len, as checked.
        let ind = ValuesPtr(unsafe { v.as_mut_ptr().add(begin as usize) });
        let parts = run(n, self.split, |_, b, e| {
            let mut c = 0u64;
            // SAFETY: [b, e) lies in the list and in the values (checked); this range writes
            // its own entries only.
            check(unsafe {
                lbm_kernels::pool_plan_ffi::lbm_pool_cpu_plan_mask(view.raw(), input.get(), b, e, ind.get(), &mut c)
            })?;
            Ok(c)
        })?;
        Ok(parts.iter().sum())
    }

    fn plan_seed(
        &mut self,
        v: &Self::Values,
        begin: u64,
        n: u64,
        a: &crate::plan::PlanArgs,
    ) -> Result<(), KernelError> {
        let who = "CpuTree::plan_seed";
        self.check_values(v.len(), begin, n, who)?;
        let view = View(self.view());
        let input = self.input(List::Patches, begin, who)?;
        // SAFETY: begin + n <= len, as checked; the pass only reads the values.
        let ind = ValuesPtr(unsafe { v.as_ptr().add(begin as usize) as *mut _ });
        let a = *a;
        run(n, self.split, |_, b, e| {
            // SAFETY: [b, e) lies in the list and in the values (checked); every element
            // writes the `dec` of its own node only.
            check(unsafe {
                lbm_kernels::pool_plan_ffi::lbm_pool_cpu_plan_seed(view.raw(), input.get(), b, e, ind.get(), &a)
            })
        })?;
        Ok(())
    }

    fn copy_nodes_from(&mut self, src: &Self) -> Result<(), KernelError> {
        let groups = src.nodes.groups();
        self.grow(Pool::Groups, groups)?;
        self.pools[Pool::Groups.index()].copy_state_from(&src.pools[Pool::Groups.index()]);
        self.rounds[Pool::Groups.index()] = None;
        self.nodes.set_groups(&src.nodes, 0);
        let mine = self.nodes.groups();
        if mine > groups {
            self.nodes.set_groups(&Nodes::unused(mine - groups), groups);
        }
        let n = (groups * CHILDREN) as usize;
        for (d, s) in self.lists.iter_mut().zip(&src.lists) {
            d[..n].copy_from_slice(&s[..n]);
        }
        Ok(())
    }
}

// ==================== compressible data move (comp_move.rs)

/// Move fields that the ranges of one compressible move share; each range writes E, r and A
/// of its own patches only.
#[derive(Clone, Copy)]
struct CompMoveArgs(lbm_kernels::pool_move_comp_ffi::LbmPoolCompMoveFields);
// SAFETY: as for `View`: disjoint writes, the move ends before the buffers are used otherwise.
unsafe impl Send for CompMoveArgs {}
unsafe impl Sync for CompMoveArgs {}

impl CompMoveArgs {
    fn get(&self) -> &lbm_kernels::pool_move_comp_ffi::LbmPoolCompMoveFields {
        &self.0
    }
}

impl crate::comp_move::CompMoveExec for CpuTree {
    type CompFields = crate::comp_move::CompSlotFields;

    fn move_comp_list(&mut self, fields: &mut Self::CompFields, n: u64, levels_below: i32) -> Result<(), KernelError> {
        let who = "CpuTree::move_comp_list";
        self.check_span(List::Moves, 0, n, who)?;
        let args = CompMoveArgs(fields.raw(&self.tables[Table::NbrOld.id() as usize], levels_below, who)?);
        let view = View(self.view());
        let list = ConstPtr(self.lists[List::Moves.id() as usize].as_ptr());
        run(n, self.split, |_, b, e| {
            // SAFETY: valid node arrays, a list of n nodes, fields of `n_slots` slots and saved
            // rows for them; this range writes E, r and A of its own patches only.
            check(unsafe {
                lbm_kernels::pool_move_comp_ffi::lbm_pool_cpu_move_comp(view.raw(), args.get(), list.get(), b, e)
            })
        })?;
        Ok(())
    }
}

// ==================== multi-level step (step.rs)

/// Packed rows as 8-byte words for a merge: the bytes themselves where they lie on a word
/// boundary (a buffer of the allocator does), else a copy.
fn packed_words(packed: &[u8]) -> std::borrow::Cow<'_, [u64]> {
    // SAFETY: every bit pattern is a u64.
    let (head, words, tail) = unsafe { packed.align_to::<u64>() };
    if head.is_empty() && tail.is_empty() {
        std::borrow::Cow::Borrowed(words)
    } else {
        packed.as_chunks::<8>().0.iter().map(|w| u64::from_ne_bytes(*w)).collect()
    }
}

/// A value that the ranges of one step pass share read-only (raw pointers inside).
#[derive(Clone, Copy)]
struct Ptr<T>(T);
// SAFETY: the pointers lead to buffers that the ranges of one pass read, or write at their own
// elements only (patches of distinct slots, interface entries), and the pass ends before the
// buffers are used otherwise.
unsafe impl<T> Send for Ptr<T> {}
unsafe impl<T> Sync for Ptr<T> {}

impl<T: Copy> Ptr<T> {
    fn get(&self) -> T {
        self.0
    }
}

impl CpuTree {
    /// The split of a loop of a wall stage (table nodes, ring cells, surfels, links): an
    /// element is a cell's worth of work, a 64th of a patch.
    fn wall_split(&self) -> Split {
        Split {
            threads: self.split.threads,
            grain: (self.split.grain >> 4).max(1),
        }
    }

    /// The split of a step pass.
    fn step_split(&self) -> Split {
        self.split.patches()
    }

    fn check_table(&self, table: Table, begin: u64, n: u64, width: u64, who: &str) -> Result<(), KernelError> {
        let len = self.tables[table.id() as usize].len() as u64 / width;
        if begin > len || n > len - begin {
            return Err(KernelError::invalid(format!(
                "{who}: table entries [{begin}, +{n}) outside {len}"
            )));
        }
        Ok(())
    }

    fn list_at(&self, list: List, begin: u64) -> Ptr<*const u64> {
        // SAFETY: callers check the span first, so begin <= len.
        Ptr(unsafe { self.lists[list.id() as usize].as_ptr().add(begin as usize) })
    }

    fn step_raw(&self, f: &mut crate::step::StepFields, who: &str) -> Result<Ptr<lbm_kernels::pool_step_ffi::LbmPoolStepFields>, KernelError> {
        Ok(Ptr(f.raw(
            &self.tables[Table::Nbr.id() as usize],
            &self.tables[Table::Origin.id() as usize],
            who,
        )?))
    }

    fn step_phase(
        &mut self,
        f: &mut crate::step::StepFields,
        begin: u64,
        n: u64,
        parity: u8,
        prm: &lbm_kernels::ffi::LbmParams,
        collide: bool,
        who: &str,
    ) -> Result<(), KernelError> {
        self.check_span(List::PatchSlots, begin, n, who)?;
        let raw = self.step_raw(f, who)?;
        let view = Ptr(crate::step::level_view(&raw.get(), parity));
        let prm = Ptr(*prm);
        let list = self.list_at(List::PatchSlots, begin);
        run(n, self.step_split(), |_, b, e| {
            let (v, p) = (view.get(), prm.get());
            // SAFETY: a level view of fields of n_slots slots whose neighbour table the tree
            // wrote; the list holds distinct slots below n_slots, each range its own part.
            check(unsafe {
                let at = list.get().add(b as usize);
                if collide {
                    lbm_kernels::ffi::lbm_cpu_collide_push_list(&v, &p, at, e - b)
                } else {
                    lbm_kernels::ffi::lbm_cpu_macro_list(&v, &p, at, e - b)
                }
            })
        })?;
        Ok(())
    }
}

/// One buffer of the step fields as rows of slots.
fn host_rows(f: &mut crate::step::StepFields, rows: crate::step::Rows, who: &str) -> Result<crate::multi::HostRows, KernelError> {
    let n = f.n_slots();
    let bytes = rows.bytes();
    let (base, len) = match rows {
        crate::step::Rows::M => (f.slots.m.as_mut_ptr() as *mut std::ffi::c_void, f.slots.m.len() * 8),
        crate::step::Rows::F(0) => (f.slots.f.as_mut_ptr() as *mut std::ffi::c_void, f.slots.f.len() * 8),
        crate::step::Rows::F(_) => (f.f1.as_mut_ptr() as *mut std::ffi::c_void, f.f1.len() * 8),
    };
    if len != n as usize * bytes {
        return Err(KernelError::invalid(format!("{who}: {len} bytes for {n} slots of {rows:?}")));
    }
    Ok(crate::multi::HostRows {
        base,
        row_bytes: bytes as u64,
        n_rows: n,
    })
}

impl crate::step::StepExec for CpuTree {
    type StepFields = crate::step::StepFields;

    fn step_prepare(
        &mut self,
        f: &mut Self::StepFields,
        derived: &crate::tree::Derived,
        interfaces: &[u64],
    ) -> Result<(), KernelError> {
        use lbm_kernels::pool_step_ffi::{LBM_POOL_SLOT_COVERED, LBM_POOL_SLOT_GHOST, LBM_POOL_SLOT_REAL};
        let who = "CpuTree::step_prepare";
        let cap = self.capacity(Pool::Slots)?;
        f.grow(cap);
        let n = f.n_slots();
        f.role.iter_mut().for_each(|r| *r = 0);
        let slots = &self.lists[List::PatchSlots.id() as usize];
        for r in &derived.ranges {
            for (k, v) in [(0usize, LBM_POOL_SLOT_REAL), (1, LBM_POOL_SLOT_GHOST), (2, LBM_POOL_SLOT_COVERED)] {
                for &s in &slots[r[k] as usize..r[k + 1] as usize] {
                    // a patch without a slot on this device (several devices) has none to mark
                    if s < n {
                        f.role[s as usize] = v;
                    }
                }
            }
        }
        // the device of every slot's patch (several devices, 13.9)
        f.owner.iter_mut().for_each(|o| *o = 0);
        let np = derived.n_patches();
        self.check_span(List::Patches, 0, np, who)?;
        self.check_span(List::PatchSlots, 0, np, who)?;
        let tree = self.view();
        // SAFETY: the node arrays, two lists of np entries, an owner table of n entries.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_cpu_step_owners(
                &tree,
                f.owner.as_mut_ptr(),
                n,
                self.list_at(List::Patches, 0).get(),
                self.list_at(List::PatchSlots, 0).get(),
                0,
                np,
            )
        })?;
        let raw = self.step_raw(f, who)?;
        let view = Ptr(crate::step::level_view(&raw.get(), 0));
        let out = Shared::new(f.interior.as_mut_ptr());
        run(n, self.step_split(), |_, b, e| {
            let v = view.get();
            // SAFETY: flags and nbr of n_slots slots; each range writes out[b .. e).
            check(unsafe { lbm_kernels::ffi::lbm_cpu_interior_mask(&v, out.get().add(b as usize), b, e) })
        })?;
        f.acc = interfaces
            .iter()
            .map(|&k| vec![0.0; k as usize * crate::step::REFLUX_K * 64])
            .collect();
        f.count = 0;
        Ok(())
    }

    fn step_macro(&mut self, f: &mut Self::StepFields, begin: u64, n: u64, parity: u8, prm: &lbm_kernels::ffi::LbmParams) -> Result<(), KernelError> {
        self.step_phase(f, begin, n, parity, prm, false, "CpuTree::step_macro")
    }

    fn step_collide(&mut self, f: &mut Self::StepFields, begin: u64, n: u64, parity: u8, prm: &lbm_kernels::ffi::LbmParams) -> Result<(), KernelError> {
        self.step_phase(f, begin, n, parity, prm, true, "CpuTree::step_collide")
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
        let who = "CpuTree::step_prolong";
        self.check_span(List::PatchSlots, begin, n, who)?;
        self.check_table(Table::Ghost, table, n, 1, who)?;
        let raw = self.step_raw(f, who)?;
        let (slots, nodes) = (self.list_at(List::PatchSlots, begin), self.list_at(List::Patches, begin));
        // SAFETY: table <= len, checked above.
        let src = Ptr(unsafe { self.tables[Table::Ghost.id() as usize].as_ptr().add(table as usize) });
        let prm = Ptr(*fine);
        let cprm = Ptr(*coarse);
        let parts = run(n, self.step_split(), |_, b, e| {
            let (r, p, cp) = (raw.get(), prm.get(), cprm.get());
            let mut fallback = 0u64;
            // SAFETY: lists and table of n entries from their starts; each range writes the F
            // of its own ghosts.
            check(unsafe {
                lbm_kernels::pool_step_ffi::lbm_pool_cpu_step_prolong(
                    &r,
                    fine_parity as i32,
                    slots.get(),
                    nodes.get(),
                    src.get(),
                    b,
                    e,
                    &p,
                    &cp,
                    &mut fallback,
                )
            })?;
            Ok(fallback)
        })?;
        f.count += parts.iter().sum::<u64>();
        Ok(())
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
        let who = "CpuTree::step_restrict";
        self.check_span(List::PatchSlots, begin, n, who)?;
        self.check_table(Table::Covered, table, n, CHILDREN, who)?;
        let raw = self.step_raw(f, who)?;
        let slots = self.list_at(List::PatchSlots, begin);
        // SAFETY: 8 table <= len, checked above.
        let kids = Ptr(unsafe {
            self.tables[Table::Covered.id() as usize]
                .as_ptr()
                .add((table * CHILDREN) as usize)
        });
        let (pf, pc) = (Ptr(*fine), Ptr(*coarse));
        run(n, self.step_split(), |_, b, e| {
            let (r, f, c) = (raw.get(), pf.get(), pc.get());
            // SAFETY: as for the prolong; each range writes the F of its own covered patches.
            check(unsafe {
                lbm_kernels::pool_step_ffi::lbm_pool_cpu_step_restrict(
                    &r,
                    fine_parity as i32,
                    coarse_parity as i32,
                    slots.get(),
                    kids.get(),
                    b,
                    e,
                    &f,
                    &c,
                )
            })
        })?;
        Ok(())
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
        let who = "CpuTree::step_reflux";
        self.check_span(List::Reflux, begin, n, who)?;
        let need = n as usize * crate::step::REFLUX_K * 64;
        if f.acc.get(pair).map(|a| a.len()) != Some(need) {
            return Err(KernelError::invalid(format!(
                "{who}: no accumulators for {n} interface patches of pair {pair}"
            )));
        }
        let raw = self.step_raw(f, who)?;
        let tree = View(self.view());
        let nodes = self.list_at(List::Reflux, begin);
        let acc = Shared::new(f.acc[pair].as_mut_ptr());
        let p = Ptr(*prm);
        run(n, self.step_split(), |_, b, e| {
            let (r, q) = (raw.get(), p.get());
            // SAFETY: the node arrays, a list of n interface nodes and accumulators for them;
            // each range writes its own accumulators (coarse, fine) or its own coarse patches
            // (apply: distinct interface patches).
            check(unsafe {
                lbm_kernels::pool_step_ffi::lbm_pool_cpu_step_reflux(
                    tree.raw(),
                    &r,
                    pass,
                    arg,
                    coarse_parity as i32,
                    fine_parity as i32,
                    nodes.get(),
                    b,
                    e,
                    acc.get(),
                    &q,
                )
            })
        })?;
        Ok(())
    }

    fn step_copy(&mut self, f: &mut Self::StepFields, begin: u64, n: u64, from: u8, to: u8) -> Result<(), KernelError> {
        let who = "CpuTree::step_copy";
        self.check_span(List::PatchSlots, begin, n, who)?;
        let raw = self.step_raw(f, who)?;
        let slots = self.list_at(List::PatchSlots, begin);
        run(n, self.step_split(), |_, b, e| {
            let r = raw.get();
            // SAFETY: distinct slots below n_slots; each range copies its own.
            check(unsafe {
                lbm_kernels::pool_step_ffi::lbm_pool_cpu_step_copy(&r, from as i32, to as i32, slots.get(), b, e)
            })
        })?;
        Ok(())
    }

    fn step_conserve(
        &mut self,
        f: &mut Self::StepFields,
        n: u64,
        fine: &lbm_kernels::ffi::LbmParams,
        coarse: &lbm_kernels::ffi::LbmParams,
    ) -> Result<(), KernelError> {
        let who = "CpuTree::step_conserve";
        self.check_span(List::Moves, 0, n, who)?;
        let raw = self.step_raw(f, who)?;
        let tree = View(self.view());
        let nodes = self.list_at(List::Moves, 0);
        let (pf, pc) = (Ptr(*fine), Ptr(*coarse));
        run(n, self.step_split(), |_, b, e| {
            let (r, a, c) = (raw.get(), pf.get(), pc.get());
            // SAFETY: the node arrays and a list of n moved nodes; each range writes the F of
            // its own new children and reads parents, which no move writes.
            check(unsafe {
                lbm_kernels::pool_step_ffi::lbm_pool_cpu_step_conserve(tree.raw(), &r, 0, nodes.get(), b, e, &a, &c)
            })
        })?;
        Ok(())
    }

    fn step_sync(&mut self, f: &mut Self::StepFields) -> Result<u64, KernelError> {
        Ok(std::mem::take(&mut f.count))
    }

    fn step_gather(&mut self, f: &mut Self::StepFields, rows: crate::step::Rows, slots: &[u64]) -> Result<Vec<u8>, KernelError> {
        let b = host_rows(f, rows, "CpuTree::step_gather")?;
        crate::multi::host_gather(&[b], slots, self.step_split())
    }

    fn step_scatter(
        &mut self,
        f: &mut Self::StepFields,
        rows: crate::step::Rows,
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError> {
        let b = host_rows(f, rows, "CpuTree::step_scatter")?;
        crate::multi::host_scatter(&[b], slots, packed, self.step_split())
    }

    fn step_merge(
        &mut self,
        f: &mut Self::StepFields,
        parity: u8,
        sender: u32,
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError> {
        let who = "CpuTree::step_merge";
        let row = crate::step::Rows::F(parity).bytes();
        if packed.len() != slots.len() * row {
            return Err(KernelError::invalid(format!(
                "{who}: {} packed bytes for {} rows",
                packed.len(),
                slots.len()
            )));
        }
        if f.owner.len() as u64 != f.n_slots() {
            return Err(KernelError::invalid(format!("{who}: the owner table does not match the slots")));
        }
        if slots.is_empty() {
            return Ok(());
        }
        let words = packed_words(packed);
        let raw = self.step_raw(f, who)?;
        let owner = Ptr(f.owner.as_ptr());
        let list = Ptr(slots.as_ptr());
        let rows = Ptr(words.as_ptr() as *const std::ffi::c_void);
        run(slots.len() as u64, self.step_split(), |_, b, e| {
            let r = raw.get();
            // SAFETY: fields of n_slots slots with the tree's neighbour table, an owner table of
            // n_slots entries, a list of distinct slots and its packed rows; each range
            // writes the slots of its own entries.
            check(unsafe {
                lbm_kernels::pool_step_ffi::lbm_pool_cpu_step_merge(
                    &r,
                    owner.get(),
                    parity as i32,
                    sender,
                    list.get(),
                    b,
                    e,
                    rows.get(),
                )
            })
        })?;
        Ok(())
    }

    fn move_fields(f: &mut Self::StepFields) -> &mut crate::data_move::SlotFields {
        &mut f.slots
    }
}

// ==================== compressible multi-level step (comp_step.rs)

impl CpuTree {
    fn comp_raw(
        &self,
        f: &mut crate::comp_step::CompStepFields,
        who: &str,
    ) -> Result<Ptr<lbm_kernels::pool_comp_step_ffi::LbmPoolCompFields>, KernelError> {
        Ok(Ptr(f.raw(
            &self.tables[Table::Nbr.id() as usize],
            &self.tables[Table::Origin.id() as usize],
            who,
        )?))
    }
}

impl crate::comp_step::CompStepExec for CpuTree {
    type CompStepFields = crate::comp_step::CompStepFields;

    fn comp_aa(f: &Self::CompStepFields) -> bool {
        f.aa()
    }

    fn comp_range(&mut self, f: &mut Self::CompStepFields) -> Result<u32, KernelError> {
        Ok(f.range)
    }

    fn comp_clear_range(&mut self, f: &mut Self::CompStepFields) -> Result<(), KernelError> {
        f.range = 0;
        Ok(())
    }

    fn comp_mask(&mut self, f: &mut Self::CompStepFields) -> Result<Vec<u64>, KernelError> {
        Ok(f.wall_mask.clone())
    }

    fn comp_mask_or(&mut self, f: &mut Self::CompStepFields, bits: &[u64], inactive: &[u64]) -> Result<(), KernelError> {
        let who = "CpuTree::comp_mask_or";
        let n = f.n_slots() as usize;
        if bits.len() > n {
            return Err(KernelError::invalid(format!("{who}: a mask of {} slots, {n} slots", bits.len())));
        }
        if let Some(&x) = inactive.iter().find(|&&x| x >= n as u64 * 64) {
            return Err(KernelError::invalid(format!("{who}: cell {x} outside {n} slots")));
        }
        if f.wall_mask.is_empty() {
            f.wall_mask = vec![0; n];
        }
        for (w, &b) in f.wall_mask.iter_mut().zip(bits) {
            *w |= b;
        }
        for &x in inactive {
            f.comp.flags[x as usize] = crate::comp_wall::FLAG_INACTIVE;
        }
        Ok(())
    }

    fn comp_mask_clear(&mut self, f: &mut Self::CompStepFields, keep: &[u64]) -> Result<(), KernelError> {
        let n = f.n_slots() as usize;
        if keep.len() > n {
            return Err(KernelError::invalid(format!(
                "CpuTree::comp_mask_clear: a mask of {} slots, {n} slots",
                keep.len()
            )));
        }
        let crate::comp_step::CompStepFields { wall_mask, comp, .. } = f;
        crate::comp_wall::mask_clear(wall_mask, &mut comp.flags, keep);
        Ok(())
    }

    fn comp_prepare(
        &mut self,
        f: &mut Self::CompStepFields,
        derived: &crate::tree::Derived,
        interfaces: &[u64],
    ) -> Result<(), KernelError> {
        use lbm_kernels::pool_step_ffi::{LBM_POOL_SLOT_COVERED, LBM_POOL_SLOT_GHOST, LBM_POOL_SLOT_REAL};
        let cap = self.capacity(Pool::Slots)?;
        f.grow(cap);
        let n = f.n_slots();
        f.role.iter_mut().for_each(|r| *r = 0);
        let slots = &self.lists[List::PatchSlots.id() as usize];
        for r in &derived.ranges {
            for (k, v) in [(0usize, LBM_POOL_SLOT_REAL), (1, LBM_POOL_SLOT_GHOST), (2, LBM_POOL_SLOT_COVERED)] {
                for &s in &slots[r[k] as usize..r[k + 1] as usize] {
                    if s < n {
                        f.role[s as usize] = v;
                    }
                }
            }
        }
        // the device of every slot's patch (several devices, 14.14)
        f.owner.iter_mut().for_each(|o| *o = 0);
        let np = derived.n_patches();
        let who = "CpuTree::comp_prepare";
        self.check_span(List::Patches, 0, np, who)?;
        self.check_span(List::PatchSlots, 0, np, who)?;
        let tree = self.view();
        // SAFETY: the node arrays, two lists of np entries, an owner table of n entries.
        check(unsafe {
            lbm_kernels::pool_step_ffi::lbm_pool_cpu_step_owners(
                &tree,
                f.owner.as_mut_ptr(),
                n,
                self.list_at(List::Patches, 0).get(),
                self.list_at(List::PatchSlots, 0).get(),
                0,
                np,
            )
        })?;
        f.acc = interfaces
            .iter()
            .map(|&k| vec![0.0; crate::comp_step::acc_len(k).0])
            .collect();
        f.eacc = interfaces
            .iter()
            .map(|&k| vec![0; crate::comp_step::acc_len(k).1])
            .collect();
        f.count = 0;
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
        let who = "CpuTree::comp_pass";
        self.check_span(List::PatchSlots, begin, n, who)?;
        let mut raw = self.comp_raw(f, who)?;
        let p = Ptr(*prm);
        let mut list = self.list_at(List::PatchSlots, begin);
        let mut n = n;
        // inside a window of load movement the passes take its roles (14.40) and a list
        // without the slots that are away. The patches that left lie next to each other in the
        // patch list (they were taken in Morton order), so ranges of the whole list would
        // leave some threads without work and the others with as much as before: the ranges
        // are those of the patches that stay. The kernel skips a slot that is away, so the
        // bits are the same with either list.
        if let Some(open) = f.windows.open() {
            if open.role.len() as u64 != raw.0.n_slots {
                return Err(KernelError::invalid(format!("{who}: a window without roles for the fields' slots")));
            }
            let w = &open.role;
            raw.0.slot_role = w.as_ptr();
            let kept = open.lists.entry((begin, n)).or_insert_with(|| {
                // SAFETY: the span was checked above: `n` entries from `begin`.
                let all = unsafe { std::slice::from_raw_parts(list.get(), n as usize) };
                all.iter()
                    .copied()
                    .filter(|&s| w[s as usize] != lbm_kernels::pool_step_ffi::LBM_POOL_SLOT_AWAY)
                    .collect()
            });
            list = Ptr(kept.as_ptr());
            n = kept.len() as u64;
        }
        run(n, self.step_split(), |_, b, e| {
            let (r, q) = (raw.get(), p.get());
            // SAFETY: fields of n_slots slots whose neighbour table the tree wrote; the list
            // holds distinct slots, each range writes the cells of its own slots (and the
            // pushed entries only its cells send).
            check(unsafe {
                lbm_kernels::pool_comp_step_ffi::lbm_pool_cpu_comp_pass(&r, pass, arg, parity as i32, list.get(), b, e, &q)
            })
        })?;
        Ok(())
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
        let who = "CpuTree::comp_prolong";
        self.check_span(List::PatchSlots, begin, n, who)?;
        self.check_table(Table::Ghost, table, n, 1, who)?;
        let raw = self.comp_raw(f, who)?;
        let (slots, nodes) = (self.list_at(List::PatchSlots, begin), self.list_at(List::Patches, begin));
        // SAFETY: table <= len, checked above.
        let src = Ptr(unsafe { self.tables[Table::Ghost.id() as usize].as_ptr().add(table as usize) });
        let (prm, prc) = (Ptr(*fine), Ptr(*coarse));
        let parts = run(n, self.step_split(), |_, b, e| {
            let (r, p, pc) = (raw.get(), prm.get(), prc.get());
            let mut fallback = 0u64;
            // SAFETY: lists and table of n entries from their starts; each range writes its
            // own ghosts.
            check(unsafe {
                lbm_kernels::pool_comp_step_ffi::lbm_pool_cpu_comp_prolong(
                    &r,
                    fine_parity as i32,
                    slots.get(),
                    nodes.get(),
                    src.get(),
                    b,
                    e,
                    &p,
                    &pc,
                    &mut fallback,
                )
            })?;
            Ok(fallback)
        })?;
        f.count += parts.iter().sum::<u64>();
        Ok(())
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
        let who = "CpuTree::comp_restrict";
        self.check_span(List::PatchSlots, begin, n, who)?;
        self.check_table(Table::Covered, table, n, CHILDREN, who)?;
        let raw = self.comp_raw(f, who)?;
        let slots = self.list_at(List::PatchSlots, begin);
        // SAFETY: 8 table <= len, checked above.
        let kids = Ptr(unsafe {
            self.tables[Table::Covered.id() as usize]
                .as_ptr()
                .add((table * CHILDREN) as usize)
        });
        // after windows whose buffer restricted octants: the patches with the other children, so
        // that the ranges of the threads are those of the work that stays (load_queue.md Q-D13)
        let (slots, kids, n) = match f.windows.covered_of((table, n)) {
            Some(k) => (Ptr(k.slots.as_ptr()), Ptr(k.kids.as_ptr()), k.slots.len() as u64),
            None => (slots, kids, n),
        };
        if n == 0 {
            return Ok(());
        }
        let (pf, pc) = (Ptr(*fine), Ptr(*coarse));
        run(n, self.step_split(), |_, b, e| {
            let (r, a, c) = (raw.get(), pf.get(), pc.get());
            // SAFETY: as for the prolong; each range writes its own covered patches.
            check(unsafe {
                lbm_kernels::pool_comp_step_ffi::lbm_pool_cpu_comp_restrict(
                    &r,
                    fine_parity as i32,
                    coarse_parity as i32,
                    slots.get(),
                    kids.get(),
                    b,
                    e,
                    &a,
                    &c,
                    n_child,
                )
            })
        })?;
        Ok(())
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
        let who = "CpuTree::comp_reflux";
        self.check_span(List::Reflux, begin, n, who)?;
        let (na, ne) = crate::comp_step::acc_len(n);
        if f.acc.get(pair).map(|a| a.len()) != Some(na) || f.eacc.get(pair).map(|a| a.len()) != Some(ne) {
            return Err(KernelError::invalid(format!(
                "{who}: no accumulators for {n} interface patches of pair {pair}"
            )));
        }
        let raw = self.comp_raw(f, who)?;
        let tree = View(self.view());
        let nodes = self.list_at(List::Reflux, begin);
        let acc = Shared::new(f.acc[pair].as_mut_ptr());
        let eacc = Shared::new(f.eacc[pair].as_mut_ptr());
        let p = Ptr(*prm);
        // inside a window the interfaces a transit buffer counts are left out, from a list of
        // the others, so that the ranges of the threads are those of the work that stays
        let fine = pass == lbm_kernels::pool_step_ffi::LBM_POOL_REFLUX_FINE;
        let (at, n) = match f.windows.of_sums(pass, pair).and_then(|w| if fine { w.fine.as_ref() } else { w.coarse.as_ref() }) {
            Some(kept) => {
                if kept.last().is_some_and(|&i| i >= n) {
                    return Err(KernelError::invalid(format!("{who}: the interfaces of the window are not those of {n} patches")));
                }
                (Ptr(kept.as_ptr()), kept.len() as u64)
            }
            _ => (Ptr(std::ptr::null()), n),
        };
        run(n, self.step_split(), |_, b, e| {
            let (r, q) = (raw.get(), p.get());
            // SAFETY: the node arrays, a list of n interface nodes and accumulators for them;
            // each range writes its own accumulators or its own coarse patches (the entries of
            // `at` are distinct).
            check(unsafe {
                lbm_kernels::pool_comp_step_ffi::lbm_pool_cpu_comp_reflux(
                    tree.raw(),
                    &r,
                    pass,
                    arg,
                    coarse_parity as i32,
                    fine_parity as i32,
                    nodes.get(),
                    at.get(),
                    b,
                    e,
                    acc.get(),
                    eacc.get(),
                    &q,
                    n_child,
                )
            })
        })?;
        Ok(())
    }

    fn comp_sync(&mut self, f: &mut Self::CompStepFields) -> Result<u64, KernelError> {
        Ok(std::mem::take(&mut f.count))
    }

    fn comp_fit(&mut self, f: &mut Self::CompStepFields) -> Result<(), KernelError> {
        let cap = self.capacity(Pool::Slots)?;
        f.grow(cap);
        if let Some(node) = self.numa_node {
            // the run said at its start whether the system lets the pages be placed (14.53)
            let _ = f.prefer_node(node);
        }
        Ok(())
    }

    fn numa_node(&self) -> Option<u32> {
        self.numa_node
    }

    // ==================== load movement: begin (amr_pool.md 14.40)
    fn comp_window_roles(&mut self, f: &mut Self::CompStepFields, roles: Option<&crate::transit::WindowRoles>) -> Result<(), KernelError> {
        let who = "CpuTree::comp_window_roles";
        let Some(roles) = roles else {
            f.windows = crate::comp_step::Windows::none();
            return Ok(());
        };
        let acc = &f.acc;
        let n_of = |pair: usize| acc.get(pair).map_or(0, |a| crate::comp_step::acc_patches(a.len()));
        let (fine, coarse) = roles.ifaces_kept(n_of, who)?;
        let (b, n, table) = roles.covered;
        self.check_span(List::PatchSlots, b, n, who)?;
        self.check_table(Table::Covered, table, n, CHILDREN, who)?;
        let span = |b: u64, n: u64| b as usize..(b + n) as usize;
        let slots = &self.lists[List::PatchSlots.id() as usize][span(b, n)];
        let kids = &self.tables[Table::Covered.id() as usize][span(table * CHILDREN, n * CHILDREN)];
        let covered = roles.covered_kept(slots, kids, who)?.map(|(slots, kids)| crate::comp_step::CoveredKept {
            table: (table, n),
            slots,
            kids,
        });
        let (b, n, table) = roles.ghost;
        self.check_span(List::PatchSlots, b, n, who)?;
        self.check_span(List::Patches, b, n, who)?;
        self.check_table(Table::Ghost, table, n, 1, who)?;
        let fill = roles.ghost_fill(
            &self.lists[List::PatchSlots.id() as usize][span(b, n)],
            &self.lists[List::Patches.id() as usize][span(b, n)],
            &self.tables[Table::Ghost.id() as usize][span(table, n)],
            who,
        )?;
        let w = roles.slot_roles(&f.role, who)?.map(|role| crate::comp_step::HostWindow {
            fill,
            role,
            lists: Default::default(),
            fine,
            coarse,
            covered,
        });
        f.windows.set(roles.level, w);
        Ok(())
    }

    const COVERS: bool = true;

    fn comp_prolong_part(
        &mut self,
        f: &mut Self::CompStepFields,
        level: usize,
        with: &crate::comp_step::FillWith,
        done: Option<&mut (dyn FnMut(usize) + Send)>,
    ) -> Result<bool, KernelError> {
        let who = "CpuTree::comp_prolong_part";
        let raw = self.comp_raw(f, who)?;
        let Some(g) = f.windows.of(level).and_then(|w| w.fill.as_ref()) else {
            return Ok(false);
        };
        let (slots, nodes, src) = (Ptr(g.slots.as_ptr()), Ptr(g.nodes.as_ptr()), Ptr(g.src.as_ptr()));
        let (prm, prc, parity) = (Ptr(with.fine), Ptr(with.coarse), with.parity);
        let fill = |b: u64, e: u64| -> Result<u64, KernelError> {
            let (r, p, pc) = (raw.get(), prm.get(), prc.get());
            let mut fallback = 0u64;
            // SAFETY: as in comp_prolong: b .. e lies in the three lists, each ghost is there
            // once, and no two calls have an entry in common, so each writes its own.
            check(unsafe {
                lbm_kernels::pool_comp_step_ffi::lbm_pool_cpu_comp_prolong(
                    &r,
                    parity as i32,
                    slots.get(),
                    nodes.get(),
                    src.get(),
                    b,
                    e,
                    &p,
                    &pc,
                    &mut fallback,
                )
            })?;
            Ok(fallback)
        };
        let home = g.ends[0];
        let Some(done) = done else {
            if home > 0 {
                f.count += run(home, self.step_split(), |_, b, e| fill(b, e))?.iter().sum::<u64>();
            }
            return Ok(true);
        };
        // one pass of threads for the ghosts of all chunks: each takes the next few in the order
        // of the list, and the one that fills the last ghost of a chunk says so
        use std::sync::atomic::{AtomicU64, Ordering};
        const TAKE: u64 = 16;
        let all = *g.ends.last().unwrap_or(&home);
        let left: Vec<AtomicU64> = g.ends.windows(2).map(|w| AtomicU64::new(w[1] - w[0])).collect();
        let next = AtomicU64::new(home);
        // the first chunk not said yet, and `done`
        let said = std::sync::Mutex::new((0usize, done));
        let say = || {
            let mut s = said.lock().unwrap_or_else(|e| e.into_inner());
            while left.get(s.0).is_some_and(|n| n.load(Ordering::Acquire) == 0) {
                let k = s.0;
                (s.1)(k);
                s.0 += 1;
            }
        };
        say();
        if all > home {
            let threads = self.step_split().parts(all - home);
            let parts = run(threads as u64, Split { threads, grain: 1 }, |_, _, _| {
                let mut fallback = 0u64;
                loop {
                    let b = next.fetch_add(TAKE, Ordering::Relaxed);
                    if b >= all {
                        return Ok(fallback);
                    }
                    let e = (b + TAKE).min(all);
                    fallback += fill(b, e)?;
                    let mut at = b;
                    let mut k = g.ends.partition_point(|&end| end <= b) - 1;
                    while at < e {
                        let to = e.min(g.ends[k + 1]);
                        if to > at && left[k].fetch_sub(to - at, Ordering::AcqRel) == to - at {
                            say();
                        }
                        (at, k) = (to, k + 1);
                    }
                }
            })?;
            f.count += parts.iter().sum::<u64>();
        }
        Ok(true)
    }

    fn comp_cover_access(
        &mut self,
        f: &mut Self::CompStepFields,
        parity: u8,
        prm: &lbm_kernels::comp::CompParams,
    ) -> Result<Option<crate::transit::CoverAccess>, KernelError> {
        let raw = self.comp_raw(f, "CpuTree::comp_cover_access")?;
        Ok(Some(crate::transit::CoverAccess::new(raw.get(), parity, *prm)))
    }

    fn comp_iface_access(&mut self, f: &mut Self::CompStepFields, pair: usize) -> Result<crate::transit::RowsAccess, KernelError> {
        let (Some(acc), Some(eacc)) = (f.acc.get_mut(pair), f.eacc.get_mut(pair)) else {
            return Err(KernelError::invalid(format!("CpuTree::comp_iface_access: no accumulators for pair {pair}")));
        };
        let n = crate::comp_step::acc_patches(acc.len());
        let row = |base: *mut std::ffi::c_void, k: usize| crate::multi::HostRows {
            base,
            row_bytes: crate::transit::ACC_BYTES[k] as u64,
            n_rows: 2 * n,
        };
        Ok(crate::transit::RowsAccess::host(&[
            row(acc.as_mut_ptr() as *mut _, 0),
            row(eacc.as_mut_ptr() as *mut _, 1),
        ]))
    }

    fn comp_window(&mut self, f: &mut Self::CompStepFields, at: crate::comp_step::WindowAt) -> Result<(), KernelError> {
        f.windows.at(at, "CpuTree::comp_window")
    }

    fn comp_rows_access(
        &mut self,
        f: &mut Self::CompStepFields,
        rows: &[crate::comp_step::CompRows],
    ) -> Result<crate::transit::RowsAccess, KernelError> {
        Ok(crate::transit::RowsAccess::host(&f.host_rows(rows, "CpuTree::comp_rows_access")?))
    }

    fn comp_free_slots(&mut self, f: &mut Self::CompStepFields) -> Result<Vec<u64>, KernelError> {
        let live = self.live(Pool::Slots)?;
        Ok((0..f.n_slots()).filter(|&s| live.get(s as usize).is_none_or(|&b| b == 0)).collect())
    }

    fn comp_range_or(&mut self, f: &mut Self::CompStepFields, bits: u32) -> Result<(), KernelError> {
        f.range |= bits;
        Ok(())
    }
    // ==================== load movement: end

    fn comp_move_fields(f: &mut Self::CompStepFields) -> &mut crate::comp_move::CompSlotFields {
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
        let who = "CpuTree::comp_move";
        self.check_span(List::Moves, 0, n, who)?;
        let raw = self.comp_raw(f, who)?;
        let old = &self.tables[Table::NbrOld.id() as usize];
        if (old.len() as u64) < raw.get().n_slots * NBR as u64 {
            return Err(KernelError::invalid(format!(
                "{who}: {} slots of fields, saved rows for {}",
                raw.get().n_slots,
                old.len() / NBR
            )));
        }
        let nbr_old = Ptr(old.as_ptr());
        let tree = View(self.view());
        let list = ConstPtr(self.lists[List::Moves.id() as usize].as_ptr());
        let (po, pc, pf) = (Ptr(*own), Ptr(*coarse), Ptr(*finer));
        let parts = run(n, self.step_split(), |_, b, e| {
            let (r, o, co, fi) = (raw.get(), po.get(), pc.get(), pf.get());
            let mut fallback = 0u64;
            // SAFETY: the node arrays, a list of n moved nodes, fields of n_slots slots and
            // saved rows for them; each range writes F0 and M of its own patches and reads
            // slots of the tree before the change, which no move of this level writes.
            check(unsafe {
                lbm_kernels::pool_comp_step_ffi::lbm_pool_cpu_comp_move(
                    tree.raw(),
                    &r,
                    nbr_old.get(),
                    list.get(),
                    b,
                    e,
                    &o,
                    &co,
                    &fi,
                    n_child,
                    &mut fallback,
                )
            })?;
            Ok(fallback)
        })?;
        f.count += parts.iter().sum::<u64>();
        Ok(())
    }

    fn comp_conserve(
        &mut self,
        f: &mut Self::CompStepFields,
        n: u64,
        fine: &lbm_kernels::comp::CompParams,
        coarse: &lbm_kernels::comp::CompParams,
    ) -> Result<(), KernelError> {
        let who = "CpuTree::comp_conserve";
        self.check_span(List::Moves, 0, n, who)?;
        let raw = self.comp_raw(f, who)?;
        let tree = View(self.view());
        let list = ConstPtr(self.lists[List::Moves.id() as usize].as_ptr());
        let (pf, pc) = (Ptr(*fine), Ptr(*coarse));
        run(n, self.step_split(), |_, b, e| {
            let (r, a, c) = (raw.get(), pf.get(), pc.get());
            // SAFETY: the node arrays and a list of n moved nodes; each range writes the F of
            // its own new children and reads their parents, which no move writes.
            check(unsafe {
                lbm_kernels::pool_comp_step_ffi::lbm_pool_cpu_comp_conserve(tree.raw(), &r, list.get(), b, e, &a, &c)
            })
        })?;
        Ok(())
    }

    fn comp_gather(
        &mut self,
        f: &mut Self::CompStepFields,
        rows: &[crate::comp_step::CompRows],
        slots: &[u64],
    ) -> Result<Vec<u8>, KernelError> {
        let b = f.host_rows(rows, "CpuTree::comp_gather")?;
        crate::multi::host_gather(&b, slots, self.step_split())
    }

    fn comp_scatter(
        &mut self,
        f: &mut Self::CompStepFields,
        rows: &[crate::comp_step::CompRows],
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError> {
        let b = f.host_rows(rows, "CpuTree::comp_scatter")?;
        crate::multi::host_scatter(&b, slots, packed, self.step_split())
    }

    fn comp_merge(
        &mut self,
        f: &mut Self::CompStepFields,
        parity: u8,
        sender: u32,
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError> {
        let who = "CpuTree::comp_merge";
        let row = crate::comp_step::CompRows::F(parity).bytes();
        if packed.len() != slots.len() * row {
            return Err(KernelError::invalid(format!(
                "{who}: {} packed bytes for {} rows",
                packed.len(),
                slots.len()
            )));
        }
        // the merge's flags: every cell fluid (comp_step::merge_view, 14.29). One buffer of
        // zeros for the slots of the fields, kept between the merges: a new one at every
        // message is a pass over the cells of the whole pool
        let cells = f.n_slots() as usize * crate::comp_step::CELLS;
        if self.all_fluid.len() != cells {
            self.all_fluid = vec![0u8; cells];
        }
        let view = Ptr(f.merge_view(
            &self.tables[Table::Nbr.id() as usize],
            &self.tables[Table::Origin.id() as usize],
            parity,
            &self.all_fluid,
            who,
        )?);
        if slots.is_empty() {
            return Ok(());
        }
        let words = packed_words(packed);
        let owner = Ptr(f.owner.as_ptr());
        let list = Ptr(slots.as_ptr());
        let rows = Ptr(words.as_ptr() as *const std::ffi::c_void);
        run(slots.len() as u64, self.step_split(), |_, b, e| {
            let v = view.get();
            // SAFETY: fields of n_slots slots with the tree's neighbour table, an owner table of
            // n_slots entries, a list of distinct slots and its packed rows; each range
            // writes the slots of its own entries.
            check(unsafe {
                lbm_kernels::pool_step_ffi::lbm_pool_cpu_step_merge(&v, owner.get(), parity as i32, sender, list.get(), b, e, rows.get())
            })
        })?;
        Ok(())
    }
}

// ==================== compressible wall stages (comp_wall.rs)

impl crate::comp_wall::CompWallExec for CpuTree {
    type CompWall = lbm_kernels::pool_wall::PoolCpuCompWall;

    unsafe fn comp_wall_new(
        &mut self,
        table: &crate::comp_wall::LbmWallTable,
        comp: &crate::comp_wall::LbmWallCompTable,
        aa: bool,
    ) -> Result<Self::CompWall, KernelError> {
        // SAFETY: the caller vouches for the tables.
        unsafe { lbm_kernels::pool_wall::PoolCpuCompWall::new(table, comp, aa) }
    }

    fn comp_wall_stage(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        stage: i32,
        prm: &crate::comp_wall::LbmWallCompParams,
    ) -> Result<(), KernelError> {
        let raw = self.comp_raw(f, "CpuTree::comp_wall_stage")?.get();
        // the loops of the stage over the threads, as the passes of the step
        let split = self.wall_split();
        // SAFETY: host fields of n_slots slots with the tree's neighbour table, held mutably.
        unsafe { w.stage_split(&raw, parity, stage, prm, |n, range| run(n, split, |_, b, e| range(b, e)).map(|_| ())) }
    }

    fn comp_wall_set(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32, data: &[f64]) -> Result<(), KernelError> {
        let raw = self.comp_raw(f, "CpuTree::comp_wall_set")?.get();
        // SAFETY: as comp_wall_stage.
        unsafe { w.set(&raw, parity, buf, data) }
    }

    fn comp_wall_set_i64(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32, data: &[i64]) -> Result<(), KernelError> {
        let raw = self.comp_raw(f, "CpuTree::comp_wall_set_i64")?.get();
        // SAFETY: as comp_wall_stage.
        unsafe { w.set_i64(&raw, parity, buf, data) }
    }

    fn comp_wall_get(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32) -> Result<Vec<f64>, KernelError> {
        let raw = self.comp_raw(f, "CpuTree::comp_wall_get")?.get();
        // SAFETY: as comp_wall_stage.
        unsafe { w.get(&raw, parity, buf) }
    }

    fn comp_wall_get_i64(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32) -> Result<Vec<i64>, KernelError> {
        let raw = self.comp_raw(f, "CpuTree::comp_wall_get_i64")?.get();
        // SAFETY: as comp_wall_stage.
        unsafe { w.get_i64(&raw, parity, buf) }
    }

    // ==================== wall columns: begin (docs/spec/wall_column.md)
    fn comp_wall_set_columns(&mut self, w: &mut Self::CompWall, table: &crate::comp_wall::ColumnTable, refs: &[i64]) -> Result<(), KernelError> {
        w.set_columns(table, refs)
    }

    fn comp_wall_read_columns(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        prm: &crate::comp_wall::LbmWallCompParams,
    ) -> Result<(), KernelError> {
        let raw = self.comp_raw(f, "CpuTree::comp_wall_read_columns")?.get();
        let split = self.wall_split();
        // SAFETY: as comp_wall_stage.
        unsafe { w.read_columns(&raw, parity, prm, |n, range| run(n, split, |_, b, e| range(b, e)).map(|_| ())) }
    }

    fn comp_wall_step_columns(&mut self, w: &mut Self::CompWall, _f: &mut Self::CompStepFields, _parity: u8, first: bool) -> Result<(), KernelError> {
        let split = self.wall_split();
        w.step_columns(first, |n, range| run(n, split, |_, b, e| range(b, e)).map(|_| ()))
    }

    fn comp_wall_write_columns(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        prm: &crate::comp_wall::LbmWallCompParams,
        cells: [u64; 2],
    ) -> Result<(), KernelError> {
        let raw = self.comp_raw(f, "CpuTree::comp_wall_write_columns")?.get();
        let split = self.wall_split();
        // SAFETY: as comp_wall_stage.
        unsafe { w.write_columns(&raw, parity, prm, cells, |n, range| run(n, split, |_, b, e| range(b, e)).map(|_| ())) }
    }

    fn comp_wall_get_columns(
        &mut self,
        w: &mut Self::CompWall,
        _f: &mut Self::CompStepFields,
        _parity: u8,
        sites: &[u32],
        cells: &[u32],
    ) -> Result<(Vec<f64>, Vec<f64>), KernelError> {
        w.get_columns(sites, cells)
    }

    fn comp_wall_put_columns(
        &mut self,
        w: &mut Self::CompWall,
        _f: &mut Self::CompStepFields,
        _parity: u8,
        sites: &[u32],
        rows: &[f64],
        cells: &[u32],
        values: &[f64],
    ) -> Result<(), KernelError> {
        w.put_columns(sites, rows, cells, values)
    }
    // ==================== wall columns: end
}

// ==================== compressible walls on devices: begin (comp_wall.rs)

impl crate::comp_wall::CompWallPartExec for CpuTree {
    fn comp_wall_set_tiers(&mut self, w: &mut Self::CompWall, t: crate::comp_wall::WallTiers) -> Result<(), KernelError> {
        w.set_tiers(t)
    }

    fn comp_wall_get_rows(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32, rows: &[i64]) -> Result<Vec<u64>, KernelError> {
        let raw = self.comp_raw(f, "CpuTree::comp_wall_get_rows")?.get();
        // SAFETY: host fields of n_slots slots with the tree's neighbour table, held mutably.
        unsafe { w.get_rows(&raw, parity, buf, rows) }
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
        let raw = self.comp_raw(f, "CpuTree::comp_wall_set_rows")?.get();
        // SAFETY: as comp_wall_get_rows.
        unsafe { w.set_rows(&raw, parity, buf, rows, data) }
    }
}

// ==================== compressible walls on devices: end

// ==================== compressible open boundaries (comp_open.rs)

impl crate::comp_open::CompOpenExec for CpuTree {
    type CompOpen = lbm_kernels::pool_open::PoolCpuOpen;

    fn comp_open_new(
        &mut self,
        _f: &mut Self::CompStepFields,
        t: lbm_kernels::pool_open::PoolOpenTables,
    ) -> Result<Self::CompOpen, KernelError> {
        Ok(lbm_kernels::pool_open::PoolCpuOpen::new(t))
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
        let raw = self.comp_raw(f, "CpuTree::comp_open_stages")?.get();
        let threads = self.split.threads;
        // SAFETY: host fields of n_slots slots with the tree's neighbour table, held mutably.
        unsafe { o.stages(&raw, parity, params, op, threads, stages) }
    }

    fn comp_open_snapshot(
        &mut self,
        o: &mut Self::CompOpen,
        _f: &mut Self::CompStepFields,
    ) -> Result<crate::comp_open::OpenSnapshot, KernelError> {
        Ok(o.snapshot())
    }

    fn comp_open_restore(
        &mut self,
        o: &mut Self::CompOpen,
        _f: &mut Self::CompStepFields,
        s: &crate::comp_open::OpenSnapshot,
    ) -> Result<(), KernelError> {
        o.restore(s)
    }
}

// ------------------------------------------------------------------ the indicator (14.25)

impl crate::comp_indicate::CompIndicateExec for CpuTree {
    fn comp_indicate(
        &mut self,
        f: &mut crate::comp_step::CompStepFields,
        derived: &crate::tree::Derived,
        params: &crate::indicator::IndicatorParams,
    ) -> Result<Vec<crate::indicator::PatchIndicator>, KernelError> {
        use crate::comp_step::M_ROWS;
        use crate::tree::{List, Pool, Table, TreeExec};
        let who = "CpuTree::comp_indicate";
        let n = derived.n_patches();
        let used = self.hwm(Pool::Slots)? as usize;
        if used > f.n_slots() as usize {
            return Err(KernelError::invalid(format!("{who}: {used} slots in use, fields of {}", f.n_slots())));
        }
        let nbr = self.get_table(Table::Nbr, 0, (used * 27) as u64)?;
        let slots = self.get_list(List::PatchSlots, 0, n)?;
        let level = crate::indicator::LevelFields {
            m: &f.comp.m[..used * M_ROWS * 64],
            flags: &f.comp.flags[..used * 64],
            nbr: &nbr,
            n_macro: M_ROWS,
        };
        // a patch this device does not hold (several devices) asks for nothing, as the GPU's
        // pass makes of the slot -1 (amr_pool.md 14.39, C-D53)
        if slots.iter().all(|&s| s != u64::MAX) {
            return crate::indicator::cpu_indicator(&level, params, Some(&slots), 0, self.split);
        }
        let held: Vec<usize> = (0..slots.len()).filter(|&k| slots[k] != u64::MAX).collect();
        let list: Vec<u64> = held.iter().map(|&k| slots[k]).collect();
        let values = crate::indicator::cpu_indicator(&level, params, Some(&list), 0, self.split)?;
        let mut out = vec![crate::plan::no_request(); slots.len()];
        for (&k, v) in held.iter().zip(values) {
            out[k] = v;
        }
        Ok(out)
    }
}
