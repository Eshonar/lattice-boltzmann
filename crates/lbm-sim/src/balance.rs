//! Load balancing between the two devices of a shared level (`docs/DESIGN.md` section
//! 7.3): where the cut should be so that the GPU and the CPU finish a step together.
//!
//! The [`Balancer`] of a level sees the counters of every step and decides at the end of
//! a cycle. A cycle is a stretch of steps without device timers, then a few timed steps:
//!
//! * The device timers make every step end with a wait for the GPU, which costs up to 9 %
//!   of the throughput (`docs/reports/kernel_bench.md` section 8.5), so only
//!   [`BalanceTuning::timed_steps`] steps per cycle are timed. The GPU's time is the
//!   median of its compute time in those steps. That timer counts only the time its
//!   kernels and copies ran. When the CPU stood waiting for the GPU in more than
//!   `devices.balance.tolerance` of the steps without timers, the GPU set the length of
//!   the step, and the GPU's time is taken to be at least the step's wall-clock time.
//!   This matters when another process uses the GPU: the GPU then switches between the
//!   two, and its timer shows much less than the step (11.6 ms against 19.3 ms,
//!   `docs/reports/coupled.md` section 2.5).
//! * The CPU's time is what the host thread needs for a step when it does not have to
//!   wait for the GPU: its own patches and queueing the GPU's work, which is the
//!   wall-clock time of a step without timers less the time it stood waiting for data of
//!   the GPU. It is measured in every such step and is the mean over the cycle. A step
//!   takes as long as the longer of the two times.
//! * Both enter the decision as time per patch, smoothed over the cycles
//!   ([`BalanceTuning::smoothing`]). The decision compares the GPU's time with the CPU's
//!   divided by [`BalanceTuning::cpu_ratio`]. The ratio is a little below one because the
//!   two sides are not alike: a CPU that is too slow lengthens the step by all of its
//!   excess, a GPU that holds a few patches too many by very little. Inside the
//!   tolerance (`devices.balance.tolerance`, the dead band) nothing moves, and the cycles
//!   grow longer.
//! * Outside it `lbm_mesh::Partition::rebalance_level` says where the cut would make the
//!   two times equal. A part of the way is taken ([`BalanceTuning::relaxation`]), at most
//!   `devices.balance.max_patches` patches at once, and only when the time it saves until
//!   the next few decisions is more than the move costs.
//! * An imbalance has to be seen in several cycles in a row before patches move, in the
//!   smoothed times and in those of each cycle alone: two cycles when the CPU is the slow
//!   side ([`BalanceTuning::confirm_cpu_slower`]), at once when it is slow by more than
//!   [`BalanceTuning::urgent`], and four when the GPU is
//!   ([`BalanceTuning::confirm_gpu_slower`]). A slow CPU costs all of its excess in every
//!   step, a GPU with too many patches a few percent, so patches go to the GPU quickly
//!   and come back slowly. A job that loads a device for a moment is not followed, one
//!   that stays is, and one that comes and goes leaves the cut on the GPU's side.
//! * Between decisions the wall-clock time of a step and the time the CPU waited for the
//!   GPU are measured without timers. When they leave what they were after the last
//!   decision, the next cycle starts at once and at its shortest: this is how a change of
//!   the load from outside is noticed while the cycles are long.

use lbm_io::Config;
use lbm_kernels::{DeviceCounters, StepCounters};
use lbm_mesh::{Partition, RebalanceOptions};

use crate::device::{DEVICE_CPU, DEVICE_GPU};
use crate::split::Recut;

/// `[devices.balance]` of the configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalanceSettings {
    pub enabled: bool,
    /// Steps of a cycle while the split is being adjusted.
    pub window: u32,
    /// The dead band: `(slower - faster) / mean` of the two times that is left alone.
    pub tolerance: f64,
    /// Most patches moved by one decision: the step size.
    pub max_patches: u64,
}

impl BalanceSettings {
    pub fn from_config(config: &Config) -> BalanceSettings {
        let balance = &config.devices.balance;
        BalanceSettings {
            enabled: balance.enabled,
            window: balance.window.max(1),
            tolerance: balance.tolerance,
            max_patches: balance.max_patches.max(1),
        }
    }
}

/// The constants of the controller that the configuration does not carry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalanceTuning {
    /// Steps at the end of a cycle that read the device timers.
    pub timed_steps: u32,
    /// The time of the CPU's side of a step over the compute time of the GPU at which
    /// the split is right.
    pub cpu_ratio: f64,
    /// Fraction of the computed change of the cut that is applied.
    pub relaxation: f64,
    /// Weight of the newest cycle in the smoothed time per patch of a device.
    pub smoothing: f64,
    /// Cycles in a row that have to show the CPU as the slow side before patches go to
    /// the GPU, and the GPU as the slow side before patches come back.
    pub confirm_cpu_slower: u32,
    pub confirm_gpu_slower: u32,
    /// With the CPU slower by more than this, patches go to the GPU without a second
    /// look.
    pub urgent: f64,
    /// Longest cycle in windows, reached by doubling while the split stays.
    pub max_backoff: u32,
    /// A change of the step time, as a fraction, or of the share of a step the CPU waits,
    /// as a difference, that restarts the cycles at their shortest.
    pub trigger: f64,
    /// Steps over which a move has to pay for itself, in windows.
    pub horizon: f64,
}

impl Default for BalanceTuning {
    fn default() -> Self {
        BalanceTuning {
            timed_steps: 3,
            cpu_ratio: 0.92,
            relaxation: 0.8,
            smoothing: 0.5,
            confirm_cpu_slower: 2,
            confirm_gpu_slower: 4,
            urgent: 0.4,
            max_backoff: 8,
            trigger: 0.10,
            horizon: 16.0,
        }
    }
}

/// What a decision did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BalanceAction {
    /// The two times are within the tolerance.
    Hold,
    /// Outside the tolerance, but not yet in as many cycles in a row as it takes: looked
    /// at again after one window.
    Confirm,
    /// The cut moves by this many patches; positive gives CPU patches to the GPU.
    Move(i64),
    /// A move would cost more than it saves over the horizon.
    TooCostly,
    /// The cut is where the limits of the split allow.
    AtLimit,
    /// The step time or the waiting share changed: the timers are read at once.
    Triggered,
}

impl BalanceAction {
    pub fn name(&self) -> &'static str {
        match self {
            BalanceAction::Hold => "hold",
            BalanceAction::Confirm => "confirm",
            BalanceAction::Move(_) => "move",
            BalanceAction::TooCostly => "too_costly",
            BalanceAction::AtLimit => "at_limit",
            BalanceAction::Triggered => "triggered",
        }
    }
}

/// One line of the trace of the controller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalanceEvent {
    /// Completed steps when the decision was taken.
    pub step: u64,
    /// Patches of the GPU before the action, and patches of the level.
    pub split: usize,
    pub n_patches: usize,
    /// Mean wall-clock seconds of the steps of the cycle that ran without timers.
    pub wall: f64,
    /// Mean seconds per such step the CPU waited for data of the GPU.
    pub cpu_wait_untimed: f64,
    /// Mean seconds per such step the host thread was busy: `wall - cpu_wait_untimed`.
    /// This is the CPU's time in the decision.
    pub cpu_chain: f64,
    /// Medians over the timed steps: compute, transfer and wait of each device. The
    /// compute time of the CPU is the mean over all steps of the cycle.
    pub gpu: DeviceCounters,
    pub cpu: DeviceCounters,
    /// `(slower - faster) / mean` of the GPU's compute time and the CPU's time divided
    /// by the target ratio, both as smoothed over the cycles.
    pub imbalance: f64,
    pub action: BalanceAction,
    /// Seconds the move took (0 without one).
    pub move_seconds: f64,
}

/// The header of the trace as a CSV file, and one line of it.
pub const TRACE_HEADER: &str = "step,gpu_patches,patches,gpu_share,wall_ms,cpu_wait_untimed_ms,cpu_chain_ms,gpu_compute_ms,gpu_transfer_ms,gpu_wait_ms,cpu_compute_ms,cpu_transfer_ms,cpu_wait_ms,cpu_over_gpu,imbalance,action,moved,move_ms";

impl BalanceEvent {
    pub fn csv(&self) -> String {
        let ms = |s: f64| format!("{:.4}", s * 1e3);
        let moved = match self.action {
            BalanceAction::Move(k) => k,
            _ => 0,
        };
        format!(
            "{},{},{},{:.5},{},{},{},{},{},{},{},{},{},{:.4},{:.4},{},{},{}",
            self.step,
            self.split,
            self.n_patches,
            self.split as f64 / self.n_patches.max(1) as f64,
            ms(self.wall),
            ms(self.cpu_wait_untimed),
            ms(self.cpu_chain),
            ms(self.gpu.compute),
            ms(self.gpu.transfer),
            ms(self.gpu.wait),
            ms(self.cpu.compute),
            ms(self.cpu.transfer),
            ms(self.cpu.wait),
            if self.gpu.compute > 0.0 {
                self.cpu_chain / self.gpu.compute
            } else {
                0.0
            },
            self.imbalance,
            self.action.name(),
            moved,
            ms(self.move_seconds)
        )
    }
}

/// Sums of the host-side times over steps without device timers.
#[derive(Clone, Copy, Debug, Default)]
struct Untimed {
    steps: u32,
    wall: f64,
    cpu_wait: f64,
    cpu_compute: f64,
}

impl Untimed {
    fn add(&mut self, c: &StepCounters) {
        self.steps += 1;
        self.wall += c.wall;
        self.cpu_wait += c.cpu.wait;
        self.cpu_compute += c.cpu.compute;
    }

    /// `(wall, cpu_wait)` per step.
    fn mean(&self) -> Option<(f64, f64)> {
        (self.steps > 0).then(|| {
            let n = f64::from(self.steps);
            (self.wall / n, self.cpu_wait / n)
        })
    }
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

/// The medians of the three timers of a device over `steps`.
fn median_counters(
    steps: &[StepCounters],
    device: fn(&StepCounters) -> &DeviceCounters,
) -> DeviceCounters {
    let pick = |f: fn(&DeviceCounters) -> f64| {
        let mut values: Vec<f64> = steps.iter().map(|s| f(device(s))).collect();
        median(&mut values)
    };
    DeviceCounters {
        compute: pick(|d| d.compute),
        transfer: pick(|d| d.transfer),
        wait: pick(|d| d.wait),
        bytes_sent: steps.last().map_or(0, |s| device(s).bytes_sent),
    }
}

/// The controller of one shared level.
pub struct Balancer {
    settings: BalanceSettings,
    tuning: BalanceTuning,
    level: usize,
    /// Position in the cycle: steps done of the untimed stretch, then of the timed one.
    untimed_done: u32,
    timed: Vec<StepCounters>,
    /// Length of the untimed stretch in windows.
    backoff: u32,
    cycle: Untimed,
    /// The window in progress, for the trigger.
    window: Untimed,
    /// `(wall, waiting share)` of the first whole window after the last decision.
    reference: Option<(f64, f64)>,
    /// Seconds per patch of the GPU and of the CPU, smoothed over the cycles.
    per_patch: [Option<f64>; 2],
    /// An imbalance that waits for another look: whether the CPU is the slow side, and
    /// in how many cycles in a row it has been seen.
    pending: Option<(bool, u32)>,
    /// What a move costs, from the moves so far: seconds whatever the number of patches
    /// (tables, lists and links are made anew) and seconds per patch carried.
    cost_fixed: Option<f64>,
    cost_per_patch: Option<f64>,
    events: Vec<BalanceEvent>,
}

impl Balancer {
    pub fn new(level: usize, settings: BalanceSettings, tuning: BalanceTuning) -> Balancer {
        Balancer {
            settings,
            tuning,
            level,
            untimed_done: 0,
            timed: Vec::new(),
            backoff: 1,
            cycle: Untimed::default(),
            window: Untimed::default(),
            reference: None,
            per_patch: [None; 2],
            pending: None,
            cost_fixed: None,
            cost_per_patch: None,
            events: Vec::new(),
        }
    }

    pub fn settings(&self) -> &BalanceSettings {
        &self.settings
    }

    pub fn tuning(&self) -> &BalanceTuning {
        &self.tuning
    }

    /// Takes new settings; the cycle in progress goes on.
    pub fn set_settings(&mut self, settings: BalanceSettings) {
        self.settings = settings;
    }

    pub fn set_tuning(&mut self, tuning: BalanceTuning) {
        self.tuning = tuning;
    }

    fn untimed_steps(&self) -> u32 {
        self.settings.window.saturating_mul(self.backoff)
    }

    /// True when the coming step has to read the device timers.
    pub fn wants_timing(&self) -> bool {
        self.settings.enabled && self.untimed_done >= self.untimed_steps()
    }

    /// The decisions taken since the last call, oldest first.
    pub fn take_events(&mut self) -> Vec<BalanceEvent> {
        std::mem::take(&mut self.events)
    }

    fn restart_cycle(&mut self) {
        self.untimed_done = 0;
        self.timed.clear();
        self.cycle = Untimed::default();
        self.window = Untimed::default();
    }

    /// Takes the counters of the step that just ended, which was `timed` or not, and the
    /// number of completed steps. Returns by how many patches the cut is to move now.
    pub fn observe(
        &mut self,
        step: u64,
        counters: &StepCounters,
        timed: bool,
        partition: &Partition,
    ) -> Option<i64> {
        if !self.settings.enabled {
            return None;
        }
        if !timed {
            self.untimed_done += 1;
            self.cycle.add(counters);
            self.window.add(counters);
            if self.window.steps >= self.settings.window {
                self.end_of_window(step, partition);
            }
            return None;
        }
        self.timed.push(*counters);
        if (self.timed.len() as u32) < self.tuning.timed_steps.max(1) {
            return None;
        }
        self.decide(step, partition)
    }

    /// Compares a window without timers with the reference and shortens the cycle when
    /// the step time or the share of it the CPU waits has changed.
    fn end_of_window(&mut self, step: u64, partition: &Partition) {
        let Some((wall, wait)) = self.window.mean() else {
            return;
        };
        self.window = Untimed::default();
        let share = wait / wall.max(f64::MIN_POSITIVE);
        let Some((ref_wall, ref_share)) = self.reference else {
            self.reference = Some((wall, share));
            return;
        };
        let changed = (wall - ref_wall).abs() > self.tuning.trigger * ref_wall
            || (share - ref_share).abs() > self.tuning.trigger;
        // at the shortest cycle the timers are read after this window anyway
        if changed && self.backoff > 1 {
            self.backoff = 1;
            self.untimed_done = self.untimed_steps();
            self.events.push(BalanceEvent {
                step,
                split: partition.split_point(self.level) as usize,
                n_patches: partition.curve(self.level).len(),
                wall,
                cpu_wait_untimed: wait,
                cpu_chain: wall - wait,
                gpu: DeviceCounters::default(),
                cpu: DeviceCounters::default(),
                imbalance: 0.0,
                action: BalanceAction::Triggered,
                move_seconds: 0.0,
            });
        }
    }

    fn decide(&mut self, step: u64, partition: &Partition) -> Option<i64> {
        let gpu = median_counters(&self.timed, |s| &s.gpu);
        let mut cpu = median_counters(&self.timed, |s| &s.cpu);
        let (wall, cpu_wait_untimed) = self.cycle.mean().unwrap_or((0.0, 0.0));
        // the host measures the CPU's compute time in every step of the cycle
        let cpu_steps = f64::from(self.cycle.steps) + self.timed.len() as f64;
        cpu.compute = (self.cycle.cpu_compute
            + self.timed.iter().map(|s| s.cpu.compute).sum::<f64>())
            / cpu_steps.max(1.0);
        let n = partition.curve(self.level).len();
        let split = partition.split_point(self.level) as usize;
        let mut event = BalanceEvent {
            step,
            split,
            n_patches: n,
            wall,
            cpu_wait_untimed,
            cpu_chain: wall - cpu_wait_untimed,
            gpu,
            cpu,
            imbalance: 0.0,
            action: BalanceAction::Hold,
            move_seconds: 0.0,
        };
        self.restart_cycle();
        self.reference = None;

        // Time per patch of each device, smoothed over the cycles, and from it the
        // times at the present cut. The CPU is to need `cpu_ratio` of the GPU's time:
        // scaled like this the two times are equal at the split that is wanted.
        let held = [split as f64, (n - split) as f64];
        let gpu_chain = if cpu_wait_untimed > self.settings.tolerance * wall {
            gpu.compute.max(wall)
        } else {
            gpu.compute
        };
        let measured = [gpu_chain, event.cpu_chain];
        let mut times = [0.0; 2];
        for d in [DEVICE_GPU, DEVICE_CPU] {
            let now = measured[d] / held[d].max(1.0);
            let smooth = match self.per_patch[d] {
                Some(old) if now.is_finite() && now > 0.0 => {
                    old + self.tuning.smoothing.clamp(0.0, 1.0) * (now - old)
                }
                _ => now,
            };
            self.per_patch[d] = (smooth.is_finite() && smooth > 0.0).then_some(smooth);
            times[d] = smooth * held[d];
        }
        times[DEVICE_CPU] /= self.tuning.cpu_ratio;
        let alone = [
            measured[DEVICE_GPU],
            measured[DEVICE_CPU] / self.tuning.cpu_ratio,
        ];
        let usable = times.iter().all(|t| t.is_finite() && *t > 0.0);
        let mean = 0.5 * (times[0] + times[1]);
        event.imbalance = if usable {
            (times[0] - times[1]).abs() / mean
        } else {
            0.0
        };
        if !usable || event.imbalance <= self.settings.tolerance {
            self.pending = None;
            self.backoff = (self.backoff * 2).min(self.tuning.max_backoff.max(1));
            self.events.push(event);
            return None;
        }

        // Outside the dead band: where would the cut go?
        self.backoff = 1;
        let cpu_slower = times[DEVICE_CPU] > times[DEVICE_GPU];
        let options = RebalanceOptions {
            tolerance: self.settings.tolerance,
            relaxation: self.tuning.relaxation,
            max_shift: Some(self.settings.max_patches.min(u64::from(u32::MAX)) as u32),
            capacity_patches: None,
        };
        let mut trial = partition.clone();
        let Ok(plan) = trial.rebalance_level(self.level, &times, &options) else {
            self.events.push(event);
            return None;
        };
        // both devices keep at least one patch
        let target = (trial.split_point(self.level) as i64).clamp(1, n as i64 - 1);
        let k = target - split as i64;
        if k == 0 {
            event.action = BalanceAction::AtLimit;
            self.pending = None;
            self.events.push(event);
            return None;
        }
        // does this cycle alone say the same?
        let agrees = (alone[DEVICE_CPU] > alone[DEVICE_GPU]) == cpu_slower
            && (alone[0] - alone[1]).abs() > self.settings.tolerance * 0.5 * (alone[0] + alone[1]);
        let seen = match self.pending {
            _ if !agrees => 0,
            Some((side, count)) if side == cpu_slower => count + 1,
            _ => 1,
        };
        let (needed, urgent) = if cpu_slower {
            (
                self.tuning.confirm_cpu_slower,
                event.imbalance > self.tuning.urgent,
            )
        } else {
            (self.tuning.confirm_gpu_slower, false)
        };
        if !urgent && seen < needed.max(1) {
            self.pending = (seen > 0).then_some((cpu_slower, seen));
            event.action = BalanceAction::Confirm;
            self.events.push(event);
            return None;
        }
        self.pending = None;
        // Seconds per step the move saves by the speeds the plan deduced, against what
        // moving the patches costs.
        let after = [
            target as f64 / plan.speeds[DEVICE_GPU],
            (n as i64 - target) as f64 / plan.speeds[DEVICE_CPU],
        ];
        let saved = times[0].max(times[1]) - after[0].max(after[1]);
        let horizon = self.tuning.horizon * f64::from(self.settings.window);
        let cost = self.cost_fixed.unwrap_or(0.0)
            + self.cost_per_patch.unwrap_or(0.0) * k.unsigned_abs() as f64;
        if saved * horizon <= cost {
            event.action = BalanceAction::TooCostly;
            self.events.push(event);
            return None;
        }
        event.action = BalanceAction::Move(k);
        self.events.push(event);
        Some(k)
    }

    /// Records what the move asked for by the last decision took.
    pub fn moved(&mut self, recut: &Recut) {
        let blend = |old: Option<f64>, new: f64| Some(old.map_or(new, |old| 0.5 * (old + new)));
        // A move that had to allocate new GPU buffers carried the whole GPU part: it
        // says nothing about the next one.
        if !recut.reallocated {
            self.cost_fixed = blend(self.cost_fixed, recut.seconds - recut.transfer_seconds);
            if recut.moved > 0 {
                self.cost_per_patch = blend(
                    self.cost_per_patch,
                    recut.transfer_seconds / recut.moved as f64,
                );
            }
        }
        if let Some(event) = self.events.last_mut() {
            event.move_seconds = recut.seconds;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbm_mesh::{Domain, Topology};

    fn topology(n: u32) -> Topology {
        Topology::uniform(Domain::new([n; 3], [false; 3]).unwrap()).unwrap()
    }

    fn settings() -> BalanceSettings {
        BalanceSettings {
            enabled: true,
            window: 10,
            tolerance: 0.05,
            max_patches: 64,
        }
    }

    /// A machine whose devices need a time per step of `fixed + per_patch * patches`:
    /// the counters of a step at the given split.
    fn counters(
        split: usize,
        n: usize,
        (fixed, per_patch): ([f64; 2], [f64; 2]),
        timed: bool,
    ) -> StepCounters {
        let mut c = StepCounters::default();
        let (g, cpu) = (
            fixed[0] + split as f64 * per_patch[0],
            fixed[1] + (n - split) as f64 * per_patch[1],
        );
        c.wall = g.max(cpu);
        c.cpu.compute = cpu;
        c.cpu.wait = (g - cpu).max(0.0);
        if timed {
            c.gpu.compute = g;
            c.gpu.wait = (cpu - g).max(0.0);
        }
        c
    }

    /// Runs the controller on a model machine whose devices need a fixed time per patch
    /// and returns the splits after each decision.
    fn drive(
        balancer: &mut Balancer,
        partition: &mut Partition,
        per_patch: impl Fn(u64) -> [f64; 2],
        steps: u64,
    ) -> Vec<(u64, usize)> {
        drive_with(
            balancer,
            partition,
            |step| ([0.0; 2], per_patch(step)),
            steps,
        )
    }

    /// As [`drive`], on a machine given as `(fixed, per_patch)` seconds of each device.
    fn drive_with(
        balancer: &mut Balancer,
        partition: &mut Partition,
        machine: impl Fn(u64) -> ([f64; 2], [f64; 2]),
        steps: u64,
    ) -> Vec<(u64, usize)> {
        let n = partition.curve(0).len();
        let mut splits = Vec::new();
        for step in 1..=steps {
            let timed = balancer.wants_timing();
            let split = partition.split_point(0) as usize;
            let c = counters(split, n, machine(step), timed);
            if let Some(k) = balancer.observe(step, &c, timed, partition) {
                let moved = partition.move_split(0, k);
                balancer.moved(&Recut {
                    moved: moved.patches.len(),
                    to_gpu: k > 0,
                    bytes: 0,
                    reallocated: false,
                    seconds: 1e-6 * moved.patches.len() as f64,
                    transfer_seconds: 0.5e-6 * moved.patches.len() as f64,
                });
                splits.push((step, partition.split_point(0) as usize));
            }
        }
        splits
    }

    #[test]
    fn a_bad_split_is_walked_to_the_balance_in_limited_steps_and_then_left_alone() {
        let topo = topology(8); // 512 patches
        let mut partition = Partition::by_shares(&topo, &[0.5, 0.5], None).unwrap();
        let mut balancer = Balancer::new(0, settings(), BalanceTuning::default());
        // the GPU is 6 times as fast per patch
        let per_patch = [1.0e-6, 6.0e-6];
        let moves = drive(&mut balancer, &mut partition, |_| per_patch, 2000);
        let ratio = BalanceTuning::default().cpu_ratio;
        // T_cpu = ratio * T_gpu  <=>  (n - s) * 6 = ratio * s
        let wanted = 512.0 * 6.0 / (6.0 + ratio);
        let last = moves.last().unwrap();
        println!(
            "512 patches, GPU 6 times as fast, start at 256: moves {moves:?}; cut wanted at {wanted:.1}"
        );
        assert!(moves.iter().all(|m| m.1 > 256));
        // the step size: no move is larger than max_patches
        let mut before = 256usize;
        for (_, split) in &moves {
            assert!(split.abs_diff(before) <= 64);
            before = *split;
        }
        // inside the dead band of 5 % of the times
        let (g, c) = (last.1 as f64, (512 - last.1) as f64 * 6.0 / ratio);
        let imbalance = (g - c).abs() / (0.5 * (g + c));
        println!("imbalance at the end {imbalance:.4} (tolerance 0.05)");
        assert!(imbalance <= 0.05);
        // nothing moved in the second half of the run
        assert!(last.0 < 1000, "still moving at step {}", last.0);
        let events = balancer.take_events();
        assert!(
            events
                .iter()
                .rev()
                .take(3)
                .all(|e| e.action == BalanceAction::Hold)
        );
    }

    #[test]
    fn a_short_disturbance_is_not_followed_and_a_lasting_one_is() {
        let topo = topology(8);
        let per_patch = [1.0e-6, 6.0e-6];
        let ratio = BalanceTuning::default().cpu_ratio;
        let balanced = (512.0 * 6.0 / (6.0 + ratio)).round();
        let share = balanced / 512.0;
        // The CPU is 15 % slower during the first cycle only: seen once, and the next
        // cycle alone does not show it although the smoothed times still do.
        let mut partition = Partition::by_shares(&topo, &[share, 1.0 - share], None).unwrap();
        let start = partition.split_point(0) as usize;
        let mut balancer = Balancer::new(0, settings(), BalanceTuning::default());
        let moves = drive(
            &mut balancer,
            &mut partition,
            |step| {
                if (1..=13).contains(&step) {
                    [1.0e-6, 6.9e-6]
                } else {
                    per_patch
                }
            },
            400,
        );
        let events = balancer.take_events();
        println!(
            "CPU 15 % slower during one cycle: first decisions {:?}, moves {moves:?}",
            events.iter().take(3).map(|e| e.action).collect::<Vec<_>>()
        );
        assert_eq!(events[0].action, BalanceAction::Confirm);
        assert!(moves.is_empty());
        assert_eq!(partition.split_point(0) as usize, start);

        // The CPU stays 30 % slower from step 500 on: the cut follows, and comes back
        // when the load is gone at step 1500.
        let mut partition = Partition::by_shares(&topo, &[share, 1.0 - share], None).unwrap();
        let mut balancer = Balancer::new(0, settings(), BalanceTuning::default());
        let moves = drive(
            &mut balancer,
            &mut partition,
            |step| {
                if (500..1500).contains(&step) {
                    [1.0e-6, 7.8e-6]
                } else {
                    per_patch
                }
            },
            2500,
        );
        println!("CPU 30 % slower from step 500 to 1500: moves {moves:?} (start {start})");
        let during = moves.iter().rfind(|m| m.0 < 1500).unwrap();
        assert!(during.0 >= 500 && during.1 > start);
        // noticed within the longest cycle plus a window
        let first = moves.iter().find(|m| m.0 >= 500).unwrap();
        assert!(
            first.0 < 500 + 8 * 10 + 3 + 2 * 13,
            "first move at {}",
            first.0
        );
        let end = partition.split_point(0) as usize;
        let (g, c) = (end as f64, (512 - end) as f64 * 6.0 / ratio);
        assert!((g - c).abs() / (0.5 * (g + c)) <= 0.05, "back at {end}");
    }

    #[test]
    fn patches_come_back_from_the_gpu_after_more_looks_than_they_go_there() {
        let topo = topology(8);
        let per_patch = [1.0e-6, 6.0e-6];
        let tuning = BalanceTuning::default();
        let wanted = 512.0 * 6.0 / (6.0 + tuning.cpu_ratio);
        let first_move = |share: f64| {
            let mut partition = Partition::by_shares(&topo, &[share, 1.0 - share], None).unwrap();
            let mut balancer = Balancer::new(0, settings(), tuning);
            let moves = drive(&mut balancer, &mut partition, |_| per_patch, 2000);
            let end = partition.split_point(0) as usize;
            let (g, c) = (end as f64, (512 - end) as f64 * 6.0 / tuning.cpu_ratio);
            assert!((g - c).abs() / (0.5 * (g + c)) <= 0.05, "ends at {end}");
            (moves[0].0, moves.len(), end)
        };
        // 13 steps per cycle: 10 without timers, 3 with
        let (to_gpu, n_to, end_to) = first_move(0.82);
        let (to_cpu, n_back, end_back) = first_move(0.92);
        println!(
            "cut wanted at {wanted:.1} of 512: from 420 the first move is at step {to_gpu} ({n_to} moves, ends at {end_to}), from 471 at step {to_cpu} ({n_back} moves, ends at {end_back})"
        );
        assert_eq!(to_gpu, 13 * u64::from(tuning.confirm_cpu_slower));
        assert_eq!(to_cpu, 13 * u64::from(tuning.confirm_gpu_slower));
    }

    /// The GPU of a shared level has a cost per step that does not depend on its patches
    /// (`docs/reports/coupled.md`, 128^3: 9.29 ms with 84 % of them, 9.90 ms alone with
    /// all), and the device times scatter from step to step. Here the GPU has that fixed
    /// part and marginal cost (scaled to 4096 patches) and the times scatter by 10 % (GPU)
    /// and 5 % (CPU): the cut has to end inside the dead band and stay there.
    #[test]
    fn a_fixed_gpu_cost_and_scattered_times_still_leave_the_cut_alone() {
        let topo = topology(16); // 4096 patches
        let n = 4096.0;
        let scale = 39304.0 / n;
        let (fixed, per_patch) = ([4.2e-3, 0.0], [0.154e-6 * scale, 1.15e-6 * scale]);
        let tuning = BalanceTuning::default();
        // the defaults of `[devices.balance]`
        let defaults = BalanceSettings {
            enabled: true,
            window: 20,
            tolerance: 0.1,
            max_patches: 4096,
        };
        let steps = 20_000;
        for seed in 1..=4u64 {
            for start in [0.5, 0.97] {
                let mut partition =
                    Partition::by_shares(&topo, &[start, 1.0 - start], None).unwrap();
                let mut balancer = Balancer::new(0, defaults, tuning);
                let noise = |step: u64, device: u64| {
                    // a number in [-1, 1] that depends on the step, the device and the seed
                    let mut x =
                        (step ^ (device << 40) ^ (seed << 52)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    x ^= x >> 31;
                    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    x ^= x >> 29;
                    (x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
                };
                let moves = drive_with(
                    &mut balancer,
                    &mut partition,
                    |step| {
                        let a = [1.0 + 0.10 * noise(step, 0), 1.0 + 0.05 * noise(step, 1)];
                        (
                            [fixed[0] * a[0], fixed[1] * a[1]],
                            [per_patch[0] * a[0], per_patch[1] * a[1]],
                        )
                    },
                    steps,
                );
                let end = partition.split_point(0) as f64;
                let (gpu, cpu) = (fixed[0] + per_patch[0] * end, per_patch[1] * (n - end));
                let imbalance =
                    (gpu - cpu / tuning.cpu_ratio).abs() / (0.5 * (gpu + cpu / tuning.cpu_ratio));
                let late = moves.iter().filter(|m| m.0 > steps / 4).count();
                println!(
                    "fixed GPU cost, scattered times, seed {seed}, start at {:.0} %: cuts {:?}; imbalance at the end {imbalance:.3}",
                    100.0 * start,
                    moves.iter().map(|m| m.1).collect::<Vec<_>>()
                );
                assert!(imbalance <= defaults.tolerance, "{moves:?}");
                assert!(late <= 1, "still moving: {moves:?}");
            }
        }
    }

    /// Another process on the GPU: the GPU switches between the two, a step of the
    /// solver takes twice as long on it, and its timer shows only a fifth more than
    /// before (`docs/reports/coupled.md` section 2.5). The CPU waits for the GPU, and the
    /// controller has to take the step time for the GPU's: patches go to the CPU while
    /// the other process runs and come back after it.
    #[test]
    fn a_gpu_shared_with_another_process_hands_patches_to_the_cpu() {
        let topo = topology(16); // 4096 patches
        let n = 4096usize;
        let per_patch = [1.0e-6, 6.0e-6];
        let (load_from, load_to, steps) = (2000u64, 8000u64, 16000u64);
        let defaults = BalanceSettings {
            enabled: true,
            window: 20,
            tolerance: 0.1,
            max_patches: 4096,
        };
        let mut partition = Partition::by_shares(&topo, &[0.85, 0.15], None).unwrap();
        let mut balancer = Balancer::new(0, defaults, BalanceTuning::default());
        let mut cuts = Vec::new();
        for step in 1..=steps {
            let timed = balancer.wants_timing();
            let split = partition.split_point(0) as usize;
            let loaded = (load_from..load_to).contains(&step);
            let alone = split as f64 * per_patch[0];
            let (chain, timer) = if loaded {
                (2.0 * alone, 1.2 * alone)
            } else {
                (alone, alone)
            };
            let cpu = (n - split) as f64 * per_patch[1];
            let mut c = StepCounters {
                wall: chain.max(cpu),
                ..Default::default()
            };
            c.cpu.compute = cpu;
            c.cpu.wait = (chain - cpu).max(0.0);
            if timed {
                c.gpu.compute = timer;
                c.gpu.wait = (cpu - chain).max(0.0);
            }
            if let Some(k) = balancer.observe(step, &c, timed, &partition) {
                let moved = partition.move_split(0, k);
                balancer.moved(&Recut {
                    moved: moved.patches.len(),
                    to_gpu: k > 0,
                    bytes: 0,
                    reallocated: false,
                    seconds: 1e-6 * moved.patches.len() as f64,
                    transfer_seconds: 0.5e-6 * moved.patches.len() as f64,
                });
                cuts.push((step, partition.split_point(0) as usize));
            }
        }
        let cut_at = |step: u64| {
            cuts.iter()
                .take_while(|c| c.0 <= step)
                .last()
                .map_or((0.85 * n as f64).round() as usize, |c| c.1)
        };
        // balanced: GPU time equal to CPU time / 0.92
        let wanted = |gpu: f64| {
            let (g, c) = (
                gpu * per_patch[0],
                per_patch[1] / BalanceTuning::default().cpu_ratio,
            );
            c * n as f64 / (g + c)
        };
        println!(
            "cut {} before the other process, {} at its end (wanted {:.0}), {} at the end (wanted {:.0}); moves {cuts:?}",
            cut_at(load_from),
            cut_at(load_to),
            wanted(2.0),
            cut_at(steps),
            wanted(1.0)
        );
        let near = |cut: usize, wanted: f64| (cut as f64 - wanted).abs() < 0.06 * n as f64;
        assert!(near(cut_at(load_from), wanted(1.0)));
        assert!(near(cut_at(load_to), wanted(2.0)), "{cuts:?}");
        assert!(near(cut_at(steps), wanted(1.0)), "{cuts:?}");
    }

    #[test]
    fn switched_off_it_never_asks_for_timers() {
        let topo = topology(4);
        let partition = Partition::by_shares(&topo, &[0.5, 0.5], None).unwrap();
        let mut off = settings();
        off.enabled = false;
        let mut balancer = Balancer::new(0, off, BalanceTuning::default());
        for step in 1..100 {
            assert!(!balancer.wants_timing());
            let c = counters(32, 64, ([0.0; 2], [1e-6, 6e-6]), false);
            assert_eq!(balancer.observe(step, &c, false, &partition), None);
        }
        assert!(balancer.take_events().is_empty());
    }
}
