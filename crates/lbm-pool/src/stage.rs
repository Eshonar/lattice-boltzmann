//! Rows between the fields of a GPU and packed host memory (`docs/spec/load_queue.md` Q-D11):
//! page-locked and device memory of a fixed size that a [`GpuTree`](crate::GpuTree) keeps from
//! one exchange to the next, so that a message allocates and frees nothing on the device. A
//! release of device memory waits for all work of the device, the chunks of a transit buffer
//! among it, and a copy of pageable memory goes through small buffers of the driver.
//!
//! The rows go in pieces through two sets of memory, each with its own stream: while one piece
//! is on its way the host copies the piece before or after it.
//!
//! The packed host memory of the messages is kept too ([`take_bytes`], [`give_bytes`]): the
//! system clears the pages of new memory at their first use, which takes longer than the copy.

use std::ffi::c_void;
use std::sync::Mutex;

use lbm_kernels::pool_comp_step_ffi as cffi;
use lbm_kernels::pool_multi_ffi as mffi;
use lbm_kernels::{KernelError, check};

use crate::devbuf::DeviceBuf;
use crate::multi::{DevRows, EXCHANGE_GRAIN_BYTES, packed_len};
use crate::split::{Split, run};

/// Sets of page-locked and device memory: one on its way, one in the hands of the host.
const SETS: usize = 2;
/// Bytes of packed rows of one piece.
const PIECE_BYTES: usize = 16 << 20;
/// Rows of one piece at most (the slot list of the set holds as many).
const PIECE_ROWS: usize = 1 << 16;
/// The parts of a set, in bytes from its start: rows, slots, a zero and the flag of slots
/// outside the fields (as the device writes it).
const AT_SLOTS: usize = PIECE_BYTES;
const AT_ZERO: usize = AT_SLOTS + PIECE_ROWS * 8;
const AT_BAD: usize = AT_ZERO + 8;
const SET_BYTES: usize = AT_BAD + 8;

/// One set: page-locked host memory and device memory with the same layout, and a stream.
struct Set {
    device: i32,
    stream: *mut c_void,
    host: *mut u8,
    dev: DeviceBuf,
}

impl Set {
    fn new(device: i32) -> Result<Set, KernelError> {
        let dev = DeviceBuf::new(device, SET_BYTES)?;
        let mut stream = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check(unsafe { cffi::lbm_pool_gpu_stream_new(device, &mut stream) })?;
        let mut set = Set {
            device,
            stream,
            host: std::ptr::null_mut(),
            dev,
        };
        let mut host = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check(unsafe { cffi::lbm_pool_gpu_host_alloc(device, SET_BYTES as u64, &mut host) })?;
        set.host = host as *mut u8;
        // SAFETY: the zero and the flag lie in the page-locked memory.
        unsafe { std::ptr::write_bytes(set.host.add(AT_ZERO), 0, SET_BYTES - AT_ZERO) };
        Ok(set)
    }

    fn dev_at(&self, at: usize) -> *mut c_void {
        // SAFETY: `at` is one of the parts of the set.
        unsafe { (self.dev.ptr() as *mut u8).add(at) as *mut c_void }
    }

    /// Queues the copy of `bytes` bytes at `at` between the two memories.
    fn copy(&self, at: usize, bytes: usize, to_device: bool) -> Result<(), KernelError> {
        // SAFETY: a part of the set's memory on both sides; the host memory is not written
        // before the stream is waited for.
        let host = unsafe { self.host.add(at) } as *mut c_void;
        let dev = self.dev_at(at);
        let (dst, src) = if to_device {
            (dev, host as *const c_void)
        } else {
            (host, dev as *const c_void)
        };
        // SAFETY: as above.
        check(unsafe {
            cffi::lbm_pool_gpu_stream_copy(
                self.device,
                self.stream,
                dst,
                src,
                bytes as u64,
                to_device as i32,
            )
        })
    }

    /// Queues the slot list of a piece on its way to the device.
    fn slots_in(&self, slots: &[u64]) -> Result<(), KernelError> {
        debug_assert!(slots.len() <= PIECE_ROWS);
        // SAFETY: the list's part of the page-locked memory holds PIECE_ROWS slots; no copy of
        // it is queued (the callers waited).
        unsafe {
            std::ptr::copy_nonoverlapping(
                slots.as_ptr(),
                self.host.add(AT_SLOTS) as *mut u64,
                slots.len(),
            )
        };
        self.copy(AT_SLOTS, slots.len() * 8, true)
    }

    /// Queues the move of the piece's rows between the fields and the set's device memory.
    fn rows(&self, b: &DevRows, n: usize, gather: bool) -> Result<(), KernelError> {
        // the flag back to zero
        let bad = self.dev_at(AT_BAD);
        // SAFETY: eight bytes of both memories.
        check(unsafe {
            cffi::lbm_pool_gpu_stream_copy(
                self.device,
                self.stream,
                bad,
                self.host.add(AT_ZERO) as *const c_void,
                8,
                1,
            )
        })?;
        // SAFETY: device memory of this device; the rows and the list of n entries lie in the
        // set (the pieces keep to their sizes).
        check(unsafe {
            mffi::lbm_pool_gpu_rows_queue(
                self.device,
                self.stream,
                b.base,
                b.row_bytes,
                b.n_rows,
                self.dev_at(AT_SLOTS) as *const u64,
                n as u64,
                self.dev_at(0),
                gather as i32,
                bad as *mut u32,
            )
        })?;
        self.copy(AT_BAD, 8, false)
    }

    fn wait(&self) -> Result<(), KernelError> {
        // SAFETY: the set's stream.
        check(unsafe { cffi::lbm_pool_gpu_stream_sync(self.device, self.stream) })
    }

    /// Waits for the set's work and looks at the flag.
    fn finish(&self, n_rows: u64, who: &str) -> Result<(), KernelError> {
        self.wait()?;
        // SAFETY: the flag's part of the page-locked memory; its copy is done.
        if unsafe { std::ptr::read(self.host.add(AT_BAD) as *const u32) } != 0 {
            return Err(KernelError::invalid(format!(
                "{who}: a slot lies outside {n_rows} rows"
            )));
        }
        Ok(())
    }
}

impl Drop for Set {
    fn drop(&mut self) {
        // SAFETY: made by `new`, not used after this; queued work ends first.
        unsafe {
            let _ = cffi::lbm_pool_gpu_stream_sync(self.device, self.stream);
            let _ = cffi::lbm_pool_gpu_stream_free(self.device, self.stream);
            let _ = cffi::lbm_pool_gpu_host_free(self.device, self.host as *mut c_void);
        }
    }
}

/// A piece of a message: rows `[begin, end)` of the list in one buffer, at byte `at` of the
/// packed rows.
#[derive(Clone, Copy, Debug)]
struct Piece {
    buf: usize,
    begin: usize,
    end: usize,
    at: usize,
    bytes: usize,
}

/// The pieces of `n` rows of buffers with rows of `row_bytes`, buffer after buffer.
fn pieces(row_bytes: &[u64], n: usize) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut at = 0;
    for (buf, &rb) in row_bytes.iter().enumerate() {
        let rb = rb as usize;
        let most = (PIECE_BYTES / rb.max(1)).clamp(1, PIECE_ROWS);
        for begin in (0..n).step_by(most) {
            let end = (begin + most).min(n);
            out.push(Piece {
                buf,
                begin,
                end,
                at: at + begin * rb,
                bytes: (end - begin) * rb,
            });
        }
        at += n * rb;
    }
    out
}

/// A pointer the ranges of one copy share; each writes its own bytes.
#[derive(Clone, Copy)]
struct Bytes(*mut u8);
// SAFETY: see the type; the copy ends before the memory is used otherwise.
unsafe impl Send for Bytes {}
unsafe impl Sync for Bytes {}

/// Copies `bytes` bytes on as many threads as a copy of an exchange takes.
///
/// # Safety
/// Both sides hold `bytes` bytes and do not overlap; nobody else uses them meanwhile.
unsafe fn copy_bytes(src: *const u8, dst: *mut u8, bytes: usize) -> Result<(), KernelError> {
    let (src, dst) = (Bytes(src as *mut u8), Bytes(dst));
    let split = Split {
        threads: (PIECE_BYTES as u64 / EXCHANGE_GRAIN_BYTES) as usize,
        grain: EXCHANGE_GRAIN_BYTES,
    };
    run(bytes as u64, split, |_, begin, end| {
        let (src, dst) = (src, dst);
        // SAFETY: the caller's; the ranges are apart.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.0.add(begin as usize),
                dst.0.add(begin as usize),
                (end - begin) as usize,
            )
        };
        Ok(())
    })?;
    Ok(())
}

/// The kept memory of one GPU for the rows of its messages.
pub(crate) struct RowStage {
    sets: Vec<Set>,
}

// SAFETY: plain memory and streams of one device; every call takes `&mut self`, and every
// library call selects the device first.
unsafe impl Send for RowStage {}

impl RowStage {
    pub(crate) fn new(device: i32) -> Result<RowStage, KernelError> {
        Ok(RowStage {
            sets: (0..SETS)
                .map(|_| Set::new(device))
                .collect::<Result<_, _>>()?,
        })
    }

    /// Waits for the work of every set (an error left some of it queued).
    fn drain<T>(&self, r: Result<T, KernelError>) -> Result<T, KernelError> {
        if r.is_err() {
            for s in &self.sets {
                let _ = s.wait();
            }
        }
        r
    }

    /// The rows of `slots` of every buffer, packed buffer after buffer (`multi::host_gather`).
    /// The fields' own work must be done.
    pub(crate) fn gather(
        &mut self,
        bufs: &[DevRows],
        slots: &[u64],
    ) -> Result<Vec<u8>, KernelError> {
        let who = "RowStage::gather";
        let row_bytes: Vec<u64> = bufs.iter().map(|b| b.row_bytes).collect();
        let len = packed_len(&row_bytes, slots.len());
        let mut out = take_bytes(len);
        let base = out.as_mut_ptr();
        let todo = pieces(&row_bytes, slots.len());
        let r = (|| {
            let take = |j: usize| -> Result<(), KernelError> {
                let (p, set) = (todo[j], &self.sets[j % SETS]);
                set.finish(bufs[p.buf].n_rows, who)?;
                // SAFETY: the piece's rows in the page-locked memory, and its bytes of the
                // capacity of `out`.
                unsafe { copy_bytes(set.host, base.add(p.at), p.bytes) }
            };
            for (j, p) in todo.iter().enumerate() {
                if j >= SETS {
                    take(j - SETS)?;
                }
                let set = &self.sets[j % SETS];
                set.slots_in(&slots[p.begin..p.end])?;
                set.rows(&bufs[p.buf], p.end - p.begin, true)?;
                set.copy(0, p.bytes, false)?;
            }
            for j in todo.len().saturating_sub(SETS)..todo.len() {
                take(j)?;
            }
            Ok(())
        })();
        self.drain(r)?;
        // SAFETY: the pieces cover all `len` bytes and each was written.
        unsafe { out.set_len(len) };
        Ok(out)
    }

    /// Writes rows packed by a gather into `slots` (distinct) of every buffer. The fields' own
    /// work must be done; that of this call is done when it returns.
    pub(crate) fn scatter(
        &mut self,
        bufs: &[DevRows],
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError> {
        let who = "RowStage::scatter";
        let row_bytes: Vec<u64> = bufs.iter().map(|b| b.row_bytes).collect();
        if packed.len() != packed_len(&row_bytes, slots.len()) {
            return Err(KernelError::invalid(format!(
                "{who}: {} packed bytes for {} rows",
                packed.len(),
                slots.len()
            )));
        }
        let todo = pieces(&row_bytes, slots.len());
        let r = (|| {
            for (j, p) in todo.iter().enumerate() {
                let set = &self.sets[j % SETS];
                if j >= SETS {
                    set.finish(bufs[todo[j - SETS].buf].n_rows, who)?;
                }
                self.put(
                    j % SETS,
                    &slots[p.begin..p.end],
                    &packed[p.at..p.at + p.bytes],
                )?;
                set.rows(&bufs[p.buf], p.end - p.begin, false)?;
            }
            for j in todo.len().saturating_sub(SETS)..todo.len() {
                self.sets[j % SETS].finish(bufs[todo[j].buf].n_rows, who)?;
            }
            Ok(())
        })();
        self.drain(r)
    }

    /// Queues a piece's slots and rows on their way to set `at`, whose work is done.
    fn put(&self, at: usize, slots: &[u64], rows: &[u8]) -> Result<(), KernelError> {
        let set = &self.sets[at];
        // SAFETY: the rows' part of the page-locked memory holds PIECE_BYTES.
        unsafe { copy_bytes(rows.as_ptr(), set.host, rows.len())? };
        set.slots_in(slots)?;
        set.copy(0, rows.len(), true)
    }

    /// The rows `packed` of one buffer (`row_bytes` a row) on the device piece by piece: for
    /// every piece `each(slots, rows, n)` with device memory of `n` slots and rows, which
    /// queues its work elsewhere; `wait()` ends that work before the memory is written again
    /// and at the end.
    pub(crate) fn each_piece(
        &mut self,
        row_bytes: usize,
        slots: &[u64],
        packed: &[u8],
        mut each: impl FnMut(*const u64, *const c_void, u64) -> Result<(), KernelError>,
        mut wait: impl FnMut() -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        if packed.len() != row_bytes * slots.len() {
            return Err(KernelError::invalid(format!(
                "RowStage::each_piece: {} packed bytes for {} rows",
                packed.len(),
                slots.len()
            )));
        }
        let todo = pieces(&[row_bytes as u64], slots.len());
        let r = (|| {
            for (j, p) in todo.iter().enumerate() {
                if j >= SETS {
                    wait()?;
                }
                self.put(
                    j % SETS,
                    &slots[p.begin..p.end],
                    &packed[p.at..p.at + p.bytes],
                )?;
                let set = &self.sets[j % SETS];
                set.wait()?;
                each(
                    set.dev_at(AT_SLOTS) as *const u64,
                    set.dev_at(0) as *const c_void,
                    (p.end - p.begin) as u64,
                )?;
            }
            Ok(())
        })();
        let ended = wait();
        self.drain(r)?;
        ended
    }
}

// ------------------------------------------------------------- the memory of the messages

/// Host memory of messages that were used up, for the next ones.
static SPARE: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
/// Memory smaller than this is not kept: the system gives it as fast.
const SPARE_LEAST: usize = 1 << 20;
/// Buffers kept at most; the smallest go first.
const SPARE_MOST: usize = 16;

/// An empty vector with room for at least `len` bytes: that of a used message when one is
/// large enough (and not far larger), else new memory.
pub(crate) fn take_bytes(len: usize) -> Vec<u8> {
    if len >= SPARE_LEAST
        && let Ok(mut spare) = SPARE.lock()
    {
        let best = spare
            .iter()
            .enumerate()
            .filter(|(_, v)| v.capacity() >= len && v.capacity() / 8 <= len)
            .min_by_key(|(_, v)| v.capacity())
            .map(|(i, _)| i);
        if let Some(i) = best {
            return spare.swap_remove(i);
        }
    }
    Vec::with_capacity(len)
}

/// Takes the memory of a used message back.
pub(crate) fn give_bytes(mut v: Vec<u8>) {
    if v.capacity() < SPARE_LEAST {
        return;
    }
    v.clear();
    if let Ok(mut spare) = SPARE.lock() {
        spare.push(v);
        if spare.len() > SPARE_MOST
            && let Some(i) = (0..spare.len()).min_by_key(|&i| spare[i].capacity())
        {
            spare.swap_remove(i);
        }
    }
}

/// Gives the kept memory of the messages back to the system (the messages of the next tree
/// have other sizes).
pub(crate) fn drop_bytes() {
    if let Ok(mut spare) = SPARE.lock() {
        spare.clear();
        spare.shrink_to_fit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_cover_the_packed_rows_once() {
        for (row_bytes, n) in [
            (vec![3584u64], 10_500usize),
            (vec![13824, 512, 512, 256], 4097),
            (vec![64], 200_000),
            (vec![8], 0),
            (vec![PIECE_BYTES as u64 / 2 + 8], 3),
        ] {
            let all = pieces(&row_bytes, n);
            let mut at = 0;
            for p in &all {
                assert_eq!(p.at, at, "{row_bytes:?} {n}: {p:?}");
                assert_eq!(p.bytes, (p.end - p.begin) * row_bytes[p.buf] as usize);
                assert!(p.bytes <= PIECE_BYTES && p.end - p.begin <= PIECE_ROWS && p.end > p.begin);
                at += p.bytes;
            }
            assert_eq!(at, packed_len(&row_bytes, n));
        }
    }

    #[test]
    fn rows_through_the_stage_are_the_rows_of_the_fields() {
        if !lbm_kernels::gpu_for_test() {
            return;
        }
        // three buffers with rows of words and one with rows of single bytes, more than three
        // pieces of the first
        let n_rows = 6000usize;
        let row_bytes = [13824usize, 512, 256, 65];
        let host: Vec<Vec<u8>> = row_bytes
            .iter()
            .enumerate()
            .map(|(k, &rb)| {
                (0..n_rows * rb)
                    .map(|i| (i.wrapping_mul(2_654_435_761) >> (7 + k)) as u8)
                    .collect()
            })
            .collect();
        let dev: Vec<DeviceBuf> = host
            .iter()
            .map(|v| DeviceBuf::with(0, v).expect("device memory"))
            .collect();
        let bufs: Vec<DevRows> = dev
            .iter()
            .zip(&row_bytes)
            .map(|(d, &rb)| DevRows {
                base: d.ptr(),
                row_bytes: rb as u64,
                n_rows: n_rows as u64,
            })
            .collect();
        let slots: Vec<u64> = (0..5000u64)
            .map(|i| (i * 4999 + 17) % n_rows as u64)
            .collect();
        let mut stage = RowStage::new(0).expect("stage");
        for n in [slots.len(), 1, 0, 1300] {
            let slots = &slots[..n];
            let got = stage.gather(&bufs, slots).expect("gather");
            let want: Vec<u8> = host
                .iter()
                .zip(&row_bytes)
                .flat_map(|(v, &rb)| {
                    slots.iter().flat_map(move |&s| {
                        v[s as usize * rb..(s as usize + 1) * rb].iter().copied()
                    })
                })
                .collect();
            assert!(got == want, "{n} rows gathered");
            // changed rows go back into their places and no others
            let changed: Vec<u8> = got.iter().map(|b| b ^ 0x5a).collect();
            stage.scatter(&bufs, slots, &changed).expect("scatter");
            let mut put = host.clone();
            for (v, &rb) in put.iter_mut().zip(&row_bytes) {
                for &s in slots {
                    v[s as usize * rb..(s as usize + 1) * rb]
                        .iter_mut()
                        .for_each(|b| *b ^= 0x5a);
                }
            }
            for (k, d) in dev.iter().enumerate() {
                let mut now = vec![0u8; host[k].len()];
                d.read(&mut now).expect("read");
                assert!(now == put[k], "{n} rows scattered, buffer {k}");
            }
            stage.scatter(&bufs, slots, &got).expect("scatter back");
            give_bytes(got);
        }
        let e = stage
            .gather(&bufs, &[3, n_rows as u64])
            .expect_err("a slot outside")
            .to_string();
        assert!(e.contains("outside"), "{e}");
        let e = stage
            .scatter(&bufs, &[1], &[0; 4])
            .expect_err("the size")
            .to_string();
        assert!(e.contains("packed bytes"), "{e}");
    }
}
