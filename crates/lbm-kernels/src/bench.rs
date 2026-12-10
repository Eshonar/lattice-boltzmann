//! Arithmetic micro-benchmark: chains of dependent operations per array element, on the GPU
//! and (as the reference for the result) on the CPU.

use crate::error::{KernelError, check};
use crate::ffi;

/// One step of the chain; `acc` starts at `y` and the step is applied `iters` times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithOp {
    /// `acc = acc * x + y` in fp64 (a multiply and an add unless the GPU build contracts).
    Fp64MulAdd,
    /// `acc = fma(acc, x, y)` in fp64.
    Fp64Fma,
    /// `acc = acc * x + y` in fp32.
    Fp32MulAdd,
    /// `acc = fmaf(acc, x, y)` in fp32.
    Fp32Fma,
    /// `acc = fx_mul(acc, x, frac) + y` on `i64` (64-bit high multiply).
    Fx64MulAdd,
    /// `acc = acc * x + y` on `i64`, wrapping (low half of the product only).
    I64MulAdd,
    /// `acc = y / (acc + x)` in fp64.
    Fp64DivAdd,
    /// `acc = sqrt(acc + x)` in fp64.
    Fp64SqrtAdd,
}

/// Element types of the benchmark arrays.
pub trait ArithElem: Copy + Default + private::Sealed {
    #[doc(hidden)]
    const KIND: u8;
}
mod private {
    pub trait Sealed {}
}
impl private::Sealed for f64 {}
impl private::Sealed for f32 {}
impl private::Sealed for i64 {}
impl ArithElem for f64 {
    const KIND: u8 = 0;
}
impl ArithElem for f32 {
    const KIND: u8 = 1;
}
impl ArithElem for i64 {
    const KIND: u8 = 2;
}

impl ArithOp {
    fn code(self) -> i32 {
        match self {
            ArithOp::Fp64MulAdd => ffi::LBM_ARITH_FP64_MULADD,
            ArithOp::Fp64Fma => ffi::LBM_ARITH_FP64_FMA,
            ArithOp::Fp32MulAdd => ffi::LBM_ARITH_FP32_MULADD,
            ArithOp::Fp32Fma => ffi::LBM_ARITH_FP32_FMA,
            ArithOp::Fx64MulAdd => ffi::LBM_ARITH_FX64_MULADD,
            ArithOp::I64MulAdd => ffi::LBM_ARITH_I64_MULADD,
            ArithOp::Fp64DivAdd => ffi::LBM_ARITH_FP64_DIVADD,
            ArithOp::Fp64SqrtAdd => ffi::LBM_ARITH_FP64_SQRTADD,
        }
    }

    fn kind(self) -> u8 {
        match self {
            ArithOp::Fp32MulAdd | ArithOp::Fp32Fma => 1,
            ArithOp::Fx64MulAdd | ArithOp::I64MulAdd => 2,
            _ => 0,
        }
    }
}

fn check_args<T: ArithElem>(op: ArithOp, x: &[T], y: &[T], out: &[T]) -> Result<(), KernelError> {
    if T::KIND != op.kind() {
        return Err(KernelError::invalid(format!(
            "arith bench: wrong element type for {op:?}"
        )));
    }
    if x.len() != y.len() || x.len() != out.len() {
        return Err(KernelError::invalid("arith bench: slices differ in length"));
    }
    Ok(())
}

/// `out[i] = chain(x[i], y[i])` on the calling thread.
pub fn cpu_arith<T: ArithElem>(
    op: ArithOp,
    x: &[T],
    y: &[T],
    out: &mut [T],
    iters: u32,
    frac: i32,
) -> Result<(), KernelError> {
    check_args(op, x, y, out)?;
    // SAFETY: the three slices hold `len` elements of the type the operation expects.
    check(unsafe {
        ffi::lbm_cpu_arith_bench(
            op.code(),
            x.as_ptr().cast(),
            y.as_ptr().cast(),
            out.as_mut_ptr().cast(),
            x.len() as u64,
            iters,
            frac,
        )
    })
}

/// The same on the device. Returns the device time in seconds of one kernel run (after a
/// warm-up run), transfers excluded.
pub fn gpu_arith<T: ArithElem>(
    device: i32,
    op: ArithOp,
    x: &[T],
    y: &[T],
    out: &mut [T],
    iters: u32,
    frac: i32,
) -> Result<f64, KernelError> {
    check_args(op, x, y, out)?;
    let mut seconds = 0.0f64;
    // SAFETY: as in cpu_arith; `seconds` is a valid out pointer.
    check(unsafe {
        ffi::lbm_gpu_arith_bench(
            device,
            op.code(),
            x.as_ptr().cast(),
            y.as_ptr().cast(),
            out.as_mut_ptr().cast(),
            x.len() as u64,
            iters,
            frac,
            &mut seconds,
        )
    })?;
    Ok(seconds)
}
