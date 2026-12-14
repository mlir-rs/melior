//! Tests for dialect handles.

use melior::{Context, dialect::DialectHandle};
use pretty_assertions::assert_eq;

#[test]
fn load_dialects() {
    let context = Context::new();

    for (handle, namespace) in [
        (DialectHandle::acc(), "acc"),
        (DialectHandle::affine(), "affine"),
        (DialectHandle::amdgpu(), "amdgpu"),
        (DialectHandle::arith(), "arith"),
        (DialectHandle::arm_neon(), "arm_neon"),
        (DialectHandle::arm_sme(), "arm_sme"),
        (DialectHandle::r#async(), "async"),
        (DialectHandle::bufferization(), "bufferization"),
        (DialectHandle::cf(), "cf"),
        (DialectHandle::complex(), "complex"),
        (DialectHandle::dlti(), "dlti"),
        (DialectHandle::emitc(), "emitc"),
        (DialectHandle::func(), "func"),
        (DialectHandle::gpu(), "gpu"),
        (DialectHandle::index(), "index"),
        (DialectHandle::irdl(), "irdl"),
        (DialectHandle::linalg(), "linalg"),
        (DialectHandle::llvm(), "llvm"),
        (DialectHandle::math(), "math"),
        (DialectHandle::memref(), "memref"),
        (DialectHandle::ml_program(), "ml_program"),
        (DialectHandle::mpi(), "mpi"),
        (DialectHandle::nvgpu(), "nvgpu"),
        (DialectHandle::nvvm(), "nvvm"),
        (DialectHandle::omp(), "omp"),
        (DialectHandle::pdl(), "pdl"),
        (DialectHandle::pdl_interp(), "pdl_interp"),
        (DialectHandle::ptr(), "ptr"),
        (DialectHandle::quant(), "quant"),
        (DialectHandle::rocdl(), "rocdl"),
        (DialectHandle::scf(), "scf"),
        (DialectHandle::shape(), "shape"),
        (DialectHandle::shard(), "shard"),
        (DialectHandle::smt(), "smt"),
        (DialectHandle::sparse_tensor(), "sparse_tensor"),
        (DialectHandle::spirv(), "spirv"),
        (DialectHandle::tensor(), "tensor"),
        (DialectHandle::tosa(), "tosa"),
        (DialectHandle::transform(), "transform"),
        (DialectHandle::ub(), "ub"),
        (DialectHandle::vcix(), "vcix"),
        (DialectHandle::vector(), "vector"),
        (DialectHandle::wasmssa(), "wasmssa"),
        (DialectHandle::x86(), "x86"),
        (DialectHandle::xegpu(), "xegpu"),
        (DialectHandle::xevm(), "xevm"),
    ] {
        assert_eq!(handle.namespace().as_str(), Ok(namespace));
        assert_eq!(handle.load_dialect(&context).namespace(), Ok(namespace));
    }
}
