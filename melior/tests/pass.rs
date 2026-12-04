//! Tests for the global pass registry, which run apart from other tests using
//! MLIR.

use melior::{
    Context, Error,
    pass::{self, PassManager},
    utility::parse_pass_pipeline,
};
use pretty_assertions::assert_eq;
use std::sync::Mutex;

static REGISTRY: Mutex<()> = Mutex::new(());

fn parse_pipeline(pipeline: &str) -> Result<(), Error> {
    let context = Context::new();

    parse_pass_pipeline(
        PassManager::new(&context).as_operation_pass_manager(),
        pipeline,
    )
}

#[test]
fn register_affine_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::affine::register_passes();

    assert_eq!(parse_pipeline("builtin.module(affine-loop-fusion)"), Ok(()));
}

#[test]
fn register_amdgpu_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::amdgpu::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(amdgpu-emulate-atomics)"),
        Ok(())
    );
}

#[test]
fn register_arith_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::arith::register_passes();

    assert_eq!(parse_pipeline("builtin.module(arith-expand)"), Ok(()));
}

#[test]
fn register_arm_sme_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::arm_sme::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(arm-sme-vector-legalization)"),
        Ok(())
    );
}

#[test]
fn register_async_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::r#async::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(async-to-async-runtime)"),
        Ok(())
    );
}

#[test]
fn register_bufferization_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::bufferization::register_passes();

    assert_eq!(parse_pipeline("builtin.module(one-shot-bufferize)"), Ok(()));
}

#[test]
fn register_conversion_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::conversion::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(convert-func-to-llvm)"),
        Ok(())
    );
}

#[test]
fn register_emitc_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::emitc::register_passes();

    assert_eq!(parse_pipeline("builtin.module(form-expressions)"), Ok(()));
}

#[test]
fn register_func_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::func::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(duplicate-function-elimination)"),
        Ok(())
    );
}

#[test]
fn register_gpu_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::gpu::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(gpu-kernel-outlining)"),
        Ok(())
    );
}

#[test]
fn register_linalg_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::linalg::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(convert-linalg-to-loops)"),
        Ok(())
    );
}

#[test]
fn register_llvm_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::llvm::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(llvm-legalize-for-export)"),
        Ok(())
    );
}

#[test]
fn register_math_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::math::register_passes();

    assert_eq!(parse_pipeline("builtin.module(math-uplift-to-fma)"), Ok(()));
}

#[test]
fn register_memref_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::memref::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(expand-strided-metadata)"),
        Ok(())
    );
}

#[test]
fn register_ml_program_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::ml_program::register_passes();

    assert_eq!(
        // spell-checker: disable-next-line
        parse_pipeline("builtin.module(mlprogram-pipeline-globals)"),
        Ok(())
    );
}

#[test]
fn register_nvgpu_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::nvgpu::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(nvgpu-optimize-shared-memory)"),
        Ok(())
    );
}

#[test]
fn register_open_acc_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::open_acc::register_passes();

    assert_eq!(parse_pipeline("builtin.module(acc-implicit-data)"), Ok(()));
}

#[test]
fn register_scf_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::scf::register_passes();

    assert_eq!(parse_pipeline("builtin.module(scf-for-to-while)"), Ok(()));
}

#[test]
fn register_shape_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::shape::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(outline-shape-computation)"),
        Ok(())
    );
}

#[test]
fn register_shard_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::shard::register_passes();

    assert_eq!(parse_pipeline("builtin.module(shard-simplify)"), Ok(()));
}

#[test]
fn register_sparse_tensor_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::sparse_tensor::register_passes();

    assert_eq!(parse_pipeline("builtin.module(sparsification)"), Ok(()));
}

#[test]
fn register_spirv_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::spirv::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(spirv-canonicalize-gl)"),
        Ok(())
    );
}

#[test]
fn register_tensor_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::tensor::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(fold-tensor-subset-ops)"),
        Ok(())
    );
}

#[test]
fn register_tosa_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::tosa::register_passes();

    assert_eq!(parse_pipeline("builtin.module(tosa-validate)"), Ok(()));
}

#[test]
fn register_transform_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::transform::register_passes();

    assert_eq!(parse_pipeline("builtin.module(canonicalize)"), Ok(()));
}

#[test]
fn register_transform_passes_twice() {
    let _guard = REGISTRY.lock().unwrap();

    pass::transform::register_passes();
    pass::transform::register_passes();

    assert_eq!(parse_pipeline("builtin.module(canonicalize)"), Ok(()));
}

#[test]
fn register_transform_dialect_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::transform_dialect::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(transform-interpreter)"),
        Ok(())
    );
}

#[test]
fn register_vector_passes() {
    let _guard = REGISTRY.lock().unwrap();

    pass::vector::register_passes();

    assert_eq!(
        parse_pipeline("builtin.module(func.func(lower-vector-mask))"),
        Ok(())
    );
}
