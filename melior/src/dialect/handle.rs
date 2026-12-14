use super::DialectRegistry;
use crate::{context::Context, dialect::Dialect, string_ref::StringRef};
use mlir_sys::{
    MlirDialectHandle, mlirDialectHandleGetNamespace, mlirDialectHandleInsertDialect,
    mlirDialectHandleLoadDialect, mlirDialectHandleRegisterDialect,
};

macro_rules! dialect_handle {
    ($name:ident, $get:ident) => {
        dialect_handle!($name, $get, stringify!($name));
    };
    ($name:ident, $get:ident, $namespace:expr) => {
        #[doc = concat!(" Creates a handle for the `", $namespace, "` dialect.")]
        pub fn $name() -> Self {
            unsafe { Self::from_raw(mlir_sys::$get()) }
        }
    };
}

/// A dialect handle.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct DialectHandle {
    raw: MlirDialectHandle,
}

impl DialectHandle {
    dialect_handle!(acc, mlirGetDialectHandle__acc__);
    dialect_handle!(affine, mlirGetDialectHandle__affine__);
    dialect_handle!(amdgpu, mlirGetDialectHandle__amdgpu__);
    dialect_handle!(arith, mlirGetDialectHandle__arith__);
    dialect_handle!(arm_neon, mlirGetDialectHandle__arm_neon__);
    dialect_handle!(arm_sme, mlirGetDialectHandle__arm_sme__);
    dialect_handle!(r#async, mlirGetDialectHandle__async__, "async");
    dialect_handle!(bufferization, mlirGetDialectHandle__bufferization__);
    dialect_handle!(cf, mlirGetDialectHandle__cf__);
    dialect_handle!(complex, mlirGetDialectHandle__complex__);
    dialect_handle!(dlti, mlirGetDialectHandle__dlti__);
    dialect_handle!(emitc, mlirGetDialectHandle__emitc__);
    dialect_handle!(func, mlirGetDialectHandle__func__);
    dialect_handle!(gpu, mlirGetDialectHandle__gpu__);
    dialect_handle!(index, mlirGetDialectHandle__index__);
    dialect_handle!(irdl, mlirGetDialectHandle__irdl__);
    dialect_handle!(linalg, mlirGetDialectHandle__linalg__);
    dialect_handle!(llvm, mlirGetDialectHandle__llvm__);
    dialect_handle!(math, mlirGetDialectHandle__math__);
    dialect_handle!(memref, mlirGetDialectHandle__memref__);
    dialect_handle!(ml_program, mlirGetDialectHandle__ml_program__);
    dialect_handle!(mpi, mlirGetDialectHandle__mpi__);
    dialect_handle!(nvgpu, mlirGetDialectHandle__nvgpu__);
    dialect_handle!(nvvm, mlirGetDialectHandle__nvvm__);
    dialect_handle!(omp, mlirGetDialectHandle__omp__);
    dialect_handle!(pdl, mlirGetDialectHandle__pdl__);
    dialect_handle!(pdl_interp, mlirGetDialectHandle__pdl_interp__);
    dialect_handle!(ptr, mlirGetDialectHandle__ptr__);
    dialect_handle!(quant, mlirGetDialectHandle__quant__);
    dialect_handle!(rocdl, mlirGetDialectHandle__rocdl__);
    dialect_handle!(scf, mlirGetDialectHandle__scf__);
    dialect_handle!(shape, mlirGetDialectHandle__shape__);
    dialect_handle!(shard, mlirGetDialectHandle__shard__);
    dialect_handle!(smt, mlirGetDialectHandle__smt__);
    dialect_handle!(sparse_tensor, mlirGetDialectHandle__sparse_tensor__);
    dialect_handle!(spirv, mlirGetDialectHandle__spirv__);
    dialect_handle!(tensor, mlirGetDialectHandle__tensor__);
    dialect_handle!(tosa, mlirGetDialectHandle__tosa__);
    dialect_handle!(transform, mlirGetDialectHandle__transform__);
    dialect_handle!(ub, mlirGetDialectHandle__ub__);
    dialect_handle!(vcix, mlirGetDialectHandle__vcix__);
    dialect_handle!(vector, mlirGetDialectHandle__vector__);
    dialect_handle!(wasmssa, mlirGetDialectHandle__wasmssa__);
    dialect_handle!(x86, mlirGetDialectHandle__x86__);
    dialect_handle!(xegpu, mlirGetDialectHandle__xegpu__);
    dialect_handle!(xevm, mlirGetDialectHandle__xevm__);

    /// Returns a namespace.
    pub fn namespace(&self) -> StringRef<'_> {
        unsafe { StringRef::from_raw(mlirDialectHandleGetNamespace(self.raw)) }
    }

    /// Inserts a dialect into a dialect registry.
    pub fn insert_dialect(&self, registry: &DialectRegistry) {
        unsafe { mlirDialectHandleInsertDialect(self.raw, registry.to_raw()) }
    }

    /// Loads a dialect into a context.
    pub fn load_dialect<'c>(&self, context: &'c Context) -> Dialect<'c> {
        unsafe { Dialect::from_raw(mlirDialectHandleLoadDialect(self.raw, context.to_raw())) }
    }

    /// Registers a dialect into a context.
    pub fn register_dialect(&self, context: &Context) {
        unsafe { mlirDialectHandleRegisterDialect(self.raw, context.to_raw()) }
    }

    /// Creates a dialect handle from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub const unsafe fn from_raw(handle: MlirDialectHandle) -> Self {
        Self { raw: handle }
    }

    /// Converts a dialect handle into a raw object.
    pub const fn to_raw(self) -> MlirDialectHandle {
        self.raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn func() {
        DialectHandle::func();
    }

    #[test]
    fn llvm() {
        DialectHandle::llvm();
    }

    #[test]
    fn namespace() {
        assert_eq!(DialectHandle::func().namespace().as_str(), Ok("func"));
    }

    #[test]
    fn insert_dialect() {
        let registry = DialectRegistry::new();

        DialectHandle::func().insert_dialect(&registry);
    }

    #[test]
    fn load_dialect() {
        let context = Context::new();

        DialectHandle::func().load_dialect(&context);
    }

    #[test]
    fn register_dialect() {
        let context = Context::new();

        DialectHandle::func().register_dialect(&context);
    }
}
