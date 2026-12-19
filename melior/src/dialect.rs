//! Dialect handles, instances, and registry.

#[macro_use]
mod r#macro;
pub mod amdgpu;
pub mod arith;
pub mod cf;
pub mod complex;
pub mod emitc;
pub mod func;
pub mod gpu;
mod handle;
pub mod index;
pub mod llvm;
pub mod memref;
pub mod nvgpu;
pub mod pdl;
pub mod quant;
mod registry;
pub mod scf;
pub mod smt;
pub mod sparse_tensor;
pub mod transform;

pub use self::{handle::DialectHandle, registry::DialectRegistry};
use crate::{
    context::{Context, ContextRef},
    string_ref::StringRef,
};
use core::{marker::PhantomData, str::Utf8Error};
use mlir_sys::{
    MlirDialect, mlirDialectEqual, mlirDialectGetContext, mlirDialectGetNamespace,
    mlirDialectIsAExtensibleDialect,
};

#[cfg(feature = "ods-dialects")]
pub mod ods;

/// A dialect.
#[derive(Clone, Copy, Debug)]
pub struct Dialect<'c> {
    raw: MlirDialect,
    _context: PhantomData<&'c Context>,
}

impl<'c> Dialect<'c> {
    /// Returns a context.
    pub fn context(&self) -> ContextRef<'c> {
        unsafe { ContextRef::from_raw(mlirDialectGetContext(self.raw)) }
    }

    /// Returns a namespace.
    pub fn namespace(&self) -> Result<&'c str, Utf8Error> {
        unsafe { StringRef::from_raw(mlirDialectGetNamespace(self.raw)) }.as_str()
    }

    /// Returns `true` if a dialect is extensible.
    pub fn is_extensible(&self) -> bool {
        unsafe { mlirDialectIsAExtensibleDialect(self.raw) }
    }

    pub(crate) fn is_valid_namespace(namespace: &str) -> bool {
        namespace.starts_with(|character: char| character.is_ascii_alphabetic() || character == '_')
            && namespace.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '_' | '$')
            })
    }

    /// Creates a dialect from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_raw(dialect: MlirDialect) -> Self {
        Self {
            raw: dialect,
            _context: Default::default(),
        }
    }
}

impl PartialEq for Dialect<'_> {
    fn eq(&self, other: &Self) -> bool {
        unsafe { mlirDialectEqual(self.raw, other.raw) }
    }
}

impl Eq for Dialect<'_> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ir::Module, utility::load_irdl_dialects};

    #[test]
    fn namespace() {
        let context = Context::new();

        assert_eq!(
            DialectHandle::llvm()
                .load_dialect(&context)
                .namespace()
                .unwrap(),
            "llvm"
        );
    }

    #[test]
    fn namespace_outliving_dialect() {
        let context = Context::new();
        let namespace = {
            let dialect = DialectHandle::llvm().load_dialect(&context);

            dialect.namespace()
        };

        assert_eq!(namespace, Ok("llvm"));
    }

    #[test]
    fn is_extensible() {
        let registry = DialectRegistry::new();
        DialectHandle::irdl().insert_dialect(&registry);
        let context = Context::new();
        context.append_dialect_registry(&registry);

        assert!(load_irdl_dialects(
            &Module::parse(&context, "irdl.dialect @foo { irdl.operation @bar {} }").unwrap()
        ));
        assert!(context.get_or_load_dialect("foo").is_extensible());
    }

    #[test]
    fn is_not_extensible() {
        let context = Context::new();

        assert!(!DialectHandle::func().load_dialect(&context).is_extensible());
    }

    #[test]
    fn equal() {
        let context = Context::new();

        assert_eq!(
            DialectHandle::func().load_dialect(&context),
            DialectHandle::func().load_dialect(&context)
        );
    }

    #[test]
    fn not_equal() {
        let context = Context::new();

        assert_ne!(
            DialectHandle::func().load_dialect(&context),
            DialectHandle::llvm().load_dialect(&context)
        );
    }
}
