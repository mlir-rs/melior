use super::{BlockRef, Location, Operation, OperationRef, operation::OperationRefMut};
use crate::{
    context::{Context, ContextRef},
    string_ref::StringRef,
};
use alloc::ffi::CString;
use core::{
    cell::Cell,
    hash::{Hash, Hasher},
    marker::PhantomData,
    mem::forget,
};
use mlir_sys::{
    MlirModule, mlirModuleCreateEmpty, mlirModuleCreateParse, mlirModuleCreateParseFromFile,
    mlirModuleDestroy, mlirModuleEqual, mlirModuleFromOperation, mlirModuleGetBody,
    mlirModuleGetContext, mlirModuleGetOperation,
};
use std::path::Path;

/// A module.
#[derive(Debug)]
pub struct Module<'c> {
    raw: MlirModule,
    _context: PhantomData<Cell<&'c Context>>,
}

impl<'c> Module<'c> {
    /// Creates a module.
    pub fn new(location: Location<'c>) -> Self {
        unsafe { Self::from_raw(mlirModuleCreateEmpty(location.to_raw())) }
    }

    /// Parses a module.
    ///
    /// On malformed sources, the MLIR parser can read memory out of bounds or
    /// crash, and so can uses of the objects it creates. Untrusted sources must
    /// not be parsed.
    pub fn parse(context: &'c Context, source: &str) -> Option<Self> {
        // TODO Use a string not null-terminated.
        // Somehow, we still need a null-terminated string for a source.
        let source = CString::new(source).unwrap();
        let source = StringRef::from_c_str(&source);

        unsafe { Self::from_option_raw(mlirModuleCreateParse(context.to_raw(), source.to_raw())) }
    }

    /// Parses a module from a file, or standard input if the path is `"-"`.
    ///
    /// Returns `None` if the path is not valid UTF-8, contains a NUL byte,
    /// or the input cannot be read or parsed.
    ///
    /// On malformed sources, the MLIR parser can read memory out of bounds or
    /// crash, and so can uses of the objects it creates. Untrusted sources must
    /// not be parsed.
    pub fn parse_from_file(context: &'c Context, path: &Path) -> Option<Self> {
        let path = CString::new(path.to_str()?).ok()?;
        let path = StringRef::from_c_str(&path);

        unsafe {
            Self::from_option_raw(mlirModuleCreateParseFromFile(
                context.to_raw(),
                path.to_raw(),
            ))
        }
    }

    /// Converts a module into an operation.
    pub fn as_operation(&self) -> OperationRef<'c, '_> {
        unsafe { OperationRef::from_raw(mlirModuleGetOperation(self.raw)) }
    }

    /// Converts a module into a mutable operation.
    pub fn as_operation_mut(&mut self) -> OperationRefMut<'c, '_> {
        unsafe { OperationRefMut::from_raw(mlirModuleGetOperation(self.raw)) }
    }

    /// Returns a context.
    pub fn context(&self) -> ContextRef<'c> {
        unsafe { ContextRef::from_raw(mlirModuleGetContext(self.raw)) }
    }

    /// Returns a block of a module body.
    pub fn body(&self) -> BlockRef<'c, '_> {
        unsafe { BlockRef::from_raw(mlirModuleGetBody(self.raw)) }
    }

    /// Creates a module from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_raw(raw: MlirModule) -> Self {
        Self {
            raw,
            _context: Default::default(),
        }
    }

    /// Creates an optional module from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_option_raw(raw: MlirModule) -> Option<Self> {
        if raw.ptr.is_null() {
            None
        } else {
            Some(unsafe { Self::from_raw(raw) })
        }
    }

    /// Converts a module into a raw object.
    pub const fn to_raw(&self) -> MlirModule {
        self.raw
    }
}

impl<'c> TryFrom<Operation<'c>> for Module<'c> {
    type Error = Operation<'c>;

    fn try_from(operation: Operation<'c>) -> Result<Self, Self::Error> {
        if let Some(module) =
            unsafe { Self::from_option_raw(mlirModuleFromOperation(operation.to_raw())) }
        {
            forget(operation);

            Ok(module)
        } else {
            Err(operation)
        }
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        unsafe { mlirModuleDestroy(self.raw) };
    }
}

impl PartialEq for Module<'_> {
    fn eq(&self, other: &Self) -> bool {
        unsafe { mlirModuleEqual(self.raw, other.raw) }
    }
}

impl Eq for Module<'_> {}

impl Hash for Module<'_> {
    fn hash<H: Hasher>(&self, hasher: &mut H) {
        self.raw.ptr.hash(hasher);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{
            Block, Identifier, Region, RegionLike,
            attribute::StringAttribute,
            operation::{OperationBuilder, OperationLike, OperationMutLike},
        },
        test::create_test_context,
    };
    use core::hash::BuildHasher;
    use std::hash::RandomState;

    #[test]
    fn new() {
        Module::new(Location::new(&Context::new(), "foo", 42, 42));
    }

    #[test]
    fn context() {
        Module::new(Location::new(&Context::new(), "foo", 42, 42)).context();
    }

    #[test]
    fn parse() {
        assert!(Module::parse(&Context::new(), "module{}").is_some());
    }

    #[test]
    fn parse_none() {
        assert!(Module::parse(&Context::new(), "module{").is_none());
    }

    #[test]
    fn parse_from_file() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), "module @loaded {}").unwrap();

        let context = Context::new();
        let module = Module::parse_from_file(&context, file.path()).unwrap();

        assert!(module.as_operation().verify());
        assert!(module.as_operation().to_string().contains("@loaded"));
    }

    #[test]
    fn parse_from_file_none() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), "module{").unwrap();

        assert!(Module::parse_from_file(&Context::new(), file.path()).is_none());
    }

    #[test]
    fn parse_from_file_missing() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("missing.mlir");

        assert!(Module::parse_from_file(&Context::new(), &path).is_none());
    }

    #[test]
    fn parse_from_file_nul() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("module"), "module {}").unwrap();

        assert!(
            Module::parse_from_file(&Context::new(), &directory.path().join("module\0.mlir"))
                .is_none()
        );
    }

    #[test]
    fn try_from_operation() {
        let context = create_test_context();

        let region = Region::new();
        region.append_block(Block::new(&[], &[]).unwrap());

        let module = Module::try_from(
            OperationBuilder::new("builtin.module", Location::unknown(&context))
                .add_regions([region])
                .build()
                .unwrap(),
        )
        .unwrap();

        assert!(module.as_operation().verify());
        assert_eq!(module.as_operation().to_string(), "module {\n}\n")
    }

    #[test]
    fn try_from_operation_fail() {
        let context = create_test_context();

        assert_eq!(
            Module::try_from(
                OperationBuilder::new("func.func", Location::unknown(&context))
                    .build()
                    .unwrap()
            )
            .unwrap_err()
            .name(),
            Identifier::new(&context, "func.func")
        );
    }

    #[test]
    fn equal() {
        let context = Context::new();
        let module = Module::new(Location::unknown(&context));

        assert_eq!(module, module);
    }

    #[test]
    fn not_equal() {
        let context = Context::new();

        assert_ne!(
            Module::new(Location::unknown(&context)),
            Module::new(Location::unknown(&context))
        );
    }

    #[test]
    fn hash() {
        let context = create_test_context();
        let mut module = Module::new(Location::unknown(&context));
        let state = RandomState::new();
        let hash = state.hash_one(&module);

        module
            .as_operation_mut()
            .set_attribute("sym_name", StringAttribute::new(&context, "foo").into());

        assert_eq!(state.hash_one(&module), hash);
    }

    #[test]
    fn set_attribute() {
        let context = create_test_context();

        let mut module = Module::new(Location::unknown(&context));

        module
            .as_operation_mut()
            .set_attribute("sym_name", StringAttribute::new(&context, "foo").into());

        assert!(module.as_operation().verify());
    }
}
