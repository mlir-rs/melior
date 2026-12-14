use super::{Type, Value};
use crate::{
    ContextRef,
    ir::{Location, OperationRef, TypeLike, operation::OperationOperand},
};
use core::iter::successors;
use mlir_sys::{
    MlirValue, mlirValueDump, mlirValueEqual, mlirValueGetContext, mlirValueGetFirstUse,
    mlirValueGetLocation, mlirValueGetType, mlirValueIsABlockArgument, mlirValueIsAOpResult,
    mlirValueReplaceAllUsesExcept, mlirValueReplaceAllUsesOfWith, mlirValueSetType,
};

/// A trait for value-like types.
pub trait ValueLike<'c> {
    /// Converts a value into a raw value.
    fn to_raw(&self) -> MlirValue;

    /// Returns a type.
    fn r#type(&self) -> Type<'c> {
        unsafe { Type::from_raw(mlirValueGetType(self.to_raw())) }
    }

    /// Sets the type of a value.
    fn set_type(&self, r#type: Type<'c>) {
        unsafe { mlirValueSetType(self.to_raw(), r#type.to_raw()) }
    }

    /// Returns the context that owns this value.
    fn context(&self) -> ContextRef<'c> {
        unsafe { ContextRef::from_raw(mlirValueGetContext(self.to_raw())) }
    }

    /// Returns the location of this value.
    fn location(&self) -> Location<'c> {
        unsafe { Location::from_raw(mlirValueGetLocation(self.to_raw())) }
    }

    // TODO: expose mlirValuePrintAsOperand once MlirAsmState is available.

    /// Returns the first use of the value, if any.
    ///
    /// # Safety
    ///
    /// The requirements of [`OperationOperand`] must hold for all uses.
    unsafe fn first_use(&self) -> Option<OperationOperand<'c, '_>> {
        unsafe { OperationOperand::from_option_raw(mlirValueGetFirstUse(self.to_raw())) }
    }

    /// Returns all uses of the value, one per operand.
    ///
    /// # Safety
    ///
    /// The requirements of [`OperationOperand`] must hold while using the
    /// iterator, its items or any references derived from them.
    unsafe fn uses<'a>(&'a self) -> impl Iterator<Item = OperationOperand<'c, 'a>>
    where
        'c: 'a,
        Self: Sized,
    {
        successors(unsafe { self.first_use() }, OperationOperand::next_use)
    }

    /// Replaces all uses of the value with another value.
    ///
    /// # Safety
    ///
    /// The replacement must have the same type and context and be valid at
    /// every replaced use. It must outlive those uses and all references
    /// derived from them.
    unsafe fn replace_all_uses_with(&self, replacement: Value<'c, '_>) {
        unsafe { self.replace_all_uses_except(replacement, &[]) }
    }

    /// Replaces all uses of the value except those in the given operations.
    ///
    /// # Safety
    ///
    /// The replacement must have the same type and context and be valid at
    /// every replaced use. It must outlive those uses and all references
    /// derived from them.
    unsafe fn replace_all_uses_except(
        &self,
        replacement: Value<'c, '_>,
        exceptions: &[OperationRef<'c, '_>],
    ) {
        let value = self.to_raw();

        // MLIR cannot replace a value with itself.
        if unsafe { mlirValueEqual(value, replacement.to_raw()) } {
            return;
        }

        unsafe {
            if exceptions.is_empty() {
                mlirValueReplaceAllUsesOfWith(value, replacement.to_raw())
            } else {
                // MLIR only reads the exceptions despite the mutable pointer.
                mlirValueReplaceAllUsesExcept(
                    value,
                    replacement.to_raw(),
                    exceptions.len() as isize,
                    exceptions.as_ptr().cast_mut().cast(),
                )
            }
        }
    }

    /// Returns `true` if a value is a block argument.
    fn is_block_argument(&self) -> bool {
        unsafe { mlirValueIsABlockArgument(self.to_raw()) }
    }

    /// Returns `true` if a value is an operation result.
    fn is_operation_result(&self) -> bool {
        unsafe { mlirValueIsAOpResult(self.to_raw()) }
    }

    /// Dumps a value.
    fn dump(&self) {
        unsafe { mlirValueDump(self.to_raw()) }
    }
}
