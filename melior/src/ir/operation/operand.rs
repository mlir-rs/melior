use super::{Operation, OperationRef};
use crate::ir::Value;
use core::marker::PhantomData;
use mlir_sys::{
    MlirOpOperand, mlirOpOperandGetNextUse, mlirOpOperandGetOperandNumber, mlirOpOperandGetOwner,
    mlirOpOperandGetValue, mlirOpOperandIsNull,
};

/// An operation operand representing a single use of a value.
///
/// Following uses can reach other operations. Keep the value, all its users
/// and their operand storage alive and the use list unchanged while using
/// the operand or any references derived from it.
#[derive(Clone, Copy, Debug)]
pub struct OperationOperand<'c, 'a> {
    raw: MlirOpOperand,
    _owner: PhantomData<&'a Operation<'c>>,
}

impl<'c, 'a> OperationOperand<'c, 'a> {
    /// Returns a value.
    pub fn value(&self) -> Value<'c, 'a> {
        unsafe { Value::from_raw(mlirOpOperandGetValue(self.raw)) }
    }

    /// Returns an owner operation.
    pub fn owner(&self) -> OperationRef<'c, 'a> {
        unsafe { OperationRef::from_raw(mlirOpOperandGetOwner(self.raw)) }
    }

    /// Returns an operand number.
    pub fn operand_number(&self) -> usize {
        unsafe { mlirOpOperandGetOperandNumber(self.raw) as usize }
    }

    /// Returns the next use of the value, if any.
    pub fn next_use(&self) -> Option<Self> {
        unsafe { Self::from_option_raw(mlirOpOperandGetNextUse(self.raw)) }
    }

    /// Creates an operation operand from a raw object.
    ///
    /// # Safety
    ///
    /// The raw operand must be valid and meet the requirements of
    /// [`OperationOperand`].
    pub unsafe fn from_raw(raw: MlirOpOperand) -> Self {
        Self {
            raw,
            _owner: Default::default(),
        }
    }

    /// Creates an optional operation operand from a raw object.
    ///
    /// # Safety
    ///
    /// A non-null operand must meet the requirements of [`Self::from_raw`].
    pub unsafe fn from_option_raw(raw: MlirOpOperand) -> Option<Self> {
        if unsafe { mlirOpOperandIsNull(raw) } {
            None
        } else {
            Some(unsafe { Self::from_raw(raw) })
        }
    }

    /// Converts an operation operand into a raw object.
    pub const fn to_raw(self) -> MlirOpOperand {
        self.raw
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        dialect::arith,
        ir::{Block, BlockLike, Location, Type, ValueLike, operation::OperationLike},
        test::create_test_context,
    };

    #[test]
    fn operand_use() {
        let context = create_test_context();
        let location = Location::unknown(&context);
        let block = Block::new(&[Type::index(&context); 2], &[location; 2]).unwrap();
        let left = block.argument(0).unwrap().into();
        let right = block.argument(1).unwrap().into();
        let operation = block.append_operation(arith::addi(left, right, location));
        let operand = unsafe { operation.operand_use(1) }.unwrap();

        assert_eq!(operand.value(), right);
        assert_eq!(operand.owner(), operation);
        assert_eq!(operand.operand_number(), 1);
        assert!(operand.next_use().is_none());
        assert_eq!(
            operand.to_raw().ptr,
            unsafe { right.first_use() }.unwrap().to_raw().ptr
        );
    }

    #[test]
    fn next_use() {
        let context = create_test_context();
        let location = Location::unknown(&context);
        let block = Block::new(&[Type::index(&context)], &[location]).unwrap();
        let value = block.argument(0).unwrap();
        let operation = block.append_operation(arith::addi(value.into(), value.into(), location));
        let first = unsafe { value.first_use() }.unwrap();
        let second = first.next_use().unwrap();

        assert_eq!(first.owner(), operation);
        assert_eq!(second.owner(), operation);
        assert_ne!(first.operand_number(), second.operand_number());
        assert!(second.next_use().is_none());
    }
}
