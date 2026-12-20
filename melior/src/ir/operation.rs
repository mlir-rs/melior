//! Operations and operation builders.

mod builder;
mod operand;
mod operation_like;
mod printing_flags;
mod result;

pub use self::{
    builder::OperationBuilder,
    operand::OperationOperand,
    operation_like::{OperationLike, OperationMutLike, WalkOrder, WalkResult},
    printing_flags::OperationPrintingFlags,
    result::OperationResult,
};
use crate::{
    Error,
    context::Context,
    string_ref::StringRef,
    utility::{collect_bytes_callback, print_callback, print_string_callback},
};
use alloc::ffi::CString;
use core::{
    cell::Cell,
    ffi::c_void,
    fmt::{Debug, Display, Formatter},
    marker::PhantomData,
    ops::Deref,
};
use core::{
    fmt,
    mem::{forget, transmute},
};
use mlir_sys::{
    MlirOperation, mlirOperationClone, mlirOperationCreateParse, mlirOperationDestroy,
    mlirOperationEqual, mlirOperationPrint,
};

/// An operation.
pub struct Operation<'c> {
    raw: MlirOperation,
    _context: PhantomData<Cell<&'c Context>>,
}

impl<'c> Operation<'c> {
    /// Parses an operation.
    ///
    /// Returns `None` if the source contains a NUL byte, cannot be parsed, or
    /// does not contain exactly one top-level operation. Operations without
    /// locations in the source get file locations with the source name.
    ///
    /// On malformed sources, the MLIR parser can read memory out of bounds or
    /// crash, and so can uses of the objects it creates. Untrusted sources must
    /// not be parsed.
    pub fn parse(context: &'c Context, source: &str, source_name: &str) -> Option<Self> {
        let source = CString::new(source).ok()?;
        let source = StringRef::from_c_str(&source);

        unsafe {
            Self::from_option_raw(mlirOperationCreateParse(
                context.to_raw(),
                source.to_raw(),
                StringRef::new(source_name).to_raw(),
            ))
        }
    }

    /// Creates an operation from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_raw(raw: MlirOperation) -> Self {
        Self {
            raw,
            _context: Default::default(),
        }
    }

    /// Creates an optional operation from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_option_raw(raw: MlirOperation) -> Option<Self> {
        if raw.ptr.is_null() {
            None
        } else {
            Some(unsafe { Self::from_raw(raw) })
        }
    }

    /// Converts an operation into a raw object.
    pub const fn to_raw(&self) -> MlirOperation {
        self.raw
    }

    /// Converts an operation into a raw object.
    pub const fn into_raw(self) -> MlirOperation {
        let operation = self.raw;

        forget(self);

        operation
    }
}

impl<'c: 'a, 'a> OperationLike<'c, 'a> for &'a Operation<'c> {
    fn to_raw(self) -> MlirOperation {
        self.raw
    }
}

impl<'c: 'a, 'a> OperationMutLike<'c, 'a> for Operation<'c> {
    fn to_raw(&self) -> MlirOperation {
        self.raw
    }
}

impl Clone for Operation<'_> {
    fn clone(&self) -> Self {
        unsafe { Self::from_raw(mlirOperationClone(self.raw)) }
    }
}

impl Drop for Operation<'_> {
    fn drop(&mut self) {
        unsafe { mlirOperationDestroy(self.raw) };
    }
}

impl PartialEq for Operation<'_> {
    fn eq(&self, other: &Self) -> bool {
        unsafe { mlirOperationEqual(self.raw, other.raw) }
    }
}

impl Eq for Operation<'_> {}

impl Display for Operation<'_> {
    fn fmt(&self, formatter: &mut Formatter) -> fmt::Result {
        let mut data = (formatter, Ok(()));

        unsafe {
            mlirOperationPrint(
                self.raw,
                Some(print_callback),
                &mut data as *mut _ as *mut c_void,
            );
        }

        data.1
    }
}

impl Debug for Operation<'_> {
    fn fmt(&self, formatter: &mut Formatter) -> fmt::Result {
        writeln!(formatter, "Operation(")?;
        Display::fmt(self, formatter)?;
        write!(formatter, ")")
    }
}

/// A reference to an operation.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct OperationRef<'c, 'a> {
    raw: MlirOperation,
    _reference: PhantomData<&'a Operation<'c>>,
}

impl<'c, 'a> OperationRef<'c, 'a> {
    /// Returns a result at a position.
    pub fn result(self, index: usize) -> Result<OperationResult<'c, 'a>, Error> {
        unsafe { self.to_ref() }.result(index)
    }

    /// Returns an operation.
    ///
    /// This function is different from `deref` because the correct lifetime is
    /// kept for the return type.
    ///
    /// # Safety
    ///
    /// The returned reference is safe to use only in the lifetime scope of the
    /// operation reference.
    pub unsafe fn to_ref(&self) -> &'a Operation<'c> {
        // As we can't deref OperationRef<'a> into `&'a Operation`, we forcibly cast its
        // lifetime here to extend it from the lifetime of `ObjectRef<'a>` itself into
        // `'a`.
        unsafe { transmute(self) }
    }

    /// Converts an operation reference into a raw object.
    pub const fn to_raw(self) -> MlirOperation {
        self.raw
    }

    /// Creates an operation reference from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_raw(raw: MlirOperation) -> Self {
        Self {
            raw,
            _reference: Default::default(),
        }
    }

    /// Creates an optional operation reference from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_option_raw(raw: MlirOperation) -> Option<Self> {
        if raw.ptr.is_null() {
            None
        } else {
            Some(unsafe { Self::from_raw(raw) })
        }
    }
}

impl<'c, 'a> OperationLike<'c, 'a> for OperationRef<'c, 'a> {
    fn to_raw(self) -> MlirOperation {
        self.raw
    }
}

impl<'c> Deref for OperationRef<'c, '_> {
    type Target = Operation<'c>;

    fn deref(&self) -> &Self::Target {
        unsafe { self.to_ref() }
    }
}

impl PartialEq for OperationRef<'_, '_> {
    fn eq(&self, other: &Self) -> bool {
        unsafe { mlirOperationEqual(self.raw, other.raw) }
    }
}

impl Eq for OperationRef<'_, '_> {}

impl Display for OperationRef<'_, '_> {
    fn fmt(&self, formatter: &mut Formatter) -> fmt::Result {
        Display::fmt(&**self, formatter)
    }
}

impl Debug for OperationRef<'_, '_> {
    fn fmt(&self, formatter: &mut Formatter) -> fmt::Result {
        Debug::fmt(&**self, formatter)
    }
}

/// A mutable reference to an operation.
pub struct OperationRefMut<'c, 'a> {
    raw: MlirOperation,
    _reference: PhantomData<&'a Operation<'c>>,
}

impl OperationRefMut<'_, '_> {
    /// Converts an operation reference into a raw object.
    pub const fn to_raw(&self) -> MlirOperation {
        self.raw
    }

    /// Creates an operation reference from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_raw(raw: MlirOperation) -> Self {
        Self {
            raw,
            _reference: Default::default(),
        }
    }

    /// Creates an optional operation reference from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_option_raw(raw: MlirOperation) -> Option<Self> {
        if raw.ptr.is_null() {
            None
        } else {
            Some(unsafe { Self::from_raw(raw) })
        }
    }
}

impl<'c, 'a> OperationMutLike<'c, 'a> for OperationRefMut<'c, 'a> {
    fn to_raw(&self) -> MlirOperation {
        self.raw
    }
}

impl<'c> Deref for OperationRefMut<'c, '_> {
    type Target = Operation<'c>;

    fn deref(&self) -> &Self::Target {
        unsafe { transmute(self) }
    }
}

impl PartialEq for OperationRefMut<'_, '_> {
    fn eq(&self, other: &Self) -> bool {
        unsafe { mlirOperationEqual(self.raw, other.raw) }
    }
}

impl Eq for OperationRefMut<'_, '_> {}

impl Display for OperationRefMut<'_, '_> {
    fn fmt(&self, formatter: &mut Formatter) -> fmt::Result {
        Display::fmt(&**self, formatter)
    }
}

impl Debug for OperationRefMut<'_, '_> {
    fn fmt(&self, formatter: &mut Formatter) -> fmt::Result {
        Debug::fmt(&**self, formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        context::Context,
        ir::{
            Attribute, Block, BlockLike, Identifier, Location, Module, Region, RegionLike, Type,
            Value, attribute::StringAttribute,
        },
        test::create_test_context,
    };
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    // -----------------------------------------------------------------------
    // OperationLike new methods
    // -----------------------------------------------------------------------

    #[test]
    fn type_id_registered_op() {
        let context = create_test_context();
        let location = Location::unknown(&context);
        // arith.constant is a registered op and should have a TypeId.
        let operation = OperationBuilder::new("arith.constant", location)
            .add_results(&[Type::index(&context)])
            .add_attributes(&[(
                Identifier::new(&context, "value"),
                crate::ir::Attribute::parse(&context, "0 : index").unwrap(),
            )])
            .build()
            .unwrap();
        assert!(operation.type_id().is_some());
    }

    #[test]
    fn type_id_unregistered_op() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let location = Location::unknown(&context);
        // An unregistered op has no TypeId.
        let operation = OperationBuilder::new("foo.unregistered", location)
            .build()
            .unwrap();
        assert!(operation.type_id().is_none());
    }

    #[test]
    fn first_region_present() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let operation = OperationBuilder::new("foo", Location::unknown(&context))
            .add_regions([Region::new()])
            .build()
            .unwrap();
        assert!(operation.first_region().is_some());
    }

    #[test]
    fn first_region_absent() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let operation = OperationBuilder::new("foo", Location::unknown(&context))
            .build()
            .unwrap();
        assert!(operation.first_region().is_none());
    }

    #[test]
    fn discardable_attribute_count_and_at() {
        let context = create_test_context();
        let location = Location::unknown(&context);
        // arith.constant supports discardable attrs (any unregistered attribute).
        let mut operation = OperationBuilder::new("arith.constant", location)
            .add_results(&[Type::index(&context)])
            .add_attributes(&[(
                Identifier::new(&context, "value"),
                crate::ir::Attribute::parse(&context, "0 : index").unwrap(),
            )])
            .build()
            .unwrap();

        assert_eq!(operation.discardable_attribute_count(), 0);

        operation
            .set_discardable_attribute("my_tag", StringAttribute::new(&context, "hello").into());

        assert_eq!(operation.discardable_attribute_count(), 1);
        let (name, attr) = operation.discardable_attribute_at(0).unwrap();
        assert_eq!(name, Identifier::new(&context, "my_tag"));
        assert_eq!(attr.to_string(), "\"hello\"");
    }

    #[test]
    fn discardable_attribute_at_out_of_bounds() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let operation = OperationBuilder::new("foo", Location::unknown(&context))
            .build()
            .unwrap();
        assert!(operation.discardable_attribute_at(0).is_err());
    }

    #[test]
    fn discardable_attribute_by_name() {
        let context = create_test_context();
        let location = Location::unknown(&context);
        let mut operation = OperationBuilder::new("arith.constant", location)
            .add_results(&[Type::index(&context)])
            .add_attributes(&[(
                Identifier::new(&context, "value"),
                crate::ir::Attribute::parse(&context, "0 : index").unwrap(),
            )])
            .build()
            .unwrap();

        assert!(operation.discardable_attribute("my_tag").is_err());

        operation
            .set_discardable_attribute("my_tag", StringAttribute::new(&context, "world").into());

        assert_eq!(
            operation
                .discardable_attribute("my_tag")
                .unwrap()
                .to_string(),
            "\"world\""
        );
    }

    #[test]
    fn remove_discardable_attribute() {
        let context = create_test_context();
        let location = Location::unknown(&context);
        let mut operation = OperationBuilder::new("arith.constant", location)
            .add_results(&[Type::index(&context)])
            .add_attributes(&[(
                Identifier::new(&context, "value"),
                crate::ir::Attribute::parse(&context, "0 : index").unwrap(),
            )])
            .build()
            .unwrap();

        operation.set_discardable_attribute("my_tag", StringAttribute::new(&context, "val").into());
        assert_eq!(operation.discardable_attribute_count(), 1);

        assert!(operation.remove_discardable_attribute("my_tag").is_ok());
        assert_eq!(operation.discardable_attribute_count(), 0);

        assert!(operation.remove_discardable_attribute("my_tag").is_err());
    }

    #[test]
    fn has_inherent_attribute() {
        let context = create_test_context();
        let location = Location::unknown(&context);
        // arith.constant has an inherent "value" attribute.
        let operation = OperationBuilder::new("arith.constant", location)
            .add_results(&[Type::index(&context)])
            .add_attributes(&[(
                Identifier::new(&context, "value"),
                crate::ir::Attribute::parse(&context, "0 : index").unwrap(),
            )])
            .build()
            .unwrap();

        assert!(operation.has_inherent_attribute("value"));
        assert!(!operation.has_inherent_attribute("nonexistent"));
    }

    #[test]
    fn inherent_attribute_by_name() {
        let context = create_test_context();
        let location = Location::unknown(&context);
        let operation = OperationBuilder::new("arith.constant", location)
            .add_results(&[Type::index(&context)])
            .add_attributes(&[(
                Identifier::new(&context, "value"),
                crate::ir::Attribute::parse(&context, "0 : index").unwrap(),
            )])
            .build()
            .unwrap();

        assert!(operation.inherent_attribute("value").is_ok());
        assert!(operation.inherent_attribute("nonexistent").is_err());
    }

    // -----------------------------------------------------------------------
    // OperationMutLike new methods
    // -----------------------------------------------------------------------

    #[test]
    fn set_operand() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let location = Location::unknown(&context);
        let index_type = Type::index(&context);

        let block = Block::new(&[index_type, index_type], &[location, location]).unwrap();
        let arg0: Value = block.argument(0).unwrap().into();
        let arg1: Value = block.argument(1).unwrap().into();

        block.append_operation(
            OperationBuilder::new("foo", location)
                .add_operands(&[arg0])
                .build()
                .unwrap(),
        );

        // Use first_operation_mut to get a mutable reference.
        let mut op_ref = block.first_operation_mut().unwrap();
        op_ref.set_operand(0, arg1).unwrap();
        assert_eq!(op_ref.operand(0).unwrap(), arg1);
    }

    #[test]
    fn fail_to_set_operand_out_of_bounds() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let location = Location::unknown(&context);
        let block = Block::new(&[Type::index(&context)], &[location]).unwrap();
        let mut operation = OperationBuilder::new("foo", location)
            .add_operands(&[block.argument(0).unwrap().into()])
            .build()
            .unwrap();

        assert_eq!(
            operation.set_operand(1, block.argument(0).unwrap().into()),
            Err(Error::PositionOutOfBounds {
                name: "operation operand",
                value: operation.to_string(),
                index: 1,
            })
        );
    }

    #[test]
    fn fail_to_set_successor_out_of_bounds() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let mut operation = OperationBuilder::new("foo", Location::unknown(&context))
            .build()
            .unwrap();

        assert_eq!(
            unsafe { operation.set_successor(0, &Block::new(&[], &[]).unwrap()) },
            Err(Error::PositionOutOfBounds {
                name: "successor",
                value: operation.to_string(),
                index: 0,
            })
        );
    }

    #[test]
    fn set_operands() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let location = Location::unknown(&context);
        let index_type = Type::index(&context);

        let block = Block::new(&[index_type, index_type], &[location, location]).unwrap();
        let arg0: Value = block.argument(0).unwrap().into();
        let arg1: Value = block.argument(1).unwrap().into();

        block.append_operation(
            OperationBuilder::new("foo", location)
                .add_operands(&[arg0])
                .build()
                .unwrap(),
        );

        let mut op_ref = block.first_operation_mut().unwrap();
        // Replace all operands.
        op_ref.set_operands(&[arg1, arg0]);
        assert_eq!(op_ref.operand_count(), 2);
        assert_eq!(op_ref.operand(0).unwrap(), arg1);
        assert_eq!(op_ref.operand(1).unwrap(), arg0);
    }

    #[test]
    fn set_inherent_attribute() {
        let context = create_test_context();
        let location = Location::unknown(&context);
        let mut operation = OperationBuilder::new("arith.constant", location)
            .add_results(&[Type::index(&context)])
            .add_attributes(&[(
                Identifier::new(&context, "value"),
                crate::ir::Attribute::parse(&context, "0 : index").unwrap(),
            )])
            .build()
            .unwrap();

        operation.set_inherent_attribute(
            "value",
            crate::ir::Attribute::parse(&context, "1 : index").unwrap(),
        );
        assert_eq!(
            operation.inherent_attribute("value").unwrap().to_string(),
            "1 : index"
        );
    }

    #[test]
    fn move_after() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let location = Location::unknown(&context);
        let block = Block::new(&[], &[]).unwrap();

        block.append_operation(OperationBuilder::new("first", location).build().unwrap());
        let second =
            block.append_operation(OperationBuilder::new("second", location).build().unwrap());

        // "first" should be before "second" initially.
        assert_eq!(
            block.first_operation().unwrap().name(),
            Identifier::new(&context, "first")
        );

        // Move "first" after "second" — now "second" becomes first.
        block.first_operation_mut().unwrap().move_after(second);

        assert_eq!(
            block.first_operation().unwrap().name(),
            Identifier::new(&context, "second")
        );
    }

    #[test]
    fn move_before() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let location = Location::unknown(&context);
        let block = Block::new(&[], &[]).unwrap();

        let first =
            block.append_operation(OperationBuilder::new("first", location).build().unwrap());
        block.append_operation(OperationBuilder::new("second", location).build().unwrap());

        // "first" should be before "second" initially.
        // Move "second" before "first" — "second" becomes first.
        block
            .first_operation_mut()
            .unwrap()
            .next_in_block_mut()
            .unwrap()
            .move_before(first);

        assert_eq!(
            block.first_operation().unwrap().name(),
            Identifier::new(&context, "second")
        );
    }

    #[test]
    fn new() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        OperationBuilder::new("foo", Location::unknown(&context))
            .build()
            .unwrap();
    }

    #[test]
    fn parse() {
        let context = create_test_context();

        assert_eq!(
            Operation::parse(&context, "func.func private @foo()", "foo.mlir")
                .unwrap()
                .to_string(),
            "func.func private @foo()\n"
        );
    }

    #[test]
    fn parse_with_source_name() {
        let context = create_test_context();

        assert_eq!(
            Operation::parse(&context, "func.func private @foo()", "foo.mlir")
                .unwrap()
                .location(),
            Location::new(&context, "foo.mlir", 1, 1)
        );
    }

    #[test]
    fn parse_without_reading_beyond_source() {
        let context = create_test_context();

        assert_eq!(
            Operation::parse(
                &context,
                "func.func private @foo() -> i3264"
                    .strip_suffix("64")
                    .unwrap(),
                "foo.mlir"
            )
            .unwrap()
            .to_string(),
            "func.func private @foo() -> i32\n"
        );
    }

    #[test]
    fn fail_to_parse_empty_source() {
        assert!(Operation::parse(&create_test_context(), "", "foo.mlir").is_none());
    }

    #[test]
    fn fail_to_parse_invalid_syntax() {
        assert!(Operation::parse(&create_test_context(), "func.func", "foo.mlir").is_none());
    }

    #[test]
    fn fail_to_parse_two_operations() {
        assert!(
            Operation::parse(
                &create_test_context(),
                "func.func private @foo()\nfunc.func private @bar()",
                "foo.mlir"
            )
            .is_none()
        );
    }

    #[test]
    fn fail_to_parse_invalid_operation() {
        assert!(Operation::parse(&create_test_context(), "func.return", "foo.mlir").is_none());
    }

    #[test]
    fn fail_to_parse_source_with_nul_byte() {
        assert!(
            Operation::parse(
                &create_test_context(),
                "func.func private @foo()\0",
                "foo.mlir"
            )
            .is_none()
        );
    }

    #[test]
    fn name() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OperationBuilder::new("foo", Location::unknown(&context),)
                .build()
                .unwrap()
                .name(),
            Identifier::new(&context, "foo")
        );
    }

    #[test]
    fn block() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let block = Block::new(&[], &[]).unwrap();
        let operation = block.append_operation(
            OperationBuilder::new("foo", Location::unknown(&context))
                .build()
                .unwrap(),
        );

        assert_eq!(operation.block().as_deref(), Some(&block));
    }

    #[test]
    fn block_none() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        assert_eq!(
            OperationBuilder::new("foo", Location::unknown(&context))
                .build()
                .unwrap()
                .block(),
            None
        );
    }

    #[test]
    fn result_error() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        assert_eq!(
            OperationBuilder::new("foo", Location::unknown(&context))
                .build()
                .unwrap()
                .result(0)
                .unwrap_err(),
            Error::PositionOutOfBounds {
                name: "operation result",
                value: "\"foo\"() : () -> ()\n".into(),
                index: 0
            }
        );
    }

    #[test]
    fn region_none() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        assert_eq!(
            OperationBuilder::new("foo", Location::unknown(&context),)
                .build()
                .unwrap()
                .region(0),
            Err(Error::PositionOutOfBounds {
                name: "region",
                value: "\"foo\"() : () -> ()\n".into(),
                index: 0
            })
        );
    }

    #[test]
    fn operands() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let location = Location::unknown(&context);
        let r#type = Type::index(&context);
        let block = Block::new(&[r#type], &[location]).unwrap();
        let argument: Value = block.argument(0).unwrap().into();

        let operands = vec![argument, argument, argument];
        let operation = OperationBuilder::new("foo", Location::unknown(&context))
            .add_operands(&operands)
            .build()
            .unwrap();

        assert_eq!(
            operation.operands().skip(1).collect::<Vec<_>>(),
            vec![argument, argument]
        );
    }

    #[test]
    fn operation_operand() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let location = Location::unknown(&context);
        let block = Block::new(&[Type::index(&context); 2], &[location; 2]).unwrap();
        let operation = OperationBuilder::new("foo", location)
            .add_operands(&[
                block.argument(0).unwrap().into(),
                block.argument(1).unwrap().into(),
            ])
            .build()
            .unwrap();
        let operand = unsafe { operation.operation_operand(1) }.unwrap();

        assert_eq!(operand.value(), block.argument(1).unwrap().into());
        assert_eq!(operand.operand_number(), 1);
    }

    #[test]
    fn fail_to_get_operation_operand_out_of_bounds() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let location = Location::unknown(&context);
        let block = Block::new(&[Type::index(&context)], &[location]).unwrap();
        let operation = OperationBuilder::new("foo", location)
            .add_operands(&[block.argument(0).unwrap().into()])
            .build()
            .unwrap();

        assert_eq!(
            unsafe { operation.operation_operand(1) }.unwrap_err(),
            Error::PositionOutOfBounds {
                name: "operation operand",
                value: operation.to_string(),
                index: 1,
            }
        );
    }

    #[test]
    fn regions() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let operation = OperationBuilder::new("foo", Location::unknown(&context))
            .add_regions([Region::new()])
            .build()
            .unwrap();

        assert_eq!(
            operation.regions().collect::<Vec<_>>(),
            vec![operation.region(0).unwrap()]
        );
    }

    #[test]
    fn location() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let location = Location::new(&context, "test", 1, 1);

        let operation = OperationBuilder::new("foo", location)
            .add_regions([Region::new()])
            .build()
            .unwrap();

        assert_eq!(operation.location(), location);
    }

    #[test]
    fn attribute() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let mut operation = OperationBuilder::new("foo", Location::unknown(&context))
            .add_attributes(&[(
                Identifier::new(&context, "foo"),
                StringAttribute::new(&context, "bar").into(),
            )])
            .build()
            .unwrap();
        assert!(operation.has_attribute("foo"));
        assert_eq!(
            operation.attribute("foo").map(|a| a.to_string()),
            Ok("\"bar\"".into())
        );
        assert!(operation.remove_attribute("foo").is_ok());
        assert!(operation.remove_attribute("foo").is_err());
        operation.set_attribute("foo", StringAttribute::new(&context, "foo").into());
        assert_eq!(
            operation.attribute("foo").map(|a| a.to_string()),
            Ok("\"foo\"".into())
        );
        assert_eq!(
            operation.attributes().next(),
            Some((
                Identifier::new(&context, "foo"),
                StringAttribute::new(&context, "foo").into()
            ))
        )
    }

    #[test]
    fn clone() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let operation = OperationBuilder::new("foo", Location::unknown(&context))
            .build()
            .unwrap();

        let _ = operation.clone();
    }

    #[test]
    fn display() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OperationBuilder::new("foo", Location::unknown(&context),)
                .build()
                .unwrap()
                .to_string(),
            "\"foo\"() : () -> ()\n"
        );
    }

    #[test]
    fn debug() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            format!(
                "{:?}",
                OperationBuilder::new("foo", Location::unknown(&context))
                    .build()
                    .unwrap()
            ),
            "Operation(\n\"foo\"() : () -> ()\n)"
        );
    }

    #[test]
    fn to_string_with_flags() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OperationBuilder::new("foo", Location::unknown(&context))
                .build()
                .unwrap()
                .to_string_with_flags(
                    OperationPrintingFlags::new()
                        .elide_large_elements_attributes(100)
                        .enable_debug_info(true, true)
                        .print_generic_operation_form()
                        .use_local_scope()
                ),
            Ok("\"foo\"() : () -> () [unknown]".into())
        );
    }

    #[test]
    fn to_string_with_elided_large_resource_string() {
        let context = create_test_context();
        let module = Module::parse(
            &context,
            indoc!(
                r#"
                func.func @foo() -> tensor<2xi32> {
                  %0 = arith.constant dense_resource<foo> : tensor<2xi32>
                  return %0 : tensor<2xi32>
                }

                {-#
                  dialect_resources: {
                    builtin: {
                      foo: "0x040000000100000002000000"
                    }
                  }
                #-}
                "#
            ),
        )
        .unwrap();
        let to_string = |limit| {
            module.as_operation().to_string_with_flags(
                OperationPrintingFlags::new().elide_large_resource_string(limit),
            )
        };

        assert!(!to_string(8).unwrap().contains("0x04"));
        assert!(to_string(64).unwrap().contains("0x04"));
    }

    #[test]
    fn to_string_with_name_location_as_prefix() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OperationBuilder::new(
                "foo",
                Location::name(&context, "bar", Location::unknown(&context))
            )
            .add_results(&[Type::index(&context)])
            .build()
            .unwrap()
            .to_string_with_flags(OperationPrintingFlags::new().print_name_location_as_prefix()),
            Ok("%bar = \"foo\"() : () -> index\n".into())
        );
    }

    #[test]
    fn to_string_with_assumed_verification() {
        let context = create_test_context();
        let module = Module::parse(&context, "func.func @foo() { return }").unwrap();

        assert_eq!(
            module
                .as_operation()
                .to_string_with_flags(unsafe { OperationPrintingFlags::new().assume_verified() }),
            Ok(module.as_operation().to_string())
        );
    }

    #[test]
    fn to_string_with_skipped_regions() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let region = Region::new();
        region.append_block(Block::new(&[], &[]).unwrap());

        assert_eq!(
            OperationBuilder::new("foo", Location::unknown(&context))
                .add_regions([region])
                .build()
                .unwrap()
                .to_string_with_flags(OperationPrintingFlags::new().skip_regions()),
            Ok("\"foo\"() ({...}) : () -> ()\n".into())
        );
    }

    #[test]
    fn remove_from_parent() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let location = Location::unknown(&context);
        let block = Block::new(&[], &[]).unwrap();

        block.append_operation(OperationBuilder::new("foo", location).build().unwrap());
        block.append_operation(OperationBuilder::new("bar", location).build().unwrap());

        let operation =
            unsafe { block.first_operation_mut().unwrap().remove_from_parent() }.unwrap();

        assert_eq!(operation.block(), None);
        assert_eq!(operation.to_string(), "\"foo\"() : () -> ()\n");
        assert_eq!(block.first_operation().unwrap().next_in_block(), None);
        assert_eq!(
            block.first_operation().unwrap().to_string(),
            "\"bar\"() : () -> ()"
        );
    }

    #[test]
    fn remove_from_parent_detached() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert!(
            unsafe {
                OperationBuilder::new("foo", Location::unknown(&context))
                    .build()
                    .unwrap()
                    .remove_from_parent()
            }
            .is_none()
        );
    }

    #[test]
    fn parent_operation() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let location = Location::unknown(&context);
        let block = Block::new(&[], &[]).unwrap();

        let operation = block.append_operation(
            OperationBuilder::new("foo", location)
                .add_results(&[Type::index(&context)])
                .add_regions([{
                    let region = Region::new();

                    let block = Block::new(&[], &[]).unwrap();
                    block.append_operation(OperationBuilder::new("bar", location).build().unwrap());

                    region.append_block(block);
                    region
                }])
                .build()
                .unwrap(),
        );

        assert_eq!(operation.parent_operation(), None);
        assert_eq!(
            &operation
                .region(0)
                .unwrap()
                .first_block()
                .unwrap()
                .first_operation()
                .unwrap()
                .parent_operation()
                .unwrap(),
            &operation
        );
    }

    #[test]
    fn parent_operation_mut() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let location = Location::unknown(&context);
        let block = Block::new(&[], &[]).unwrap();

        let operation = block.append_operation(
            OperationBuilder::new("foo", location)
                .add_results(&[Type::index(&context)])
                .add_regions([{
                    let region = Region::new();
                    let block = Block::new(&[], &[]).unwrap();
                    block.append_operation(OperationBuilder::new("bar", location).build().unwrap());
                    region.append_block(block);
                    region
                }])
                .build()
                .unwrap(),
        );

        assert_eq!(
            block.first_operation_mut().unwrap().parent_operation_mut(),
            None
        );
        let mut inner_op = operation
            .region(0)
            .unwrap()
            .first_block()
            .unwrap()
            .first_operation_mut()
            .unwrap();
        let inner_op_parent = inner_op.parent_operation_mut().unwrap();
        assert_eq!(&*inner_op_parent, &*operation);

        // Try a mutation to verify we have a mutable reference.
        let mut inner_op = unsafe { inner_op.remove_from_parent() }.unwrap();
        assert_eq!(inner_op.parent_operation_mut(), None);
    }

    #[test]
    fn operation_ref_lifetime() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let location = Location::unknown(&context);
        let block = Block::new(&[], &[]).unwrap();

        // Keep the reference to an operation result even after drop of `OperationRef`.
        fn append<'c, 'a>(
            context: &'c Context,
            block: &'a Block<'c>,
            location: Location<'c>,
        ) -> OperationResult<'c, 'a> {
            block
                .append_operation(
                    OperationBuilder::new("foo", location)
                        .add_results(&[Type::index(context)])
                        .build()
                        .unwrap(),
                )
                .result(0)
                .unwrap()
        }

        append(&context, &block, location);
    }

    #[test]
    fn walk_pre() {
        let pre = operation_like::WalkOrder::PreOrder;
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let location = Location::unknown(&context);
        let block = Block::new(&[], &[]).unwrap();

        let operation = block.append_operation(
            OperationBuilder::new("parent", location)
                .add_results(&[Type::index(&context)])
                .add_regions([{
                    let region = Region::new();

                    let block = Block::new(&[], &[]).unwrap();
                    block.append_operation(
                        OperationBuilder::new("child1", location).build().unwrap(),
                    );
                    block.append_operation(
                        OperationBuilder::new("child2", location).build().unwrap(),
                    );

                    region.append_block(block);
                    region
                }])
                .build()
                .unwrap(),
        );

        // test advance
        let mut result: Vec<String> = Vec::new();
        operation.walk(pre, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name);
            operation_like::WalkResult::Advance
        });
        assert_eq!(vec!["parent", "child1", "child2"], result);

        // test interrupt
        result.clear();
        operation.walk(pre, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name.clone());
            match name.as_str() {
                "parent" => operation_like::WalkResult::Advance,
                _ => operation_like::WalkResult::Interrupt,
            }
        });
        assert_eq!(vec!["parent", "child1"], result);

        // test skip
        result.clear();
        operation.walk(pre, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name.clone());
            operation_like::WalkResult::Skip
        });
        assert_eq!(vec!["parent"], result);
    }

    #[test]
    fn walk_post() {
        let post = operation_like::WalkOrder::PostOrder;
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let location = Location::unknown(&context);
        let block = Block::new(&[], &[]).unwrap();

        let operation = block.append_operation(
            OperationBuilder::new("grandparent", location)
                .add_regions([{
                    let region = Region::new();
                    let block = Block::new(&[], &[]).unwrap();
                    block.append_operation(
                        OperationBuilder::new("parent", location)
                            .add_regions([{
                                let region = Region::new();
                                let block = Block::new(&[], &[]).unwrap();
                                block.append_operation(
                                    OperationBuilder::new("child", location).build().unwrap(),
                                );
                                region.append_block(block);
                                region
                            }])
                            .build()
                            .unwrap(),
                    );
                    region.append_block(block);
                    region
                }])
                .build()
                .unwrap(),
        );

        // test advance
        let mut result: Vec<String> = Vec::new();
        operation.walk(post, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name);
            operation_like::WalkResult::Advance
        });
        assert_eq!(vec!["child", "parent", "grandparent"], result);

        // test interrupt
        result.clear();
        operation.walk(post, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name.clone());
            match name.as_str() {
                "child" => operation_like::WalkResult::Advance,
                _ => operation_like::WalkResult::Interrupt,
            }
        });
        assert_eq!(vec!["child", "parent"], result);

        // test skip
        // XXX it doesn't seem like there's a meaningful way to test skip with post
        //     because a post order walk visits children before a parent
        result.clear();
        operation.walk(post, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name.clone());
            operation_like::WalkResult::Skip
        });
        assert_eq!(vec!["child", "parent", "grandparent"], result);
    }

    #[test]
    fn walk_symbol_tables() {
        let context = create_test_context();
        let module = Module::parse(
            &context,
            indoc!(
                r#"
                module @foo {
                    module @bar {
                    }

                    module @baz attributes {sym_visibility = "private"} {
                    }
                }
                "#
            ),
        )
        .unwrap();
        let mut tables = vec![];

        module
            .as_operation()
            .walk_symbol_tables(false, |operation, visible| {
                tables.push((
                    StringAttribute::try_from(operation.attribute("sym_name").unwrap())
                        .unwrap()
                        .value()
                        .unwrap(),
                    visible,
                ))
            });

        assert_eq!(tables, [("bar", false), ("baz", true), ("foo", false)]);
    }

    #[test]
    fn walk_symbol_tables_with_all_symbol_uses_visible() {
        let context = create_test_context();
        let module = Module::parse(
            &context,
            indoc!(
                "
                module @foo {
                    module @bar {
                    }
                }
                "
            ),
        )
        .unwrap();
        let mut flags = vec![];

        module
            .as_operation()
            .walk_symbol_tables(true, |_, visible| flags.push(visible));

        assert_eq!(flags, [true, true]);
    }

    #[test]
    fn walk_symbol_tables_in_non_symbol_table() {
        let context = create_test_context();
        let module = Module::parse(&context, "func.func @foo() { return }").unwrap();
        let mut count = 0;

        module
            .body()
            .first_operation()
            .unwrap()
            .walk_symbol_tables(false, |_, _| count += 1);

        assert_eq!(count, 0);
    }

    #[test]
    fn walk_pre_mut() {
        let pre = operation_like::WalkOrder::PreOrder;
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let location = Location::unknown(&context);
        let block = Block::new(&[], &[]).unwrap();

        let operation = block.append_operation(
            OperationBuilder::new("parent", location)
                .add_results(&[Type::index(&context)])
                .add_regions([{
                    let region = Region::new();

                    let block = Block::new(&[], &[]).unwrap();
                    block.append_operation(
                        OperationBuilder::new("child1", location).build().unwrap(),
                    );
                    block.append_operation(
                        OperationBuilder::new("child2", location).build().unwrap(),
                    );

                    region.append_block(block);
                    region
                }])
                .build()
                .unwrap(),
        );
        let mut operation = unsafe { OperationRefMut::from_raw(operation.to_raw()) };

        // test advance
        let mut result: Vec<String> = Vec::new();
        operation.walk_mut(pre, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name);
            operation_like::WalkResult::Advance
        });
        assert_eq!(vec!["parent", "child1", "child2"], result);

        // test interrupt
        result.clear();
        operation.walk_mut(pre, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name.clone());
            match name.as_str() {
                "parent" => operation_like::WalkResult::Advance,
                _ => operation_like::WalkResult::Interrupt,
            }
        });
        assert_eq!(vec!["parent", "child1"], result);

        // test skip
        result.clear();
        operation.walk_mut(pre, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name.clone());
            operation_like::WalkResult::Skip
        });
        assert_eq!(vec!["parent"], result);
    }

    #[test]
    fn walk_post_mut() {
        let post = operation_like::WalkOrder::PostOrder;
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        let location = Location::unknown(&context);
        let block = Block::new(&[], &[]).unwrap();

        let operation = block.append_operation(
            OperationBuilder::new("grandparent", location)
                .add_regions([{
                    let region = Region::new();
                    let block = Block::new(&[], &[]).unwrap();
                    block.append_operation(
                        OperationBuilder::new("parent", location)
                            .add_regions([{
                                let region = Region::new();
                                let block = Block::new(&[], &[]).unwrap();
                                block.append_operation(
                                    OperationBuilder::new("child", location).build().unwrap(),
                                );
                                region.append_block(block);
                                region
                            }])
                            .build()
                            .unwrap(),
                    );
                    region.append_block(block);
                    region
                }])
                .build()
                .unwrap(),
        );
        let mut operation = unsafe { OperationRefMut::from_raw(operation.to_raw()) };

        // test advance
        let mut result: Vec<String> = Vec::new();
        operation.walk_mut(post, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name);
            operation_like::WalkResult::Advance
        });
        assert_eq!(vec!["child", "parent", "grandparent"], result);

        // test interrupt
        result.clear();
        operation.walk_mut(post, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name.clone());
            match name.as_str() {
                "child" => operation_like::WalkResult::Advance,
                _ => operation_like::WalkResult::Interrupt,
            }
        });
        assert_eq!(vec!["child", "parent"], result);

        // test skip
        // XXX it doesn't seem like there's a meaningful way to test skip with post
        //     because a post order walk visits children before a parent
        result.clear();
        operation.walk_mut(post, |op| {
            let name = op
                .name()
                .as_string_ref()
                .as_str()
                .expect("valid str")
                .to_string();
            result.push(name.clone());
            operation_like::WalkResult::Skip
        });
        assert_eq!(vec!["child", "parent", "grandparent"], result);
    }

    #[test]
    fn walk_mut_with_context_attribute() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let location = Location::unknown(&context);
        let mut module = Module::new(location);

        module
            .body()
            .append_operation(OperationBuilder::new("foo", location).build().unwrap());

        module
            .as_operation_mut()
            .walk_mut(operation_like::WalkOrder::PreOrder, |mut operation| {
                operation.set_attribute("bar", Attribute::unit(&context));
                operation_like::WalkResult::Advance
            });

        assert!(
            module
                .body()
                .first_operation()
                .unwrap()
                .has_attribute("bar")
        );
    }

    #[test]
    fn replace_all_symbol_uses() {
        let context = create_test_context();
        let mut module = Module::parse(
            &context,
            indoc!(
                "
                func.func private @foo()

                func.func private @bar()

                func.func @baz() {
                    call @foo() : () -> ()
                    return
                }
                "
            ),
        )
        .unwrap();

        assert_eq!(
            module
                .as_operation_mut()
                .replace_all_symbol_uses("foo", "bar"),
            Ok(())
        );
        assert!(module.as_operation().verify());
        insta::assert_snapshot!(module.as_operation());
    }

    #[test]
    fn replace_all_symbol_uses_in_nested_attributes() {
        let context = create_test_context();
        let mut module = Module::parse(
            &context,
            indoc!(
                "
                func.func private @foo()

                func.func private @bar() attributes {baz = [@foo, {qux = @foo}]}
                "
            ),
        )
        .unwrap();

        assert_eq!(
            module
                .as_operation_mut()
                .replace_all_symbol_uses("foo", "bar"),
            Ok(())
        );
        assert!(module.as_operation().verify());
        insta::assert_snapshot!(module.as_operation());
    }

    #[test]
    fn replace_all_symbol_uses_with_nested_symbol_table() {
        let context = create_test_context();
        let mut module = Module::parse(
            &context,
            indoc!(
                "
                func.func private @foo()

                func.func private @bar()

                func.func @baz() {
                    call @foo() : () -> ()
                    return
                }

                module @qux {
                    func.func private @foo()

                    func.func @baz() {
                        call @foo() : () -> ()
                        return
                    }
                }
                "
            ),
        )
        .unwrap();

        assert_eq!(
            module
                .as_operation_mut()
                .replace_all_symbol_uses("foo", "bar"),
            Ok(())
        );
        assert!(module.as_operation().verify());
        insta::assert_snapshot!(module.as_operation());
    }

    #[test]
    fn replace_all_symbol_uses_of_unused_symbol() {
        let context = create_test_context();
        let mut module = Module::parse(&context, "func.func private @foo()").unwrap();

        assert_eq!(
            module
                .as_operation_mut()
                .replace_all_symbol_uses("foo", "bar"),
            Ok(())
        );
        assert!(module.as_operation().verify());
        insta::assert_snapshot!(module.as_operation());
    }
}
