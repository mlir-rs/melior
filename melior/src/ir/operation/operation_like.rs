use core::{ffi::c_void, fmt::Display};

use mlir_sys::{
    MlirOperation, MlirValue, MlirWalkOrder_MlirWalkPostOrder, MlirWalkOrder_MlirWalkPreOrder,
    MlirWalkResult, MlirWalkResult_MlirWalkResultAdvance, MlirWalkResult_MlirWalkResultInterrupt,
    MlirWalkResult_MlirWalkResultSkip, mlirOperationDump, mlirOperationGetAttribute,
    mlirOperationGetAttributeByName, mlirOperationGetBlock, mlirOperationGetContext,
    mlirOperationGetDiscardableAttribute, mlirOperationGetDiscardableAttributeByName,
    mlirOperationGetFirstRegion, mlirOperationGetInherentAttributeByName, mlirOperationGetLocation,
    mlirOperationGetName, mlirOperationGetNextInBlock, mlirOperationGetNumAttributes,
    mlirOperationGetNumDiscardableAttributes, mlirOperationGetNumOperands,
    mlirOperationGetNumRegions, mlirOperationGetNumResults, mlirOperationGetNumSuccessors,
    mlirOperationGetOpOperand, mlirOperationGetOperand, mlirOperationGetParentOperation,
    mlirOperationGetRegion, mlirOperationGetResult, mlirOperationGetSuccessor,
    mlirOperationGetTypeID, mlirOperationHasInherentAttributeByName, mlirOperationHashValue,
    mlirOperationImplementsInterface, mlirOperationImplementsInterfaceStatic,
    mlirOperationIsBeforeInBlock, mlirOperationMoveAfter, mlirOperationMoveBefore,
    mlirOperationPrintWithFlags, mlirOperationRemoveAttributeByName,
    mlirOperationRemoveDiscardableAttributeByName, mlirOperationRemoveFromParent,
    mlirOperationReplaceUsesOfWith, mlirOperationSetAttributeByName,
    mlirOperationSetDiscardableAttributeByName, mlirOperationSetInherentAttributeByName,
    mlirOperationSetLocation, mlirOperationSetOperand, mlirOperationSetOperands,
    mlirOperationSetSuccessor, mlirOperationVerify, mlirOperationWalk, mlirOperationWriteBytecode,
    mlirOperationWriteBytecodeWithConfig, mlirSymbolTableReplaceAllSymbolUses,
    mlirSymbolTableWalkSymbolTables,
};

use crate::{
    Context, ContextRef, Error, StringRef,
    ir::{
        Attribute, AttributeLike, Block, BlockRef, Identifier, Location, RegionRef, Value,
        bytecode_writer_config::BytecodeWriterConfig, r#type::TypeId, value::ValueLike,
    },
    logical_result::LogicalResult,
};

use super::{
    Operation, OperationOperand, OperationPrintingFlags, OperationRef, OperationRefMut,
    OperationResult, collect_bytes_callback, print_string_callback,
};

/// Order in which to traverse an operation tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum WalkOrder {
    /// Visit the operation before its nested regions.
    PreOrder = MlirWalkOrder_MlirWalkPreOrder as _,
    /// Visit the operation after its nested regions.
    PostOrder = MlirWalkOrder_MlirWalkPostOrder as _,
}

/// Control flow action returned by the walk callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum WalkResult {
    /// Continue into this operation’s children.
    Advance = MlirWalkResult_MlirWalkResultAdvance as _,
    /// Terminate the entire walk immediately.
    Interrupt = MlirWalkResult_MlirWalkResultInterrupt as _,
    /// Don’t visit this operation’s children, but keep walking siblings.
    Skip = MlirWalkResult_MlirWalkResultSkip as _,
}

/// A trait for operation-like types.
pub trait OperationLike<'c: 'a, 'a>: Copy + Display + 'a {
    /// Converts a value into a raw value.
    fn to_raw(self) -> MlirOperation;

    /// Returns a context.
    fn context(self) -> ContextRef<'c> {
        unsafe { ContextRef::from_raw(mlirOperationGetContext(self.to_raw())) }
    }

    /// Returns a name.
    fn name(self) -> Identifier<'c> {
        unsafe { Identifier::from_raw(mlirOperationGetName(self.to_raw())) }
    }

    /// Returns a block.
    // TODO Store lifetime of block in operations, or create another type like
    // `AppendedOperationRef`?
    fn block(self) -> Option<BlockRef<'c, 'a>> {
        unsafe { BlockRef::from_option_raw(mlirOperationGetBlock(self.to_raw())) }
    }

    /// Returns the number of operands.
    fn operand_count(self) -> usize {
        unsafe { mlirOperationGetNumOperands(self.to_raw()) as usize }
    }

    /// Returns the operand at a position.
    fn operand(self, index: usize) -> Result<Value<'c, 'a>, Error> {
        if index < self.operand_count() {
            Ok(unsafe { Value::from_raw(mlirOperationGetOperand(self.to_raw(), index as isize)) })
        } else {
            Err(Error::PositionOutOfBounds {
                name: "operation operand",
                value: self.to_string(),
                index,
            })
        }
    }

    /// Returns all operands.
    fn operands(self) -> impl Iterator<Item = Value<'c, 'a>> {
        (0..self.operand_count())
            .map(move |index| self.operand(index).expect("valid operand index"))
    }

    /// Returns the use at an operand position.
    ///
    /// # Safety
    ///
    /// The requirements of [`OperationOperand`] must hold. In particular,
    /// resizing the operand list can invalidate the returned operand.
    unsafe fn operand_use(self, index: usize) -> Result<OperationOperand<'c, 'a>, Error> {
        if index < self.operand_count() {
            Ok(unsafe {
                OperationOperand::from_raw(mlirOperationGetOpOperand(self.to_raw(), index as isize))
            })
        } else {
            Err(Error::PositionOutOfBounds {
                name: "operation operand",
                value: self.to_string(),
                index,
            })
        }
    }

    /// Returns the number of results.
    fn result_count(self) -> usize {
        unsafe { mlirOperationGetNumResults(self.to_raw()) as usize }
    }

    /// Returns a result at a position.
    fn result(self, index: usize) -> Result<OperationResult<'c, 'a>, Error> {
        if index < self.result_count() {
            Ok(unsafe {
                OperationResult::from_raw(mlirOperationGetResult(self.to_raw(), index as isize))
            })
        } else {
            Err(Error::PositionOutOfBounds {
                name: "operation result",
                value: self.to_string(),
                index,
            })
        }
    }

    /// Returns all results.
    fn results(self) -> impl Iterator<Item = OperationResult<'c, 'a>> {
        (0..self.result_count()).map(move |index| self.result(index).expect("valid result index"))
    }

    /// Returns the number of regions.
    fn region_count(self) -> usize {
        unsafe { mlirOperationGetNumRegions(self.to_raw()) as usize }
    }

    /// Returns a region at a position.
    fn region(self, index: usize) -> Result<RegionRef<'c, 'a>, Error> {
        if index < self.region_count() {
            Ok(unsafe {
                RegionRef::from_raw(mlirOperationGetRegion(self.to_raw(), index as isize))
            })
        } else {
            Err(Error::PositionOutOfBounds {
                name: "region",
                value: self.to_string(),
                index,
            })
        }
    }

    /// Returns all regions.
    fn regions(self) -> impl Iterator<Item = RegionRef<'c, 'a>> {
        (0..self.region_count()).map(move |index| self.region(index).expect("valid result index"))
    }

    /// Gets the location of the operation.
    fn location(self) -> Location<'c> {
        unsafe { Location::from_raw(mlirOperationGetLocation(self.to_raw())) }
    }

    /// Returns the number of successors.
    fn successor_count(self) -> usize {
        unsafe { mlirOperationGetNumSuccessors(self.to_raw()) as usize }
    }

    /// Returns a successor at a position.
    fn successor(self, index: usize) -> Result<BlockRef<'c, 'a>, Error> {
        if index < self.successor_count() {
            Ok(unsafe {
                BlockRef::from_raw(mlirOperationGetSuccessor(self.to_raw(), index as isize))
            })
        } else {
            Err(Error::PositionOutOfBounds {
                name: "successor",
                value: self.to_string(),
                index,
            })
        }
    }

    /// Returns all successors.
    fn successors(self) -> impl Iterator<Item = BlockRef<'c, 'a>> {
        (0..self.successor_count())
            .map(move |index| self.successor(index).expect("valid successor index"))
    }

    /// Returns the number of attributes.
    fn attribute_count(self) -> usize {
        unsafe { mlirOperationGetNumAttributes(self.to_raw()) as usize }
    }

    /// Returns a attribute at a position.
    fn attribute_at(self, index: usize) -> Result<(Identifier<'c>, Attribute<'c>), Error> {
        if index < self.attribute_count() {
            let named_attribute =
                unsafe { mlirOperationGetAttribute(self.to_raw(), index as isize) };

            Ok((
                unsafe { Identifier::from_raw(named_attribute.name) },
                unsafe { Attribute::from_raw(named_attribute.attribute) },
            ))
        } else {
            Err(Error::PositionOutOfBounds {
                name: "attribute",
                value: self.to_string(),
                index,
            })
        }
    }

    /// Returns all attributes.
    fn attributes(self) -> impl Iterator<Item = (Identifier<'c>, Attribute<'c>)> {
        (0..self.attribute_count())
            .map(move |index| self.attribute_at(index).expect("valid attribute index"))
    }

    /// Returns a attribute with the given name.
    fn attribute(self, name: &str) -> Result<Attribute<'c>, Error> {
        unsafe {
            Attribute::from_option_raw(mlirOperationGetAttributeByName(
                self.to_raw(),
                StringRef::new(name).to_raw(),
            ))
        }
        .ok_or_else(|| Error::AttributeNotFound(name.into()))
    }

    /// Checks if the operation has a attribute with the given name.
    fn has_attribute(self, name: &str) -> bool {
        self.attribute(name).is_ok()
    }

    /// Returns a reference to the next operation in the same block.
    fn next_in_block(self) -> Option<OperationRef<'c, 'a>> {
        unsafe { OperationRef::from_option_raw(mlirOperationGetNextInBlock(self.to_raw())) }
    }

    /// Returns a reference to the previous operation in the same block.
    #[expect(clippy::todo)]
    fn previous_in_block(self) -> Option<OperationRef<'c, 'a>> {
        todo!("mlirOperationGetPrevInBlock is not exposed in the C API")
    }

    /// Returns a reference to a parent operation.
    fn parent_operation(self) -> Option<OperationRef<'c, 'a>> {
        unsafe { OperationRef::from_option_raw(mlirOperationGetParentOperation(self.to_raw())) }
    }

    /// Verifies an operation.
    fn verify(self) -> bool {
        unsafe { mlirOperationVerify(self.to_raw()) }
    }

    /// Dumps an operation.
    fn dump(self) {
        unsafe { mlirOperationDump(self.to_raw()) }
    }

    /// Prints an operation with flags.
    fn to_string_with_flags(self, flags: OperationPrintingFlags) -> Result<String, Error> {
        let mut data = (String::new(), Ok::<_, Error>(()));

        unsafe {
            mlirOperationPrintWithFlags(
                self.to_raw(),
                flags.to_raw(),
                Some(print_string_callback),
                &mut data as *mut _ as *mut _,
            );
        }

        data.1?;

        Ok(data.0)
    }

    /// Serializes an operation to bytecode.
    fn write_bytecode(self) -> Vec<u8> {
        let mut bytes = Vec::new();

        unsafe {
            mlirOperationWriteBytecode(
                self.to_raw(),
                Some(collect_bytes_callback),
                &mut bytes as *mut _ as *mut _,
            );
        }

        bytes
    }

    /// Serializes an operation to bytecode with a writer configuration.
    fn write_bytecode_with_config(self, config: &BytecodeWriterConfig) -> Result<Vec<u8>, Error> {
        let mut bytes = Vec::new();

        let result = LogicalResult::from_raw(unsafe {
            mlirOperationWriteBytecodeWithConfig(
                self.to_raw(),
                config.to_raw(),
                Some(collect_bytes_callback),
                &mut bytes as *mut _ as *mut _,
            )
        });

        if result.is_success() {
            Ok(bytes)
        } else {
            Err(Error::WriteBytecode)
        }
    }

    /// Walks this operation (and all nested operations) in either pre- or
    /// post-order.
    ///
    /// The closure is called once per operation; by returning
    /// `WalkResult::Advance`/`Skip`/`Interrupt` you control the traversal.
    fn walk<F>(self, order: WalkOrder, mut callback: F)
    where
        F: for<'b> FnMut(OperationRef<'c, 'b>) -> WalkResult,
    {
        // trampoline from C to Rust
        unsafe extern "C" fn tramp<'c: 'a, 'a, F: FnMut(OperationRef<'c, 'a>) -> WalkResult>(
            operation: MlirOperation,
            data: *mut c_void,
        ) -> MlirWalkResult {
            let callback: &mut F = unsafe { &mut *(data as *mut F) };
            let operation = unsafe { OperationRef::from_raw(operation) };

            (callback)(operation) as _
        }

        unsafe {
            mlirOperationWalk(
                self.to_raw(),
                Some(tramp::<'c, 'a, F>),
                &mut callback as *mut _ as *mut _,
                order as _,
            );
        }
    }

    /// Walks symbol tables nested in an operation, including the operation
    /// itself.
    ///
    /// The callback receives each symbol table operation after the ones nested
    /// in it, and a flag of whether all uses of its symbols are visible. The
    /// flag given to this function tells whether all uses of symbols in the
    /// operation are visible.
    fn walk_symbol_tables<F>(self, all_symbol_uses_visible: bool, mut callback: F)
    where
        F: for<'b> FnMut(OperationRef<'c, 'b>, bool),
    {
        unsafe extern "C" fn visit<'c: 'a, 'a, F: FnMut(OperationRef<'c, 'a>, bool)>(
            operation: MlirOperation,
            all_symbol_uses_visible: bool,
            data: *mut c_void,
        ) {
            unsafe {
                (*(data as *mut F))(OperationRef::from_raw(operation), all_symbol_uses_visible)
            }
        }

        unsafe {
            mlirSymbolTableWalkSymbolTables(
                self.to_raw(),
                all_symbol_uses_visible,
                Some(visit::<'c, 'a, F>),
                &mut callback as *mut _ as *mut _,
            );
        }
    }

    /// Returns the type ID of the operation, or `None` if the operation does
    /// not have a registered description.
    fn type_id(self) -> Option<TypeId<'c>> {
        let raw = unsafe { mlirOperationGetTypeID(self.to_raw()) };
        if raw.ptr.is_null() {
            None
        } else {
            Some(unsafe { TypeId::from_raw(raw) })
        }
    }

    /// Returns the first region attached to the operation, if any.
    fn first_region(self) -> Option<RegionRef<'c, 'a>> {
        unsafe { RegionRef::from_option_raw(mlirOperationGetFirstRegion(self.to_raw())) }
    }

    /// Returns the number of discardable attributes attached to the operation.
    fn discardable_attribute_count(self) -> usize {
        unsafe { mlirOperationGetNumDiscardableAttributes(self.to_raw()) as usize }
    }

    /// Returns the discardable attribute at the given index as a
    /// `(name, attribute)` pair.
    fn discardable_attribute_at(
        self,
        index: usize,
    ) -> Result<(Identifier<'c>, Attribute<'c>), Error> {
        if index < self.discardable_attribute_count() {
            let named =
                unsafe { mlirOperationGetDiscardableAttribute(self.to_raw(), index as isize) };
            Ok((unsafe { Identifier::from_raw(named.name) }, unsafe {
                Attribute::from_raw(named.attribute)
            }))
        } else {
            Err(Error::PositionOutOfBounds {
                name: "discardable attribute",
                value: self.to_string(),
                index,
            })
        }
    }

    /// Returns a discardable attribute by name.
    fn discardable_attribute(self, name: &str) -> Result<Attribute<'c>, Error> {
        unsafe {
            Attribute::from_option_raw(mlirOperationGetDiscardableAttributeByName(
                self.to_raw(),
                StringRef::new(name).to_raw(),
            ))
        }
        .ok_or_else(|| Error::AttributeNotFound(name.into()))
    }

    /// Returns an inherent attribute by name.
    ///
    /// Note: even when `has_inherent_attribute` returns `true`, the attribute
    /// value may be absent (optional attribute), causing this to return `Err`.
    fn inherent_attribute(self, name: &str) -> Result<Attribute<'c>, Error> {
        unsafe {
            Attribute::from_option_raw(mlirOperationGetInherentAttributeByName(
                self.to_raw(),
                StringRef::new(name).to_raw(),
            ))
        }
        .ok_or_else(|| Error::AttributeNotFound(name.into()))
    }

    /// Returns `true` if the operation defines an inherent attribute with the
    /// given name (the value may still be absent/optional).
    fn has_inherent_attribute(self, name: &str) -> bool {
        unsafe {
            mlirOperationHasInherentAttributeByName(self.to_raw(), StringRef::new(name).to_raw())
        }
    }

    /// Returns a hash value for the operation.
    fn hash_value(self) -> usize {
        unsafe { mlirOperationHashValue(self.to_raw()) }
    }

    /// Returns `true` if this operation appears before `other` in the same
    /// block.
    fn is_before_in_block(self, other: OperationRef<'c, 'a>) -> bool {
        unsafe { mlirOperationIsBeforeInBlock(self.to_raw(), other.to_raw()) }
    }

    /// Returns `true` if the operation implements the interface identified by
    /// the given type ID.
    fn implements_interface(self, interface_type_id: TypeId<'c>) -> bool {
        unsafe { mlirOperationImplementsInterface(self.to_raw(), interface_type_id.to_raw()) }
    }

    /// Returns `true` if the named operation implements the interface
    /// identified by the given type ID, without requiring an operation
    /// instance.
    fn implements_interface_static(
        name: &str,
        context: &'c Context,
        interface_type_id: TypeId<'c>,
    ) -> bool {
        unsafe {
            mlirOperationImplementsInterfaceStatic(
                StringRef::new(name).to_raw(),
                context.to_raw(),
                interface_type_id.to_raw(),
            )
        }
    }
}

/// A trait for mutable operation-like types.
pub trait OperationMutLike<'c: 'a, 'a>: Display {
    /// Converts an operation into a raw object.
    fn to_raw(&self) -> MlirOperation;

    /// Returns a mutable reference to the next operation in the same block.
    fn next_in_block_mut(&mut self) -> Option<OperationRefMut<'c, '_>> {
        unsafe { OperationRefMut::from_option_raw(mlirOperationGetNextInBlock(self.to_raw())) }
    }

    /// Returns a mutable reference to a parent operation.
    fn parent_operation_mut(&mut self) -> Option<OperationRefMut<'c, '_>> {
        unsafe { OperationRefMut::from_option_raw(mlirOperationGetParentOperation(self.to_raw())) }
    }

    /// Sets the attribute with the given name to the given attribute.
    fn set_attribute(&mut self, name: &str, attribute: Attribute<'c>) {
        unsafe {
            mlirOperationSetAttributeByName(
                self.to_raw(),
                StringRef::new(name).to_raw(),
                attribute.to_raw(),
            )
        }
    }

    /// Removes the attribute with the given name.
    fn remove_attribute(&mut self, name: &str) -> Result<(), Error> {
        unsafe { mlirOperationRemoveAttributeByName(self.to_raw(), StringRef::new(name).to_raw()) }
            .then_some(())
            .ok_or_else(|| Error::AttributeNotFound(name.into()))
    }

    /// Removes itself from a parent block and assumes its ownership.
    ///
    /// # Safety
    ///
    /// This function might invalidate existing references to the operation if
    /// you drop it too early.
    unsafe fn remove_from_parent(&mut self) -> Option<Operation<'c>> {
        if unsafe { mlirOperationGetBlock(self.to_raw()).ptr.is_null() } {
            None
        } else {
            unsafe { mlirOperationRemoveFromParent(self.to_raw()) };

            Some(unsafe { Operation::from_raw(self.to_raw()) })
        }
    }

    /// Moves this operation immediately after `other` in its parent block.
    ///
    /// `other` must already belong to a block. Ownership of this operation is
    /// transferred to that block.
    fn move_after(&mut self, other: OperationRef<'c, 'a>) {
        unsafe { mlirOperationMoveAfter(self.to_raw(), other.to_raw()) }
    }

    /// Moves this operation immediately before `other` in its parent block.
    ///
    /// `other` must already belong to a block. Ownership of this operation is
    /// transferred to that block.
    fn move_before(&mut self, other: OperationRef<'c, 'a>) {
        unsafe { mlirOperationMoveBefore(self.to_raw(), other.to_raw()) }
    }

    /// Sets the operand at `index` to `value`.
    fn set_operand(&mut self, index: usize, value: Value<'c, 'a>) -> Result<(), Error> {
        if index >= unsafe { mlirOperationGetNumOperands(self.to_raw()) } as usize {
            return Err(Error::PositionOutOfBounds {
                name: "operation operand",
                value: self.to_string(),
                index,
            });
        }

        unsafe { mlirOperationSetOperand(self.to_raw(), index as isize, value.to_raw()) };

        Ok(())
    }

    /// Replaces all operands of the operation with `values`.
    fn set_operands(&mut self, values: &[Value<'c, 'a>]) {
        unsafe {
            mlirOperationSetOperands(
                self.to_raw(),
                values.len() as isize,
                values.as_ptr() as *const MlirValue,
            )
        }
    }

    /// Sets the successor at `index` to `block`.
    ///
    /// # Safety
    ///
    /// The block must not be destroyed while the operation refers to it.
    unsafe fn set_successor(&mut self, index: usize, block: &Block<'c>) -> Result<(), Error> {
        if index >= unsafe { mlirOperationGetNumSuccessors(self.to_raw()) } as usize {
            return Err(Error::PositionOutOfBounds {
                name: "successor",
                value: self.to_string(),
                index,
            });
        }

        unsafe { mlirOperationSetSuccessor(self.to_raw(), index as isize, block.to_raw()) };

        Ok(())
    }

    /// Sets a discardable attribute by name, adding it if absent or replacing
    /// it if present.
    fn set_discardable_attribute(&mut self, name: &str, attribute: Attribute<'c>) {
        unsafe {
            mlirOperationSetDiscardableAttributeByName(
                self.to_raw(),
                StringRef::new(name).to_raw(),
                attribute.to_raw(),
            )
        }
    }

    /// Removes a discardable attribute by name.
    ///
    /// Returns `Err` if no attribute with that name was found.
    fn remove_discardable_attribute(&mut self, name: &str) -> Result<(), Error> {
        unsafe {
            mlirOperationRemoveDiscardableAttributeByName(
                self.to_raw(),
                StringRef::new(name).to_raw(),
            )
        }
        .then_some(())
        .ok_or_else(|| Error::AttributeNotFound(name.into()))
    }

    /// Sets the location of the operation.
    fn set_location(&mut self, location: Location<'c>) {
        unsafe { mlirOperationSetLocation(self.to_raw(), location.to_raw()) }
    }

    /// Replaces all uses of `of` inside this operation with `with`.
    fn replace_uses_of_with(&mut self, of: Value<'c, 'a>, with: Value<'c, 'a>) {
        unsafe { mlirOperationReplaceUsesOfWith(self.to_raw(), of.to_raw(), with.to_raw()) }
    }

    /// Replaces all uses of a symbol nested in an operation with uses of
    /// another symbol.
    ///
    /// The symbol itself is not renamed, and its uses in nested symbol tables
    /// are left as they are.
    fn replace_all_symbol_uses(&mut self, old: &str, new: &str) -> Result<(), Error> {
        if LogicalResult::from_raw(unsafe {
            mlirSymbolTableReplaceAllSymbolUses(
                StringRef::new(old).to_raw(),
                StringRef::new(new).to_raw(),
                self.to_raw(),
            )
        })
        .is_failure()
        {
            return Err(Error::ReplaceSymbolUses);
        }

        Ok(())
    }

    /// Sets an inherent attribute by name. Has no effect if `name` does not
    /// match an inherent attribute slot of this operation.
    fn set_inherent_attribute(&mut self, name: &str, attribute: Attribute<'c>) {
        unsafe {
            mlirOperationSetInherentAttributeByName(
                self.to_raw(),
                StringRef::new(name).to_raw(),
                attribute.to_raw(),
            )
        }
    }

    /// Walks this operation (and all nested operations) in either pre- or
    /// post-order.
    ///
    /// The closure is called once per operation; by returning
    /// `WalkResult::Advance`/`Skip`/`Interrupt` you control the traversal.
    fn walk_mut<F>(&mut self, order: WalkOrder, mut callback: F)
    where
        F: for<'b> FnMut(OperationRefMut<'c, 'b>) -> WalkResult,
    {
        // trampoline from C to Rust
        unsafe extern "C" fn tramp<'c: 'a, 'a, F: FnMut(OperationRefMut<'c, 'a>) -> WalkResult>(
            operation: MlirOperation,
            data: *mut c_void,
        ) -> MlirWalkResult {
            let callback: &mut F = unsafe { &mut *(data as *mut F) };
            let operation = unsafe { OperationRefMut::from_raw(operation) };
            (callback)(operation) as _
        }
        unsafe {
            mlirOperationWalk(
                self.to_raw(),
                Some(tramp::<'c, 'a, F>),
                &mut callback as *mut _ as *mut _,
                order as _,
            );
        }
    }
}
