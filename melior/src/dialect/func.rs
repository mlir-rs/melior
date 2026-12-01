//! `func` dialect.

use crate::{
    Context, Error, StringRef,
    ir::{
        Attribute, AttributeLike, Identifier, Location, Operation, OperationRef, Region, Type,
        Value,
        attribute::{
            ArrayAttribute, DictionaryAttribute, FlatSymbolRefAttribute, StringAttribute,
            TypeAttribute,
        },
        operation::{OperationBuilder, OperationLike, OperationMutLike},
        r#type::FunctionType,
    },
};
use mlir_sys::{
    mlirContextGetOrLoadDialect, mlirDialectIsAExtensibleDialect, mlirFuncSetArgAttr,
    mlirFuncSetResultAttr, mlirOperationGetContext,
};

/// Create a `func.call` operation.
pub fn call<'c>(
    context: &'c Context,
    function: FlatSymbolRefAttribute<'c>,
    arguments: &[Value<'c, '_>],
    result_types: &[Type<'c>],
    location: Location<'c>,
) -> Operation<'c> {
    OperationBuilder::new("func.call", location)
        .add_attributes(&[(Identifier::new(context, "callee"), function.into())])
        .add_operands(arguments)
        .add_results(result_types)
        .build()
        .expect("valid operation")
}

/// Create a `func.call_indirect` operation.
pub fn call_indirect<'c>(
    function: Value<'c, '_>,
    arguments: &[Value<'c, '_>],
    result_types: &[Type<'c>],
    location: Location<'c>,
) -> Operation<'c> {
    OperationBuilder::new("func.call_indirect", location)
        .add_operands(&[function])
        .add_operands(arguments)
        .add_results(result_types)
        .build()
        .expect("valid operation")
}

/// Create a `func.constant` operation.
pub fn constant<'c>(
    context: &'c Context,
    function: FlatSymbolRefAttribute<'c>,
    r#type: FunctionType<'c>,
    location: Location<'c>,
) -> Operation<'c> {
    OperationBuilder::new("func.constant", location)
        .add_attributes(&[(Identifier::new(context, "value"), function.into())])
        .add_results(&[r#type.into()])
        .build()
        .expect("valid operation")
}

/// Create a `func.func` operation.
pub fn func<'c>(
    context: &'c Context,
    name: StringAttribute<'c>,
    r#type: TypeAttribute<'c>,
    region: Region<'c>,
    attributes: &[(Identifier<'c>, Attribute<'c>)],
    location: Location<'c>,
) -> Operation<'c> {
    OperationBuilder::new("func.func", location)
        .add_attributes(&[
            (Identifier::new(context, "sym_name"), name.into()),
            (Identifier::new(context, "function_type"), r#type.into()),
        ])
        .add_attributes(attributes)
        .add_regions([region])
        .build()
        .expect("valid operation")
}

/// Create a `func.return` operation.
pub fn r#return<'c>(operands: &[Value<'c, '_>], location: Location<'c>) -> Operation<'c> {
    OperationBuilder::new("func.return", location)
        .add_operands(operands)
        .build()
        .expect("valid operation")
}

/// Sets an attribute of an argument of a `func.func` operation.
pub fn set_argument_attribute<'c: 'a, 'a>(
    function: &mut impl OperationMutLike<'c, 'a>,
    index: usize,
    name: &str,
    attribute: Attribute<'c>,
) -> Result<(), Error> {
    check_attribute_index(
        function,
        index,
        "function argument",
        FunctionType::input_count,
        "arg_attrs",
    )?;

    unsafe {
        mlirFuncSetArgAttr(
            function.to_raw(),
            index as isize,
            StringRef::new(name).to_raw(),
            attribute.to_raw(),
        )
    }

    Ok(())
}

/// Sets an attribute of a result of a `func.func` operation.
pub fn set_result_attribute<'c: 'a, 'a>(
    function: &mut impl OperationMutLike<'c, 'a>,
    index: usize,
    name: &str,
    attribute: Attribute<'c>,
) -> Result<(), Error> {
    check_attribute_index(
        function,
        index,
        "function result",
        FunctionType::result_count,
        "res_attrs",
    )?;

    unsafe {
        mlirFuncSetResultAttr(
            function.to_raw(),
            index as isize,
            StringRef::new(name).to_raw(),
            attribute.to_raw(),
        )
    }

    Ok(())
}

fn check_attribute_index<'c: 'a, 'a>(
    function: &impl OperationMutLike<'c, 'a>,
    index: usize,
    name: &'static str,
    count: fn(&FunctionType<'c>) -> usize,
    attributes_name: &str,
) -> Result<(), Error> {
    let operation = unsafe { OperationRef::from_raw(function.to_raw()) };

    if !is_function(operation) {
        return Err(Error::OperationExpected("func.func", function.to_string()));
    } else if index
        >= count(&FunctionType::try_from(
            TypeAttribute::try_from(operation.attribute("function_type")?)?.value(),
        )?)
    {
        return Err(Error::PositionOutOfBounds {
            name,
            value: function.to_string(),
            index,
        });
    }

    if let Ok(attributes) = operation.attribute(attributes_name) {
        DictionaryAttribute::try_from(ArrayAttribute::try_from(attributes)?.element(index)?)?;
    }

    Ok(())
}

fn is_function(operation: OperationRef) -> bool {
    operation.name().as_string_ref().as_str() == Ok("func.func")
        && operation.type_id().is_some()
        && !unsafe {
            mlirDialectIsAExtensibleDialect(mlirContextGetOrLoadDialect(
                mlirOperationGetContext(operation.to_raw()),
                StringRef::new("func").to_raw(),
            ))
        }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        dialect::{DialectHandle, DialectRegistry},
        ir::{Block, Module, RegionLike, Type, block::BlockLike, operation::OperationLike},
        test::create_test_context,
        utility::load_irdl_dialects,
    };
    use mlir_sys::mlirGetDialectHandle__irdl__;
    use pretty_assertions::assert_eq;

    fn create_function<'c>(
        context: &'c Context,
        attributes: &[(&str, Attribute<'c>)],
    ) -> Operation<'c> {
        OperationBuilder::new("func.func", Location::unknown(context))
            .add_attributes(
                &attributes
                    .iter()
                    .map(|&(name, attribute)| (Identifier::new(context, name), attribute))
                    .collect::<Vec<_>>(),
            )
            .add_regions([Region::new()])
            .build()
            .unwrap()
    }

    fn create_function_type_attribute<'c>(
        context: &'c Context,
        inputs: &[Type<'c>],
        results: &[Type<'c>],
    ) -> Attribute<'c> {
        TypeAttribute::new(FunctionType::new(context, inputs, results).into()).into()
    }

    #[test]
    fn compile_call() {
        let context = create_test_context();

        let location = Location::unknown(&context);
        let module = Module::new(location);
        let index_type = Type::index(&context);
        let function_type = FunctionType::new(&context, &[index_type], &[index_type]);

        let function = func(
            &context,
            StringAttribute::new(&context, "foo"),
            TypeAttribute::new(function_type.into()),
            {
                let block = Block::new(&[index_type], &[location]).unwrap();

                let value = block
                    .append_operation(call(
                        &context,
                        FlatSymbolRefAttribute::new(&context, "foo"),
                        &[block.argument(0).unwrap().into()],
                        &[index_type],
                        location,
                    ))
                    .result(0)
                    .unwrap()
                    .into();
                block.append_operation(r#return(&[value], location));

                let region = Region::new();
                region.append_block(block);
                region
            },
            &[],
            Location::unknown(&context),
        );

        module.body().append_operation(function);

        assert!(module.as_operation().verify());
        insta::assert_snapshot!(module.as_operation());
    }

    #[test]
    fn compile_call_indirect() {
        let context = create_test_context();

        let location = Location::unknown(&context);
        let module = Module::new(location);
        let index_type = Type::index(&context);
        let function_type = FunctionType::new(&context, &[index_type], &[index_type]);

        let function = func(
            &context,
            StringAttribute::new(&context, "foo"),
            TypeAttribute::new(function_type.into()),
            {
                let block = Block::new(&[index_type], &[location]).unwrap();

                let function = block.append_operation(constant(
                    &context,
                    FlatSymbolRefAttribute::new(&context, "foo"),
                    function_type,
                    location,
                ));
                let value = block
                    .append_operation(call_indirect(
                        function.result(0).unwrap().into(),
                        &[block.argument(0).unwrap().into()],
                        &[index_type],
                        location,
                    ))
                    .result(0)
                    .unwrap()
                    .into();
                block.append_operation(r#return(&[value], location));

                let region = Region::new();
                region.append_block(block);
                region
            },
            &[],
            Location::unknown(&context),
        );

        module.body().append_operation(function);

        assert!(module.as_operation().verify());
        insta::assert_snapshot!(module.as_operation());
    }

    #[test]
    fn compile_function() {
        let context = create_test_context();

        let location = Location::unknown(&context);
        let module = Module::new(location);

        let integer_type = Type::index(&context);

        let function = {
            let block = Block::new(&[integer_type], &[location]).unwrap();

            block.append_operation(r#return(&[block.argument(0).unwrap().into()], location));

            let region = Region::new();
            region.append_block(block);

            func(
                &context,
                StringAttribute::new(&context, "foo"),
                TypeAttribute::new(
                    FunctionType::new(&context, &[integer_type], &[integer_type]).into(),
                ),
                region,
                &[],
                Location::unknown(&context),
            )
        };

        module.body().append_operation(function);

        assert!(module.as_operation().verify());
        insta::assert_snapshot!(module.as_operation());
    }

    #[test]
    fn compile_external_function() {
        let context = create_test_context();

        let location = Location::unknown(&context);
        let module = Module::new(location);

        let integer_type = Type::index(&context);

        let function = func(
            &context,
            StringAttribute::new(&context, "foo"),
            TypeAttribute::new(
                FunctionType::new(&context, &[integer_type], &[integer_type]).into(),
            ),
            Region::new(),
            &[(
                Identifier::new(&context, "sym_visibility"),
                StringAttribute::new(&context, "private").into(),
            )],
            Location::unknown(&context),
        );

        module.body().append_operation(function);

        assert!(module.as_operation().verify());
        insta::assert_snapshot!(module.as_operation());
    }

    #[test]
    fn set_function_argument_attribute() {
        let context = create_test_context();
        let index_type = Type::index(&context);
        let mut function = create_function(
            &context,
            &[
                ("sym_name", StringAttribute::new(&context, "foo").into()),
                (
                    "sym_visibility",
                    StringAttribute::new(&context, "private").into(),
                ),
                (
                    "function_type",
                    create_function_type_attribute(&context, &[index_type, index_type], &[]),
                ),
            ],
        );

        set_argument_attribute(
            &mut function,
            1,
            "llvm.align",
            Attribute::parse(&context, "8 : i64").unwrap(),
        )
        .unwrap();

        assert_eq!(
            function.attribute("arg_attrs"),
            Ok(Attribute::parse(&context, "[{}, {llvm.align = 8 : i64}]").unwrap())
        );
        assert!(function.verify());
    }

    #[test]
    fn set_function_result_attribute() {
        let context = create_test_context();
        let index_type = Type::index(&context);
        let mut function = create_function(
            &context,
            &[
                ("sym_name", StringAttribute::new(&context, "foo").into()),
                (
                    "sym_visibility",
                    StringAttribute::new(&context, "private").into(),
                ),
                (
                    "function_type",
                    create_function_type_attribute(&context, &[], &[index_type, index_type]),
                ),
            ],
        );

        set_result_attribute(
            &mut function,
            0,
            "llvm.align",
            Attribute::parse(&context, "8 : i64").unwrap(),
        )
        .unwrap();

        assert_eq!(
            function.attribute("res_attrs"),
            Ok(Attribute::parse(&context, "[{llvm.align = 8 : i64}, {}]").unwrap())
        );
        assert!(function.verify());
    }

    #[test]
    fn fail_to_set_argument_attribute_out_of_bounds() {
        let context = create_test_context();
        let mut function = create_function(
            &context,
            &[(
                "function_type",
                create_function_type_attribute(&context, &[Type::index(&context)], &[]),
            )],
        );

        assert_eq!(
            set_argument_attribute(&mut function, 1, "foo", Attribute::unit(&context)),
            Err(Error::PositionOutOfBounds {
                name: "function argument",
                value: function.to_string(),
                index: 1,
            })
        );
    }

    #[test]
    fn fail_to_set_result_attribute_out_of_bounds() {
        let context = create_test_context();
        let mut function = create_function(
            &context,
            &[(
                "function_type",
                create_function_type_attribute(&context, &[Type::index(&context)], &[]),
            )],
        );

        assert_eq!(
            set_result_attribute(&mut function, 0, "foo", Attribute::unit(&context)),
            Err(Error::PositionOutOfBounds {
                name: "function result",
                value: function.to_string(),
                index: 0,
            })
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_of_non_function() {
        let context = create_test_context();
        let mut operation = r#return(&[], Location::unknown(&context));

        assert_eq!(
            set_argument_attribute(&mut operation, 0, "foo", Attribute::unit(&context)),
            Err(Error::OperationExpected("func.func", operation.to_string()))
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_of_unregistered_function() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);
        let mut function = create_function(
            &context,
            &[(
                "function_type",
                create_function_type_attribute(&context, &[Type::index(&context)], &[]),
            )],
        );

        assert_eq!(
            set_argument_attribute(&mut function, 0, "foo", Attribute::unit(&context)),
            Err(Error::OperationExpected("func.func", function.to_string()))
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_of_irdl_function() {
        let registry = DialectRegistry::new();
        unsafe { DialectHandle::from_raw(mlirGetDialectHandle__irdl__()) }
            .insert_dialect(&registry);
        let context = Context::new();
        context.append_dialect_registry(&registry);

        assert!(load_irdl_dialects(
            &Module::parse(&context, "irdl.dialect @func { irdl.operation @func {} }").unwrap()
        ));

        let mut function = create_function(
            &context,
            &[(
                "function_type",
                create_function_type_attribute(&context, &[Type::index(&context)], &[]),
            )],
        );

        assert_eq!(
            set_argument_attribute(&mut function, 0, "foo", Attribute::unit(&context)),
            Err(Error::OperationExpected("func.func", function.to_string()))
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_without_function_type() {
        let context = create_test_context();
        let mut function = create_function(&context, &[]);

        assert_eq!(
            set_argument_attribute(&mut function, 0, "foo", Attribute::unit(&context)),
            Err(Error::AttributeNotFound("function_type".into()))
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_with_non_function_type() {
        let context = create_test_context();
        let mut function = create_function(
            &context,
            &[(
                "function_type",
                TypeAttribute::new(Type::index(&context)).into(),
            )],
        );

        assert_eq!(
            set_argument_attribute(&mut function, 0, "foo", Attribute::unit(&context)),
            Err(Error::TypeExpected("function", "index".into()))
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_with_short_argument_attributes() {
        let context = create_test_context();
        let index_type = Type::index(&context);
        let mut function = create_function(
            &context,
            &[
                (
                    "function_type",
                    create_function_type_attribute(&context, &[index_type, index_type], &[]),
                ),
                ("arg_attrs", Attribute::parse(&context, "[{}]").unwrap()),
            ],
        );

        assert_eq!(
            set_argument_attribute(&mut function, 1, "foo", Attribute::unit(&context)),
            Err(Error::PositionOutOfBounds {
                name: "array element",
                value: "[{}]".into(),
                index: 1,
            })
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_with_non_dictionary_argument_attribute() {
        let context = create_test_context();
        let mut function = create_function(
            &context,
            &[
                (
                    "function_type",
                    create_function_type_attribute(&context, &[Type::index(&context)], &[]),
                ),
                ("arg_attrs", Attribute::parse(&context, "[42]").unwrap()),
            ],
        );

        assert_eq!(
            set_argument_attribute(&mut function, 0, "foo", Attribute::unit(&context)),
            Err(Error::AttributeExpected("dictionary", "42 : i64".into()))
        );
    }

    #[test]
    fn fail_to_set_result_attribute_with_short_result_attributes() {
        let context = create_test_context();
        let mut function = create_function(
            &context,
            &[
                (
                    "function_type",
                    create_function_type_attribute(&context, &[], &[Type::index(&context)]),
                ),
                ("res_attrs", Attribute::parse(&context, "[]").unwrap()),
            ],
        );

        assert_eq!(
            set_result_attribute(&mut function, 0, "foo", Attribute::unit(&context)),
            Err(Error::PositionOutOfBounds {
                name: "array element",
                value: "[]".into(),
                index: 0,
            })
        );
    }

    #[test]
    fn fail_to_set_result_attribute_with_non_dictionary_result_attribute() {
        let context = create_test_context();
        let mut function = create_function(
            &context,
            &[
                (
                    "function_type",
                    create_function_type_attribute(&context, &[], &[Type::index(&context)]),
                ),
                ("res_attrs", Attribute::parse(&context, "[42]").unwrap()),
            ],
        );

        assert_eq!(
            set_result_attribute(&mut function, 0, "foo", Attribute::unit(&context)),
            Err(Error::AttributeExpected("dictionary", "42 : i64".into()))
        );
    }
}
