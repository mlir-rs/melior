use crate::{
    Error, StringRef,
    ir::{
        Attribute, AttributeLike, Operation,
        attribute::{ArrayAttribute, DictionaryAttribute, TypeAttribute},
        operation::OperationLike,
        r#type::FunctionType,
    },
};
use mlir_sys::{mlirFuncSetArgAttr, mlirFuncSetResultAttr};

/// A function.
#[derive(Debug)]
pub struct Function<'c> {
    operation: Operation<'c>,
}

impl<'c> Function<'c> {
    /// Sets an attribute of an argument.
    pub fn set_argument_attribute(
        &mut self,
        index: usize,
        name: &str,
        attribute: Attribute<'c>,
    ) -> Result<(), Error> {
        self.check_attribute_index(
            index,
            "function argument",
            FunctionType::input_count,
            "arg_attrs",
        )?;

        unsafe {
            mlirFuncSetArgAttr(
                self.operation.to_raw(),
                index as isize,
                StringRef::new(name).to_raw(),
                attribute.to_raw(),
            )
        }

        Ok(())
    }

    /// Sets an attribute of a result.
    pub fn set_result_attribute(
        &mut self,
        index: usize,
        name: &str,
        attribute: Attribute<'c>,
    ) -> Result<(), Error> {
        self.check_attribute_index(
            index,
            "function result",
            FunctionType::result_count,
            "res_attrs",
        )?;

        unsafe {
            mlirFuncSetResultAttr(
                self.operation.to_raw(),
                index as isize,
                StringRef::new(name).to_raw(),
                attribute.to_raw(),
            )
        }

        Ok(())
    }

    /// Returns an operation.
    pub const fn as_operation(&self) -> &Operation<'c> {
        &self.operation
    }

    fn check_attribute_index(
        &self,
        index: usize,
        name: &'static str,
        count: fn(&FunctionType<'c>) -> usize,
        attributes_name: &str,
    ) -> Result<(), Error> {
        if index
            >= count(&FunctionType::try_from(
                TypeAttribute::try_from(self.operation.attribute("function_type")?)?.value(),
            )?)
        {
            return Err(Error::PositionOutOfBounds {
                name,
                value: self.operation.to_string(),
                index,
            });
        } else if let Ok(attributes) = self.operation.attribute(attributes_name) {
            DictionaryAttribute::try_from(ArrayAttribute::try_from(attributes)?.element(index)?)?;
        }

        Ok(())
    }
}

impl<'c> TryFrom<Operation<'c>> for Function<'c> {
    type Error = Operation<'c>;

    fn try_from(operation: Operation<'c>) -> Result<Self, Self::Error> {
        let context = operation.context();

        if operation.name().as_string_ref().as_str() == Ok("func.func")
            && operation.type_id().is_some()
            && !unsafe { context.to_ref() }
                .get_or_load_dialect("func")
                .is_extensible()
        {
            Ok(Self { operation })
        } else {
            Err(operation)
        }
    }
}

impl<'c> From<Function<'c>> for Operation<'c> {
    fn from(function: Function<'c>) -> Self {
        function.operation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Context,
        dialect::{DialectHandle, DialectRegistry, func},
        ir::{
            Identifier, Location, Module, Region, Type,
            attribute::{IntegerAttribute, StringAttribute},
            operation::{OperationBuilder, OperationMutLike},
            r#type::IntegerType,
        },
        test::create_test_context,
        utility::{load_irdl_dialects, register_all_dialects},
    };
    use mlir_sys::mlirGetDialectHandle__irdl__;
    use pretty_assertions::assert_eq;

    fn create_function_operation<'c>(
        context: &'c Context,
        inputs: &[Type<'c>],
        results: &[Type<'c>],
    ) -> Operation<'c> {
        func::func(
            context,
            StringAttribute::new(context, "foo"),
            TypeAttribute::new(FunctionType::new(context, inputs, results).into()),
            Region::new(),
            &[(
                Identifier::new(context, "sym_visibility"),
                StringAttribute::new(context, "private").into(),
            )],
            Location::unknown(context),
        )
    }

    fn create_function<'c>(
        context: &'c Context,
        inputs: &[Type<'c>],
        results: &[Type<'c>],
    ) -> Function<'c> {
        Function::try_from(create_function_operation(context, inputs, results)).unwrap()
    }

    fn create_alignment(context: &Context) -> Attribute<'_> {
        IntegerAttribute::new(IntegerType::new(context, 64).into(), 8).into()
    }

    #[test]
    fn set_argument_attribute() {
        let context = create_test_context();
        let index_type = Type::index(&context);
        let mut function = create_function(&context, &[index_type, index_type], &[]);

        function
            .set_argument_attribute(1, "llvm.align", create_alignment(&context))
            .unwrap();

        assert_eq!(
            function.as_operation().attribute("arg_attrs"),
            Ok(Attribute::parse(&context, "[{}, {llvm.align = 8 : i64}]").unwrap())
        );
        assert!(function.as_operation().verify());
    }

    #[test]
    fn set_result_attribute() {
        let context = create_test_context();
        let index_type = Type::index(&context);
        let mut function = create_function(&context, &[], &[index_type, index_type]);

        function
            .set_result_attribute(0, "llvm.align", create_alignment(&context))
            .unwrap();

        assert_eq!(
            function.as_operation().attribute("res_attrs"),
            Ok(Attribute::parse(&context, "[{llvm.align = 8 : i64}, {}]").unwrap())
        );
        assert!(function.as_operation().verify());
    }

    #[test]
    fn convert_into_operation() {
        let context = create_test_context();
        let function = create_function(&context, &[], &[]);
        let string = function.as_operation().to_string();

        assert_eq!(Operation::from(function).to_string(), string);
    }

    #[test]
    fn fail_to_set_argument_attribute_out_of_bounds() {
        let context = create_test_context();
        let mut function = create_function(&context, &[Type::index(&context)], &[]);

        assert_eq!(
            function.set_argument_attribute(1, "foo", Attribute::unit(&context)),
            Err(Error::PositionOutOfBounds {
                name: "function argument",
                value: function.as_operation().to_string(),
                index: 1,
            })
        );
    }

    #[test]
    fn fail_to_set_result_attribute_out_of_bounds() {
        let context = create_test_context();
        let mut function = create_function(&context, &[Type::index(&context)], &[]);

        assert_eq!(
            function.set_result_attribute(0, "foo", Attribute::unit(&context)),
            Err(Error::PositionOutOfBounds {
                name: "function result",
                value: function.as_operation().to_string(),
                index: 0,
            })
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_without_function_type() {
        let context = create_test_context();
        let mut function = Function::try_from(
            OperationBuilder::new("func.func", Location::unknown(&context))
                .add_regions([Region::new()])
                .build()
                .unwrap(),
        )
        .unwrap();

        assert_eq!(
            function.set_argument_attribute(0, "foo", Attribute::unit(&context)),
            Err(Error::AttributeNotFound("function_type".into()))
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_with_non_function_type() {
        let context = create_test_context();
        let mut operation = create_function_operation(&context, &[Type::index(&context)], &[]);

        operation.set_attribute(
            "function_type",
            TypeAttribute::new(Type::index(&context)).into(),
        );

        assert_eq!(
            Function::try_from(operation)
                .unwrap()
                .set_argument_attribute(0, "foo", Attribute::unit(&context)),
            Err(Error::TypeExpected("function", "index".into()))
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_with_short_argument_attributes() {
        let context = create_test_context();
        let index_type = Type::index(&context);
        let mut operation = create_function_operation(&context, &[index_type, index_type], &[]);

        operation.set_attribute(
            "arg_attrs",
            ArrayAttribute::new(&context, &[DictionaryAttribute::new(&context, &[]).into()]).into(),
        );

        assert_eq!(
            Function::try_from(operation)
                .unwrap()
                .set_argument_attribute(1, "foo", Attribute::unit(&context)),
            Err(Error::PositionOutOfBounds {
                name: "array element",
                value: "[{}]".into(),
                index: 1,
            })
        );
    }

    #[test]
    fn fail_to_set_result_attribute_with_short_result_attributes() {
        let context = create_test_context();
        let mut operation = create_function_operation(&context, &[], &[Type::index(&context)]);

        operation.set_attribute("res_attrs", ArrayAttribute::new(&context, &[]).into());

        assert_eq!(
            Function::try_from(operation).unwrap().set_result_attribute(
                0,
                "foo",
                Attribute::unit(&context)
            ),
            Err(Error::PositionOutOfBounds {
                name: "array element",
                value: "[]".into(),
                index: 0,
            })
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_with_non_dictionary_argument_attribute() {
        let context = create_test_context();
        let mut operation = create_function_operation(&context, &[Type::index(&context)], &[]);

        operation.set_attribute(
            "arg_attrs",
            ArrayAttribute::new(&context, &[Attribute::parse(&context, "42").unwrap()]).into(),
        );

        assert_eq!(
            Function::try_from(operation)
                .unwrap()
                .set_argument_attribute(0, "foo", Attribute::unit(&context)),
            Err(Error::AttributeExpected("dictionary", "42 : i64".into()))
        );
    }

    #[test]
    fn fail_to_set_result_attribute_with_non_dictionary_result_attribute() {
        let context = create_test_context();
        let mut operation = create_function_operation(&context, &[], &[Type::index(&context)]);

        operation.set_attribute(
            "res_attrs",
            ArrayAttribute::new(&context, &[Attribute::parse(&context, "42").unwrap()]).into(),
        );

        assert_eq!(
            Function::try_from(operation).unwrap().set_result_attribute(
                0,
                "foo",
                Attribute::unit(&context)
            ),
            Err(Error::AttributeExpected("dictionary", "42 : i64".into()))
        );
    }

    #[test]
    fn fail_to_convert_other_operation() {
        let context = create_test_context();
        let operation = func::r#return(&[], Location::unknown(&context));
        let string = operation.to_string();

        assert_eq!(
            Function::try_from(operation).unwrap_err().to_string(),
            string
        );
    }

    #[test]
    fn fail_to_convert_function_without_dialect() {
        let context = Context::new();
        let operation = create_function_operation(&context, &[Type::index(&context)], &[]);
        let string = operation.to_string();

        assert_eq!(
            Function::try_from(operation).unwrap_err().to_string(),
            string
        );
    }

    #[test]
    fn fail_to_convert_unregistered_function() {
        let registry = DialectRegistry::new();
        register_all_dialects(&registry);
        let context = Context::new();
        context.append_dialect_registry(&registry);
        context.set_allow_unregistered_dialects(true);
        let dialect_count = context.loaded_dialect_count();

        assert!(
            Function::try_from(create_function_operation(
                &context,
                &[Type::index(&context)],
                &[]
            ))
            .is_err()
        );
        assert_eq!(context.loaded_dialect_count(), dialect_count);
    }

    #[test]
    fn fail_to_convert_irdl_function() {
        let registry = DialectRegistry::new();
        unsafe { DialectHandle::from_raw(mlirGetDialectHandle__irdl__()) }
            .insert_dialect(&registry);
        let context = Context::new();
        context.append_dialect_registry(&registry);

        assert!(load_irdl_dialects(
            &Module::parse(&context, "irdl.dialect @func { irdl.operation @func {} }").unwrap()
        ));
        assert!(
            Function::try_from(create_function_operation(
                &context,
                &[Type::index(&context)],
                &[]
            ))
            .is_err()
        );
    }
}
