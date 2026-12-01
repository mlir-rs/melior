use crate::{
    Error, StringRef,
    dialect::ods::func::FuncOperation,
    ir::{
        Attribute, AttributeLike,
        attribute::{ArrayAttribute, DictionaryAttribute},
        operation::OperationLike,
        r#type::FunctionType,
    },
};
use mlir_sys::{mlirFuncSetArgAttr, mlirFuncSetResultAttr};

impl<'c> FuncOperation<'c> {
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
            self.arg_attrs().ok(),
        )?;

        unsafe {
            mlirFuncSetArgAttr(
                self.as_operation().to_raw(),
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
            self.res_attrs().ok(),
        )?;

        unsafe {
            mlirFuncSetResultAttr(
                self.as_operation().to_raw(),
                index as isize,
                StringRef::new(name).to_raw(),
                attribute.to_raw(),
            )
        }

        Ok(())
    }

    fn check_attribute_index(
        &self,
        index: usize,
        name: &'static str,
        count: fn(&FunctionType<'c>) -> usize,
        attributes: Option<ArrayAttribute<'c>>,
    ) -> Result<(), Error> {
        let operation = self.as_operation();
        let context = operation.context();

        if operation.type_id().is_none()
            || unsafe { context.to_ref() }
                .get_or_load_dialect("func")
                .is_extensible()
        {
            return Err(Error::OperationExpected("func.func", operation.to_string()));
        } else if index >= count(&FunctionType::try_from(self.function_type()?.value())?) {
            return Err(Error::PositionOutOfBounds {
                name,
                value: operation.to_string(),
                index,
            });
        } else if let Some(attributes) = attributes {
            DictionaryAttribute::try_from(attributes.element(index)?)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Context,
        dialect::{DialectHandle, DialectRegistry, ods::func},
        ir::{
            Identifier, Location, Module, Region, Type,
            attribute::{IntegerAttribute, StringAttribute, TypeAttribute},
            operation::OperationBuilder,
            r#type::IntegerType,
        },
        test::create_test_context,
        utility::{load_irdl_dialects, register_all_dialects},
    };
    use mlir_sys::mlirGetDialectHandle__irdl__;
    use pretty_assertions::assert_eq;

    fn create_function<'c>(
        context: &'c Context,
        inputs: &[Type<'c>],
        results: &[Type<'c>],
    ) -> FuncOperation<'c> {
        let mut function = func::func(
            context,
            Region::new(),
            StringAttribute::new(context, "foo"),
            TypeAttribute::new(FunctionType::new(context, inputs, results).into()),
            Location::unknown(context),
        );

        function.set_sym_visibility(StringAttribute::new(context, "private"));

        function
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
            function.arg_attrs().map(Attribute::from),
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
            function.res_attrs().map(Attribute::from),
            Ok(Attribute::parse(&context, "[{llvm.align = 8 : i64}, {}]").unwrap())
        );
        assert!(function.as_operation().verify());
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
        let mut function = FuncOperation::try_from(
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
        let mut function = create_function(&context, &[Type::index(&context)], &[]);

        function.set_function_type(TypeAttribute::new(Type::index(&context)));

        assert_eq!(
            function.set_argument_attribute(0, "foo", Attribute::unit(&context)),
            Err(Error::TypeExpected("function", "index".into()))
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_with_short_argument_attributes() {
        let context = create_test_context();
        let index_type = Type::index(&context);
        let mut function = create_function(&context, &[index_type, index_type], &[]);

        function.set_arg_attrs(ArrayAttribute::new(
            &context,
            &[DictionaryAttribute::new(&context, &[]).into()],
        ));

        assert_eq!(
            function.set_argument_attribute(1, "foo", Attribute::unit(&context)),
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
        let mut function = create_function(&context, &[], &[Type::index(&context)]);

        function.set_res_attrs(ArrayAttribute::new(&context, &[]));

        assert_eq!(
            function.set_result_attribute(0, "foo", Attribute::unit(&context)),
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
        let mut function = create_function(&context, &[Type::index(&context)], &[]);

        function.set_arg_attrs(ArrayAttribute::new(
            &context,
            &[Attribute::parse(&context, "42").unwrap()],
        ));

        assert_eq!(
            function.set_argument_attribute(0, "foo", Attribute::unit(&context)),
            Err(Error::AttributeExpected("dictionary", "42 : i64".into()))
        );
    }

    #[test]
    fn fail_to_set_result_attribute_with_non_dictionary_result_attribute() {
        let context = create_test_context();
        let mut function = create_function(&context, &[], &[Type::index(&context)]);

        function.set_res_attrs(ArrayAttribute::new(
            &context,
            &[Attribute::parse(&context, "42").unwrap()],
        ));

        assert_eq!(
            function.set_result_attribute(0, "foo", Attribute::unit(&context)),
            Err(Error::AttributeExpected("dictionary", "42 : i64".into()))
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_of_function_without_dialect() {
        let context = Context::new();
        let mut function = create_function(&context, &[Type::index(&context)], &[]);

        assert_eq!(
            function.set_argument_attribute(0, "foo", Attribute::unit(&context)),
            Err(Error::OperationExpected(
                "func.func",
                function.as_operation().to_string()
            ))
        );
    }

    #[test]
    fn fail_to_set_argument_attribute_of_unregistered_function() {
        let registry = DialectRegistry::new();
        register_all_dialects(&registry);
        let context = Context::new();
        context.append_dialect_registry(&registry);
        context.set_allow_unregistered_dialects(true);
        let dialect_count = context.loaded_dialect_count();
        let mut function = FuncOperation::try_from(
            OperationBuilder::new("func.func", Location::unknown(&context))
                .add_attributes(&[(
                    Identifier::new(&context, "function_type"),
                    TypeAttribute::new(
                        FunctionType::new(&context, &[Type::index(&context)], &[]).into(),
                    )
                    .into(),
                )])
                .add_regions([Region::new()])
                .build()
                .unwrap(),
        )
        .unwrap();

        assert_eq!(
            function.set_argument_attribute(0, "foo", Attribute::unit(&context)),
            Err(Error::OperationExpected(
                "func.func",
                function.as_operation().to_string()
            ))
        );
        assert_eq!(context.loaded_dialect_count(), dialect_count);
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

        let mut function = create_function(&context, &[Type::index(&context)], &[]);

        assert_eq!(
            function.set_argument_attribute(0, "foo", Attribute::unit(&context)),
            Err(Error::OperationExpected(
                "func.func",
                function.as_operation().to_string()
            ))
        );
    }
}
