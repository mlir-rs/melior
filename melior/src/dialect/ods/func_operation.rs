use super::func::FuncOperation;
use crate::{
    Error, StringRef,
    ir::{
        Attribute, AttributeLike,
        attribute::{ArrayAttribute, DictionaryAttribute},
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
        if index >= count(&FunctionType::try_from(self.function_type()?.value())?) {
            return Err(Error::PositionOutOfBounds {
                name,
                value: self.as_operation().to_string(),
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
    use super::{super::func, *};
    use crate::{
        Context,
        ir::{
            Location, Region, Type,
            attribute::{IntegerAttribute, StringAttribute, TypeAttribute},
            operation::OperationLike,
        },
        test::create_test_context,
    };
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
        IntegerAttribute::new(Type::parse(context, "i64").unwrap(), 8).into()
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
            &[Attribute::parse(&context, "{}").unwrap()],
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
}
