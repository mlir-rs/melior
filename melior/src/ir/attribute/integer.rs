use super::{Attribute, AttributeLike};
use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::{
    MlirAttribute, mlirIntegerAttrGet, mlirIntegerAttrGetValueBitWidth, mlirIntegerAttrGetValueInt,
    mlirIntegerAttrGetValueNumWords, mlirIntegerAttrGetValueSInt, mlirIntegerAttrGetValueUInt,
    mlirIntegerAttrGetValueWords,
};

/// An integer attribute.
#[derive(Clone, Copy, Hash)]
pub struct IntegerAttribute<'c> {
    attribute: Attribute<'c>,
}

impl<'c> IntegerAttribute<'c> {
    /// Creates an integer attribute.
    pub fn new(r#type: Type<'c>, integer: i64) -> Self {
        unsafe { Self::from_raw(mlirIntegerAttrGet(r#type.to_raw(), integer)) }
    }

    /// Returns a value.
    pub fn value(&self) -> i64 {
        unsafe { mlirIntegerAttrGetValueInt(self.to_raw()) }
    }

    /// Returns a value as a signed integer.
    pub fn signed_value(&self) -> i64 {
        unsafe { mlirIntegerAttrGetValueSInt(self.to_raw()) }
    }

    /// Returns a value as an unsigned integer.
    pub fn unsigned_value(&self) -> u64 {
        unsafe { mlirIntegerAttrGetValueUInt(self.to_raw()) }
    }

    /// Returns a bit width of a value.
    pub fn bit_width(&self) -> u32 {
        unsafe { mlirIntegerAttrGetValueBitWidth(self.to_raw()) }
    }

    /// Returns words of a value, least significant first.
    pub fn words(&self) -> Vec<u64> {
        let mut words = vec![0; unsafe { mlirIntegerAttrGetValueNumWords(self.to_raw()) } as usize];

        unsafe { mlirIntegerAttrGetValueWords(self.to_raw(), words.as_mut_ptr()) }

        words
    }
}

attribute_traits!(IntegerAttribute, is_integer, "integer");

class_functions!(
    IntegerAttribute,
    "integer attribute",
    name = mlirIntegerAttrGetName,
    type_id = mlirIntegerAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ir::r#type::IntegerType, test::create_test_context};
    use pretty_assertions::{assert_eq, assert_ne};

    #[test]
    fn value() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::new(IntegerType::new(&context, 64).into(), 42).value(),
            42
        );
    }

    #[test]
    fn bit_width() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::new(IntegerType::new(&context, 64).into(), 42).bit_width(),
            64
        );
    }

    #[test]
    fn bit_width_of_wide_integer() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::try_from(Attribute::parse(&context, "42 : i256").unwrap())
                .unwrap()
                .bit_width(),
            256
        );
    }

    #[test]
    fn words() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::new(IntegerType::new(&context, 64).into(), 42).words(),
            [42]
        );
    }

    #[test]
    fn words_of_wide_integer() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::try_from(Attribute::parse(&context, "-2 : si128").unwrap())
                .unwrap()
                .words(),
            [u64::MAX - 1, u64::MAX]
        );
    }

    #[test]
    fn words_of_zero_width_integer() {
        let context = create_test_context();

        assert!(
            IntegerAttribute::try_from(Attribute::parse(&context, "0 : i0").unwrap())
                .unwrap()
                .words()
                .is_empty()
        );
    }

    #[test]
    fn name() {
        assert_eq!(IntegerAttribute::name().as_str(), Ok("builtin.integer"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::new(IntegerType::new(&context, 64).into(), 42).type_id(),
            IntegerAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::unit(&context).type_id(),
            IntegerAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();
        let attribute: Attribute =
            IntegerAttribute::new(IntegerType::new(&context, 64).into(), 42).into();

        assert!(IntegerAttribute::try_from(attribute).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();
        let attribute = Attribute::unit(&context);

        assert!(IntegerAttribute::try_from(attribute).is_err());
    }
}
