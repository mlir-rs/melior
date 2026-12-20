use super::{Attribute, AttributeLike};
use crate::{
    Error,
    ir::{Type, TypeLike, r#type::IntegerType},
};
use mlir_sys::{
    MlirAttribute, mlirIntegerAttrGet, mlirIntegerAttrGetFromWords,
    mlirIntegerAttrGetValueBitWidth, mlirIntegerAttrGetValueInt, mlirIntegerAttrGetValueNumWords,
    mlirIntegerAttrGetValueSInt, mlirIntegerAttrGetValueUInt, mlirIntegerAttrGetValueWords,
};

/// An integer attribute.
#[derive(Clone, Copy, Hash)]
pub struct IntegerAttribute<'c> {
    attribute: Attribute<'c>,
}

impl<'c> IntegerAttribute<'c> {
    /// Creates an integer attribute.
    // TODO Check that the type is an integer or index type.
    pub fn new(r#type: Type<'c>, integer: i64) -> Self {
        unsafe { Self::from_raw(mlirIntegerAttrGet(r#type.to_raw(), integer)) }
    }

    /// Creates an integer attribute from words.
    ///
    /// Words hold a value in two's complement, least significant first, and its
    /// sign comes from the type. Missing words are zero and bits above the bit
    /// width of the type are dropped.
    pub fn from_words(r#type: IntegerType<'c>, words: &[u64]) -> Self {
        unsafe {
            Self::from_raw(mlirIntegerAttrGetFromWords(
                r#type.to_raw(),
                u32::try_from(words.len()).unwrap_or(u32::MAX),
                if words.is_empty() { &0 } else { words.as_ptr() },
            ))
        }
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

    /// Returns words of a value in two's complement, least significant first.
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
    use crate::test::create_test_context;
    use pretty_assertions::{assert_eq, assert_ne};

    #[test]
    fn from_words() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(IntegerAttribute::from_words(
                IntegerType::new(&context, 64),
                &[42]
            )),
            Attribute::parse(&context, "42 : i64").unwrap()
        );
    }

    #[test]
    fn from_words_with_one_bit_integer() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(IntegerAttribute::from_words(
                IntegerType::new(&context, 1),
                &[1]
            )),
            Attribute::parse(&context, "true").unwrap()
        );
    }

    #[test]
    fn from_words_with_zero_width_integer() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(IntegerAttribute::from_words(
                IntegerType::new(&context, 0),
                &[]
            )),
            Attribute::parse(&context, "0 : i0").unwrap()
        );
    }

    #[test]
    fn from_words_without_words() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(IntegerAttribute::from_words(
                IntegerType::new(&context, 64),
                &[]
            )),
            Attribute::parse(&context, "0 : i64").unwrap()
        );
    }

    #[test]
    fn from_words_with_missing_word() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(IntegerAttribute::from_words(
                IntegerType::new(&context, 128),
                &[42]
            )),
            Attribute::parse(&context, "42 : i128").unwrap()
        );
    }

    #[test]
    fn from_words_with_extra_word() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(IntegerAttribute::from_words(
                IntegerType::new(&context, 64),
                &[42, 1]
            )),
            Attribute::parse(&context, "42 : i64").unwrap()
        );
    }

    #[test]
    fn from_words_with_word_for_zero_width_integer() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(IntegerAttribute::from_words(
                IntegerType::new(&context, 0),
                &[42]
            )),
            Attribute::parse(&context, "0 : i0").unwrap()
        );
    }

    #[test]
    fn from_words_with_sign_extended_word() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(IntegerAttribute::from_words(
                IntegerType::signed(&context, 8),
                &[-1i64 as u64]
            )),
            Attribute::parse(&context, "-1 : si8").unwrap()
        );
    }

    #[test]
    fn from_words_with_bits_above_bit_width() {
        let context = create_test_context();
        let attribute =
            IntegerAttribute::from_words(IntegerType::new(&context, 65), &[u64::MAX, u64::MAX]);

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "-1 : i65").unwrap()
        );
        assert_eq!(attribute.words(), [u64::MAX, 1]);
    }

    #[test]
    fn from_words_with_unsigned_128_bit_integer() {
        let context = create_test_context();
        let words = [u64::MAX, u64::MAX];
        let attribute = IntegerAttribute::from_words(IntegerType::unsigned(&context, 128), &words);

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "340282366920938463463374607431768211455 : ui128").unwrap()
        );
        assert_eq!(attribute.words(), words);
    }

    #[test]
    fn from_words_with_signed_128_bit_integer() {
        let context = create_test_context();
        let words = [0, 1 << 63];
        let attribute = IntegerAttribute::from_words(IntegerType::signed(&context, 128), &words);

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "-170141183460469231731687303715884105728 : si128").unwrap()
        );
        assert_eq!(attribute.words(), words);
    }

    #[test]
    fn from_words_with_256_bit_integer() {
        let context = create_test_context();
        let words = [
            0x0123456789abcdef,
            0xfedcba9876543210,
            0x0f1e2d3c4b5a6978,
            0x8796a5b4c3d2e1f0,
        ];
        let attribute = IntegerAttribute::from_words(IntegerType::new(&context, 256), &words);

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(
                &context,
                "-54463683957298205881031560210632595531391058809852965538225256964595693924881 : i256"
            )
            .unwrap()
        );
        assert_eq!(attribute.words(), words);
    }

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
    fn bit_width_of_bool() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::try_from(Attribute::parse(&context, "true").unwrap())
                .unwrap()
                .bit_width(),
            1
        );
    }

    #[test]
    fn bit_width_of_index() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::try_from(Attribute::parse(&context, "-2 : index").unwrap())
                .unwrap()
                .bit_width(),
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
    fn bit_width_of_zero_width_integer() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::try_from(Attribute::parse(&context, "0 : i0").unwrap())
                .unwrap()
                .bit_width(),
            0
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
    fn words_of_bool() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::try_from(Attribute::parse(&context, "true").unwrap())
                .unwrap()
                .words(),
            [1]
        );
    }

    #[test]
    fn words_of_index() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::try_from(Attribute::parse(&context, "-2 : index").unwrap())
                .unwrap()
                .words(),
            [u64::MAX - 1]
        );
    }

    #[test]
    fn words_of_wide_integer() {
        let context = create_test_context();

        assert_eq!(
            IntegerAttribute::try_from(Attribute::parse(&context, "-1 : si65").unwrap())
                .unwrap()
                .words(),
            [u64::MAX, 1]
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
