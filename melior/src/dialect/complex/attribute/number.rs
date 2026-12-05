use crate::{
    Error,
    ir::{Attribute, AttributeLike},
};
use mlir_sys::MlirAttribute;

dialect_attribute!(
    /// A complex number attribute.
    NumberAttribute,
    mlirAttributeIsAComplex,
    "complex number",
    type_id = mlirComplexAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            Attribute::parse(&context, "#complex.number<:f64 1.0, 2.0>")
                .unwrap()
                .type_id(),
            NumberAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::parse(&context, "1.0 : f64").unwrap().type_id(),
            NumberAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            NumberAttribute::try_from(
                Attribute::parse(&context, "#complex.number<:f64 1.0, 2.0>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            NumberAttribute::try_from(Attribute::parse(&context, "1.0 : f64").unwrap()).is_err()
        );
    }
}
