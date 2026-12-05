use super::{Attribute, AttributeLike};
use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::{MlirAttribute, mlirTypeAttrGet, mlirTypeAttrGetValue};

/// A type attribute.
#[derive(Clone, Copy, Hash)]
pub struct TypeAttribute<'c> {
    attribute: Attribute<'c>,
}

impl<'c> TypeAttribute<'c> {
    /// Creates a type attribute.
    pub fn new(r#type: Type<'c>) -> Self {
        unsafe { Self::from_raw(mlirTypeAttrGet(r#type.to_raw())) }
    }

    /// Returns a type value.
    pub fn value(&self) -> Type<'c> {
        unsafe { Type::from_raw(mlirTypeAttrGetValue(self.to_raw())) }
    }
}

attribute_traits!(TypeAttribute, is_type, "type");

class_functions!(
    TypeAttribute,
    "type attribute",
    name = mlirTypeAttrGetName,
    type_id = mlirTypeAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn value() {
        let context = create_test_context();
        let r#type = Type::index(&context);

        assert_eq!(TypeAttribute::new(r#type).value(), r#type);
    }

    #[test]
    fn name() {
        assert_eq!(TypeAttribute::name().as_str(), Ok("builtin.type"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            TypeAttribute::new(Type::index(&context)).type_id(),
            TypeAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::unit(&context).type_id(),
            TypeAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();
        let attribute: Attribute = TypeAttribute::new(Type::index(&context)).into();

        assert!(TypeAttribute::try_from(attribute).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();
        let attribute = Attribute::unit(&context);

        assert!(TypeAttribute::try_from(attribute).is_err());
    }
}
