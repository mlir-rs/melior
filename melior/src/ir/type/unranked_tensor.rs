use super::TypeLike;
use crate::{
    Error,
    ir::{Location, Type},
};
use mlir_sys::{
    MlirType, mlirShapedTypeGetElementType, mlirUnrankedTensorTypeGet,
    mlirUnrankedTensorTypeGetChecked,
};

/// An unranked tensor type.
#[derive(Clone, Copy, Debug, Hash)]
pub struct UnrankedTensorType<'c> {
    r#type: Type<'c>,
}

impl<'c> UnrankedTensorType<'c> {
    /// Creates an unranked tensor type.
    pub fn new(r#type: Type<'c>) -> Self {
        unsafe { Self::from_raw(mlirUnrankedTensorTypeGet(r#type.to_raw())) }
    }

    /// Creates an unranked tensor type with diagnostics.
    pub fn checked(location: Location<'c>, r#type: Type<'c>) -> Option<Self> {
        unsafe {
            Type::from_option_raw(mlirUnrankedTensorTypeGetChecked(
                location.to_raw(),
                r#type.to_raw(),
            ))
        }
        .map(|r#type| Self { r#type })
    }

    /// Returns an element type.
    pub fn element(&self) -> Type<'c> {
        unsafe { Type::from_raw(mlirShapedTypeGetElementType(self.r#type.to_raw())) }
    }
}

type_traits!(UnrankedTensorType, is_unranked_tensor, "unranked tensor");

class_functions!(
    UnrankedTensorType,
    "unranked tensor type",
    name = mlirUnrankedTensorTypeGetName,
    type_id = mlirUnrankedTensorTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Context, ir::r#type::RankedTensorType};

    #[test]
    fn new() {
        let context = Context::new();

        assert_eq!(
            Type::from(UnrankedTensorType::new(Type::float32(&context))),
            Type::parse(&context, "tensor<*xf32>").unwrap()
        );
    }

    #[test]
    fn checked() {
        let context = Context::new();

        assert_eq!(
            UnrankedTensorType::checked(Location::unknown(&context), Type::float32(&context))
                .map(Type::from),
            Type::parse(&context, "tensor<*xf32>")
        );
    }

    #[test]
    fn fail_to_create_checked_with_invalid_element() {
        let context = Context::new();

        assert_eq!(
            UnrankedTensorType::checked(Location::unknown(&context), Type::none(&context))
                .map(Type::from),
            None
        );
    }

    #[test]
    fn element() {
        let context = Context::new();
        let r#type = Type::float32(&context);

        assert_eq!(UnrankedTensorType::new(r#type).element(), r#type);
    }

    #[test]
    fn name() {
        assert_eq!(
            UnrankedTensorType::name().as_str(),
            Ok("builtin.unranked_tensor")
        );
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            UnrankedTensorType::new(Type::float32(&context)).id(),
            UnrankedTensorType::static_type_id()
        );
        assert_ne!(
            Type::index(&context).id(),
            UnrankedTensorType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(
            UnrankedTensorType::try_from(Type::parse(&context, "tensor<*xf32>").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(
            UnrankedTensorType::try_from(Type::from(RankedTensorType::new(
                &[2],
                Type::float32(&context),
                None
            )))
            .is_err()
        );
    }
}
