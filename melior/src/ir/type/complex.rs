use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::{MlirType, mlirComplexTypeGet, mlirComplexTypeGetElementType};

/// A complex type.
#[derive(Clone, Copy, Debug, Hash)]
pub struct ComplexType<'c> {
    r#type: Type<'c>,
}

impl<'c> ComplexType<'c> {
    /// Creates a complex type.
    ///
    /// Its element type must be an integer or float type.
    pub fn new(r#type: Type<'c>) -> Result<Self, Error> {
        if r#type.is_integer() || r#type.is_float() {
            Ok(unsafe { Self::from_raw(mlirComplexTypeGet(r#type.to_raw())) })
        } else {
            Err(Error::TypeExpected("integer or float", r#type.to_string()))
        }
    }

    /// Returns an element type.
    pub fn element(&self) -> Type<'c> {
        unsafe { Type::from_raw(mlirComplexTypeGetElementType(self.r#type.to_raw())) }
    }
}

type_traits!(ComplexType, is_complex, "complex");

class_functions!(
    ComplexType,
    "complex type",
    name = mlirComplexTypeGetName,
    type_id = mlirComplexTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Context,
        ir::r#type::{IntegerType, RankedTensorType},
    };

    #[test]
    fn new() {
        let context = Context::new();

        assert_eq!(
            Type::from(ComplexType::new(Type::float32(&context)).unwrap()),
            Type::parse(&context, "complex<f32>").unwrap()
        );
    }

    #[test]
    fn new_with_integer() {
        let context = Context::new();

        assert_eq!(
            Type::from(ComplexType::new(IntegerType::new(&context, 32).into()).unwrap()),
            Type::parse(&context, "complex<i32>").unwrap()
        );
    }

    #[test]
    fn fail_to_create_with_index() {
        let context = Context::new();

        assert_eq!(
            ComplexType::new(Type::index(&context)).unwrap_err(),
            Error::TypeExpected("integer or float", "index".into())
        );
    }

    #[test]
    fn fail_to_create_with_tensor() {
        let context = Context::new();

        assert_eq!(
            ComplexType::new(RankedTensorType::new(&[2], Type::float32(&context), None).into())
                .unwrap_err(),
            Error::TypeExpected("integer or float", "tensor<2xf32>".into())
        );
    }

    #[test]
    fn element() {
        let context = Context::new();
        let r#type = Type::float64(&context);

        assert_eq!(ComplexType::new(r#type).unwrap().element(), r#type);
    }

    #[test]
    fn name() {
        assert_eq!(ComplexType::name().as_str(), Ok("builtin.complex"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            ComplexType::new(Type::float32(&context)).unwrap().id(),
            ComplexType::static_type_id()
        );
        assert_ne!(Type::index(&context).id(), ComplexType::static_type_id());
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(ComplexType::try_from(Type::parse(&context, "complex<f32>").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(ComplexType::try_from(Type::float32(&context)).is_err());
    }
}
