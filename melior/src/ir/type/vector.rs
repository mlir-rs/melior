use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

/// A vector type.
#[derive(Clone, Copy, Debug, Hash)]
pub struct VectorType<'c> {
    r#type: Type<'c>,
}

type_traits!(VectorType, is_vector, "vector");

class_functions!(
    VectorType,
    "vector type",
    name = mlirVectorTypeGetName,
    type_id = mlirVectorTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Context, ir::r#type::RankedTensorType};

    #[test]
    fn name() {
        assert_eq!(VectorType::name().as_str(), Ok("builtin.vector"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Type::vector(&[4], Type::float32(&context)).id(),
            VectorType::static_type_id()
        );
        assert_eq!(
            Type::vector_scalable(&[4], &[true], Type::float32(&context))
                .unwrap()
                .id(),
            VectorType::static_type_id()
        );
        assert_ne!(
            RankedTensorType::new(&[4], Type::float32(&context), None).id(),
            VectorType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(VectorType::try_from(Type::vector(&[4], Type::float32(&context))).is_ok());
    }

    #[test]
    fn try_from_accepts_scalable_vector() {
        let context = Context::new();

        assert!(
            VectorType::try_from(
                Type::vector_scalable(&[4], &[true], Type::float32(&context)).unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(VectorType::try_from(Type::parse(&context, "tensor<4xf32>").unwrap()).is_err());
    }
}
