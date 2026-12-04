use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float64Type,
    is_f64,
    "float64",
    mlirF64TypeGetName,
    mlirFloat64TypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Float64Type::name().as_str(), Ok("builtin.f64"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float64Type::try_from(Type::float64(&context)).unwrap().id(),
            Float64Type::static_type_id()
        );
        assert_ne!(Type::float32(&context).id(), Float64Type::static_type_id());
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float64Type::try_from(Type::float64(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float64Type::try_from(Type::float32(&context)).is_err());
    }
}
