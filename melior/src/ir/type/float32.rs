use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float32Type,
    is_f32,
    "float32",
    mlirF32TypeGetName,
    mlirFloat32TypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Float32Type::name().as_str(), Ok("builtin.f32"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float32Type::try_from(Type::float32(&context)).unwrap().id(),
            Float32Type::static_type_id()
        );
        assert_ne!(Type::tf32(&context).id(), Float32Type::static_type_id());
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float32Type::try_from(Type::float32(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float32Type::try_from(Type::tf32(&context)).is_err());
    }
}
