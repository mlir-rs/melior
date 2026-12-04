use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Tf32Type,
    is_tf32,
    "TF32",
    mlirTF32TypeGetName,
    mlirFloatTF32TypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Tf32Type::name().as_str(), Ok("builtin.tf32"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Tf32Type::try_from(Type::tf32(&context)).unwrap().id(),
            Tf32Type::static_type_id()
        );
        assert_ne!(Type::float32(&context).id(), Tf32Type::static_type_id());
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Tf32Type::try_from(Type::tf32(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Tf32Type::try_from(Type::float32(&context)).is_err());
    }
}
