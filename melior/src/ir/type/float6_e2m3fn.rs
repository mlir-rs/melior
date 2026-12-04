use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float6E2m3fnType,
    is_float_6_e_2_m_3_fn,
    "float6 E2M3FN",
    mlirFloat6E2M3FNTypeGetName,
    mlirFloat6E2M3FNTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Float6E2m3fnType::name().as_str(), Ok("builtin.f6E2M3FN"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float6E2m3fnType::try_from(Type::float6_e2m3fn(&context))
                .unwrap()
                .id(),
            Float6E2m3fnType::static_type_id()
        );
        assert_ne!(
            Type::float6_e3m2fn(&context).id(),
            Float6E2m3fnType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float6E2m3fnType::try_from(Type::float6_e2m3fn(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float6E2m3fnType::try_from(Type::float6_e3m2fn(&context)).is_err());
    }
}
