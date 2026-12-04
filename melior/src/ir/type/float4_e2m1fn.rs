use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float4E2m1fnType,
    is_float_4_e_2_m_1_fn,
    "float4 E2M1FN",
    mlirFloat4E2M1FNTypeGetName,
    mlirFloat4E2M1FNTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Float4E2m1fnType::name().as_str(), Ok("builtin.f4E2M1FN"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float4E2m1fnType::try_from(Type::float4_e2m1fn(&context))
                .unwrap()
                .id(),
            Float4E2m1fnType::static_type_id()
        );
        assert_ne!(
            Type::float6_e2m3fn(&context).id(),
            Float4E2m1fnType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float4E2m1fnType::try_from(Type::float4_e2m1fn(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float4E2m1fnType::try_from(Type::float6_e2m3fn(&context)).is_err());
    }
}
