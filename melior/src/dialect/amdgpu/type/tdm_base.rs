use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An AMDGPU TDM base type.
    TdmBaseType,
    // spell-checker: disable
    mlirTypeIsAAMDGPUTDMBaseType,
    "AMDGPU TDM base",
    mlirAMDGPUTDMBaseTypeGetName,
    mlirAMDGPUTDMBaseTypeGetTypeID,
    // spell-checker: enable
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(TdmBaseType::name().as_str(), Ok("amdgpu.tdm_base"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            TdmBaseType::try_from(Type::parse(&context, "!amdgpu.tdm_base<i32>").unwrap())
                .unwrap()
                .id(),
            TdmBaseType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!amdgpu.tdm_descriptor")
                .unwrap()
                .id(),
            TdmBaseType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            TdmBaseType::try_from(Type::parse(&context, "!amdgpu.tdm_base<i32>").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            TdmBaseType::try_from(Type::parse(&context, "!amdgpu.tdm_descriptor").unwrap())
                .is_err()
        );
    }
}
