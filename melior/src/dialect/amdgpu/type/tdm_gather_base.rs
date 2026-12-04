use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An AMDGPU TDM gather base type.
    TdmGatherBaseType,
    // spell-checker: disable
    mlirTypeIsAAMDGPUTDMGatherBaseType,
    "AMDGPU TDM gather base",
    mlirAMDGPUTDMGatherBaseTypeGetName,
    mlirAMDGPUTDMGatherBaseTypeGetTypeID,
    // spell-checker: enable
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(
            TdmGatherBaseType::name().as_str(),
            Ok("amdgpu.tdm_gather_base")
        );
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            TdmGatherBaseType::try_from(
                Type::parse(&context, "!amdgpu.tdm_gather_base<i32, i16>").unwrap()
            )
            .unwrap()
            .id(),
            TdmGatherBaseType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!amdgpu.tdm_base<i32>").unwrap().id(),
            TdmGatherBaseType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            TdmGatherBaseType::try_from(
                Type::parse(&context, "!amdgpu.tdm_gather_base<i32, i16>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            TdmGatherBaseType::try_from(Type::parse(&context, "!amdgpu.tdm_base<i32>").unwrap())
                .is_err()
        );
    }
}
