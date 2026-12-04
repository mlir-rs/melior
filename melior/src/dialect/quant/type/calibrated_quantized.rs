use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A calibrated quantized type.
    CalibratedQuantizedType,
    mlirTypeIsACalibratedQuantizedType,
    "calibrated quantized",
    mlirCalibratedQuantizedTypeGetName,
    mlirCalibratedQuantizedTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(
            CalibratedQuantizedType::name().as_str(),
            Ok("quant.calibrated")
        );
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            CalibratedQuantizedType::try_from(
                Type::parse(&context, "!quant.calibrated<f32<-1.0:1.0>>").unwrap()
            )
            .unwrap()
            .id(),
            CalibratedQuantizedType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!quant.any<i8:f32>").unwrap().id(),
            CalibratedQuantizedType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            CalibratedQuantizedType::try_from(
                Type::parse(&context, "!quant.calibrated<f32<-1.0:1.0>>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            CalibratedQuantizedType::try_from(Type::parse(&context, "!quant.any<i8:f32>").unwrap())
                .is_err()
        );
    }
}
