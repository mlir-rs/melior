use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

/// An LLVM void type.
#[derive(Clone, Copy, Debug, Hash)]
pub struct VoidType<'c> {
    r#type: Type<'c>,
}

impl<'c> TryFrom<Type<'c>> for VoidType<'c> {
    type Error = Error;

    fn try_from(r#type: Type<'c>) -> Result<Self, Self::Error> {
        let dialect = r#type.dialect();
        let context = r#type.context();

        if dialect.namespace() == Ok("llvm")
            && !dialect.is_extensible()
            && r#type == super::void(unsafe { context.to_ref() })
        {
            Ok(unsafe { Self::from_raw(r#type.to_raw()) })
        } else {
            Err(Error::TypeExpected("LLVM void", r#type.to_string()))
        }
    }
}

type_traits_without_try_from!(VoidType);

from_subtypes!(Type, VoidType);

class_functions!(VoidType, "LLVM void type", name = mlirLLVMVoidTypeGetName);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Context,
        dialect::{DialectHandle, DialectRegistry},
        ir::Module,
        test::create_test_context,
        utility::load_irdl_dialects,
    };
    use mlir_sys::mlirGetDialectHandle__irdl__;

    #[test]
    fn name() {
        assert_eq!(VoidType::name().as_str(), Ok("llvm.void"));
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(VoidType::try_from(Type::parse(&context, "!llvm.void").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(VoidType::try_from(Type::parse(&context, "!llvm.ptr").unwrap()).is_err());
    }

    #[test]
    fn try_from_rejects_another_kind_without_llvm_dialect() {
        let context = Context::new();

        assert!(VoidType::try_from(Type::none(&context)).is_err());
    }

    #[test]
    fn try_from_rejects_unregistered_type() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        assert!(VoidType::try_from(Type::parse(&context, "!llvm.void").unwrap()).is_err());
    }

    #[test]
    fn try_from_rejects_irdl_type() {
        let registry = DialectRegistry::new();
        unsafe { DialectHandle::from_raw(mlirGetDialectHandle__irdl__()) }
            .insert_dialect(&registry);
        let context = Context::new();
        context.append_dialect_registry(&registry);

        assert!(load_irdl_dialects(
            &Module::parse(&context, "irdl.dialect @llvm { irdl.type @void {} }").unwrap()
        ));
        assert!(VoidType::try_from(Type::parse(&context, "!llvm.void").unwrap()).is_err());
    }
}
