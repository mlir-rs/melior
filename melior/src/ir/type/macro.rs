macro_rules! type_traits {
    ($name: ident, $is_type: ident, $string: expr) => {
        impl<'c> $name<'c> {
            unsafe fn from_raw(raw: MlirType) -> Self {
                Self {
                    r#type: unsafe { Type::from_raw(raw) },
                }
            }
        }

        impl<'c> TryFrom<crate::ir::r#type::Type<'c>> for $name<'c> {
            type Error = crate::Error;

            fn try_from(r#type: crate::ir::r#type::Type<'c>) -> Result<Self, Self::Error> {
                if r#type.$is_type() {
                    Ok(unsafe { Self::from_raw(r#type.to_raw()) })
                } else {
                    Err(Error::TypeExpected($string, r#type.to_string()))
                }
            }
        }

        impl<'c> crate::ir::r#type::TypeLike<'c> for $name<'c> {
            fn to_raw(&self) -> mlir_sys::MlirType {
                self.r#type.to_raw()
            }
        }

        impl<'c> core::fmt::Display for $name<'c> {
            fn fmt(&self, formatter: &mut core::fmt::Formatter) -> core::fmt::Result {
                core::fmt::Display::fmt(&self.r#type, formatter)
            }
        }
    };
}

macro_rules! float_type {
    ($name:ident, $is_type:ident, $string:literal, $get_name:ident, $get_type_id:ident) => {
        #[doc = concat!(" A ", $string, " type.")]
        #[derive(Clone, Copy, Debug, Hash)]
        pub struct $name<'c> {
            r#type: Type<'c>,
        }

        type_traits!($name, $is_type, $string);

        class_functions!($name, concat!($string, " type"), $get_name, $get_type_id);
    };
}
