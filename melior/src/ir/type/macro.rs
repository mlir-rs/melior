macro_rules! type_traits {
    ($name: ident, $is_type: ident, $string: expr) => {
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

        type_traits_without_try_from!($name);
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

        class_functions!(
            $name,
            concat!($string, " type"),
            name = $get_name,
            type_id = $get_type_id
        );
    };
}
