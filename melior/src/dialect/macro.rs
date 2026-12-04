macro_rules! dialect_type {
    (
        $(#[$attribute:meta])*
        $name:ident,
        $is_type:ident,
        $string:literal,
        $get_name:ident
        $(, $get_type_id:ident)?
        $(,)?
    ) => {
        $(#[$attribute])*
        #[derive(Clone, Copy, Debug, Hash)]
        pub struct $name<'c> {
            r#type: Type<'c>,
        }

        impl<'c> TryFrom<Type<'c>> for $name<'c> {
            type Error = Error;

            fn try_from(r#type: Type<'c>) -> Result<Self, Self::Error> {
                if unsafe { mlir_sys::$is_type(r#type.to_raw()) } {
                    Ok(unsafe { Self::from_raw(r#type.to_raw()) })
                } else {
                    Err(Error::TypeExpected($string, r#type.to_string()))
                }
            }
        }

        type_traits_without_try_from!($name);

        from_subtypes!(Type, $name);

        class_functions!(
            $name,
            concat!($string, " type"),
            $get_name
            $(, $get_type_id)?
        );
    };
}
