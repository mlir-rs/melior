//! Types and type IDs.

#[macro_use]
mod r#macro;
mod bfloat16;
mod complex;
mod float16;
mod float32;
mod float4_e2m1fn;
mod float64;
mod float6_e2m3fn;
mod float6_e3m2fn;
mod float8_e3m4;
mod float8_e4m3;
mod float8_e4m3b11fnuz;
mod float8_e4m3fn;
mod float8_e4m3fnuz;
mod float8_e5m2;
mod float8_e5m2fnuz;
mod float8_e8m0fnu;
mod function;
pub mod id;
mod index;
mod integer;
mod mem_ref;
mod none;
mod opaque;
mod ranked_tensor;
mod shaped_type_like;
mod tf32;
mod tuple;
mod type_like;
mod unranked_mem_ref;
mod unranked_tensor;
mod vector;

pub use self::{
    bfloat16::Bfloat16Type,
    complex::ComplexType,
    float4_e2m1fn::Float4E2m1fnType,
    float6_e2m3fn::Float6E2m3fnType,
    float6_e3m2fn::Float6E3m2fnType,
    float8_e3m4::Float8E3m4Type,
    float8_e4m3::Float8E4m3Type,
    float8_e4m3b11fnuz::Float8E4m3b11fnuzType,
    float8_e4m3fn::Float8E4m3fnType,
    float8_e4m3fnuz::Float8E4m3fnuzType,
    float8_e5m2::Float8E5m2Type,
    float8_e5m2fnuz::Float8E5m2fnuzType,
    float8_e8m0fnu::Float8E8m0fnuType,
    float16::Float16Type,
    float32::Float32Type,
    float64::Float64Type,
    function::FunctionType,
    id::TypeId,
    index::IndexType,
    integer::IntegerType,
    mem_ref::MemRefType,
    none::NoneType,
    opaque::OpaqueType,
    ranked_tensor::RankedTensorType,
    shaped_type_like::{DimSize, ShapedTypeLike},
    tf32::Tf32Type,
    tuple::TupleType,
    type_like::TypeLike,
    unranked_mem_ref::UnrankedMemRefType,
    unranked_tensor::UnrankedTensorType,
    vector::VectorType,
};
use super::Location;
use crate::{Error, context::Context, string_ref::StringRef, utility::print_callback};
use core::{
    ffi::c_void,
    fmt::{self, Debug, Display, Formatter},
    marker::PhantomData,
};
use mlir_sys::{
    MlirType, mlirBF16TypeGet, mlirF16TypeGet, mlirF32TypeGet, mlirF64TypeGet,
    mlirFloat4E2M1FNTypeGet, mlirFloat6E2M3FNTypeGet, mlirFloat6E3M2FNTypeGet,
    mlirFloat8E3M4TypeGet, mlirFloat8E4M3B11FNUZTypeGet, mlirFloat8E4M3FNTypeGet,
    mlirFloat8E4M3FNUZTypeGet, mlirFloat8E4M3TypeGet, mlirFloat8E5M2FNUZTypeGet,
    mlirFloat8E5M2TypeGet, mlirFloat8E8M0FNUTypeGet, mlirFloatTypeGetWidth, mlirIndexTypeGet,
    mlirNoneTypeGet, mlirShapedTypeGetRank, mlirTF32TypeGet, mlirTypeEqual, mlirTypeParseGet,
    mlirTypePrint, mlirVectorTypeGet, mlirVectorTypeGetChecked, mlirVectorTypeGetScalable,
    mlirVectorTypeGetScalableChecked, mlirVectorTypeIsDimScalable, mlirVectorTypeIsScalable,
};

/// A type.
// Types are always values but their internal storage is owned by contexts.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Type<'c> {
    raw: MlirType,
    _context: PhantomData<&'c Context>,
}

impl<'c> Type<'c> {
    /// Parses a type.
    ///
    /// On malformed sources, the MLIR parser can read memory out of bounds or
    /// crash, and so can uses of the objects it creates. Untrusted sources must
    /// not be parsed.
    pub fn parse(context: &'c Context, source: &str) -> Option<Self> {
        unsafe {
            Self::from_option_raw(mlirTypeParseGet(
                context.to_raw(),
                StringRef::new(source).to_raw(),
            ))
        }
    }

    /// Creates a bfloat16 type.
    pub fn bfloat16(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirBF16TypeGet(context.to_raw())) }
    }

    /// Creates a float16 type.
    pub fn float16(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirF16TypeGet(context.to_raw())) }
    }

    /// Creates a float32 type.
    pub fn float32(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirF32TypeGet(context.to_raw())) }
    }

    /// Creates a float64 type.
    pub fn float64(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirF64TypeGet(context.to_raw())) }
    }

    /// Creates a float4 E2M1FN type.
    pub fn float4_e2m1fn(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat4E2M1FNTypeGet(context.to_raw())) }
    }

    /// Creates a float6 E2M3FN type.
    pub fn float6_e2m3fn(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat6E2M3FNTypeGet(context.to_raw())) }
    }

    /// Creates a float6 E3M2FN type.
    pub fn float6_e3m2fn(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat6E3M2FNTypeGet(context.to_raw())) }
    }

    /// Creates a float8 E3M4 type.
    pub fn float8_e3m4(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat8E3M4TypeGet(context.to_raw())) }
    }

    /// Creates a float8 E4M3 type.
    pub fn float8_e4m3(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat8E4M3TypeGet(context.to_raw())) }
    }

    /// Creates a float8 E4M3B11FNUZ type.
    pub fn float8_e4m3b11fnuz(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat8E4M3B11FNUZTypeGet(context.to_raw())) }
    }

    /// Creates a float8 E4M3FN type.
    pub fn float8_e4m3fn(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat8E4M3FNTypeGet(context.to_raw())) }
    }

    /// Creates a float8 E4M3FNUZ type.
    pub fn float8_e4m3fnuz(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat8E4M3FNUZTypeGet(context.to_raw())) }
    }

    /// Creates a float8 E5M2 type.
    pub fn float8_e5m2(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat8E5M2TypeGet(context.to_raw())) }
    }

    /// Creates a float8 E5M2FNUZ type.
    pub fn float8_e5m2fnuz(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat8E5M2FNUZTypeGet(context.to_raw())) }
    }

    /// Creates a float8 E8M0FNU type.
    pub fn float8_e8m0fnu(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirFloat8E8M0FNUTypeGet(context.to_raw())) }
    }

    /// Creates a TF32 type.
    pub fn tf32(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirTF32TypeGet(context.to_raw())) }
    }

    /// Returns the width of a float type. Only valid if `is_float()` is true.
    pub fn float_width(&self) -> u32 {
        unsafe { mlirFloatTypeGetWidth(self.raw) }
    }

    /// Creates an index type.
    pub fn index(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirIndexTypeGet(context.to_raw())) }
    }

    /// Creates a none type.
    pub fn none(context: &'c Context) -> Self {
        unsafe { Self::from_raw(mlirNoneTypeGet(context.to_raw())) }
    }

    /// Creates a vector type.
    pub fn vector(dimensions: &[u64], r#type: Self) -> Self {
        unsafe {
            Self::from_raw(mlirVectorTypeGet(
                dimensions.len() as isize,
                dimensions.as_ptr() as *const i64,
                r#type.raw,
            ))
        }
    }

    /// Creates a vector type with diagnostics.
    pub fn vector_checked(
        location: Location<'c>,
        dimensions: &[u64],
        r#type: Self,
    ) -> Option<Self> {
        unsafe {
            Self::from_option_raw(mlirVectorTypeGetChecked(
                location.to_raw(),
                dimensions.len() as isize,
                dimensions.as_ptr() as *const i64,
                r#type.raw,
            ))
        }
    }

    /// Creates a scalable vector type.
    pub fn vector_scalable(
        dimensions: &[u64],
        scalable: &[bool],
        element_type: Self,
    ) -> Result<Self, Error> {
        if dimensions.len() == scalable.len() {
            Ok(unsafe {
                Self::from_raw(mlirVectorTypeGetScalable(
                    dimensions.len() as isize,
                    dimensions.as_ptr() as *const i64,
                    scalable.as_ptr(),
                    element_type.raw,
                ))
            })
        } else {
            Err(Error::CountMismatch {
                name: "scalable flag",
                expected: dimensions.len(),
                actual: scalable.len(),
            })
        }
    }

    /// Creates a scalable vector type with diagnostics.
    pub fn vector_scalable_checked(
        location: Location<'c>,
        dimensions: &[u64],
        scalable: &[bool],
        element_type: Self,
    ) -> Option<Self> {
        if dimensions.len() == scalable.len() {
            unsafe {
                Self::from_option_raw(mlirVectorTypeGetScalableChecked(
                    location.to_raw(),
                    dimensions.len() as isize,
                    dimensions.as_ptr() as *const i64,
                    scalable.as_ptr(),
                    element_type.raw,
                ))
            }
        } else {
            None
        }
    }

    /// Returns `true` if the vector type has at least one scalable dimension.
    pub fn is_scalable_vector(&self) -> bool {
        unsafe { mlirVectorTypeIsScalable(self.raw) }
    }

    /// Returns `true` if the given dimension of a vector type is scalable.
    pub fn is_vector_dim_scalable(&self, dim: usize) -> Result<bool, Error> {
        if !self.is_vector() {
            Err(Error::TypeExpected("vector", self.to_string()))
        } else if dim < unsafe { mlirShapedTypeGetRank(self.raw) } as usize {
            Ok(unsafe { mlirVectorTypeIsDimScalable(self.raw, dim as isize) })
        } else {
            Err(Error::PositionOutOfBounds {
                name: "vector dimension",
                value: self.to_string(),
                index: dim,
            })
        }
    }

    /// Creates a type from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_raw(raw: MlirType) -> Self {
        Self {
            raw,
            _context: Default::default(),
        }
    }

    /// Creates an optional type from a raw object.
    ///
    /// # Safety
    ///
    /// A raw object must be valid.
    pub unsafe fn from_option_raw(raw: MlirType) -> Option<Self> {
        if raw.ptr.is_null() {
            None
        } else {
            Some(unsafe { Self::from_raw(raw) })
        }
    }
}

impl<'c> TypeLike<'c> for Type<'c> {
    fn to_raw(&self) -> MlirType {
        self.raw
    }
}

impl PartialEq for Type<'_> {
    fn eq(&self, other: &Self) -> bool {
        unsafe { mlirTypeEqual(self.raw, other.raw) }
    }
}

impl Eq for Type<'_> {}

impl Display for Type<'_> {
    fn fmt(&self, formatter: &mut Formatter) -> fmt::Result {
        let mut data = (formatter, Ok(()));

        unsafe {
            mlirTypePrint(
                self.raw,
                Some(print_callback),
                &mut data as *mut _ as *mut c_void,
            );
        }

        data.1
    }
}

impl Debug for Type<'_> {
    fn fmt(&self, formatter: &mut Formatter) -> fmt::Result {
        write!(formatter, "Type(")?;
        Display::fmt(self, formatter)?;
        write!(formatter, ")")
    }
}

impl core::hash::Hash for Type<'_> {
    // Hashes the type's pointer since they are unique w.r.t. the MLIR context.
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.raw.ptr.hash(state);
    }
}

from_subtypes!(
    Type,
    Bfloat16Type,
    ComplexType,
    Float4E2m1fnType,
    Float6E2m3fnType,
    Float6E3m2fnType,
    Float8E3m4Type,
    Float8E4m3Type,
    Float8E4m3b11fnuzType,
    Float8E4m3fnType,
    Float8E4m3fnuzType,
    Float8E5m2Type,
    Float8E5m2fnuzType,
    Float8E8m0fnuType,
    Float16Type,
    Float32Type,
    Float64Type,
    FunctionType,
    IndexType,
    IntegerType,
    MemRefType,
    NoneType,
    OpaqueType,
    RankedTensorType,
    Tf32Type,
    TupleType,
    UnrankedMemRefType,
    UnrankedTensorType,
    VectorType
);

#[cfg(test)]
mod tests {
    use crate::test::create_test_context;

    use super::*;

    #[test]
    fn new() {
        let context = create_test_context();
        Type::parse(&context, "f32");
    }

    #[test]
    fn integer() {
        let context = create_test_context();

        assert_eq!(
            Type::from(IntegerType::new(&context, 42)),
            Type::parse(&context, "i42").unwrap()
        );
    }

    #[test]
    fn index() {
        let context = create_test_context();

        assert_eq!(
            Type::index(&context),
            Type::parse(&context, "index").unwrap()
        );
    }

    #[test]
    fn vector() {
        let context = create_test_context();

        assert_eq!(
            Type::vector(&[42], Type::float64(&context)),
            Type::parse(&context, "vector<42xf64>").unwrap()
        );
    }

    #[test]
    #[ignore = "SIGABRT on llvm with assertions on"]
    fn vector_with_invalid_dimension() {
        let context = create_test_context();

        assert_eq!(
            Type::vector(&[0], IntegerType::new(&context, 32).into()).to_string(),
            "vector<0xi32>"
        );
    }

    #[test]
    fn vector_checked() {
        let context = create_test_context();

        assert_eq!(
            Type::vector_checked(
                Location::unknown(&context),
                &[42],
                IntegerType::new(&context, 32).into()
            ),
            Type::parse(&context, "vector<42xi32>")
        );
    }

    #[test]
    fn vector_checked_fail() {
        let context = create_test_context();

        assert_eq!(
            Type::vector_checked(Location::unknown(&context), &[0], Type::index(&context)),
            None
        );
    }

    #[test]
    fn equal() {
        let context = create_test_context();

        assert_eq!(Type::index(&context), Type::index(&context));
    }

    #[test]
    fn not_equal() {
        let context = create_test_context();

        assert_ne!(Type::index(&context), Type::float64(&context));
    }

    #[test]
    fn display() {
        let context = create_test_context();

        assert_eq!(Type::index(&context).to_string(), "index");
    }

    #[test]
    fn debug() {
        let context = create_test_context();

        assert_eq!(format!("{:?}", Type::index(&context)), "Type(index)");
    }

    #[test]
    fn float4_e2m1fn() {
        let context = create_test_context();

        assert_eq!(
            Type::float4_e2m1fn(&context),
            Type::parse(&context, "f4E2M1FN").unwrap()
        );
    }

    #[test]
    fn float6_e2m3fn() {
        let context = create_test_context();

        assert_eq!(
            Type::float6_e2m3fn(&context),
            Type::parse(&context, "f6E2M3FN").unwrap()
        );
    }

    #[test]
    fn float6_e3m2fn() {
        let context = create_test_context();

        assert_eq!(
            Type::float6_e3m2fn(&context),
            Type::parse(&context, "f6E3M2FN").unwrap()
        );
    }

    #[test]
    fn float8_e3m4() {
        let context = create_test_context();

        assert_eq!(
            Type::float8_e3m4(&context),
            Type::parse(&context, "f8E3M4").unwrap()
        );
    }

    #[test]
    fn float8_e4m3() {
        let context = create_test_context();

        assert_eq!(
            Type::float8_e4m3(&context),
            Type::parse(&context, "f8E4M3").unwrap()
        );
    }

    #[test]
    fn float8_e4m3b11fnuz() {
        let context = create_test_context();

        assert_eq!(
            Type::float8_e4m3b11fnuz(&context),
            Type::parse(&context, "f8E4M3B11FNUZ").unwrap()
        );
    }

    #[test]
    fn float8_e4m3fn() {
        let context = create_test_context();

        assert_eq!(
            Type::float8_e4m3fn(&context),
            Type::parse(&context, "f8E4M3FN").unwrap()
        );
    }

    #[test]
    fn float8_e4m3fnuz() {
        let context = create_test_context();

        assert_eq!(
            Type::float8_e4m3fnuz(&context),
            Type::parse(&context, "f8E4M3FNUZ").unwrap()
        );
    }

    #[test]
    fn float8_e5m2() {
        let context = create_test_context();

        assert_eq!(
            Type::float8_e5m2(&context),
            Type::parse(&context, "f8E5M2").unwrap()
        );
    }

    #[test]
    fn float8_e5m2fnuz() {
        let context = create_test_context();

        assert_eq!(
            Type::float8_e5m2fnuz(&context),
            Type::parse(&context, "f8E5M2FNUZ").unwrap()
        );
    }

    #[test]
    fn float8_e8m0fnu() {
        let context = create_test_context();

        assert_eq!(
            Type::float8_e8m0fnu(&context),
            Type::parse(&context, "f8E8M0FNU").unwrap()
        );
    }

    #[test]
    fn tf32() {
        let context = create_test_context();

        assert_eq!(Type::tf32(&context), Type::parse(&context, "tf32").unwrap());
    }

    #[test]
    fn float_width() {
        let context = create_test_context();

        assert_eq!(Type::float32(&context).float_width(), 32);
        assert_eq!(Type::float64(&context).float_width(), 64);
        assert_eq!(Type::float16(&context).float_width(), 16);
    }

    #[test]
    fn vector_scalable() {
        let context = create_test_context();

        assert_eq!(
            Type::vector_scalable(&[4], &[true], Type::float32(&context)),
            Ok(Type::parse(&context, "vector<[4]xf32>").unwrap())
        );
    }

    #[test]
    fn fail_to_create_vector_scalable_with_mismatched_flags() {
        let context = create_test_context();

        assert_eq!(
            Type::vector_scalable(&[4, 8], &[true], Type::float32(&context)),
            Err(Error::CountMismatch {
                name: "scalable flag",
                expected: 2,
                actual: 1,
            })
        );
    }

    #[test]
    fn vector_scalable_checked() {
        let context = create_test_context();

        assert_eq!(
            Type::vector_scalable_checked(
                Location::unknown(&context),
                &[4],
                &[true],
                Type::float32(&context),
            ),
            Type::parse(&context, "vector<[4]xf32>")
        );
    }

    #[test]
    fn vector_scalable_checked_fail() {
        let context = create_test_context();

        assert_eq!(
            Type::vector_scalable_checked(
                Location::unknown(&context),
                &[0],
                &[true],
                Type::index(&context),
            ),
            None
        );
    }

    #[test]
    fn fail_to_create_vector_scalable_checked_with_mismatched_flags() {
        let context = create_test_context();

        assert_eq!(
            Type::vector_scalable_checked(
                Location::unknown(&context),
                &[4],
                &[true, false],
                Type::float32(&context),
            ),
            None
        );
    }

    #[test]
    fn is_scalable_vector() {
        let context = create_test_context();

        assert!(
            Type::vector_scalable(&[4], &[true], Type::float32(&context))
                .unwrap()
                .is_scalable_vector()
        );
        assert!(!Type::vector(&[4], Type::float32(&context)).is_scalable_vector());
    }

    #[test]
    fn is_vector_dim_scalable() {
        let context = create_test_context();

        let scalable =
            Type::vector_scalable(&[4, 8], &[true, false], Type::float32(&context)).unwrap();
        assert_eq!(scalable.is_vector_dim_scalable(0), Ok(true));
        assert_eq!(scalable.is_vector_dim_scalable(1), Ok(false));
    }

    #[test]
    fn fail_to_check_vector_dim_scalable_out_of_bounds() {
        let context = create_test_context();

        assert_eq!(
            Type::vector_scalable(&[4], &[true], Type::float32(&context))
                .unwrap()
                .is_vector_dim_scalable(1),
            Err(Error::PositionOutOfBounds {
                name: "vector dimension",
                value: "vector<[4]xf32>".into(),
                index: 1,
            })
        );
    }

    #[test]
    fn fail_to_check_vector_dim_scalable_of_non_vector() {
        let context = create_test_context();

        assert_eq!(
            Type::index(&context).is_vector_dim_scalable(0),
            Err(Error::TypeExpected("vector", "index".into()))
        );
    }
}
