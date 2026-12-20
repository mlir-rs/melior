use super::{Attribute, AttributeLike, DenseElementsAttribute};
use crate::{
    Error,
    ir::{
        Type, TypeLike,
        r#type::{IntegerType, RankedTensorType, ShapedTypeLike},
    },
};
use mlir_sys::{
    MlirAttribute, mlirShapedTypeGetElementType, mlirSparseElementsAttrGetIndices,
    mlirSparseElementsAttrGetValues, mlirSparseElementsAttribute,
};

/// A sparse elements attribute.
#[derive(Clone, Copy, Hash)]
pub struct SparseElementsAttribute<'c> {
    attribute: Attribute<'c>,
}

impl<'c> SparseElementsAttribute<'c> {
    /// Creates a sparse elements attribute.
    ///
    /// Its type must be a statically shaped ranked tensor or vector type. Its
    /// indices must be a tensor of `i64` values of a shape `[N, rank]`, or
    /// `[N]` for a rank-1 type, that lie within the shape of the type. Its
    /// values must be a tensor of a shape `[N]` with the element type of the
    /// type. The element type must be an integer, index, float or complex type
    /// unless the values are strings. Splat indices need at least one value.
    pub fn new(
        r#type: Type<'c>,
        indices: DenseElementsAttribute<'c>,
        values: DenseElementsAttribute<'c>,
    ) -> Result<Self, Error> {
        Self::check_types(r#type, indices, values)?;
        Self::check_shapes(r#type, indices, values)?;
        Self::check_indices(r#type, indices)?;

        Ok(unsafe {
            Self::from_raw(mlirSparseElementsAttribute(
                r#type.to_raw(),
                indices.to_raw(),
                values.to_raw(),
            ))
        })
    }

    /// Returns indices.
    pub fn indices(&self) -> DenseElementsAttribute<'c> {
        unsafe { DenseElementsAttribute::from_raw(mlirSparseElementsAttrGetIndices(self.to_raw())) }
    }

    /// Returns values.
    pub fn values(&self) -> DenseElementsAttribute<'c> {
        unsafe { DenseElementsAttribute::from_raw(mlirSparseElementsAttrGetValues(self.to_raw())) }
    }

    // TODO Avoid flattening all sparse indices on every element lookup.
    elements_attribute_functions!("sparse element index");

    fn check_types(
        r#type: Type<'c>,
        indices: DenseElementsAttribute<'c>,
        values: DenseElementsAttribute<'c>,
    ) -> Result<(), Error> {
        if !(r#type.is_ranked_tensor() || r#type.is_vector()) {
            return Err(Error::TypeExpected(
                "ranked tensor or vector",
                r#type.to_string(),
            ));
        }

        DenseElementsAttribute::element_count(r#type)?;

        let element_type = unsafe { Type::from_raw(mlirShapedTypeGetElementType(r#type.to_raw())) };

        if !IntegerType::try_from(RankedTensorType::try_from(indices.r#type())?.element())
            .is_ok_and(|r#type| r#type.width() == 64 && r#type.is_signless())
        {
            return Err(Error::ElementExpected {
                r#type: "i64",
                value: indices.r#type().to_string(),
            });
        } else if RankedTensorType::try_from(values.r#type())?.element() != element_type {
            return Err(Error::ElementExpected {
                r#type: "the same",
                value: values.r#type().to_string(),
            });
        } else if values.is_typed()
            && !(element_type.is_integer()
                || element_type.is_index()
                || element_type.is_float()
                || element_type.is_complex())
        {
            return Err(Error::ElementExpected {
                r#type: "integer, index, float or complex",
                value: values.r#type().to_string(),
            });
        }

        Ok(())
    }

    fn check_shapes(
        r#type: Type<'c>,
        indices: DenseElementsAttribute<'c>,
        values: DenseElementsAttribute<'c>,
    ) -> Result<(), Error> {
        let shape = DenseElementsAttribute::static_shape(r#type)?;
        let count = match DenseElementsAttribute::static_shape(indices.r#type())?[..] {
            [count, rank] if rank as usize == shape.len() => count,
            [count] if shape.len() == 1 => count,
            _ => {
                return Err(Error::TypeExpected(
                    "sparse index",
                    indices.r#type().to_string(),
                ));
            }
        };
        let [value_count] = DenseElementsAttribute::static_shape(values.r#type())?[..] else {
            return Err(Error::TypeExpected(
                "sparse value",
                values.r#type().to_string(),
            ));
        };

        if value_count != count {
            return Err(Error::CountMismatch {
                name: "sparse value",
                expected: count as usize,
                actual: value_count as usize,
            });
        } else if indices.is_splat() && values.is_empty() {
            return Err(Error::CountMismatch {
                name: "sparse value",
                expected: 1,
                actual: 0,
            });
        }

        Ok(())
    }

    fn check_indices(r#type: Type<'c>, indices: DenseElementsAttribute<'c>) -> Result<(), Error> {
        let shape = DenseElementsAttribute::static_shape(r#type)?;

        shape
            .iter()
            .cycle()
            .take(if indices.is_splat() {
                shape.len()
            } else {
                indices.len()
            })
            .enumerate()
            .try_for_each(|(position, &size)| {
                if (0..size).contains(&indices.i64_element(position)?) {
                    Ok(())
                } else {
                    Err(Error::PositionOutOfBounds {
                        name: "sparse index",
                        value: r#type.to_string(),
                        index: position / shape.len(),
                    })
                }
            })
    }
}

attribute_traits!(
    SparseElementsAttribute,
    is_sparse_elements,
    "sparse elements"
);

class_functions!(
    SparseElementsAttribute,
    "sparse elements attribute",
    type_id = mlirSparseElementsAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Context, test::create_test_context};
    use pretty_assertions::{assert_eq, assert_ne};

    fn parse_dense_elements<'c>(context: &'c Context, source: &str) -> DenseElementsAttribute<'c> {
        Attribute::parse(context, source)
            .unwrap()
            .try_into()
            .unwrap()
    }

    fn create_sparse_elements<'c>(
        context: &'c Context,
        r#type: &str,
        indices: &str,
        values: &str,
    ) -> Result<SparseElementsAttribute<'c>, Error> {
        SparseElementsAttribute::new(
            Type::parse(context, r#type).unwrap(),
            parse_dense_elements(context, indices),
            parse_dense_elements(context, values),
        )
    }

    #[test]
    fn new() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "tensor<4xi32>",
            "dense<[[1], [3]]> : tensor<2x1xi64>",
            "dense<[5, 7]> : tensor<2xi32>",
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "sparse<[[1], [3]], [5, 7]> : tensor<4xi32>").unwrap()
        );
        assert_eq!(
            attribute.to_string(),
            "sparse<[[1], [3]], [5, 7]> : tensor<4xi32>"
        );
    }

    #[test]
    fn new_with_vector() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "vector<4xi32>",
            "dense<[[1], [3]]> : tensor<2x1xi64>",
            "dense<[5, 7]> : tensor<2xi32>",
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "sparse<[[1], [3]], [5, 7]> : vector<4xi32>").unwrap()
        );
        assert_eq!(
            attribute.to_string(),
            "sparse<[[1], [3]], [5, 7]> : vector<4xi32>"
        );
    }

    #[test]
    fn new_with_scalable_vector() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "vector<[4]xi32>",
            "dense<[[1], [3]]> : tensor<2x1xi64>",
            "dense<[5, 7]> : tensor<2xi32>",
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "sparse<[[1], [3]], [5, 7]> : vector<[4]xi32>").unwrap()
        );
        assert_eq!(
            attribute.to_string(),
            "sparse<[[1], [3]], [5, 7]> : vector<[4]xi32>"
        );
    }

    #[test]
    fn new_with_rank_1_indices() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "tensor<4xi32>",
            "dense<[1, 3]> : tensor<2xi64>",
            "dense<[5, 7]> : tensor<2xi32>",
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "sparse<[1, 3], [5, 7]> : tensor<4xi32>").unwrap()
        );
        assert_eq!(
            attribute.to_string(),
            "sparse<[1, 3], [5, 7]> : tensor<4xi32>"
        );
    }

    #[test]
    fn new_with_rank_2_type() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "tensor<2x3xf32>",
            "dense<[[0, 1], [1, 2]]> : tensor<2x2xi64>",
            "dense<[1.0, 2.0]> : tensor<2xf32>",
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(
                &context,
                "sparse<[[0, 1], [1, 2]], [1.0, 2.0]> : tensor<2x3xf32>"
            )
            .unwrap()
        );
        assert_eq!(
            attribute.to_string(),
            "sparse<[[0, 1], [1, 2]], [1.000000e+00, 2.000000e+00]> : tensor<2x3xf32>"
        );
    }

    #[test]
    fn new_with_rank_0_type() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "tensor<i32>",
            "dense<> : tensor<1x0xi64>",
            "dense<[5]> : tensor<1xi32>",
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "sparse<[[]], [5]> : tensor<i32>").unwrap()
        );
        assert_eq!(attribute.to_string(), "sparse<> : tensor<i32>");
    }

    #[test]
    fn new_with_zero_size_dimension() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "tensor<0x4xi32>",
            "dense<> : tensor<0x2xi64>",
            "dense<> : tensor<0xi32>",
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "sparse<> : tensor<0x4xi32>").unwrap()
        );
        assert_eq!(attribute.to_string(), "sparse<> : tensor<0x4xi32>");
    }

    #[test]
    fn new_without_elements() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "tensor<4xi32>",
            "dense<> : tensor<0x1xi64>",
            "dense<> : tensor<0xi32>",
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "sparse<> : tensor<4xi32>").unwrap()
        );
        assert_eq!(attribute.to_string(), "sparse<> : tensor<4xi32>");
    }

    #[test]
    fn new_with_splat_indices() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "tensor<4xi32>",
            "dense<1> : tensor<2x1xi64>",
            "dense<[5, 7]> : tensor<2xi32>",
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(&context, "sparse<[[1], [1]], [5, 7]> : tensor<4xi32>").unwrap()
        );
        assert_eq!(attribute.to_string(), "sparse<1, [5, 7]> : tensor<4xi32>");
    }

    #[test]
    fn new_with_many_splat_indices() {
        let context = create_test_context();

        assert_eq!(
            create_sparse_elements(
                &context,
                "tensor<4xi32>",
                "dense<1> : tensor<9223372036854775807x1xi64>",
                "dense<5> : tensor<9223372036854775807xi32>",
            )
            .unwrap()
            .to_string(),
            "sparse<1, 5> : tensor<4xi32>"
        );
    }

    #[test]
    fn new_with_many_indices_of_rank_0_type() {
        let context = create_test_context();

        assert_eq!(
            create_sparse_elements(
                &context,
                "tensor<i32>",
                "dense<> : tensor<9223372036854775807x0xi64>",
                "dense<5> : tensor<9223372036854775807xi32>",
            )
            .unwrap()
            .to_string(),
            "sparse<> : tensor<i32>"
        );
    }

    #[test]
    fn new_with_complex_values() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            // spell-checker: disable-next-line
            "tensor<4xcomplex<f32>>",
            "dense<[[0], [1]]> : tensor<2x1xi64>",
            // spell-checker: disable-next-line
            "dense<[(1.0, 2.0), (3.0, 4.0)]> : tensor<2xcomplex<f32>>",
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(
                &context,
                // spell-checker: disable-next-line
                "sparse<[[0], [1]], [(1.0, 2.0), (3.0, 4.0)]> : tensor<4xcomplex<f32>>"
            )
            .unwrap()
        );
        assert_eq!(
            attribute.to_string(),
            // spell-checker: disable-next-line
            "sparse<[[0], [1]], [(1.000000e+00,2.000000e+00), (3.000000e+00,4.000000e+00)]> : tensor<4xcomplex<f32>>"
        );
    }

    #[test]
    fn new_with_string_values() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "tensor<4x!tosa.mxint8>",
            "dense<[[0], [1]]> : tensor<2x1xi64>",
            r#"dense<["a", "b"]> : tensor<2x!tosa.mxint8>"#,
        )
        .unwrap();

        assert_eq!(
            Attribute::from(attribute),
            Attribute::parse(
                &context,
                r#"sparse<[[0], [1]], ["a", "b"]> : tensor<4x!tosa.mxint8>"#
            )
            .unwrap()
        );
        assert_eq!(
            attribute.to_string(),
            r#"sparse<[[0], [1]], ["a", "b"]> : tensor<4x!tosa.mxint8>"#
        );
    }

    #[test]
    fn fail_to_create_with_invalid_type() {
        let context = create_test_context();

        for r#type in ["i32", "tensor<*xi32>", "memref<4xi32>"] {
            assert_eq!(
                create_sparse_elements(
                    &context,
                    r#type,
                    "dense<[[1]]> : tensor<1x1xi64>",
                    "dense<[5]> : tensor<1xi32>",
                )
                .unwrap_err(),
                Error::TypeExpected("ranked tensor or vector", r#type.into())
            );
        }
    }

    #[test]
    fn fail_to_create_with_dynamic_shape() {
        let context = create_test_context();

        assert_eq!(
            create_sparse_elements(
                &context,
                "tensor<?xi32>",
                "dense<[[1]]> : tensor<1x1xi64>",
                "dense<[5]> : tensor<1xi32>",
            )
            .unwrap_err(),
            Error::TypeExpected("statically shaped", "tensor<?xi32>".into())
        );
    }

    #[test]
    fn fail_to_create_with_overflowing_element_count() {
        let context = create_test_context();

        assert_eq!(
            create_sparse_elements(
                &context,
                "tensor<9223372036854775807x2xi32>",
                "dense<[[1, 1]]> : tensor<1x2xi64>",
                "dense<[5]> : tensor<1xi32>",
            )
            .unwrap_err(),
            Error::TypeExpected("countable", "tensor<9223372036854775807x2xi32>".into())
        );
    }

    #[test]
    fn fail_to_create_with_non_i64_indices() {
        let context = create_test_context();

        for r#type in ["i32", "si64", "ui64", "index"] {
            let indices_type = format!("tensor<1x1x{type}>");

            assert_eq!(
                create_sparse_elements(
                    &context,
                    "tensor<4xi32>",
                    &format!("dense<[[1]]> : {indices_type}"),
                    "dense<[5]> : tensor<1xi32>",
                )
                .unwrap_err(),
                Error::ElementExpected {
                    r#type: "i64",
                    value: indices_type,
                }
            );
        }
    }

    #[test]
    fn fail_to_create_with_vector_indices() {
        let context = create_test_context();

        assert_eq!(
            create_sparse_elements(
                &context,
                "tensor<4xi32>",
                "dense<[[1], [3]]> : vector<2x1xi64>",
                "dense<[5, 7]> : tensor<2xi32>",
            )
            .unwrap_err(),
            Error::TypeExpected("tensor", "vector<2x1xi64>".into())
        );
    }

    #[test]
    fn fail_to_create_with_vector_values() {
        let context = create_test_context();

        assert_eq!(
            create_sparse_elements(
                &context,
                "tensor<4xi32>",
                "dense<[[1], [3]]> : tensor<2x1xi64>",
                "dense<[5, 7]> : vector<2xi32>",
            )
            .unwrap_err(),
            Error::TypeExpected("tensor", "vector<2xi32>".into())
        );
    }

    #[test]
    fn fail_to_create_with_values_of_another_element_type() {
        let context = create_test_context();

        assert_eq!(
            create_sparse_elements(
                &context,
                "tensor<4xi32>",
                "dense<[[1]]> : tensor<1x1xi64>",
                "dense<[5]> : tensor<1xi64>",
            )
            .unwrap_err(),
            Error::ElementExpected {
                r#type: "the same",
                value: "tensor<1xi64>".into(),
            }
        );
    }

    #[test]
    fn fail_to_create_with_typed_values_of_non_numeric_element_type() {
        let context = create_test_context();

        assert_eq!(
            create_sparse_elements(
                &context,
                "tensor<4x!tosa.mxint8>",
                "dense<[[0], [1]]> : tensor<2x1xi64>",
                "dense<tensor<2x!tosa.mxint8> : [65 : i8, 66 : i8]>",
            )
            .unwrap_err(),
            Error::ElementExpected {
                r#type: "integer, index, float or complex",
                value: "tensor<2x!tosa.mxint8>".into(),
            }
        );
    }

    #[test]
    fn fail_to_create_with_invalid_index_shape() {
        let context = create_test_context();

        for (r#type, indices, indices_type) in [
            ("tensor<4xi32>", "dense<1> : tensor<i64>", "tensor<i64>"),
            (
                "tensor<4xi32>",
                "dense<[[1, 1]]> : tensor<1x2xi64>",
                "tensor<1x2xi64>",
            ),
            (
                "tensor<4xi32>",
                "dense<[[[1]]]> : tensor<1x1x1xi64>",
                "tensor<1x1x1xi64>",
            ),
            (
                "tensor<2x3xi32>",
                "dense<[1]> : tensor<1xi64>",
                "tensor<1xi64>",
            ),
            (
                "tensor<2x3xi32>",
                "dense<[[1]]> : tensor<1x1xi64>",
                "tensor<1x1xi64>",
            ),
        ] {
            assert_eq!(
                create_sparse_elements(&context, r#type, indices, "dense<[5]> : tensor<1xi32>")
                    .unwrap_err(),
                Error::TypeExpected("sparse index", indices_type.into())
            );
        }
    }

    #[test]
    fn fail_to_create_with_invalid_value_shape() {
        let context = create_test_context();

        assert_eq!(
            create_sparse_elements(
                &context,
                "tensor<4xi32>",
                "dense<[[1]]> : tensor<1x1xi64>",
                "dense<[[5]]> : tensor<1x1xi32>",
            )
            .unwrap_err(),
            Error::TypeExpected("sparse value", "tensor<1x1xi32>".into())
        );
    }

    #[test]
    fn fail_to_create_with_mismatched_value_count() {
        let context = create_test_context();

        assert_eq!(
            create_sparse_elements(
                &context,
                "tensor<4xi32>",
                "dense<[[1], [3]]> : tensor<2x1xi64>",
                "dense<[5, 7, 9]> : tensor<3xi32>",
            )
            .unwrap_err(),
            Error::CountMismatch {
                name: "sparse value",
                expected: 2,
                actual: 3,
            }
        );
    }

    #[test]
    fn fail_to_create_with_empty_splat_indices() {
        let context = create_test_context();

        for (r#type, indices) in [
            ("tensor<4xi32>", "dense<1> : tensor<0x1xi64>"),
            ("tensor<i32>", "dense<1> : tensor<0x0xi64>"),
        ] {
            assert_eq!(
                create_sparse_elements(&context, r#type, indices, "dense<> : tensor<0xi32>")
                    .unwrap_err(),
                Error::CountMismatch {
                    name: "sparse value",
                    expected: 1,
                    actual: 0,
                }
            );
        }
    }

    #[test]
    fn fail_to_create_with_out_of_bounds_index() {
        let context = create_test_context();

        for (r#type, indices, row) in [
            ("tensor<4xi32>", "dense<[[1], [4]]> : tensor<2x1xi64>", 1),
            ("tensor<4xi32>", "dense<[[-1], [1]]> : tensor<2x1xi64>", 0),
            ("tensor<4xi32>", "dense<4> : tensor<2x1xi64>", 0),
            (
                "tensor<2x3xi32>",
                "dense<[[0, 1], [1, 3]]> : tensor<2x2xi64>",
                1,
            ),
        ] {
            assert_eq!(
                create_sparse_elements(&context, r#type, indices, "dense<[5, 7]> : tensor<2xi32>")
                    .unwrap_err(),
                Error::PositionOutOfBounds {
                    name: "sparse index",
                    value: r#type.into(),
                    index: row,
                }
            );
        }
    }

    #[test]
    fn indices() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(
                SparseElementsAttribute::try_from(
                    Attribute::parse(&context, "sparse<[[1], [3]], [5, 7]> : tensor<4xi32>")
                        .unwrap()
                )
                .unwrap()
                .indices()
            ),
            Attribute::parse(&context, "dense<[[1], [3]]> : tensor<2x1xi64>").unwrap()
        );
    }

    #[test]
    fn values() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(
                SparseElementsAttribute::try_from(
                    Attribute::parse(&context, "sparse<[[1], [3]], [5, 7]> : tensor<4xi32>")
                        .unwrap()
                )
                .unwrap()
                .values()
            ),
            Attribute::parse(&context, "dense<[5, 7]> : tensor<2xi32>").unwrap()
        );
    }

    #[test]
    fn element() {
        let context = create_test_context();
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(&context, "sparse<[[1], [3]], [5, 7]> : tensor<4xi32>").unwrap(),
        )
        .unwrap();

        assert_eq!(attribute.element(&[1]).unwrap().to_string(), "5 : i32");
        assert_eq!(attribute.element(&[3]).unwrap().to_string(), "7 : i32");
    }

    #[test]
    fn element_without_value() {
        let context = create_test_context();
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(&context, "sparse<[[1], [3]], [5, 7]> : tensor<4xi32>").unwrap(),
        )
        .unwrap();

        assert_eq!(attribute.element(&[0]).unwrap().to_string(), "0 : i32");
        assert_eq!(attribute.element(&[2]).unwrap().to_string(), "0 : i32");
    }

    #[test]
    fn element_of_strings() {
        let context = create_test_context();
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(
                &context,
                r#"sparse<[[0], [1]], ["a", "b"]> : tensor<4x!tosa.mxint8>"#,
            )
            .unwrap(),
        )
        .unwrap();

        assert_eq!(
            attribute.element(&[1]).unwrap().to_string(),
            r#""b" : !tosa.mxint8"#
        );
        assert_eq!(
            attribute.element(&[2]).unwrap().to_string(),
            r#""" : !tosa.mxint8"#
        );
    }

    #[test]
    fn element_of_complex_values() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            // spell-checker: disable-next-line
            "tensor<4xcomplex<f32>>",
            "dense<[[0], [1]]> : tensor<2x1xi64>",
            // spell-checker: disable-next-line
            "dense<[(1.0, 2.0), (3.0, 4.0)]> : tensor<2xcomplex<f32>>",
        )
        .unwrap();

        assert_eq!(
            attribute.element(&[1]).unwrap().to_string(),
            "[3.000000e+00 : f32, 4.000000e+00 : f32]"
        );
        assert_eq!(
            attribute.element(&[2]).unwrap().to_string(),
            "[0.000000e+00 : f32, 0.000000e+00 : f32]"
        );
    }

    #[test]
    fn element_of_rank_2_type() {
        let context = create_test_context();
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(
                &context,
                "sparse<[[0, 1], [1, 2]], [1.0, 2.0]> : tensor<2x3xf32>",
            )
            .unwrap(),
        )
        .unwrap();

        assert_eq!(
            attribute.element(&[1, 2]).unwrap().to_string(),
            "2.000000e+00 : f32"
        );
        assert_eq!(
            attribute.element(&[1, 1]).unwrap().to_string(),
            "0.000000e+00 : f32"
        );
    }

    #[test]
    fn element_of_rank_0_type() {
        let context = create_test_context();
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(&context, "sparse<[[]], [5]> : tensor<i32>").unwrap(),
        )
        .unwrap();

        assert_eq!(attribute.element(&[]).unwrap().to_string(), "5 : i32");
        assert_eq!(attribute.element(&[0]).unwrap().to_string(), "5 : i32");
    }

    #[test]
    fn is_valid_index() {
        let context = create_test_context();
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(&context, "sparse<[[0, 1]], [5]> : tensor<2x3xi32>").unwrap(),
        )
        .unwrap();

        assert!(attribute.is_valid_index(&[0, 1]));
        assert!(attribute.is_valid_index(&[1, 2]));
    }

    #[test]
    fn is_not_valid_index() {
        let context = create_test_context();
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(&context, "sparse<[[0, 1]], [5]> : tensor<2x3xi32>").unwrap(),
        )
        .unwrap();

        assert!(!attribute.is_valid_index(&[2, 0]));
        assert!(!attribute.is_valid_index(&[0, 3]));
        assert!(!attribute.is_valid_index(&[0]));
        assert!(!attribute.is_valid_index(&[0, 0, 0]));
    }

    #[test]
    fn fail_to_get_element_with_out_of_bounds_index() {
        let context = create_test_context();
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(&context, "sparse<[[0, 1]], [5]> : tensor<2x3xi32>").unwrap(),
        )
        .unwrap();

        for (index, position) in [([2, 0], 0), ([0, 3], 1), ([u64::MAX, 0], 0)] {
            assert_eq!(
                attribute.element(&index),
                Err(Error::PositionOutOfBounds {
                    name: "sparse element index",
                    value: attribute.to_string(),
                    index: position,
                })
            );
        }
    }

    #[test]
    fn fail_to_get_element_with_index_of_wrong_rank() {
        let context = create_test_context();
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(&context, "sparse<[[0, 1]], [5]> : tensor<2x3xi32>").unwrap(),
        )
        .unwrap();

        for index in [&[][..], &[0], &[0, 0, 0]] {
            assert_eq!(
                attribute.element(index),
                Err(Error::CountMismatch {
                    name: "sparse element index",
                    expected: 2,
                    actual: index.len(),
                })
            );
        }
    }

    #[test]
    fn fail_to_get_element_of_rank_0_type() {
        let context = create_test_context();
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(&context, "sparse<[[]], [5]> : tensor<i32>").unwrap(),
        )
        .unwrap();

        assert_eq!(
            attribute.element(&[1]),
            Err(Error::PositionOutOfBounds {
                name: "sparse element index",
                value: attribute.to_string(),
                index: 0,
            })
        );
        assert_eq!(
            attribute.element(&[0, 0]),
            Err(Error::CountMismatch {
                name: "sparse element index",
                expected: 0,
                actual: 2,
            })
        );
    }

    #[test]
    fn fail_to_get_element_with_zero_size_dimension() {
        let context = create_test_context();
        let attribute = create_sparse_elements(
            &context,
            "tensor<0x4xi32>",
            "dense<> : tensor<0x2xi64>",
            "dense<> : tensor<0xi32>",
        )
        .unwrap();

        assert_eq!(
            attribute.element(&[0, 0]),
            Err(Error::PositionOutOfBounds {
                name: "sparse element index",
                value: attribute.to_string(),
                index: 0,
            })
        );
    }

    #[test]
    fn fail_to_get_element_with_overflowing_element_count() {
        let context = create_test_context();
        let r#type = "tensor<8589934592x4294967296xi32>";
        let attribute = SparseElementsAttribute::try_from(
            Attribute::parse(&context, &format!("sparse<[[0, 0]], [1]> : {type}")).unwrap(),
        )
        .unwrap();

        for index in [[0, 0], [1 << 32, 0]] {
            assert_eq!(
                attribute.element(&index),
                Err(Error::TypeExpected("countable", r#type.into()))
            );
        }
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            Attribute::parse(&context, "sparse<[[0]], [1]> : tensor<4xi32>")
                .unwrap()
                .type_id(),
            SparseElementsAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::parse(&context, "dense<1> : tensor<4xi32>")
                .unwrap()
                .type_id(),
            SparseElementsAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            SparseElementsAttribute::try_from(
                Attribute::parse(&context, "sparse<[[0]], [1]> : tensor<4xi32>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            SparseElementsAttribute::try_from(
                Attribute::parse(&context, "dense<1> : tensor<4xi32>").unwrap()
            )
            .is_err()
        );
    }
}
