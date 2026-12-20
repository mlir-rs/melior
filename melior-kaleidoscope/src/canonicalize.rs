use crate::{
    error::Error,
    toy,
    utility::{body_block, defining_operation, is_operation},
};
use melior::{
    Context, GreedyRewriteDriverConfig, IrRewriter, PatternRewriter, RewritePattern,
    RewritePatternSet, RewriterBase, apply_patterns_and_fold_greedily,
    ir::{
        BlockRef, Module, OperationRef, TypeLike, Value, ValueLike,
        attribute::{ArrayAttribute, AttributeLike, DenseElementsAttribute, IntegerAttribute},
        operation::OperationLike,
    },
};
use std::collections::HashMap;

const PURE_OPERATIONS: &[&str] = &[
    "toy.add",
    "toy.cast",
    "toy.constant",
    "toy.mul",
    "toy.reshape",
    "toy.struct_access",
    "toy.struct_constant",
    "toy.transpose",
];

/// Canonicalizes Toy operations in a module.
pub fn canonicalize<'c>(context: &'c Context, module: &mut Module<'c>) -> Result<(), Error> {
    let patterns = RewritePatternSet::new(context);

    patterns.add(RewritePattern::new(
        "toy.transpose",
        1,
        context,
        simplify_redundant_transpose,
        &[],
    )?);
    patterns.add(RewritePattern::new(
        "toy.reshape",
        1,
        context,
        simplify_reshape,
        &["toy.constant", "toy.reshape"],
    )?);
    patterns.add(RewritePattern::new("toy.cast", 1, context, fold_cast, &[])?);
    patterns.add(RewritePattern::new(
        "toy.struct_access",
        1,
        context,
        fold_struct_access,
        &["toy.constant", "toy.struct_constant"],
    )?);

    apply_patterns_and_fold_greedily(
        module,
        &patterns.freeze(),
        &GreedyRewriteDriverConfig::new(),
    )?;

    let rewriter = IrRewriter::new(context);
    let rewriter = rewriter.as_rewriter_base();

    for function in module.body() {
        if let Some(block) = body_block(function) {
            eliminate_common_subexpressions(&rewriter, block);
            remove_dead_operations(&rewriter, block);
        }
    }

    Ok(())
}

// Toy operations are not registered in MLIR, so the common sub-expression
// elimination pass cannot know that they are free of side effects. This
// replaces uses of pure Toy operations equivalent to earlier ones in a block
// by the results of the earlier ones instead.
//
// TODO Use the common sub-expression elimination pass once Toy operations can
// have traits.
fn eliminate_common_subexpressions<'c>(rewriter: &RewriterBase<'c, '_>, block: BlockRef<'c, '_>) {
    let mut operations = HashMap::<_, Vec<Value>>::new();

    for operation in block {
        if !is_pure(operation) {
            continue;
        }

        // Identifiers, attributes and types are unique within a context.
        let key = (
            operation.name().to_raw().ptr as usize,
            operation
                .operands()
                .map(|operand| operand.to_raw().ptr as usize)
                .collect::<Vec<_>>(),
            operation
                .attributes()
                .map(|(name, attribute)| {
                    (name.to_raw().ptr as usize, attribute.to_raw().ptr as usize)
                })
                .collect::<Vec<_>>(),
            operation
                .results()
                .map(|result| result.r#type().to_raw().ptr as usize)
                .collect::<Vec<_>>(),
        );
        let results = operation.results().map(Into::into).collect::<Vec<_>>();

        if let Some(existing) = operations.get(&key) {
            for (result, existing) in results.iter().zip(existing) {
                rewriter.replace_all_uses_with(*result, *existing);
            }
        } else {
            operations.insert(key, results);
        }
    }
}

fn is_pure(operation: OperationRef) -> bool {
    PURE_OPERATIONS
        .iter()
        .any(|name| is_operation(operation, name))
}

// A transpose of a transpose is folded away.
fn simplify_redundant_transpose<'c>(
    operation: OperationRef<'c, '_>,
    rewriter: &PatternRewriter<'c, '_>,
) -> bool {
    let Some(input) = operation
        .operand(0)
        .ok()
        .and_then(defining_operation)
        .filter(|operation| is_operation(*operation, "toy.transpose"))
        .and_then(|operation| operation.operand(0).ok())
    else {
        return false;
    };

    rewriter
        .as_rewriter_base()
        .replace_op_with_values(operation, &[input]);

    true
}

fn simplify_reshape<'c>(
    operation: OperationRef<'c, '_>,
    rewriter: &PatternRewriter<'c, '_>,
) -> bool {
    let rewriter = rewriter.as_rewriter_base();
    let context = rewriter.context();
    // SAFETY: The context reference lives until the end of this function.
    let context = unsafe { context.to_ref() };
    let (Ok(input), Ok(output)) = (operation.operand(0), operation.result(0)) else {
        return false;
    };
    let output_type = output.r#type();

    if input.r#type() == output_type {
        rewriter.replace_op_with_values(operation, &[input]);
        return true;
    }

    let Some(producer) = defining_operation(input) else {
        return false;
    };

    rewriter.replace_op_with_operation(
        operation,
        rewriter.insert(if is_operation(producer, "toy.reshape") {
            // A reshape of a reshape is folded into a single reshape.
            let Ok(input) = producer.operand(0) else {
                return false;
            };

            toy::reshape(context, output_type, input, operation.location()).into()
        } else if is_operation(producer, "toy.constant") {
            // A reshape of a constant is folded into a constant.
            //
            // A splat constant, such as a single number, is broadcast to the
            // output shape.
            let Ok(value) = producer
                .attribute("value")
                .and_then(DenseElementsAttribute::try_from)
                .and_then(|value| {
                    if value.is_splat() {
                        DenseElementsAttribute::splat(output_type, value.splat_value()?)
                    } else {
                        value.reshape(output_type)
                    }
                })
            else {
                return false;
            };

            toy::constant(context, output_type, value, operation.location()).into()
        } else {
            return false;
        }),
    );

    true
}

// A cast into the same type is folded away.
fn fold_cast<'c>(operation: OperationRef<'c, '_>, rewriter: &PatternRewriter<'c, '_>) -> bool {
    let (Ok(input), Ok(output)) = (operation.operand(0), operation.result(0)) else {
        return false;
    };

    if input.r#type() != output.r#type() {
        return false;
    }

    rewriter
        .as_rewriter_base()
        .replace_op_with_values(operation, &[input]);

    true
}

// An access into a constant struct is folded into the accessed constant.
fn fold_struct_access<'c>(
    operation: OperationRef<'c, '_>,
    rewriter: &PatternRewriter<'c, '_>,
) -> bool {
    let rewriter = rewriter.as_rewriter_base();
    let context = rewriter.context();
    // SAFETY: The context reference lives until the end of this function.
    let context = unsafe { context.to_ref() };
    let Some(producer) = operation
        .operand(0)
        .ok()
        .and_then(defining_operation)
        .filter(|operation| is_operation(*operation, "toy.struct_constant"))
    else {
        return false;
    };
    let (Ok(value), Ok(index), Ok(output)) = (
        producer
            .attribute("value")
            .and_then(ArrayAttribute::try_from),
        operation
            .attribute("index")
            .and_then(IntegerAttribute::try_from),
        operation.result(0),
    ) else {
        return false;
    };
    let Ok(element) = value.element(index.value() as usize) else {
        return false;
    };
    let output_type = output.r#type();
    let location = operation.location();

    rewriter.replace_op_with_operation(
        operation,
        rewriter.insert(
            if let Ok(element) = DenseElementsAttribute::try_from(element) {
                toy::constant(context, output_type, element, location).into()
            } else if let Ok(element) = ArrayAttribute::try_from(element) {
                toy::struct_constant(context, output_type, element, location).into()
            } else {
                return false;
            },
        ),
    );

    true
}

// Toy operations are not registered in MLIR, so the greedy rewrite driver
// cannot know that the unused ones are free of side effects. This removes
// unused pure Toy operations instead.
//
// TODO Rely on dead code elimination of the greedy rewrite driver once Toy
// operations can have traits.
fn remove_dead_operations<'c>(rewriter: &RewriterBase<'c, '_>, block: BlockRef<'c, '_>) {
    // Uses of a value always follow its definition in a block.
    for operation in block.into_iter().collect::<Vec<_>>().into_iter().rev() {
        if is_pure(operation)
            && operation.results().all(|result| {
                // SAFETY: The first use is dropped before the IR changes.
                unsafe { result.first_use() }.is_none()
            })
        {
            rewriter.erase_op(operation);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compile::create_context, generate::generate, parse::parse};
    use indoc::indoc;

    fn canonicalize_source(source: &str) -> String {
        let context = create_context();
        let mut module = generate(&context, &parse(source, "test.toy").unwrap()).unwrap();

        canonicalize(&context, &mut module).unwrap();
        assert!(module.as_operation().verify());

        module.as_operation().to_string()
    }

    #[test]
    fn simplify_transpose_of_transpose() {
        insta::assert_snapshot!(canonicalize_source(indoc!(
            "
            def transpose_transpose(x) {
              return transpose(transpose(x));
            }
            "
        )));
    }

    #[test]
    fn simplify_reshapes_of_constant() {
        insta::assert_snapshot!(canonicalize_source(include_str!(
            "../examples/trivial_reshape.toy"
        )));
    }

    #[test]
    fn simplify_reshape_of_reshape() {
        insta::assert_snapshot!(canonicalize_source(indoc!(
            "
            def reshape(x) {
              var a<2, 3> = x;
              var b<3, 2> = a;
              return b;
            }
            "
        )));
    }

    #[test]
    fn fold_access_into_struct_constant() {
        insta::assert_snapshot!(canonicalize_source(indoc!(
            "
            struct Struct {
              var a;
              var b;
            }

            def main() {
              Struct value = {[[1, 2, 3], [4, 5, 6]], [1, 2]};
              print(value.a);
              print(value.b);
            }
            "
        )));
    }

    #[test]
    fn eliminate_common_constants_of_same_type() {
        insta::assert_snapshot!(canonicalize_source(indoc!(
            "
            def main() {
              var a<2, 3> = [1, 2, 3, 4, 5, 6];
              var b<2, 3> = [[1, 2, 3], [4, 5, 6]];
              var c<3, 2> = [1, 2, 3, 4, 5, 6];
              print(a);
              print(b);
              print(c);
            }
            "
        )));
    }

    #[test]
    fn eliminate_common_transposes() {
        insta::assert_snapshot!(canonicalize_source(indoc!(
            "
            def main() {
              var a<2, 3> = [1, 2, 3, 4, 5, 6];
              print(transpose(a) * transpose(a));
              print(transpose(a) + transpose(transpose(a)));
            }
            "
        )));
    }

    #[test]
    fn keep_used_operations() {
        insta::assert_snapshot!(canonicalize_source(include_str!("../examples/codegen.toy")));
    }

    #[test]
    fn keep_operation_used_in_nested_region() {
        let context = create_context();
        let mut module = Module::parse(
            &context,
            indoc!(
                r#"
                "toy.func"() ({
                  %0 = "toy.constant"() {value = dense<1.0> : tensor<f64>} : () -> tensor<f64>
                  "foo.bar"() ({
                    "toy.print"(%0) : (tensor<f64>) -> ()
                  }) : () -> ()
                  "toy.return"() : () -> ()
                }) {sym_name = "main", function_type = () -> ()} : () -> ()
                "#
            ),
        )
        .unwrap();

        canonicalize(&context, &mut module).unwrap();

        assert!(module.as_operation().verify());
        insta::assert_snapshot!(module.as_operation().to_string());
    }

    #[test]
    fn keep_operation_used_in_later_block() {
        let context = create_context();
        let mut module = Module::parse(
            &context,
            indoc!(
                r#"
                "toy.func"() ({
                  %0 = "toy.constant"() {value = dense<1.0> : tensor<f64>} : () -> tensor<f64>
                  "foo.br"()[^bb1] : () -> ()
                ^bb1:
                  "toy.print"(%0) : (tensor<f64>) -> ()
                  "toy.return"() : () -> ()
                }) {sym_name = "main", function_type = () -> ()} : () -> ()
                "#
            ),
        )
        .unwrap();

        canonicalize(&context, &mut module).unwrap();

        assert!(module.as_operation().verify());
        insta::assert_snapshot!(module.as_operation().to_string());
    }
}
