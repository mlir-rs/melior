//! Tests for traversing and replacing uses of operation results.

use indoc::indoc;
use melior::{
    Context,
    dialect::DialectHandle,
    ir::{BlockLike, Module, Value, ValueLike, operation::OperationLike},
};
use pretty_assertions::assert_eq;

#[test]
fn replace_uses_of_operation_result() {
    let context = Context::new();
    DialectHandle::arith().load_dialect(&context);
    let module = Module::parse(
        &context,
        indoc!(
            "
            %zero = arith.constant 0 : index
            %one = arith.constant 1 : index
            %sum = arith.addi %zero, %zero : index
            %product = arith.muli %sum, %zero : index
            "
        ),
    )
    .unwrap();
    let zero = module.body().first_operation().unwrap();
    let one = zero.next_in_block().unwrap();
    let sum = one.next_in_block().unwrap();
    let product = sum.next_in_block().unwrap();
    let zero = zero.result(0).unwrap();
    let one = Value::from(one.result(0).unwrap());

    // SAFETY: The module stays alive and unchanged during traversal.
    let uses = unsafe { zero.uses() }
        .map(|operand| (operand.owner(), operand.operand_number()))
        .collect::<Vec<_>>();

    assert_eq!(uses.len(), 3);
    assert!(uses.contains(&(sum, 0)));
    assert!(uses.contains(&(sum, 1)));
    assert!(uses.contains(&(product, 1)));

    // SAFETY: Both constants precede their users in the same block.
    unsafe { zero.replace_all_uses_except(one, &[sum]) };

    assert_eq!(sum.operand(0).unwrap(), zero.into());
    assert_eq!(sum.operand(1).unwrap(), zero.into());
    assert_eq!(product.operand(1).unwrap(), one);
    assert!(module.as_operation().verify());
}
