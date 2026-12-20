use melior::{
    Context,
    ir::{
        Block, BlockLike, Location, Type, Value, ValueLike,
        operation::{OperationBuilder, OperationLike},
    },
};

fn main() {
    let context = Context::new();
    context.set_allow_unregistered_dialects(true);
    let location = Location::unknown(&context);
    let block = Block::new(&[Type::index(&context); 2], &[location; 2]).unwrap();
    let value = Value::from(block.argument(0).unwrap());
    let replacement = Value::from(block.argument(1).unwrap());
    let operation = block.append_operation(
        OperationBuilder::new("foo.bar", location)
            .add_operands(&[value])
            .build()
            .unwrap(),
    );

    let _ = operation.operation_operand(0);
    let _ = value.first_use();
    let _ = value.uses();
    value.replace_all_uses_with(replacement);
    value.replace_all_uses_except(replacement, &[operation]);
}
