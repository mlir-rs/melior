use melior::{
    Context,
    ir::{
        Block, BlockLike, Location, Type,
        operation::{OperationBuilder, OperationLike},
    },
};

fn main() {
    let context = Context::new();
    context.set_allow_unregistered_dialects(true);
    let location = Location::unknown(&context);
    let block = Block::new(&[Type::index(&context)], &[location]).unwrap();

    let operand = {
        let operation = OperationBuilder::new("foo.bar", location)
            .add_operands(&[block.argument(0).unwrap().into()])
            .build()
            .unwrap();

        unsafe { operation.operation_operand(0) }.unwrap()
    };

    let _ = operand.owner();
}
