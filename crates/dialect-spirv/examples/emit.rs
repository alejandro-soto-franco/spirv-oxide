//! Emit a sample validated bootstrap compute module to a file.
use dialect_spirv::{Kernel, Op};
use std::{env, fs};
fn main() {
    let k = Kernel::new(vec![
        Op::A,
        Op::B,
        Op::Add(0, 1),
        Op::Literal(3),
        Op::Mul(2, 3),
        Op::Sub(4, 1),
    ])
    .unwrap();
    let out: Vec<u8> = k.emit().into_iter().flat_map(u32::to_le_bytes).collect();
    fs::write(env::args_os().nth(1).expect("output path"), out).unwrap();
}
