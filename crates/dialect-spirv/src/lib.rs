//! Bootstrap typed SSA expression dialect and SPIR-V 1.3 emission.
//!
//! The first supported domain is pointwise unsigned 32-bit arithmetic with
//! modulo-2^32 semantics. This is intentionally not the planned Pliron bridge
//! or arbitrary Rust/MIR lowering. No user-provided SPIR-V is executed by the
//! companion safe host interface.
#![no_std]
extern crate alloc;
use alloc::vec::Vec;

/// One SSA instruction; operands are indexes of prior instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Load input at binding zero.
    A,
    /// Load input at binding one.
    B,
    /// Unsigned 32-bit literal.
    Literal(u32),
    /// Modulo-2^32 addition of prior values.
    Add(usize, usize),
    /// Modulo-2^32 subtraction of prior values.
    Sub(usize, usize),
    /// Modulo-2^32 multiplication of prior values.
    Mul(usize, usize),
}
/// Invalid SSA input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidKernel {
    /// No output value.
    Empty,
    /// Kernel exceeds the bounded bootstrap domain.
    TooLarge,
    /// Operand was not defined earlier.
    BadOperand(usize),
}
/// Validated program, whose final instruction is the output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kernel {
    ops: Vec<Op>,
}
impl Kernel {
    /// Validate a nonempty straight-line, bounded SSA program.
    pub fn new(ops: Vec<Op>) -> Result<Self, InvalidKernel> {
        if ops.is_empty() {
            return Err(InvalidKernel::Empty);
        }
        if ops.len() > 1024 {
            return Err(InvalidKernel::TooLarge);
        }
        for (i, op) in ops.iter().enumerate() {
            match *op {
                Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) if a >= i || b >= i => {
                    return Err(InvalidKernel::BadOperand(i));
                }
                _ => (),
            }
        }
        Ok(Self { ops })
    }
    /// Reference interpreter on one pair, with exact wrapping semantics.
    pub fn eval(&self, a: u32, b: u32) -> u32 {
        let mut values: Vec<u32> = Vec::with_capacity(self.ops.len());
        for op in &self.ops {
            values.push(match *op {
                Op::A => a,
                Op::B => b,
                Op::Literal(c) => c,
                Op::Add(i, j) => values[i].wrapping_add(values[j]),
                Op::Sub(i, j) => values[i].wrapping_sub(values[j]),
                Op::Mul(i, j) => values[i].wrapping_mul(values[j]),
            });
        }
        values[values.len() - 1]
    }
    /// Emit a complete SPIR-V 1.3 Vulkan compute module for the validated
    /// program. Binding 0/1 input, binding 2 output; all buffers must have
    /// padded storage for every launched invocation. No unchecked raw module
    /// input is accepted by this API.
    pub fn emit(&self) -> Vec<u32> {
        // Fixed IDs are allocated before dynamic SSA IDs. All opcodes and
        // enumerants below are from Khronos SPIR-V core grammar 1.3.
        let mut b = Binary::new();
        b.ins(17, &[1]); // OpCapability Shader
        b.ins(14, &[0, 1]); // Logical GLSL450
        b.ins(15, &[5, 16, 0x6e69_616d, 0, 12]); // GLCompute, main, interface
        b.ins(16, &[16, 17, spirv_device::LOCAL_SIZE, 1, 1]); // LocalSize
        b.ins(71, &[12, 11, 28]); // BuiltIn GlobalInvocationId
        b.ins(71, &[5, 6, 4]); // runtime array ArrayStride 4
        b.ins(71, &[6, 2]); // Block
        b.ins(72, &[6, 0, 35, 0]); // member offset 0
        for (id, binding) in [(13, 0), (14, 1), (15, 2)] {
            b.ins(71, &[id, 34, 0]); // DescriptorSet 0
            b.ins(71, &[id, 33, binding]); // Binding
        }
        b.ins(19, &[1]); // void
        b.ins(21, &[2, 32, 0]); // uint
        b.ins(23, &[3, 2, 3]); // uvec3
        b.ins(32, &[4, 1, 3]); // Input pointer
        b.ins(29, &[5, 2]); // runtime array
        b.ins(30, &[6, 5]); // block
        b.ins(32, &[7, 12, 6]); // StorageBuffer block pointer
        b.ins(32, &[8, 12, 2]); // StorageBuffer uint pointer
        b.ins(33, &[9, 1]); // void function type
        b.ins(43, &[2, 10, 0]); // index zero
        // Constants must precede function instructions; assign one ID per
        // literal or SSA result, even when constants repeat.
        let ids: Vec<u32> = (0..self.ops.len()).map(|_| b.id()).collect();
        for (op, id) in self.ops.iter().zip(&ids) {
            if let Op::Literal(value) = *op {
                b.ins(43, &[2, *id, value]);
            }
        }
        b.ins(59, &[4, 12, 1]); // GlobalInvocationId variable
        for id in [13, 14, 15] {
            b.ins(59, &[7, id, 12]);
        }
        b.ins(54, &[1, 16, 0, 9]); // main
        b.ins(248, &[17]); // entry label
        b.ins(61, &[3, 18, 12]); // load uvec3
        b.ins(81, &[2, 19, 18, 0]); // extract X
        for (op, id) in self.ops.iter().zip(&ids) {
            match *op {
                Op::A | Op::B => {
                    let ptr = b.id();
                    let input = if *op == Op::A { 13 } else { 14 };
                    b.ins(65, &[8, ptr, input, 10, 19]);
                    b.ins(61, &[2, *id, ptr]);
                }
                Op::Literal(_) => (),
                Op::Add(i, j) => b.ins(128, &[2, *id, ids[i], ids[j]]),
                Op::Sub(i, j) => b.ins(130, &[2, *id, ids[i], ids[j]]),
                Op::Mul(i, j) => b.ins(132, &[2, *id, ids[i], ids[j]]),
            }
        }
        let ptr = b.id();
        b.ins(65, &[8, ptr, 15, 10, 19]);
        b.ins(62, &[ptr, ids[ids.len() - 1]]);
        b.ins(253, &[]);
        b.ins(56, &[]);
        b.finish()
    }
}

struct Binary {
    words: Vec<u32>,
    next: u32,
}
impl Binary {
    fn new() -> Self {
        Self {
            words: alloc::vec![0x0723_0203, 0x0001_0300, 0, 0, 0],
            next: 20,
        }
    }
    fn id(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }
    fn ins(&mut self, opcode: u16, args: &[u32]) {
        self.words
            .push(((args.len() as u32 + 1) << 16) | opcode as u32);
        self.words.extend_from_slice(args);
    }
    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next;
        self.words
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    #[test]
    fn rejects_forward_and_empty() {
        assert_eq!(Kernel::new(vec![]), Err(InvalidKernel::Empty));
        assert_eq!(
            Kernel::new(vec![Op::A, Op::Add(0, 1)]),
            Err(InvalidKernel::BadOperand(1))
        );
        assert_eq!(Kernel::new(vec![Op::A; 1025]), Err(InvalidKernel::TooLarge));
    }
    #[test]
    fn wrapping_reference_and_binary() {
        let k = Kernel::new(vec![
            Op::A,
            Op::B,
            Op::Add(0, 1),
            Op::Literal(3),
            Op::Mul(2, 3),
            Op::Sub(4, 1),
        ])
        .unwrap();
        for a in [0, 1, 17, u32::MAX] {
            for b in [0, 1, 19, u32::MAX] {
                let want = ((u64::from(a) + u64::from(b)) * 3 - u64::from(b)) as u32;
                assert_eq!(k.eval(a, b), want);
            }
        }
        let words = k.emit();
        let mut i = 5;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            assert!(n > 0);
            i += n;
        }
        assert_eq!(i, words.len());
        assert_eq!(words, k.emit());
    }
}
