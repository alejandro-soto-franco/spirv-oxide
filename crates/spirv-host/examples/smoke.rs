//! Bounded physical-device smoke: seven programs, 65 words each.
use dialect_spirv::{Kernel, Op};
use spirv_host::dispatch;
fn main() {
    let programs = [
        vec![Op::A],
        vec![Op::B],
        vec![Op::Literal(u32::MAX)],
        vec![Op::A, Op::B, Op::Add(0, 1)],
        vec![Op::A, Op::B, Op::Sub(0, 1)],
        vec![Op::A, Op::B, Op::Mul(0, 1)],
        vec![
            Op::A,
            Op::B,
            Op::Add(0, 1),
            Op::Literal(3),
            Op::Mul(2, 3),
            Op::Sub(4, 1),
        ],
    ];
    let a: Vec<u32> = (0..65u32).map(|i| i.wrapping_mul(0xfedcba98)).collect();
    let b: Vec<u32> = (0..65u32).map(|i| !i.wrapping_mul(0x1234567)).collect();
    for (k, ops) in programs.into_iter().enumerate() {
        let kernel = Kernel::new(ops).unwrap();
        let result = dispatch(&kernel, &a, &b).expect("Vulkan dispatch");
        assert_eq!(result.values.len(), 65);
        for ((&x, &y), &got) in a.iter().zip(&b).zip(&result.values) {
            let x = u64::from(x);
            let y = u64::from(y);
            let want = match k {
                0 => x,
                1 => y,
                2 => u64::from(u32::MAX),
                3 => x + y,
                4 => (1u64 << 32) + x - y,
                5 => x * y,
                6 => 3 * (x + y) - y,
                _ => unreachable!(),
            } as u32;
            assert_eq!(got, want);
        }
        println!("kernel={k} exact=65 device={}", result.device_name);
    }
    println!("EXACT_WORDS=455");
}
