//! Execute the finite qualification suite and optionally save actual words and modules.
use dialect_spirv::{Kernel, Op};
use spirv_host::dispatch;
use std::io::{BufWriter, Write};
fn step(s: &mut u32) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    *s
}
fn main() {
    let mut expressions = vec![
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
    for seed in 1..=16u32 {
        let mut state = seed;
        let mut expr = vec![Op::A, Op::B, Op::Literal(step(&mut state))];
        for i in 3..16 {
            let j = (step(&mut state) as usize) % i;
            let op = match step(&mut state) % 3 {
                0 => Op::Add(i - 1, j),
                1 => Op::Sub(i - 1, j),
                _ => Op::Mul(i - 1, j),
            };
            expr.push(op);
        }
        expressions.push(expr);
    }
    // Exercise the full admitted SSA length with dependency chain.
    let mut max = vec![Op::A, Op::B];
    for i in 2..1024 {
        max.push(Op::Add(i - 1, i % 2));
    }
    expressions.push(max);
    let dir = std::env::args_os().nth(1).map(std::path::PathBuf::from);
    let mut ops_file = dir
        .as_ref()
        .map(|d| BufWriter::new(std::fs::File::create(d.join("ops.csv")).unwrap()));
    let mut words_file = dir
        .as_ref()
        .map(|d| BufWriter::new(std::fs::File::create(d.join("words.csv")).unwrap()));
    if let Some(w) = ops_file.as_mut() {
        writeln!(w, "kernel,index,op,x,y").unwrap();
    }
    if let Some(w) = words_file.as_mut() {
        writeln!(w, "kernel,n,lane,a,b,got").unwrap();
    }
    let mut count = 0;
    for (ki, ops) in expressions.into_iter().enumerate() {
        if let Some(w) = ops_file.as_mut() {
            for (i, op) in ops.iter().enumerate() {
                let (code, x, y) = match *op {
                    Op::A => ("A", 0, 0),
                    Op::B => ("B", 0, 0),
                    Op::Literal(c) => ("L", u64::from(c), 0),
                    Op::Add(x, y) => ("ADD", x as u64, y as u64),
                    Op::Sub(x, y) => ("SUB", x as u64, y as u64),
                    Op::Mul(x, y) => ("MUL", x as u64, y as u64),
                };
                writeln!(w, "{ki},{i},{code},{x},{y}").unwrap();
            }
        }
        let k = Kernel::new(ops).unwrap();
        if let Some(dir) = dir.as_ref() {
            std::fs::write(
                dir.join(format!("kernel-{ki}.spv")),
                k.emit()
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        }
        let sizes: &[usize] = if ki < 7 {
            &[1, 63, 64, 65, 127, 128, 129, 1025]
        } else if ki < 23 {
            &[65, 257]
        } else {
            &[65]
        };
        for &n in sizes {
            let a: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(0xfedcba98)).collect();
            let b: Vec<u32> = (0..n as u32).map(|i| !i.wrapping_mul(0x1234567)).collect();
            let result = dispatch(&k, &a, &b).expect("real Vulkan dispatch");
            assert_eq!(result.values.len(), n);
            for (lane, ((&a, &b), &got)) in a.iter().zip(&b).zip(&result.values).enumerate() {
                assert_eq!(got, k.eval(a, b));
                count += 1;
                if let Some(w) = words_file.as_mut() {
                    writeln!(w, "{ki},{n},{lane},{a},{b},{got}").unwrap();
                }
            }
            println!("kernel={ki} n={n} device={}", result.device_name);
        }
    }
    if let Some(mut w) = ops_file {
        w.flush().unwrap();
    }
    if let Some(mut w) = words_file {
        w.flush().unwrap();
    }
    println!("EXACT_WORDS={count}");
}
