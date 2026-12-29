//! Target-independent constants and checked launch geometry for the bootstrap
//! pointwise compute contract. No Rust kernel attribute or device ABI yet.
#![no_std]

/// Fixed local size for the first one-dimensional Vulkan kernel family.
pub const LOCAL_SIZE: u32 = 64;

/// Geometry of a dispatch whose buffers are padded to a full workgroup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    groups: u32,
    padded: u32,
}
impl Grid {
    /// Round a positive element count up to complete workgroups.
    /// Returns None for empty or unrepresentable grids.
    pub fn new(len: usize) -> Option<Self> {
        let n = u32::try_from(len).ok()?;
        if n == 0 {
            return None;
        }
        let groups = n.div_ceil(LOCAL_SIZE);
        let padded = groups.checked_mul(LOCAL_SIZE)?;
        Some(Self { groups, padded })
    }
    /// Number of workgroups in X.
    pub fn groups(self) -> u32 {
        self.groups
    }
    /// Required storage elements for each of the three bindings.
    pub fn padded(self) -> u32 {
        self.padded
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_padding() {
        assert_eq!(Grid::new(0), None);
        for n in 1..=4097usize {
            let g = Grid::new(n).unwrap();
            assert!(g.padded() as usize >= n);
            assert!(g.padded() as usize - n < LOCAL_SIZE as usize);
            assert_eq!(g.groups() * LOCAL_SIZE, g.padded());
        }
        assert!(Grid::new(u32::MAX as usize).is_none());
    }
}
