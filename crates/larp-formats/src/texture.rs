//! Texture layouts of the console GPU (RDNA2, GFX10.3): a texture's size and
//! alignment, where each mip and array slice starts, the address of each
//! element, and copies between tiled memory and linear rows.
//!
//! Units: an element is a texel, or a 4x4 block of a block-compressed
//! format. Mips of one array slice (or one depth slab of a thick 3D texture)
//! are stored together, smallest first: the mip tail (the small mips sharing
//! one block) at offset 0, mip 0 last.
//!
//! The algorithm follows AMD's address library (addrlib), as shipped in Mesa
//! under `src/amd/addrlib`: block dimensions, mip placement and mip tails
//! from `gfx10addrlib.cpp` and `addrlib2.cpp`
//! (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`,
//! `GetMipTailDim`, `GetMaxNumMipsInTail`, `HwlComputeSurfaceInfoLinear`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`), and the 256-byte micro tile
//! patterns in `MICRO` from `gfx10SwizzlePattern.h` (the RB+ tables, as on
//! RDNA2). addrlib carries this notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A swizzle mode, by its hardware number (addrlib's `ADDR_SW_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_D_T: Swizzle = Swizzle(18);
    pub const SW_4KB_S_X: Swizzle = Swizzle(21);
    pub const SW_4KB_D_X: Swizzle = Swizzle(22);
    pub const SW_4KB_R_X: Swizzle = Swizzle(23);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    /// log2 of the block size in bytes (0 for linear); `None` for modes
    /// GFX10 does not have.
    pub fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    fn standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    fn display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    fn z_order(self) -> bool {
        self.0 == 24
    }

    /// Pipe and bank XOR modes (`_T`, `_X`): their addresses depend on the
    /// GPU's pipe configuration.
    pub fn xor(self) -> bool {
        self.0 >= 16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The description makes no texture (zero size, bad element size, a
    /// mode this dimension cannot use, too many mips).
    Invalid,
    /// A valid layout whose addressing is not implemented here.
    Unsupported,
    /// A buffer is smaller than the layout or the rows need.
    TooSmall,
}

/// One plane of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth: u32,
    pub mips: u32,
    /// 1, 2, 4, 8 or 16.
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

/// Elements along one side of mip `mip` for placement (padding, tail,
/// offsets): addrlib halves mip 0's elements rounding up, which can be one
/// more than [`dim`] for odd sizes.
fn padded_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1 << mip)
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip {
    /// Size in elements (depth 1 unless the texture is 3D).
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Padded size in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    /// Byte offset of its first block in the slice (0 in the tail).
    pub offset: u64,
    /// In the mip tail: byte offset inside the tail block and the element
    /// position the mip starts at.
    pub tail: Option<Tail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub offset: u32,
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub desc: Desc,
    /// Block dimensions in elements (linear: the pitch alignment, 1, 1).
    pub block: [u32; 3],
    /// Log2 of each block dimension for coordinate shifts.
    block_log2: [u32; 3],
    /// 3D blocks span `block[2]` depth slices (GFX10 3D `S` and `D` modes).
    pub thick: bool,
    /// Array slices, depth slices (thin and linear 3D), or depth slabs of
    /// `block[2]` slices (thick 3D), each holding the whole mip chain.
    pub slices: u32,
    /// Bytes of one slice: its whole mip chain.
    pub slice_size: u64,
    pub size: u64,
    pub alignment: u64,
    /// The first mip in the tail; `mips.len()` without one.
    pub first_tail_mip: u32,
    pub mips: Vec<Mip>,
    /// Precomputed block-local byte offsets and strip plan; `None` for linear
    /// and unsupported modes.
    table: Option<TableRef>,
}

/// Coalesced multi-row strip geometry inside a macro-tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StripKind {
    /// 4 consecutive rows × 16 bytes form one contiguous 64-byte cache line
    /// (all 5 thin Standard `_S` element sizes, plus 2B and 4B Display `_D`).
    Rows4x16,
    /// 2 consecutive rows × 32 bytes form one contiguous 64-byte cache line
    /// (16B Display `_D`).
    Rows2x32,
    /// 2 consecutive rows × 16 bytes form one contiguous 32-byte chunk
    /// (8B Display `_D`).
    Rows2x16,
    /// One row at a time in `run_bytes` chunks.
    SingleRow,
}

/// Precomputed per-axis byte offsets and macro-tile copy plan for one
/// `(kind, element_log2, block_log2)` combination.
struct SwizzleTable {
    /// Byte offsets inside a block for coordinates along X, Y, and Z.
    axes: [Box<[u32]>; 3],
    /// Contiguous X run length in bytes (`4`, `8`, `16`, or `32`).
    run_bytes: usize,
    /// Elements per contiguous X run.
    run_elems: usize,
    /// Aligned X run byte offsets inside a macro-tile divided by `run_bytes`.
    col_runs: Box<[u16]>,
    /// Aligned X run byte offsets inside a macro-tile divided by 64 (`Rows4x16`,
    /// `Rows2x32`) or 32 (`Rows2x16`); empty for `SingleRow`.
    col_strips: Box<[u16]>,
    strip: StripKind,
}

#[derive(Clone, Copy)]
struct TableRef(&'static SwizzleTable);

impl PartialEq for TableRef {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for TableRef {}

impl std::fmt::Debug for TableRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwizzleTable")
            .field("run_bytes", &self.0.run_bytes)
            .field("strip", &self.0.strip)
            .finish()
    }
}

impl SwizzleTable {
    fn build(kind: usize, element_log2: u32, block_log2: u32) -> Self {
        let axes =
            pattern(kind, element_log2, block_log2).map(|bits| spread(&bits).into_boxed_slice());
        let elem_bytes = 1usize << element_log2;
        let bw = axes[0].len();
        let bh = axes[1].len();
        let mut run_elems = 1usize;
        while run_elems * 2 <= bw && axes[0][run_elems] as usize == run_elems * elem_bytes {
            run_elems *= 2;
        }
        let mut run_bytes = run_elems * elem_bytes;
        let runs_valid = run_bytes.is_power_of_two()
            && matches!(run_bytes, 4 | 8 | 16 | 32)
            && bw.is_multiple_of(run_elems)
            && (0..bw / run_elems).all(|c| {
                let base = axes[0][c * run_elems];
                (base as usize).is_multiple_of(run_bytes)
                    && (0..run_elems)
                        .all(|k| axes[0][c * run_elems + k] == base + (k * elem_bytes) as u32)
            })
            && axes[1]
                .iter()
                .all(|&o| (o as usize).is_multiple_of(run_bytes))
            && axes[2]
                .iter()
                .all(|&o| (o as usize).is_multiple_of(run_bytes));
        if !runs_valid {
            run_elems = 1;
            run_bytes = elem_bytes;
        }
        let col_runs: Box<[u16]> = (0..bw / run_elems)
            .map(|c| (axes[0][c * run_elems] as usize / run_bytes) as u16)
            .collect();

        let matches_strip = |rows: usize, strip_bytes: usize| {
            runs_valid
                && run_bytes * rows == strip_bytes
                && bh >= rows
                && bh.is_multiple_of(rows)
                && axes[0]
                    .iter()
                    .step_by(run_elems)
                    .all(|&o| (o as usize).is_multiple_of(strip_bytes))
                && (0..bh).step_by(rows).all(|y| {
                    let base = axes[1][y];
                    (base as usize).is_multiple_of(strip_bytes)
                        && (1..rows).all(|k| axes[1][y + k] == base + (k * run_bytes) as u32)
                })
        };
        let (strip, strip_div) = if run_bytes == 16 && matches_strip(4, 64) {
            (StripKind::Rows4x16, 64)
        } else if run_bytes == 32 && matches_strip(2, 64) {
            (StripKind::Rows2x32, 64)
        } else if run_bytes == 16 && matches_strip(2, 32) {
            (StripKind::Rows2x16, 32)
        } else {
            (StripKind::SingleRow, 0)
        };
        let col_strips: Box<[u16]> = if strip_div != 0 {
            (0..bw / run_elems)
                .map(|c| (axes[0][c * run_elems] as usize / strip_div) as u16)
                .collect()
        } else {
            Box::from([])
        };
        Self {
            axes,
            run_bytes,
            run_elems,
            col_runs,
            col_strips,
            strip,
        }
    }
}

/// All 3 kinds × 5 element sizes × 3 block sizes (256 B, 4 KiB, 64 KiB).
static SWIZZLE_TABLES: LazyLock<[[[SwizzleTable; 3]; 5]; 3]> = LazyLock::new(|| {
    std::array::from_fn(|kind| {
        std::array::from_fn(|elem_log2| {
            std::array::from_fn(|block_idx| {
                SwizzleTable::build(kind, elem_log2 as u32, 8 + 4 * block_idx as u32)
            })
        })
    })
});

fn swizzle_table(kind: usize, element_log2: u32, block_log2: u32) -> TableRef {
    let block_idx = ((block_log2 - 8) / 4) as usize;
    TableRef(&SWIZZLE_TABLES[kind][element_log2 as usize][block_idx])
}

/// Micro tile (256 bytes) patterns by log2 of the element size: for each
/// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
/// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
/// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
/// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
/// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// For each axis, the address bit each coordinate bit lands on.
fn pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Byte offsets inside a block for coordinates 0..2^bits of one axis.
fn spread(bits: &[u32]) -> Vec<u32> {
    (0..1u32 << bits.len())
        .map(|c| {
            bits.iter()
                .enumerate()
                .map(|(i, &to)| ((c >> i) & 1) << to)
                .sum()
        })
        .collect()
}

const MAX_MIPS: u32 = 16;

/// The largest width, height and depth (or array size) accepted, in texels.
/// GFX10's image descriptors hold at most 16384 texels per side, so no
/// texture the GPU can use is refused. The bound also keeps every size
/// computed below within `u64` (and its `u32` steps), which unchecked
/// values from a title would otherwise overflow.
const MAX_EXTENT: u32 = 1 << 14;

/// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

impl Layout {
    pub fn new(desc: &Desc) -> Result<Layout, Error> {
        let d = *desc;
        let block_log2 = d.swizzle.block_log2().ok_or(Error::Invalid)?;
        let valid = (1..=MAX_EXTENT).contains(&d.width)
            && (1..=MAX_EXTENT).contains(&d.height)
            && (1..=MAX_EXTENT).contains(&d.depth)
            && (1..=MAX_MIPS).contains(&d.mips)
            && d.element_bytes.is_power_of_two()
            && d.element_bytes <= 16
            && matches!(d.block, 1 | 4)
            && d.samples.is_power_of_two()
            && d.samples <= 8
            && (d.samples == 1 || (d.dimension == Dimension::Tex2d && d.mips == 1))
            && (d.dimension != Dimension::Tex1d || d.height == 1)
            && (d.dimension != Dimension::Tex3d
                || matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(Error::Invalid);
        }
        if block_log2 == 0 {
            Ok(Layout::linear(d))
        } else {
            Ok(Layout::tiled(d, block_log2))
        }
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
    /// smallest first, a 3D texture's depth slices each hold the chain.
    fn linear(d: Desc) -> Layout {
        let bpe = u64::from(d.element_bytes);
        let align = 256 / d.element_bytes;
        let three_d = d.dimension == Dimension::Tex3d;
        let mut mips = vec![];
        let mut offset = 0;
        for i in (0..d.mips).rev() {
            let h = padded_dim(d.height, i, d.block);
            let pitch = padded_dim(d.width, i, d.block).next_multiple_of(align);
            mips.push(Mip {
                width: dim(d.width, i, d.block),
                height: dim(d.height, i, d.block),
                depth: if three_d { dim(d.depth, i, 1) } else { 1 },
                pitch,
                rows: h,
                depth_pitch: if three_d { d.depth } else { 1 },
                offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(h) * bpe;
        }
        mips.reverse();
        Layout {
            desc: d,
            block: [align, 1, 1],
            block_log2: [align.trailing_zeros(), 0, 0],
            thick: false,
            slices: d.depth,
            slice_size: offset,
            size: offset * u64::from(d.depth),
            alignment: 256,
            first_tail_mip: d.mips,
            mips,
            table: None,
        }
    }

    fn tiled(d: Desc, block_log2: u32) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick = d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            // ComputeThickBlockDimension
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [b[0] << amp, b[1] << (amp + rest / 2), b[2] << (amp + u32::from(rest != 0))]
        } else {
            // ComputeThinBlockDimension
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let slices = d.depth.next_multiple_of(block[2]);
        let three_d = d.dimension == Dimension::Tex3d;
        // Mip depths placed by a thick layout (thin ones store depth as
        // slices).
        let mip_depth = |i: u32| if thick { padded_dim(d.depth, i, 1) } else { 1 };
        let depth_of = |i: u32| if three_d { dim(d.depth, i, 1) } else { 1 };
        let (width, height) = (|i| dim(d.width, i, d.block), |i| dim(d.height, i, d.block));
        let padded = |i| (padded_dim(d.width, i, d.block), padded_dim(d.height, i, d.block));
        let table = (!d.swizzle.xor() && d.samples == 1).then(|| {
            let kind = if thick {
                2
            } else {
                usize::from(d.swizzle.display())
            };
            swizzle_table(kind, element_log2, block_log2)
        });
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;
        if d.mips == 1 {
            mips.push(Mip {
                width: width(0),
                height: height(0),
                depth: depth_of(0),
                pitch: width(0).next_multiple_of(block[0]),
                rows: height(0).next_multiple_of(block[1]),
                depth_pitch: if three_d { slices } else { 1 },
                offset: 0,
                tail: None,
            });
            slice_size =
                u64::from(mips[0].pitch) * u64::from(mips[0].rows) * bpe * u64::from(d.samples);
        } else {
            // GetMipTailDim: the largest mip the tail takes.
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail
            // (`ComputeSurfaceInfoMicroTiled`).
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut sizes = [0u64; MAX_MIPS as usize];
            for i in 0..d.mips {
                let (w, h) = padded(i);
                // IsInMipTail: width, height and mip count only, also for
                // thick layouts (a deep tail mip spans several slabs).
                if w <= fixed[0] && h <= fixed[1] && d.mips - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_size += block_bytes / u64::from(block[2]);
                    break;
                }
                let pitch = w.next_multiple_of(block[0]);
                let rows = h.next_multiple_of(block[1]);
                let depth = mip_depth(i).next_multiple_of(block[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                slice_size += one;
                // mipSliceSize: one slab of this mip (one slice when thin).
                sizes[i as usize] = one * u64::from(block[2]);
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if three_d { depth } else { 1 },
                    offset: 0,
                    tail: None,
                });
            }
            // Standard mips from the smallest up, after the tail block.
            let mut offset = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = offset;
                offset += sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let offset = if m > 6 { 16 << m } else { m << 8 };
                // Address bits 8.. of the offset, odd ones x, even ones y.
                let bits = |from: u32| (0..6).map(|b| ((offset >> (from + 2 * b)) & 1) << b).sum();
                let (mut x, mut y): (u32, u32) = (bits(9), bits(8));
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if element_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                let (tx, ty, tz) = (x * micro[0], y * micro[1], 0);
                let tail_offset = if thick {
                    if let Some(table) = table {
                        let axes = &table.0.axes;
                        axes[0][tx as usize] | axes[1][ty as usize] | axes[2][tz as usize]
                    } else {
                        (0..6)
                            .map(|b| (((y >> b) & 1) << (8 + 3 * b)) | (((x >> b) & 1) << (9 + 3 * b)))
                            .sum()
                    }
                } else {
                    offset
                };
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if thick {
                        mip_depth(i).next_multiple_of(BLOCK_256_3D[element_log2 as usize][2])
                    } else {
                        1
                    },
                    offset: 0,
                    tail: Some(Tail {
                        offset: tail_offset,
                        x: tx,
                        y: ty,
                        z: tz,
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }
        // Thick layouts store each depth slab's whole chain together
        // (addrlib: `sliceSize * blockSlices` per slab, larp #3845).
        // `Mip::offset` is addrlib's `macroBlockOffset`. Thin: `block[2]` is 1.
        let slice_size = slice_size * u64::from(block[2]);
        let slices = slices / block[2];
        Layout {
            desc: d,
            block,
            block_log2: block.map(u32::trailing_zeros),
            thick,
            slices,
            slice_size,
            size: slice_size * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            table,
        }
    }

    /// Whether [`Layout::offset`] and the copies work for this layout:
    /// linear and the modes without pipe or bank XOR, single-sampled.
    ///
    /// shortcut: no addressing for the XOR modes (`_X`, `_T`) and MSAA;
    /// they need the GPU's pipe and bank configuration (Series X and S
    /// differ). Titles use them for render targets and depth, which the
    /// host renders; add them when a title copies into or out of one.
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || self.table.is_some()
    }

    /// The slice and the depth inside it for `z` (an array slice or a 3D
    /// depth slice).
    fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            (z >> self.block_log2[2], z & (self.block[2] - 1))
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z`. Coordinates must lie inside the mip.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = if self.desc.dimension == Dimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        let inside = x < m.width && y < m.height && z < depth;
        if !inside || !self.addressable() {
            return Err(if inside {
                Error::Unsupported
            } else {
                Error::Invalid
            });
        }
        let (slice, z) = self.split(z);
        let base = u64::from(slice) * self.slice_size + m.offset;
        if self.desc.swizzle == Swizzle::LINEAR {
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + row * u64::from(self.desc.element_bytes));
        }
        Ok(base + self.row(m, y, z) + self.column(m, x))
    }

    /// The part of an address that depends on the row (and depth in a
    /// thick block).
    fn row(&self, m: &Mip, y: u32, z: u32) -> u64 {
        let axes = &self.table.expect("addressable tiled layout").0.axes;
        let [bw_log2, bh_log2, _] = self.block_log2;
        let log2 = self.alignment.trailing_zeros();
        // In the tail the pattern of the shifted position gives the mip's
        // offset inside the tail block.
        let y = y + m.tail.map_or(0, |t| t.y);
        let z = z + m.tail.map_or(0, |t| t.z);
        let blocks = u64::from(y >> bh_log2) * u64::from(m.pitch >> bw_log2);
        (blocks << log2) + u64::from(axes[1][(y & (self.block[1] - 1)) as usize] | axes[2][z as usize])
    }

    /// The part of an address that depends on the column.
    fn column(&self, m: &Mip, x: u32) -> u64 {
        let axes = &self.table.expect("addressable tiled layout").0.axes;
        let x = x + m.tail.map_or(0, |t| t.x);
        (u64::from(x >> self.block_log2[0]) << self.alignment.trailing_zeros())
            + u64::from(axes[0][(x & (self.block[0] - 1)) as usize])
    }

    /// Depth slices a subresource of mip `mip` covers: the mip's depth for
    /// 3D textures, else 1 (one array slice).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |m| m.depth)
    }

    /// The bytes from the texture's start that mip `first` and the smaller
    /// ones take: the smaller a mip, the nearer the start it lies, so a
    /// title that streams textures has memory for the smaller mips only and
    /// another texture right behind them. All of the layout where slices
    /// follow each other (each holds its whole chain).
    pub fn bytes_from(&self, first: u32) -> u64 {
        let whole = first == 0
            || self.slices != 1
            || self.thick
            || self.desc.dimension == Dimension::Tex3d
            || self.desc.samples != 1
            || first >= self.desc.mips;
        if whole {
            return self.size;
        }
        self.mips[first as usize..]
            .iter()
            .map(|m| match m.tail {
                Some(_) => self.alignment,
                None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.desc.element_bytes),
            })
            .max()
            .unwrap_or(self.size)
            .min(self.size)
    }

    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes, or the [`Layout::bytes_from`] of the mip)
    /// into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<true>(tiled, linear, mip, slice, row_pitch, depth_pitch)
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<false>(linear, tiled, mip, slice, row_pitch, depth_pitch)
    }

    /// Copies contiguous runs in one direction between the two layouts.
    #[allow(clippy::too_many_arguments)]
    fn walk<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let slice_len = (m.height as usize - 1)
            .checked_mul(row_pitch)
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;
        if row_pitch < bytes || (depth > 1 && depth_pitch < slice_len) {
            return Err(Error::TooSmall);
        }
        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .and_then(|offset| offset.checked_add(slice_len))
            .ok_or(Error::TooSmall)?;
        let (tiled_len, linear_len) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        if tiled_len < self.bytes_from(mip) as usize || linear_len < need {
            return Err(Error::TooSmall);
        }
        if self.desc.swizzle == Swizzle::LINEAR {
            for z in 0..depth {
                let (s, _) = self.split(first + z);
                let base = u64::from(s) * self.slice_size + m.offset;
                for y in 0..m.height {
                    let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                    let tiled_row = (base + u64::from(y) * u64::from(m.pitch) * n as u64) as usize;
                    copy_run::<DETILE>(src, dst, tiled_row, linear_row, bytes);
                }
            }
            return Ok(());
        }

        if m.tail.is_some() {
            // Use the same coordinates as offset() for mips sharing the tail block.
            for z in 0..depth {
                let (s, inner) = self.split(first + z);
                let base = u64::from(s) * self.slice_size + m.offset;
                let linear_z = z as usize * depth_pitch;
                for y in 0..m.height {
                    let tiled_row = base + self.row(m, y, inner);
                    let linear_row = linear_z + y as usize * row_pitch;
                    for x in 0..m.width {
                        let tiled = (tiled_row + self.column(m, x)) as usize;
                        copy_run::<DETILE>(src, dst, tiled, linear_row + x as usize * n, n);
                    }
                }
            }
            return Ok(());
        }

        let table = self.table.ok_or(Error::Unsupported)?.0;
        let block_log2 = self.alignment.trailing_zeros();
        let block_bytes = self.alignment as usize;

        // Process one macro-tile at a time so each block stays hot in L1/L2
        // cache, bounds are checked once per block, and adjacent rows sharing
        // a 64-byte cache line are copied together in a single pass.
        let bw = self.block[0] as usize;
        let bh = self.block[1] as usize;
        let blocks_per_row = (m.pitch >> self.block_log2[0]) as usize;
        let tile_rows = (m.height as usize).div_ceil(bh);
        let tile_cols = (m.width as usize).div_ceil(bw);

        // One row of macro-tiles (`by`) of slice `z`, into or out of `dst`,
        // whose first byte is linear offset `dst_at` (0: all of it).
        let tile_row = |src: &[u8], dst: &mut [u8], dst_at: usize, z: u32, by: usize| {
            let (s, inner) = self.split(first + z);
            let base = (u64::from(s) * self.slice_size + m.offset) as usize;
            let z_off = table.axes[2][inner as usize] as usize;
            let linear_z = z as usize * depth_pitch;
            let y0 = by * bh;
            let tile_h = (m.height as usize - y0).min(bh);
            let tile_row_base = base + ((by * blocks_per_row) << block_log2);
            for bx in 0..tile_cols {
                let x0 = bx * bw;
                let tile_w = (m.width as usize - x0).min(bw);
                let block_start = tile_row_base + (bx << block_log2);
                let lin_base = linear_z + y0 * row_pitch + x0 * n - dst_at;
                let block = BlockCopy {
                    block_start,
                    block_bytes,
                    lin_base,
                    row_pitch,
                    elem_bytes: n,
                    z_off,
                    table,
                };
                copy_block::<DETILE>(src, dst, &block, tile_w, tile_h, block_log2);
            }
        };

        // Multi-threaded row-band detile for large (>= 16 MiB) mips (`larpcity/larp#3635`).
        const PARALLEL_MIN_BYTES: usize = 16 << 20;
        let units = depth as usize * tile_rows;
        let unit_at = |u: usize| (u / tile_rows) * depth_pitch + (u % tile_rows) * bh * row_pitch;
        let total = depth as usize * m.height as usize * bytes;
        // The pitch checks above guarantee that consecutive slices do not overlap.
        let wanted = if DETILE && units >= 8 && total >= PARALLEL_MIN_BYTES {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(4)
                .min(total / (2 << 20))
                .min(units)
        } else {
            1
        };
        let helpers = Helpers::take(&DETILE_HELPERS_BUSY, wanted.saturating_sub(1));
        let workers = 1 + helpers.0;
        if workers <= 1 {
            for u in 0..units {
                tile_row(src, dst, 0, (u / tile_rows) as u32, u % tile_rows);
            }
            return Ok(());
        }
        let per_band = units.div_ceil(workers);
        let end = need;
        let tile_row = &tile_row;
        std::thread::scope(|scope| {
            let mut rest = &mut dst[..end];
            let mut at = 0usize;
            let mut u0 = 0usize;
            while u0 < units {
                let u1 = (u0 + per_band).min(units);
                let band_end = if u1 < units { unit_at(u1) } else { end };
                let (band, tail) = std::mem::take(&mut rest).split_at_mut(band_end - at);
                rest = tail;
                let band_start = at;
                at = band_end;
                let mut run = move || {
                    for u in u0..u1 {
                        tile_row(src, band, band_start, (u / tile_rows) as u32, u % tile_rows);
                    }
                };
                if u1 < units {
                    scope.spawn(run);
                } else {
                    run();
                }
                u0 = u1;
            }
        });
        drop(helpers);
        Ok(())
    }
}

/// Process-wide budget of helper threads across concurrent large detiles.
const DETILE_HELPERS: usize = 3;
static DETILE_HELPERS_BUSY: AtomicUsize = AtomicUsize::new(0);

struct Helpers<'a>(usize, &'a AtomicUsize);

impl<'a> Helpers<'a> {
    fn take(busy: &'a AtomicUsize, want: usize) -> Self {
        if want == 0 {
            return Helpers(0, busy);
        }
        let mut now = busy.load(Ordering::Relaxed);
        loop {
            let n = want.min(DETILE_HELPERS.saturating_sub(now));
            if n == 0 {
                return Helpers(0, busy);
            }
            match busy.compare_exchange_weak(now, now + n, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Helpers(n, busy),
                Err(seen) => now = seen,
            }
        }
    }
}

impl Drop for Helpers<'_> {
    fn drop(&mut self) {
        if self.0 > 0 {
            self.1.fetch_sub(self.0, Ordering::AcqRel);
        }
    }
}

struct BlockCopy<'a> {
    block_start: usize,
    block_bytes: usize,
    lin_base: usize,
    row_pitch: usize,
    elem_bytes: usize,
    z_off: usize,
    table: &'a SwizzleTable,
}

fn copy_run<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled: usize,
    linear: usize,
    len: usize,
) {
    let (from, to) = if DETILE {
        (tiled, linear)
    } else {
        (linear, tiled)
    };
    dst[to..][..len].copy_from_slice(&src[from..][..len]);
}

fn copy_block<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    block: &BlockCopy<'_>,
    tile_w: usize,
    tile_h: usize,
    block_log2: u32,
) {
    let table = block.table;
    let full_cols = tile_w / table.run_elems;
    let rem_start = full_cols * table.run_elems;
    let mut ly = 0usize;

    if full_cols > 0 {
        let col_strips = &table.col_strips[..full_cols.min(table.col_strips.len())];
        let strip_ok = !col_strips.is_empty()
            && match table.strip {
                StripKind::Rows4x16 | StripKind::Rows2x32 => block.z_off.is_multiple_of(64),
                StripKind::Rows2x16 => block.z_off.is_multiple_of(32),
                StripKind::SingleRow => false,
            };
        if strip_ok {
            ly = match block_log2 {
                16 => copy_strips::<1024, 2048, DETILE>(src, dst, block, tile_h, col_strips),
                12 => copy_strips::<64, 128, DETILE>(src, dst, block, tile_h, col_strips),
                8 => copy_strips::<4, 8, DETILE>(src, dst, block, tile_h, col_strips),
                _ => 0,
            };
        }

        // Remaining rows (bottom edge or SingleRow patterns) in `run_bytes` chunks.
        let col_runs = &table.col_runs[..full_cols];
        let row_bytes = full_cols * table.run_bytes;
        while ly < tile_h {
            let yz = (table.axes[1][ly] as usize) | block.z_off;
            let lin_row = block.lin_base + ly * block.row_pitch;
            match table.run_bytes {
                32 => copy_row_runs::<32, DETILE>(
                    src,
                    dst,
                    block,
                    col_runs,
                    yz >> 5,
                    lin_row,
                    row_bytes,
                ),
                16 => copy_row_runs::<16, DETILE>(
                    src,
                    dst,
                    block,
                    col_runs,
                    yz >> 4,
                    lin_row,
                    row_bytes,
                ),
                8 => copy_row_runs::<8, DETILE>(
                    src,
                    dst,
                    block,
                    col_runs,
                    yz >> 3,
                    lin_row,
                    row_bytes,
                ),
                4 => copy_row_runs::<4, DETILE>(
                    src,
                    dst,
                    block,
                    col_runs,
                    yz >> 2,
                    lin_row,
                    row_bytes,
                ),
                _ => {
                    for x in 0..rem_start {
                        let off = block.block_start + ((table.axes[0][x] as usize) | yz);
                        copy_run::<DETILE>(
                            src,
                            dst,
                            off,
                            lin_row + x * block.elem_bytes,
                            block.elem_bytes,
                        );
                    }
                }
            }
            ly += 1;
        }
    }

    // Trailing partial-run elements on the rightmost column of an unaligned width.
    if rem_start < tile_w {
        for y in 0..tile_h {
            let yz = (table.axes[1][y] as usize) | block.z_off;
            let lin_row = block.lin_base + y * block.row_pitch;
            for x in rem_start..tile_w {
                let off = block.block_start + ((table.axes[0][x] as usize) | yz);
                copy_run::<DETILE>(
                    src,
                    dst,
                    off,
                    lin_row + x * block.elem_bytes,
                    block.elem_bytes,
                );
            }
        }
    }
}

fn copy_strips<const LINES64: usize, const CHUNKS32: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    block: &BlockCopy<'_>,
    tile_h: usize,
    col_strips: &[u16],
) -> usize {
    let table = block.table;
    let block_end = block.block_start + block.block_bytes;
    let mut ly = 0;
    match table.strip {
        StripKind::Rows4x16 => {
            let end = tile_h & !3;
            if DETILE {
                let tile64 = src[block.block_start..block_end].as_chunks::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    detile_strip_4x16::<LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &mut dst[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 4;
                }
            } else {
                let tile64 = dst[block.block_start..block_end].as_chunks_mut::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    tile_strip_4x16::<LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &src[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 4;
                }
            }
        }
        StripKind::Rows2x32 => {
            let end = tile_h & !1;
            if DETILE {
                let tile64 = src[block.block_start..block_end].as_chunks::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    detile_strip_2::<64, 32, LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &mut dst[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            } else {
                let tile64 = dst[block.block_start..block_end].as_chunks_mut::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    tile_strip_2::<64, 32, LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &src[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            }
        }
        StripKind::Rows2x16 => {
            let end = tile_h & !1;
            if DETILE {
                let tile32 = src[block.block_start..block_end].as_chunks::<32>().0;
                while ly < end {
                    let y_chunk = ((table.axes[1][ly] as usize) | block.z_off) >> 5;
                    detile_strip_2::<32, 16, CHUNKS32>(
                        tile32,
                        col_strips,
                        y_chunk,
                        &mut dst[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            } else {
                let tile32 = dst[block.block_start..block_end].as_chunks_mut::<32>().0;
                while ly < end {
                    let y_chunk = ((table.axes[1][ly] as usize) | block.z_off) >> 5;
                    tile_strip_2::<32, 16, CHUNKS32>(
                        tile32,
                        col_strips,
                        y_chunk,
                        &src[block.lin_base + ly * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            }
        }
        StripKind::SingleRow => {}
    }
    ly
}

#[inline(always)]
fn detile_strip_4x16<const BLOCK_LINES: usize>(
    tile64: &[[u8; 64]],
    col_strips: &[u16],
    y_line: usize,
    dst: &mut [u8],
    row_pitch: usize,
) {
    let mask = BLOCK_LINES - 1;
    let n = col_strips.len();
    let strip_bytes = n * 16;
    let (row0, rest) = dst.split_at_mut(row_pitch);
    let (row1, rest) = rest.split_at_mut(row_pitch);
    let (row2, row3) = rest.split_at_mut(row_pitch);
    let d0 = row0[..strip_bytes].as_chunks_mut::<16>().0;
    let d1 = row1[..strip_bytes].as_chunks_mut::<16>().0;
    let d2 = row2[..strip_bytes].as_chunks_mut::<16>().0;
    let d3 = row3[..strip_bytes].as_chunks_mut::<16>().0;
    assert!(tile64.len() == BLOCK_LINES);
    assert!(d0.len() == n && d1.len() == n && d2.len() == n && d3.len() == n);
    for i in 0..n {
        let idx = y_line | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_LINES);
        let chunks = tile64[idx & mask].as_chunks::<16>().0;
        d0[i] = chunks[0];
        d1[i] = chunks[1];
        d2[i] = chunks[2];
        d3[i] = chunks[3];
    }
}

#[inline(always)]
fn tile_strip_4x16<const BLOCK_LINES: usize>(
    tile64: &mut [[u8; 64]],
    col_strips: &[u16],
    y_line: usize,
    src: &[u8],
    row_pitch: usize,
) {
    let mask = BLOCK_LINES - 1;
    let n = col_strips.len();
    let strip_bytes = n * 16;
    let s0 = src[..strip_bytes].as_chunks::<16>().0;
    let s1 = src[row_pitch..][..strip_bytes].as_chunks::<16>().0;
    let s2 = src[2 * row_pitch..][..strip_bytes].as_chunks::<16>().0;
    let s3 = src[3 * row_pitch..][..strip_bytes].as_chunks::<16>().0;
    assert!(tile64.len() == BLOCK_LINES);
    assert!(s0.len() == n && s1.len() == n && s2.len() == n && s3.len() == n);
    for i in 0..n {
        let idx = y_line | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_LINES);
        let chunks = tile64[idx & mask].as_chunks_mut::<16>().0;
        chunks[0] = s0[i];
        chunks[1] = s1[i];
        chunks[2] = s2[i];
        chunks[3] = s3[i];
    }
}

#[inline(always)]
fn detile_strip_2<const STRIP: usize, const RUN: usize, const BLOCK_CHUNKS: usize>(
    tile: &[[u8; STRIP]],
    col_strips: &[u16],
    y_chunk: usize,
    dst: &mut [u8],
    row_pitch: usize,
) {
    let mask = BLOCK_CHUNKS - 1;
    let n = col_strips.len();
    let strip_bytes = n * RUN;
    let (row0, row1) = dst.split_at_mut(row_pitch);
    let d0 = row0[..strip_bytes].as_chunks_mut::<RUN>().0;
    let d1 = row1[..strip_bytes].as_chunks_mut::<RUN>().0;
    assert!(tile.len() == BLOCK_CHUNKS && d0.len() == n && d1.len() == n);
    for i in 0..n {
        let idx = y_chunk | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_CHUNKS);
        let chunks = tile[idx & mask].as_chunks::<RUN>().0;
        d0[i] = chunks[0];
        d1[i] = chunks[1];
    }
}

#[inline(always)]
fn tile_strip_2<const STRIP: usize, const RUN: usize, const BLOCK_CHUNKS: usize>(
    tile: &mut [[u8; STRIP]],
    col_strips: &[u16],
    y_chunk: usize,
    src: &[u8],
    row_pitch: usize,
) {
    let mask = BLOCK_CHUNKS - 1;
    let n = col_strips.len();
    let strip_bytes = n * RUN;
    let s0 = src[..strip_bytes].as_chunks::<RUN>().0;
    let s1 = src[row_pitch..][..strip_bytes].as_chunks::<RUN>().0;
    assert!(tile.len() == BLOCK_CHUNKS && s0.len() == n && s1.len() == n);
    for i in 0..n {
        let idx = y_chunk | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_CHUNKS);
        let chunks = tile[idx & mask].as_chunks_mut::<RUN>().0;
        chunks[0] = s0[i];
        chunks[1] = s1[i];
    }
}

#[inline]
fn copy_row_runs<const N: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    block: &BlockCopy<'_>,
    col_runs: &[u16],
    yz_run: usize,
    lin_row: usize,
    row_bytes: usize,
) {
    let block_end = block.block_start + block.block_bytes;
    if DETILE {
        let tiled = src[block.block_start..block_end].as_chunks::<N>().0;
        let mask = tiled.len() - 1;
        let linear = dst[lin_row..][..row_bytes].as_chunks_mut::<N>().0;
        for (out, &col) in linear.iter_mut().zip(col_runs) {
            let idx = yz_run | usize::from(col);
            debug_assert!(idx < tiled.len());
            *out = tiled[idx & mask];
        }
    } else {
        let tiled = dst[block.block_start..block_end].as_chunks_mut::<N>().0;
        let mask = tiled.len() - 1;
        let linear = src[lin_row..][..row_bytes].as_chunks::<N>().0;
        for (input, &col) in linear.iter().zip(col_runs) {
            let idx = yz_run | usize::from(col);
            debug_assert!(idx < tiled.len());
            tiled[idx & mask] = *input;
        }
    }
}

/// What a DXGI format stores per element: bytes, texels per element side
/// (4 for block compression), and whether its stencil is a second plane
/// (the GPU keeps depth and stencil apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bytes: u32,
    pub block: u32,
    pub stencil: bool,
}

/// By DXGI format number. `None` for 96-bit, 1-bit, packed 4:2:2 and video
/// formats.
///
/// shortcut: those formats have no layout here; add them when a title uses
/// one.
pub fn format(dxgi: u32) -> Option<Format> {
    let (bytes, block, stencil) = match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    };
    Some(Format {
        bytes,
        block,
        stencil,
    })
}

/// A texture as the console allocates it: a D3D12-style description with
/// a swizzle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// 0: the full chain.
    pub mips: u32,
    /// DXGI format number.
    pub format: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// From the start of the texture.
    pub offset: u64,
    pub stencil: bool,
    pub layout: Layout,
}

/// Every data plane of a texture (depth, then stencil), placed one after
/// the other.
///
/// shortcut: no compression metadata planes (HTILE, CMASK, FMASK, DCC);
/// the console adds them to render targets and depth buffers unless the
/// description denies them, so those are smaller here than on the console.
/// The host GPU renders them, so nothing reads that memory; add the planes
/// if a title sizes a pool from console sizes and runs out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub planes: Vec<Plane>,
    pub size: u64,
    pub alignment: u64,
}

impl Texture {
    pub fn new(desc: &TextureDesc) -> Result<Texture, Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => 32 - desc.width.max(desc.height).max(depth3d).max(1).leading_zeros(),
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let mut planes = vec![Plane {
            offset: 0,
            stencil: false,
            layout: Layout::new(&plane(f.bytes))?,
        }];
        if f.stencil {
            let layout = Layout::new(&plane(1))?;
            let offset = planes[0].layout.size.next_multiple_of(layout.alignment);
            planes.push(Plane {
                offset,
                stencil: true,
                layout,
            });
        }
        let last = &planes[planes.len() - 1];
        let size = last.offset + last.layout.size;
        let alignment = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);
        Ok(Texture {
            planes,
            size,
            alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_depth_pitch_must_cover_the_last_active_row() {
        let pixels = [1, 2, 0xcc, 0xcc, 3, 4, 5, 6, 0xcc, 0xcc, 7, 8];
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex3d,
                depth: 2,
                width: 2,
                height: 2,
                mips: 2,
                element_bytes: 1,
                block: 1,
                samples: 1,
                swizzle,
            })
            .unwrap();
            let mut tiled = vec![0xaa; layout.size as usize];
            let mut back = [0xcc; 12];
            for pitch in [0, 5] {
                assert_eq!(
                    layout.tile(&mut tiled, 0, 0, &pixels, 4, pitch),
                    Err(Error::TooSmall)
                );
                assert!(tiled.iter().all(|&b| b == 0xaa));
                assert_eq!(
                    layout.detile(&tiled, 0, 0, &mut back, 4, pitch),
                    Err(Error::TooSmall)
                );
                assert_eq!(back, [0xcc; 12]);
            }
            // The next slice may start immediately after the last active pixel.
            layout.tile(&mut tiled, 0, 0, &pixels, 4, 6).unwrap();
            layout.detile(&tiled, 0, 0, &mut back, 4, 6).unwrap();
            assert_eq!(back, pixels);
            // Mip 1 has only one slice and needs no depth pitch.
            layout.tile(&mut tiled, 1, 0, &[42], 1, 0).unwrap();
            let mut mip = [0];
            layout.detile(&tiled, 1, 0, &mut mip, 1, 0).unwrap();
            assert_eq!(mip, [42]);
        }
    }

    fn verify_roundtrip(desc: Desc, mip: u32, slice: u32, extra_pitch: usize) {
        verify_roundtrip_after(desc, mip, slice, extra_pitch, &|| {});
    }

    fn verify_roundtrip_after(
        desc: Desc,
        mip: u32,
        slice: u32,
        extra_pitch: usize,
        ready: &dyn Fn(),
    ) {
        let layout = Layout::new(&desc).expect("valid layout");
        let m = &layout.mips[mip as usize];
        let n = desc.element_bytes as usize;
        let row_bytes = m.width as usize * n;
        let row_pitch = row_bytes + extra_pitch;
        let depth_pitch = row_pitch * m.height as usize;

        let mut tiled = vec![0u8; layout.size as usize];
        for (i, b) in tiled.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8;
        }
        let mut linear = vec![0xAAu8; depth_pitch * m.depth as usize];
        ready();
        layout
            .detile(&tiled, mip, slice, &mut linear, row_pitch, depth_pitch)
            .expect("detile");

        let step_x = (m.width / 17).max(1);
        let step_y = (m.height / 17).max(1);
        for z in 0..m.depth {
            let z_coord = if desc.dimension == Dimension::Tex3d {
                z
            } else {
                slice
            };
            for y in (0..m.height).step_by(step_y as usize) {
                for x in (0..m.width).step_by(step_x as usize) {
                    let off = layout.offset(mip, x, y, z_coord).unwrap() as usize;
                    let lin = z as usize * depth_pitch + y as usize * row_pitch + x as usize * n;
                    assert_eq!(&linear[lin..lin + n], &tiled[off..off + n]);
                }
            }
        }

        let mut retiled = vec![0u8; layout.size as usize];
        layout
            .tile(&mut retiled, mip, slice, &linear, row_pitch, depth_pitch)
            .expect("tile");
        let mut redetiled = vec![0x55u8; depth_pitch * m.depth as usize];
        layout
            .detile(&retiled, mip, slice, &mut redetiled, row_pitch, depth_pitch)
            .expect("re-detile");
        for z in 0..m.depth as usize {
            for y in 0..m.height as usize {
                let off = z * depth_pitch + y * row_pitch;
                assert_eq!(
                    &redetiled[off..off + row_bytes],
                    &linear[off..off + row_bytes]
                );
            }
        }
    }

    #[test]
    fn detile_of_a_large_mip_bands_its_tile_rows() {
        for extra_pitch in [0, 64] {
            verify_roundtrip(
                Desc {
                    dimension: Dimension::Tex2d,
                    width: 2048,
                    height: 2048,
                    depth: 1,
                    mips: 1,
                    element_bytes: 4,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::SW_64KB_S,
                },
                0,
                0,
                extra_pitch,
            );
        }
    }

    #[test]
    fn detile_of_a_3d_mip_bands_rows_across_its_slices() {
        for extra_pitch in [0, 64] {
            verify_roundtrip(
                Desc {
                    dimension: Dimension::Tex3d,
                    width: 256,
                    height: 256,
                    depth: 64,
                    mips: 1,
                    element_bytes: 4,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::SW_64KB_S,
                },
                0,
                0,
                extra_pitch,
            );
        }
    }

    #[test]
    fn detile_helpers_are_bounded_across_callers() {
        let busy = AtomicUsize::new(0);
        let a = Helpers::take(&busy, 3);
        assert_eq!(a.0, 3);
        let b = Helpers::take(&busy, 3);
        assert_eq!(b.0, 0);
        drop(a);
        let c = Helpers::take(&busy, 2);
        let d = Helpers::take(&busy, 3);
        assert_eq!((c.0, d.0), (2, 1));
        drop((b, c, d));
        assert_eq!(busy.load(Ordering::SeqCst), 0);

        let peak = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..2000 {
                        let h = Helpers::take(&busy, 3);
                        peak.fetch_max(busy.load(Ordering::SeqCst), Ordering::SeqCst);
                        drop(h);
                    }
                });
            }
        });
        assert!(peak.load(Ordering::SeqCst) <= DETILE_HELPERS);
        assert_eq!(busy.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn large_detiles_at_once_share_the_helpers() {
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|s| {
            for extra_pitch in [0, 64, 0, 64] {
                let start = &start;
                s.spawn(move || {
                    verify_roundtrip_after(
                        Desc {
                            dimension: Dimension::Tex2d,
                            width: 2048,
                            height: 2048,
                            depth: 1,
                            mips: 1,
                            element_bytes: 4,
                            block: 1,
                            samples: 1,
                            swizzle: Swizzle::SW_64KB_S,
                        },
                        0,
                        0,
                        extra_pitch,
                        &|| {
                            start.wait();
                        },
                    );
                });
            }
        });
    }

    fn desc(
        dimension: Dimension,
        [width, height, depth]: [u32; 3],
        mips: u32,
        element_bytes: u32,
        block: u32,
        swizzle: Swizzle,
    ) -> Desc {
        Desc {
            dimension,
            width,
            height,
            depth,
            mips,
            element_bytes,
            block,
            samples: 1,
            swizzle,
        }
    }

    fn fill_pattern(buf: &mut [u8], seed: u64) {
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        for chunk in buf.chunks_mut(8) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let bytes = x.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }

    fn verify_layout(d: Desc, extra_row_pad: usize) {
        let layout = Layout::new(&d).expect("valid layout");
        assert!(layout.addressable());
        let mut tiled = vec![0u8; layout.size as usize];
        fill_pattern(&mut tiled, 0x1234_5678);
        let bpe = d.element_bytes as usize;
        let slices = if d.dimension == Dimension::Tex3d {
            1
        } else {
            layout.slices
        };

        for mip in 0..d.mips {
            let m = &layout.mips[mip as usize];
            let row_bytes = m.width as usize * bpe;
            let row_pitch = (row_bytes + extra_row_pad).next_multiple_of(256);
            let depth_pitch = row_pitch * m.height as usize;
            let linear_len = depth_pitch * m.depth as usize;
            let mut linear = vec![0xAAu8; linear_len];

            for slice in 0..slices {
                linear.fill(0xAA);
                layout
                    .detile(&tiled, mip, slice, &mut linear, row_pitch, depth_pitch)
                    .unwrap();
                let mut retiled = vec![0x5Au8; layout.size as usize];
                layout
                    .tile(&mut retiled, mip, slice, &linear, row_pitch, depth_pitch)
                    .unwrap();

                for z in 0..m.depth {
                    let z_arg = if d.dimension == Dimension::Tex3d {
                        z
                    } else {
                        slice
                    };
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let off = layout.offset(mip, x, y, z_arg).unwrap() as usize;
                            let lin =
                                z as usize * depth_pitch + y as usize * row_pitch + x as usize * bpe;
                            assert_eq!(
                                &linear[lin..lin + bpe],
                                &tiled[off..off + bpe],
                                "detile {d:?} m={mip} ({x},{y},{z})"
                            );
                            assert_eq!(
                                &retiled[off..off + bpe],
                                &tiled[off..off + bpe],
                                "tile {d:?} m={mip} ({x},{y},{z})"
                            );
                        }
                    }
                }

                // Also verify detile on a truncated buffer of exact `bytes_from(mip)` length.
                let min_bytes = layout.bytes_from(mip) as usize;
                if min_bytes < tiled.len() {
                    let mut linear_min = vec![0x55u8; linear_len];
                    layout
                        .detile(
                            &tiled[..min_bytes],
                            mip,
                            slice,
                            &mut linear_min,
                            row_pitch,
                            depth_pitch,
                        )
                        .unwrap();
                    for z in 0..m.depth {
                        for y in 0..m.height {
                            let row = z as usize * depth_pitch + y as usize * row_pitch;
                            assert_eq!(
                                &linear_min[row..row + row_bytes],
                                &linear[row..row + row_bytes]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn detile_and_tile_match_offset_across_2d_swizzles_sizes_and_mips() {
        let swizzles = [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ];
        // Power-of-two, odd, non-block-aligned, partial/multi macro-tiles, and mip tails.
        let shapes: &[(u32, u32, u32, u32)] = &[
            (1, 1, 1, 1),
            (3, 5, 1, 1),
            (13, 7, 1, 4),
            (65, 67, 1, 7),
            (128, 128, 2, 8),
            (260, 132, 1, 5),
        ];
        for swizzle in swizzles {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                let blk = if bpe >= 8 { 4 } else { 1 };
                for &(w, h, depth, mips) in shapes {
                    verify_layout(
                        desc(
                            Dimension::Tex2d,
                            [w * blk, h * blk, depth],
                            mips,
                            bpe,
                            blk,
                            swizzle,
                        ),
                        0,
                    );
                }
            }
        }
    }

    #[test]
    fn detile_and_tile_match_offset_for_non_minimal_pitch_and_odd_blocks() {
        for swizzle in [
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
        ] {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                verify_layout(
                    desc(Dimension::Tex2d, [197, 131, 1], 4, bpe, 1, swizzle),
                    512,
                );
            }
        }
    }

    #[test]
    fn odd_bc_mips_accept_the_exact_tiled_prefix() {
        for element_bytes in [8, 16] {
            let d = desc(
                Dimension::Tex2d,
                [517, 269, 1],
                8,
                element_bytes,
                4,
                Swizzle::SW_4KB_D,
            );
            verify_layout(d, 17);

            let layout = Layout::new(&d).unwrap();
            // Test both a standard mip and the first mip sharing the tail.
            for mip in [1, layout.first_tail_mip] {
                let m = &layout.mips[mip as usize];
                let row_pitch = m.width as usize * element_bytes as usize + 5;
                let depth_pitch = row_pitch * m.height as usize;
                let mut linear = vec![0x3C; depth_pitch];
                let tiled_len = layout.bytes_from(mip) as usize;
                assert!(tiled_len < layout.size as usize);
                let mut tiled = vec![0x5A; tiled_len];

                layout.tile(&mut tiled, mip, 0, &linear, row_pitch, depth_pitch).unwrap();
                layout.detile(&tiled, mip, 0, &mut linear, row_pitch, depth_pitch).unwrap();
                assert!(linear.iter().all(|&b| b == 0x3C));

                assert_eq!(
                    layout.tile(&mut tiled[..tiled_len - 1], mip, 0, &linear, row_pitch, depth_pitch),
                    Err(Error::TooSmall)
                );
                assert_eq!(
                    layout.detile(&tiled[..tiled_len - 1], mip, 0, &mut linear, row_pitch, depth_pitch),
                    Err(Error::TooSmall)
                );
            }
        }
    }

    #[test]
    fn thick_3d_mips_pack_whole_slabs_in_order() {
        let d = desc(Dimension::Tex3d, [128, 128, 64], 8, 4, 1, Swizzle::SW_64KB_S);
        let layout = Layout::new(&d).unwrap();
        assert_eq!(layout.block, [32, 32, 16]);
        assert_eq!(layout.first_tail_mip, 3);
        // Each 16-slice slab holds the whole chain: the tail block (64 KiB),
        // then one slab of mip 2 (32x32: 64 KiB), mip 1 (64x64: 256 KiB)
        // and mip 0 (128x128: 1 MiB). Four slabs.
        assert_eq!(layout.slices, 4);
        assert_eq!(layout.mips[2].offset, 64 * 1024);
        assert_eq!(layout.mips[1].offset, 128 * 1024);
        assert_eq!(layout.mips[0].offset, 384 * 1024);
        assert_eq!(layout.slice_size, 1408 * 1024);
        assert_eq!(layout.size, 4 * 1408 * 1024);
        assert_eq!(layout.offset(0, 0, 0, 16).unwrap(), (1408 + 384) * 1024);
        assert_eq!(layout.offset(1, 0, 0, 16).unwrap(), (1408 + 128) * 1024);
        for mip in layout.first_tail_mip..d.mips {
            let tail = layout.mips[mip as usize].tail.unwrap();
            assert_eq!(layout.offset(mip, 0, 0, 0).unwrap(), u64::from(tail.offset));
        }
        verify_layout(d, 0);
    }

    #[test]
    fn thick_3d_deep_tail_repeats_in_every_slab() {
        // IsInMipTail looks at width and height only, so a 16x16x64 volume
        // is all tail, and each of its four slabs holds a tail block.
        let d = desc(Dimension::Tex3d, [16, 16, 64], 7, 4, 1, Swizzle::SW_64KB_S);
        let layout = Layout::new(&d).unwrap();
        assert_eq!(layout.first_tail_mip, 0);
        assert!(layout.mips.iter().all(|m| m.tail.is_some()));
        assert_eq!(layout.slices, 4);
        assert_eq!(layout.slice_size, 0x10000);
        assert_eq!(layout.size, 0x40000);
        let first = layout.offset(0, 0, 0, 0).unwrap();
        assert!(first < 0x10000);
        for s in 1..4 {
            let slab = first + 0x10000 * u64::from(s);
            assert_eq!(layout.offset(0, 0, 0, 16 * s).unwrap(), slab);
        }
        verify_layout(d, 0);

        let no_chain = Layout::new(&Desc { mips: 1, ..d }).unwrap();
        assert_eq!(no_chain.size, 4 * 64 * 1024);
        assert_eq!(no_chain.offset(0, 0, 0, 48).unwrap(), 3 * 64 * 1024);
    }

    #[test]
    fn thick_3d_slabs_repeat_the_whole_chain_like_addrlib() {
        // larp #3845 (clouds): 64x64x32 has two 16-slice slabs. addrlib
        // (Gfx10Lib::ComputeSurfaceAddrFromCoordMacroTiled) places slab `s`
        // at `s * sliceSize * blockSlices + macroBlockOffset`, where
        // sliceSize is one depth slice of the whole chain: 16 KiB (mip 0)
        // + 4 KiB (mip 1) + 64 KiB / 16 (tail) = 0x6000.
        let d = desc(Dimension::Tex3d, [64, 64, 32], 7, 4, 1, Swizzle::SW_64KB_S);
        let layout = Layout::new(&d).unwrap();
        assert!(layout.thick);
        assert_eq!(layout.block, [32, 32, 16]);
        assert_eq!(layout.first_tail_mip, 2);
        assert_eq!(layout.slices, 2);
        assert_eq!(layout.slice_size, 0x60000);
        assert_eq!(layout.size, 0xC0000);
        // macroBlockOffset: the tail block, then one slab of each mip.
        assert_eq!(layout.mips[1].offset, 0x10000);
        assert_eq!(layout.mips[0].offset, 0x20000);
        // Slab 1 of mip 0 lies one whole chain further, not right after
        // slab 0 of mip 0 (0x60000, as larp #1436 packed it).
        assert_eq!(layout.offset(0, 0, 0, 0).unwrap(), 0x20000);
        assert_eq!(layout.offset(0, 0, 0, 16).unwrap(), 0x80000);
        assert_eq!(layout.offset(1, 0, 0, 0).unwrap(), 0x10000);
        let tail = layout.mips[2].tail.unwrap();
        assert_eq!(layout.offset(2, 0, 0, 0).unwrap(), u64::from(tail.offset));
        verify_layout(d, 0);
    }

    #[test]
    fn thick_3d_partial_last_slab_takes_a_whole_slab() {
        // Depth 17 rounds up to two 16-slice slabs, like 32.
        let d = desc(Dimension::Tex3d, [64, 64, 17], 7, 4, 1, Swizzle::SW_64KB_S);
        let layout = Layout::new(&d).unwrap();
        assert_eq!(layout.first_tail_mip, 2);
        assert_eq!(layout.slices, 2);
        assert_eq!(layout.slice_size, 0x60000);
        assert_eq!(layout.size, 0xC0000);
        assert_eq!(layout.mips[0].depth, 17);
        assert_eq!(layout.offset(0, 0, 0, 16).unwrap(), 0x80000);
        assert_eq!(layout.offset(0, 0, 0, 17), Err(Error::Invalid));
        // One mip: a slab is 16 slices of 64x64 elements.
        let layout = Layout::new(&Desc { mips: 1, ..d }).unwrap();
        assert_eq!((layout.slices, layout.slice_size, layout.size), (2, 0x40000, 0x80000));
        assert_eq!(layout.offset(0, 0, 0, 16).unwrap(), 0x40000);
    }

    #[test]
    fn thick_3d_shallower_than_a_block_takes_one_slab() {
        // Depth 8 rounds up to one 16-slice slab.
        let d = desc(Dimension::Tex3d, [64, 64, 8], 7, 4, 1, Swizzle::SW_64KB_S);
        let layout = Layout::new(&d).unwrap();
        assert_eq!(layout.first_tail_mip, 2);
        assert_eq!((layout.slices, layout.slice_size, layout.size), (1, 0x60000, 0x60000));
        assert_eq!(layout.mips[0].offset, 0x20000);
        let last = layout.offset(0, 0, 0, 7).unwrap();
        assert!((0x20000..0x30000).contains(&last) && last != 0x20000);
        assert_eq!(layout.offset(0, 0, 0, 8), Err(Error::Invalid));
        let layout = Layout::new(&Desc { mips: 1, ..d }).unwrap();
        assert_eq!((layout.slices, layout.slice_size, layout.size), (1, 0x40000, 0x40000));
    }

    #[test]
    fn detile_and_tile_match_offset_for_3d_thick_and_1d() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                verify_layout(desc(Dimension::Tex3d, [35, 19, 19], 4, bpe, 1, swizzle), 0);
            }
        }
        for swizzle in [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_4KB_S,
            Swizzle::SW_64KB_S,
        ] {
            for &bpe in &[1u32, 4, 16] {
                verify_layout(desc(Dimension::Tex1d, [137, 1, 3], 3, bpe, 1, swizzle), 0);
            }
        }
    }

    #[test]
    fn bc5_cloud_slabs_keep_mip_zero_separate_from_the_smaller_levels() {
        let d = desc(Dimension::Tex3d, [128, 128, 128], 8, 16, 4, Swizzle::SW_4KB_S);
        let layout = Layout::new(&d).unwrap();
        // A slab contains eight planes of 32x32 BC5 blocks at mip 0.
        // The tail and levels 2 and 1 precede them (1 + 2 + 8 pages).
        let mut source = vec![0xcd; 16 * 0x2b000];
        for (index, slab) in source.chunks_exact_mut(0x2b000).enumerate() {
            slab[0xb000..].fill(index as u8);
        }
        assert_eq!(layout.size, source.len() as u64);
        let mut pixels = vec![0; 128 * 32 * 32 * 16];
        layout.detile(&source, 0, 0, &mut pixels, 512, 16384).unwrap();
        for (index, slab) in pixels.chunks_exact(0x20000).enumerate() {
            assert!(slab.iter().all(|&byte| byte == index as u8));
        }
        let mut target = vec![0xcd; source.len()];
        layout.tile(&mut target, 0, 0, &pixels, 512, 16384).unwrap();
        assert_eq!(source, target);
    }

    #[test]
    fn thick_volume_upload_skips_the_second_slabs_tail_and_lower_mips() {
        let d = desc(Dimension::Tex3d, [64, 64, 32], 7, 4, 1, Swizzle::SW_64KB_S);
        let layout = Layout::new(&d).unwrap();
        // Mark the two independently specified mip-0 regions. The other
        // levels must neither leak into the upload nor be touched on write.
        let mut source = vec![0xcd; 0xc0000];
        source[0x20000..0x60000].fill(0x11);
        source[0x80000..0xc0000].fill(0x22);
        let mut pixels = vec![0; 0x80000];
        layout.detile(&source, 0, 0, &mut pixels, 256, 16384).unwrap();
        assert!(pixels[..0x40000].iter().all(|&x| x == 0x11));
        assert!(pixels[0x40000..].iter().all(|&x| x == 0x22));
        let mut target = vec![0xcd; 0xc0000];
        layout.tile(&mut target, 0, 0, &pixels, 256, 16384).unwrap();
        assert_eq!(source, target);
    }

    #[test]
    fn detile_and_tile_handle_unaligned_slices_and_tight_pitches() {
        let layout = Layout::new(&desc(
            Dimension::Tex2d,
            [133, 71, 1],
            1,
            4,
            1,
            Swizzle::SW_64KB_S,
        ))
        .unwrap();
        let m = &layout.mips[0];
        let row_pitch = m.width as usize * 4 + 3;
        let depth_pitch = row_pitch * m.height as usize;
        let mut tiled_buf = vec![0u8; layout.size as usize + 3];
        fill_pattern(&mut tiled_buf, 0xABCD_EF01);
        let tiled = &tiled_buf[1..1 + layout.size as usize];
        let mut linear_buf = vec![0xEEu8; depth_pitch + 3];
        let linear = &mut linear_buf[1..1 + depth_pitch];
        let mut retiled_buf = vec![0x33u8; layout.size as usize + 3];
        let retiled = &mut retiled_buf[1..1 + layout.size as usize];

        layout
            .detile(tiled, 0, 0, linear, row_pitch, depth_pitch)
            .unwrap();
        layout
            .tile(retiled, 0, 0, linear, row_pitch, depth_pitch)
            .unwrap();
        for y in 0..m.height {
            for x in 0..m.width {
                let off = layout.offset(0, x, y, 0).unwrap() as usize;
                let lin = y as usize * row_pitch + x as usize * 4;
                assert_eq!(&linear[lin..lin + 4], &tiled[off..off + 4]);
                assert_eq!(&retiled[off..off + 4], &tiled[off..off + 4]);
            }
        }
    }

    #[test]
    fn swizzle_tables_select_coalesced_strips_for_all_thin_patterns() {
        for block_idx in 0..3 {
            for elem_log2 in 0..5 {
                assert_eq!(
                    SWIZZLE_TABLES[0][elem_log2][block_idx].strip,
                    StripKind::Rows4x16
                );
            }
            assert_eq!(SWIZZLE_TABLES[1][0][block_idx].strip, StripKind::SingleRow);
            assert_eq!(SWIZZLE_TABLES[1][1][block_idx].strip, StripKind::Rows4x16);
            assert_eq!(SWIZZLE_TABLES[1][2][block_idx].strip, StripKind::Rows4x16);
            assert_eq!(SWIZZLE_TABLES[1][3][block_idx].strip, StripKind::Rows2x16);
            assert_eq!(SWIZZLE_TABLES[1][4][block_idx].strip, StripKind::Rows2x32);
        }
    }

    #[test]
    fn formats_give_their_element_and_whether_stencil_is_a_plane() {
        let of = |bytes, block, stencil| {
            Some(Format {
                bytes,
                block,
                stencil,
            })
        };
        // R32G32B32A32_FLOAT, R8G8B8A8_UNORM, R8_UNORM, B5G6R5_UNORM.
        assert_eq!(format(2), of(16, 1, false));
        assert_eq!(format(28), of(4, 1, false));
        assert_eq!(format(61), of(1, 1, false));
        assert_eq!(format(85), of(2, 1, false));
        // D32_FLOAT_S8X24_UINT, D24_UNORM_S8_UINT; D32_FLOAT and D16_UNORM
        // have no stencil.
        assert_eq!(format(20), of(4, 1, true));
        assert_eq!(format(45), of(4, 1, true));
        assert_eq!(format(40), of(4, 1, false));
        assert_eq!(format(55), of(2, 1, false));
        // BC1, BC4 in 8-byte blocks; BC3, BC5, BC7 in 16-byte ones.
        assert_eq!(format(71), of(8, 4, false));
        assert_eq!(format(80), of(8, 4, false));
        assert_eq!(format(77), of(16, 4, false));
        assert_eq!(format(83), of(16, 4, false));
        assert_eq!(format(98), of(16, 4, false));
        // UNKNOWN, R32G32B32_FLOAT, R1_UNORM, R8G8_B8G8_UNORM, NV12.
        for dxgi in [0, 6, 66, 68, 103] {
            assert_eq!(format(dxgi), None);
        }
    }

    fn texture(dimension: Dimension, size: [u32; 3], mips: u32, format: u32) -> TextureDesc {
        TextureDesc {
            dimension,
            width: size[0],
            height: size[1],
            depth_or_array: size[2],
            mips,
            format,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        }
    }

    #[test]
    fn a_stencil_plane_follows_the_depth_plane_at_its_own_alignment() {
        // D24_UNORM_S8_UINT: 4-byte depth in 128x128 blocks, 1-byte stencil
        // in 256x256 ones.
        let d = texture(Dimension::Tex2d, [200, 64, 1], 1, 45);

        let tiled = Texture::new(&d).unwrap();
        let linear = Texture::new(&TextureDesc {
            swizzle: Swizzle::LINEAR,
            ..d
        })
        .unwrap();

        let planes = |t: &Texture| -> Vec<(u64, bool, u32, u64)> {
            t.planes
                .iter()
                .map(|p| {
                    (
                        p.offset,
                        p.stencil,
                        p.layout.desc.element_bytes,
                        p.layout.size,
                    )
                })
                .collect()
        };
        assert_eq!(
            planes(&tiled),
            [(0, false, 4, 2 << 16), (2 << 16, true, 1, 1 << 16)]
        );
        assert_eq!((tiled.size, tiled.alignment), (3 << 16, 1 << 16));
        // Rows of 256 bytes or a multiple: 200 texels take 1024 and 256.
        assert_eq!(
            planes(&linear),
            [(0, false, 4, 64 * 1024), (64 * 1024, true, 1, 64 * 256)]
        );
        assert_eq!((linear.size, linear.alignment), (64 * 1280, 256));
        // D32_FLOAT is one plane.
        let depth_only = Texture::new(&TextureDesc { format: 40, ..d }).unwrap();
        assert_eq!(planes(&depth_only), [(0, false, 4, 2 << 16)]);
    }

    #[test]
    fn no_mip_count_means_the_full_chain_of_the_largest_side() {
        let mips = |d: TextureDesc| Texture::new(&d).map(|t| t.planes[0].layout.desc.mips);

        assert_eq!(mips(texture(Dimension::Tex2d, [64, 5, 1], 0, 28)), Ok(7));
        assert_eq!(mips(texture(Dimension::Tex2d, [1, 1, 1], 0, 28)), Ok(1));
        assert_eq!(mips(texture(Dimension::Tex2d, [100, 300, 1], 0, 28)), Ok(9));
        // An array's size is no side; a 3D texture's depth is.
        assert_eq!(mips(texture(Dimension::Tex2d, [4, 4, 64], 0, 28)), Ok(3));
        assert_eq!(mips(texture(Dimension::Tex3d, [4, 4, 64], 0, 28)), Ok(7));
        assert_eq!(mips(texture(Dimension::Tex2d, [64, 64, 1], 3, 28)), Ok(3));
        // A format without a layout, and no size.
        assert_eq!(
            mips(texture(Dimension::Tex2d, [64, 64, 1], 1, 6)),
            Err(Error::Invalid)
        );
        assert_eq!(
            mips(texture(Dimension::Tex2d, [0, 64, 1], 0, 28)),
            Err(Error::Invalid)
        );
    }

    #[test]
    fn descriptions_that_make_no_texture_are_refused() {
        let good = desc(Dimension::Tex2d, [64, 64, 1], 1, 4, 1, Swizzle::SW_64KB_S);
        assert!(Layout::new(&good).is_ok());
        let bad = [
            Desc { width: 0, ..good },
            Desc {
                height: MAX_EXTENT + 1,
                ..good
            },
            Desc { depth: 0, ..good },
            Desc { mips: 0, ..good },
            Desc {
                mips: MAX_MIPS + 1,
                ..good
            },
            Desc {
                element_bytes: 3,
                ..good
            },
            Desc {
                element_bytes: 32,
                ..good
            },
            Desc { block: 2, ..good },
            Desc { samples: 3, ..good },
            Desc {
                samples: 16,
                ..good
            },
            // Multisampling is for 2D textures without mips.
            Desc {
                samples: 4,
                mips: 2,
                ..good
            },
            Desc {
                samples: 4,
                dimension: Dimension::Tex3d,
                ..good
            },
            Desc {
                dimension: Dimension::Tex1d,
                ..good
            },
            // No such mode, and one a 3D texture cannot use.
            Desc {
                swizzle: Swizzle(3),
                ..good
            },
            Desc {
                dimension: Dimension::Tex3d,
                swizzle: Swizzle::SW_256B_S,
                ..good
            },
        ];
        for d in bad {
            assert_eq!(Layout::new(&d), Err(Error::Invalid), "{d:?}");
        }
    }

    #[test]
    fn positions_outside_a_mip_and_xor_modes_have_no_offset() {
        let d = desc(Dimension::Tex2d, [64, 32, 2], 3, 4, 1, Swizzle::SW_64KB_S);
        let layout = Layout::new(&d).unwrap();

        assert!(layout.offset(2, 15, 7, 1).is_ok());
        assert_eq!(layout.offset(2, 16, 7, 1), Err(Error::Invalid));
        assert_eq!(layout.offset(2, 15, 8, 1), Err(Error::Invalid));
        assert_eq!(layout.offset(2, 15, 7, 2), Err(Error::Invalid));
        assert_eq!(layout.offset(3, 0, 0, 0), Err(Error::Invalid));
        assert_eq!(
            (layout.subresource_depth(2), layout.subresource_depth(3)),
            (1, 0)
        );

        let xor = Layout::new(&Desc {
            swizzle: Swizzle::SW_64KB_S_X,
            ..d
        })
        .unwrap();
        assert!(!xor.addressable());
        assert_eq!(xor.size, layout.size);
        assert_eq!(xor.offset(0, 0, 0, 0), Err(Error::Unsupported));
        assert_eq!(xor.offset(0, 64, 0, 0), Err(Error::Invalid));
        let mut linear = [0; 64 * 32 * 4];
        let tiled = vec![0; xor.size as usize];
        assert_eq!(
            xor.detile(&tiled, 0, 0, &mut linear, 256, 0),
            Err(Error::Unsupported)
        );
    }

    #[test]
    fn copies_refuse_buffers_and_pitches_too_small_for_the_mip() {
        let d = desc(Dimension::Tex2d, [64, 32, 2], 1, 4, 1, Swizzle::SW_4KB_S);
        let layout = Layout::new(&d).unwrap();
        let mut tiled = vec![0; layout.size as usize];
        let mut linear = vec![0; 256 * 32];

        assert_eq!(layout.detile(&tiled, 0, 1, &mut linear, 256, 0), Ok(()));
        assert_eq!(layout.tile(&mut tiled, 0, 1, &linear, 256, 0), Ok(()));
        // No such mip or slice.
        assert_eq!(
            layout.detile(&tiled, 1, 0, &mut linear, 256, 0),
            Err(Error::Invalid)
        );
        assert_eq!(
            layout.detile(&tiled, 0, 2, &mut linear, 256, 0),
            Err(Error::Invalid)
        );
        // Rows closer than their bytes, and rows that leave the buffer: the
        // last one needs only its own bytes.
        let too_small = Err(Error::TooSmall);
        assert_eq!(layout.detile(&tiled, 0, 0, &mut linear, 255, 0), too_small);
        assert_eq!(layout.detile(&tiled, 0, 0, &mut linear, 257, 0), too_small);
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, usize::MAX, 0),
            too_small
        );
        let last = 31 * 256 + 255;
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear[..last], 256, 0),
            too_small
        );
        assert_eq!(
            layout.tile(&mut tiled, 0, 0, &linear[..last], 256, 0),
            too_small
        );
        // Tiled memory short of the texture.
        let short = layout.size as usize - 1;
        assert_eq!(
            layout.detile(&tiled[..short], 0, 0, &mut linear, 256, 0),
            too_small
        );
        assert_eq!(
            layout.tile(&mut tiled[..short], 0, 0, &linear, 256, 0),
            too_small
        );
    }

    #[test]
    #[ignore = "benchmark"]
    fn texture_detile_tile_throughput() {
        use std::hint::black_box;
        use std::time::Instant;

        let cases: &[(&str, Desc, usize)] = &[
            (
                "4K BC7 SW_64KB_S (16B)",
                desc(Dimension::Tex2d, [4096, 4096, 1], 1, 16, 4, Swizzle::SW_64KB_S),
                32,
            ),
            (
                "4K BC1 SW_64KB_S (8B)",
                desc(Dimension::Tex2d, [4096, 4096, 1], 1, 8, 4, Swizzle::SW_64KB_S),
                64,
            ),
            (
                "2K RGBA8 SW_64KB_S (4B)",
                desc(Dimension::Tex2d, [2048, 2048, 1], 1, 4, 1, Swizzle::SW_64KB_S),
                32,
            ),
            (
                "2K R16 SW_64KB_S (2B)",
                desc(Dimension::Tex2d, [2048, 2048, 1], 1, 2, 1, Swizzle::SW_64KB_S),
                64,
            ),
            (
                "2K R8 SW_64KB_S (1B)",
                desc(Dimension::Tex2d, [2048, 2048, 1], 1, 1, 1, Swizzle::SW_64KB_S),
                64,
            ),
            (
                "4K BC7 SW_64KB_D (16B)",
                desc(Dimension::Tex2d, [4096, 4096, 1], 1, 16, 4, Swizzle::SW_64KB_D),
                32,
            ),
            (
                "2K RGBA8 SW_64KB_D (4B)",
                desc(Dimension::Tex2d, [2048, 2048, 1], 1, 4, 1, Swizzle::SW_64KB_D),
                32,
            ),
            (
                "1K BC7 SW_4KB_S (16B)",
                desc(Dimension::Tex2d, [1024, 1024, 1], 1, 16, 4, Swizzle::SW_4KB_S),
                256,
            ),
        ];

        for &(label, d, iters) in cases {
            let layout = Layout::new(&d).unwrap();
            let m = &layout.mips[0];
            let row_pitch = (m.width as usize * d.element_bytes as usize).next_multiple_of(256);
            let depth_pitch = row_pitch * m.height as usize;
            let bytes = m.width as usize * m.height as usize * d.element_bytes as usize;
            let mut tiled = vec![0u8; layout.size as usize];
            fill_pattern(&mut tiled, 0xCAFE_BABE);
            let mut linear = vec![0u8; depth_pitch];

            layout
                .detile(&tiled, 0, 0, &mut linear, row_pitch, depth_pitch)
                .unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                layout
                    .detile(
                        black_box(&tiled),
                        0,
                        0,
                        black_box(&mut linear),
                        row_pitch,
                        depth_pitch,
                    )
                    .unwrap();
            }
            let dt_detile = t0.elapsed();

            layout
                .tile(&mut tiled, 0, 0, &linear, row_pitch, depth_pitch)
                .unwrap();
            let t1 = Instant::now();
            for _ in 0..iters {
                layout
                    .tile(
                        black_box(&mut tiled),
                        0,
                        0,
                        black_box(&linear),
                        row_pitch,
                        depth_pitch,
                    )
                    .unwrap();
            }
            let dt_tile = t1.elapsed();

            let total_gb = (bytes * iters) as f64 / 1e9;
            eprintln!(
                "{label:<25} detile: {:6.2} GB/s ({:6.2} ms/tex) | tile: {:6.2} GB/s ({:6.2} ms/tex)",
                total_gb / dt_detile.as_secs_f64(),
                dt_detile.as_secs_f64() * 1e3 / iters as f64,
                total_gb / dt_tile.as_secs_f64(),
                dt_tile.as_secs_f64() * 1e3 / iters as f64,
            );
        }

        let d = desc(
            Dimension::Tex2d,
            [4096, 4096, 1],
            13,
            16,
            4,
            Swizzle::SW_64KB_S,
        );
        let t2 = Instant::now();
        for _ in 0..100_000 {
            black_box(Layout::new(black_box(&d)).unwrap());
        }
        eprintln!(
            "Layout::new (4K BC7 13m):  {:6.1} ns/call",
            t2.elapsed().as_secs_f64() * 1e9 / 100_000.0
        );
    }
}
