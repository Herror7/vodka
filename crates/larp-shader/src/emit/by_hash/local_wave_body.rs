// The entries of `by_hash::LOCAL_WAVE_BODY`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // CS_GenerateShadowMasks_HairOnly / CS_GenerateShadowMasks / CS_GenerateShadowMasks_Raytraced
    // (8 x 8 threads, one 64-lane console wave per tile; `Rule::WaveWide` in `whole.rs`).
    //
    // Only the epilogue past the shadow-sampling body (starting at the reconvergence join
    // 0x7048 / 0x7018 / 0x6fb8: the `s_bcnt1` gate at 0x7074, the 64-lane bounding-box
    // reductions at 0x7128-0x7364, the 64-worker list loop at 0x7368-0x75e0, and the
    // first-lane atomics/LDS at 0x7720-0x7ad8) needs full 64-lane cross-wave exchange.
    //
    // Inside the shadow-sampling body (`[from, to)`):
    // - `v_writelane_b32 v73, s2/s3, 0/1` (0x1138-0x1140 / 0x1108-0x1110) spills two
    //   wave-uniform scalars read back only at `v_readlane_b32 s16/s17, v73, 0/1`
    //   (0x6bc8-0x6bd0 / 0x6b98-0x6ba0); mirroring the write to host lane 0/1 (`me & 31`)
    //   lets each host wave read its own lanes with zero exchange.
    // - `v_readfirstlane_b32 s95, v24` (0x1228) reads a wave-uniform 3D tile light-mask load.
    // - `v_readlane_b32` + `s_bcnt1_i32_b64` at 0x2ef4-0x2f10 and 0x5478-0x5498 (and the
    //   other `s_bcnt1` / mask-SCC branches in the body) are per-wave uniformity early-outs
    //   that skip multi-tap PCF when every active pixel in the wave got the same 1-tap shadow
    //   result; checking per 32-lane host wave (4 x 8 half-tile) computes the exact same
    //   per-pixel shadows.
    //
    // Exchanging these body masks across both host waves forced `widen` to software-predicate
    // the giant outer shadow loops (52 loop-carried PHIs, ~1,249 total PHIs, 194 barriers),
    // causing severe NVIDIA ptxas register spilling (~65.9 ms on RTX 3080 Ti in close-up hair
    // scenes). Keeping `[from, to)` wave-local drops the shader to ~1.1 ms (~58x faster) with
    // zero body barriers while preserving exact 64-lane `WaveWide` execution for the epilogue.
    // Both bounds sit on exact basic-block start offsets: `[from, to)` starts at the block
    // entering the light loop (`0x10b0` after `0x10ac: s_cbranch_scc1`, `0x1080` after `0x107c`,
    // `0x1250` after `0x124c: s_cbranch_scc0`) and ends at the epilogue reconvergence block
    // (`0x7048` / `0x7018` / `0x6fb8`). Every cross-lane op checks its block's start offset so
    // all instructions and ballots in a basic block are classified identically.
    (0x0a5ecfee6b79e13b, 0x10b0, 0x7048), // CS_GenerateShadowMasks_HairOnly
    (0xbc76_c37f_9fa3_672b, 0x1080, 0x7018), // CS_GenerateShadowMasks
    (0x12b0_005a_30bc_18a9, 0x1250, 0x6fb8), // CS_GenerateShadowMasks_Raytraced
]
