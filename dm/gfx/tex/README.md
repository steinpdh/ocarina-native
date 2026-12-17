# dm/gfx/tex — texture format mapping and block-linear deswizzling

The part of the graphics layer that deals with texture data, called by the Vulkan replay (`dm/android/gfx_vk.c`). It does two things:

1. maps NVN texture format numbers to a pixel format and component remapping. The table gives Metal pixel format numbers, from nxnative's Metal replay; the Vulkan replay maps those to `VkFormat`s (`gfx_vk.c`, the table after `MTLPixelFormat → VkFormat`);
2. unpacks the Switch's "block-linear" layout into an ordinary row-by-row layout.

Block linear is how NVIDIA's Tegra GPUs store textures: the data is not one row after another, but interleaved in small blocks of 64 bytes × 8 rows (GOBs), and several GOBs are then stacked into larger blocks according to a "block height" and a "block depth". The game's packaged texture files are in exactly this layout, and it must be undone before upload.

## Files

| File | Contents |
|---|---|
| `nvn_fmt_mtl.h`, `nvn_fmt_mtl.c` | `nvn_fmt_to_mtl()`: NVN format (0x01–0x9C) → Metal pixel format number + component remapping. Returns 1 for an exact match, 2 for a substitute (precision, bit order or interpretation differs and a conversion is needed), 0 when Metal has no corresponding format. How each format is handled is written in the comments inside the table. Pure C, no dependency on Metal headers |
| `nvn_deswizzle.h`, `nvn_deswizzle.c` | `nvn_deswizzle()`: deswizzles one level and one layer from block linear to linear; `nvn_swizzle()`: the reverse, used for round trips in unit tests; `nvn_bl_offset()`: the block-linear address of a single point. Pure C |
| `tests/` | Unit tests |

The offsets of each level and layer within the storage, and the block height and block depth actually used by each level, are all taken from `../nvn/nvn_tex.c` (`nvn_tex_layout`, `nvn_tex_level_offset`, `nvn_tex_level_tiles`); this directory only does addressing and moving within a level. Packaged parameters override the automatic block dimensions: Packaged texture block dimensions and linear storage rows.

## BC textures

The phone's GPU takes BC textures as they are where its driver offers BC compression (`textureCompressionBC`); elsewhere the replay keeps them decoded,
on the CPU with `dm/third_party/bcdec` at upload, and on the GPU (`gfx_vk_bcdec.inc`) for BC4 and BC5 blocks a game's own encoder draws. Nothing here takes part
([dm/android/README.md](../../android/README.md#what-the-gpu-backend-needs-from-this-device)). The Metal replay refused a GPU without BC textures
(GPUs without BC textures).

## Tests

```sh
make -C dm/gfx/tex/tests run       # run t_fmt_mtl (on the Mac: it needs Metal) and t_tex
```

- **`t_fmt_mtl`**: takes the mapping for every NVN format in 0x01–0x9C and, for every one whose mapping is not 0, creates a texture on the Mac's Metal device; all of them must be created. It also checks that every NVN format with sRGB in its name lands on a Metal sRGB format. No game files needed. The Vulkan side of the mapping is checked by `dm/tools/tests/test_rb16.py` (the 16-bit RGB-order formats).
- **`t_tex`**: the deswizzling tests, in several groups:

  | Group | Criterion |
  |---|---|
  | A round trip | Writes random data into each level and layer and reads it back out; must be byte-for-byte equal. Covers 2D, 2D array and 3D, several bytes-per-block values and non-power-of-two sizes |
  | B address formula | The result of `nvn_bl_offset()` equals the address computed by hand from the public layout rules |
  | D differential copies | Both copy directions match a byte-address oracle for 1,029 deterministic layouts, including padded pitches, byte tails, sparse mip tails, packaged block dimensions, arrays and cubes; untouched storage and row padding are compared too |
  | E hand-made 3D | Places markers at hand-computed addresses, checks where they land after deswizzling, and checks block height, block depth and storage size |

  The A round trip can only prove "one-to-one and within bounds"; it cannot prove that the layout formula is right. What backs it up is the hand-computed addresses of groups B and E, and the games that render right.

## Limitations

- `nvn_deswizzle()` does not support multisampled textures, textures with the LINEAR flag (which are linear to begin with) or the BUFFER target; it returns -1 when it encounters them.
- Cubes and cube arrays are handled as layered textures.
- The component bit order of the 16-bit packed formats (565 / 5551 / 4444) is mapped according to the format names and has not been checked with real data; they are marked as "substitute" in the format table.
