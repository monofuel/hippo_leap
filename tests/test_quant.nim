import
  std/[math],
  hippo_leap/quant

proc testHalfToFloat() =
  ## Verify known half-precision to float32 conversions.
  doAssert halfToFloat(0x0000'u16) == 0.0'f32
  doAssert halfToFloat(0x3C00'u16) == 1.0'f32
  doAssert halfToFloat(0xBC00'u16) == -1.0'f32
  doAssert halfToFloat(0x4000'u16) == 2.0'f32
  doAssert halfToFloat(0x3800'u16) == 0.5'f32
  doAssert classify(halfToFloat(0x7C00'u16)) == fcInf
  doAssert classify(halfToFloat(0xFC00'u16)) == fcNegInf
  doAssert classify(halfToFloat(0x7C01'u16)) == fcNan
  echo "[OK] halfToFloat known values"

proc testRowSizeCalculations() =
  ## Verify row size calculations for various quant formats.
  doAssert rowSizeQ2K(256) == BlockQ2KSize
  doAssert rowSizeQ2K(512) == 2 * BlockQ2KSize
  doAssert rowSizeQ3K(256) == BlockQ3KSize
  doAssert rowSizeQ3K(512) == 2 * BlockQ3KSize
  doAssert rowSizeQ4K(256) == BlockQ4KSize
  doAssert rowSizeQ4K(512) == 2 * BlockQ4KSize
  doAssert rowSizeQ6K(256) == BlockQ6KSize
  doAssert rowSizeQ6K(512) == 2 * BlockQ6KSize
  doAssert rowSizeQ8_0(32) == BlockQ8_0Size
  doAssert rowSizeQ8_0(64) == 2 * BlockQ8_0Size
  echo "[OK] Row size calculations"

proc testRowSizeInvalidAlignment() =
  ## Verify row size raises on non-256-aligned lengths.
  var caught = false
  try:
    discard rowSizeQ2K(100)
  except ValueError:
    caught = true
  doAssert caught, "expected ValueError for non-256-aligned Q2K row"

  caught = false
  try:
    discard rowSizeQ3K(100)
  except ValueError:
    caught = true
  doAssert caught, "expected ValueError for non-256-aligned Q3K row"

  caught = false
  try:
    discard rowSizeQ4K(100)
  except ValueError:
    caught = true
  doAssert caught, "expected ValueError for non-256-aligned Q4K row"

  caught = false
  try:
    discard rowSizeQ6K(100)
  except ValueError:
    caught = true
  doAssert caught, "expected ValueError for non-256-aligned Q6K row"

  caught = false
  try:
    discard rowSizeQ8_0(100)
  except ValueError:
    caught = true
  doAssert caught, "expected ValueError for non-32-aligned Q8_0 row"
  echo "[OK] Row size invalid alignment raises"

proc testBlockSizeConstants() =
  ## Verify block size constants match expected values.
  doAssert QK_K == 256
  doAssert QK8_0 == 32
  doAssert BlockQ2KSize == 84
  doAssert BlockQ3KSize == 110
  doAssert BlockQ4KSize == 144
  doAssert BlockQ6KSize == 210
  doAssert BlockQ8_0Size == 34
  doAssert BlockIQ4NLSize == 18
  doAssert BlockIQ4XSSize == 136
  doAssert rowSizeIQ4XS(256) == 136
  doAssert rowSizeIQ4XS(512) == 272
  var iqBlk: array[136, byte]
  let dHalf = floatToHalf(0.25'f32)
  iqBlk[0] = byte(dHalf and 0xFF'u16); iqBlk[1] = byte(dHalf shr 8)
  # Sub-block 0: ls = 35 (lo=3, hi=2 -> 0x23 = 35 -> dl = 0.25 * 3 = 0.75)
  # Sub-block 1: ls = 28 (lo=12, hi=1 -> 0x1C = 28 -> dl = 0.25 * -4 = -1.0)
  let scH: uint16 = 2'u16 or (1'u16 shl 2)
  iqBlk[2] = byte(scH and 0xFF'u16); iqBlk[3] = byte(scH shr 8)
  iqBlk[4] = byte(3'u8 or (12'u8 shl 4))
  iqBlk[8] = byte(0'u8 or (15'u8 shl 4))     # ib=0, j=0: lo=0 (-127), hi=15 (+113)
  iqBlk[24] = byte(8'u8 or (7'u8 shl 4))     # ib=1, j=0: lo=8 (+1), hi=7 (-10)
  var iqOut: array[256, float32]
  dequantRowIQ4XS(cast[ptr UncheckedArray[byte]](addr iqBlk[0]),
                  cast[ptr UncheckedArray[float32]](addr iqOut[0]), 256)
  doAssert abs(iqOut[0] - (0.75'f32 * -127.0'f32)) < 1e-5'f32
  doAssert abs(iqOut[16] - (0.75'f32 * 113.0'f32)) < 1e-5'f32
  doAssert abs(iqOut[32] - (-1.0'f32 * 1.0'f32)) < 1e-5'f32
  doAssert abs(iqOut[48] - (-1.0'f32 * -10.0'f32)) < 1e-5'f32
  echo "[OK] Block size constants"

proc testBf16Conversions() =
  ## Verify bfloat16 <-> float32 conversions and row size.
  doAssert bf16ToFloat(0x0000'u16) == 0.0'f32
  doAssert bf16ToFloat(0x3F80'u16) == 1.0'f32
  doAssert bf16ToFloat(0xBF80'u16) == -1.0'f32
  doAssert bf16ToFloat(0x4000'u16) == 2.0'f32
  doAssert bf16ToFloat(0x3F00'u16) == 0.5'f32
  doAssert floatToBf16(1.0'f32) == 0x3F80'u16
  doAssert floatToBf16(-1.0'f32) == 0xBF80'u16
  doAssert rowSizeBF16(128) == 256
  var raw: array[4, uint16] = [0x3F80'u16, 0xBF80'u16, 0x4000'u16, 0x3F00'u16]
  var dst: array[4, float32]
  dequantRowBF16(cast[ptr UncheckedArray[byte]](addr raw[0]),
                 cast[ptr UncheckedArray[float32]](addr dst[0]), 4)
  doAssert dst == [1.0'f32, -1.0'f32, 2.0'f32, 0.5'f32]

when isMainModule:
  testHalfToFloat()
  testBf16Conversions()
  testRowSizeCalculations()
  testRowSizeInvalidAlignment()
  testBlockSizeConstants()
