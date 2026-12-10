## Dequantization helpers for GGUF tensors.

import std/[math]
when cpuEndian != littleEndian:
  import std/endians

const
  QK_K* = 256
  QK8_0* = 32
  QK5_0* = 32
  QK5_1* = 32
  QK4_NL* = 32
  BlockQ2KSize* = 2 + 2 + (QK_K div 16) + (QK_K div 4)
  BlockQ3KSize* = 2 + (QK_K div 4) + (QK_K div 8) + 12
  BlockQ4KSize* = 2 + 2 + 12 + (QK_K div 2)   # d + dmin + scales + 4-bit quants
  BlockQ5_0Size* = 2 + 4 + (QK5_0 div 2)       # fp16 scale + 32 high bits + 4-bit quants
  BlockQ5_1Size* = 2 + 2 + 4 + (QK5_1 div 2)   # fp16 d + fp16 m + 32 high bits + 4-bit quants
  BlockQ5KSize* = 2 + 2 + 12 + (QK_K div 2) + (QK_K div 8)  # d + dmin + scales + 4-bit quants + high bits
  BlockQ6KSize* = 2 + (QK_K div 16) + 3 * (QK_K div 4)
  BlockQ8_0Size* = 2 + QK8_0                    # fp16 scale + int8 quants
  BlockIQ4NLSize* = 2 + (QK4_NL div 2)          # fp16 d + 4-bit quants
  BlockIQ4XSSize* = 2 + 2 + (QK_K div 64) + (QK_K div 2)  # fp16 d + scales_h + scales_l + 4-bit quants

  kvaluesIQ4NL*: array[16, int8] = [
    -127'i8, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
  ]

proc rowSizeQ2K*(rowLen: int): int =
  ## Compute byte size of a Q2_K quantized row.
  if (rowLen mod QK_K) != 0:
    raise newException(ValueError, "q2_K row size must be multiple of 256")
  (rowLen div QK_K) * BlockQ2KSize

proc rowSizeQ3K*(rowLen: int): int =
  ## Compute byte size of a Q3_K quantized row.
  if (rowLen mod QK_K) != 0:
    raise newException(ValueError, "q3_K row size must be multiple of 256")
  (rowLen div QK_K) * BlockQ3KSize

proc rowSizeQ4K*(rowLen: int): int =
  if (rowLen mod QK_K) != 0:
    raise newException(ValueError, "q4_K row size must be multiple of 256")
  (rowLen div QK_K) * BlockQ4KSize

proc rowSizeQ6K*(rowLen: int): int =
  ## Compute byte size of a Q6_K quantized row.
  if (rowLen mod QK_K) != 0:
    raise newException(ValueError, "q6_K row size must be multiple of 256")
  (rowLen div QK_K) * BlockQ6KSize

proc rowSizeQ5_0*(rowLen: int): int =
  if (rowLen mod QK5_0) != 0:
    raise newException(ValueError, "q5_0 row size must be multiple of 32")
  (rowLen div QK5_0) * BlockQ5_0Size

proc rowSizeQ8_0*(rowLen: int): int =
  if (rowLen mod QK8_0) != 0:
    raise newException(ValueError, "q8_0 row size must be multiple of 32")
  (rowLen div QK8_0) * BlockQ8_0Size

proc rowSizeQ5_1*(rowLen: int): int =
  if (rowLen mod QK5_1) != 0:
    raise newException(ValueError, "q5_1 row size must be multiple of 32")
  (rowLen div QK5_1) * BlockQ5_1Size

proc rowSizeQ5K*(rowLen: int): int =
  if (rowLen mod QK_K) != 0:
    raise newException(ValueError, "q5_K row size must be multiple of 256")
  (rowLen div QK_K) * BlockQ5KSize

proc rowSizeIQ4NL*(rowLen: int): int =
  if (rowLen mod QK4_NL) != 0:
    raise newException(ValueError, "iq4_nl row size must be multiple of 32")
  (rowLen div QK4_NL) * BlockIQ4NLSize

proc rowSizeIQ4XS*(rowLen: int): int =
  ## Compute byte size of an IQ4_XS quantized row (136 bytes per 256 elements).
  if (rowLen mod QK_K) != 0:
    raise newException(ValueError, "iq4_xs row size must be multiple of 256")
  (rowLen div QK_K) * BlockIQ4XSSize

proc rowSizeF16*(rowLen: int): int =
  ## Compute byte size of an F16 row.
  rowLen * 2

proc rowSizeBF16*(rowLen: int): int =
  ## Compute byte size of a BF16 row.
  rowLen * 2

proc rowSizeF32*(rowLen: int): int =
  ## Compute byte size of an F32 row.
  rowLen * 4

proc bf16ToFloat*(b: uint16): float32 =
  ## Convert IEEE bfloat16 bits to float32.
  cast[float32](uint32(b) shl 16)

proc floatToBf16*(f: float32): uint16 =
  ## Convert float32 to bfloat16 with round-to-nearest-even.
  let bits = cast[uint32](f)
  let roundingBias = 0x7FFF'u32 + ((bits shr 16) and 1'u32)
  uint16((bits + roundingBias) shr 16)

proc dequantRowBF16*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  ## Dequantize a row of k bfloat16 elements into float32.
  let s16 = cast[ptr UncheckedArray[uint16]](src)
  for i in 0 ..< k:
    var u = s16[i]
    when cpuEndian != littleEndian:
      u = swapEndian(u)
    dst[i] = bf16ToFloat(u)

proc halfToFloat*(h: uint16): float32 =
  ## Convert IEEE 754 half-precision to float32.
  let s = (h shr 15) and 0x1
  let e = (h shr 10) and 0x1F
  let f = h and 0x3FF
  if e == 0:
    if f == 0:
      return (if s == 1: -0.0'f32 else: 0.0'f32)
    return (if s == 1: -1.0'f32 else: 1.0'f32) *
      pow(2.0'f32, -14.0'f32) * (float32(f) / 1024.0'f32)
  elif e == 31:
    if f == 0:
      return (if s == 1: -Inf else: Inf)
    return NaN
  else:
    let exp = int(e) - 15
    let mant = 1.0'f32 + float32(f) / 1024.0'f32
    let sign = (if s == 1: -1.0'f32 else: 1.0'f32)
    return sign * mant * pow(2.0'f32, float32(exp))

proc floatToHalf*(f: float32): uint16 =
  let bits = cast[uint32](f)
  let s = uint16((bits shr 16) and 0x8000'u32)
  let e = int((bits shr 23) and 0xFF'u32) - 127
  let m = bits and 0x7FFFFF'u32
  if e <= -15:
    return s
  if e > 15:
    return s or 0x7C00'u16
  return s or uint16((e + 15) shl 10) or uint16(m shr 13)

proc quantizeRowQ8_0*(src: ptr UncheckedArray[float32],
                      dst: ptr UncheckedArray[byte], k: int) =
  if (k mod QK8_0) != 0:
    raise newException(ValueError, "q8_0 quantize: row size must be multiple of 32")
  let nBlocks = k div QK8_0
  var inIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    var amax: float32 = 0.0
    for j in 0 ..< QK8_0:
      let av = abs(src[inIdx + j])
      if av > amax: amax = av
    let d = amax / 127.0'f32
    let dHalf = floatToHalf(d)
    dst[offset] = byte(dHalf and 0xFF'u16)
    dst[offset + 1] = byte(dHalf shr 8)
    let id = if d != 0.0'f32: 1.0'f32 / d else: 0.0'f32
    for j in 0 ..< QK8_0:
      let v = src[inIdx + j] * id
      dst[offset + 2 + j] = cast[byte](int8(clamp(round(v), -128.0'f32, 127.0'f32)))
    inIdx = inIdx + QK8_0
    offset = offset + BlockQ8_0Size

proc dequantRowQ2K*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  ## Dequantize a row of k elements in Q2_K format.
  if (k mod QK_K) != 0:
    raise newException(ValueError, "q2_K row size must be multiple of 256")
  let nBlocks = k div QK_K
  var outIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    let scalesPtr = cast[ptr UncheckedArray[uint8]](addr src[offset])
    let qsPtr = cast[ptr UncheckedArray[uint8]](addr src[offset + (QK_K div 16)])
    var dRaw = cast[ptr UncheckedArray[uint16]](addr src[offset + (QK_K div 16) + (QK_K div 4)])[0]
    var dminRaw = cast[ptr UncheckedArray[uint16]](addr src[offset + (QK_K div 16) + (QK_K div 4)])[1]
    when cpuEndian != littleEndian:
      dRaw = swapEndian(dRaw)
      dminRaw = swapEndian(dminRaw)
    let d = halfToFloat(dRaw)
    let dmin = halfToFloat(dminRaw)
    var scaleIdx = 0
    var qOffset = 0
    for n in 0 ..< 2:
      var shift = 0
      for _ in 0 ..< 4:
        var sc = scalesPtr[scaleIdx]
        inc scaleIdx
        var dl = d * float32(sc and 0x0F)
        var ml = dmin * float32(sc shr 4)
        for l in 0 ..< 16:
          dst[outIdx] = dl * float32((qsPtr[qOffset + l] shr shift) and 3) - ml
          inc outIdx
        sc = scalesPtr[scaleIdx]
        inc scaleIdx
        dl = d * float32(sc and 0x0F)
        ml = dmin * float32(sc shr 4)
        for l in 0 ..< 16:
          dst[outIdx] = dl * float32((qsPtr[qOffset + 16 + l] shr shift) and 3) - ml
          inc outIdx
        shift += 2
      qOffset += 32
    offset += BlockQ2KSize

proc dequantRowQ3K*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  ## Dequantize a row of k elements in Q3_K format.
  if (k mod QK_K) != 0:
    raise newException(ValueError, "q3_K row size must be multiple of 256")
  let nBlocks = k div QK_K
  var outIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    let hmask = cast[ptr UncheckedArray[uint8]](addr src[offset])
    let qs = cast[ptr UncheckedArray[uint8]](addr src[offset + (QK_K div 8)])
    var scalesBytes: array[12, byte]
    copyMem(addr scalesBytes[0], addr src[offset + (QK_K div 8) + (QK_K div 4)], 12)
    var dRaw = cast[ptr UncheckedArray[uint16]](addr src[offset + (QK_K div 8) + (QK_K div 4) + 12])[0]
    when cpuEndian != littleEndian:
      dRaw = swapEndian(dRaw)
    let dAll = halfToFloat(dRaw)

    var aux: array[4, uint32]
    for i in 0 ..< 3:
      let b = i * 4
      aux[i] = uint32(scalesBytes[b]) or (uint32(scalesBytes[b + 1]) shl 8) or
               (uint32(scalesBytes[b + 2]) shl 16) or (uint32(scalesBytes[b + 3]) shl 24)
    let kmask1 = 0x03030303'u32
    let kmask2 = 0x0f0f0f0f'u32
    let tmp = aux[2]
    aux[2] = ((aux[0] shr 4) and kmask2) or (((tmp shr 4) and kmask1) shl 4)
    aux[3] = ((aux[1] shr 4) and kmask2) or (((tmp shr 6) and kmask1) shl 4)
    aux[0] = (aux[0] and kmask2) or (((tmp shr 0) and kmask1) shl 4)
    aux[1] = (aux[1] and kmask2) or (((tmp shr 2) and kmask1) shl 4)

    var scales: array[16, int8]
    for i in 0 ..< 4:
      let v = aux[i]
      scales[i * 4 + 0] = int8((v shr 0) and 0xFF)
      scales[i * 4 + 1] = int8((v shr 8) and 0xFF)
      scales[i * 4 + 2] = int8((v shr 16) and 0xFF)
      scales[i * 4 + 3] = int8((v shr 24) and 0xFF)

    var scaleIdx = 0
    var m: uint8 = 1
    var qOffset = 0
    for _ in 0 ..< 2:
      var shift = 0
      for _ in 0 ..< 4:
        let dl = dAll * float32(scales[scaleIdx] - 32)
        inc scaleIdx
        for l in 0 ..< 16:
          let qv = int8((qs[qOffset + l] shr shift) and 3)
          let hm = (if (hmask[l] and m) != 0: 0 else: 4)
          dst[outIdx] = dl * float32(qv - hm)
          inc outIdx
        let dl2 = dAll * float32(scales[scaleIdx] - 32)
        inc scaleIdx
        for l in 0 ..< 16:
          let qv = int8((qs[qOffset + 16 + l] shr shift) and 3)
          let hm = (if (hmask[16 + l] and m) != 0: 0 else: 4)
          dst[outIdx] = dl2 * float32(qv - hm)
          inc outIdx
        shift += 2
        m = m shl 1
      qOffset += 32
    offset += BlockQ3KSize

proc getScaleMinK4(j: int, scales: ptr UncheckedArray[uint8], sc, mn: var uint8) =
  ## Unpack 6-bit scale and min from Q4_K packed scales array (12 bytes → 8 pairs).
  if j < 4:
    sc = scales[j] and 63
    mn = scales[j + 4] and 63
  else:
    sc = (scales[j + 4] and 0x0F) or ((scales[j - 4] shr 6) shl 4)
    mn = (scales[j + 4] shr 4) or ((scales[j] shr 6) shl 4)

proc dequantRowQ4K*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  if (k mod QK_K) != 0:
    raise newException(ValueError, "q4_K row size must be multiple of 256")
  let nBlocks = k div QK_K
  var outIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    var dRaw = cast[ptr UncheckedArray[uint16]](addr src[offset])[0]
    var dminRaw = cast[ptr UncheckedArray[uint16]](addr src[offset + 2])[0]
    when cpuEndian != littleEndian:
      dRaw = swapEndian(dRaw)
      dminRaw = swapEndian(dminRaw)
    let d = halfToFloat(dRaw)
    let dmin = halfToFloat(dminRaw)
    let scales = cast[ptr UncheckedArray[uint8]](addr src[offset + 4])
    let q = cast[ptr UncheckedArray[uint8]](addr src[offset + 16])
    var isIdx = 0
    var qOff = 0
    for j in countup(0, QK_K - 1, 64):
      var sc, mn: uint8
      getScaleMinK4(isIdx, scales, sc, mn)
      let d1 = d * float32(sc)
      let m1 = dmin * float32(mn)
      getScaleMinK4(isIdx + 1, scales, sc, mn)
      let d2 = d * float32(sc)
      let m2 = dmin * float32(mn)
      for l in 0 ..< 32:
        dst[outIdx + l] = d1 * float32(q[qOff + l] and 0x0F) - m1
      for l in 0 ..< 32:
        dst[outIdx + 32 + l] = d2 * float32(q[qOff + l] shr 4) - m2
      outIdx += 64
      qOff += 32
      isIdx += 2
    offset += BlockQ4KSize

proc dequantRowQ5_0*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  if (k mod QK5_0) != 0:
    raise newException(ValueError, "q5_0 row size must be multiple of 32")
  let nBlocks = k div QK5_0
  var outIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    var dRaw = cast[ptr UncheckedArray[uint16]](addr src[offset])[0]
    when cpuEndian != littleEndian:
      dRaw = swapEndian(dRaw)
    let d = halfToFloat(dRaw)
    let qh = cast[ptr UncheckedArray[uint8]](addr src[offset + 2])
    let qhBits = uint32(qh[0]) or (uint32(qh[1]) shl 8) or
                 (uint32(qh[2]) shl 16) or (uint32(qh[3]) shl 24)
    let qs = cast[ptr UncheckedArray[uint8]](addr src[offset + 6])
    for j in 0 ..< QK5_0 div 2:
      let xlo0 = qs[j] and 0x0F
      let xlo1 = qs[j] shr 4
      let xhi0 = uint8((qhBits shr uint32(j)) and 1) shl 4
      let xhi1 = uint8((qhBits shr uint32(j + 16)) and 1) shl 4
      dst[outIdx + j] = d * float32(int(xhi0 or xlo0) - 16)
      dst[outIdx + j + QK5_0 div 2] = d * float32(int(xhi1 or xlo1) - 16)
    outIdx += QK5_0
    offset += BlockQ5_0Size

proc dequantRowQ8_0*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  if (k mod QK8_0) != 0:
    raise newException(ValueError, "q8_0 row size must be multiple of 32")
  let nBlocks = k div QK8_0
  var outIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    var dRaw = cast[ptr UncheckedArray[uint16]](addr src[offset])[0]
    when cpuEndian != littleEndian:
      dRaw = swapEndian(dRaw)
    let d = halfToFloat(dRaw)
    let qs = cast[ptr UncheckedArray[int8]](addr src[offset + 2])
    for j in 0 ..< QK8_0:
      dst[outIdx + j] = float32(qs[j]) * d
    outIdx += QK8_0
    offset += BlockQ8_0Size

proc dequantRowQ6K*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  ## Dequantize a row of k elements in Q6_K format.
  if (k mod QK_K) != 0:
    raise newException(ValueError, "q6_K row size must be multiple of 256")
  let nBlocks = k div QK_K
  var outIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    let ql = cast[ptr UncheckedArray[uint8]](addr src[offset])
    let qh = cast[ptr UncheckedArray[uint8]](addr src[offset + (QK_K div 2)])
    let sc = cast[ptr UncheckedArray[int8]](addr src[offset + (QK_K div 2) + (QK_K div 4)])
    var dRaw = cast[ptr UncheckedArray[uint16]](addr src[offset + (QK_K div 2) + (QK_K div 4) + (QK_K div 16)])[0]
    when cpuEndian != littleEndian:
      dRaw = swapEndian(dRaw)
    let d = halfToFloat(dRaw)

    var qlOff = 0
    var qhOff = 0
    var scOff = 0
    for _ in 0 ..< 2:
      for l in 0 ..< 32:
        let scaleBlock = l div 16
        let q1 = int8((ql[qlOff + l + 0] and 0xF) or (((qh[qhOff + l] shr 0) and 3) shl 4)) - 32
        let q2 = int8((ql[qlOff + l + 32] and 0xF) or (((qh[qhOff + l] shr 2) and 3) shl 4)) - 32
        let q3 = int8((ql[qlOff + l + 0] shr 4) or (((qh[qhOff + l] shr 4) and 3) shl 4)) - 32
        let q4 = int8((ql[qlOff + l + 32] shr 4) or (((qh[qhOff + l] shr 6) and 3) shl 4)) - 32
        dst[outIdx + l + 0]   = d * float32(sc[scOff + scaleBlock + 0]) * float32(q1)
        dst[outIdx + l + 32]  = d * float32(sc[scOff + scaleBlock + 2]) * float32(q2)
        dst[outIdx + l + 64]  = d * float32(sc[scOff + scaleBlock + 4]) * float32(q3)
        dst[outIdx + l + 96]  = d * float32(sc[scOff + scaleBlock + 6]) * float32(q4)
      outIdx += 128
      qlOff += 64
      qhOff += 32
      scOff += 8
    offset += BlockQ6KSize

proc dequantRowQ5_1*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  if (k mod QK5_1) != 0:
    raise newException(ValueError, "q5_1 row size must be multiple of 32")
  let nBlocks = k div QK5_1
  var outIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    var dRaw = cast[ptr UncheckedArray[uint16]](addr src[offset])[0]
    var mRaw = cast[ptr UncheckedArray[uint16]](addr src[offset + 2])[0]
    when cpuEndian != littleEndian:
      dRaw = swapEndian(dRaw)
      mRaw = swapEndian(mRaw)
    let d = halfToFloat(dRaw)
    let m = halfToFloat(mRaw)
    let qh = cast[ptr UncheckedArray[uint8]](addr src[offset + 4])
    let qhBits = uint32(qh[0]) or (uint32(qh[1]) shl 8) or
                 (uint32(qh[2]) shl 16) or (uint32(qh[3]) shl 24)
    let qs = cast[ptr UncheckedArray[uint8]](addr src[offset + 8])
    for j in 0 ..< QK5_1 div 2:
      let xlo0 = qs[j] and 0x0F
      let xlo1 = qs[j] shr 4
      let xhi0 = uint8((qhBits shr uint32(j)) and 1) shl 4
      let xhi1 = uint8((qhBits shr uint32(j + 16)) and 1) shl 4
      dst[outIdx + j] = d * float32(xhi0 or xlo0) + m
      dst[outIdx + j + QK5_1 div 2] = d * float32(xhi1 or xlo1) + m
    outIdx += QK5_1
    offset += BlockQ5_1Size

proc dequantRowQ5K*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  if (k mod QK_K) != 0:
    raise newException(ValueError, "q5_K row size must be multiple of 256")
  let nBlocks = k div QK_K
  var outIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    var dRaw = cast[ptr UncheckedArray[uint16]](addr src[offset])[0]
    var dminRaw = cast[ptr UncheckedArray[uint16]](addr src[offset + 2])[0]
    when cpuEndian != littleEndian:
      dRaw = swapEndian(dRaw)
      dminRaw = swapEndian(dminRaw)
    let d = halfToFloat(dRaw)
    let dmin = halfToFloat(dminRaw)
    let scales = cast[ptr UncheckedArray[uint8]](addr src[offset + 4])
    let qh = cast[ptr UncheckedArray[uint8]](addr src[offset + 16])
    let qs = cast[ptr UncheckedArray[uint8]](addr src[offset + 16 + QK_K div 8])
    var isIdx = 0
    var qOff = 0
    var u1 = 1'u8
    var u2 = 2'u8
    for j in countup(0, QK_K - 1, 64):
      var sc, mn: uint8
      getScaleMinK4(isIdx, scales, sc, mn)
      let d1 = d * float32(sc)
      let m1 = dmin * float32(mn)
      getScaleMinK4(isIdx + 1, scales, sc, mn)
      let d2 = d * float32(sc)
      let m2 = dmin * float32(mn)
      for l in 0 ..< 32:
        let hBit = if (qh[l] and u1) != 0'u8: 16'u8 else: 0'u8
        dst[outIdx + l] = d1 * float32((qs[qOff + l] and 0x0F'u8) + hBit) - m1
      for l in 0 ..< 32:
        let hBit = if (qh[l] and u2) != 0'u8: 16'u8 else: 0'u8
        dst[outIdx + 32 + l] = d2 * float32((qs[qOff + l] shr 4'u8) + hBit) - m2
      outIdx += 64
      qOff += 32
      isIdx += 2
      u1 = u1 shl 2
      u2 = u2 shl 2
    offset += BlockQ5KSize

proc dequantRowIQ4NL*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  if (k mod QK4_NL) != 0:
    raise newException(ValueError, "iq4_nl row size must be multiple of 32")
  let nBlocks = k div QK4_NL
  var outIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    var dRaw = cast[ptr UncheckedArray[uint16]](addr src[offset])[0]
    when cpuEndian != littleEndian:
      dRaw = swapEndian(dRaw)
    let d = halfToFloat(dRaw)
    let qs = cast[ptr UncheckedArray[uint8]](addr src[offset + 2])
    for j in 0 ..< QK4_NL div 2:
      dst[outIdx + j] = d * float32(kvaluesIQ4NL[qs[j] and 0x0F])
      dst[outIdx + j + QK4_NL div 2] = d * float32(kvaluesIQ4NL[qs[j] shr 4])
    outIdx += QK4_NL
    offset += BlockIQ4NLSize

proc dequantRowIQ4XS*(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32], k: int) =
  ## Dequantize a row of k IQ4_XS elements (136 bytes / 256 elements) into float32.
  if (k mod QK_K) != 0:
    raise newException(ValueError, "iq4_xs row size must be multiple of 256")
  let nBlocks = k div QK_K
  var outIdx = 0
  var offset = 0
  for _ in 0 ..< nBlocks:
    var dRaw = cast[ptr UncheckedArray[uint16]](addr src[offset])[0]
    var scalesH = cast[ptr UncheckedArray[uint16]](addr src[offset + 2])[0]
    when cpuEndian != littleEndian:
      dRaw = swapEndian(dRaw)
      scalesH = swapEndian(scalesH)
    let d = halfToFloat(dRaw)
    let scalesL = cast[ptr UncheckedArray[uint8]](addr src[offset + 4])
    let qs = cast[ptr UncheckedArray[uint8]](addr src[offset + 8])
    for ib in 0 ..< (QK_K div 32):
      let ls = int((scalesL[ib shr 1] shr (4 * (ib and 1))) and 0x0F'u8) or
               int(((scalesH shr (2 * ib)) and 3'u16) shl 4)
      let dl = d * float32(ls - 32)
      let qOff = ib * 16
      for j in 0 ..< 16:
        dst[outIdx + j] = dl * float32(kvaluesIQ4NL[qs[qOff + j] and 0x0F'u8])
        dst[outIdx + j + 16] = dl * float32(kvaluesIQ4NL[qs[qOff + j] shr 4'u8])
      outIdx += 32
    offset += BlockIQ4XSSize
