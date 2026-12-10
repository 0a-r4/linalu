--!strict
--!native
--!optimize 2

local blas = require("./blas")
local scratch = require("./scratch")

type MatrixView = blas.MatrixView

local ELEM_BYTES = 8
local PACK_SLOT_A_SIMD = 5
local SIMD_MIN_OPS = 512

local ZERO_VEC = vector.zero

-- Reusable flat array of packed 3-wide f32 vectors for B (avoids per-call table GC)
local bVecCache: { vector } = {}

local blasSimd = {}

local function isContiguousView(v: MatrixView): boolean
	return (v.cols <= 1 or v.colStride == 1) and (v.rows <= 1 or v.rowStride == v.cols)
end

local function packRowMajorA(a: MatrixView): (buffer, number)
	if isContiguousView(a) then
		return a.buf, a.offset * ELEM_BYTES
	end

	local m = a.rows
	local p = a.cols
	local pBytes = p * ELEM_BYTES
	local dstBuf = scratch.slot(PACK_SLOT_A_SIMD, m * pBytes)
	local srcBuf = a.buf
	local srcBase = a.offset * ELEM_BYTES
	local rowStep = a.rowStride * ELEM_BYTES

	if p <= 1 or a.colStride == 1 then
		for i = 0, m - 1 do
			buffer.copy(dstBuf, i * pBytes, srcBuf, srcBase + i * rowStep, pBytes)
		end
	else
		local colStep = a.colStride * ELEM_BYTES
		local dstOff = 0
		for i = 0, m - 1 do
			local srcOff = srcBase + i * rowStep
			for _ = 0, p - 1 do
				buffer.writef64(dstBuf, dstOff, buffer.readf64(srcBuf, srcOff))
				srcOff += colStep
				dstOff += ELEM_BYTES
			end
		end
	end

	return dstBuf, 0
end

-- Pack B (p x n) into reusable 1-based { vector } array:
-- row k, vector group jv (0..nVecs-1) at index k * nVecs + jv + 1
-- Trailing partial columns (n % 3 == 1 or 2) are zero-padded.
local function packBToVectors(b: MatrixView): ({ vector }, number)
	local p = b.rows
	local n = b.cols
	local nFull = n // 3
	local rem = n - nFull * 3
	local nVecs = if rem > 0 then nFull + 1 else nFull
	local bVec = bVecCache

	local bBuf = b.buf
	local bBase = b.offset * ELEM_BYTES
	local bRowStep = b.rowStride * ELEM_BYTES

	if n <= 1 or b.colStride == 1 then
		local idx = 1
		for k = 0, p - 1 do
			local off = bBase + k * bRowStep
			for _ = 1, nFull do
				bVec[idx] = vector.create(
					buffer.readf64(bBuf, off),
					buffer.readf64(bBuf, off + 8),
					buffer.readf64(bBuf, off + 16)
				)
				off += 24
				idx += 1
			end
			if rem == 1 then
				bVec[idx] = vector.create(buffer.readf64(bBuf, off), 0, 0)
				idx += 1
			elseif rem == 2 then
				bVec[idx] = vector.create(buffer.readf64(bBuf, off), buffer.readf64(bBuf, off + 8), 0)
				idx += 1
			end
		end
	else
		local bColStep = b.colStride * ELEM_BYTES
		local bColStep2 = 2 * bColStep
		local bColStep3 = 3 * bColStep
		local idx = 1
		for k = 0, p - 1 do
			local off = bBase + k * bRowStep
			for _ = 1, nFull do
				bVec[idx] = vector.create(
					buffer.readf64(bBuf, off),
					buffer.readf64(bBuf, off + bColStep),
					buffer.readf64(bBuf, off + bColStep2)
				)
				off += bColStep3
				idx += 1
			end
			if rem == 1 then
				bVec[idx] = vector.create(buffer.readf64(bBuf, off), 0, 0)
				idx += 1
			elseif rem == 2 then
				bVec[idx] = vector.create(buffer.readf64(bBuf, off), buffer.readf64(bBuf, off + bColStep), 0)
				idx += 1
			end
		end
	end

	return bVec, nVecs
end

local function storeRow8Vec(
	oBuf: buffer,
	oRow: number,
	oColStep: number,
	outContiguous: boolean,
	v0: vector,
	v1: vector,
	v2: vector,
	v3: vector,
	v4: vector,
	v5: vector,
	v6: vector,
	v7: vector
): ()
	if outContiguous then
		buffer.writef64(oBuf, oRow, v0.x); buffer.writef64(oBuf, oRow + 8, v0.y); buffer.writef64(oBuf, oRow + 16, v0.z)
		buffer.writef64(oBuf, oRow + 24, v1.x); buffer.writef64(oBuf, oRow + 32, v1.y); buffer.writef64(oBuf, oRow + 40, v1.z)
		buffer.writef64(oBuf, oRow + 48, v2.x); buffer.writef64(oBuf, oRow + 56, v2.y); buffer.writef64(oBuf, oRow + 64, v2.z)
		buffer.writef64(oBuf, oRow + 72, v3.x); buffer.writef64(oBuf, oRow + 80, v3.y); buffer.writef64(oBuf, oRow + 88, v3.z)
		buffer.writef64(oBuf, oRow + 96, v4.x); buffer.writef64(oBuf, oRow + 104, v4.y); buffer.writef64(oBuf, oRow + 112, v4.z)
		buffer.writef64(oBuf, oRow + 120, v5.x); buffer.writef64(oBuf, oRow + 128, v5.y); buffer.writef64(oBuf, oRow + 136, v5.z)
		buffer.writef64(oBuf, oRow + 144, v6.x); buffer.writef64(oBuf, oRow + 152, v6.y); buffer.writef64(oBuf, oRow + 160, v6.z)
		buffer.writef64(oBuf, oRow + 168, v7.x); buffer.writef64(oBuf, oRow + 176, v7.y); buffer.writef64(oBuf, oRow + 184, v7.z)
	else
		local off = oRow
		buffer.writef64(oBuf, off, v0.x); off += oColStep
		buffer.writef64(oBuf, off, v0.y); off += oColStep
		buffer.writef64(oBuf, off, v0.z); off += oColStep
		buffer.writef64(oBuf, off, v1.x); off += oColStep
		buffer.writef64(oBuf, off, v1.y); off += oColStep
		buffer.writef64(oBuf, off, v1.z); off += oColStep
		buffer.writef64(oBuf, off, v2.x); off += oColStep
		buffer.writef64(oBuf, off, v2.y); off += oColStep
		buffer.writef64(oBuf, off, v2.z); off += oColStep
		buffer.writef64(oBuf, off, v3.x); off += oColStep
		buffer.writef64(oBuf, off, v3.y); off += oColStep
		buffer.writef64(oBuf, off, v3.z); off += oColStep
		buffer.writef64(oBuf, off, v4.x); off += oColStep
		buffer.writef64(oBuf, off, v4.y); off += oColStep
		buffer.writef64(oBuf, off, v4.z); off += oColStep
		buffer.writef64(oBuf, off, v5.x); off += oColStep
		buffer.writef64(oBuf, off, v5.y); off += oColStep
		buffer.writef64(oBuf, off, v5.z); off += oColStep
		buffer.writef64(oBuf, off, v6.x); off += oColStep
		buffer.writef64(oBuf, off, v6.y); off += oColStep
		buffer.writef64(oBuf, off, v6.z); off += oColStep
		buffer.writef64(oBuf, off, v7.x); off += oColStep
		buffer.writef64(oBuf, off, v7.y); off += oColStep
		buffer.writef64(oBuf, off, v7.z)
	end
end

-- 12 rows x 24 cols (12 x 8 vector accumulators = 288 FMAs/iter, ~144 locals)
local function microKernel12x24(
	aBuf: buffer,
	bVec: { vector },
	r0: number,
	pBytes: number,
	q0: number,
	nVecs: number,
	p: number,
	oBuf: buffer,
	oBase: number,
	oRowStep: number,
	oColStep: number,
	outContiguous: boolean
): ()
	local r1 = r0 + pBytes; local r2 = r1 + pBytes; local r3 = r2 + pBytes
	local r4 = r3 + pBytes; local r5 = r4 + pBytes; local r6 = r5 + pBytes
	local r7 = r6 + pBytes; local r8 = r7 + pBytes; local r9 = r8 + pBytes
	local r10 = r9 + pBytes; local r11 = r10 + pBytes

	local z = ZERO_VEC
	local s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = z, z, z, z, z, z, z, z
	local s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = z, z, z, z, z, z, z, z
	local s2_0, s2_1, s2_2, s2_3, s2_4, s2_5, s2_6, s2_7 = z, z, z, z, z, z, z, z
	local s3_0, s3_1, s3_2, s3_3, s3_4, s3_5, s3_6, s3_7 = z, z, z, z, z, z, z, z
	local s4_0, s4_1, s4_2, s4_3, s4_4, s4_5, s4_6, s4_7 = z, z, z, z, z, z, z, z
	local s5_0, s5_1, s5_2, s5_3, s5_4, s5_5, s5_6, s5_7 = z, z, z, z, z, z, z, z
	local s6_0, s6_1, s6_2, s6_3, s6_4, s6_5, s6_6, s6_7 = z, z, z, z, z, z, z, z
	local s7_0, s7_1, s7_2, s7_3, s7_4, s7_5, s7_6, s7_7 = z, z, z, z, z, z, z, z
	local s8_0, s8_1, s8_2, s8_3, s8_4, s8_5, s8_6, s8_7 = z, z, z, z, z, z, z, z
	local s9_0, s9_1, s9_2, s9_3, s9_4, s9_5, s9_6, s9_7 = z, z, z, z, z, z, z, z
	local s10_0, s10_1, s10_2, s10_3, s10_4, s10_5, s10_6, s10_7 = z, z, z, z, z, z, z, z
	local s11_0, s11_1, s11_2, s11_3, s11_4, s11_5, s11_6, s11_7 = z, z, z, z, z, z, z, z

	local q = q0
	local kOff = 0
	for _ = 0, p - 1 do
		local b0 = bVec[q]; local b1 = bVec[q + 1]; local b2 = bVec[q + 2]; local b3 = bVec[q + 3]
		local b4 = bVec[q + 4]; local b5 = bVec[q + 5]; local b6 = bVec[q + 6]; local b7 = bVec[q + 7]

		local a0 = buffer.readf64(aBuf, r0 + kOff)
		local a1 = buffer.readf64(aBuf, r1 + kOff)
		local a2 = buffer.readf64(aBuf, r2 + kOff)
		local a3 = buffer.readf64(aBuf, r3 + kOff)
		local a4 = buffer.readf64(aBuf, r4 + kOff)
		local a5 = buffer.readf64(aBuf, r5 + kOff)
		local a6 = buffer.readf64(aBuf, r6 + kOff)
		local a7 = buffer.readf64(aBuf, r7 + kOff)
		local a8 = buffer.readf64(aBuf, r8 + kOff)
		local a9 = buffer.readf64(aBuf, r9 + kOff)
		local a10 = buffer.readf64(aBuf, r10 + kOff)
		local a11 = buffer.readf64(aBuf, r11 + kOff)

		s0_0 += a0 * b0; s0_1 += a0 * b1; s0_2 += a0 * b2; s0_3 += a0 * b3
		s0_4 += a0 * b4; s0_5 += a0 * b5; s0_6 += a0 * b6; s0_7 += a0 * b7

		s1_0 += a1 * b0; s1_1 += a1 * b1; s1_2 += a1 * b2; s1_3 += a1 * b3
		s1_4 += a1 * b4; s1_5 += a1 * b5; s1_6 += a1 * b6; s1_7 += a1 * b7

		s2_0 += a2 * b0; s2_1 += a2 * b1; s2_2 += a2 * b2; s2_3 += a2 * b3
		s2_4 += a2 * b4; s2_5 += a2 * b5; s2_6 += a2 * b6; s2_7 += a2 * b7

		s3_0 += a3 * b0; s3_1 += a3 * b1; s3_2 += a3 * b2; s3_3 += a3 * b3
		s3_4 += a3 * b4; s3_5 += a3 * b5; s3_6 += a3 * b6; s3_7 += a3 * b7

		s4_0 += a4 * b0; s4_1 += a4 * b1; s4_2 += a4 * b2; s4_3 += a4 * b3
		s4_4 += a4 * b4; s4_5 += a4 * b5; s4_6 += a4 * b6; s4_7 += a4 * b7

		s5_0 += a5 * b0; s5_1 += a5 * b1; s5_2 += a5 * b2; s5_3 += a5 * b3
		s5_4 += a5 * b4; s5_5 += a5 * b5; s5_6 += a5 * b6; s5_7 += a5 * b7

		s6_0 += a6 * b0; s6_1 += a6 * b1; s6_2 += a6 * b2; s6_3 += a6 * b3
		s6_4 += a6 * b4; s6_5 += a6 * b5; s6_6 += a6 * b6; s6_7 += a6 * b7

		s7_0 += a7 * b0; s7_1 += a7 * b1; s7_2 += a7 * b2; s7_3 += a7 * b3
		s7_4 += a7 * b4; s7_5 += a7 * b5; s7_6 += a7 * b6; s7_7 += a7 * b7

		s8_0 += a8 * b0; s8_1 += a8 * b1; s8_2 += a8 * b2; s8_3 += a8 * b3
		s8_4 += a8 * b4; s8_5 += a8 * b5; s8_6 += a8 * b6; s8_7 += a8 * b7

		s9_0 += a9 * b0; s9_1 += a9 * b1; s9_2 += a9 * b2; s9_3 += a9 * b3
		s9_4 += a9 * b4; s9_5 += a9 * b5; s9_6 += a9 * b6; s9_7 += a9 * b7

		s10_0 += a10 * b0; s10_1 += a10 * b1; s10_2 += a10 * b2; s10_3 += a10 * b3
		s10_4 += a10 * b4; s10_5 += a10 * b5; s10_6 += a10 * b6; s10_7 += a10 * b7

		s11_0 += a11 * b0; s11_1 += a11 * b1; s11_2 += a11 * b2; s11_3 += a11 * b3
		s11_4 += a11 * b4; s11_5 += a11 * b5; s11_6 += a11 * b6; s11_7 += a11 * b7

		q += nVecs
		kOff += 8
	end

	storeRow8Vec(oBuf, oBase, oColStep, outContiguous, s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7)
	storeRow8Vec(oBuf, oBase + oRowStep, oColStep, outContiguous, s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7)
	storeRow8Vec(oBuf, oBase + 2 * oRowStep, oColStep, outContiguous, s2_0, s2_1, s2_2, s2_3, s2_4, s2_5, s2_6, s2_7)
	storeRow8Vec(oBuf, oBase + 3 * oRowStep, oColStep, outContiguous, s3_0, s3_1, s3_2, s3_3, s3_4, s3_5, s3_6, s3_7)
	storeRow8Vec(oBuf, oBase + 4 * oRowStep, oColStep, outContiguous, s4_0, s4_1, s4_2, s4_3, s4_4, s4_5, s4_6, s4_7)
	storeRow8Vec(oBuf, oBase + 5 * oRowStep, oColStep, outContiguous, s5_0, s5_1, s5_2, s5_3, s5_4, s5_5, s5_6, s5_7)
	storeRow8Vec(oBuf, oBase + 6 * oRowStep, oColStep, outContiguous, s6_0, s6_1, s6_2, s6_3, s6_4, s6_5, s6_6, s6_7)
	storeRow8Vec(oBuf, oBase + 7 * oRowStep, oColStep, outContiguous, s7_0, s7_1, s7_2, s7_3, s7_4, s7_5, s7_6, s7_7)
	storeRow8Vec(oBuf, oBase + 8 * oRowStep, oColStep, outContiguous, s8_0, s8_1, s8_2, s8_3, s8_4, s8_5, s8_6, s8_7)
	storeRow8Vec(oBuf, oBase + 9 * oRowStep, oColStep, outContiguous, s9_0, s9_1, s9_2, s9_3, s9_4, s9_5, s9_6, s9_7)
	storeRow8Vec(oBuf, oBase + 10 * oRowStep, oColStep, outContiguous, s10_0, s10_1, s10_2, s10_3, s10_4, s10_5, s10_6, s10_7)
	storeRow8Vec(oBuf, oBase + 11 * oRowStep, oColStep, outContiguous, s11_0, s11_1, s11_2, s11_3, s11_4, s11_5, s11_6, s11_7)
end

local function storeRow4Vec(
	oBuf: buffer,
	oRow: number,
	oColStep: number,
	outContiguous: boolean,
	v0: vector,
	v1: vector,
	v2: vector,
	v3: vector
): ()
	if outContiguous then
		buffer.writef64(oBuf, oRow, v0.x); buffer.writef64(oBuf, oRow + 8, v0.y); buffer.writef64(oBuf, oRow + 16, v0.z)
		buffer.writef64(oBuf, oRow + 24, v1.x); buffer.writef64(oBuf, oRow + 32, v1.y); buffer.writef64(oBuf, oRow + 40, v1.z)
		buffer.writef64(oBuf, oRow + 48, v2.x); buffer.writef64(oBuf, oRow + 56, v2.y); buffer.writef64(oBuf, oRow + 64, v2.z)
		buffer.writef64(oBuf, oRow + 72, v3.x); buffer.writef64(oBuf, oRow + 80, v3.y); buffer.writef64(oBuf, oRow + 88, v3.z)
	else
		local off = oRow
		buffer.writef64(oBuf, off, v0.x); off += oColStep
		buffer.writef64(oBuf, off, v0.y); off += oColStep
		buffer.writef64(oBuf, off, v0.z); off += oColStep
		buffer.writef64(oBuf, off, v1.x); off += oColStep
		buffer.writef64(oBuf, off, v1.y); off += oColStep
		buffer.writef64(oBuf, off, v1.z); off += oColStep
		buffer.writef64(oBuf, off, v2.x); off += oColStep
		buffer.writef64(oBuf, off, v2.y); off += oColStep
		buffer.writef64(oBuf, off, v2.z); off += oColStep
		buffer.writef64(oBuf, off, v3.x); off += oColStep
		buffer.writef64(oBuf, off, v3.y); off += oColStep
		buffer.writef64(oBuf, off, v3.z)
	end
end

-- 4 rows x 12 cols (4 x 4 vector accumulators = 48 FMAs/iter)
local function microKernel4x12(
	aBuf: buffer,
	bVec: { vector },
	r0: number,
	pBytes: number,
	q0: number,
	nVecs: number,
	p: number,
	oBuf: buffer,
	oBase: number,
	oRowStep: number,
	oColStep: number,
	outContiguous: boolean
): ()
	local r1 = r0 + pBytes; local r2 = r1 + pBytes; local r3 = r2 + pBytes
	local z = ZERO_VEC
	local s0_0, s0_1, s0_2, s0_3 = z, z, z, z
	local s1_0, s1_1, s1_2, s1_3 = z, z, z, z
	local s2_0, s2_1, s2_2, s2_3 = z, z, z, z
	local s3_0, s3_1, s3_2, s3_3 = z, z, z, z

	local q = q0
	local kOff = 0
	for _ = 0, p - 1 do
		local b0 = bVec[q]; local b1 = bVec[q + 1]; local b2 = bVec[q + 2]; local b3 = bVec[q + 3]
		local a0 = buffer.readf64(aBuf, r0 + kOff)
		local a1 = buffer.readf64(aBuf, r1 + kOff)
		local a2 = buffer.readf64(aBuf, r2 + kOff)
		local a3 = buffer.readf64(aBuf, r3 + kOff)

		s0_0 += a0 * b0; s0_1 += a0 * b1; s0_2 += a0 * b2; s0_3 += a0 * b3
		s1_0 += a1 * b0; s1_1 += a1 * b1; s1_2 += a1 * b2; s1_3 += a1 * b3
		s2_0 += a2 * b0; s2_1 += a2 * b1; s2_2 += a2 * b2; s2_3 += a2 * b3
		s3_0 += a3 * b0; s3_1 += a3 * b1; s3_2 += a3 * b2; s3_3 += a3 * b3

		q += nVecs
		kOff += 8
	end

	storeRow4Vec(oBuf, oBase, oColStep, outContiguous, s0_0, s0_1, s0_2, s0_3)
	storeRow4Vec(oBuf, oBase + oRowStep, oColStep, outContiguous, s1_0, s1_1, s1_2, s1_3)
	storeRow4Vec(oBuf, oBase + 2 * oRowStep, oColStep, outContiguous, s2_0, s2_1, s2_2, s2_3)
	storeRow4Vec(oBuf, oBase + 3 * oRowStep, oColStep, outContiguous, s3_0, s3_1, s3_2, s3_3)
end

-- 1 row x up to 3 cols (1 x 1 vector accumulator)
local function microKernel1x3(
	aBuf: buffer,
	bVec: { vector },
	rOff: number,
	q0: number,
	nVecs: number,
	p: number,
	oBuf: buffer,
	oOff: number,
	oColStep: number,
	validCols: number
): ()
	local s = ZERO_VEC
	local q = q0
	local aOff = rOff
	for _ = 0, p - 1 do
		s += buffer.readf64(aBuf, aOff) * bVec[q]
		aOff += 8
		q += nVecs
	end

	buffer.writef64(oBuf, oOff, s.x)
	if validCols >= 2 then
		buffer.writef64(oBuf, oOff + oColStep, s.y)
		if validCols == 3 then
			buffer.writef64(oBuf, oOff + 2 * oColStep, s.z)
		end
	end
end

function blasSimd.gemmFastF32Into(out: MatrixView, a: MatrixView, b: MatrixView): ()
	local m = a.rows
	local p = a.cols
	local n = b.cols

	-- Fall back to f64 fast kernel when matrix is too small to amortize vector packing
	if m * n * p < SIMD_MIN_OPS then
		blas.gemmFastInto(out, a, b)
		return
	end

	local aBuf, aBaseBytes = packRowMajorA(a)
	local bVec, nVecs = packBToVectors(b)

	local oBuf = out.buf
	local outContiguous = isContiguousView(out)
	local pBytes = p * ELEM_BYTES
	local oBaseBytes = out.offset * ELEM_BYTES
	local oRowStep = if outContiguous then n * ELEM_BYTES else out.rowStride * ELEM_BYTES
	local oColStep = if outContiguous then ELEM_BYTES else out.colStride * ELEM_BYTES
	local oColStep3 = 3 * oColStep

	local m12 = m - (m % 12)
	local m4 = m - (m % 4)
	local nFullVecs = n // 3
	local remCols = n - nFullVecs * 3
	local nVec8 = nFullVecs - (nFullVecs % 8)
	local nVec4 = nFullVecs - (nFullVecs % 4)

	-- 1) Main 12x24 blocks: [0, m12) x [0, nVec8)
	for i = 0, m12 - 1, 12 do
		local r0 = aBaseBytes + i * pBytes
		local oRowBase = oBaseBytes + i * oRowStep
		for jv = 0, nVec8 - 1, 8 do
			microKernel12x24(
				aBuf,
				bVec,
				r0,
				pBytes,
				jv + 1,
				nVecs,
				p,
				oBuf,
				oRowBase + jv * oColStep3,
				oRowStep,
				oColStep,
				outContiguous
			)
		end
	end

	-- 2) Right tail 4x12 blocks: [0, m12) x [nVec8, nVec4)
	if nVec4 > nVec8 then
		for i = 0, m12 - 1, 4 do
			local r0 = aBaseBytes + i * pBytes
			local oRowBase = oBaseBytes + i * oRowStep
			for jv = nVec8, nVec4 - 1, 4 do
				microKernel4x12(
					aBuf,
					bVec,
					r0,
					pBytes,
					jv + 1,
					nVecs,
					p,
					oBuf,
					oRowBase + jv * oColStep3,
					oRowStep,
					oColStep,
					outContiguous
				)
			end
		end
	end

	-- 3) Right tail 1x3 strips: [0, m12) x [nVec4, nFullVecs)
	if nFullVecs > nVec4 then
		for i = 0, m12 - 1 do
			local rOff = aBaseBytes + i * pBytes
			local oRow = oBaseBytes + i * oRowStep
			for jv = nVec4, nFullVecs - 1 do
				microKernel1x3(aBuf, bVec, rOff, jv + 1, nVecs, p, oBuf, oRow + jv * oColStep3, oColStep, 3)
			end
		end
	end

	-- 4) Bottom tail 4x12 blocks: [m12, m4) x [0, nVec4)
	if m4 > m12 then
		for i = m12, m4 - 1, 4 do
			local r0 = aBaseBytes + i * pBytes
			local oRowBase = oBaseBytes + i * oRowStep
			for jv = 0, nVec4 - 1, 4 do
				microKernel4x12(
					aBuf,
					bVec,
					r0,
					pBytes,
					jv + 1,
					nVecs,
					p,
					oBuf,
					oRowBase + jv * oColStep3,
					oRowStep,
					oColStep,
					outContiguous
				)
			end
		end

		-- 5) Bottom-right 1x3 corner: [m12, m4) x [nVec4, nFullVecs)
		if nFullVecs > nVec4 then
			for i = m12, m4 - 1 do
				local rOff = aBaseBytes + i * pBytes
				local oRow = oBaseBytes + i * oRowStep
				for jv = nVec4, nFullVecs - 1 do
					microKernel1x3(aBuf, bVec, rOff, jv + 1, nVecs, p, oBuf, oRow + jv * oColStep3, oColStep, 3)
				end
			end
		end
	end

	-- 6) Bottom tail 1x3 rows: [m4, m) x [0, nFullVecs)
	if m > m4 and nFullVecs > 0 then
		for i = m4, m - 1 do
			local rOff = aBaseBytes + i * pBytes
			local oRow = oBaseBytes + i * oRowStep
			for jv = 0, nFullVecs - 1 do
				microKernel1x3(aBuf, bVec, rOff, jv + 1, nVecs, p, oBuf, oRow + jv * oColStep3, oColStep, 3)
			end
		end
	end

	-- 7) Trailing partial column group (1 or 2 cols): [0, m) x { nFullVecs }
	if remCols > 0 then
		local qLast = nFullVecs + 1
		local oColOff = nFullVecs * oColStep3
		for i = 0, m - 1 do
			microKernel1x3(aBuf, bVec, aBaseBytes + i * pBytes, qLast, nVecs, p, oBuf, oBaseBytes + i * oRowStep + oColOff, oColStep, remCols)
		end
	end
end

return blasSimd