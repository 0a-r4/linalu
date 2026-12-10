--!strict
--!native
--!optimize 2

local scratch = require("./scratch")

local ELEM_BYTES = 8
local KC = 64
local PACK_SLOT_A = 1
local PACK_SLOT_BT = 2

export type MatrixView = {
	buf: buffer,
	rows: number,
	cols: number,
	offset: number,
	rowStride: number,
	colStride: number,
}

local blas = {}

local function isContiguousView(v: MatrixView): boolean
	return (v.cols <= 1 or v.colStride == 1) and (v.rows <= 1 or v.rowStride == v.cols)
end

function blas.addInto(out: MatrixView, a: MatrixView, b: MatrixView): ()
	local rows = a.rows
	local cols = a.cols
	local oBuf = out.buf
	local aBuf = a.buf
	local bBuf = b.buf

	if isContiguousView(out) and isContiguousView(a) and isContiguousView(b) then
		local count = rows * cols
		local totalBytes = count * ELEM_BYTES
		local total4Bytes = (count - (count % 4)) * ELEM_BYTES
		local oOff = out.offset * ELEM_BYTES
		local aOff = a.offset * ELEM_BYTES
		local bOff = b.offset * ELEM_BYTES
		local aEnd4 = aOff + total4Bytes
		local aEnd = aOff + totalBytes

		while aOff < aEnd4 do
			buffer.writef64(oBuf, oOff, buffer.readf64(aBuf, aOff) + buffer.readf64(bBuf, bOff))
			buffer.writef64(oBuf, oOff + 8, buffer.readf64(aBuf, aOff + 8) + buffer.readf64(bBuf, bOff + 8))
			buffer.writef64(oBuf, oOff + 16, buffer.readf64(aBuf, aOff + 16) + buffer.readf64(bBuf, bOff + 16))
			buffer.writef64(oBuf, oOff + 24, buffer.readf64(aBuf, aOff + 24) + buffer.readf64(bBuf, bOff + 24))
			oOff += 32
			aOff += 32
			bOff += 32
		end
		while aOff < aEnd do
			buffer.writef64(oBuf, oOff, buffer.readf64(aBuf, aOff) + buffer.readf64(bBuf, bOff))
			oOff += ELEM_BYTES
			aOff += ELEM_BYTES
			bOff += ELEM_BYTES
		end
		return
	end

	local oBase = out.offset * ELEM_BYTES
	local oRowStep = out.rowStride * ELEM_BYTES
	local oColStep = out.colStride * ELEM_BYTES
	local aBase = a.offset * ELEM_BYTES
	local aRowStep = a.rowStride * ELEM_BYTES
	local aColStep = a.colStride * ELEM_BYTES
	local bBase = b.offset * ELEM_BYTES
	local bRowStep = b.rowStride * ELEM_BYTES
	local bColStep = b.colStride * ELEM_BYTES

	for r = 0, rows - 1 do
		local oOff = oBase + r * oRowStep
		local aOff = aBase + r * aRowStep
		local bOff = bBase + r * bRowStep
		for _ = 0, cols - 1 do
			buffer.writef64(oBuf, oOff, buffer.readf64(aBuf, aOff) + buffer.readf64(bBuf, bOff))
			oOff += oColStep
			aOff += aColStep
			bOff += bColStep
		end
	end
end

function blas.subInto(out: MatrixView, a: MatrixView, b: MatrixView): ()
	local rows = a.rows
	local cols = a.cols
	local oBuf = out.buf
	local aBuf = a.buf
	local bBuf = b.buf

	if isContiguousView(out) and isContiguousView(a) and isContiguousView(b) then
		local count = rows * cols
		local totalBytes = count * ELEM_BYTES
		local total4Bytes = (count - (count % 4)) * ELEM_BYTES
		local oOff = out.offset * ELEM_BYTES
		local aOff = a.offset * ELEM_BYTES
		local bOff = b.offset * ELEM_BYTES
		local aEnd4 = aOff + total4Bytes
		local aEnd = aOff + totalBytes

		while aOff < aEnd4 do
			buffer.writef64(oBuf, oOff, buffer.readf64(aBuf, aOff) - buffer.readf64(bBuf, bOff))
			buffer.writef64(oBuf, oOff + 8, buffer.readf64(aBuf, aOff + 8) - buffer.readf64(bBuf, bOff + 8))
			buffer.writef64(oBuf, oOff + 16, buffer.readf64(aBuf, aOff + 16) - buffer.readf64(bBuf, bOff + 16))
			buffer.writef64(oBuf, oOff + 24, buffer.readf64(aBuf, aOff + 24) - buffer.readf64(bBuf, bOff + 24))
			oOff += 32
			aOff += 32
			bOff += 32
		end
		while aOff < aEnd do
			buffer.writef64(oBuf, oOff, buffer.readf64(aBuf, aOff) - buffer.readf64(bBuf, bOff))
			oOff += ELEM_BYTES
			aOff += ELEM_BYTES
			bOff += ELEM_BYTES
		end
		return
	end

	local oBase = out.offset * ELEM_BYTES
	local oRowStep = out.rowStride * ELEM_BYTES
	local oColStep = out.colStride * ELEM_BYTES
	local aBase = a.offset * ELEM_BYTES
	local aRowStep = a.rowStride * ELEM_BYTES
	local aColStep = a.colStride * ELEM_BYTES
	local bBase = b.offset * ELEM_BYTES
	local bRowStep = b.rowStride * ELEM_BYTES
	local bColStep = b.colStride * ELEM_BYTES

	for r = 0, rows - 1 do
		local oOff = oBase + r * oRowStep
		local aOff = aBase + r * aRowStep
		local bOff = bBase + r * bRowStep
		for _ = 0, cols - 1 do
			buffer.writef64(oBuf, oOff, buffer.readf64(aBuf, aOff) - buffer.readf64(bBuf, bOff))
			oOff += oColStep
			aOff += aColStep
			bOff += bColStep
		end
	end
end

function blas.scaleInto(out: MatrixView, a: MatrixView, scalar: number): ()
	local rows = a.rows
	local cols = a.cols
	local oBuf = out.buf
	local aBuf = a.buf

	if isContiguousView(out) and isContiguousView(a) then
		local count = rows * cols
		local totalBytes = count * ELEM_BYTES
		local total4Bytes = (count - (count % 4)) * ELEM_BYTES
		local oOff = out.offset * ELEM_BYTES
		local aOff = a.offset * ELEM_BYTES
		local aEnd4 = aOff + total4Bytes
		local aEnd = aOff + totalBytes

		while aOff < aEnd4 do
			buffer.writef64(oBuf, oOff, buffer.readf64(aBuf, aOff) * scalar)
			buffer.writef64(oBuf, oOff + 8, buffer.readf64(aBuf, aOff + 8) * scalar)
			buffer.writef64(oBuf, oOff + 16, buffer.readf64(aBuf, aOff + 16) * scalar)
			buffer.writef64(oBuf, oOff + 24, buffer.readf64(aBuf, aOff + 24) * scalar)
			oOff += 32
			aOff += 32
		end
		while aOff < aEnd do
			buffer.writef64(oBuf, oOff, buffer.readf64(aBuf, aOff) * scalar)
			oOff += ELEM_BYTES
			aOff += ELEM_BYTES
		end
		return
	end

	local oBase = out.offset * ELEM_BYTES
	local oRowStep = out.rowStride * ELEM_BYTES
	local oColStep = out.colStride * ELEM_BYTES
	local aBase = a.offset * ELEM_BYTES
	local aRowStep = a.rowStride * ELEM_BYTES
	local aColStep = a.colStride * ELEM_BYTES

	for r = 0, rows - 1 do
		local oOff = oBase + r * oRowStep
		local aOff = aBase + r * aRowStep
		for _ = 0, cols - 1 do
			buffer.writef64(oBuf, oOff, buffer.readf64(aBuf, aOff) * scalar)
			oOff += oColStep
			aOff += aColStep
		end
	end
end

function blas.dot(a: MatrixView, b: MatrixView): number
	local n = a.rows * a.cols
	local aBuf = a.buf
	local aStride = if a.rows == 1 then a.colStride else a.rowStride
	local bBuf = b.buf
	local bStride = if b.rows == 1 then b.colStride else b.rowStride

	if aStride == 1 and bStride == 1 then
		local aOff = a.offset * ELEM_BYTES
		local bOff = b.offset * ELEM_BYTES
		local aEnd4 = aOff + (n - (n % 4)) * ELEM_BYTES
		local aEnd = aOff + n * ELEM_BYTES
		local s0 = 0
		local s1 = 0
		local s2 = 0
		local s3 = 0
		while aOff < aEnd4 do
			s0 += buffer.readf64(aBuf, aOff) * buffer.readf64(bBuf, bOff)
			s1 += buffer.readf64(aBuf, aOff + 8) * buffer.readf64(bBuf, bOff + 8)
			s2 += buffer.readf64(aBuf, aOff + 16) * buffer.readf64(bBuf, bOff + 16)
			s3 += buffer.readf64(aBuf, aOff + 24) * buffer.readf64(bBuf, bOff + 24)
			aOff += 32
			bOff += 32
		end
		local sum = (s0 + s1) + (s2 + s3)
		while aOff < aEnd do
			sum += buffer.readf64(aBuf, aOff) * buffer.readf64(bBuf, bOff)
			aOff += ELEM_BYTES
			bOff += ELEM_BYTES
		end
		return sum
	end

	local aOff = a.offset * ELEM_BYTES
	local bOff = b.offset * ELEM_BYTES
	local aStep = aStride * ELEM_BYTES
	local bStep = bStride * ELEM_BYTES
	local sum = 0
	for _ = 0, n - 1 do
		sum += buffer.readf64(aBuf, aOff) * buffer.readf64(bBuf, bOff)
		aOff += aStep
		bOff += bStep
	end
	return sum
end

function blas.gemmNaiveInto(out: MatrixView, a: MatrixView, b: MatrixView): ()
	local m = a.rows
	local p = a.cols
	local n = b.cols

	local oBuf = out.buf
	local oBase = out.offset * ELEM_BYTES
	local oRowStep = out.rowStride * ELEM_BYTES
	local oColStep = out.colStride * ELEM_BYTES

	local aBuf = a.buf
	local aBase = a.offset * ELEM_BYTES
	local aRowStep = a.rowStride * ELEM_BYTES
	local aColStep = a.colStride * ELEM_BYTES

	local bBuf = b.buf
	local bBase = b.offset * ELEM_BYTES
	local bRowStep = b.rowStride * ELEM_BYTES
	local bColStep = b.colStride * ELEM_BYTES

	for i = 0, m - 1 do
		local aRowByte = aBase + i * aRowStep
		local oOff = oBase + i * oRowStep
		local bColByte = bBase
		for _ = 0, n - 1 do
			local aOff = aRowByte
			local bOff = bColByte
			local sum = 0
			for _ = 0, p - 1 do
				sum += buffer.readf64(aBuf, aOff) * buffer.readf64(bBuf, bOff)
				aOff += aColStep
				bOff += bRowStep
			end
			buffer.writef64(oBuf, oOff, sum)
			oOff += oColStep
			bColByte += bColStep
		end
	end
end

local function packRowMajor(a: MatrixView): (buffer, number)
	if isContiguousView(a) then
		return a.buf, a.offset * ELEM_BYTES
	end

	local m = a.rows
	local p = a.cols
	local pBytes = p * ELEM_BYTES
	local dstBuf = scratch.slot(PACK_SLOT_A, m * pBytes)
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

local function packTransposed(b: MatrixView): (buffer, number)
	local p = b.rows
	local n = b.cols

	-- If b is already column-major contiguous (e.g. transpose of a contiguous matrix),
	-- b[k, j] is already at offset + j * p + k, so no copy is needed.
	if (p <= 1 or b.rowStride == 1) and (n <= 1 or b.colStride == p) then
		return b.buf, b.offset * ELEM_BYTES
	end

	local pBytes = p * ELEM_BYTES
	local btBuf = scratch.slot(PACK_SLOT_BT, n * pBytes)
	local srcBuf = b.buf
	local srcBase = b.offset * ELEM_BYTES
	local rowStep = b.rowStride * ELEM_BYTES
	local colStep = b.colStride * ELEM_BYTES

	-- 16x16 tiled transpose for cache-friendly reads on row-major B
	local TILE = 16
	for k0 = 0, p - 1, TILE do
		local kEnd = math.min(k0 + TILE, p)
		for j0 = 0, n - 1, TILE do
			local jEnd = math.min(j0 + TILE, n)
			for k = k0, kEnd - 1 do
				local srcOff = srcBase + k * rowStep + j0 * colStep
				local dstOff = j0 * pBytes + k * ELEM_BYTES
				for _ = j0, jEnd - 1 do
					buffer.writef64(btBuf, dstOff, buffer.readf64(srcBuf, srcOff))
					srcOff += colStep
					dstOff += pBytes
				end
			end
		end
	end

	return btBuf, 0
end

local function gemm3x3Contiguous(
	oBuf: buffer,
	oBase: number,
	aBuf: buffer,
	aBase: number,
	bBuf: buffer,
	bBase: number
): ()
	local b00 = buffer.readf64(bBuf, bBase)
	local b01 = buffer.readf64(bBuf, bBase + 8)
	local b02 = buffer.readf64(bBuf, bBase + 16)
	local b10 = buffer.readf64(bBuf, bBase + 24)
	local b11 = buffer.readf64(bBuf, bBase + 32)
	local b12 = buffer.readf64(bBuf, bBase + 40)
	local b20 = buffer.readf64(bBuf, bBase + 48)
	local b21 = buffer.readf64(bBuf, bBase + 56)
	local b22 = buffer.readf64(bBuf, bBase + 64)

	local a0 = buffer.readf64(aBuf, aBase)
	local a1 = buffer.readf64(aBuf, aBase + 8)
	local a2 = buffer.readf64(aBuf, aBase + 16)
	buffer.writef64(oBuf, oBase, a0 * b00 + a1 * b10 + a2 * b20)
	buffer.writef64(oBuf, oBase + 8, a0 * b01 + a1 * b11 + a2 * b21)
	buffer.writef64(oBuf, oBase + 16, a0 * b02 + a1 * b12 + a2 * b22)

	a0 = buffer.readf64(aBuf, aBase + 24)
	a1 = buffer.readf64(aBuf, aBase + 32)
	a2 = buffer.readf64(aBuf, aBase + 40)
	buffer.writef64(oBuf, oBase + 24, a0 * b00 + a1 * b10 + a2 * b20)
	buffer.writef64(oBuf, oBase + 32, a0 * b01 + a1 * b11 + a2 * b21)
	buffer.writef64(oBuf, oBase + 40, a0 * b02 + a1 * b12 + a2 * b22)

	a0 = buffer.readf64(aBuf, aBase + 48)
	a1 = buffer.readf64(aBuf, aBase + 56)
	a2 = buffer.readf64(aBuf, aBase + 64)
	buffer.writef64(oBuf, oBase + 48, a0 * b00 + a1 * b10 + a2 * b20)
	buffer.writef64(oBuf, oBase + 56, a0 * b01 + a1 * b11 + a2 * b21)
	buffer.writef64(oBuf, oBase + 64, a0 * b02 + a1 * b12 + a2 * b22)
end

local function gemm4x4Contiguous(
	oBuf: buffer,
	oBase: number,
	aBuf: buffer,
	aBase: number,
	bBuf: buffer,
	bBase: number
): ()
	local b00 = buffer.readf64(bBuf, bBase)
	local b01 = buffer.readf64(bBuf, bBase + 8)
	local b02 = buffer.readf64(bBuf, bBase + 16)
	local b03 = buffer.readf64(bBuf, bBase + 24)
	local b10 = buffer.readf64(bBuf, bBase + 32)
	local b11 = buffer.readf64(bBuf, bBase + 40)
	local b12 = buffer.readf64(bBuf, bBase + 48)
	local b13 = buffer.readf64(bBuf, bBase + 56)
	local b20 = buffer.readf64(bBuf, bBase + 64)
	local b21 = buffer.readf64(bBuf, bBase + 72)
	local b22 = buffer.readf64(bBuf, bBase + 80)
	local b23 = buffer.readf64(bBuf, bBase + 88)
	local b30 = buffer.readf64(bBuf, bBase + 96)
	local b31 = buffer.readf64(bBuf, bBase + 104)
	local b32 = buffer.readf64(bBuf, bBase + 112)
	local b33 = buffer.readf64(bBuf, bBase + 120)

	local a0 = buffer.readf64(aBuf, aBase)
	local a1 = buffer.readf64(aBuf, aBase + 8)
	local a2 = buffer.readf64(aBuf, aBase + 16)
	local a3 = buffer.readf64(aBuf, aBase + 24)
	buffer.writef64(oBuf, oBase, a0 * b00 + a1 * b10 + a2 * b20 + a3 * b30)
	buffer.writef64(oBuf, oBase + 8, a0 * b01 + a1 * b11 + a2 * b21 + a3 * b31)
	buffer.writef64(oBuf, oBase + 16, a0 * b02 + a1 * b12 + a2 * b22 + a3 * b32)
	buffer.writef64(oBuf, oBase + 24, a0 * b03 + a1 * b13 + a2 * b23 + a3 * b33)

	a0 = buffer.readf64(aBuf, aBase + 32)
	a1 = buffer.readf64(aBuf, aBase + 40)
	a2 = buffer.readf64(aBuf, aBase + 48)
	a3 = buffer.readf64(aBuf, aBase + 56)
	buffer.writef64(oBuf, oBase + 32, a0 * b00 + a1 * b10 + a2 * b20 + a3 * b30)
	buffer.writef64(oBuf, oBase + 40, a0 * b01 + a1 * b11 + a2 * b21 + a3 * b31)
	buffer.writef64(oBuf, oBase + 48, a0 * b02 + a1 * b12 + a2 * b22 + a3 * b32)
	buffer.writef64(oBuf, oBase + 56, a0 * b03 + a1 * b13 + a2 * b23 + a3 * b33)

	a0 = buffer.readf64(aBuf, aBase + 64)
	a1 = buffer.readf64(aBuf, aBase + 72)
	a2 = buffer.readf64(aBuf, aBase + 80)
	a3 = buffer.readf64(aBuf, aBase + 88)
	buffer.writef64(oBuf, oBase + 64, a0 * b00 + a1 * b10 + a2 * b20 + a3 * b30)
	buffer.writef64(oBuf, oBase + 72, a0 * b01 + a1 * b11 + a2 * b21 + a3 * b31)
	buffer.writef64(oBuf, oBase + 80, a0 * b02 + a1 * b12 + a2 * b22 + a3 * b32)
	buffer.writef64(oBuf, oBase + 88, a0 * b03 + a1 * b13 + a2 * b23 + a3 * b33)

	a0 = buffer.readf64(aBuf, aBase + 96)
	a1 = buffer.readf64(aBuf, aBase + 104)
	a2 = buffer.readf64(aBuf, aBase + 112)
	a3 = buffer.readf64(aBuf, aBase + 120)
	buffer.writef64(oBuf, oBase + 96, a0 * b00 + a1 * b10 + a2 * b20 + a3 * b30)
	buffer.writef64(oBuf, oBase + 104, a0 * b01 + a1 * b11 + a2 * b21 + a3 * b31)
	buffer.writef64(oBuf, oBase + 112, a0 * b02 + a1 * b12 + a2 * b22 + a3 * b32)
	buffer.writef64(oBuf, oBase + 120, a0 * b03 + a1 * b13 + a2 * b23 + a3 * b33)
end


local function storeRow16(
	oBuf: buffer,
	oRow: number,
	oColStep: number,
	outContiguous: boolean,
	isFirst: boolean,
	s0: number,
	s1: number,
	s2: number,
	s3: number,
	s4: number,
	s5: number,
	s6: number,
	s7: number,
	s8: number,
	s9: number,
	s10: number,
	s11: number,
	s12: number,
	s13: number,
	s14: number,
	s15: number
): ()
	if outContiguous then
		if isFirst then
			buffer.writef64(oBuf, oRow, s0)
			buffer.writef64(oBuf, oRow + 8, s1)
			buffer.writef64(oBuf, oRow + 16, s2)
			buffer.writef64(oBuf, oRow + 24, s3)
			buffer.writef64(oBuf, oRow + 32, s4)
			buffer.writef64(oBuf, oRow + 40, s5)
			buffer.writef64(oBuf, oRow + 48, s6)
			buffer.writef64(oBuf, oRow + 56, s7)
			buffer.writef64(oBuf, oRow + 64, s8)
			buffer.writef64(oBuf, oRow + 72, s9)
			buffer.writef64(oBuf, oRow + 80, s10)
			buffer.writef64(oBuf, oRow + 88, s11)
			buffer.writef64(oBuf, oRow + 96, s12)
			buffer.writef64(oBuf, oRow + 104, s13)
			buffer.writef64(oBuf, oRow + 112, s14)
			buffer.writef64(oBuf, oRow + 120, s15)
		else
			buffer.writef64(oBuf, oRow, buffer.readf64(oBuf, oRow) + s0)
			buffer.writef64(oBuf, oRow + 8, buffer.readf64(oBuf, oRow + 8) + s1)
			buffer.writef64(oBuf, oRow + 16, buffer.readf64(oBuf, oRow + 16) + s2)
			buffer.writef64(oBuf, oRow + 24, buffer.readf64(oBuf, oRow + 24) + s3)
			buffer.writef64(oBuf, oRow + 32, buffer.readf64(oBuf, oRow + 32) + s4)
			buffer.writef64(oBuf, oRow + 40, buffer.readf64(oBuf, oRow + 40) + s5)
			buffer.writef64(oBuf, oRow + 48, buffer.readf64(oBuf, oRow + 48) + s6)
			buffer.writef64(oBuf, oRow + 56, buffer.readf64(oBuf, oRow + 56) + s7)
			buffer.writef64(oBuf, oRow + 64, buffer.readf64(oBuf, oRow + 64) + s8)
			buffer.writef64(oBuf, oRow + 72, buffer.readf64(oBuf, oRow + 72) + s9)
			buffer.writef64(oBuf, oRow + 80, buffer.readf64(oBuf, oRow + 80) + s10)
			buffer.writef64(oBuf, oRow + 88, buffer.readf64(oBuf, oRow + 88) + s11)
			buffer.writef64(oBuf, oRow + 96, buffer.readf64(oBuf, oRow + 96) + s12)
			buffer.writef64(oBuf, oRow + 104, buffer.readf64(oBuf, oRow + 104) + s13)
			buffer.writef64(oBuf, oRow + 112, buffer.readf64(oBuf, oRow + 112) + s14)
			buffer.writef64(oBuf, oRow + 120, buffer.readf64(oBuf, oRow + 120) + s15)
		end
	else
		local off = oRow
		if isFirst then
			buffer.writef64(oBuf, off, s0); off += oColStep
			buffer.writef64(oBuf, off, s1); off += oColStep
			buffer.writef64(oBuf, off, s2); off += oColStep
			buffer.writef64(oBuf, off, s3); off += oColStep
			buffer.writef64(oBuf, off, s4); off += oColStep
			buffer.writef64(oBuf, off, s5); off += oColStep
			buffer.writef64(oBuf, off, s6); off += oColStep
			buffer.writef64(oBuf, off, s7); off += oColStep
			buffer.writef64(oBuf, off, s8); off += oColStep
			buffer.writef64(oBuf, off, s9); off += oColStep
			buffer.writef64(oBuf, off, s10); off += oColStep
			buffer.writef64(oBuf, off, s11); off += oColStep
			buffer.writef64(oBuf, off, s12); off += oColStep
			buffer.writef64(oBuf, off, s13); off += oColStep
			buffer.writef64(oBuf, off, s14); off += oColStep
			buffer.writef64(oBuf, off, s15)
		else
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s0); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s1); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s2); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s3); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s4); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s5); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s6); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s7); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s8); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s9); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s10); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s11); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s12); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s13); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s14); off += oColStep
			buffer.writef64(oBuf, off, buffer.readf64(oBuf, off) + s15)
		end
	end
end

local function microKernel8x16(
	aBuf: buffer,
	btBuf: buffer,
	r0: number,
	q0: number,
	pBytes: number,
	kBytes: number,
	oBuf: buffer,
	oBase: number,
	oRowStep: number,
	oColStep: number,
	outContiguous: boolean,
	isFirst: boolean
): ()
	local r1 = r0 + pBytes; local r2 = r1 + pBytes; local r3 = r2 + pBytes
	local r4 = r3 + pBytes; local r5 = r4 + pBytes; local r6 = r5 + pBytes; local r7 = r6 + pBytes

	local q1 = q0 + pBytes; local q2 = q1 + pBytes; local q3 = q2 + pBytes; local q4 = q3 + pBytes
	local q5 = q4 + pBytes; local q6 = q5 + pBytes; local q7 = q6 + pBytes; local q8 = q7 + pBytes
	local q9 = q8 + pBytes; local q10 = q9 + pBytes; local q11 = q10 + pBytes; local q12 = q11 + pBytes
	local q13 = q12 + pBytes; local q14 = q13 + pBytes; local q15 = q14 + pBytes

	local s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = 0, 0, 0, 0, 0, 0, 0, 0
	local s0_8, s0_9, s0_10, s0_11, s0_12, s0_13, s0_14, s0_15 = 0, 0, 0, 0, 0, 0, 0, 0
	local s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = 0, 0, 0, 0, 0, 0, 0, 0
	local s1_8, s1_9, s1_10, s1_11, s1_12, s1_13, s1_14, s1_15 = 0, 0, 0, 0, 0, 0, 0, 0
	local s2_0, s2_1, s2_2, s2_3, s2_4, s2_5, s2_6, s2_7 = 0, 0, 0, 0, 0, 0, 0, 0
	local s2_8, s2_9, s2_10, s2_11, s2_12, s2_13, s2_14, s2_15 = 0, 0, 0, 0, 0, 0, 0, 0
	local s3_0, s3_1, s3_2, s3_3, s3_4, s3_5, s3_6, s3_7 = 0, 0, 0, 0, 0, 0, 0, 0
	local s3_8, s3_9, s3_10, s3_11, s3_12, s3_13, s3_14, s3_15 = 0, 0, 0, 0, 0, 0, 0, 0
	local s4_0, s4_1, s4_2, s4_3, s4_4, s4_5, s4_6, s4_7 = 0, 0, 0, 0, 0, 0, 0, 0
	local s4_8, s4_9, s4_10, s4_11, s4_12, s4_13, s4_14, s4_15 = 0, 0, 0, 0, 0, 0, 0, 0
	local s5_0, s5_1, s5_2, s5_3, s5_4, s5_5, s5_6, s5_7 = 0, 0, 0, 0, 0, 0, 0, 0
	local s5_8, s5_9, s5_10, s5_11, s5_12, s5_13, s5_14, s5_15 = 0, 0, 0, 0, 0, 0, 0, 0
	local s6_0, s6_1, s6_2, s6_3, s6_4, s6_5, s6_6, s6_7 = 0, 0, 0, 0, 0, 0, 0, 0
	local s6_8, s6_9, s6_10, s6_11, s6_12, s6_13, s6_14, s6_15 = 0, 0, 0, 0, 0, 0, 0, 0
	local s7_0, s7_1, s7_2, s7_3, s7_4, s7_5, s7_6, s7_7 = 0, 0, 0, 0, 0, 0, 0, 0
	local s7_8, s7_9, s7_10, s7_11, s7_12, s7_13, s7_14, s7_15 = 0, 0, 0, 0, 0, 0, 0, 0

	for kOff = 0, kBytes - 8, 8 do
		local a0 = buffer.readf64(aBuf, r0 + kOff)
		local a1 = buffer.readf64(aBuf, r1 + kOff)
		local a2 = buffer.readf64(aBuf, r2 + kOff)
		local a3 = buffer.readf64(aBuf, r3 + kOff)
		local a4 = buffer.readf64(aBuf, r4 + kOff)
		local a5 = buffer.readf64(aBuf, r5 + kOff)
		local a6 = buffer.readf64(aBuf, r6 + kOff)
		local a7 = buffer.readf64(aBuf, r7 + kOff)

		local b0 = buffer.readf64(btBuf, q0 + kOff)
		local b1 = buffer.readf64(btBuf, q1 + kOff)
		local b2 = buffer.readf64(btBuf, q2 + kOff)
		local b3 = buffer.readf64(btBuf, q3 + kOff)
		local b4 = buffer.readf64(btBuf, q4 + kOff)
		local b5 = buffer.readf64(btBuf, q5 + kOff)
		local b6 = buffer.readf64(btBuf, q6 + kOff)
		local b7 = buffer.readf64(btBuf, q7 + kOff)
		local b8 = buffer.readf64(btBuf, q8 + kOff)
		local b9 = buffer.readf64(btBuf, q9 + kOff)
		local b10 = buffer.readf64(btBuf, q10 + kOff)
		local b11 = buffer.readf64(btBuf, q11 + kOff)
		local b12 = buffer.readf64(btBuf, q12 + kOff)
		local b13 = buffer.readf64(btBuf, q13 + kOff)
		local b14 = buffer.readf64(btBuf, q14 + kOff)
		local b15 = buffer.readf64(btBuf, q15 + kOff)

		s0_0 += a0 * b0; s0_1 += a0 * b1; s0_2 += a0 * b2; s0_3 += a0 * b3
		s0_4 += a0 * b4; s0_5 += a0 * b5; s0_6 += a0 * b6; s0_7 += a0 * b7
		s0_8 += a0 * b8; s0_9 += a0 * b9; s0_10 += a0 * b10; s0_11 += a0 * b11
		s0_12 += a0 * b12; s0_13 += a0 * b13; s0_14 += a0 * b14; s0_15 += a0 * b15

		s1_0 += a1 * b0; s1_1 += a1 * b1; s1_2 += a1 * b2; s1_3 += a1 * b3
		s1_4 += a1 * b4; s1_5 += a1 * b5; s1_6 += a1 * b6; s1_7 += a1 * b7
		s1_8 += a1 * b8; s1_9 += a1 * b9; s1_10 += a1 * b10; s1_11 += a1 * b11
		s1_12 += a1 * b12; s1_13 += a1 * b13; s1_14 += a1 * b14; s1_15 += a1 * b15

		s2_0 += a2 * b0; s2_1 += a2 * b1; s2_2 += a2 * b2; s2_3 += a2 * b3
		s2_4 += a2 * b4; s2_5 += a2 * b5; s2_6 += a2 * b6; s2_7 += a2 * b7
		s2_8 += a2 * b8; s2_9 += a2 * b9; s2_10 += a2 * b10; s2_11 += a2 * b11
		s2_12 += a2 * b12; s2_13 += a2 * b13; s2_14 += a2 * b14; s2_15 += a2 * b15

		s3_0 += a3 * b0; s3_1 += a3 * b1; s3_2 += a3 * b2; s3_3 += a3 * b3
		s3_4 += a3 * b4; s3_5 += a3 * b5; s3_6 += a3 * b6; s3_7 += a3 * b7
		s3_8 += a3 * b8; s3_9 += a3 * b9; s3_10 += a3 * b10; s3_11 += a3 * b11
		s3_12 += a3 * b12; s3_13 += a3 * b13; s3_14 += a3 * b14; s3_15 += a3 * b15

		s4_0 += a4 * b0; s4_1 += a4 * b1; s4_2 += a4 * b2; s4_3 += a4 * b3
		s4_4 += a4 * b4; s4_5 += a4 * b5; s4_6 += a4 * b6; s4_7 += a4 * b7
		s4_8 += a4 * b8; s4_9 += a4 * b9; s4_10 += a4 * b10; s4_11 += a4 * b11
		s4_12 += a4 * b12; s4_13 += a4 * b13; s4_14 += a4 * b14; s4_15 += a4 * b15

		s5_0 += a5 * b0; s5_1 += a5 * b1; s5_2 += a5 * b2; s5_3 += a5 * b3
		s5_4 += a5 * b4; s5_5 += a5 * b5; s5_6 += a5 * b6; s5_7 += a5 * b7
		s5_8 += a5 * b8; s5_9 += a5 * b9; s5_10 += a5 * b10; s5_11 += a5 * b11
		s5_12 += a5 * b12; s5_13 += a5 * b13; s5_14 += a5 * b14; s5_15 += a5 * b15

		s6_0 += a6 * b0; s6_1 += a6 * b1; s6_2 += a6 * b2; s6_3 += a6 * b3
		s6_4 += a6 * b4; s6_5 += a6 * b5; s6_6 += a6 * b6; s6_7 += a6 * b7
		s6_8 += a6 * b8; s6_9 += a6 * b9; s6_10 += a6 * b10; s6_11 += a6 * b11
		s6_12 += a6 * b12; s6_13 += a6 * b13; s6_14 += a6 * b14; s6_15 += a6 * b15

		s7_0 += a7 * b0; s7_1 += a7 * b1; s7_2 += a7 * b2; s7_3 += a7 * b3
		s7_4 += a7 * b4; s7_5 += a7 * b5; s7_6 += a7 * b6; s7_7 += a7 * b7
		s7_8 += a7 * b8; s7_9 += a7 * b9; s7_10 += a7 * b10; s7_11 += a7 * b11
		s7_12 += a7 * b12; s7_13 += a7 * b13; s7_14 += a7 * b14; s7_15 += a7 * b15
	end

	storeRow16(oBuf, oBase, oColStep, outContiguous, isFirst, s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7, s0_8, s0_9, s0_10, s0_11, s0_12, s0_13, s0_14, s0_15)
	storeRow16(oBuf, oBase + oRowStep, oColStep, outContiguous, isFirst, s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7, s1_8, s1_9, s1_10, s1_11, s1_12, s1_13, s1_14, s1_15)
	storeRow16(oBuf, oBase + 2 * oRowStep, oColStep, outContiguous, isFirst, s2_0, s2_1, s2_2, s2_3, s2_4, s2_5, s2_6, s2_7, s2_8, s2_9, s2_10, s2_11, s2_12, s2_13, s2_14, s2_15)
	storeRow16(oBuf, oBase + 3 * oRowStep, oColStep, outContiguous, isFirst, s3_0, s3_1, s3_2, s3_3, s3_4, s3_5, s3_6, s3_7, s3_8, s3_9, s3_10, s3_11, s3_12, s3_13, s3_14, s3_15)
	storeRow16(oBuf, oBase + 4 * oRowStep, oColStep, outContiguous, isFirst, s4_0, s4_1, s4_2, s4_3, s4_4, s4_5, s4_6, s4_7, s4_8, s4_9, s4_10, s4_11, s4_12, s4_13, s4_14, s4_15)
	storeRow16(oBuf, oBase + 5 * oRowStep, oColStep, outContiguous, isFirst, s5_0, s5_1, s5_2, s5_3, s5_4, s5_5, s5_6, s5_7, s5_8, s5_9, s5_10, s5_11, s5_12, s5_13, s5_14, s5_15)
	storeRow16(oBuf, oBase + 6 * oRowStep, oColStep, outContiguous, isFirst, s6_0, s6_1, s6_2, s6_3, s6_4, s6_5, s6_6, s6_7, s6_8, s6_9, s6_10, s6_11, s6_12, s6_13, s6_14, s6_15)
	storeRow16(oBuf, oBase + 7 * oRowStep, oColStep, outContiguous, isFirst, s7_0, s7_1, s7_2, s7_3, s7_4, s7_5, s7_6, s7_7, s7_8, s7_9, s7_10, s7_11, s7_12, s7_13, s7_14, s7_15)
end

local function microKernel4x4(
	aBuf: buffer,
	btBuf: buffer,
	r0: number,
	q0: number,
	pBytes: number,
	kBytes: number,
	oBuf: buffer,
	oBase: number,
	oRowStep: number,
	oColStep: number,
	outContiguous: boolean,
	isFirst: boolean
): ()
	local r1 = r0 + pBytes; local r2 = r1 + pBytes; local r3 = r2 + pBytes
	local q1 = q0 + pBytes; local q2 = q1 + pBytes; local q3 = q2 + pBytes

	local s0_0, s0_1, s0_2, s0_3 = 0, 0, 0, 0
	local s1_0, s1_1, s1_2, s1_3 = 0, 0, 0, 0
	local s2_0, s2_1, s2_2, s2_3 = 0, 0, 0, 0
	local s3_0, s3_1, s3_2, s3_3 = 0, 0, 0, 0

	for kOff = 0, kBytes - 8, 8 do
		local a0 = buffer.readf64(aBuf, r0 + kOff)
		local a1 = buffer.readf64(aBuf, r1 + kOff)
		local a2 = buffer.readf64(aBuf, r2 + kOff)
		local a3 = buffer.readf64(aBuf, r3 + kOff)

		local b0 = buffer.readf64(btBuf, q0 + kOff)
		local b1 = buffer.readf64(btBuf, q1 + kOff)
		local b2 = buffer.readf64(btBuf, q2 + kOff)
		local b3 = buffer.readf64(btBuf, q3 + kOff)

		s0_0 += a0 * b0; s0_1 += a0 * b1; s0_2 += a0 * b2; s0_3 += a0 * b3
		s1_0 += a1 * b0; s1_1 += a1 * b1; s1_2 += a1 * b2; s1_3 += a1 * b3
		s2_0 += a2 * b0; s2_1 += a2 * b1; s2_2 += a2 * b2; s2_3 += a2 * b3
		s3_0 += a3 * b0; s3_1 += a3 * b1; s3_2 += a3 * b2; s3_3 += a3 * b3
	end

	local o0 = oBase
	local o1 = o0 + oRowStep
	local o2 = o1 + oRowStep
	local o3 = o2 + oRowStep

	if outContiguous then
		if isFirst then
			buffer.writef64(oBuf, o0, s0_0); buffer.writef64(oBuf, o0 + 8, s0_1); buffer.writef64(oBuf, o0 + 16, s0_2); buffer.writef64(oBuf, o0 + 24, s0_3)
			buffer.writef64(oBuf, o1, s1_0); buffer.writef64(oBuf, o1 + 8, s1_1); buffer.writef64(oBuf, o1 + 16, s1_2); buffer.writef64(oBuf, o1 + 24, s1_3)
			buffer.writef64(oBuf, o2, s2_0); buffer.writef64(oBuf, o2 + 8, s2_1); buffer.writef64(oBuf, o2 + 16, s2_2); buffer.writef64(oBuf, o2 + 24, s2_3)
			buffer.writef64(oBuf, o3, s3_0); buffer.writef64(oBuf, o3 + 8, s3_1); buffer.writef64(oBuf, o3 + 16, s3_2); buffer.writef64(oBuf, o3 + 24, s3_3)
		else
			buffer.writef64(oBuf, o0, buffer.readf64(oBuf, o0) + s0_0); buffer.writef64(oBuf, o0 + 8, buffer.readf64(oBuf, o0 + 8) + s0_1)
			buffer.writef64(oBuf, o0 + 16, buffer.readf64(oBuf, o0 + 16) + s0_2); buffer.writef64(oBuf, o0 + 24, buffer.readf64(oBuf, o0 + 24) + s0_3)
			buffer.writef64(oBuf, o1, buffer.readf64(oBuf, o1) + s1_0); buffer.writef64(oBuf, o1 + 8, buffer.readf64(oBuf, o1 + 8) + s1_1)
			buffer.writef64(oBuf, o1 + 16, buffer.readf64(oBuf, o1 + 16) + s1_2); buffer.writef64(oBuf, o1 + 24, buffer.readf64(oBuf, o1 + 24) + s1_3)
			buffer.writef64(oBuf, o2, buffer.readf64(oBuf, o2) + s2_0); buffer.writef64(oBuf, o2 + 8, buffer.readf64(oBuf, o2 + 8) + s2_1)
			buffer.writef64(oBuf, o2 + 16, buffer.readf64(oBuf, o2 + 16) + s2_2); buffer.writef64(oBuf, o2 + 24, buffer.readf64(oBuf, o2 + 24) + s2_3)
			buffer.writef64(oBuf, o3, buffer.readf64(oBuf, o3) + s3_0); buffer.writef64(oBuf, o3 + 8, buffer.readf64(oBuf, o3 + 8) + s3_1)
			buffer.writef64(oBuf, o3 + 16, buffer.readf64(oBuf, o3 + 16) + s3_2); buffer.writef64(oBuf, o3 + 24, buffer.readf64(oBuf, o3 + 24) + s3_3)
		end
	else
		local c2 = 2 * oColStep
		local c3 = 3 * oColStep
		if isFirst then
			buffer.writef64(oBuf, o0, s0_0); buffer.writef64(oBuf, o0 + oColStep, s0_1); buffer.writef64(oBuf, o0 + c2, s0_2); buffer.writef64(oBuf, o0 + c3, s0_3)
			buffer.writef64(oBuf, o1, s1_0); buffer.writef64(oBuf, o1 + oColStep, s1_1); buffer.writef64(oBuf, o1 + c2, s1_2); buffer.writef64(oBuf, o1 + c3, s1_3)
			buffer.writef64(oBuf, o2, s2_0); buffer.writef64(oBuf, o2 + oColStep, s2_1); buffer.writef64(oBuf, o2 + c2, s2_2); buffer.writef64(oBuf, o2 + c3, s2_3)
			buffer.writef64(oBuf, o3, s3_0); buffer.writef64(oBuf, o3 + oColStep, s3_1); buffer.writef64(oBuf, o3 + c2, s3_2); buffer.writef64(oBuf, o3 + c3, s3_3)
		else
			buffer.writef64(oBuf, o0, buffer.readf64(oBuf, o0) + s0_0); buffer.writef64(oBuf, o0 + oColStep, buffer.readf64(oBuf, o0 + oColStep) + s0_1)
			buffer.writef64(oBuf, o0 + c2, buffer.readf64(oBuf, o0 + c2) + s0_2); buffer.writef64(oBuf, o0 + c3, buffer.readf64(oBuf, o0 + c3) + s0_3)
			buffer.writef64(oBuf, o1, buffer.readf64(oBuf, o1) + s1_0); buffer.writef64(oBuf, o1 + oColStep, buffer.readf64(oBuf, o1 + oColStep) + s1_1)
			buffer.writef64(oBuf, o1 + c2, buffer.readf64(oBuf, o1 + c2) + s1_2); buffer.writef64(oBuf, o1 + c3, buffer.readf64(oBuf, o1 + c3) + s1_3)
			buffer.writef64(oBuf, o2, buffer.readf64(oBuf, o2) + s2_0); buffer.writef64(oBuf, o2 + oColStep, buffer.readf64(oBuf, o2 + oColStep) + s2_1)
			buffer.writef64(oBuf, o2 + c2, buffer.readf64(oBuf, o2 + c2) + s2_2); buffer.writef64(oBuf, o2 + c3, buffer.readf64(oBuf, o2 + c3) + s2_3)
			buffer.writef64(oBuf, o3, buffer.readf64(oBuf, o3) + s3_0); buffer.writef64(oBuf, o3 + oColStep, buffer.readf64(oBuf, o3 + oColStep) + s3_1)
			buffer.writef64(oBuf, o3 + c2, buffer.readf64(oBuf, o3 + c2) + s3_2); buffer.writef64(oBuf, o3 + c3, buffer.readf64(oBuf, o3 + c3) + s3_3)
		end
	end
end

local function microKernel1x1(
	aBuf: buffer,
	btBuf: buffer,
	rOff: number,
	qOff: number,
	kBytes: number,
	k4Bytes: number,
	oBuf: buffer,
	oOff: number,
	isFirst: boolean
): ()
	local s0, s1, s2, s3 = 0, 0, 0, 0
	local aOff = rOff
	local bOff = qOff
	local aEnd4 = rOff + k4Bytes
	local aEnd = rOff + kBytes

	while aOff < aEnd4 do
		s0 += buffer.readf64(aBuf, aOff) * buffer.readf64(btBuf, bOff)
		s1 += buffer.readf64(aBuf, aOff + 8) * buffer.readf64(btBuf, bOff + 8)
		s2 += buffer.readf64(aBuf, aOff + 16) * buffer.readf64(btBuf, bOff + 16)
		s3 += buffer.readf64(aBuf, aOff + 24) * buffer.readf64(btBuf, bOff + 24)
		aOff += 32
		bOff += 32
	end
	local sum = (s0 + s1) + (s2 + s3)
	while aOff < aEnd do
		sum += buffer.readf64(aBuf, aOff) * buffer.readf64(btBuf, bOff)
		aOff += 8
		bOff += 8
	end

	if isFirst then
		buffer.writef64(oBuf, oOff, sum)
	else
		buffer.writef64(oBuf, oOff, buffer.readf64(oBuf, oOff) + sum)
	end
end

function blas.gemmFastInto(out: MatrixView, a: MatrixView, b: MatrixView): ()
	local m = a.rows
	local p = a.cols
	local n = b.cols

	local oBuf = out.buf
	local outContiguous = isContiguousView(out)

	-- Dedicated branchless fast-paths for small contiguous square matrices
	if outContiguous and isContiguousView(a) and isContiguousView(b) then
		if m == 4 and p == 4 and n == 4 then
			gemm4x4Contiguous(oBuf, out.offset * ELEM_BYTES, a.buf, a.offset * ELEM_BYTES, b.buf, b.offset * ELEM_BYTES)
			return
		elseif m == 3 and p == 3 and n == 3 then
			gemm3x3Contiguous(oBuf, out.offset * ELEM_BYTES, a.buf, a.offset * ELEM_BYTES, b.buf, b.offset * ELEM_BYTES)
			return
		end
	end

	local aBuf, aBaseBytes = packRowMajor(a)
	local btBuf, btBaseBytes = packTransposed(b)

	local pBytes = p * ELEM_BYTES
	local oBaseBytes = out.offset * ELEM_BYTES
	local oRowStep = if outContiguous then n * ELEM_BYTES else out.rowStride * ELEM_BYTES
	local oColStep = if outContiguous then ELEM_BYTES else out.colStride * ELEM_BYTES

	local m8 = m - (m % 8)
	local m4 = m - (m % 4)
	local n16 = n - (n % 16)
	local n4 = n - (n % 4)

	-- L1 cache tiling along the K dimension (KC = 64 => 8*64 + 16*64 = 12 KB working set)
	for k0 = 0, p - 1, KC do
		local kLen = p - k0
		if kLen > KC then
			kLen = KC
		end
		local kBytes = kLen * ELEM_BYTES
		local k4Bytes = (kLen - (kLen % 4)) * ELEM_BYTES
		local kOffBytes = k0 * ELEM_BYTES
		local aTileBase = aBaseBytes + kOffBytes
		local btTileBase = btBaseBytes + kOffBytes
		local isFirst = k0 == 0

		-- 1) Main 8x16 blocks: [0, m8) x [0, n16)
		for i = 0, m8 - 1, 8 do
			local r0 = aTileBase + i * pBytes
			local oRowBase = oBaseBytes + i * oRowStep
			for j = 0, n16 - 1, 16 do
				microKernel8x16(
					aBuf,
					btBuf,
					r0,
					btTileBase + j * pBytes,
					pBytes,
					kBytes,
					oBuf,
					oRowBase + j * oColStep,
					oRowStep,
					oColStep,
					outContiguous,
					isFirst
				)
			end
		end

		-- 2) Right tail 4x4 blocks: [0, m8) x [n16, n4)
		if n4 > n16 then
			for i = 0, m8 - 1, 4 do
				local r0 = aTileBase + i * pBytes
				local oRowBase = oBaseBytes + i * oRowStep
				for j = n16, n4 - 1, 4 do
					microKernel4x4(
						aBuf,
						btBuf,
						r0,
						btTileBase + j * pBytes,
						pBytes,
						kBytes,
						oBuf,
						oRowBase + j * oColStep,
						oRowStep,
						oColStep,
						outContiguous,
						isFirst
					)
				end
			end
		end

		-- 3) Right tail 1x1 strip: [0, m8) x [n4, n)
		if n > n4 then
			for i = 0, m8 - 1 do
				local rOff = aTileBase + i * pBytes
				local oRowBase = oBaseBytes + i * oRowStep
				for j = n4, n - 1 do
					microKernel1x1(aBuf, btBuf, rOff, btTileBase + j * pBytes, kBytes, k4Bytes, oBuf, oRowBase + j * oColStep, isFirst)
				end
			end
		end

		-- 4) Bottom tail 4x4 blocks: [m8, m4) x [0, n4)
		if m4 > m8 then
			local r0 = aTileBase + m8 * pBytes
			local oRowBase = oBaseBytes + m8 * oRowStep
			for j = 0, n4 - 1, 4 do
				microKernel4x4(
					aBuf,
					btBuf,
					r0,
					btTileBase + j * pBytes,
					pBytes,
					kBytes,
					oBuf,
					oRowBase + j * oColStep,
					oRowStep,
					oColStep,
					outContiguous,
					isFirst
				)
			end

			-- 5) Bottom-right 1x1 corner: [m8, m4) x [n4, n)
			if n > n4 then
				for i = m8, m4 - 1 do
					local rOff = aTileBase + i * pBytes
					local oRow = oBaseBytes + i * oRowStep
					for j = n4, n - 1 do
						microKernel1x1(aBuf, btBuf, rOff, btTileBase + j * pBytes, kBytes, k4Bytes, oBuf, oRow + j * oColStep, isFirst)
					end
				end
			end
		end

		-- 6) Bottom tail 1x1 rows: [m4, m) x [0, n)
		if m > m4 then
			for i = m4, m - 1 do
				local rOff = aTileBase + i * pBytes
				local oRow = oBaseBytes + i * oRowStep
				for j = 0, n - 1 do
					microKernel1x1(aBuf, btBuf, rOff, btTileBase + j * pBytes, kBytes, k4Bytes, oBuf, oRow + j * oColStep, isFirst)
				end
			end
		end
	end
end

return blas
