--!strict
--!native

local scratch = require("./scratch")

local ELEM_BYTES = 8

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

local function packRowMajor(a: MatrixView): (buffer, number, boolean)
	if isContiguousView(a) then
		return a.buf, a.offset, false
	end

	local m = a.rows
	local p = a.cols
	local dstBuf = scratch.acquire(m * p * ELEM_BYTES)
	local srcBuf = a.buf
	local srcBase = a.offset * ELEM_BYTES
	local rowStep = a.rowStride * ELEM_BYTES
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

	return dstBuf, 0, true
end

local function packTransposed(b: MatrixView): (buffer, number, boolean)
	local p = b.rows
	local n = b.cols

	-- If b is already column-major contiguous (e.g. transpose of a contiguous matrix),
	-- b[k, j] is already at offset + j * p + k, so no copy is needed.
	if (p <= 1 or b.rowStride == 1) and (n <= 1 or b.colStride == p) then
		return b.buf, b.offset, false
	end

	local pBytes = p * ELEM_BYTES
	local btBuf = scratch.acquire(n * pBytes)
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

	return btBuf, 0, true
end

function blas.gemmFastInto(out: MatrixView, a: MatrixView, b: MatrixView): ()
	local m = a.rows
	local p = a.cols
	local n = b.cols

	local aBuf, aBase, aOwned = packRowMajor(a)
	local btBuf, btBase, btOwned = packTransposed(b)

	local oBuf = out.buf
	local oOffset = out.offset
	local oRowStride = out.rowStride
	local oColStride = out.colStride
	local outContiguous = isContiguousView(out)

	local pBytes = p * ELEM_BYTES
	local p4Bytes = (p - (p % 4)) * ELEM_BYTES
	local aBaseBytes = aBase * ELEM_BYTES
	local btBaseBytes = btBase * ELEM_BYTES

	if outContiguous then
		local oBaseBytes = oOffset * ELEM_BYTES
		local oRowBytes = n * ELEM_BYTES

		for i = 0, m - 1 do
			local aRowByte = aBaseBytes + i * pBytes
			local aEnd4 = aRowByte + p4Bytes
			local aEnd = aRowByte + pBytes
			local oOff = oBaseBytes + i * oRowBytes
			local btColByte = btBaseBytes

			for _ = 0, n - 1 do
				local s0 = 0
				local s1 = 0
				local s2 = 0
				local s3 = 0
				local aOff = aRowByte
				local bOff = btColByte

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

				buffer.writef64(oBuf, oOff, sum)
				oOff += ELEM_BYTES
				btColByte += pBytes
			end
		end
	else
		local oBaseBytes = oOffset * ELEM_BYTES
		local oRowStep = oRowStride * ELEM_BYTES
		local oColStep = oColStride * ELEM_BYTES
		for i = 0, m - 1 do
			local aRowByte = aBaseBytes + i * pBytes
			local aEnd4 = aRowByte + p4Bytes
			local aEnd = aRowByte + pBytes
			local oOff = oBaseBytes + i * oRowStep
			local btColByte = btBaseBytes

			for _ = 0, n - 1 do
				local s0 = 0
				local s1 = 0
				local s2 = 0
				local s3 = 0
				local aOff = aRowByte
				local bOff = btColByte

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

				buffer.writef64(oBuf, oOff, sum)
				oOff += oColStep
				btColByte += pBytes
			end
		end
	end

	if aOwned then
		scratch.release(aBuf)
	end
	if btOwned then
		scratch.release(btBuf)
	end
end

return blas
