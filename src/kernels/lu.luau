--!strict
--!native

local blas = require("./blas")
local scratch = require("./scratch")

type MatrixView = blas.MatrixView

local ELEM_BYTES = 8
local PIVOT_EPS = 1e-12

export type PackedLU = {
	buf: buffer,
	n: number,
	piv: { number },
	sign: number,
}

local lu = {}

local function isContiguousView(v: MatrixView): boolean
	return (v.cols <= 1 or v.colStride == 1) and (v.rows <= 1 or v.rowStride == v.cols)
end

local function factorizeInternal(a: MatrixView, allowSingular: boolean): PackedLU?
	local n = a.rows
	if n ~= a.cols then
		error(string.format("LU factorization requires a square matrix, got (%dx%d)", a.rows, a.cols))
	end

	local nBytes = n * ELEM_BYTES
	local totalBytes = n * nBytes

	-- Clone into a contiguous row-major working buffer (preserves original matrix)
	local workBuf = scratch.acquire(totalBytes)
	local aBuf = a.buf

	if isContiguousView(a) then
		buffer.copy(workBuf, 0, aBuf, a.offset * ELEM_BYTES, totalBytes)
		local off = 0
		while off < totalBytes do
			local val = buffer.readf64(workBuf, off)
			if val ~= val then
				scratch.release(workBuf)
				error("LU factorization failed: input matrix contains NaN")
			end
			off += ELEM_BYTES
		end
	else
		local aBaseBytes = a.offset * ELEM_BYTES
		local aRowStep = a.rowStride * ELEM_BYTES
		local aColStep = a.colStride * ELEM_BYTES
		local dstOff = 0
		for r = 0, n - 1 do
			local srcOff = aBaseBytes + r * aRowStep
			for _ = 0, n - 1 do
				local val = buffer.readf64(aBuf, srcOff)
				if val ~= val then
					scratch.release(workBuf)
					error("LU factorization failed: input matrix contains NaN")
				end
				buffer.writef64(workBuf, dstOff, val)
				srcOff += aColStep
				dstOff += ELEM_BYTES
			end
		end
	end

	local piv: { number } = table.create(n, 0)
	for i = 1, n do
		piv[i] = i
	end
	local sign = 1

	for k = 0, n - 1 do
		local rowKByte = k * nBytes
		local kColByte = k * ELEM_BYTES
		local pivotRow = k
		local colOff = rowKByte + kColByte
		local maxAbs = math.abs(buffer.readf64(workBuf, colOff))
		colOff += nBytes
		for i = k + 1, n - 1 do
			local cand = math.abs(buffer.readf64(workBuf, colOff))
			if cand > maxAbs then
				maxAbs = cand
				pivotRow = i
			end
			colOff += nBytes
		end

		if maxAbs ~= maxAbs then
			scratch.release(workBuf)
			error(string.format("LU factorization failed: NaN pivot at column %d", k + 1))
		end

		if maxAbs < PIVOT_EPS then
			scratch.release(workBuf)
			if allowSingular then
				return nil
			end
			error(
				string.format(
					"LU factorization failed: matrix is singular or nearly singular (pivot %.3e < %.1e at column %d)",
					maxAbs,
					PIVOT_EPS,
					k + 1
				)
			)
		end

		if pivotRow ~= k then
			local offK = rowKByte
			local offP = pivotRow * nBytes
			local endK = rowKByte + nBytes
			while offK < endK do
				local tmp = buffer.readf64(workBuf, offK)
				buffer.writef64(workBuf, offK, buffer.readf64(workBuf, offP))
				buffer.writef64(workBuf, offP, tmp)
				offK += ELEM_BYTES
				offP += ELEM_BYTES
			end
			piv[k + 1], piv[pivotRow + 1] = piv[pivotRow + 1], piv[k + 1]
			sign = -sign
		end

		local pivotVal = buffer.readf64(workBuf, rowKByte + kColByte)
		local invPivot = 1 / pivotVal
		local remCols = n - k - 1
		local rem4Bytes = (remCols - (remCols % 4)) * ELEM_BYTES
		local remBytes = remCols * ELEM_BYTES
		local kNextByte = kColByte + ELEM_BYTES
		local rowKStart = rowKByte + kNextByte

		local rowIByte = rowKByte + nBytes
		for _ = k + 1, n - 1 do
			local ikOff = rowIByte + kColByte
			local factor = buffer.readf64(workBuf, ikOff) * invPivot
			buffer.writef64(workBuf, ikOff, factor)

			local ijOff = rowIByte + kNextByte
			local kjOff = rowKStart
			local ijEnd4 = ijOff + rem4Bytes
			local ijEnd = ijOff + remBytes
			while ijOff < ijEnd4 do
				buffer.writef64(workBuf, ijOff, buffer.readf64(workBuf, ijOff) - factor * buffer.readf64(workBuf, kjOff))
				buffer.writef64(workBuf, ijOff + 8, buffer.readf64(workBuf, ijOff + 8) - factor * buffer.readf64(workBuf, kjOff + 8))
				buffer.writef64(workBuf, ijOff + 16, buffer.readf64(workBuf, ijOff + 16) - factor * buffer.readf64(workBuf, kjOff + 16))
				buffer.writef64(workBuf, ijOff + 24, buffer.readf64(workBuf, ijOff + 24) - factor * buffer.readf64(workBuf, kjOff + 24))
				ijOff += 32
				kjOff += 32
			end
			while ijOff < ijEnd do
				buffer.writef64(workBuf, ijOff, buffer.readf64(workBuf, ijOff) - factor * buffer.readf64(workBuf, kjOff))
				ijOff += ELEM_BYTES
				kjOff += ELEM_BYTES
			end

			rowIByte += nBytes
		end
	end

	return {
		buf = workBuf,
		n = n,
		piv = piv,
		sign = sign,
	}
end

function lu.factorize(a: MatrixView): PackedLU
	local packed = factorizeInternal(a, false)
	assert(packed ~= nil, "LU factorization failed unexpectedly")
	return packed
end

function lu.unpackLU(packed: PackedLU): (buffer, buffer)
	local n = packed.n
	local srcBuf = packed.buf
	local nBytes = n * ELEM_BYTES
	local totalBytes = n * nBytes
	local lBuf = buffer.create(totalBytes)
	local uBuf = buffer.create(totalBytes)

	for r = 0, n - 1 do
		local rowByte = r * nBytes
		local diagByte = rowByte + r * ELEM_BYTES
		buffer.writef64(lBuf, diagByte, 1)
		if r > 0 then
			buffer.copy(lBuf, rowByte, srcBuf, rowByte, r * ELEM_BYTES)
		end
		buffer.copy(uBuf, diagByte, srcBuf, diagByte, (n - r) * ELEM_BYTES)
	end

	return lBuf, uBuf
end

function lu.releasePacked(packed: PackedLU): ()
	scratch.release(packed.buf)
end

function lu.solvePackedInto(out: MatrixView, packed: PackedLU, b: MatrixView): ()
	local n = packed.n
	local nrhs = b.cols
	local luBuf = packed.buf
	local piv = packed.piv
	local nBytes = n * ELEM_BYTES
	local nrhsBytes = nrhs * ELEM_BYTES

	local xBuf = scratch.acquire(n * nrhsBytes)
	local bBuf = b.buf
	local bBaseBytes = b.offset * ELEM_BYTES
	local bRowStep = b.rowStride * ELEM_BYTES
	local bColStep = b.colStride * ELEM_BYTES

	-- 1. Apply row permutation: y = P * b
	local bRowContig = b.cols <= 1 or b.colStride == 1
	if bRowContig then
		for i = 0, n - 1 do
			local srcRowByte = bBaseBytes + (piv[i + 1] - 1) * bRowStep
			buffer.copy(xBuf, i * nrhsBytes, bBuf, srcRowByte, nrhsBytes)
		end
	else
		local dstOff = 0
		for i = 0, n - 1 do
			local srcOff = bBaseBytes + (piv[i + 1] - 1) * bRowStep
			for _ = 0, nrhs - 1 do
				buffer.writef64(xBuf, dstOff, buffer.readf64(bBuf, srcOff))
				srcOff += bColStep
				dstOff += ELEM_BYTES
			end
		end
	end

	-- 2. Forward substitution: L * y = P * b (i-k-rhs row-contiguous)
	for i = 1, n - 1 do
		local luOff = i * nBytes
		local xRowByte = i * nrhsBytes
		local xRowEnd = xRowByte + nrhsBytes
		local xKRowByte = 0
		for _ = 0, i - 1 do
			local lik = buffer.readf64(luBuf, luOff)
			if lik ~= 0 then
				local xIOff = xRowByte
				local xKOff = xKRowByte
				while xIOff < xRowEnd do
					local cur = buffer.readf64(xBuf, xIOff)
					buffer.writef64(xBuf, xIOff, cur - lik * buffer.readf64(xBuf, xKOff))
					xIOff += ELEM_BYTES
					xKOff += ELEM_BYTES
				end
			end
			luOff += ELEM_BYTES
			xKRowByte += nrhsBytes
		end
	end

	-- 3. Back substitution: U * x = y (i-k-rhs row-contiguous)
	for i = n - 1, 0, -1 do
		local luRowByte = i * nBytes
		local xRowByte = i * nrhsBytes
		local xRowEnd = xRowByte + nrhsBytes
		local uii = buffer.readf64(luBuf, luRowByte + i * ELEM_BYTES)

		local luOff = luRowByte + (i + 1) * ELEM_BYTES
		local xKRowByte = (i + 1) * nrhsBytes
		for _ = i + 1, n - 1 do
			local uik = buffer.readf64(luBuf, luOff)
			if uik ~= 0 then
				local xIOff = xRowByte
				local xKOff = xKRowByte
				while xIOff < xRowEnd do
					local cur = buffer.readf64(xBuf, xIOff)
					buffer.writef64(xBuf, xIOff, cur - uik * buffer.readf64(xBuf, xKOff))
					xIOff += ELEM_BYTES
					xKOff += ELEM_BYTES
				end
			end
			luOff += ELEM_BYTES
			xKRowByte += nrhsBytes
		end

		local invUii = 1 / uii
		local xIOff = xRowByte
		while xIOff < xRowEnd do
			buffer.writef64(xBuf, xIOff, buffer.readf64(xBuf, xIOff) * invUii)
			xIOff += ELEM_BYTES
		end
	end

	-- 4. Write contiguous solution into out view
	local oBuf = out.buf
	if isContiguousView(out) then
		buffer.copy(oBuf, out.offset * ELEM_BYTES, xBuf, 0, n * nrhsBytes)
	else
		local oBaseBytes = out.offset * ELEM_BYTES
		local oRowStep = out.rowStride * ELEM_BYTES
		local oColStep = out.colStride * ELEM_BYTES
		local srcOff = 0
		for r = 0, n - 1 do
			local dstOff = oBaseBytes + r * oRowStep
			for _ = 0, nrhs - 1 do
				buffer.writef64(oBuf, dstOff, buffer.readf64(xBuf, srcOff))
				srcOff += ELEM_BYTES
				dstOff += oColStep
			end
		end
	end

	scratch.release(xBuf)
end

function lu.det(a: MatrixView): number
	local packed = factorizeInternal(a, true)
	if packed == nil then
		return 0
	end

	local n = packed.n
	local luBuf = packed.buf
	local prod = packed.sign
	local diagStep = (n + 1) * ELEM_BYTES
	local dOff = 0
	for _ = 0, n - 1 do
		prod *= buffer.readf64(luBuf, dOff)
		dOff += diagStep
	end
	scratch.release(luBuf)
	return prod
end

return lu
