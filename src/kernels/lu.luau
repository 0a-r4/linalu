--!strict
--!native
--!optimize 2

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

local function factorizeInternal(a: MatrixView, allowSingular: boolean, ownedBuf: boolean): PackedLU?
	local n = a.rows
	if n ~= a.cols then
		error(string.format("LU factorization requires a square matrix, got (%dx%d)", a.rows, a.cols))
	end

	local nBytes = n * ELEM_BYTES
	local totalBytes = n * nBytes

	-- Clone into a contiguous row-major working buffer (preserves original matrix)
	local workBuf = if ownedBuf then buffer.create(totalBytes) else scratch.acquire(totalBytes)
	local aBuf = a.buf

	if isContiguousView(a) then
		-- Skip separate NaN pre-scan; NaN entries are caught during pivot search
		buffer.copy(workBuf, 0, aBuf, a.offset * ELEM_BYTES, totalBytes)
	else
		local aBaseBytes = a.offset * ELEM_BYTES
		local aRowStep = a.rowStride * ELEM_BYTES
		local aColStep = a.colStride * ELEM_BYTES
		local dstOff = 0
		for r = 0, n - 1 do
			local srcOff = aBaseBytes + r * aRowStep
			for _ = 0, n - 1 do
				buffer.writef64(workBuf, dstOff, buffer.readf64(aBuf, srcOff))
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
		local v0 = buffer.readf64(workBuf, colOff)
		if v0 ~= v0 then
			if not ownedBuf then
				scratch.release(workBuf)
			end
			error(string.format("LU factorization failed: NaN detected at column %d", k + 1))
		end
		local maxAbs = math.abs(v0)
		colOff += nBytes
		for i = k + 1, n - 1 do
			local vi = buffer.readf64(workBuf, colOff)
			if vi ~= vi then
				if not ownedBuf then
					scratch.release(workBuf)
				end
				error(string.format("LU factorization failed: NaN detected at column %d", k + 1))
			end
			local cand = math.abs(vi)
			if cand > maxAbs then
				maxAbs = cand
				pivotRow = i
			end
			colOff += nBytes
		end

		if maxAbs < PIVOT_EPS then
			if not ownedBuf then
				scratch.release(workBuf)
			end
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
	local packed = factorizeInternal(a, false, false)
	assert(packed ~= nil, "LU factorization failed unexpectedly")
	return packed
end

function lu.factorizeOwned(a: MatrixView): PackedLU
	local packed = factorizeInternal(a, false, true)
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

	local xBuf = scratch.slot(32, n * nrhsBytes)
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
end

-- LAPACK dgetri-style matrix inversion from packed LU (does not mutate packed.buf).
-- 1) trti2: invert upper triangular U in-place on workBuf (row-major 4-way unrolled)
-- 2) solve X * L = U^{-1} from right to left (row-major 4-way unrolled dot products)
-- 3) apply inverse column permutation P: A^{-1} = X * P
function lu.invertPacked(packed: PackedLU): buffer
	local n = packed.n
	local nBytes = n * ELEM_BYTES
	local totalBytes = n * nBytes
	local piv = packed.piv

	local workBuf = scratch.slot(40, totalBytes)
	buffer.copy(workBuf, 0, packed.buf, 0, totalBytes)
	local wBuf = scratch.slot(41, nBytes)

	-- 1) trti2: U <- U^{-1} (upper triangle of workBuf)
	for i = n - 1, 0, -1 do
		local rowI = i * nBytes
		local diagOff = rowI + i * ELEM_BYTES
		local invUii = 1 / buffer.readf64(workBuf, diagOff)
		buffer.writef64(workBuf, diagOff, invUii)

		local rem = n - 1 - i
		if rem > 0 then
			local remBytes = rem * ELEM_BYTES
			buffer.fill(wBuf, 0, 0, remBytes)

			for k = i + 1, n - 1 do
				local uik = buffer.readf64(workBuf, rowI + k * ELEM_BYTES)
				if uik ~= 0 then
					local kLen = n - k
					local kBytes = kLen * ELEM_BYTES
					local k4Bytes = (kLen - (kLen % 4)) * ELEM_BYTES
					local uOff = k * nBytes + k * ELEM_BYTES
					local wOff = (k - i - 1) * ELEM_BYTES
					local wEnd4 = wOff + k4Bytes
					local wEnd = wOff + kBytes
					while wOff < wEnd4 do
						buffer.writef64(wBuf, wOff, buffer.readf64(wBuf, wOff) + uik * buffer.readf64(workBuf, uOff))
						buffer.writef64(wBuf, wOff + 8, buffer.readf64(wBuf, wOff + 8) + uik * buffer.readf64(workBuf, uOff + 8))
						buffer.writef64(wBuf, wOff + 16, buffer.readf64(wBuf, wOff + 16) + uik * buffer.readf64(workBuf, uOff + 16))
						buffer.writef64(wBuf, wOff + 24, buffer.readf64(wBuf, wOff + 24) + uik * buffer.readf64(workBuf, uOff + 24))
						wOff += 32
						uOff += 32
					end
					while wOff < wEnd do
						buffer.writef64(wBuf, wOff, buffer.readf64(wBuf, wOff) + uik * buffer.readf64(workBuf, uOff))
						wOff += ELEM_BYTES
						uOff += ELEM_BYTES
					end
				end
			end

			local negInvUii = -invUii
			local dstOff = diagOff + ELEM_BYTES
			local wOff = 0
			while wOff < remBytes do
				buffer.writef64(workBuf, dstOff, negInvUii * buffer.readf64(wBuf, wOff))
				dstOff += ELEM_BYTES
				wOff += ELEM_BYTES
			end
		end
	end

	-- 2) Right-side triangular solve: X * L = U^{-1} (columns j = n-2 down to 0)
	for j = n - 2, 0, -1 do
		local jColByte = j * ELEM_BYTES
		local len = n - 1 - j
		local lenBytes = len * ELEM_BYTES
		local len4Bytes = (len - (len % 4)) * ELEM_BYTES

		-- Copy column j's subdiagonal L[j+1..n-1, j] into contiguous wBuf and zero it in workBuf
		local colOff = (j + 1) * nBytes + jColByte
		local wOff = 0
		for _ = 0, len - 1 do
			buffer.writef64(wBuf, wOff, buffer.readf64(workBuf, colOff))
			buffer.writef64(workBuf, colOff, 0)
			colOff += nBytes
			wOff += ELEM_BYTES
		end

		local jNextByte = jColByte + ELEM_BYTES
		for i = 0, n - 1 do
			local rowI = i * nBytes
			local xOff = rowI + jNextByte
			wOff = 0
			local s0, s1, s2, s3 = 0, 0, 0, 0
			while wOff < len4Bytes do
				s0 += buffer.readf64(workBuf, xOff) * buffer.readf64(wBuf, wOff)
				s1 += buffer.readf64(workBuf, xOff + 8) * buffer.readf64(wBuf, wOff + 8)
				s2 += buffer.readf64(workBuf, xOff + 16) * buffer.readf64(wBuf, wOff + 16)
				s3 += buffer.readf64(workBuf, xOff + 24) * buffer.readf64(wBuf, wOff + 24)
				xOff += 32
				wOff += 32
			end
			local sum = (s0 + s1) + (s2 + s3)
			while wOff < lenBytes do
				sum += buffer.readf64(workBuf, xOff) * buffer.readf64(wBuf, wOff)
				xOff += ELEM_BYTES
				wOff += ELEM_BYTES
			end
			local ijOff = rowI + jColByte
			buffer.writef64(workBuf, ijOff, buffer.readf64(workBuf, ijOff) - sum)
		end
	end

	-- 3) Apply column permutation: A^{-1}[i, piv[j]-1] = X[i, j]
	local invBuf = buffer.create(totalBytes)
	for j = 0, n - 1 do
		local dstColByte = (piv[j + 1] - 1) * ELEM_BYTES
		local srcOff = j * ELEM_BYTES
		local dstOff = dstColByte
		for _ = 0, n - 1 do
			buffer.writef64(invBuf, dstOff, buffer.readf64(workBuf, srcOff))
			srcOff += nBytes
			dstOff += nBytes
		end
	end

	return invBuf
end

local function inv2x2(a: MatrixView): buffer
	local aBuf = a.buf
	local base = a.offset * ELEM_BYTES
	local a00: number, a01: number
	local a10: number, a11: number

	if a.colStride == 1 and a.rowStride == 2 then
		a00 = buffer.readf64(aBuf, base)
		a01 = buffer.readf64(aBuf, base + 8)
		a10 = buffer.readf64(aBuf, base + 16)
		a11 = buffer.readf64(aBuf, base + 24)
	else
		local rs = a.rowStride * ELEM_BYTES
		local cs = a.colStride * ELEM_BYTES
		a00 = buffer.readf64(aBuf, base)
		a01 = buffer.readf64(aBuf, base + cs)
		local r1 = base + rs
		a10 = buffer.readf64(aBuf, r1)
		a11 = buffer.readf64(aBuf, r1 + cs)
	end

	local det = a00 * a11 - a01 * a10
	if not (math.abs(det) > PIVOT_EPS) then
		error(
			string.format(
				"Matrix inversion failed: 2x2 matrix is singular or nearly singular (|det| = %.3e <= %.1e)",
				math.abs(det),
				PIVOT_EPS
			)
		)
	end

	local invDet = 1 / det
	local outBuf = buffer.create(4 * ELEM_BYTES)
	buffer.writef64(outBuf, 0, a11 * invDet)
	buffer.writef64(outBuf, 8, -a01 * invDet)
	buffer.writef64(outBuf, 16, -a10 * invDet)
	buffer.writef64(outBuf, 24, a00 * invDet)
	return outBuf
end

local function inv3x3(a: MatrixView): buffer
	local aBuf = a.buf
	local base = a.offset * ELEM_BYTES
	local a00: number, a01: number, a02: number
	local a10: number, a11: number, a12: number
	local a20: number, a21: number, a22: number

	if a.colStride == 1 and a.rowStride == 3 then
		a00 = buffer.readf64(aBuf, base)
		a01 = buffer.readf64(aBuf, base + 8)
		a02 = buffer.readf64(aBuf, base + 16)
		a10 = buffer.readf64(aBuf, base + 24)
		a11 = buffer.readf64(aBuf, base + 32)
		a12 = buffer.readf64(aBuf, base + 40)
		a20 = buffer.readf64(aBuf, base + 48)
		a21 = buffer.readf64(aBuf, base + 56)
		a22 = buffer.readf64(aBuf, base + 64)
	else
		local rs = a.rowStride * ELEM_BYTES
		local cs = a.colStride * ELEM_BYTES
		local cs2 = cs + cs
		a00 = buffer.readf64(aBuf, base)
		a01 = buffer.readf64(aBuf, base + cs)
		a02 = buffer.readf64(aBuf, base + cs2)
		local r1 = base + rs
		a10 = buffer.readf64(aBuf, r1)
		a11 = buffer.readf64(aBuf, r1 + cs)
		a12 = buffer.readf64(aBuf, r1 + cs2)
		local r2 = r1 + rs
		a20 = buffer.readf64(aBuf, r2)
		a21 = buffer.readf64(aBuf, r2 + cs)
		a22 = buffer.readf64(aBuf, r2 + cs2)
	end

	local c00 = a11 * a22 - a12 * a21
	local c01 = a12 * a20 - a10 * a22
	local c02 = a10 * a21 - a11 * a20
	local det = a00 * c00 + a01 * c01 + a02 * c02

	if not (math.abs(det) > PIVOT_EPS) then
		error(
			string.format(
				"Matrix inversion failed: 3x3 matrix is singular or nearly singular (|det| = %.3e <= %.1e)",
				math.abs(det),
				PIVOT_EPS
			)
		)
	end

	local invDet = 1 / det
	local outBuf = buffer.create(9 * ELEM_BYTES)
	buffer.writef64(outBuf, 0, c00 * invDet)
	buffer.writef64(outBuf, 8, (a02 * a21 - a01 * a22) * invDet)
	buffer.writef64(outBuf, 16, (a01 * a12 - a02 * a11) * invDet)
	buffer.writef64(outBuf, 24, c01 * invDet)
	buffer.writef64(outBuf, 32, (a00 * a22 - a02 * a20) * invDet)
	buffer.writef64(outBuf, 40, (a02 * a10 - a00 * a12) * invDet)
	buffer.writef64(outBuf, 48, c02 * invDet)
	buffer.writef64(outBuf, 56, (a01 * a20 - a00 * a21) * invDet)
	buffer.writef64(outBuf, 64, (a00 * a11 - a01 * a10) * invDet)
	return outBuf
end

local function inv4x4(a: MatrixView): buffer
	local aBuf = a.buf
	local base = a.offset * ELEM_BYTES
	local a00: number, a01: number, a02: number, a03: number
	local a10: number, a11: number, a12: number, a13: number
	local a20: number, a21: number, a22: number, a23: number
	local a30: number, a31: number, a32: number, a33: number

	if a.colStride == 1 and a.rowStride == 4 then
		a00 = buffer.readf64(aBuf, base)
		a01 = buffer.readf64(aBuf, base + 8)
		a02 = buffer.readf64(aBuf, base + 16)
		a03 = buffer.readf64(aBuf, base + 24)
		a10 = buffer.readf64(aBuf, base + 32)
		a11 = buffer.readf64(aBuf, base + 40)
		a12 = buffer.readf64(aBuf, base + 48)
		a13 = buffer.readf64(aBuf, base + 56)
		a20 = buffer.readf64(aBuf, base + 64)
		a21 = buffer.readf64(aBuf, base + 72)
		a22 = buffer.readf64(aBuf, base + 80)
		a23 = buffer.readf64(aBuf, base + 88)
		a30 = buffer.readf64(aBuf, base + 96)
		a31 = buffer.readf64(aBuf, base + 104)
		a32 = buffer.readf64(aBuf, base + 112)
		a33 = buffer.readf64(aBuf, base + 120)
	else
		local rs = a.rowStride * ELEM_BYTES
		local cs = a.colStride * ELEM_BYTES
		local cs2 = cs + cs
		local cs3 = cs2 + cs
		a00 = buffer.readf64(aBuf, base)
		a01 = buffer.readf64(aBuf, base + cs)
		a02 = buffer.readf64(aBuf, base + cs2)
		a03 = buffer.readf64(aBuf, base + cs3)
		local r1 = base + rs
		a10 = buffer.readf64(aBuf, r1)
		a11 = buffer.readf64(aBuf, r1 + cs)
		a12 = buffer.readf64(aBuf, r1 + cs2)
		a13 = buffer.readf64(aBuf, r1 + cs3)
		local r2 = r1 + rs
		a20 = buffer.readf64(aBuf, r2)
		a21 = buffer.readf64(aBuf, r2 + cs)
		a22 = buffer.readf64(aBuf, r2 + cs2)
		a23 = buffer.readf64(aBuf, r2 + cs3)
		local r3 = r2 + rs
		a30 = buffer.readf64(aBuf, r3)
		a31 = buffer.readf64(aBuf, r3 + cs)
		a32 = buffer.readf64(aBuf, r3 + cs2)
		a33 = buffer.readf64(aBuf, r3 + cs3)
	end

	local s0 = a00 * a11 - a10 * a01
	local s1 = a00 * a12 - a10 * a02
	local s2 = a00 * a13 - a10 * a03
	local s3 = a01 * a12 - a11 * a02
	local s4 = a01 * a13 - a11 * a03
	local s5 = a02 * a13 - a12 * a03

	local c5 = a22 * a33 - a32 * a23
	local c4 = a21 * a33 - a31 * a23
	local c3 = a21 * a32 - a31 * a22
	local c2 = a20 * a33 - a30 * a23
	local c1 = a20 * a32 - a30 * a22
	local c0 = a20 * a31 - a30 * a21

	local det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
	if not (math.abs(det) > PIVOT_EPS) then
		error(
			string.format(
				"Matrix inversion failed: 4x4 matrix is singular or nearly singular (|det| = %.3e <= %.1e)",
				math.abs(det),
				PIVOT_EPS
			)
		)
	end

	local invDet = 1 / det
	local outBuf = buffer.create(16 * ELEM_BYTES)
	buffer.writef64(outBuf, 0, (a11 * c5 - a12 * c4 + a13 * c3) * invDet)
	buffer.writef64(outBuf, 8, (-a01 * c5 + a02 * c4 - a03 * c3) * invDet)
	buffer.writef64(outBuf, 16, (a31 * s5 - a32 * s4 + a33 * s3) * invDet)
	buffer.writef64(outBuf, 24, (-a21 * s5 + a22 * s4 - a23 * s3) * invDet)

	buffer.writef64(outBuf, 32, (-a10 * c5 + a12 * c2 - a13 * c1) * invDet)
	buffer.writef64(outBuf, 40, (a00 * c5 - a02 * c2 + a03 * c1) * invDet)
	buffer.writef64(outBuf, 48, (-a30 * s5 + a32 * s2 - a33 * s1) * invDet)
	buffer.writef64(outBuf, 56, (a20 * s5 - a22 * s2 + a23 * s1) * invDet)

	buffer.writef64(outBuf, 64, (a10 * c4 - a11 * c2 + a13 * c0) * invDet)
	buffer.writef64(outBuf, 72, (-a00 * c4 + a01 * c2 - a03 * c0) * invDet)
	buffer.writef64(outBuf, 80, (a30 * s4 - a31 * s2 + a33 * s0) * invDet)
	buffer.writef64(outBuf, 88, (-a20 * s4 + a21 * s2 - a23 * s0) * invDet)

	buffer.writef64(outBuf, 96, (-a10 * c3 + a11 * c1 - a12 * c0) * invDet)
	buffer.writef64(outBuf, 104, (a00 * c3 - a01 * c1 + a02 * c0) * invDet)
	buffer.writef64(outBuf, 112, (-a30 * s3 + a31 * s1 - a32 * s0) * invDet)
	buffer.writef64(outBuf, 120, (a20 * s3 - a21 * s1 + a22 * s0) * invDet)
	return outBuf
end

function lu.inv(a: MatrixView): buffer
	local n = a.rows
	if n == 4 then
		return inv4x4(a)
	elseif n == 3 then
		return inv3x3(a)
	elseif n == 2 then
		return inv2x2(a)
	end
	local packed = lu.factorize(a)
	local invBuf = lu.invertPacked(packed)
	lu.releasePacked(packed)
	return invBuf
end

function lu.detPacked(packed: PackedLU): number
	local n = packed.n
	local luBuf = packed.buf
	local prod = packed.sign
	local diagStep = (n + 1) * ELEM_BYTES
	local dOff = 0
	for _ = 0, n - 1 do
		prod *= buffer.readf64(luBuf, dOff)
		dOff += diagStep
	end
	return prod
end

function lu.det(a: MatrixView): number
	local packed = factorizeInternal(a, true, false)
	if packed == nil then
		return 0
	end
	local prod = lu.detPacked(packed)
	scratch.release(packed.buf)
	return prod
end

return lu
