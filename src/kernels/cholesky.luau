--!strict
--!native

local blas = require("./blas")
local scratch = require("./scratch")

type MatrixView = blas.MatrixView

local ELEM_BYTES = 8
local SYM_EPS = 1e-12
local SPD_EPS = 1e-12

local cholesky = {}

local function isContiguousView(v: MatrixView): boolean
	return (v.cols <= 1 or v.colStride == 1) and (v.rows <= 1 or v.rowStride == v.cols)
end

local function factorizeIntoBuffer(a: MatrixView, lBuf: buffer, releaseOnError: boolean): ()
	local n = a.rows
	if n ~= a.cols then
		if releaseOnError then
			scratch.release(lBuf)
		end
		error(string.format("Cholesky factorization requires a square matrix, got (%dx%d)", a.rows, a.cols))
	end

	local aBuf = a.buf
	local aBaseBytes = a.offset * ELEM_BYTES
	local aRowStep = a.rowStride * ELEM_BYTES
	local aColStep = a.colStride * ELEM_BYTES

	-- Check symmetry and NaN while validating entries (lazy error formatting)
	for i = 0, n - 1 do
		local aDiagOff = aBaseBytes + i * aRowStep + i * aColStep
		local diag = buffer.readf64(aBuf, aDiagOff)
		if diag ~= diag then
			if releaseOnError then
				scratch.release(lBuf)
			end
			error("Cholesky factorization failed: input matrix contains NaN")
		end
		local aijOff = aDiagOff + aColStep
		local ajiOff = aDiagOff + aRowStep
		for j = i + 1, n - 1 do
			local aij = buffer.readf64(aBuf, aijOff)
			local aji = buffer.readf64(aBuf, ajiOff)
			if aij ~= aij or aji ~= aji then
				if releaseOnError then
					scratch.release(lBuf)
				end
				error("Cholesky factorization failed: input matrix contains NaN")
			end
			local tol = SYM_EPS * math.max(1, math.abs(aij), math.abs(aji))
			if math.abs(aij - aji) > tol then
				if releaseOnError then
					scratch.release(lBuf)
				end
				error(
					string.format(
						"Cholesky factorization failed: matrix is not symmetric at (%d,%d) vs (%d,%d) (%.6g ~= %.6g)",
						i + 1,
						j + 1,
						j + 1,
						i + 1,
						aij,
						aji
					)
				)
			end
			aijOff += aColStep
			ajiOff += aRowStep
		end
	end

	-- Compute lower triangular L such that A = L * L^T
	local nBytes = n * ELEM_BYTES
	for i = 0, n - 1 do
		local lRowIByte = i * nBytes
		local aOff = aBaseBytes + i * aRowStep
		for j = 0, i do
			local lRowJByte = j * nBytes
			local sum = buffer.readf64(aBuf, aOff)
			aOff += aColStep

			local j4Bytes = (j - (j % 4)) * ELEM_BYTES
			local jBytes = j * ELEM_BYTES
			local liOff = lRowIByte
			local ljOff = lRowJByte
			local liEnd4 = lRowIByte + j4Bytes
			local liEnd = lRowIByte + jBytes

			local s0 = 0
			local s1 = 0
			local s2 = 0
			local s3 = 0
			while liOff < liEnd4 do
				s0 += buffer.readf64(lBuf, liOff) * buffer.readf64(lBuf, ljOff)
				s1 += buffer.readf64(lBuf, liOff + 8) * buffer.readf64(lBuf, ljOff + 8)
				s2 += buffer.readf64(lBuf, liOff + 16) * buffer.readf64(lBuf, ljOff + 16)
				s3 += buffer.readf64(lBuf, liOff + 24) * buffer.readf64(lBuf, ljOff + 24)
				liOff += 32
				ljOff += 32
			end
			sum -= (s0 + s1) + (s2 + s3)
			while liOff < liEnd do
				sum -= buffer.readf64(lBuf, liOff) * buffer.readf64(lBuf, ljOff)
				liOff += ELEM_BYTES
				ljOff += ELEM_BYTES
			end

			if i == j then
				if sum ~= sum or sum < SPD_EPS then
					if releaseOnError then
						scratch.release(lBuf)
					end
					error(
						string.format(
							"Cholesky factorization failed: matrix is not positive definite (pivot %.3e < %.1e at row %d)",
							sum,
							SPD_EPS,
							i + 1
						)
					)
				end
				buffer.writef64(lBuf, lRowIByte + i * ELEM_BYTES, math.sqrt(sum))
			else
				local ljj = buffer.readf64(lBuf, lRowJByte + j * ELEM_BYTES)
				buffer.writef64(lBuf, lRowIByte + j * ELEM_BYTES, sum / ljj)
			end
		end
	end
end

function cholesky.factorize(a: MatrixView): buffer
	local n = a.rows
	local lBuf = buffer.create(n * n * ELEM_BYTES)
	factorizeIntoBuffer(a, lBuf, false)
	return lBuf
end

function cholesky.solveFromLInto(out: MatrixView, lBuf: buffer, n: number, b: MatrixView): ()
	local nrhs = b.cols
	local nBytes = n * ELEM_BYTES
	local nrhsBytes = nrhs * ELEM_BYTES
	local totalXBytes = n * nrhsBytes
	local xBuf = scratch.acquire(totalXBytes)

	-- Copy b into contiguous xBuf
	local bBuf = b.buf
	if isContiguousView(b) then
		buffer.copy(xBuf, 0, bBuf, b.offset * ELEM_BYTES, totalXBytes)
	else
		local bBaseBytes = b.offset * ELEM_BYTES
		local bRowStep = b.rowStride * ELEM_BYTES
		local bColStep = b.colStride * ELEM_BYTES
		local dstOff = 0
		for r = 0, n - 1 do
			local srcOff = bBaseBytes + r * bRowStep
			for _ = 0, nrhs - 1 do
				buffer.writef64(xBuf, dstOff, buffer.readf64(bBuf, srcOff))
				srcOff += bColStep
				dstOff += ELEM_BYTES
			end
		end
	end

	-- 1. Forward substitution: L * y = b (i-k-rhs row-contiguous)
	for i = 0, n - 1 do
		local lRowByte = i * nBytes
		local xRowByte = i * nrhsBytes
		local xRowEnd = xRowByte + nrhsBytes
		local lOff = lRowByte
		local xKRowByte = 0
		for _ = 0, i - 1 do
			local lik = buffer.readf64(lBuf, lOff)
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
			lOff += ELEM_BYTES
			xKRowByte += nrhsBytes
		end

		local invLii = 1 / buffer.readf64(lBuf, lRowByte + i * ELEM_BYTES)
		local xIOff = xRowByte
		while xIOff < xRowEnd do
			buffer.writef64(xBuf, xIOff, buffer.readf64(xBuf, xIOff) * invLii)
			xIOff += ELEM_BYTES
		end
	end

	-- 2. Back substitution: L^T * x = y (row-oriented axpy: 100% contiguous on both L and x)
	for i = n - 1, 0, -1 do
		local lRowByte = i * nBytes
		local xRowByte = i * nrhsBytes
		local xRowEnd = xRowByte + nrhsBytes
		local invLii = 1 / buffer.readf64(lBuf, lRowByte + i * ELEM_BYTES)

		local xIOff = xRowByte
		while xIOff < xRowEnd do
			buffer.writef64(xBuf, xIOff, buffer.readf64(xBuf, xIOff) * invLii)
			xIOff += ELEM_BYTES
		end

		local lOff = lRowByte
		local xKRowByte = 0
		for _ = 0, i - 1 do
			local lik = buffer.readf64(lBuf, lOff)
			if lik ~= 0 then
				local xKOff = xKRowByte
				local xSrcOff = xRowByte
				while xSrcOff < xRowEnd do
					local cur = buffer.readf64(xBuf, xKOff)
					buffer.writef64(xBuf, xKOff, cur - lik * buffer.readf64(xBuf, xSrcOff))
					xKOff += ELEM_BYTES
					xSrcOff += ELEM_BYTES
				end
			end
			lOff += ELEM_BYTES
			xKRowByte += nrhsBytes
		end
	end

	-- 3. Write result into out view
	local oBuf = out.buf
	if isContiguousView(out) then
		buffer.copy(oBuf, out.offset * ELEM_BYTES, xBuf, 0, totalXBytes)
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

function cholesky.solveInto(out: MatrixView, a: MatrixView, b: MatrixView): ()
	local n = a.rows
	local totalBytes = n * n * ELEM_BYTES
	local lBuf = scratch.acquire(totalBytes)
	buffer.fill(lBuf, 0, 0, totalBytes)
	factorizeIntoBuffer(a, lBuf, true)
	cholesky.solveFromLInto(out, lBuf, n, b)
	scratch.release(lBuf)
end

return cholesky
