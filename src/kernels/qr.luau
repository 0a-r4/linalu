--!strict
--!native
--!optimize 2

local blas = require("./blas")
local scratch = require("./scratch")

type MatrixView = blas.MatrixView

local ELEM_BYTES = 8
local RANK_EPS = 1e-12

type HouseholderData = {
	rBuf: buffer,
	betasBuf: buffer,
	m: number,
	n: number,
	k: number,
}

local qr = {}

local function isContiguousView(v: MatrixView): boolean
	return (v.cols <= 1 or v.colStride == 1) and (v.rows <= 1 or v.rowStride == v.cols)
end

-- Stores R in upper triangle of rBuf (m x n) and Householder reflector tails v_p[1..m-p-1]
-- in strictly lower triangle of rBuf (v_p[0] = 1 implicit), eliminating separate vBuf allocation.
local function householderDecompose(a: MatrixView): HouseholderData
	local m = a.rows
	local n = a.cols
	local numCols = math.min(m, n)
	local mBytes = m * ELEM_BYTES
	local nBytes = n * ELEM_BYTES
	local totalBytes = m * nBytes

	local rBuf = scratch.slot(35, totalBytes)
	local aBuf = a.buf

	if isContiguousView(a) then
		buffer.copy(rBuf, 0, aBuf, a.offset * ELEM_BYTES, totalBytes)
		local off = 0
		while off < totalBytes do
			local val = buffer.readf64(rBuf, off)
			if val ~= val then
				error("QR factorization failed: input matrix contains NaN")
			end
			off += ELEM_BYTES
		end
	else
		local aBaseBytes = a.offset * ELEM_BYTES
		local aRowStep = a.rowStride * ELEM_BYTES
		local aColStep = a.colStride * ELEM_BYTES
		local dstOff = 0
		for r = 0, m - 1 do
			local srcOff = aBaseBytes + r * aRowStep
			for _ = 0, n - 1 do
				local val = buffer.readf64(aBuf, srcOff)
				if val ~= val then
					error("QR factorization failed: input matrix contains NaN")
				end
				buffer.writef64(rBuf, dstOff, val)
				srcOff += aColStep
				dstOff += ELEM_BYTES
			end
		end
	end

	local betasBuf = scratch.slot(36, numCols * ELEM_BYTES)
	local vTmp = scratch.slot(37, mBytes)
	local wBuf = scratch.slot(38, nBytes)

	for p = 0, numCols - 1 do
		local ppOff = p * nBytes + p * ELEM_BYTES
		local len = m - p
		local maxAbs = 0
		local colOff = ppOff
		for _ = 0, len - 1 do
			local av = math.abs(buffer.readf64(rBuf, colOff))
			if av > maxAbs then
				maxAbs = av
			end
			colOff += nBytes
		end

		local beta = 0
		if maxAbs > 0 then
			local invMax = 1 / maxAbs
			local sumSq = 0
			colOff = ppOff
			for _ = 0, len - 1 do
				local scaled = buffer.readf64(rBuf, colOff) * invMax
				sumSq += scaled * scaled
				colOff += nBytes
			end
			local normX = maxAbs * math.sqrt(sumSq)

			local x0 = buffer.readf64(rBuf, ppOff)
			local alpha = if x0 >= 0 then -normX else normX
			local v0 = x0 - alpha

			buffer.writef64(rBuf, ppOff, alpha)
			if math.abs(v0) > 0 then
				local invV0 = 1 / v0
				buffer.writef64(vTmp, 0, 1)
				local tailNormSq = 0
				local vOff = ELEM_BYTES
				colOff = ppOff + nBytes
				for _ = 1, len - 1 do
					local vi = buffer.readf64(rBuf, colOff) * invV0
					buffer.writef64(rBuf, colOff, vi)
					buffer.writef64(vTmp, vOff, vi)
					tailNormSq += vi * vi
					vOff += ELEM_BYTES
					colOff += nBytes
				end
				beta = 2 / (1 + tailNormSq)

				-- 4-way unrolled row-major update: w = v^T * R, then R -= (beta * v) * w^T
				local wCols = n - p - 1
				if wCols > 0 then
					local wBytes = wCols * ELEM_BYTES
					local w4Bytes = (wCols - (wCols % 4)) * ELEM_BYTES
					buffer.fill(wBuf, 0, 0, wBytes)

					local pNextByte = (p + 1) * ELEM_BYTES
					local rRowStart = p * nBytes + pNextByte
					for r = 0, len - 1 do
						local vi = buffer.readf64(vTmp, r * ELEM_BYTES)
						if vi ~= 0 then
							local rOff = rRowStart
							local wOff = 0
							while wOff < w4Bytes do
								buffer.writef64(wBuf, wOff, buffer.readf64(wBuf, wOff) + vi * buffer.readf64(rBuf, rOff))
								buffer.writef64(wBuf, wOff + 8, buffer.readf64(wBuf, wOff + 8) + vi * buffer.readf64(rBuf, rOff + 8))
								buffer.writef64(wBuf, wOff + 16, buffer.readf64(wBuf, wOff + 16) + vi * buffer.readf64(rBuf, rOff + 16))
								buffer.writef64(wBuf, wOff + 24, buffer.readf64(wBuf, wOff + 24) + vi * buffer.readf64(rBuf, rOff + 24))
								wOff += 32
								rOff += 32
							end
							while wOff < wBytes do
								buffer.writef64(wBuf, wOff, buffer.readf64(wBuf, wOff) + vi * buffer.readf64(rBuf, rOff))
								wOff += ELEM_BYTES
								rOff += ELEM_BYTES
							end
						end
						rRowStart += nBytes
					end

					rRowStart = p * nBytes + pNextByte
					for r = 0, len - 1 do
						local scale = beta * buffer.readf64(vTmp, r * ELEM_BYTES)
						if scale ~= 0 then
							local rOff = rRowStart
							local wOff = 0
							while wOff < w4Bytes do
								buffer.writef64(rBuf, rOff, buffer.readf64(rBuf, rOff) - scale * buffer.readf64(wBuf, wOff))
								buffer.writef64(rBuf, rOff + 8, buffer.readf64(rBuf, rOff + 8) - scale * buffer.readf64(wBuf, wOff + 8))
								buffer.writef64(rBuf, rOff + 16, buffer.readf64(rBuf, rOff + 16) - scale * buffer.readf64(wBuf, wOff + 16))
								buffer.writef64(rBuf, rOff + 24, buffer.readf64(rBuf, rOff + 24) - scale * buffer.readf64(wBuf, wOff + 24))
								wOff += 32
								rOff += 32
							end
							while wOff < wBytes do
								buffer.writef64(rBuf, rOff, buffer.readf64(rBuf, rOff) - scale * buffer.readf64(wBuf, wOff))
								wOff += ELEM_BYTES
								rOff += ELEM_BYTES
							end
						end
						rRowStart += nBytes
					end
				end
			end
		end

		buffer.writef64(betasBuf, p * ELEM_BYTES, beta)
	end

	return {
		rBuf = rBuf,
		betasBuf = betasBuf,
		m = m,
		n = n,
		k = numCols,
	}
end

function qr.factorize(a: MatrixView): (buffer, buffer, number)
	local h = householderDecompose(a)
	local m = h.m
	local n = h.n
	local k = h.k
	local mBytes = m * ELEM_BYTES
	local nBytes = n * ELEM_BYTES
	local kBytes = k * ELEM_BYTES

	local qBuf = buffer.create(m * kBytes)
	local diagStep = kBytes + ELEM_BYTES
	local dOff = 0
	for _ = 0, k - 1 do
		buffer.writef64(qBuf, dOff, 1)
		dOff += diagStep
	end

	local rBuf = h.rBuf
	local betasBuf = h.betasBuf
	local vTmp = scratch.slot(37, mBytes)
	local wBuf = scratch.slot(38, kBytes)

	for p = k - 1, 0, -1 do
		local beta = buffer.readf64(betasBuf, p * ELEM_BYTES)
		if beta ~= 0 then
			local len = m - p
			buffer.writef64(vTmp, 0, 1)
			local colOff = (p + 1) * nBytes + p * ELEM_BYTES
			local vOff = ELEM_BYTES
			for _ = 1, len - 1 do
				buffer.writef64(vTmp, vOff, buffer.readf64(rBuf, colOff))
				vOff += ELEM_BYTES
				colOff += nBytes
			end

			local wCols = k - p
			local wBytes = wCols * ELEM_BYTES
			local w4Bytes = (wCols - (wCols % 4)) * ELEM_BYTES
			buffer.fill(wBuf, 0, 0, wBytes)

			local pColByte = p * ELEM_BYTES
			local qRowStart = p * kBytes + pColByte
			for r = 0, len - 1 do
				local vi = buffer.readf64(vTmp, r * ELEM_BYTES)
				if vi ~= 0 then
					local qOff = qRowStart
					local wOff = 0
					while wOff < w4Bytes do
						buffer.writef64(wBuf, wOff, buffer.readf64(wBuf, wOff) + vi * buffer.readf64(qBuf, qOff))
						buffer.writef64(wBuf, wOff + 8, buffer.readf64(wBuf, wOff + 8) + vi * buffer.readf64(qBuf, qOff + 8))
						buffer.writef64(wBuf, wOff + 16, buffer.readf64(wBuf, wOff + 16) + vi * buffer.readf64(qBuf, qOff + 16))
						buffer.writef64(wBuf, wOff + 24, buffer.readf64(wBuf, wOff + 24) + vi * buffer.readf64(qBuf, qOff + 24))
						wOff += 32
						qOff += 32
					end
					while wOff < wBytes do
						buffer.writef64(wBuf, wOff, buffer.readf64(wBuf, wOff) + vi * buffer.readf64(qBuf, qOff))
						wOff += ELEM_BYTES
						qOff += ELEM_BYTES
					end
				end
				qRowStart += kBytes
			end

			qRowStart = p * kBytes + pColByte
			for r = 0, len - 1 do
				local scale = beta * buffer.readf64(vTmp, r * ELEM_BYTES)
				if scale ~= 0 then
					local qOff = qRowStart
					local wOff = 0
					while wOff < w4Bytes do
						buffer.writef64(qBuf, qOff, buffer.readf64(qBuf, qOff) - scale * buffer.readf64(wBuf, wOff))
						buffer.writef64(qBuf, qOff + 8, buffer.readf64(qBuf, qOff + 8) - scale * buffer.readf64(wBuf, wOff + 8))
						buffer.writef64(qBuf, qOff + 16, buffer.readf64(qBuf, qOff + 16) - scale * buffer.readf64(wBuf, wOff + 16))
						buffer.writef64(qBuf, qOff + 24, buffer.readf64(qBuf, qOff + 24) - scale * buffer.readf64(wBuf, wOff + 24))
						wOff += 32
						qOff += 32
					end
					while wOff < wBytes do
						buffer.writef64(qBuf, qOff, buffer.readf64(qBuf, qOff) - scale * buffer.readf64(wBuf, wOff))
						wOff += ELEM_BYTES
						qOff += ELEM_BYTES
					end
				end
				qRowStart += kBytes
			end
		end
	end

	-- Copy upper triangle R (k x n) only; lower triangle stays 0 from buffer.create
	local rOutBuf = buffer.create(k * nBytes)
	for r = 0, k - 1 do
		local rowOff = r * nBytes + r * ELEM_BYTES
		buffer.copy(rOutBuf, rowOff, rBuf, rowOff, (n - r) * ELEM_BYTES)
	end

	return qBuf, rOutBuf, k
end

function qr.lstsqInto(out: MatrixView, a: MatrixView, b: MatrixView): ()
	local m = a.rows
	local n = a.cols
	if m < n then
		error(
			string.format(
				"QR lstsq requires an overdetermined or square system (rows >= cols), got (%dx%d)",
				m,
				n
			)
		)
	end

	local h = householderDecompose(a)
	local nrhs = b.cols
	local mBytes = m * ELEM_BYTES
	local nBytes = n * ELEM_BYTES
	local nrhsBytes = nrhs * ELEM_BYTES
	local nrhs4Bytes = (nrhs - (nrhs % 4)) * ELEM_BYTES
	local qtbTotalBytes = m * nrhsBytes

	local qtbBuf = scratch.slot(39, qtbTotalBytes)
	local bBuf = b.buf

	if isContiguousView(b) then
		buffer.copy(qtbBuf, 0, bBuf, b.offset * ELEM_BYTES, qtbTotalBytes)
		local off = 0
		while off < qtbTotalBytes do
			local val = buffer.readf64(qtbBuf, off)
			if val ~= val then
				error("QR lstsq failed: rhs contains NaN")
			end
			off += ELEM_BYTES
		end
	else
		local bBaseBytes = b.offset * ELEM_BYTES
		local bRowStep = b.rowStride * ELEM_BYTES
		local bColStep = b.colStride * ELEM_BYTES
		local dstOff = 0
		for r = 0, m - 1 do
			local srcOff = bBaseBytes + r * bRowStep
			for _ = 0, nrhs - 1 do
				local val = buffer.readf64(bBuf, srcOff)
				if val ~= val then
					error("QR lstsq failed: rhs contains NaN")
				end
				buffer.writef64(qtbBuf, dstOff, val)
				srcOff += bColStep
				dstOff += ELEM_BYTES
			end
		end
	end

	local rBuf = h.rBuf
	local betasBuf = h.betasBuf
	local vTmp = scratch.slot(37, mBytes)
	local wBuf = scratch.slot(38, nrhsBytes)

	for p = 0, n - 1 do
		local beta = buffer.readf64(betasBuf, p * ELEM_BYTES)
		if beta ~= 0 then
			local len = m - p
			buffer.writef64(vTmp, 0, 1)
			local colOff = (p + 1) * nBytes + p * ELEM_BYTES
			local vOff = ELEM_BYTES
			for _ = 1, len - 1 do
				buffer.writef64(vTmp, vOff, buffer.readf64(rBuf, colOff))
				vOff += ELEM_BYTES
				colOff += nBytes
			end

			buffer.fill(wBuf, 0, 0, nrhsBytes)
			local qRowStart = p * nrhsBytes
			for r = 0, len - 1 do
				local vi = buffer.readf64(vTmp, r * ELEM_BYTES)
				if vi ~= 0 then
					local qOff = qRowStart
					local wOff = 0
					while wOff < nrhs4Bytes do
						buffer.writef64(wBuf, wOff, buffer.readf64(wBuf, wOff) + vi * buffer.readf64(qtbBuf, qOff))
						buffer.writef64(wBuf, wOff + 8, buffer.readf64(wBuf, wOff + 8) + vi * buffer.readf64(qtbBuf, qOff + 8))
						buffer.writef64(wBuf, wOff + 16, buffer.readf64(wBuf, wOff + 16) + vi * buffer.readf64(qtbBuf, qOff + 16))
						buffer.writef64(wBuf, wOff + 24, buffer.readf64(wBuf, wOff + 24) + vi * buffer.readf64(qtbBuf, qOff + 24))
						wOff += 32
						qOff += 32
					end
					while wOff < nrhsBytes do
						buffer.writef64(wBuf, wOff, buffer.readf64(wBuf, wOff) + vi * buffer.readf64(qtbBuf, qOff))
						wOff += ELEM_BYTES
						qOff += ELEM_BYTES
					end
				end
				qRowStart += nrhsBytes
			end

			qRowStart = p * nrhsBytes
			for r = 0, len - 1 do
				local scale = beta * buffer.readf64(vTmp, r * ELEM_BYTES)
				if scale ~= 0 then
					local qOff = qRowStart
					local wOff = 0
					while wOff < nrhs4Bytes do
						buffer.writef64(qtbBuf, qOff, buffer.readf64(qtbBuf, qOff) - scale * buffer.readf64(wBuf, wOff))
						buffer.writef64(qtbBuf, qOff + 8, buffer.readf64(qtbBuf, qOff + 8) - scale * buffer.readf64(wBuf, wOff + 8))
						buffer.writef64(qtbBuf, qOff + 16, buffer.readf64(qtbBuf, qOff + 16) - scale * buffer.readf64(wBuf, wOff + 16))
						buffer.writef64(qtbBuf, qOff + 24, buffer.readf64(qtbBuf, qOff + 24) - scale * buffer.readf64(wBuf, wOff + 24))
						wOff += 32
						qOff += 32
					end
					while wOff < nrhsBytes do
						buffer.writef64(qtbBuf, qOff, buffer.readf64(qtbBuf, qOff) - scale * buffer.readf64(wBuf, wOff))
						wOff += ELEM_BYTES
						qOff += ELEM_BYTES
					end
				end
				qRowStart += nrhsBytes
			end
		end
	end

	-- Row-oriented back substitution: R[0..n-1, 0..n-1] * x = (Q^T b)[0..n-1]
	for i = n - 1, 0, -1 do
		local rRowByte = i * nBytes
		local rii = buffer.readf64(rBuf, rRowByte + i * ELEM_BYTES)
		if math.abs(rii) < RANK_EPS or rii ~= rii then
			error(
				string.format(
					"QR lstsq failed: matrix is rank-deficient (|R(%d,%d)| = %.3e < %.1e)",
					i + 1,
					i + 1,
					math.abs(rii),
					RANK_EPS
				)
			)
		end

		local xRowByte = i * nrhsBytes
		local xRowEnd = xRowByte + nrhsBytes
		local rOff = rRowByte + (i + 1) * ELEM_BYTES
		local xJRowByte = (i + 1) * nrhsBytes
		for _ = i + 1, n - 1 do
			local rij = buffer.readf64(rBuf, rOff)
			if rij ~= 0 then
				local xIOff = xRowByte
				local xJOff = xJRowByte
				while xIOff < xRowEnd do
					local cur = buffer.readf64(qtbBuf, xIOff)
					buffer.writef64(qtbBuf, xIOff, cur - rij * buffer.readf64(qtbBuf, xJOff))
					xIOff += ELEM_BYTES
					xJOff += ELEM_BYTES
				end
			end
			rOff += ELEM_BYTES
			xJRowByte += nrhsBytes
		end

		local invRii = 1 / rii
		local xIOff = xRowByte
		while xIOff < xRowEnd do
			buffer.writef64(qtbBuf, xIOff, buffer.readf64(qtbBuf, xIOff) * invRii)
			xIOff += ELEM_BYTES
		end
	end

	-- Write solution x (n x nrhs) into out view
	local oBuf = out.buf
	if isContiguousView(out) then
		buffer.copy(oBuf, out.offset * ELEM_BYTES, qtbBuf, 0, n * nrhsBytes)
	else
		local oBaseBytes = out.offset * ELEM_BYTES
		local oRowStep = out.rowStride * ELEM_BYTES
		local oColStep = out.colStride * ELEM_BYTES
		local srcOff = 0
		for r = 0, n - 1 do
			local dstOff = oBaseBytes + r * oRowStep
			for _ = 0, nrhs - 1 do
				buffer.writef64(oBuf, dstOff, buffer.readf64(qtbBuf, srcOff))
				srcOff += ELEM_BYTES
				dstOff += oColStep
			end
		end
	end
end

return qr
