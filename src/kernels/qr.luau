--!strict
--!native

local blas = require("./blas")
local scratch = require("./scratch")

type MatrixView = blas.MatrixView

local ELEM_BYTES = 8
local RANK_EPS = 1e-12

type HouseholderData = {
	rBuf: buffer,
	vBuf: buffer,
	betasBuf: buffer,
	m: number,
	n: number,
	k: number,
}

local qr = {}

local function isContiguousView(v: MatrixView): boolean
	return (v.cols <= 1 or v.colStride == 1) and (v.rows <= 1 or v.rowStride == v.cols)
end

local function releaseHouseholder(h: HouseholderData): ()
	scratch.release(h.rBuf)
	scratch.release(h.vBuf)
	scratch.release(h.betasBuf)
end

local function householderDecompose(a: MatrixView): HouseholderData
	local m = a.rows
	local n = a.cols
	local numCols = math.min(m, n)
	local mBytes = m * ELEM_BYTES
	local nBytes = n * ELEM_BYTES
	local totalBytes = m * nBytes

	local rBuf = scratch.acquire(totalBytes)
	local aBuf = a.buf

	if isContiguousView(a) then
		buffer.copy(rBuf, 0, aBuf, a.offset * ELEM_BYTES, totalBytes)
		local off = 0
		while off < totalBytes do
			local val = buffer.readf64(rBuf, off)
			if val ~= val then
				scratch.release(rBuf)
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
					scratch.release(rBuf)
					error("QR factorization failed: input matrix contains NaN")
				end
				buffer.writef64(rBuf, dstOff, val)
				srcOff += aColStep
				dstOff += ELEM_BYTES
			end
		end
	end

	-- Pack Householder vectors contiguously: row p of vBuf (numCols x m) stores v_p[0..m-p-1]
	local vBuf = scratch.acquire(numCols * mBytes)
	local betasBuf = scratch.acquire(numCols * ELEM_BYTES)
	local wBuf = scratch.acquire(nBytes)

	for p = 0, numCols - 1 do
		local ppOff = p * nBytes + p * ELEM_BYTES
		local maxAbs = 0
		local colOff = ppOff
		for _ = p, m - 1 do
			local av = math.abs(buffer.readf64(rBuf, colOff))
			if av > maxAbs then
				maxAbs = av
			end
			colOff += nBytes
		end

		local beta = 0
		local vRowBase = p * mBytes

		if maxAbs > 0 then
			local invMax = 1 / maxAbs
			local sumSq = 0
			colOff = ppOff
			for _ = p, m - 1 do
				local scaled = buffer.readf64(rBuf, colOff) * invMax
				sumSq += scaled * scaled
				colOff += nBytes
			end
			local normX = maxAbs * math.sqrt(sumSq)

			local x0 = buffer.readf64(rBuf, ppOff)
			local sign = if x0 >= 0 then 1 else -1
			local alpha = -sign * normX
			local v0 = x0 - alpha

			buffer.writef64(vBuf, vRowBase, v0)
			local vNormSq = v0 * v0
			local vOff = vRowBase + ELEM_BYTES
			colOff = ppOff + nBytes
			for _ = p + 1, m - 1 do
				local xi = buffer.readf64(rBuf, colOff)
				buffer.writef64(vBuf, vOff, xi)
				vNormSq += xi * xi
				vOff += ELEM_BYTES
				colOff += nBytes
			end

			beta = 2 / vNormSq

			buffer.writef64(rBuf, ppOff, alpha)
			colOff = ppOff + nBytes
			for _ = p + 1, m - 1 do
				buffer.writef64(rBuf, colOff, 0)
				colOff += nBytes
			end

			-- Row-major update: w = v^T * R[p..m-1, p+1..n-1], then R -= (beta * v) * w^T
			local wCols = n - p - 1
			if wCols > 0 then
				local wBytes = wCols * ELEM_BYTES
				buffer.fill(wBuf, 0, 0, wBytes)

				local pNextByte = (p + 1) * ELEM_BYTES
				vOff = vRowBase
				local rRowStart = p * nBytes + pNextByte
				for _ = p, m - 1 do
					local vi = buffer.readf64(vBuf, vOff)
					if vi ~= 0 then
						local rOff = rRowStart
						local wOff = 0
						while wOff < wBytes do
							local cur = buffer.readf64(wBuf, wOff)
							buffer.writef64(wBuf, wOff, cur + vi * buffer.readf64(rBuf, rOff))
							wOff += ELEM_BYTES
							rOff += ELEM_BYTES
						end
					end
					vOff += ELEM_BYTES
					rRowStart += nBytes
				end

				vOff = vRowBase
				rRowStart = p * nBytes + pNextByte
				for _ = p, m - 1 do
					local scale = beta * buffer.readf64(vBuf, vOff)
					if scale ~= 0 then
						local rOff = rRowStart
						local wOff = 0
						while wOff < wBytes do
							local cur = buffer.readf64(rBuf, rOff)
							buffer.writef64(rBuf, rOff, cur - scale * buffer.readf64(wBuf, wOff))
							wOff += ELEM_BYTES
							rOff += ELEM_BYTES
						end
					end
					vOff += ELEM_BYTES
					rRowStart += nBytes
				end
			end
		end

		buffer.writef64(betasBuf, p * ELEM_BYTES, beta)
	end

	scratch.release(wBuf)

	return {
		rBuf = rBuf,
		vBuf = vBuf,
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
	local kBytes = k * ELEM_BYTES

	local qBuf = buffer.create(m * kBytes)
	local diagStep = kBytes + ELEM_BYTES
	local dOff = 0
	for _ = 0, k - 1 do
		buffer.writef64(qBuf, dOff, 1)
		dOff += diagStep
	end

	local vBuf = h.vBuf
	local betasBuf = h.betasBuf
	local wBuf = scratch.acquire(kBytes)

	for p = k - 1, 0, -1 do
		local beta = buffer.readf64(betasBuf, p * ELEM_BYTES)
		if beta ~= 0 then
			local wCols = k - p
			local wBytes = wCols * ELEM_BYTES
			buffer.fill(wBuf, 0, 0, wBytes)

			local vRowBase = p * mBytes
			local pColByte = p * ELEM_BYTES
			local vOff = vRowBase
			local qRowStart = p * kBytes + pColByte
			for _ = p, m - 1 do
				local vi = buffer.readf64(vBuf, vOff)
				if vi ~= 0 then
					local qOff = qRowStart
					local wOff = 0
					while wOff < wBytes do
						local cur = buffer.readf64(wBuf, wOff)
						buffer.writef64(wBuf, wOff, cur + vi * buffer.readf64(qBuf, qOff))
						wOff += ELEM_BYTES
						qOff += ELEM_BYTES
					end
				end
				vOff += ELEM_BYTES
				qRowStart += kBytes
			end

			vOff = vRowBase
			qRowStart = p * kBytes + pColByte
			for _ = p, m - 1 do
				local scale = beta * buffer.readf64(vBuf, vOff)
				if scale ~= 0 then
					local qOff = qRowStart
					local wOff = 0
					while wOff < wBytes do
						local cur = buffer.readf64(qBuf, qOff)
						buffer.writef64(qBuf, qOff, cur - scale * buffer.readf64(wBuf, wOff))
						wOff += ELEM_BYTES
						qOff += ELEM_BYTES
					end
				end
				vOff += ELEM_BYTES
				qRowStart += kBytes
			end
		end
	end

	scratch.release(wBuf)

	local rOutBuf = buffer.create(k * n * ELEM_BYTES)
	buffer.copy(rOutBuf, 0, h.rBuf, 0, k * n * ELEM_BYTES)
	releaseHouseholder(h)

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
	local qtbTotalBytes = m * nrhsBytes

	local qtbBuf = scratch.acquire(qtbTotalBytes)
	local bBuf = b.buf

	if isContiguousView(b) then
		buffer.copy(qtbBuf, 0, bBuf, b.offset * ELEM_BYTES, qtbTotalBytes)
		local off = 0
		while off < qtbTotalBytes do
			local val = buffer.readf64(qtbBuf, off)
			if val ~= val then
				scratch.release(qtbBuf)
				releaseHouseholder(h)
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
					scratch.release(qtbBuf)
					releaseHouseholder(h)
					error("QR lstsq failed: rhs contains NaN")
				end
				buffer.writef64(qtbBuf, dstOff, val)
				srcOff += bColStep
				dstOff += ELEM_BYTES
			end
		end
	end

	local vBuf = h.vBuf
	local betasBuf = h.betasBuf
	local wBuf = scratch.acquire(nrhsBytes)

	for p = 0, n - 1 do
		local beta = buffer.readf64(betasBuf, p * ELEM_BYTES)
		if beta ~= 0 then
			buffer.fill(wBuf, 0, 0, nrhsBytes)
			local vRowBase = p * mBytes
			local vOff = vRowBase
			local qRowStart = p * nrhsBytes
			for _ = p, m - 1 do
				local vi = buffer.readf64(vBuf, vOff)
				if vi ~= 0 then
					local qOff = qRowStart
					local wOff = 0
					while wOff < nrhsBytes do
						local cur = buffer.readf64(wBuf, wOff)
						buffer.writef64(wBuf, wOff, cur + vi * buffer.readf64(qtbBuf, qOff))
						wOff += ELEM_BYTES
						qOff += ELEM_BYTES
					end
				end
				vOff += ELEM_BYTES
				qRowStart += nrhsBytes
			end

			vOff = vRowBase
			qRowStart = p * nrhsBytes
			for _ = p, m - 1 do
				local scale = beta * buffer.readf64(vBuf, vOff)
				if scale ~= 0 then
					local qOff = qRowStart
					local wOff = 0
					while wOff < nrhsBytes do
						local cur = buffer.readf64(qtbBuf, qOff)
						buffer.writef64(qtbBuf, qOff, cur - scale * buffer.readf64(wBuf, wOff))
						wOff += ELEM_BYTES
						qOff += ELEM_BYTES
					end
				end
				vOff += ELEM_BYTES
				qRowStart += nrhsBytes
			end
		end
	end

	scratch.release(wBuf)

	-- Row-oriented back substitution: R[0..n-1, 0..n-1] * x = (Q^T b)[0..n-1]
	local rBuf = h.rBuf
	for i = n - 1, 0, -1 do
		local rRowByte = i * nBytes
		local rii = buffer.readf64(rBuf, rRowByte + i * ELEM_BYTES)
		if math.abs(rii) < RANK_EPS or rii ~= rii then
			scratch.release(qtbBuf)
			releaseHouseholder(h)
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

	scratch.release(qtbBuf)
	releaseHouseholder(h)
end

return qr
