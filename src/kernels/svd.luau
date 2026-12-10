--!strict
--!native

local blas = require("./blas")
local scratch = require("./scratch")

type MatrixView = blas.MatrixView

local ELEM_BYTES = 8
local CONVERGE_EPS = 1e-12
local ZERO_SIGMA_EPS = 1e-14
local MAX_SWEEPS = 100

local svd = {}

-- Compute Euclidean norm of contiguous row in utBuf (n x m)
local function rowNorm(buf: buffer, m: number, rowByte: number): number
	local endOff = rowByte + m * ELEM_BYTES
	local maxAbs = 0
	local off = rowByte
	while off < endOff do
		local av = math.abs(buffer.readf64(buf, off))
		if av > maxAbs then
			maxAbs = av
		end
		off += ELEM_BYTES
	end
	if maxAbs == 0 then
		return 0
	end
	local invMax = 1 / maxAbs
	local sumSq = 0
	off = rowByte
	while off < endOff do
		local scaled = buffer.readf64(buf, off) * invMax
		sumSq += scaled * scaled
		off += ELEM_BYTES
	end
	return maxAbs * math.sqrt(sumSq)
end

-- Complete an orthonormal row `col` in utBuf (n x m) orthogonal to rows 0..col-1
local function fillOrthonormalRow(utBuf: buffer, m: number, col: number): boolean
	local mBytes = m * ELEM_BYTES
	local bestBuf = scratch.acquire(mBytes)
	local candBuf = scratch.acquire(mBytes)

	local bestCand = -1
	local bestNorm = -1

	for e = 0, m - 1 do
		buffer.fill(candBuf, 0, 0, mBytes)
		buffer.writef64(candBuf, e * ELEM_BYTES, 1)

		-- Modified Gram-Schmidt twice for numerical orthogonality
		for _ = 1, 2 do
			for prev = 0, col - 1 do
				local prevBase = prev * mBytes
				local dot = 0
				local cOff = 0
				local pOff = prevBase
				while cOff < mBytes do
					dot += buffer.readf64(utBuf, pOff) * buffer.readf64(candBuf, cOff)
					pOff += ELEM_BYTES
					cOff += ELEM_BYTES
				end
				cOff = 0
				pOff = prevBase
				while cOff < mBytes do
					local cur = buffer.readf64(candBuf, cOff)
					buffer.writef64(candBuf, cOff, cur - dot * buffer.readf64(utBuf, pOff))
					pOff += ELEM_BYTES
					cOff += ELEM_BYTES
				end
			end
		end

		local normSq = 0
		local cOff = 0
		while cOff < mBytes do
			local v = buffer.readf64(candBuf, cOff)
			normSq += v * v
			cOff += ELEM_BYTES
		end
		local norm = math.sqrt(normSq)
		if norm > bestNorm then
			bestNorm = norm
			bestCand = e
			buffer.copy(bestBuf, 0, candBuf, 0, mBytes)
			if norm > 0.5 then
				break
			end
		end
	end

	if bestCand < 0 or bestNorm <= 0 then
		scratch.release(bestBuf)
		scratch.release(candBuf)
		return false
	end

	local invNorm = 1 / bestNorm
	local dstOff = col * mBytes
	local bOff = 0
	while bOff < mBytes do
		buffer.writef64(utBuf, dstOff, buffer.readf64(bestBuf, bOff) * invNorm)
		bOff += ELEM_BYTES
		dstOff += ELEM_BYTES
	end

	scratch.release(bestBuf)
	scratch.release(candBuf)
	return true
end

-- One-Sided Jacobi SVD for m >= n: A = U * diag(S) * V^T
-- Stores U^T (n x m) and V^T (n x n) in scratch so every sweep is 100% row-contiguous.
local function svdTall(a: MatrixView): (buffer, { number }, buffer)
	local m = a.rows
	local n = a.cols
	local mBytes = m * ELEM_BYTES
	local nBytes = n * ELEM_BYTES
	local m4Bytes = (m - (m % 4)) * ELEM_BYTES

	local utBuf = scratch.acquire(n * mBytes)
	local aBuf = a.buf
	local aBaseBytes = a.offset * ELEM_BYTES
	local aRowStep = a.rowStride * ELEM_BYTES
	local aColStep = a.colStride * ELEM_BYTES

	for r = 0, m - 1 do
		local srcOff = aBaseBytes + r * aRowStep
		local dstOff = r * ELEM_BYTES
		for _ = 0, n - 1 do
			local val = buffer.readf64(aBuf, srcOff)
			if val ~= val then
				scratch.release(utBuf)
				error("SVD failed: input matrix contains NaN")
			end
			buffer.writef64(utBuf, dstOff, val)
			srcOff += aColStep
			dstOff += mBytes
		end
	end

	local vtBuf = scratch.acquire(n * nBytes)
	buffer.fill(vtBuf, 0, 0, n * nBytes)
	local diagStep = nBytes + ELEM_BYTES
	local dOff = 0
	for _ = 0, n - 1 do
		buffer.writef64(vtBuf, dOff, 1)
		dOff += diagStep
	end

	-- Hestenes One-Sided Jacobi sweeps on rows of U^T and V^T
	for _ = 1, MAX_SWEEPS do
		local converged = true
		for p = 0, n - 2 do
			local upBase = p * mBytes
			local upEnd4 = upBase + m4Bytes
			local upEnd = upBase + mBytes
			local vpBase = p * nBytes
			local vpEnd = vpBase + nBytes

			for q = p + 1, n - 1 do
				local uqBase = q * mBytes
				local alpha = 0
				local beta = 0
				local gamma = 0

				local pOff = upBase
				local qOff = uqBase
				while pOff < upEnd4 do
					local p0 = buffer.readf64(utBuf, pOff)
					local q0 = buffer.readf64(utBuf, qOff)
					local p1 = buffer.readf64(utBuf, pOff + 8)
					local q1 = buffer.readf64(utBuf, qOff + 8)
					local p2 = buffer.readf64(utBuf, pOff + 16)
					local q2 = buffer.readf64(utBuf, qOff + 16)
					local p3 = buffer.readf64(utBuf, pOff + 24)
					local q3 = buffer.readf64(utBuf, qOff + 24)

					alpha += p0 * q0 + p1 * q1 + p2 * q2 + p3 * q3
					beta += p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3
					gamma += q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
					pOff += 32
					qOff += 32
				end
				while pOff < upEnd do
					local urp = buffer.readf64(utBuf, pOff)
					local urq = buffer.readf64(utBuf, qOff)
					alpha += urp * urq
					beta += urp * urp
					gamma += urq * urq
					pOff += ELEM_BYTES
					qOff += ELEM_BYTES
				end

				local scale = math.sqrt(beta * gamma)
				if scale > 0 and math.abs(alpha) > CONVERGE_EPS * scale then
					converged = false

					local zeta = (gamma - beta) / (2 * alpha)
					local t: number
					if zeta >= 0 then
						t = 1 / (zeta + math.sqrt(1 + zeta * zeta))
					else
						t = -1 / (-zeta + math.sqrt(1 + zeta * zeta))
					end

					local c = 1 / math.sqrt(1 + t * t)
					local s = t * c

					pOff = upBase
					qOff = uqBase
					while pOff < upEnd do
						local urp = buffer.readf64(utBuf, pOff)
						local urq = buffer.readf64(utBuf, qOff)
						buffer.writef64(utBuf, pOff, c * urp - s * urq)
						buffer.writef64(utBuf, qOff, s * urp + c * urq)
						pOff += ELEM_BYTES
						qOff += ELEM_BYTES
					end

					local vpOff = vpBase
					local vqOff = q * nBytes
					while vpOff < vpEnd do
						local vrp = buffer.readf64(vtBuf, vpOff)
						local vrq = buffer.readf64(vtBuf, vqOff)
						buffer.writef64(vtBuf, vpOff, c * vrp - s * vrq)
						buffer.writef64(vtBuf, vqOff, s * vrp + c * vrq)
						vpOff += ELEM_BYTES
						vqOff += ELEM_BYTES
					end
				end
			end
		end

		if converged then
			break
		end
	end

	-- Compute singular values from row norms of U^T
	local sVals: { number } = table.create(n, 0)
	for j = 0, n - 1 do
		sVals[j + 1] = rowNorm(utBuf, m, j * mBytes)
	end

	-- Sort singular values descending and permute rows of U^T and V^T
	for i = 0, n - 2 do
		local maxIdx = i
		local maxVal = sVals[i + 1]
		for j = i + 1, n - 1 do
			if sVals[j + 1] > maxVal then
				maxVal = sVals[j + 1]
				maxIdx = j
			end
		end
		if maxIdx ~= i then
			sVals[i + 1], sVals[maxIdx + 1] = sVals[maxIdx + 1], sVals[i + 1]

			local uiOff = i * mBytes
			local umOff = maxIdx * mBytes
			local uiEnd = uiOff + mBytes
			while uiOff < uiEnd do
				local tmp = buffer.readf64(utBuf, uiOff)
				buffer.writef64(utBuf, uiOff, buffer.readf64(utBuf, umOff))
				buffer.writef64(utBuf, umOff, tmp)
				uiOff += ELEM_BYTES
				umOff += ELEM_BYTES
			end

			local viOff = i * nBytes
			local vmOff = maxIdx * nBytes
			local viEnd = viOff + nBytes
			while viOff < viEnd do
				local tmp = buffer.readf64(vtBuf, viOff)
				buffer.writef64(vtBuf, viOff, buffer.readf64(vtBuf, vmOff))
				buffer.writef64(vtBuf, vmOff, tmp)
				viOff += ELEM_BYTES
				vmOff += ELEM_BYTES
			end
		end
	end

	-- Normalize non-zero rows of U^T; complete orthonormal basis for zero singular values
	local sMax = sVals[1]
	local zeroTol = math.max(ZERO_SIGMA_EPS, sMax * ZERO_SIGMA_EPS)
	for j = 0, n - 1 do
		local sigma = sVals[j + 1]
		if sigma > zeroTol then
			local invSigma = 1 / sigma
			local off = j * mBytes
			local endOff = off + mBytes
			while off < endOff do
				buffer.writef64(utBuf, off, buffer.readf64(utBuf, off) * invSigma)
				off += ELEM_BYTES
			end
		else
			sVals[j + 1] = 0
			if not fillOrthonormalRow(utBuf, m, j) then
				scratch.release(utBuf)
				scratch.release(vtBuf)
				error("SVD failed to complete orthonormal basis for U")
			end
		end
	end

	-- Transpose U^T (n x m) -> U (m x n) and V^T (n x n) -> V (n x n)
	local uBuf = buffer.create(m * nBytes)
	for c = 0, n - 1 do
		local srcOff = c * mBytes
		local dstOff = c * ELEM_BYTES
		for _ = 0, m - 1 do
			buffer.writef64(uBuf, dstOff, buffer.readf64(utBuf, srcOff))
			srcOff += ELEM_BYTES
			dstOff += nBytes
		end
	end

	local vBuf = buffer.create(n * nBytes)
	for c = 0, n - 1 do
		local srcOff = c * nBytes
		local dstOff = c * ELEM_BYTES
		for _ = 0, n - 1 do
			buffer.writef64(vBuf, dstOff, buffer.readf64(vtBuf, srcOff))
			srcOff += ELEM_BYTES
			dstOff += nBytes
		end
	end

	scratch.release(utBuf)
	scratch.release(vtBuf)

	return uBuf, sVals, vBuf
end

-- Reduced SVD for any m x n matrix: A = U * diag(S) * V^T
-- Returns (uBuf [m x k], S [k], vBuf [n x k], k = min(m, n))
function svd.decompose(a: MatrixView): (buffer, { number }, buffer, number)
	if a.rows >= a.cols then
		local uBuf, sVals, vBuf = svdTall(a)
		return uBuf, sVals, vBuf, a.cols
	else
		-- Decompose A^T (n x m) = U' * S * (V')^T => A = V' * S * (U')^T
		local aT: MatrixView = {
			buf = a.buf,
			rows = a.cols,
			cols = a.rows,
			offset = a.offset,
			rowStride = a.colStride,
			colStride = a.rowStride,
		}
		local uPrimeBuf, sVals, vPrimeBuf = svdTall(aT)
		return vPrimeBuf, sVals, uPrimeBuf, a.rows
	end
end

return svd
