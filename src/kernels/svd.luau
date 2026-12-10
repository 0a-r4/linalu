--!strict
--!native
--!optimize 2

local blas = require("./blas")
local scratch = require("./scratch")

type MatrixView = blas.MatrixView

local ELEM_BYTES = 8
local CONVERGE_EPS = 1e-12
local ZERO_SIGMA_EPS = 1e-14
local MAX_SWEEPS = 100
local JACOBI_THRESHOLD = 8
local BDSQR_MAX_ITER_FACTOR = 40
local EPS_MACHINE = 2.220446049250313e-16

local svd = {}

local function hypot2(a: number, b: number): number
	local aa = math.abs(a)
	local bb = math.abs(b)
	if aa > bb then
		local r = bb / aa
		return aa * math.sqrt(1 + r * r)
	elseif bb > 0 then
		local r = aa / bb
		return bb * math.sqrt(1 + r * r)
	end
	return 0
end

local function givens(f: number, g: number): (number, number, number)
	if g == 0 then
		return 1, 0, f
	elseif f == 0 then
		if g >= 0 then
			return 0, 1, g
		else
			return 0, -1, -g
		end
	else
		local r = hypot2(f, g)
		return f / r, g / r, r
	end
end

-- Rotate two contiguous rows of a row-major buffer:
-- rowA' = c * rowA + s * rowB
-- rowB' = -s * rowA + c * rowB
local function rotateRows(buf: buffer, rowABase: number, rowBBase: number, lenBytes: number, len4Bytes: number, c: number, s: number): ()
	local offA = rowABase
	local offB = rowBBase
	local end4 = rowABase + len4Bytes
	local endAll = rowABase + lenBytes
	while offA < end4 do
		local a0 = buffer.readf64(buf, offA); local b0 = buffer.readf64(buf, offB)
		local a1 = buffer.readf64(buf, offA + 8); local b1 = buffer.readf64(buf, offB + 8)
		local a2 = buffer.readf64(buf, offA + 16); local b2 = buffer.readf64(buf, offB + 16)
		local a3 = buffer.readf64(buf, offA + 24); local b3 = buffer.readf64(buf, offB + 24)
		buffer.writef64(buf, offA, c * a0 + s * b0)
		buffer.writef64(buf, offB, -s * a0 + c * b0)
		buffer.writef64(buf, offA + 8, c * a1 + s * b1)
		buffer.writef64(buf, offB + 8, -s * a1 + c * b1)
		buffer.writef64(buf, offA + 16, c * a2 + s * b2)
		buffer.writef64(buf, offB + 16, -s * a2 + c * b2)
		buffer.writef64(buf, offA + 24, c * a3 + s * b3)
		buffer.writef64(buf, offB + 24, -s * a3 + c * b3)
		offA += 32
		offB += 32
	end
	while offA < endAll do
		local a0 = buffer.readf64(buf, offA)
		local b0 = buffer.readf64(buf, offB)
		buffer.writef64(buf, offA, c * a0 + s * b0)
		buffer.writef64(buf, offB, -s * a0 + c * b0)
		offA += ELEM_BYTES
		offB += ELEM_BYTES
	end
end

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

-- Householder bidiagonalization (m >= n, row-major, 4-way unrolled)
-- Reduces A (in workBuf, m x n) to upper bidiagonal (dBuf[0..n-1], eBuf[0..n-2]),
-- storing left reflectors below diagonal and right reflectors above superdiagonal.
local function bidiagonalize(
	workBuf: buffer,
	dBuf: buffer,
	eBuf: buffer,
	tauUBuf: buffer,
	tauVBuf: buffer,
	m: number,
	n: number
): ()
	local nBytes = n * ELEM_BYTES
	local vTmp = scratch.slot(21, m * ELEM_BYTES)
	local wTmp = scratch.slot(22, nBytes)

	for k = 0, n - 1 do
		-- 1. Left Householder on column k, rows k..m-1
		local lenU = m - k
		local maxAbs = 0
		local colOff = k * nBytes + k * ELEM_BYTES
		for _ = 0, lenU - 1 do
			local av = math.abs(buffer.readf64(workBuf, colOff))
			if av > maxAbs then
				maxAbs = av
			end
			colOff += nBytes
		end

		local tauU = 0
		if maxAbs > 0 then
			local invMax = 1 / maxAbs
			local sumSq = 0
			colOff = k * nBytes + k * ELEM_BYTES
			for _ = 0, lenU - 1 do
				local sc = buffer.readf64(workBuf, colOff) * invMax
				sumSq += sc * sc
				colOff += nBytes
			end
			local normX = maxAbs * math.sqrt(sumSq)
			local kkOff = k * nBytes + k * ELEM_BYTES
			local x0 = buffer.readf64(workBuf, kkOff)
			local alpha = if x0 >= 0 then -normX else normX
			local v0 = x0 - alpha

			buffer.writef64(dBuf, k * ELEM_BYTES, alpha)
			if math.abs(v0) > 0 then
				local invV0 = 1 / v0
				buffer.writef64(vTmp, 0, 1)
				local tailNormSq = 0
				colOff = kkOff + nBytes
				local vOff = ELEM_BYTES
				for _ = 1, lenU - 1 do
					local vi = buffer.readf64(workBuf, colOff) * invV0
					buffer.writef64(workBuf, colOff, vi)
					buffer.writef64(vTmp, vOff, vi)
					tailNormSq += vi * vi
					colOff += nBytes
					vOff += ELEM_BYTES
				end
				tauU = 2 / (1 + tailNormSq)

				local remCols = n - k - 1
				if remCols > 0 then
					local remBytes = remCols * ELEM_BYTES
					local rem4Bytes = (remCols - (remCols % 4)) * ELEM_BYTES
					buffer.fill(wTmp, 0, 0, remBytes)

					local kNextByte = (k + 1) * ELEM_BYTES
					local rowStart = k * nBytes + kNextByte
					for r = 0, lenU - 1 do
						local vr = buffer.readf64(vTmp, r * ELEM_BYTES)
						if vr ~= 0 then
							local aOff = rowStart
							local wOff = 0
							while wOff < rem4Bytes do
								buffer.writef64(wTmp, wOff, buffer.readf64(wTmp, wOff) + vr * buffer.readf64(workBuf, aOff))
								buffer.writef64(wTmp, wOff + 8, buffer.readf64(wTmp, wOff + 8) + vr * buffer.readf64(workBuf, aOff + 8))
								buffer.writef64(wTmp, wOff + 16, buffer.readf64(wTmp, wOff + 16) + vr * buffer.readf64(workBuf, aOff + 16))
								buffer.writef64(wTmp, wOff + 24, buffer.readf64(wTmp, wOff + 24) + vr * buffer.readf64(workBuf, aOff + 24))
								wOff += 32
								aOff += 32
							end
							while wOff < remBytes do
								buffer.writef64(wTmp, wOff, buffer.readf64(wTmp, wOff) + vr * buffer.readf64(workBuf, aOff))
								wOff += ELEM_BYTES
								aOff += ELEM_BYTES
							end
						end
						rowStart += nBytes
					end

					rowStart = k * nBytes + kNextByte
					for r = 0, lenU - 1 do
						local scale = tauU * buffer.readf64(vTmp, r * ELEM_BYTES)
						if scale ~= 0 then
							local aOff = rowStart
							local wOff = 0
							while wOff < rem4Bytes do
								buffer.writef64(workBuf, aOff, buffer.readf64(workBuf, aOff) - scale * buffer.readf64(wTmp, wOff))
								buffer.writef64(workBuf, aOff + 8, buffer.readf64(workBuf, aOff + 8) - scale * buffer.readf64(wTmp, wOff + 8))
								buffer.writef64(workBuf, aOff + 16, buffer.readf64(workBuf, aOff + 16) - scale * buffer.readf64(wTmp, wOff + 16))
								buffer.writef64(workBuf, aOff + 24, buffer.readf64(workBuf, aOff + 24) - scale * buffer.readf64(wTmp, wOff + 24))
								wOff += 32
								aOff += 32
							end
							while wOff < remBytes do
								buffer.writef64(workBuf, aOff, buffer.readf64(workBuf, aOff) - scale * buffer.readf64(wTmp, wOff))
								wOff += ELEM_BYTES
								aOff += ELEM_BYTES
							end
						end
						rowStart += nBytes
					end
				end
			end
		else
			buffer.writef64(dBuf, k * ELEM_BYTES, 0)
		end
		buffer.writef64(tauUBuf, k * ELEM_BYTES, tauU)

		-- 2. Right Householder on row k, cols k+1..n-1
		if k <= n - 3 then
			local lenV = n - k - 1
			local rowBase = k * nBytes + (k + 1) * ELEM_BYTES
			local rowEnd = rowBase + lenV * ELEM_BYTES
			local maxV = 0
			local off = rowBase
			while off < rowEnd do
				local av = math.abs(buffer.readf64(workBuf, off))
				if av > maxV then
					maxV = av
				end
				off += ELEM_BYTES
			end

			local tauV = 0
			if maxV > 0 then
				local invMax = 1 / maxV
				local sumSq = 0
				off = rowBase
				while off < rowEnd do
					local sc = buffer.readf64(workBuf, off) * invMax
					sumSq += sc * sc
					off += ELEM_BYTES
				end
				local normX = maxV * math.sqrt(sumSq)
				local x0 = buffer.readf64(workBuf, rowBase)
				local alpha = if x0 >= 0 then -normX else normX
				local v0 = x0 - alpha

				buffer.writef64(eBuf, k * ELEM_BYTES, alpha)
				if math.abs(v0) > 0 then
					local invV0 = 1 / v0
					buffer.writef64(workBuf, rowBase, 1)
					local tailNormSq = 0
					off = rowBase + ELEM_BYTES
					while off < rowEnd do
						local vi = buffer.readf64(workBuf, off) * invV0
						buffer.writef64(workBuf, off, vi)
						tailNormSq += vi * vi
						off += ELEM_BYTES
					end
					tauV = 2 / (1 + tailNormSq)

					local lenV4 = lenV - (lenV % 4)
					local colStartByte = (k + 1) * ELEM_BYTES
					for r = k + 1, m - 1 do
						local rStart = r * nBytes + colStartByte
						local aOff = rStart
						local vOff = rowBase
						local d0, d1, d2, d3 = 0, 0, 0, 0
						local c = 0
						while c < lenV4 do
							d0 += buffer.readf64(workBuf, aOff) * buffer.readf64(workBuf, vOff)
							d1 += buffer.readf64(workBuf, aOff + 8) * buffer.readf64(workBuf, vOff + 8)
							d2 += buffer.readf64(workBuf, aOff + 16) * buffer.readf64(workBuf, vOff + 16)
							d3 += buffer.readf64(workBuf, aOff + 24) * buffer.readf64(workBuf, vOff + 24)
							aOff += 32
							vOff += 32
							c += 4
						end
						local dot = (d0 + d1) + (d2 + d3)
						while c < lenV do
							dot += buffer.readf64(workBuf, aOff) * buffer.readf64(workBuf, vOff)
							aOff += ELEM_BYTES
							vOff += ELEM_BYTES
							c += 1
						end

						local scale = tauV * dot
						if scale ~= 0 then
							aOff = rStart
							vOff = rowBase
							c = 0
							while c < lenV4 do
								buffer.writef64(workBuf, aOff, buffer.readf64(workBuf, aOff) - scale * buffer.readf64(workBuf, vOff))
								buffer.writef64(workBuf, aOff + 8, buffer.readf64(workBuf, aOff + 8) - scale * buffer.readf64(workBuf, vOff + 8))
								buffer.writef64(workBuf, aOff + 16, buffer.readf64(workBuf, aOff + 16) - scale * buffer.readf64(workBuf, vOff + 16))
								buffer.writef64(workBuf, aOff + 24, buffer.readf64(workBuf, aOff + 24) - scale * buffer.readf64(workBuf, vOff + 24))
								aOff += 32
								vOff += 32
								c += 4
							end
							while c < lenV do
								buffer.writef64(workBuf, aOff, buffer.readf64(workBuf, aOff) - scale * buffer.readf64(workBuf, vOff))
								aOff += ELEM_BYTES
								vOff += ELEM_BYTES
								c += 1
							end
						end
					end
				end
			else
				buffer.writef64(eBuf, k * ELEM_BYTES, 0)
			end
			buffer.writef64(tauVBuf, k * ELEM_BYTES, tauV)
		elseif k == n - 2 then
			buffer.writef64(eBuf, k * ELEM_BYTES, buffer.readf64(workBuf, k * nBytes + (k + 1) * ELEM_BYTES))
			buffer.writef64(tauVBuf, k * ELEM_BYTES, 0)
		else
			buffer.writef64(eBuf, k * ELEM_BYTES, 0)
			buffer.writef64(tauVBuf, k * ELEM_BYTES, 0)
		end
	end
end

-- Accumulate U^T (n x m) and V^T (n x n) from bidiagonal Householder reflectors (row-contiguous 4-way unrolled)
local function formBidiagUV(
	workBuf: buffer,
	tauUBuf: buffer,
	tauVBuf: buffer,
	utBuf: buffer,
	vtBuf: buffer,
	m: number,
	n: number
): ()
	local mBytes = m * ELEM_BYTES
	local nBytes = n * ELEM_BYTES
	local vTmp = scratch.slot(21, mBytes)

	-- Initialize U^T = I_{n x m}
	buffer.fill(utBuf, 0, 0, n * mBytes)
	local uDiagStep = mBytes + ELEM_BYTES
	local dOff = 0
	for _ = 0, n - 1 do
		buffer.writef64(utBuf, dOff, 1)
		dOff += uDiagStep
	end

	for k = n - 1, 0, -1 do
		local tauU = buffer.readf64(tauUBuf, k * ELEM_BYTES)
		if tauU ~= 0 then
			local lenU = m - k
			local lenU4 = lenU - (lenU % 4)
			buffer.writef64(vTmp, 0, 1)
			local colOff = (k + 1) * nBytes + k * ELEM_BYTES
			local vOff = ELEM_BYTES
			for _ = 1, lenU - 1 do
				buffer.writef64(vTmp, vOff, buffer.readf64(workBuf, colOff))
				colOff += nBytes
				vOff += ELEM_BYTES
			end

			local kColByte = k * ELEM_BYTES
			for r = k, n - 1 do
				local rowStart = r * mBytes + kColByte
				local uOff = rowStart
				vOff = 0
				local d0, d1, d2, d3 = 0, 0, 0, 0
				local c = 0
				while c < lenU4 do
					d0 += buffer.readf64(utBuf, uOff) * buffer.readf64(vTmp, vOff)
					d1 += buffer.readf64(utBuf, uOff + 8) * buffer.readf64(vTmp, vOff + 8)
					d2 += buffer.readf64(utBuf, uOff + 16) * buffer.readf64(vTmp, vOff + 16)
					d3 += buffer.readf64(utBuf, uOff + 24) * buffer.readf64(vTmp, vOff + 24)
					uOff += 32
					vOff += 32
					c += 4
				end
				local dot = (d0 + d1) + (d2 + d3)
				while c < lenU do
					dot += buffer.readf64(utBuf, uOff) * buffer.readf64(vTmp, vOff)
					uOff += ELEM_BYTES
					vOff += ELEM_BYTES
					c += 1
				end

				local scale = tauU * dot
				if scale ~= 0 then
					uOff = rowStart
					vOff = 0
					c = 0
					while c < lenU4 do
						buffer.writef64(utBuf, uOff, buffer.readf64(utBuf, uOff) - scale * buffer.readf64(vTmp, vOff))
						buffer.writef64(utBuf, uOff + 8, buffer.readf64(utBuf, uOff + 8) - scale * buffer.readf64(vTmp, vOff + 8))
						buffer.writef64(utBuf, uOff + 16, buffer.readf64(utBuf, uOff + 16) - scale * buffer.readf64(vTmp, vOff + 16))
						buffer.writef64(utBuf, uOff + 24, buffer.readf64(utBuf, uOff + 24) - scale * buffer.readf64(vTmp, vOff + 24))
						uOff += 32
						vOff += 32
						c += 4
					end
					while c < lenU do
						buffer.writef64(utBuf, uOff, buffer.readf64(utBuf, uOff) - scale * buffer.readf64(vTmp, vOff))
						uOff += ELEM_BYTES
						vOff += ELEM_BYTES
						c += 1
					end
				end
			end
		end
	end

	-- Initialize V^T = I_{n x n}
	buffer.fill(vtBuf, 0, 0, n * nBytes)
	local vDiagStep = nBytes + ELEM_BYTES
	dOff = 0
	for _ = 0, n - 1 do
		buffer.writef64(vtBuf, dOff, 1)
		dOff += vDiagStep
	end

	for k = n - 3, 0, -1 do
		local tauV = buffer.readf64(tauVBuf, k * ELEM_BYTES)
		if tauV ~= 0 then
			local lenV = n - k - 1
			local lenV4 = lenV - (lenV % 4)
			local vBase = k * nBytes + (k + 1) * ELEM_BYTES
			local colStartByte = (k + 1) * ELEM_BYTES

			for r = k + 1, n - 1 do
				local rowStart = r * nBytes + colStartByte
				local vtOff = rowStart
				local vOff = vBase
				local d0, d1, d2, d3 = 0, 0, 0, 0
				local c = 0
				while c < lenV4 do
					d0 += buffer.readf64(vtBuf, vtOff) * buffer.readf64(workBuf, vOff)
					d1 += buffer.readf64(vtBuf, vtOff + 8) * buffer.readf64(workBuf, vOff + 8)
					d2 += buffer.readf64(vtBuf, vtOff + 16) * buffer.readf64(workBuf, vOff + 16)
					d3 += buffer.readf64(vtBuf, vtOff + 24) * buffer.readf64(workBuf, vOff + 24)
					vtOff += 32
					vOff += 32
					c += 4
				end
				local dot = (d0 + d1) + (d2 + d3)
				while c < lenV do
					dot += buffer.readf64(vtBuf, vtOff) * buffer.readf64(workBuf, vOff)
					vtOff += ELEM_BYTES
					vOff += ELEM_BYTES
					c += 1
				end

				local scale = tauV * dot
				if scale ~= 0 then
					vtOff = rowStart
					vOff = vBase
					c = 0
					while c < lenV4 do
						buffer.writef64(vtBuf, vtOff, buffer.readf64(vtBuf, vtOff) - scale * buffer.readf64(workBuf, vOff))
						buffer.writef64(vtBuf, vtOff + 8, buffer.readf64(vtBuf, vtOff + 8) - scale * buffer.readf64(workBuf, vOff + 8))
						buffer.writef64(vtBuf, vtOff + 16, buffer.readf64(vtBuf, vtOff + 16) - scale * buffer.readf64(workBuf, vOff + 16))
						buffer.writef64(vtBuf, vtOff + 24, buffer.readf64(vtBuf, vtOff + 24) - scale * buffer.readf64(workBuf, vOff + 24))
						vtOff += 32
						vOff += 32
						c += 4
					end
					while c < lenV do
						buffer.writef64(vtBuf, vtOff, buffer.readf64(vtBuf, vtOff) - scale * buffer.readf64(workBuf, vOff))
						vtOff += ELEM_BYTES
						vOff += ELEM_BYTES
						c += 1
					end
				end
			end
		end
	end
end

-- Golub-Kahan / Demmel-Kahan Implicit Bidiagonal QR (LAPACK BDSQR)
-- Diagonalizes upper bidiagonal (dBuf[0..n-1], eBuf[0..n-2]).
-- When computeUV is true, updates rows of utBuf (n x m) and vtBuf (n x n).
local function bdsqr(
	dBuf: buffer,
	eBuf: buffer,
	utBuf: buffer?,
	vtBuf: buffer?,
	m: number,
	n: number,
	computeUV: boolean
): ()
	local mBytes = m * ELEM_BYTES
	local m4Bytes = (m - (m % 4)) * ELEM_BYTES
	local nBytes = n * ELEM_BYTES
	local n4Bytes = (n - (n % 4)) * ELEM_BYTES

	local anorm = 0
	for i = 0, n - 1 do
		local ad = math.abs(buffer.readf64(dBuf, i * ELEM_BYTES))
		if ad > anorm then
			anorm = ad
		end
		if i < n - 1 then
			local ae = math.abs(buffer.readf64(eBuf, i * ELEM_BYTES))
			if ae > anorm then
				anorm = ae
			end
		end
	end
	if anorm == 0 then
		return
	end

	local zeroTol = EPS_MACHINE * anorm
	local maxIter = BDSQR_MAX_ITER_FACTOR * n
	local totalIter = 0
	local q = n - 1

	while q > 0 do
		-- Deflate trailing converged superdiagonals
		local deflated = false
		while q > 0 do
			local eq1 = math.abs(buffer.readf64(eBuf, (q - 1) * ELEM_BYTES))
			local dSum = math.abs(buffer.readf64(dBuf, (q - 1) * ELEM_BYTES)) + math.abs(buffer.readf64(dBuf, q * ELEM_BYTES))
			if eq1 <= EPS_MACHINE * dSum or eq1 <= zeroTol then
				buffer.writef64(eBuf, (q - 1) * ELEM_BYTES, 0)
				q -= 1
				deflated = true
			else
				break
			end
		end
		if q <= 0 then
			break
		end
		if deflated then
			continue
		end

		-- Find start p of active unreduced block [p..q]
		local p = q
		while p > 0 do
			local ep1 = math.abs(buffer.readf64(eBuf, (p - 1) * ELEM_BYTES))
			local dSum = math.abs(buffer.readf64(dBuf, (p - 1) * ELEM_BYTES)) + math.abs(buffer.readf64(dBuf, p * ELEM_BYTES))
			if ep1 <= EPS_MACHINE * dSum or ep1 <= zeroTol then
				buffer.writef64(eBuf, (p - 1) * ELEM_BYTES, 0)
				break
			end
			p -= 1
		end

		-- Check for zero diagonal in [p..q-1] and chase e[k] out to the right
		local zeroDiag = false
		for k = p, q - 1 do
			if math.abs(buffer.readf64(dBuf, k * ELEM_BYTES)) <= zeroTol then
				buffer.writef64(dBuf, k * ELEM_BYTES, 0)
				local f = buffer.readf64(eBuf, k * ELEM_BYTES)
				buffer.writef64(eBuf, k * ELEM_BYTES, 0)
				for j = k + 1, q do
					local g = buffer.readf64(dBuf, j * ELEM_BYTES)
					local c, s, r = givens(g, f)
					buffer.writef64(dBuf, j * ELEM_BYTES, r)
					if j < q then
						local ej = buffer.readf64(eBuf, j * ELEM_BYTES)
						f = -s * ej
						buffer.writef64(eBuf, j * ELEM_BYTES, c * ej)
					end
					if computeUV and utBuf ~= nil then
						rotateRows(utBuf, j * mBytes, k * mBytes, mBytes, m4Bytes, c, s)
					end
				end
				zeroDiag = true
				break
			end
		end
		if zeroDiag then
			continue
		end

		totalIter += 1
		if totalIter > maxIter then
			error("SVD failed: bidiagonal QR did not converge")
		end

		-- Wilkinson shift from trailing 2x2 of B^T * B (scaled to avoid overflow)
		local dq1 = buffer.readf64(dBuf, (q - 1) * ELEM_BYTES)
		local dq = buffer.readf64(dBuf, q * ELEM_BYTES)
		local eq1 = buffer.readf64(eBuf, (q - 1) * ELEM_BYTES)
		local eq2 = if q - 2 >= p then buffer.readf64(eBuf, (q - 2) * ELEM_BYTES) else 0
		local sc = math.max(math.abs(dq1), math.abs(dq), math.abs(eq1), math.abs(eq2))
		local invSc = if sc > 0 then 1 / sc else 1
		local sdq1 = dq1 * invSc
		local sdq = dq * invSc
		local seq1 = eq1 * invSc
		local seq2 = eq2 * invSc

		local a11 = sdq1 * sdq1 + seq2 * seq2
		local a22 = sdq * sdq + seq1 * seq1
		local a12 = sdq1 * seq1
		local delta = 0.5 * (a11 - a22)
		local signDelta = if delta >= 0 then 1 else -1
		local mu = a22 - (a12 * a12) / (delta + signDelta * hypot2(delta, a12))

		local dp = buffer.readf64(dBuf, p * ELEM_BYTES) * invSc
		local ep = buffer.readf64(eBuf, p * ELEM_BYTES) * invSc
		local f: number
		local g: number
		if mu <= 0 then
			-- Demmel-Kahan zero-shift step for high relative accuracy on tiny singular values
			f = dp
			g = ep
		else
			f = dp * dp - mu
			g = dp * ep
		end

		-- Implicit QR bulge chase across [p..q-1]
		for k = p, q - 1 do
			local cr, sr, rr = givens(f, g)
			if k > p then
				buffer.writef64(eBuf, (k - 1) * ELEM_BYTES, rr)
			end
			local dk = buffer.readf64(dBuf, k * ELEM_BYTES)
			local ek = buffer.readf64(eBuf, k * ELEM_BYTES)
			local dk1 = buffer.readf64(dBuf, (k + 1) * ELEM_BYTES)

			f = cr * dk + sr * ek
			ek = -sr * dk + cr * ek
			g = sr * dk1
			dk1 = cr * dk1

			if computeUV and vtBuf ~= nil then
				rotateRows(vtBuf, k * nBytes, (k + 1) * nBytes, nBytes, n4Bytes, cr, sr)
			end

			local cl, sl, rl = givens(f, g)
			buffer.writef64(dBuf, k * ELEM_BYTES, rl)
			f = cl * ek + sl * dk1
			dk1 = -sl * ek + cl * dk1
			buffer.writef64(dBuf, (k + 1) * ELEM_BYTES, dk1)

			if k < q - 1 then
				local ek1 = buffer.readf64(eBuf, (k + 1) * ELEM_BYTES)
				g = sl * ek1
				buffer.writef64(eBuf, (k + 1) * ELEM_BYTES, cl * ek1)
			else
				buffer.writef64(eBuf, k * ELEM_BYTES, f)
			end

			if computeUV and utBuf ~= nil then
				rotateRows(utBuf, k * mBytes, (k + 1) * mBytes, mBytes, m4Bytes, cl, sl)
			end
		end
	end

	-- Make all singular values non-negative
	for i = 0, n - 1 do
		local di = buffer.readf64(dBuf, i * ELEM_BYTES)
		if di < 0 then
			buffer.writef64(dBuf, i * ELEM_BYTES, -di)
			if computeUV and vtBuf ~= nil then
				local off = i * nBytes
				local endOff = off + nBytes
				while off < endOff do
					buffer.writef64(vtBuf, off, -buffer.readf64(vtBuf, off))
					off += ELEM_BYTES
				end
			end
		end
	end
end

local function copyMatrixChecked(a: MatrixView, dstBuf: buffer): ()
	local m = a.rows
	local n = a.cols
	local aBuf = a.buf
	local aBaseBytes = a.offset * ELEM_BYTES
	local aRowStep = a.rowStride * ELEM_BYTES
	local aColStep = a.colStride * ELEM_BYTES
	local dstOff = 0

	for r = 0, m - 1 do
		local srcOff = aBaseBytes + r * aRowStep
		for _ = 0, n - 1 do
			local val = buffer.readf64(aBuf, srcOff)
			if val ~= val then
				error("SVD failed: input matrix contains NaN")
			end
			buffer.writef64(dstBuf, dstOff, val)
			srcOff += aColStep
			dstOff += ELEM_BYTES
		end
	end
end

local function svdTallBidiag(a: MatrixView): (buffer, { number }, buffer)
	local m = a.rows
	local n = a.cols
	local mBytes = m * ELEM_BYTES
	local nBytes = n * ELEM_BYTES

	local workBuf = scratch.acquire(m * nBytes)
	local okCopy, errCopy = pcall(copyMatrixChecked, a, workBuf)
	if not okCopy then
		scratch.release(workBuf)
		error(errCopy)
	end

	local dBuf = scratch.slot(23, nBytes)
	local eBuf = scratch.slot(24, nBytes)
	local tauUBuf = scratch.slot(25, nBytes)
	local tauVBuf = scratch.slot(26, nBytes)

	bidiagonalize(workBuf, dBuf, eBuf, tauUBuf, tauVBuf, m, n)

	local utBuf = scratch.acquire(n * mBytes)
	local vtBuf = scratch.acquire(n * nBytes)
	formBidiagUV(workBuf, tauUBuf, tauVBuf, utBuf, vtBuf, m, n)
	scratch.release(workBuf)

	bdsqr(dBuf, eBuf, utBuf, vtBuf, m, n, true)

	local sVals: { number } = table.create(n, 0)
	local order: { number } = table.create(n, 0)
	for i = 0, n - 1 do
		sVals[i + 1] = buffer.readf64(dBuf, i * ELEM_BYTES)
		order[i + 1] = i
	end

	for i = 1, n - 1 do
		local maxIdx = i
		local maxVal = sVals[i]
		for j = i + 1, n do
			if sVals[j] > maxVal then
				maxVal = sVals[j]
				maxIdx = j
			end
		end
		if maxIdx ~= i then
			sVals[i], sVals[maxIdx] = sVals[maxIdx], sVals[i]
			order[i], order[maxIdx] = order[maxIdx], order[i]
		end
	end

	local sMax = sVals[1]
	local zeroTol = math.max(ZERO_SIGMA_EPS, sMax * ZERO_SIGMA_EPS)
	for i = 1, n do
		if sVals[i] <= zeroTol then
			sVals[i] = 0
		end
	end

	local uBuf = buffer.create(m * nBytes)
	for c = 0, n - 1 do
		local srcOff = order[c + 1] * mBytes
		local dstOff = c * ELEM_BYTES
		for _ = 0, m - 1 do
			buffer.writef64(uBuf, dstOff, buffer.readf64(utBuf, srcOff))
			srcOff += ELEM_BYTES
			dstOff += nBytes
		end
	end

	local vBuf = buffer.create(n * nBytes)
	for c = 0, n - 1 do
		local srcOff = order[c + 1] * nBytes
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

local function singularValuesTall(a: MatrixView): { number }
	local m = a.rows
	local n = a.cols
	local nBytes = n * ELEM_BYTES

	if n == 1 then
		local aBuf = a.buf
		local aBase = a.offset * ELEM_BYTES
		local aRowStep = a.rowStride * ELEM_BYTES
		local maxAbs = 0
		local off = aBase
		for _ = 0, m - 1 do
			local val = buffer.readf64(aBuf, off)
			if val ~= val then
				error("SVD failed: input matrix contains NaN")
			end
			local av = math.abs(val)
			if av > maxAbs then
				maxAbs = av
			end
			off += aRowStep
		end
		if maxAbs == 0 then
			return { 0 }
		end
		local invMax = 1 / maxAbs
		local sumSq = 0
		off = aBase
		for _ = 0, m - 1 do
			local sc = buffer.readf64(aBuf, off) * invMax
			sumSq += sc * sc
			off += aRowStep
		end
		return { maxAbs * math.sqrt(sumSq) }
	end

	local workBuf = scratch.acquire(m * nBytes)
	local okCopy, errCopy = pcall(copyMatrixChecked, a, workBuf)
	if not okCopy then
		scratch.release(workBuf)
		error(errCopy)
	end

	local dBuf = scratch.slot(23, nBytes)
	local eBuf = scratch.slot(24, nBytes)
	local tauUBuf = scratch.slot(25, nBytes)
	local tauVBuf = scratch.slot(26, nBytes)

	bidiagonalize(workBuf, dBuf, eBuf, tauUBuf, tauVBuf, m, n)
	scratch.release(workBuf)

	bdsqr(dBuf, eBuf, nil, nil, m, n, false)

	local sVals: { number } = table.create(n, 0)
	for i = 0, n - 1 do
		sVals[i + 1] = buffer.readf64(dBuf, i * ELEM_BYTES)
	end
	table.sort(sVals, function(x: number, y: number): boolean
		return x > y
	end)

	local sMax = sVals[1]
	local zeroTol = math.max(ZERO_SIGMA_EPS, sMax * ZERO_SIGMA_EPS)
	for i = 1, n do
		if sVals[i] <= zeroTol then
			sVals[i] = 0
		end
	end
	return sVals
end

-- Singular values only (skips U and V accumulation for rank / cond)
function svd.singularValues(a: MatrixView): { number }
	if a.rows >= a.cols then
		return singularValuesTall(a)
	else
		local aT: MatrixView = {
			buf = a.buf,
			rows = a.cols,
			cols = a.rows,
			offset = a.offset,
			rowStride = a.colStride,
			colStride = a.rowStride,
		}
		return singularValuesTall(aT)
	end
end

-- Reduced SVD for any m x n matrix: A = U * diag(S) * V^T
-- Returns (uBuf [m x k], S [k], vBuf [n x k], k = min(m, n))
function svd.decompose(a: MatrixView): (buffer, { number }, buffer, number)
	if a.rows >= a.cols then
		local k = a.cols
		if k <= JACOBI_THRESHOLD then
			local uBuf, sVals, vBuf = svdTall(a)
			return uBuf, sVals, vBuf, k
		else
			local uBuf, sVals, vBuf = svdTallBidiag(a)
			return uBuf, sVals, vBuf, k
		end
	else
		local k = a.rows
		local aT: MatrixView = {
			buf = a.buf,
			rows = a.cols,
			cols = a.rows,
			offset = a.offset,
			rowStride = a.colStride,
			colStride = a.rowStride,
		}
		if k <= JACOBI_THRESHOLD then
			local uPrimeBuf, sVals, vPrimeBuf = svdTall(aT)
			return vPrimeBuf, sVals, uPrimeBuf, k
		else
			local uPrimeBuf, sVals, vPrimeBuf = svdTallBidiag(aT)
			return vPrimeBuf, sVals, uPrimeBuf, k
		end
	end
end

return svd
