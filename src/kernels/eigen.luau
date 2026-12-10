--!strict
--!native
--!optimize 2

local blas = require("./blas")
local scratch = require("./scratch")

type MatrixView = blas.MatrixView

local ELEM_BYTES = 8
local SYM_EPS = 1e-9
local CONVERGE_EPS = 1e-12
local MAX_SWEEPS = 100
local JACOBI_THRESHOLD = 8
local STEQR_MAX_ITER_FACTOR = 30
local EPS_MACHINE = 2.220446049250313e-16

local eigen = {}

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

local function copySymmetricValidated(a: MatrixView, workBuf: buffer, n: number): ()
	local nBytes = n * ELEM_BYTES
	local aBuf = a.buf
	local aBaseBytes = a.offset * ELEM_BYTES
	local aRowStep = a.rowStride * ELEM_BYTES
	local aColStep = a.colStride * ELEM_BYTES

	for i = 0, n - 1 do
		local aDiagOff = aBaseBytes + i * aRowStep + i * aColStep
		local diag = buffer.readf64(aBuf, aDiagOff)
		if diag ~= diag then
			error("eigh failed: input matrix contains NaN")
		end
		buffer.writef64(workBuf, i * nBytes + i * ELEM_BYTES, diag)

		local aijOff = aDiagOff + aColStep
		local ajiOff = aDiagOff + aRowStep
		local wIJ = i * nBytes + (i + 1) * ELEM_BYTES
		local wJI = (i + 1) * nBytes + i * ELEM_BYTES
		for j = i + 1, n - 1 do
			local aij = buffer.readf64(aBuf, aijOff)
			local aji = buffer.readf64(aBuf, ajiOff)
			if aij ~= aij or aji ~= aji then
				error("eigh failed: input matrix contains NaN")
			end
			if math.abs(aij - aji) >= SYM_EPS then
				error(
					string.format(
						"eigh failed: matrix is not symmetric at (%d,%d) vs (%d,%d) (%.6g ~= %.6g)",
						i + 1,
						j + 1,
						j + 1,
						i + 1,
						aij,
						aji
					)
				)
			end
			local symVal = 0.5 * (aij + aji)
			buffer.writef64(workBuf, wIJ, symVal)
			buffer.writef64(workBuf, wJI, symVal)
			aijOff += aColStep
			ajiOff += aRowStep
			wIJ += ELEM_BYTES
			wJI += nBytes
		end
	end
end

local function eighJacobi(workBuf: buffer, vtBuf: buffer, n: number): { number }
	local nBytes = n * ELEM_BYTES
	local totalBytes = n * nBytes
	buffer.fill(vtBuf, 0, 0, totalBytes)
	local diagStep = nBytes + ELEM_BYTES
	local dOff = 0
	for _ = 0, n - 1 do
		buffer.writef64(vtBuf, dOff, 1)
		dOff += diagStep
	end

	-- Cyclic Jacobi sweeps
	for _ = 1, MAX_SWEEPS do
		local maxOff = 0
		for p = 0, n - 2 do
			local off = p * nBytes + (p + 1) * ELEM_BYTES
			local rowEnd = (p + 1) * nBytes
			while off < rowEnd do
				local av = math.abs(buffer.readf64(workBuf, off))
				if av > maxOff then
					maxOff = av
				end
				off += ELEM_BYTES
			end
		end

		if maxOff < CONVERGE_EPS then
			break
		end

		for p = 0, n - 2 do
			local rowPByte = p * nBytes
			local pColByte = p * ELEM_BYTES
			local ppOff = rowPByte + pColByte
			for q = p + 1, n - 1 do
				local rowQByte = q * nBytes
				local qColByte = q * ELEM_BYTES
				local pqOff = rowPByte + qColByte
				local apq = buffer.readf64(workBuf, pqOff)
				if math.abs(apq) >= 1e-15 then
					local qqOff = rowQByte + qColByte
					local app = buffer.readf64(workBuf, ppOff)
					local aqq = buffer.readf64(workBuf, qqOff)

					local tau = (aqq - app) / (2 * apq)
					local t: number
					if tau >= 0 then
						t = 1 / (tau + math.sqrt(1 + tau * tau))
					else
						t = -1 / (-tau + math.sqrt(1 + tau * tau))
					end

					local c = 1 / math.sqrt(1 + t * t)
					local s = t * c

					-- Update diagonal and zero out (p, q) / (q, p)
					buffer.writef64(workBuf, ppOff, app - t * apq)
					buffer.writef64(workBuf, qqOff, aqq + t * apq)
					buffer.writef64(workBuf, pqOff, 0)
					buffer.writef64(workBuf, rowQByte + pColByte, 0)

					-- Apply similarity rotation in 3 branchless segments (row-contiguous reads)
					local prOff = rowPByte
					local qrOff = rowQByte
					local rpOff = pColByte
					local rqOff = qColByte
					for _ = 0, p - 1 do
						local arp = buffer.readf64(workBuf, prOff)
						local arq = buffer.readf64(workBuf, qrOff)
						local newRp = c * arp - s * arq
						local newRq = s * arp + c * arq
						buffer.writef64(workBuf, prOff, newRp)
						buffer.writef64(workBuf, rpOff, newRp)
						buffer.writef64(workBuf, qrOff, newRq)
						buffer.writef64(workBuf, rqOff, newRq)
						prOff += ELEM_BYTES
						qrOff += ELEM_BYTES
						rpOff += nBytes
						rqOff += nBytes
					end

					prOff += ELEM_BYTES
					qrOff += ELEM_BYTES
					rpOff += nBytes
					rqOff += nBytes
					for _ = p + 1, q - 1 do
						local arp = buffer.readf64(workBuf, prOff)
						local arq = buffer.readf64(workBuf, qrOff)
						local newRp = c * arp - s * arq
						local newRq = s * arp + c * arq
						buffer.writef64(workBuf, prOff, newRp)
						buffer.writef64(workBuf, rpOff, newRp)
						buffer.writef64(workBuf, qrOff, newRq)
						buffer.writef64(workBuf, rqOff, newRq)
						prOff += ELEM_BYTES
						qrOff += ELEM_BYTES
						rpOff += nBytes
						rqOff += nBytes
					end

					prOff += ELEM_BYTES
					qrOff += ELEM_BYTES
					rpOff += nBytes
					rqOff += nBytes
					for _ = q + 1, n - 1 do
						local arp = buffer.readf64(workBuf, prOff)
						local arq = buffer.readf64(workBuf, qrOff)
						local newRp = c * arp - s * arq
						local newRq = s * arp + c * arq
						buffer.writef64(workBuf, prOff, newRp)
						buffer.writef64(workBuf, rpOff, newRp)
						buffer.writef64(workBuf, qrOff, newRq)
						buffer.writef64(workBuf, rqOff, newRq)
						prOff += ELEM_BYTES
						qrOff += ELEM_BYTES
						rpOff += nBytes
						rqOff += nBytes
					end

					-- Accumulate rotation into V^T (row-contiguous)
					local vpOff = rowPByte
					local vqOff = rowQByte
					local vpEnd = rowPByte + nBytes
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
	end

	local values: { number } = table.create(n, 0)
	dOff = 0
	for i = 1, n do
		values[i] = buffer.readf64(workBuf, dOff)
		dOff += diagStep
	end
	return values
end

-- Householder tridiagonalization (row-major, 4-way unrolled)
-- Reduces symmetric A in workBuf (n x n) to tridiagonal (dBuf, eBuf),
-- storing Householder reflectors in row i [i+1..n-1] of workBuf and taus in tauBuf.
local function tridiagonalize(workBuf: buffer, dBuf: buffer, eBuf: buffer, tauBuf: buffer, n: number): ()
	local nBytes = n * ELEM_BYTES
	local wBuf = scratch.slot(11, nBytes)
	local pBuf = scratch.slot(12, nBytes)

	for i = 0, n - 3 do
		local m = n - 1 - i
		local mBytes = m * ELEM_BYTES
		local i1 = i + 1
		local vBase = i * nBytes + i1 * ELEM_BYTES

		local maxAbs = 0
		local vOff = vBase
		local vEnd = vBase + mBytes
		while vOff < vEnd do
			local av = math.abs(buffer.readf64(workBuf, vOff))
			if av > maxAbs then
				maxAbs = av
			end
			vOff += ELEM_BYTES
		end

		local tau = 0
		if maxAbs > 0 then
			local invMax = 1 / maxAbs
			local m4Bytes = (m - (m % 4)) * ELEM_BYTES
			local vEnd4 = vBase + m4Bytes
			local s0, s1, s2, s3 = 0, 0, 0, 0
			vOff = vBase
			while vOff < vEnd4 do
				local a0 = buffer.readf64(workBuf, vOff) * invMax
				local a1 = buffer.readf64(workBuf, vOff + 8) * invMax
				local a2 = buffer.readf64(workBuf, vOff + 16) * invMax
				local a3 = buffer.readf64(workBuf, vOff + 24) * invMax
				s0 += a0 * a0
				s1 += a1 * a1
				s2 += a2 * a2
				s3 += a3 * a3
				vOff += 32
			end
			local sumSq = (s0 + s1) + (s2 + s3)
			while vOff < vEnd do
				local a0 = buffer.readf64(workBuf, vOff) * invMax
				sumSq += a0 * a0
				vOff += ELEM_BYTES
			end

			local normX = maxAbs * math.sqrt(sumSq)
			local x0 = buffer.readf64(workBuf, vBase)
			local alpha = if x0 >= 0 then -normX else normX
			local v0 = x0 - alpha

			if math.abs(v0) > 0 then
				local invV0 = 1 / v0
				local tailNormSq = 0
				vOff = vBase + ELEM_BYTES
				while vOff < vEnd do
					local vi = buffer.readf64(workBuf, vOff) * invV0
					buffer.writef64(workBuf, vOff, vi)
					tailNormSq += vi * vi
					vOff += ELEM_BYTES
				end
				buffer.writef64(workBuf, vBase, 1)
				tau = 2 / (1 + tailNormSq)
				buffer.writef64(eBuf, i * ELEM_BYTES, alpha)

				-- w = tau * A_sub * v (row-major 4-way unrolled dot products)
				local aSubBase = i1 * nBytes + i1 * ELEM_BYTES
				local m4 = m - (m % 4)
				local rRowOff = aSubBase
				for r = 0, m - 1 do
					local aOff = rRowOff
					local vvOff = vBase
					local d0, d1, d2, d3 = 0, 0, 0, 0
					local c = 0
					while c < m4 do
						d0 += buffer.readf64(workBuf, aOff) * buffer.readf64(workBuf, vvOff)
						d1 += buffer.readf64(workBuf, aOff + 8) * buffer.readf64(workBuf, vvOff + 8)
						d2 += buffer.readf64(workBuf, aOff + 16) * buffer.readf64(workBuf, vvOff + 16)
						d3 += buffer.readf64(workBuf, aOff + 24) * buffer.readf64(workBuf, vvOff + 24)
						aOff += 32
						vvOff += 32
						c += 4
					end
					local dot = (d0 + d1) + (d2 + d3)
					while c < m do
						dot += buffer.readf64(workBuf, aOff) * buffer.readf64(workBuf, vvOff)
						aOff += ELEM_BYTES
						vvOff += ELEM_BYTES
						c += 1
					end
					buffer.writef64(wBuf, r * ELEM_BYTES, tau * dot)
					rRowOff += nBytes
				end

				-- p = w - 0.5 * tau * (v^T * w) * v
				local vw = 0
				for r = 0, m - 1 do
					vw += buffer.readf64(workBuf, vBase + r * ELEM_BYTES) * buffer.readf64(wBuf, r * ELEM_BYTES)
				end
				local halfTauDot = 0.5 * tau * vw
				for r = 0, m - 1 do
					local pr = buffer.readf64(wBuf, r * ELEM_BYTES) - halfTauDot * buffer.readf64(workBuf, vBase + r * ELEM_BYTES)
					buffer.writef64(pBuf, r * ELEM_BYTES, pr)
				end

				-- A_sub -= v * p^T + p * v^T (row-major 4-way unrolled)
				rRowOff = aSubBase
				for r = 0, m - 1 do
					local vr = buffer.readf64(workBuf, vBase + r * ELEM_BYTES)
					local pr = buffer.readf64(pBuf, r * ELEM_BYTES)
					local aOff = rRowOff
					local vvOff = vBase
					local ppOff = 0
					local c = 0
					while c < m4 do
						local p0 = buffer.readf64(pBuf, ppOff)
						local p1 = buffer.readf64(pBuf, ppOff + 8)
						local p2 = buffer.readf64(pBuf, ppOff + 16)
						local p3 = buffer.readf64(pBuf, ppOff + 24)
						local v0c = buffer.readf64(workBuf, vvOff)
						local v1c = buffer.readf64(workBuf, vvOff + 8)
						local v2c = buffer.readf64(workBuf, vvOff + 16)
						local v3c = buffer.readf64(workBuf, vvOff + 24)
						buffer.writef64(workBuf, aOff, buffer.readf64(workBuf, aOff) - (vr * p0 + pr * v0c))
						buffer.writef64(workBuf, aOff + 8, buffer.readf64(workBuf, aOff + 8) - (vr * p1 + pr * v1c))
						buffer.writef64(workBuf, aOff + 16, buffer.readf64(workBuf, aOff + 16) - (vr * p2 + pr * v2c))
						buffer.writef64(workBuf, aOff + 24, buffer.readf64(workBuf, aOff + 24) - (vr * p3 + pr * v3c))
						aOff += 32
						vvOff += 32
						ppOff += 32
						c += 4
					end
					while c < m do
						local pc = buffer.readf64(pBuf, ppOff)
						local vc = buffer.readf64(workBuf, vvOff)
						buffer.writef64(workBuf, aOff, buffer.readf64(workBuf, aOff) - (vr * pc + pr * vc))
						aOff += ELEM_BYTES
						vvOff += ELEM_BYTES
						ppOff += ELEM_BYTES
						c += 1
					end
					rRowOff += nBytes
				end
			else
				buffer.writef64(eBuf, i * ELEM_BYTES, 0)
			end
		else
			buffer.writef64(eBuf, i * ELEM_BYTES, 0)
		end

		buffer.writef64(tauBuf, i * ELEM_BYTES, tau)
		buffer.writef64(dBuf, i * ELEM_BYTES, buffer.readf64(workBuf, i * nBytes + i * ELEM_BYTES))
	end

	buffer.writef64(dBuf, (n - 2) * ELEM_BYTES, buffer.readf64(workBuf, (n - 2) * nBytes + (n - 2) * ELEM_BYTES))
	buffer.writef64(dBuf, (n - 1) * ELEM_BYTES, buffer.readf64(workBuf, (n - 1) * nBytes + (n - 1) * ELEM_BYTES))
	buffer.writef64(eBuf, (n - 2) * ELEM_BYTES, buffer.readf64(workBuf, (n - 2) * nBytes + (n - 1) * ELEM_BYTES))
	buffer.writef64(eBuf, (n - 1) * ELEM_BYTES, 0)
end

-- Accumulate Q^T = H_{n-3} ... H_1 H_0 into qtBuf (n x n row-major).
-- Each row of qtBuf is a column of Q, allowing 100% row-contiguous 4-way unrolled updates.
local function formReductionQ(workBuf: buffer, tauBuf: buffer, qtBuf: buffer, n: number): ()
	local nBytes = n * ELEM_BYTES
	local totalBytes = n * nBytes
	buffer.fill(qtBuf, 0, 0, totalBytes)
	local diagStep = nBytes + ELEM_BYTES
	local dOff = 0
	for _ = 0, n - 1 do
		buffer.writef64(qtBuf, dOff, 1)
		dOff += diagStep
	end

	for i = n - 3, 0, -1 do
		local tau = buffer.readf64(tauBuf, i * ELEM_BYTES)
		if tau ~= 0 then
			local i1 = i + 1
			local m = n - i1
			local m4 = m - (m % 4)
			local vBase = i * nBytes + i1 * ELEM_BYTES
			local colOffBase = i1 * ELEM_BYTES

			for r = i1, n - 1 do
				local rowOff = r * nBytes + colOffBase
				local qOff = rowOff
				local vOff = vBase
				local d0, d1, d2, d3 = 0, 0, 0, 0
				local c = 0
				while c < m4 do
					d0 += buffer.readf64(qtBuf, qOff) * buffer.readf64(workBuf, vOff)
					d1 += buffer.readf64(qtBuf, qOff + 8) * buffer.readf64(workBuf, vOff + 8)
					d2 += buffer.readf64(qtBuf, qOff + 16) * buffer.readf64(workBuf, vOff + 16)
					d3 += buffer.readf64(qtBuf, qOff + 24) * buffer.readf64(workBuf, vOff + 24)
					qOff += 32
					vOff += 32
					c += 4
				end
				local dot = (d0 + d1) + (d2 + d3)
				while c < m do
					dot += buffer.readf64(qtBuf, qOff) * buffer.readf64(workBuf, vOff)
					qOff += ELEM_BYTES
					vOff += ELEM_BYTES
					c += 1
				end

				local scale = tau * dot
				if scale ~= 0 then
					qOff = rowOff
					vOff = vBase
					c = 0
					while c < m4 do
						buffer.writef64(qtBuf, qOff, buffer.readf64(qtBuf, qOff) - scale * buffer.readf64(workBuf, vOff))
						buffer.writef64(qtBuf, qOff + 8, buffer.readf64(qtBuf, qOff + 8) - scale * buffer.readf64(workBuf, vOff + 8))
						buffer.writef64(qtBuf, qOff + 16, buffer.readf64(qtBuf, qOff + 16) - scale * buffer.readf64(workBuf, vOff + 16))
						buffer.writef64(qtBuf, qOff + 24, buffer.readf64(qtBuf, qOff + 24) - scale * buffer.readf64(workBuf, vOff + 24))
						qOff += 32
						vOff += 32
						c += 4
					end
					while c < m do
						buffer.writef64(qtBuf, qOff, buffer.readf64(qtBuf, qOff) - scale * buffer.readf64(workBuf, vOff))
						qOff += ELEM_BYTES
						vOff += ELEM_BYTES
						c += 1
					end
				end
			end
		end
	end
end

-- Implicit Symmetric QL with Wilkinson Shift (EISPACK TQL2 / LAPACK STEQR)
-- Updates dBuf (eigenvalues) and rotates rows of vtBuf (eigenvectors stored as rows).
local function steqr(dBuf: buffer, eBuf: buffer, vtBuf: buffer, n: number): ()
	local nBytes = n * ELEM_BYTES
	local n4Bytes = (n - (n % 4)) * ELEM_BYTES
	local maxIter = STEQR_MAX_ITER_FACTOR * n

	for l = 0, n - 1 do
		local iter = 0
		while true do
			local m = l
			while m < n - 1 do
				local dd = math.abs(buffer.readf64(dBuf, m * ELEM_BYTES)) + math.abs(buffer.readf64(dBuf, (m + 1) * ELEM_BYTES))
				if math.abs(buffer.readf64(eBuf, m * ELEM_BYTES)) <= EPS_MACHINE * dd then
					break
				end
				m += 1
			end

			if m == l then
				break
			end

			iter += 1
			if iter > maxIter then
				error("eigh failed: symmetric tridiagonal QR did not converge")
			end

			local dl = buffer.readf64(dBuf, l * ELEM_BYTES)
			local dl1 = buffer.readf64(dBuf, (l + 1) * ELEM_BYTES)
			local el = buffer.readf64(eBuf, l * ELEM_BYTES)
			local g = (dl1 - dl) / (2 * el)
			local r = hypot2(g, 1)
			local denom = if g >= 0 then g + r else g - r
			g = buffer.readf64(dBuf, m * ELEM_BYTES) - dl + el / denom

			local s = 1
			local c = 1
			local p = 0
			local underflow = false

			for i = m - 1, l, -1 do
				local ei = buffer.readf64(eBuf, i * ELEM_BYTES)
				local f = s * ei
				local b = c * ei
				r = hypot2(f, g)
				buffer.writef64(eBuf, (i + 1) * ELEM_BYTES, r)

				if r == 0 then
					buffer.writef64(dBuf, (i + 1) * ELEM_BYTES, buffer.readf64(dBuf, (i + 1) * ELEM_BYTES) - p)
					buffer.writef64(eBuf, m * ELEM_BYTES, 0)
					underflow = true
					break
				end

				s = f / r
				c = g / r
				local di1 = buffer.readf64(dBuf, (i + 1) * ELEM_BYTES)
				local di = buffer.readf64(dBuf, i * ELEM_BYTES)
				g = di1 - p
				r = (di - g) * s + 2 * c * b
				p = s * r
				buffer.writef64(dBuf, (i + 1) * ELEM_BYTES, g + p)
				g = c * r - b

				-- Rotate rows i and i+1 of vtBuf (4-way unrolled)
				local rowI = i * nBytes
				local rowI1 = rowI + nBytes
				local end4 = rowI + n4Bytes
				local endAll = rowI + nBytes
				local offI = rowI
				local offI1 = rowI1
				while offI < end4 do
					local vi0 = buffer.readf64(vtBuf, offI); local vi1_0 = buffer.readf64(vtBuf, offI1)
					local vi1 = buffer.readf64(vtBuf, offI + 8); local vi1_1 = buffer.readf64(vtBuf, offI1 + 8)
					local vi2 = buffer.readf64(vtBuf, offI + 16); local vi1_2 = buffer.readf64(vtBuf, offI1 + 16)
					local vi3 = buffer.readf64(vtBuf, offI + 24); local vi1_3 = buffer.readf64(vtBuf, offI1 + 24)
					buffer.writef64(vtBuf, offI, c * vi0 - s * vi1_0)
					buffer.writef64(vtBuf, offI1, s * vi0 + c * vi1_0)
					buffer.writef64(vtBuf, offI + 8, c * vi1 - s * vi1_1)
					buffer.writef64(vtBuf, offI1 + 8, s * vi1 + c * vi1_1)
					buffer.writef64(vtBuf, offI + 16, c * vi2 - s * vi1_2)
					buffer.writef64(vtBuf, offI1 + 16, s * vi2 + c * vi1_2)
					buffer.writef64(vtBuf, offI + 24, c * vi3 - s * vi1_3)
					buffer.writef64(vtBuf, offI1 + 24, s * vi3 + c * vi1_3)
					offI += 32
					offI1 += 32
				end
				while offI < endAll do
					local vi = buffer.readf64(vtBuf, offI)
					local vi1_ = buffer.readf64(vtBuf, offI1)
					buffer.writef64(vtBuf, offI, c * vi - s * vi1_)
					buffer.writef64(vtBuf, offI1, s * vi + c * vi1_)
					offI += ELEM_BYTES
					offI1 += ELEM_BYTES
				end
			end

			if not underflow then
				buffer.writef64(dBuf, l * ELEM_BYTES, buffer.readf64(dBuf, l * ELEM_BYTES) - p)
				buffer.writef64(eBuf, l * ELEM_BYTES, g)
				buffer.writef64(eBuf, m * ELEM_BYTES, 0)
			end
		end
	end
end

-- Symmetric eigendecomposition: A = V * diag(values) * V^T
-- Returns (values [descending], vBuf [n x n row-major])
function eigen.eigh(a: MatrixView): ({ number }, buffer)
	local n = a.rows
	if n ~= a.cols then
		error(string.format("eigh requires a square matrix, got (%dx%d)", a.rows, a.cols))
	end

	if n == 1 then
		local val = buffer.readf64(a.buf, a.offset * ELEM_BYTES)
		if val ~= val then
			error("eigh failed: input matrix contains NaN")
		end
		local vBuf = buffer.create(ELEM_BYTES)
		buffer.writef64(vBuf, 0, 1)
		return { val }, vBuf
	end

	local nBytes = n * ELEM_BYTES
	local totalBytes = n * nBytes
	local workBuf = scratch.acquire(totalBytes)
	local okCopy, errCopy = pcall(copySymmetricValidated, a, workBuf, n)
	if not okCopy then
		scratch.release(workBuf)
		error(errCopy)
	end

	local vtBuf = scratch.acquire(totalBytes)
	local values: { number }

	if n <= JACOBI_THRESHOLD then
		values = eighJacobi(workBuf, vtBuf, n)
	else
		local dBuf = scratch.slot(13, nBytes)
		local eBuf = scratch.slot(14, nBytes)
		local tauBuf = scratch.slot(15, nBytes)
		tridiagonalize(workBuf, dBuf, eBuf, tauBuf, n)
		formReductionQ(workBuf, tauBuf, vtBuf, n)
		steqr(dBuf, eBuf, vtBuf, n)
		values = table.create(n, 0)
		for i = 0, n - 1 do
			values[i + 1] = buffer.readf64(dBuf, i * ELEM_BYTES)
		end
	end

	-- Sort eigenvalues descending via index permutation (avoids row-swapping vtBuf)
	local order: { number } = table.create(n, 0)
	for i = 1, n do
		order[i] = i - 1
	end
	for i = 1, n - 1 do
		local maxIdx = i
		local maxVal = values[i]
		for j = i + 1, n do
			if values[j] > maxVal then
				maxVal = values[j]
				maxIdx = j
			end
		end
		if maxIdx ~= i then
			values[i], values[maxIdx] = values[maxIdx], values[i]
			order[i], order[maxIdx] = order[maxIdx], order[i]
		end
	end

	-- Transpose permuted V^T (n x n) -> V (n x n)
	local vBuf = buffer.create(totalBytes)
	for c = 0, n - 1 do
		local srcOff = order[c + 1] * nBytes
		local dstOff = c * ELEM_BYTES
		for _ = 0, n - 1 do
			buffer.writef64(vBuf, dstOff, buffer.readf64(vtBuf, srcOff))
			srcOff += ELEM_BYTES
			dstOff += nBytes
		end
	end

	scratch.release(workBuf)
	scratch.release(vtBuf)
	return values, vBuf
end

return eigen
