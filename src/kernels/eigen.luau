--!strict
--!native

local blas = require("./blas")
local scratch = require("./scratch")

type MatrixView = blas.MatrixView

local ELEM_BYTES = 8
local SYM_EPS = 1e-9
local CONVERGE_EPS = 1e-12
local MAX_SWEEPS = 100

local eigen = {}

function eigen.eigh(a: MatrixView): ({ number }, buffer)
	local n = a.rows
	if n ~= a.cols then
		error(string.format("eigh requires a square matrix, got (%dx%d)", a.rows, a.cols))
	end

	local nBytes = n * ELEM_BYTES
	local totalBytes = n * nBytes

	-- Copy into contiguous row-major working buffer while validating symmetry & NaN
	local workBuf = scratch.acquire(totalBytes)
	local aBuf = a.buf
	local aBaseBytes = a.offset * ELEM_BYTES
	local aRowStep = a.rowStride * ELEM_BYTES
	local aColStep = a.colStride * ELEM_BYTES

	for i = 0, n - 1 do
		local aDiagOff = aBaseBytes + i * aRowStep + i * aColStep
		local diag = buffer.readf64(aBuf, aDiagOff)
		if diag ~= diag then
			scratch.release(workBuf)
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
				scratch.release(workBuf)
				error("eigh failed: input matrix contains NaN")
			end
			if math.abs(aij - aji) >= SYM_EPS then
				scratch.release(workBuf)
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

	-- Maintain V^T in scratch so eigenvector rotations and swaps are 100% row-contiguous
	local vtBuf = scratch.acquire(totalBytes)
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

	-- Extract eigenvalues from diagonal and release working buffer
	local values: { number } = table.create(n, 0)
	dOff = 0
	for i = 1, n do
		values[i] = buffer.readf64(workBuf, dOff)
		dOff += diagStep
	end
	scratch.release(workBuf)

	-- Sort eigenvalues descending and permute rows of V^T
	for i = 0, n - 2 do
		local maxIdx = i
		local maxVal = values[i + 1]
		for j = i + 1, n - 1 do
			if values[j + 1] > maxVal then
				maxVal = values[j + 1]
				maxIdx = j
			end
		end
		if maxIdx ~= i then
			values[i + 1], values[maxIdx + 1] = values[maxIdx + 1], values[i + 1]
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

	-- Transpose V^T -> V (permanent buffer returned to caller)
	local vBuf = buffer.create(totalBytes)
	for c = 0, n - 1 do
		local srcOff = c * nBytes
		local dstOff = c * ELEM_BYTES
		for _ = 0, n - 1 do
			buffer.writef64(vBuf, dstOff, buffer.readf64(vtBuf, srcOff))
			srcOff += ELEM_BYTES
			dstOff += nBytes
		end
	end
	scratch.release(vtBuf)

	return values, vBuf
end

return eigen
