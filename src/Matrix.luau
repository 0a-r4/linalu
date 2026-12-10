--!strict
--!native
--!optimize 2

local blas = require("./kernels/blas")
local blasSimd = require("./kernels/blas_simd")
local cholesky = require("./kernels/cholesky")
local eigen = require("./kernels/eigen")
local lu = require("./kernels/lu")
local qr = require("./kernels/qr")
local scratch = require("./kernels/scratch")
local svd = require("./kernels/svd")

local ELEM_BYTES = 8

local function isPositiveInt(n: number): boolean
	return n >= 1 and n == math.floor(n) and n < math.huge
end

local function assertPositiveInt(n: number, name: string): ()
	if not isPositiveInt(n) then
		error(string.format("Matrix: %s must be a positive integer (got %s)", name, tostring(n)))
	end
end

local function assertIndex(index: number, limit: number, axisName: string): ()
	if not (isPositiveInt(index) and index <= limit) then
		error(
			string.format(
				"Matrix index out of bounds: %s=%s (expected integer in 1..%d)",
				axisName,
				tostring(index),
				limit
			)
		)
	end
end

local Matrix = {}
Matrix.__index = Matrix

local LUFactorMT = {}
LUFactorMT.__index = LUFactorMT

local CholeskyFactorMT = {}
CholeskyFactorMT.__index = CholeskyFactorMT

export type MatrixData = {
	buf: buffer,
	rows: number,
	cols: number,
	offset: number,
	rowStride: number,
	colStride: number,
}

export type Matrix = typeof(setmetatable({} :: MatrixData, Matrix))

export type LUFactorData = {
	packed: lu.PackedLU,
	n: number,
}

export type LUFactor = typeof(setmetatable({} :: LUFactorData, LUFactorMT))

export type CholeskyFactorData = {
	lBuf: buffer,
	n: number,
}

export type CholeskyFactor = typeof(setmetatable({} :: CholeskyFactorData, CholeskyFactorMT))

export type LUResult = {
	L: Matrix,
	U: Matrix,
	piv: { number },
	sign: number,
}

export type QRResult = {
	Q: Matrix,
	R: Matrix,
}

export type EighResult = {
	values: { number },
	vectors: Matrix,
}

export type SVDResult = {
	U: Matrix,
	S: { number },
	V: Matrix,
}

local function createView(
	buf: buffer,
	rows: number,
	cols: number,
	offset: number,
	rowStride: number,
	colStride: number
): Matrix
	local self: MatrixData = {
		buf = buf,
		rows = rows,
		cols = cols,
		offset = offset,
		rowStride = rowStride,
		colStride = colStride,
	}
	return setmetatable(self, Matrix)
end

function Matrix.zeros(rows: number, cols: number): Matrix
	assertPositiveInt(rows, "rows")
	assertPositiveInt(cols, "cols")

	local buf = buffer.create(rows * cols * ELEM_BYTES)
	return createView(buf, rows, cols, 0, cols, 1)
end

function Matrix.from2D(data: { { number } }): Matrix
	local rows = #data
	if rows < 1 then
		error("Matrix.from2D: data must have at least 1 row")
	end

	local cols = #data[1]
	if cols < 1 then
		error("Matrix.from2D: data must have at least 1 column")
	end

	local buf = buffer.create(rows * cols * ELEM_BYTES)
	local byteOffset = 0
	for r = 1, rows do
		local row = data[r]
		if #row ~= cols then
			error(
				string.format(
					"Matrix.from2D: jagged array detected at row %d (expected %d columns, got %d)",
					r,
					cols,
					#row
				)
			)
		end
		for c = 1, cols do
			buffer.writef64(buf, byteOffset, row[c])
			byteOffset += ELEM_BYTES
		end
	end

	return createView(buf, rows, cols, 0, cols, 1)
end

function Matrix.eye(n: number): Matrix
	assertPositiveInt(n, "n")

	local mat = Matrix.zeros(n, n)
	local buf = mat.buf
	local diagStep = (n + 1) * ELEM_BYTES
	local off = 0
	for _ = 0, n - 1 do
		buffer.writef64(buf, off, 1)
		off += diagStep
	end
	return mat
end

function Matrix.get(self: Matrix, r: number, c: number): number
	assertIndex(r, self.rows, "row")
	assertIndex(c, self.cols, "col")

	local byteOffset = (self.offset + (r - 1) * self.rowStride + (c - 1) * self.colStride) * ELEM_BYTES
	return buffer.readf64(self.buf, byteOffset)
end

function Matrix.set(self: Matrix, r: number, c: number, value: number): ()
	assertIndex(r, self.rows, "row")
	assertIndex(c, self.cols, "col")

	local byteOffset = (self.offset + (r - 1) * self.rowStride + (c - 1) * self.colStride) * ELEM_BYTES
	buffer.writef64(self.buf, byteOffset, value)
end

function Matrix.getUnchecked(self: Matrix, r: number, c: number): number
	local byteOffset = (self.offset + (r - 1) * self.rowStride + (c - 1) * self.colStride) * ELEM_BYTES
	return buffer.readf64(self.buf, byteOffset)
end

function Matrix.setUnchecked(self: Matrix, r: number, c: number, value: number): ()
	local byteOffset = (self.offset + (r - 1) * self.rowStride + (c - 1) * self.colStride) * ELEM_BYTES
	buffer.writef64(self.buf, byteOffset, value)
end

function Matrix.transpose(self: Matrix): Matrix
	return createView(self.buf, self.cols, self.rows, self.offset, self.colStride, self.rowStride)
end

function Matrix.slice(self: Matrix, r1: number, c1: number, r2: number, c2: number): Matrix
	assertIndex(r1, self.rows, "r1")
	assertIndex(r2, self.rows, "r2")
	assertIndex(c1, self.cols, "c1")
	assertIndex(c2, self.cols, "c2")
	if r1 > r2 then
		error(string.format("Matrix.slice: invalid row range (r1=%d > r2=%d)", r1, r2))
	end
	if c1 > c2 then
		error(string.format("Matrix.slice: invalid col range (c1=%d > c2=%d)", c1, c2))
	end

	local newOffset = self.offset + (r1 - 1) * self.rowStride + (c1 - 1) * self.colStride
	local newRows = r2 - r1 + 1
	local newCols = c2 - c1 + 1
	return createView(self.buf, newRows, newCols, newOffset, self.rowStride, self.colStride)
end

function Matrix.isContiguous(self: Matrix): boolean
	return (self.cols <= 1 or self.colStride == 1)
		and (self.rows <= 1 or self.rowStride == self.cols)
end

function Matrix.clone(self: Matrix): Matrix
	local rows = self.rows
	local cols = self.cols
	local totalBytes = rows * cols * ELEM_BYTES
	local dstBuf = buffer.create(totalBytes)

	if self:isContiguous() then
		buffer.copy(dstBuf, 0, self.buf, self.offset * ELEM_BYTES, totalBytes)
	else
		local srcBuf = self.buf
		local srcBase = self.offset * ELEM_BYTES
		local rowStep = self.rowStride * ELEM_BYTES
		local colStep = self.colStride * ELEM_BYTES
		local dstOff = 0

		for r = 0, rows - 1 do
			local srcOff = srcBase + r * rowStep
			for _ = 0, cols - 1 do
				buffer.writef64(dstBuf, dstOff, buffer.readf64(srcBuf, srcOff))
				srcOff += colStep
				dstOff += ELEM_BYTES
			end
		end
	end

	return createView(dstBuf, rows, cols, 0, cols, 1)
end

function Matrix.__tostring(self: Matrix): string
	local rows = self.rows
	local cols = self.cols
	local formatted: { { string } } = {}
	local colWidths: { number } = table.create(cols, 0)

	for r = 1, rows do
		local rowStrings: { string } = table.create(cols, "")
		for c = 1, cols do
			local v = self:get(r, c)
			if v == 0 then
				v = 0 -- Avoid printing "-0"
			end
			local s = string.format("%.6g", v)
			rowStrings[c] = s
			if #s > colWidths[c] then
				colWidths[c] = #s
			end
		end
		formatted[r] = rowStrings
	end

	local lines: { string } = table.create(rows + 1, "")
	lines[1] = string.format("Matrix(%dx%d)", rows, cols)

	for r = 1, rows do
		local cells: { string } = table.create(cols, "")
		local rowStrings = formatted[r]
		for c = 1, cols do
			local s = rowStrings[c]
			local pad = colWidths[c] - #s
			cells[c] = if pad > 0 then string.rep(" ", pad) .. s else s
		end
		lines[r + 1] = "[ " .. table.concat(cells, "  ") .. " ]"
	end

	return table.concat(lines, "\n")
end

local function assertSameShape(a: Matrix, b: Matrix, opName: string): ()
	if a.rows ~= b.rows or a.cols ~= b.cols then
		error(
			string.format(
				"Matrix dimension mismatch: cannot %s (%dx%d) and (%dx%d)",
				opName,
				a.rows,
				a.cols,
				b.rows,
				b.cols
			)
		)
	end
end

local function assertIsVector(m: Matrix, opName: string): number
	if m.rows ~= 1 and m.cols ~= 1 then
		error(
			string.format(
				"Matrix dimension mismatch: %s requires a vector (1xN or Nx1), got (%dx%d)",
				opName,
				m.rows,
				m.cols
			)
		)
	end
	return m.rows * m.cols
end

function Matrix.addInto(out: Matrix, a: Matrix, b: Matrix): Matrix
	assertSameShape(a, b, "add")
	assertSameShape(out, a, "write add result into")
	blas.addInto(out, a, b)
	return out
end

function Matrix.subInto(out: Matrix, a: Matrix, b: Matrix): Matrix
	assertSameShape(a, b, "subtract")
	assertSameShape(out, a, "write subtract result into")
	blas.subInto(out, a, b)
	return out
end

function Matrix.scaleInto(out: Matrix, a: Matrix, scalar: number): Matrix
	assertSameShape(out, a, "write scale result into")
	blas.scaleInto(out, a, scalar)
	return out
end

function Matrix.mulInto(out: Matrix, a: Matrix, b: Matrix): Matrix
	if a.cols ~= b.rows then
		error(
			string.format(
				"Matrix dimension mismatch: cannot multiply (%dx%d) by (%dx%d)",
				a.rows,
				a.cols,
				b.rows,
				b.cols
			)
		)
	end
	if out.rows ~= a.rows or out.cols ~= b.cols then
		error(
			string.format(
				"Matrix dimension mismatch: output for (%dx%d) * (%dx%d) must be (%dx%d), got (%dx%d)",
				a.rows,
				a.cols,
				b.rows,
				b.cols,
				a.rows,
				b.cols,
				out.rows,
				out.cols
			)
		)
	end
	if out.buf == a.buf or out.buf == b.buf then
		error("Matrix.mulInto: output buffer must not alias input buffers")
	end
	blas.gemmFastInto(out, a, b)
	return out
end

function Matrix.mulFastF32Into(out: Matrix, a: Matrix, b: Matrix): Matrix
	if a.cols ~= b.rows then
		error(
			string.format(
				"Matrix dimension mismatch: cannot multiply (%dx%d) by (%dx%d)",
				a.rows,
				a.cols,
				b.rows,
				b.cols
			)
		)
	end
	if out.rows ~= a.rows or out.cols ~= b.cols then
		error(
			string.format(
				"Matrix dimension mismatch: output for (%dx%d) * (%dx%d) must be (%dx%d), got (%dx%d)",
				a.rows,
				a.cols,
				b.rows,
				b.cols,
				a.rows,
				b.cols,
				out.rows,
				out.cols
			)
		)
	end
	if out.buf == a.buf or out.buf == b.buf then
		error("Matrix.mulFastF32Into: output buffer must not alias input buffers")
	end
	blasSimd.gemmFastF32Into(out, a, b)
	return out
end

function Matrix.add(self: Matrix, other: Matrix): Matrix
	assertSameShape(self, other, "add")
	local out = Matrix.zeros(self.rows, self.cols)
	blas.addInto(out, self, other)
	return out
end

function Matrix.sub(self: Matrix, other: Matrix): Matrix
	assertSameShape(self, other, "subtract")
	local out = Matrix.zeros(self.rows, self.cols)
	blas.subInto(out, self, other)
	return out
end

function Matrix.scale(self: Matrix, scalar: number): Matrix
	local out = Matrix.zeros(self.rows, self.cols)
	blas.scaleInto(out, self, scalar)
	return out
end

function Matrix.dot(self: Matrix, other: Matrix): number
	local lenA = assertIsVector(self, "dot")
	local lenB = assertIsVector(other, "dot")
	if lenA ~= lenB then
		error(
			string.format(
				"Matrix dimension mismatch: cannot dot vectors of length %d (%dx%d) and %d (%dx%d)",
				lenA,
				self.rows,
				self.cols,
				lenB,
				other.rows,
				other.cols
			)
		)
	end
	return blas.dot(self, other)
end

function Matrix.mul(self: Matrix, other: Matrix): Matrix
	if self.cols ~= other.rows then
		error(
			string.format(
				"Matrix dimension mismatch: cannot multiply (%dx%d) by (%dx%d)",
				self.rows,
				self.cols,
				other.rows,
				other.cols
			)
		)
	end
	local out = Matrix.zeros(self.rows, other.cols)
	blas.gemmFastInto(out, self, other)
	return out
end

function Matrix.mulFastF32(self: Matrix, other: Matrix): Matrix
	if self.cols ~= other.rows then
		error(
			string.format(
				"Matrix dimension mismatch: cannot multiply (%dx%d) by (%dx%d)",
				self.rows,
				self.cols,
				other.rows,
				other.cols
			)
		)
	end
	local out = Matrix.zeros(self.rows, other.cols)
	blasSimd.gemmFastF32Into(out, self, other)
	return out
end

function Matrix.__add(a: Matrix, b: Matrix): Matrix
	return a:add(b)
end

function Matrix.__sub(a: Matrix, b: Matrix): Matrix
	return a:sub(b)
end

function Matrix.__unm(a: Matrix): Matrix
	return a:scale(-1)
end

function Matrix.__mul(lhs: Matrix | number, rhs: Matrix | number): Matrix
	if type(lhs) == "number" then
		return (rhs :: Matrix):scale(lhs)
	elseif type(rhs) == "number" then
		return (lhs :: Matrix):scale(rhs)
	else
		return (lhs :: Matrix):mul(rhs :: Matrix)
	end
end

local function assertSquare(m: Matrix, opName: string): ()
	if m.rows ~= m.cols then
		error(
			string.format(
				"Matrix dimension mismatch: %s requires a square matrix, got (%dx%d)",
				opName,
				m.rows,
				m.cols
			)
		)
	end
end

function LUFactorMT.solveInto(self: LUFactor, out: Matrix, b: Matrix): Matrix
	local n = self.n
	if n ~= b.rows then
		error(string.format("Matrix dimension mismatch: cannot solve (%dx%d) * x = (%dx%d)", n, n, b.rows, b.cols))
	end
	if out.rows ~= n or out.cols ~= b.cols then
		error(string.format("Matrix dimension mismatch: solveInto output must be (%dx%d), got (%dx%d)", n, b.cols, out.rows, out.cols))
	end
	lu.solvePackedInto(out, self.packed, b)
	return out
end

function LUFactorMT.solve(self: LUFactor, b: Matrix): Matrix
	local x = Matrix.zeros(self.n, b.cols)
	return self:solveInto(x, b)
end

function LUFactorMT.inv(self: LUFactor): Matrix
	local n = self.n
	local invBuf = lu.invertPacked(self.packed)
	return createView(invBuf, n, n, 0, n, 1)
end

function LUFactorMT.det(self: LUFactor): number
	return lu.detPacked(self.packed)
end

function CholeskyFactorMT.solveInto(self: CholeskyFactor, out: Matrix, b: Matrix): Matrix
	local n = self.n
	if n ~= b.rows then
		error(string.format("Matrix dimension mismatch: cannot choleskySolve (%dx%d) * x = (%dx%d)", n, n, b.rows, b.cols))
	end
	if out.rows ~= n or out.cols ~= b.cols then
		error(string.format("Matrix dimension mismatch: choleskySolveInto output must be (%dx%d), got (%dx%d)", n, b.cols, out.rows, out.cols))
	end
	cholesky.solveFromLInto(out, self.lBuf, n, b)
	return out
end

function CholeskyFactorMT.solve(self: CholeskyFactor, b: Matrix): Matrix
	local x = Matrix.zeros(self.n, b.cols)
	return self:solveInto(x, b)
end

function Matrix.luFactor(self: Matrix): LUFactor
	assertSquare(self, "luFactor")
	local packed = lu.factorizeOwned(self)
	return setmetatable({ packed = packed, n = packed.n } :: LUFactorData, LUFactorMT)
end

function Matrix.choleskyFactor(self: Matrix): CholeskyFactor
	assertSquare(self, "choleskyFactor")
	local lBuf = cholesky.factorize(self)
	return setmetatable({ lBuf = lBuf, n = self.rows } :: CholeskyFactorData, CholeskyFactorMT)
end

function Matrix.lu(self: Matrix): LUResult
	assertSquare(self, "lu")
	local packed = lu.factorize(self)
	local lBuf, uBuf = lu.unpackLU(packed)
	local n = packed.n
	local piv = packed.piv
	local sign = packed.sign
	lu.releasePacked(packed)
	return {
		L = createView(lBuf, n, n, 0, n, 1),
		U = createView(uBuf, n, n, 0, n, 1),
		piv = piv,
		sign = sign,
	}
end

function Matrix.solveInto(out: Matrix, A: Matrix, b: Matrix): Matrix
	assertSquare(A, "solveInto")
	if A.rows ~= b.rows then
		error(string.format("Matrix dimension mismatch: cannot solve (%dx%d) * x = (%dx%d)", A.rows, A.cols, b.rows, b.cols))
	end
	if out.rows ~= A.rows or out.cols ~= b.cols then
		error(string.format("Matrix dimension mismatch: solveInto output must be (%dx%d), got (%dx%d)", A.rows, b.cols, out.rows, out.cols))
	end
	local packed = lu.factorize(A)
	lu.solvePackedInto(out, packed, b)
	lu.releasePacked(packed)
	return out
end

function Matrix.solve(A: Matrix, b: Matrix): Matrix
	assertSquare(A, "solve")
	if A.rows ~= b.rows then
		error(string.format("Matrix dimension mismatch: cannot solve (%dx%d) * x = (%dx%d)", A.rows, A.cols, b.rows, b.cols))
	end
	local x = Matrix.zeros(A.rows, b.cols)
	local packed = lu.factorize(A)
	lu.solvePackedInto(x, packed, b)
	lu.releasePacked(packed)
	return x
end

function Matrix.inv(self: Matrix): Matrix
	local n = self.rows
	if n ~= self.cols then
		error(
			string.format(
				"Matrix dimension mismatch: inv requires a square matrix, got (%dx%d)",
				n,
				self.cols
			)
		)
	end
	local invBuf = lu.inv(self)
	return createView(invBuf, n, n, 0, n, 1)
end

function Matrix.det(self: Matrix): number
	assertSquare(self, "det")
	return lu.det(self)
end

function Matrix.cholesky(self: Matrix): Matrix
	assertSquare(self, "cholesky")
	local lBuf = cholesky.factorize(self)
	local n = self.rows
	return createView(lBuf, n, n, 0, n, 1)
end

function Matrix.choleskySolveInto(out: Matrix, A: Matrix, b: Matrix): Matrix
	assertSquare(A, "choleskySolveInto")
	if A.rows ~= b.rows then
		error(string.format("Matrix dimension mismatch: cannot choleskySolve (%dx%d) * x = (%dx%d)", A.rows, A.cols, b.rows, b.cols))
	end
	if out.rows ~= A.rows or out.cols ~= b.cols then
		error(string.format("Matrix dimension mismatch: choleskySolveInto output must be (%dx%d), got (%dx%d)", A.rows, b.cols, out.rows, out.cols))
	end
	cholesky.solveInto(out, A, b)
	return out
end

function Matrix.choleskySolve(A: Matrix, b: Matrix): Matrix
	assertSquare(A, "choleskySolve")
	if A.rows ~= b.rows then
		error(string.format("Matrix dimension mismatch: cannot choleskySolve (%dx%d) * x = (%dx%d)", A.rows, A.cols, b.rows, b.cols))
	end
	local x = Matrix.zeros(A.rows, b.cols)
	cholesky.solveInto(x, A, b)
	return x
end

function Matrix.qr(self: Matrix): QRResult
	local qBuf, rBuf, k = qr.factorize(self)
	return {
		Q = createView(qBuf, self.rows, k, 0, k, 1),
		R = createView(rBuf, k, self.cols, 0, self.cols, 1),
	}
end

function Matrix.lstsqInto(out: Matrix, A: Matrix, b: Matrix): Matrix
	if A.rows < A.cols then
		error(string.format("Matrix dimension mismatch: lstsq requires rows >= cols, got (%dx%d)", A.rows, A.cols))
	end
	if A.rows ~= b.rows then
		error(string.format("Matrix dimension mismatch: cannot solve lstsq (%dx%d) * x ~= (%dx%d)", A.rows, A.cols, b.rows, b.cols))
	end
	if out.rows ~= A.cols or out.cols ~= b.cols then
		error(string.format("Matrix dimension mismatch: lstsqInto output must be (%dx%d), got (%dx%d)", A.cols, b.cols, out.rows, out.cols))
	end
	qr.lstsqInto(out, A, b)
	return out
end

function Matrix.lstsq(A: Matrix, b: Matrix): Matrix
	if A.rows < A.cols then
		error(
			string.format(
				"Matrix dimension mismatch: lstsq requires rows >= cols, got (%dx%d)",
				A.rows,
				A.cols
			)
		)
	end
	if A.rows ~= b.rows then
		error(
			string.format(
				"Matrix dimension mismatch: cannot solve lstsq (%dx%d) * x ~= (%dx%d)",
				A.rows,
				A.cols,
				b.rows,
				b.cols
			)
		)
	end
	local x = Matrix.zeros(A.cols, b.cols)
	qr.lstsqInto(x, A, b)
	return x
end

function Matrix.eigh(self: Matrix): EighResult
	assertSquare(self, "eigh")
	local n = self.rows
	local values, vBuf = eigen.eigh(self)
	return {
		values = values,
		vectors = createView(vBuf, n, n, 0, n, 1),
	}
end

function Matrix.svd(self: Matrix): SVDResult
	local uBuf, sVals, vBuf, k = svd.decompose(self)
	return {
		U = createView(uBuf, self.rows, k, 0, k, 1),
		S = sVals,
		V = createView(vBuf, self.cols, k, 0, k, 1),
	}
end

function Matrix.rank(self: Matrix, tol: number?): number
	local S = svd.singularValues(self)
	local threshold = if tol ~= nil then tol else math.max(self.rows, self.cols) * S[1] * 1e-12
	local r = 0
	for _, sigma in S do
		if sigma > threshold then
			r += 1
		end
	end
	return r
end

function Matrix.cond(self: Matrix): number
	local S = svd.singularValues(self)
	local sMax = S[1]
	local sMin = S[#S]
	if sMax == 0 or sMin <= 0 then
		return math.huge
	end
	return sMax / sMin
end

function Matrix.pinv(self: Matrix, tol: number?): Matrix
	local res = self:svd()
	local U = res.U
	local S = res.S
	local V = res.V
	local k = #S
	local threshold = if tol ~= nil then tol else math.max(self.rows, self.cols) * S[1] * 1e-12

	local invS: { number } = table.create(k, 0)
	for i = 1, k do
		local sigma = S[i]
		if sigma > threshold then
			invS[i] = 1 / sigma
		else
			invS[i] = 0
		end
	end

	-- A^+ = V * diag(invS) * U^T (scale V's fresh contiguous buffer in-place)
	local vBuf = V.buf
	local vRows = V.rows
	local off = 0
	for _ = 0, vRows - 1 do
		for c = 1, k do
			buffer.writef64(vBuf, off, buffer.readf64(vBuf, off) * invS[c])
			off += ELEM_BYTES
		end
	end
	return V * U:transpose()
end

export type NormKind = "fro" | "l1" | "linf"

function Matrix.diag(values: { number } | Matrix): Matrix
	if type(values) == "table" and getmetatable(values :: any) == Matrix then
		local m = values :: Matrix
		if m.rows == 1 or m.cols == 1 then
			local n = m.rows * m.cols
			local stride = if m.rows == 1 then m.colStride else m.rowStride
			local out = Matrix.zeros(n, n)
			local srcBuf = m.buf
			local srcOff = m.offset * ELEM_BYTES
			local srcStep = stride * ELEM_BYTES
			local dstBuf = out.buf
			local dstOff = 0
			local dstStep = (n + 1) * ELEM_BYTES
			for _ = 0, n - 1 do
				buffer.writef64(dstBuf, dstOff, buffer.readf64(srcBuf, srcOff))
				srcOff += srcStep
				dstOff += dstStep
			end
			return out
		elseif m.rows == m.cols then
			local n = m.rows
			local out = Matrix.zeros(n, 1)
			local srcBuf = m.buf
			local srcOff = m.offset * ELEM_BYTES
			local diagStep = (m.rowStride + m.colStride) * ELEM_BYTES
			local dstBuf = out.buf
			local dstOff = 0
			for _ = 0, n - 1 do
				buffer.writef64(dstBuf, dstOff, buffer.readf64(srcBuf, srcOff))
				srcOff += diagStep
				dstOff += ELEM_BYTES
			end
			return out
		else
			error(
				string.format(
					"Matrix.diag: expected a vector (1xN/Nx1) or square matrix, got (%dx%d)",
					m.rows,
					m.cols
				)
			)
		end
	else
		local arr = values :: { number }
		local n = #arr
		if n < 1 then
			error("Matrix.diag: values array must not be empty")
		end
		local out = Matrix.zeros(n, n)
		local dstBuf = out.buf
		local dstOff = 0
		local dstStep = (n + 1) * ELEM_BYTES
		for i = 1, n do
			buffer.writef64(dstBuf, dstOff, arr[i])
			dstOff += dstStep
		end
		return out
	end
end

function Matrix.hstack(matrices: { Matrix }): Matrix
	local count = #matrices
	if count < 1 then
		error("Matrix.hstack: matrices list must not be empty")
	end

	local rows = matrices[1].rows
	local totalCols = 0
	for i = 1, count do
		local m = matrices[i]
		if m.rows ~= rows then
			error(
				string.format(
					"Matrix dimension mismatch: hstack expected %d rows, got (%dx%d) at index %d",
					rows,
					m.rows,
					m.cols,
					i
				)
			)
		end
		totalCols += m.cols
	end

	local out = Matrix.zeros(rows, totalCols)
	local dstBuf = out.buf
	local totalColsBytes = totalCols * ELEM_BYTES
	local colByteOffset = 0

	for i = 1, count do
		local m = matrices[i]
		local mCols = m.cols
		local mColsBytes = mCols * ELEM_BYTES
		local srcBuf = m.buf
		local srcBase = m.offset * ELEM_BYTES
		local srcRowStep = m.rowStride * ELEM_BYTES

		if mCols <= 1 or m.colStride == 1 then
			for r = 0, rows - 1 do
				buffer.copy(dstBuf, r * totalColsBytes + colByteOffset, srcBuf, srcBase + r * srcRowStep, mColsBytes)
			end
		else
			local srcColStep = m.colStride * ELEM_BYTES
			for r = 0, rows - 1 do
				local srcOff = srcBase + r * srcRowStep
				local dstOff = r * totalColsBytes + colByteOffset
				for _ = 0, mCols - 1 do
					buffer.writef64(dstBuf, dstOff, buffer.readf64(srcBuf, srcOff))
					srcOff += srcColStep
					dstOff += ELEM_BYTES
				end
			end
		end

		colByteOffset += mColsBytes
	end

	return out
end

function Matrix.vstack(matrices: { Matrix }): Matrix
	local count = #matrices
	if count < 1 then
		error("Matrix.vstack: matrices list must not be empty")
	end

	local cols = matrices[1].cols
	local totalRows = 0
	for i = 1, count do
		local m = matrices[i]
		if m.cols ~= cols then
			error(
				string.format(
					"Matrix dimension mismatch: vstack expected %d cols, got (%dx%d) at index %d",
					cols,
					m.rows,
					m.cols,
					i
				)
			)
		end
		totalRows += m.rows
	end

	local out = Matrix.zeros(totalRows, cols)
	local dstBuf = out.buf
	local colsBytes = cols * ELEM_BYTES
	local dstRowByte = 0

	for i = 1, count do
		local m = matrices[i]
		local mRows = m.rows
		local blockBytes = mRows * colsBytes
		local srcBuf = m.buf

		if m:isContiguous() then
			buffer.copy(dstBuf, dstRowByte, srcBuf, m.offset * ELEM_BYTES, blockBytes)
		else
			local srcBase = m.offset * ELEM_BYTES
			local srcRowStep = m.rowStride * ELEM_BYTES
			local srcColStep = m.colStride * ELEM_BYTES
			local dstOff = dstRowByte
			for r = 0, mRows - 1 do
				local srcOff = srcBase + r * srcRowStep
				for _ = 0, cols - 1 do
					buffer.writef64(dstBuf, dstOff, buffer.readf64(srcBuf, srcOff))
					srcOff += srcColStep
					dstOff += ELEM_BYTES
				end
			end
		end

		dstRowByte += blockBytes
	end

	return out
end

function Matrix.trace(self: Matrix): number
	assertSquare(self, "trace")
	local n = self.rows
	local srcBuf = self.buf
	local off = self.offset * ELEM_BYTES
	local diagStep = (self.rowStride + self.colStride) * ELEM_BYTES
	local sum = 0
	for _ = 0, n - 1 do
		sum += buffer.readf64(srcBuf, off)
		off += diagStep
	end
	return sum
end

function Matrix.norm(self: Matrix, kind: NormKind?): number
	local mode: NormKind = kind or "fro"
	local rows = self.rows
	local cols = self.cols
	local srcBuf = self.buf
	local srcBase = self.offset * ELEM_BYTES
	local rowStep = self.rowStride * ELEM_BYTES
	local colStep = self.colStride * ELEM_BYTES

	if mode == "fro" then
		if self:isContiguous() then
			local endOff = srcBase + rows * cols * ELEM_BYTES
			local maxAbs = 0
			local off = srcBase
			while off < endOff do
				local av = math.abs(buffer.readf64(srcBuf, off))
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
			off = srcBase
			while off < endOff do
				local scaled = buffer.readf64(srcBuf, off) * invMax
				sumSq += scaled * scaled
				off += ELEM_BYTES
			end
			return maxAbs * math.sqrt(sumSq)
		end

		local maxAbs = 0
		for r = 0, rows - 1 do
			local off = srcBase + r * rowStep
			for _ = 0, cols - 1 do
				local av = math.abs(buffer.readf64(srcBuf, off))
				if av > maxAbs then
					maxAbs = av
				end
				off += colStep
			end
		end
		if maxAbs == 0 then
			return 0
		end
		local invMax = 1 / maxAbs
		local sumSq = 0
		for r = 0, rows - 1 do
			local off = srcBase + r * rowStep
			for _ = 0, cols - 1 do
				local scaled = buffer.readf64(srcBuf, off) * invMax
				sumSq += scaled * scaled
				off += colStep
			end
		end
		return maxAbs * math.sqrt(sumSq)
	elseif mode == "l1" then
		-- Row-major accumulation into scratch column sums for cache locality
		local colsBytes = cols * ELEM_BYTES
		local colSums = scratch.acquire(colsBytes)
		buffer.fill(colSums, 0, 0, colsBytes)
		for r = 0, rows - 1 do
			local off = srcBase + r * rowStep
			local cOff = 0
			while cOff < colsBytes do
				local cur = buffer.readf64(colSums, cOff)
				buffer.writef64(colSums, cOff, cur + math.abs(buffer.readf64(srcBuf, off)))
				off += colStep
				cOff += ELEM_BYTES
			end
		end
		local maxColSum = 0
		local cOff = 0
		while cOff < colsBytes do
			local colSum = buffer.readf64(colSums, cOff)
			if colSum > maxColSum then
				maxColSum = colSum
			end
			cOff += ELEM_BYTES
		end
		scratch.release(colSums)
		return maxColSum
	elseif mode == "linf" then
		local maxRowSum = 0
		for r = 0, rows - 1 do
			local off = srcBase + r * rowStep
			local rowSum = 0
			for _ = 0, cols - 1 do
				rowSum += math.abs(buffer.readf64(srcBuf, off))
				off += colStep
			end
			if rowSum > maxRowSum then
				maxRowSum = rowSum
			end
		end
		return maxRowSum
	else
		error(string.format("Matrix.norm: unsupported norm kind '%s' (expected 'fro', 'l1', or 'linf')", tostring(mode)))
	end
end

function Matrix.map(self: Matrix, fn: (val: number, r: number, c: number) -> number): Matrix
	local rows = self.rows
	local cols = self.cols
	local out = Matrix.zeros(rows, cols)
	local srcBuf = self.buf
	local dstBuf = out.buf
	local srcBase = self.offset * ELEM_BYTES
	local rowStep = self.rowStride * ELEM_BYTES
	local colStep = self.colStride * ELEM_BYTES
	local dstOff = 0

	for r = 1, rows do
		local srcOff = srcBase + (r - 1) * rowStep
		for c = 1, cols do
			buffer.writef64(dstBuf, dstOff, fn(buffer.readf64(srcBuf, srcOff), r, c))
			srcOff += colStep
			dstOff += ELEM_BYTES
		end
	end

	return out
end

function Matrix.mapInPlace(self: Matrix, fn: (val: number, r: number, c: number) -> number): Matrix
	local rows = self.rows
	local cols = self.cols
	local buf = self.buf
	local base = self.offset * ELEM_BYTES
	local rowStep = self.rowStride * ELEM_BYTES
	local colStep = self.colStride * ELEM_BYTES

	for r = 1, rows do
		local off = base + (r - 1) * rowStep
		for c = 1, cols do
			buffer.writef64(buf, off, fn(buffer.readf64(buf, off), r, c))
			off += colStep
		end
	end

	return self
end

return Matrix
