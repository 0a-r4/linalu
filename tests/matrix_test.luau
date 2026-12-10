--!strict

local Matrix = require("../src/Matrix")
local blas = require("../src/kernels/blas")
local scratch = require("../src/kernels/scratch")

local EPS_STRICT = 1e-12
local EPS_NUMERICAL = 1e-9

local function assertNear(actual: number, expected: number, label: string, eps: number?): ()
	local tol = eps or EPS_NUMERICAL
	assert(
		math.abs(actual - expected) < tol,
		string.format("%s: expected %.12g, got %.12g (diff=%.3e)", label, expected, actual, math.abs(actual - expected))
	)
end

local function assertMatrixEq(actual: Matrix.Matrix, expected: { { number } }, label: string, eps: number?): ()
	local rows = #expected
	local cols = #expected[1]
	assert(
		actual.rows == rows and actual.cols == cols,
		string.format("%s: shape mismatch (%dx%d vs %dx%d)", label, actual.rows, actual.cols, rows, cols)
	)
	for r = 1, rows do
		for c = 1, cols do
			assertNear(actual:get(r, c), expected[r][c], string.format("%s(%d,%d)", label, r, c), eps)
		end
	end
end

local function assertMatricesNear(actual: Matrix.Matrix, expected: Matrix.Matrix, label: string, eps: number?): ()
	assert(
		actual.rows == expected.rows and actual.cols == expected.cols,
		string.format("%s: shape mismatch (%dx%d vs %dx%d)", label, actual.rows, actual.cols, expected.rows, expected.cols)
	)
	for r = 1, actual.rows do
		for c = 1, actual.cols do
			assertNear(actual:get(r, c), expected:get(r, c), string.format("%s(%d,%d)", label, r, c), eps)
		end
	end
end

local function assertThrows(fn: () -> (), label: string): ()
	local ok = pcall(fn)
	assert(not ok, "Expected error to be thrown for: " .. label)
end

local function permuteRows(A: Matrix.Matrix, piv: { number }): Matrix.Matrix
	local P = Matrix.zeros(A.rows, A.cols)
	for r = 1, A.rows do
		local srcRow = piv[r]
		for c = 1, A.cols do
			P:set(r, c, A:get(srcRow, c))
		end
	end
	return P
end

--------------------------------------------------------------------------------
-- 1. Core & Views (Step 1)
--------------------------------------------------------------------------------
local function testCoreAndViews(): ()
	do
		local Z = Matrix.zeros(2, 3)
		assert(Z.rows == 2 and Z.cols == 3, "zeros dimensions mismatch")
		assert(Z.offset == 0 and Z.rowStride == 3 and Z.colStride == 1, "zeros layout mismatch")
		assert(Z:isContiguous(), "zeros must be contiguous")
		for r = 1, 2 do
			for c = 1, 3 do
				assert(Z:get(r, c) == 0, "zeros entry must be 0")
			end
		end

		local I = Matrix.eye(4)
		assert(I.rows == 4 and I.cols == 4, "eye dimensions mismatch")
		assert(I:isContiguous(), "eye must be contiguous")
		for r = 1, 4 do
			for c = 1, 4 do
				local expected = if r == c then 1 else 0
				assert(I:get(r, c) == expected, "eye entry mismatch")
			end
		end
	end

	do
		local M = Matrix.from2D({
			{ 1, 2, 3, 4 },
			{ 5, 6, 7, 8 },
			{ 9, 10, 11, 12 },
		})

		assert(M.rows == 3 and M.cols == 4, "M dimensions mismatch")
		assert(M.offset == 0 and M.rowStride == 4 and M.colStride == 1, "M layout mismatch")
		assert(M:isContiguous(), "M must be contiguous")

		for r = 1, 3 do
			for c = 1, 4 do
				assert(M:get(r, c) == (r - 1) * 4 + c, "M initial value mismatch")
			end
		end

		local T = M:transpose()
		assert(T.buf == M.buf, "transpose must share underlying buffer (zero-copy)")
		assert(T.rows == 4 and T.cols == 3, "T dimensions mismatch")
		assert(T.offset == 0 and T.rowStride == 1 and T.colStride == 4, "T strides mismatch")
		assert(not T:isContiguous(), "transposed 3x4 matrix must not be contiguous")

		for r = 1, 4 do
			for c = 1, 3 do
				assert(T:get(r, c) == M:get(c, r), "T(r,c) must equal M(c,r)")
			end
		end

		local S = T:slice(2, 1, 4, 2)
		assert(S.buf == M.buf, "slice of transpose must share original buffer")
		assert(S.rows == 3 and S.cols == 2, "S dimensions mismatch")
		assert(S.offset == 1 and S.rowStride == 1 and S.colStride == 4, "S layout mismatch")
		assert(not S:isContiguous(), "S must not be contiguous")

		local expectedS = {
			{ 2, 6 },
			{ 3, 7 },
			{ 4, 8 },
		}
		for r = 1, 3 do
			for c = 1, 2 do
				assert(S:get(r, c) == expectedS[r][c], "S value mismatch")
			end
		end

		local ST_slice = S:transpose():slice(1, 2, 2, 3)
		assert(ST_slice.buf == M.buf, "chained view must still share original buffer")
		assert(ST_slice.rows == 2 and ST_slice.cols == 2, "ST_slice dimensions mismatch")
		assert(ST_slice:get(1, 1) == 3 and ST_slice:get(1, 2) == 4, "ST_slice row 1 mismatch")
		assert(ST_slice:get(2, 1) == 7 and ST_slice:get(2, 2) == 8, "ST_slice row 2 mismatch")

		S:set(2, 2, 777.5)
		assert(S:get(2, 2) == 777.5, "S:set did not update S")
		assert(T:get(3, 2) == 777.5, "S:set did not reflect in T")
		assert(M:get(2, 3) == 777.5, "S:set did not reflect in original M")
		assert(ST_slice:get(2, 1) == 777.5, "S:set did not reflect in ST_slice")

		M:set(1, 4, -42.25)
		assert(T:get(4, 1) == -42.25, "M:set did not reflect in T")
		assert(S:get(3, 1) == -42.25, "M:set did not reflect in S")
		assert(ST_slice:get(1, 2) == -42.25, "M:set did not reflect in ST_slice")

		local C = S:clone()
		assert(C.buf ~= M.buf, "clone must allocate a new buffer")
		assert(C.rows == S.rows and C.cols == S.cols, "clone dimensions mismatch")
		assert(C.offset == 0 and C.rowStride == C.cols and C.colStride == 1, "clone must be packed row-major")
		assert(C:isContiguous(), "clone must be contiguous")

		for r = 1, S.rows do
			for c = 1, S.cols do
				assert(C:get(r, c) == S:get(r, c), "clone value mismatch")
			end
		end

		C:set(1, 1, 9999)
		assert(C:get(1, 1) == 9999, "clone set failed")
		assert(S:get(1, 1) == 2, "mutating clone must not affect S")
		assert(M:get(1, 2) == 2, "mutating clone must not affect M")

		local rowSlice = M:slice(2, 1, 3, 4)
		assert(rowSlice:isContiguous(), "full-width row slice must be contiguous")
		local rowSliceClone = rowSlice:clone()
		assert(rowSliceClone.buf ~= M.buf and rowSliceClone:isContiguous(), "contiguous clone failed")
		assert(rowSliceClone:get(1, 3) == 777.5, "contiguous clone value mismatch")

		assert(not M:slice(1, 2, 3, 3):isContiguous(), "partial-column slice must not be contiguous")
		assert(M:slice(2, 2, 2, 4):isContiguous(), "single-row slice must be contiguous")
		assert(not M:slice(1, 2, 3, 2):isContiguous(), "strided single-column slice must not be contiguous")
		assert(M:slice(2, 3, 2, 3):isContiguous(), "1x1 slice must be contiguous")

		local strM = tostring(M)
		local strS = tostring(S)
		assert(string.find(strM, "Matrix%(3x4%)") ~= nil, "__tostring header missing for M")
		assert(string.find(strS, "Matrix%(3x2%)") ~= nil, "__tostring header missing for S")
	end

	do
		local M = Matrix.zeros(3, 4)

		assertThrows(function() M:get(0, 1) end, "get row=0")
		assertThrows(function() M:get(1, 0) end, "get col=0")
		assertThrows(function() M:get(4, 1) end, "get row>rows")
		assertThrows(function() M:get(1, 5) end, "get col>cols")
		assertThrows(function() M:get(1.5, 1) end, "get non-integer row")
		assertThrows(function() M:set(0, 1, 1) end, "set row=0")
		assertThrows(function() M:slice(3, 1, 2, 4) end, "slice r1>r2")
		assertThrows(function() M:slice(1, 3, 3, 2) end, "slice c1>c2")
		assertThrows(function() M:slice(1, 1, 4, 4) end, "slice r2>rows")
		assertThrows(function() Matrix.zeros(0, 3) end, "zeros rows=0")
		assertThrows(function() Matrix.zeros(2.5, 3) end, "zeros non-integer")
		assertThrows(function() Matrix.eye(0) end, "eye n=0")
		assertThrows(function() Matrix.from2D({}) end, "from2D empty")
		assertThrows(function() Matrix.from2D({ { 1, 2 }, { 3 } }) end, "from2D jagged")
	end

	-- getUnchecked / setUnchecked & scratch.slot
	do
		local M = Matrix.from2D({
			{ 1, 2, 3 },
			{ 4, 5, 6 },
		})
		for r = 1, 2 do
			for c = 1, 3 do
				assert(M:getUnchecked(r, c) == M:get(r, c), "getUnchecked contiguous mismatch")
			end
		end
		M:setUnchecked(2, 3, -99.5)
		assert(M:get(2, 3) == -99.5, "setUnchecked contiguous failed")

		local Mt = M:transpose()
		assert(Mt:getUnchecked(3, 2) == -99.5, "getUnchecked transposed mismatch")
		Mt:setUnchecked(1, 2, 123.25)
		assert(M:get(2, 1) == 123.25, "setUnchecked transposed failed")

		local b1 = scratch.slot(99, 128)
		assert(buffer.len(b1) >= 128, "scratch.slot size too small")
		local b2 = scratch.slot(99, 64)
		assert(b2 == b1, "scratch.slot must reuse existing buffer when large enough")
		local b3 = scratch.slot(99, 512)
		assert(buffer.len(b3) >= 512, "scratch.slot must grow when minBytes exceeds current size")
		scratch.clear()
	end
end

--------------------------------------------------------------------------------
-- 2. BLAS (Step 2)
--------------------------------------------------------------------------------
local function testBLAS(): ()
	do
		local A = Matrix.from2D({
			{ 1, 2, 3 },
			{ 4, 5, 6 },
		})
		local B = Matrix.from2D({
			{ 10, 20, 30 },
			{ 40, 50, 60 },
		})

		assertMatrixEq(A:add(B), { { 11, 22, 33 }, { 44, 55, 66 } }, "A:add(B)", EPS_STRICT)
		assertMatrixEq(A + B, { { 11, 22, 33 }, { 44, 55, 66 } }, "A + B", EPS_STRICT)
		assertMatrixEq(B:sub(A), { { 9, 18, 27 }, { 36, 45, 54 } }, "B:sub(A)", EPS_STRICT)
		assertMatrixEq(B - A, { { 9, 18, 27 }, { 36, 45, 54 } }, "B - A", EPS_STRICT)
		assertMatrixEq(A:scale(2.5), { { 2.5, 5, 7.5 }, { 10, 12.5, 15 } }, "A:scale(2.5)", EPS_STRICT)
		assertMatrixEq(A * 2.5, { { 2.5, 5, 7.5 }, { 10, 12.5, 15 } }, "A * 2.5", EPS_STRICT)
		assertMatrixEq(2.5 * A, { { 2.5, 5, 7.5 }, { 10, 12.5, 15 } }, "2.5 * A", EPS_STRICT)
		assertMatrixEq(-A, { { -1, -2, -3 }, { -4, -5, -6 } }, "-A", EPS_STRICT)

		local C = Matrix.from2D({
			{ 7, 8 },
			{ 9, 10 },
			{ 11, 12 },
		})
		assertMatrixEq(A:mul(C), { { 58, 64 }, { 139, 154 } }, "A:mul(C)", EPS_STRICT)
		assertMatrixEq(A * C, { { 58, 64 }, { 139, 154 } }, "A * C", EPS_STRICT)
	end

	do
		local A = Matrix.from2D({
			{ 1, 2, 3, 4 },
			{ 5, 6, 7, 8 },
			{ 9, 10, 11, 12 },
		})
		local B = Matrix.from2D({
			{ 2, -1, 0, 3 },
			{ 4, 5, -2, 1 },
			{ -3, 2, 6, -4 },
			{ 1, 0, -1, 5 },
		})

		local At = A:transpose()
		local Bs = B:slice(2, 2, 4, 3)
		assert(not At:isContiguous() and not Bs:isContiguous(), "views must be non-contiguous")

		assertMatrixEq(At * Bs, {
			{ 15, 19 },
			{ 22, 22 },
			{ 29, 25 },
			{ 36, 28 },
		}, "A:transpose() * B:slice(2,2,4,3)", EPS_STRICT)

		local As = A:slice(1, 2, 3, 3)
		local Bts = B:transpose():slice(2, 2, 4, 3)
		assert(not As:isContiguous() and not Bts:isContiguous(), "As and Bts must be non-contiguous")

		assertMatrixEq(As + Bts, { { 7, 5 }, { 4, 13 }, { 11, 7 } }, "As + Bts", EPS_STRICT)
		assertMatrixEq(As - Bts, { { -3, 1 }, { 8, 1 }, { 9, 15 } }, "As - Bts", EPS_STRICT)
		assertMatrixEq(-2 * Bts, { { -10, -4 }, { 4, -12 }, { -2, 8 } }, "-2 * Bts", EPS_STRICT)

		local canvas = Matrix.zeros(5, 5)
		local outView = canvas:slice(2, 2, 3, 5):transpose()
		assert(not outView:isContiguous(), "outView must be non-contiguous")
		local origBuf = outView.buf

		Matrix.mulInto(outView, At, Bs)
		assert(outView.buf == origBuf, "mulInto must not allocate a new buffer")
		assertMatrixEq(outView, {
			{ 15, 19 },
			{ 22, 22 },
			{ 29, 25 },
			{ 36, 28 },
		}, "mulInto into non-contiguous view", EPS_STRICT)
		assertNear(canvas:get(1, 1), 0, "canvas boundary untouched", EPS_STRICT)
		assertNear(canvas:get(5, 5), 0, "canvas boundary untouched", EPS_STRICT)

		local target = As:clone()
		local targetBuf = target.buf
		Matrix.addInto(target, target, Bts)
		assert(target.buf == targetBuf, "addInto must reuse buffer")
		assertMatrixEq(target, { { 7, 5 }, { 4, 13 }, { 11, 7 } }, "addInto aliased", EPS_STRICT)

		Matrix.subInto(target, target, Bts)
		assertMatrixEq(target, { { 2, 3 }, { 6, 7 }, { 10, 11 } }, "subInto aliased", EPS_STRICT)

		Matrix.scaleInto(target, target, 0.5)
		assertMatrixEq(target, { { 1, 1.5 }, { 3, 3.5 }, { 5, 5.5 } }, "scaleInto aliased", EPS_STRICT)
	end

	do
		local A = Matrix.from2D({
			{ 1, 2, 3 },
			{ 4, 5, 6 },
			{ 7, 8, 9 },
		})
		local rowVec = A:slice(2, 1, 2, 3)
		local colVec = A:slice(1, 3, 3, 3)
		local transCol = colVec:transpose()

		assertNear(rowVec:dot(colVec), 96, "dot(1x3, 3x1)", EPS_STRICT)
		assertNear(colVec:dot(rowVec), 96, "dot(3x1, 1x3)", EPS_STRICT)
		assertNear(rowVec:dot(transCol), 96, "dot(1x3, transposed 1x3)", EPS_STRICT)
		assertNear(colVec:dot(colVec), 126, "dot(3x1, 3x1)", EPS_STRICT)
	end

	do
		local A = Matrix.zeros(3, 4)
		local B = Matrix.zeros(2, 3)
		local C = Matrix.zeros(4, 2)
		local badOut = Matrix.zeros(3, 3)

		assertThrows(function() local _ = A + B end, "add mismatch")
		assertThrows(function() local _ = A - B end, "sub mismatch")
		assertThrows(function() local _ = A * B end, "mul mismatch (3x4)*(2x3)")
		assertThrows(function() Matrix.addInto(badOut, A, A) end, "addInto out mismatch")
		assertThrows(function() Matrix.subInto(badOut, A, A) end, "subInto out mismatch")
		assertThrows(function() Matrix.scaleInto(badOut, A, 2) end, "scaleInto out mismatch")
		assertThrows(function() Matrix.mulInto(badOut, A, C) end, "mulInto out mismatch")

		local S = Matrix.eye(3)
		assertThrows(function() Matrix.mulInto(S, S, S) end, "mulInto buffer aliasing")

		assertThrows(function() A:dot(B) end, "dot non-vector")
		assertThrows(function() Matrix.zeros(1, 3):dot(Matrix.zeros(1, 4)) end, "dot length mismatch")
	end

	-- Numerical equivalence: gemmFastInto vs gemmNaiveInto across all fast-paths, tails, and KC tiles
	do
		local function makeDetMatrix(rows: number, cols: number, seed: number): Matrix.Matrix
			local m = Matrix.zeros(rows, cols)
			local s = seed
			for r = 1, rows do
				for c = 1, cols do
					s = (s * 1664525 + 1013904223) % 4294967296
					m:setUnchecked(r, c, (s / 2147483648) - 1.0)
				end
			end
			return m
		end

		local cases = {
			{ m = 3, p = 3, n = 3, label = "3x3 contiguous fast-path" },
			{ m = 4, p = 4, n = 4, label = "4x4 contiguous fast-path" },
			{ m = 8, p = 16, n = 16, label = "8x16 single block" },
			{ m = 16, p = 16, n = 16, label = "16x16 exact" },
			{ m = 21, p = 67, n = 39, label = "21x67x39 all 6 tail regions + multi-KC" },
			{ m = 70, p = 70, n = 70, label = "70x70 multi-KC" },
			{ m = 17, p = 515, n = 19, label = "17x515x19 p > 512 multi-KC tiling" },
		}

		for idx, tc in cases do
			local A = makeDetMatrix(tc.m, tc.p, 1000 + idx * 17)
			local B = makeDetMatrix(tc.p, tc.n, 2000 + idx * 31)
			local outFast = Matrix.zeros(tc.m, tc.n)
			local outNaive = Matrix.zeros(tc.m, tc.n)
			blas.gemmFastInto(outFast, A, B)
			blas.gemmNaiveInto(outNaive, A, B)
			assertMatricesNear(outFast, outNaive, "gemmFast vs naive: " .. tc.label, EPS_NUMERICAL)
		end

		-- Zero-copy B^T path (column-major contiguous B) with multi-KC
		do
			local A = makeDetMatrix(21, 70, 3001)
			local Borig = makeDetMatrix(39, 70, 3002)
			local Bt = Borig:transpose()
			local outFast = Matrix.zeros(21, 39)
			local outNaive = Matrix.zeros(21, 39)
			blas.gemmFastInto(outFast, A, Bt)
			blas.gemmNaiveInto(outNaive, A, Bt)
			assertMatricesNear(outFast, outNaive, "gemmFast vs naive: A * B^T multi-KC", EPS_NUMERICAL)
		end

		-- Non-contiguous A, B, and out views with multi-KC (p = 70 > KC)
		do
			local Abig = makeDetMatrix(25, 74, 4001)
			local Bbig = makeDetMatrix(74, 43, 4002)
			local As = Abig:slice(2, 3, 22, 72) -- 21x70 non-contiguous
			local Bs = Bbig:slice(2, 3, 71, 41) -- 70x39 non-contiguous
			local canvasFast = Matrix.zeros(45, 25)
			local canvasNaive = Matrix.zeros(45, 25)
			local outFast = canvasFast:slice(3, 2, 41, 22):transpose() -- 21x39 non-contiguous
			local outNaive = canvasNaive:slice(3, 2, 41, 22):transpose()
			assert(not As:isContiguous() and not Bs:isContiguous() and not outFast:isContiguous(), "views must be non-contiguous")
			blas.gemmFastInto(outFast, As, Bs)
			blas.gemmNaiveInto(outNaive, As, Bs)
			assertMatricesNear(outFast, outNaive, "gemmFast vs naive: non-contiguous A, B, out multi-KC", EPS_NUMERICAL)
		end

		-- Step 5: f32 vector SIMD GEMM vs f64 mulInto (tolerance < 1e-5)
		local EPS_F32 = 1e-5
		local simdCases = {
			{ m = 3, p = 3, n = 3, label = "3x3 small fallback" },
			{ m = 13, p = 17, n = 23, label = "13x17x23 non-multiple of 3/12" },
			{ m = 29, p = 19, n = 41, label = "29x19x41 all 7 SIMD regions" },
			{ m = 64, p = 64, n = 64, label = "64x64 square" },
		}
		for idx, tc in simdCases do
			local A = makeDetMatrix(tc.m, tc.p, 5000 + idx * 13)
			local B = makeDetMatrix(tc.p, tc.n, 6000 + idx * 29)
			local outF64 = Matrix.zeros(tc.m, tc.n)
			local outF32 = Matrix.zeros(tc.m, tc.n)
			Matrix.mulInto(outF64, A, B)
			Matrix.mulFastF32Into(outF32, A, B)
			assertMatricesNear(outF32, outF64, "mulFastF32Into vs f64: " .. tc.label, EPS_F32)
		end

		-- Non-contiguous A, B, and out views with mulFastF32Into & mulFastF32
		do
			local Abig = makeDetMatrix(35, 25, 6501)
			local Bbig = makeDetMatrix(25, 45, 6502)
			local As = Abig:slice(2, 3, 30, 21) -- 29x19 non-contiguous
			local Bs = Bbig:slice(2, 2, 20, 42) -- 19x41 non-contiguous
			local canvasF32 = Matrix.zeros(45, 35)
			local outF32 = canvasF32:slice(2, 2, 42, 30):transpose() -- 29x41 non-contiguous
			local outF64 = Matrix.zeros(29, 41)
			Matrix.mulInto(outF64, As, Bs)
			Matrix.mulFastF32Into(outF32, As, Bs)
			assertMatricesNear(outF32, outF64, "mulFastF32Into non-contiguous views", EPS_F32)
			assertMatricesNear(As:mulFastF32(Bs), outF64, "mulFastF32 allocating API", EPS_F32)
		end
	end
end


--------------------------------------------------------------------------------
-- 3. LU & Solvers (Step 3-A)
--------------------------------------------------------------------------------
local function testLUAndSolvers(): ()
	do
		local A = Matrix.from2D({
			{ 0, 2, 1 },
			{ 1, -2, -3 },
			{ -1, 1, 2 },
		})
		local A_orig = A:clone()

		local res = A:lu()
		assertMatricesNear(A, A_orig, "lu must not mutate original 3x3 A")

		for r = 1, 3 do
			for c = 1, 3 do
				if r == c then
					assertNear(res.L:get(r, c), 1, "L diagonal")
				elseif r < c then
					assertNear(res.L:get(r, c), 0, "L upper must be 0")
				else
					assertNear(res.U:get(r, c), 0, "U lower must be 0")
				end
			end
		end
		assertMatricesNear(permuteRows(A, res.piv), res.L * res.U, "3x3 PA = LU")

		local b = Matrix.from2D({ { -8 }, { 0 }, { 3 } })
		local x = Matrix.solve(A, b)
		assertMatricesNear(A * x, b, "3x3 A * solve(A, b) == b")

		local B_multi = Matrix.from2D({
			{ -8, 1 },
			{ 0, -2 },
			{ 3, 5 },
		})
		local X_multi = Matrix.solve(A, B_multi)
		assertMatricesNear(A * X_multi, B_multi, "3x3 A * solve(A, B_multi) == B_multi")

		local Ainv = A:inv()
		local I3 = Matrix.eye(3)
		assertMatricesNear(A * Ainv, I3, "3x3 A * A:inv() == I")
		assertMatricesNear(Ainv * A, I3, "3x3 A:inv() * A == I")

		assertNear(A:det(), 1, "3x3 det(A)")
		assertNear(Ainv:det(), 1, "3x3 det(A^-1)")
	end

	do
		local A = Matrix.from2D({
			{ 2, 1, 1, 0 },
			{ 4, 3, 3, 1 },
			{ 8, 7, 9, 5 },
			{ 6, 7, 9, 8 },
		})
		local b = Matrix.from2D({ { 1 }, { 2 }, { 3 }, { 4 } })

		local res = A:lu()
		assertMatricesNear(permuteRows(A, res.piv), res.L * res.U, "4x4 PA = LU")

		local x = Matrix.solve(A, b)
		assertMatricesNear(A * x, b, "4x4 A * solve(A, b) == b")

		local Ainv = A:inv()
		local I4 = Matrix.eye(4)
		assertMatricesNear(A * Ainv, I4, "4x4 A * A:inv() == I")
		assertMatricesNear(Ainv * A, I4, "4x4 A:inv() * A == I")

		assertNear(A:det(), 8, "4x4 det(A)")
		assertNear(A:det() * Ainv:det(), 1, "4x4 det(A) * det(A^-1) == 1")
	end

	-- 2x2 fast-path inv (contiguous, strided, singular, NaN) and strided 4x4 inv
	do
		local A2 = Matrix.from2D({
			{ 4, 7 },
			{ 2, 6 },
		})
		local A2inv = A2:inv()
		assertMatricesNear(A2 * A2inv, Matrix.eye(2), "2x2 A * A:inv() == I")
		assertMatricesNear(A2inv * A2, Matrix.eye(2), "2x2 A:inv() * A == I")

		local A2t = A2:transpose()
		assert(not A2t:isContiguous(), "A2t must be non-contiguous")
		local A2tInv = A2t:inv()
		assertMatricesNear(A2t * A2tInv, Matrix.eye(2), "strided 2x2 A^T * inv == I")

		assertThrows(function() Matrix.from2D({ { 1, 2 }, { 2, 4 } }):inv() end, "singular 2x2 inv()")
		assertThrows(function() Matrix.from2D({ { 1, 0 }, { 0, 1e-13 } }):inv() end, "nearly singular 2x2 inv()")
		assertThrows(function() Matrix.from2D({ { 0 / 0, 1 }, { 1, 2 } }):inv() end, "NaN 2x2 inv()")

		local big4 = Matrix.from2D({
			{ 9, 9, 9, 9, 9, 9 },
			{ 9, 2, 1, 1, 0, 9 },
			{ 9, 4, 3, 3, 1, 9 },
			{ 9, 8, 7, 9, 5, 9 },
			{ 9, 6, 7, 9, 8, 9 },
			{ 9, 9, 9, 9, 9, 9 },
		})
		local A4_view = big4:slice(2, 2, 5, 5):transpose()
		assert(not A4_view:isContiguous(), "A4_view must be non-contiguous")
		local A4_view_inv = A4_view:inv()
		assertMatricesNear(A4_view * A4_view_inv, Matrix.eye(4), "strided 4x4 A_view * inv == I")
		assertMatricesNear(A4_view_inv * A4_view, Matrix.eye(4), "strided 4x4 inv * A_view == I")
	end

	do
		local big = Matrix.from2D({
			{ 99, 99, 99, 99, 99 },
			{ 99, 3, 1, 2, 99 },
			{ 99, 2, 6, -1, 99 },
			{ 99, -1, 2, 5, 99 },
			{ 99, 99, 99, 99, 99 },
		})
		local A_view = big:slice(2, 2, 4, 4):transpose()
		assert(not A_view:isContiguous(), "A_view must be non-contiguous")

		local b_big = Matrix.from2D({
			{ 0, 5, 7, -3, 0 },
		})
		local b_view = b_big:slice(1, 2, 1, 4):transpose()

		local x = Matrix.solve(A_view, b_view)
		assertMatricesNear(A_view * x, b_view, "strided A_view * solve == b_view")

		local Ainv = A_view:inv()
		assertMatricesNear(A_view * Ainv, Matrix.eye(3), "strided A_view * inv == I")
		assertNear(A_view:det() * Ainv:det(), 1, "strided det(A) * det(A^-1) == 1")
	end

	do
		local S3 = Matrix.from2D({
			{ 1, 2, 3 },
			{ 4, 5, 6 },
			{ 5, 7, 9 },
		})
		local b3 = Matrix.from2D({ { 1 }, { 2 }, { 3 } })

		assertThrows(function() S3:lu() end, "singular 3x3 lu()")
		assertThrows(function() Matrix.solve(S3, b3) end, "singular 3x3 solve()")
		assertThrows(function() S3:inv() end, "singular 3x3 inv()")
		assertNear(S3:det(), 0, "singular 3x3 det() == 0")

		local nearSingular = Matrix.from2D({
			{ 1, 0, 0 },
			{ 0, 1, 0 },
			{ 0, 0, 1e-13 },
		})
		assertThrows(function() nearSingular:lu() end, "nearly singular lu()")
		assertThrows(function() Matrix.solve(nearSingular, b3) end, "nearly singular solve()")
		assertThrows(function() nearSingular:inv() end, "nearly singular inv()")
		assertNear(nearSingular:det(), 0, "nearly singular det() == 0")

		local Z4 = Matrix.zeros(4, 4)
		assertThrows(function() Z4:lu() end, "zero 4x4 lu()")
		assertThrows(function() Z4:inv() end, "zero 4x4 inv()")

		local rect = Matrix.zeros(3, 4)
		assertThrows(function() rect:lu() end, "non-square lu()")
		assertThrows(function() rect:inv() end, "non-square inv()")
		assertThrows(function() rect:det() end, "non-square det()")
		assertThrows(function() Matrix.solve(rect, b3) end, "non-square solve()")
		assertThrows(function() Matrix.solve(Matrix.eye(3), Matrix.zeros(4, 1)) end, "solve rhs rows mismatch")
	end

	-- Step 4: getri inv, solveInto, and reusable LUFactor (16x16)
	do
		local n = 16
		local A = Matrix.zeros(n, n)
		local b = Matrix.zeros(n, 3)
		local s = 12345
		for r = 1, n do
			for c = 1, n do
				s = (s * 1664525 + 1013904223) % 4294967296
				local v = (s / 2147483648) - 1.0
				if r == c then
					v += 6.0
				end
				A:setUnchecked(r, c, v)
			end
			for k = 1, 3 do
				s = (s * 1664525 + 1013904223) % 4294967296
				b:setUnchecked(r, k, (s / 2147483648) - 1.0)
			end
		end

		local Ainv = A:inv()
		assertMatricesNear(A * Ainv, Matrix.eye(n), "16x16 getri A * A:inv() == I")
		assertMatricesNear(Ainv * A, Matrix.eye(n), "16x16 getri A:inv() * A == I")

		local xOut = Matrix.zeros(n, 3)
		local origBuf = xOut.buf
		Matrix.solveInto(xOut, A, b)
		assert(xOut.buf == origBuf, "solveInto must reuse output buffer")
		assertMatricesNear(A * xOut, b, "16x16 solveInto A * x == b")

		local factor = A:luFactor()
		local xFac = Matrix.zeros(n, 3)
		factor:solveInto(xFac, b)
		assertMatricesNear(xFac, xOut, "LUFactor:solveInto == Matrix.solveInto")
		assertMatricesNear(factor:solve(b), xOut, "LUFactor:solve == Matrix.solveInto")
		assertMatricesNear(factor:inv(), Ainv, "LUFactor:inv == Matrix:inv")
		assertNear(factor:det(), A:det(), "LUFactor:det == Matrix:det", 1e-6)
	end
end


--------------------------------------------------------------------------------
-- 4. Cholesky & QR (Step 3-B)
--------------------------------------------------------------------------------
local function testCholeskyAndQR(): ()
	do
		local A3 = Matrix.from2D({
			{ 4, 12, -16 },
			{ 12, 37, -43 },
			{ -16, -43, 98 },
		})
		local A3_orig = A3:clone()
		local L3 = A3:cholesky()
		assertMatricesNear(A3, A3_orig, "cholesky must not mutate input")

		for r = 1, 3 do
			for c = r + 1, 3 do
				assertNear(L3:get(r, c), 0, "L3 upper must be 0")
			end
		end
		assertMatricesNear(L3 * L3:transpose(), A3, "3x3 L * L^T == A")

		local b3 = Matrix.from2D({ { 1 }, { 2 }, { 3 } })
		local x3 = Matrix.choleskySolve(A3, b3)
		assertMatricesNear(A3 * x3, b3, "3x3 A * choleskySolve(A, b) == b")
		assertMatricesNear(x3, Matrix.solve(A3, b3), "3x3 choleskySolve == LU solve")

		local M = Matrix.from2D({
			{ 2, -1, 0, 1 },
			{ 1, 3, -1, 0 },
			{ 0, 1, 4, -2 },
			{ -1, 0, 1, 5 },
		})
		local A4 = M:transpose() * M
		local B4 = Matrix.from2D({
			{ 1, 5 },
			{ -2, 3 },
			{ 4, -1 },
			{ 0, 2 },
		})
		local L4 = A4:cholesky()
		assertMatricesNear(L4 * L4:transpose(), A4, "4x4 L * L^T == A")
		assertMatricesNear(A4 * Matrix.choleskySolve(A4, B4), B4, "4x4 A * choleskySolve == B")

		assertThrows(function() Matrix.from2D({ { 4, 1 }, { 2, 4 } }):cholesky() end, "non-symmetric")
		assertThrows(function() Matrix.from2D({ { 1, 2 }, { 2, 1 } }):cholesky() end, "indefinite")
		assertThrows(function() Matrix.from2D({ { 1, 1 }, { 1, 1 } }):cholesky() end, "semidefinite")
		assertThrows(function() Matrix.zeros(3, 4):cholesky() end, "non-square cholesky")
	end

	do
		local cases = {
			{
				name = "3x3 square",
				mat = Matrix.from2D({
					{ 12, -51, 4 },
					{ 6, 167, -68 },
					{ -4, 24, -41 },
				}),
			},
			{
				name = "5x3 tall",
				mat = Matrix.from2D({
					{ 1, -1, 4 },
					{ 1, 4, -2 },
					{ 1, 4, 2 },
					{ 1, -1, 0 },
					{ 2, 3, -5 },
				}),
			},
			{
				name = "3x5 wide",
				mat = Matrix.from2D({
					{ 1, 2, 3, 4, 5 },
					{ 2, -1, 0, 3, 1 },
					{ -1, 4, 2, -2, 6 },
				}),
			},
		}

		for _, tc in cases do
			local A = tc.mat
			local A_orig = A:clone()
			local res = A:qr()
			local k = math.min(A.rows, A.cols)

			assertMatricesNear(A, A_orig, tc.name .. " qr must not mutate input")
			assert(res.Q.rows == A.rows and res.Q.cols == k, tc.name .. " Q shape")
			assert(res.R.rows == k and res.R.cols == A.cols, tc.name .. " R shape")

			for r = 1, res.R.rows do
				for c = 1, math.min(r - 1, res.R.cols) do
					assertNear(res.R:get(r, c), 0, tc.name .. " R lower must be 0")
				end
			end

			assertMatricesNear(res.Q:transpose() * res.Q, Matrix.eye(k), tc.name .. " Q^T * Q == I")
			assertMatricesNear(res.Q * res.R, A, tc.name .. " Q * R == A")
		end

		local big = Matrix.from2D({
			{ 0, 1, 2, 3, 0 },
			{ 0, 4, -1, 5, 0 },
			{ 0, -2, 3, 1, 0 },
			{ 0, 6, 2, -4, 0 },
		})
		local view = big:slice(1, 2, 4, 4)
		assert(not view:isContiguous(), "QR view must be non-contiguous")
		local res = view:qr()
		assertMatricesNear(res.Q:transpose() * res.Q, Matrix.eye(3), "strided QR Q^T * Q == I")
		assertMatricesNear(res.Q * res.R, view, "strided QR Q * R == A")
	end

	do
		local xs = { -2, -1, 0, 1, 2, 3 }
		local noise = { 0.15, -0.25, 0.1, 0.2, -0.3, 0.1 }
		local A_line = Matrix.zeros(#xs, 2)
		local b_line = Matrix.zeros(#xs, 1)
		for i = 1, #xs do
			local x = xs[i]
			A_line:set(i, 1, 1)
			A_line:set(i, 2, x)
			b_line:set(i, 1, 2.5 * x - 1.2 + noise[i])
		end

		local coefLine = Matrix.lstsq(A_line, b_line)
		local normalLine = Matrix.choleskySolve(A_line:transpose() * A_line, A_line:transpose() * b_line)
		assertMatricesNear(coefLine, normalLine, "line fit lstsq == normal equations")
		assertMatricesNear(A_line:transpose() * (b_line - A_line * coefLine), Matrix.zeros(2, 1), "line fit A^T * r == 0")

		local A_poly = Matrix.zeros(8, 3)
		local B_poly = Matrix.zeros(8, 2)
		for i = 1, 8 do
			local x = -3 + (i - 1) * 0.9
			local yExact = 4.2 - 3.0 * x + 1.5 * x * x
			local yNoisy = yExact + (if i % 2 == 0 then 0.05 else -0.05) * i
			A_poly:set(i, 1, 1)
			A_poly:set(i, 2, x)
			A_poly:set(i, 3, x * x)
			B_poly:set(i, 1, yExact)
			B_poly:set(i, 2, yNoisy)
		end

		local coefPoly = Matrix.lstsq(A_poly, B_poly)
		assertNear(coefPoly:get(1, 1), 4.2, "poly c0")
		assertNear(coefPoly:get(2, 1), -3.0, "poly c1")
		assertNear(coefPoly:get(3, 1), 1.5, "poly c2")

		local normalPoly = Matrix.choleskySolve(A_poly:transpose() * A_poly, A_poly:transpose() * B_poly)
		assertMatricesNear(coefPoly, normalPoly, "poly fit lstsq == normal equations")
		assertMatricesNear(A_poly:transpose() * (B_poly - A_poly * coefPoly), Matrix.zeros(3, 2), "poly fit A^T * r == 0")

		assertThrows(function() Matrix.lstsq(Matrix.zeros(2, 3), Matrix.zeros(2, 1)) end, "lstsq m < n")
		assertThrows(function() Matrix.lstsq(Matrix.zeros(4, 2), Matrix.zeros(3, 1)) end, "lstsq rows mismatch")
		local rankDef = Matrix.from2D({ { 1, 2 }, { 2, 4 }, { 3, 6 } })
		assertThrows(function() Matrix.lstsq(rankDef, Matrix.from2D({ { 1 }, { 2 }, { 3 } })) end, "lstsq rank-deficient")
	end

	-- Step 4: choleskySolveInto, CholeskyFactor, lstsqInto, and compressed-v QR (20x12)
	do
		local n = 16
		local R = Matrix.zeros(n, n)
		local b = Matrix.zeros(n, 2)
		local s = 54321
		for r = 1, n do
			for c = 1, n do
				s = (s * 1664525 + 1013904223) % 4294967296
				R:setUnchecked(r, c, (s / 2147483648) - 1.0)
			end
			for k = 1, 2 do
				s = (s * 1664525 + 1013904223) % 4294967296
				b:setUnchecked(r, k, (s / 2147483648) - 1.0)
			end
		end
		local SPD = R * R:transpose()
		for i = 1, n do
			SPD:setUnchecked(i, i, SPD:getUnchecked(i, i) + n)
		end

		local xOut = Matrix.zeros(n, 2)
		local origBuf = xOut.buf
		Matrix.choleskySolveInto(xOut, SPD, b)
		assert(xOut.buf == origBuf, "choleskySolveInto must reuse output buffer")
		assertMatricesNear(SPD * xOut, b, "16x16 choleskySolveInto SPD * x == b")

		local cFactor = SPD:choleskyFactor()
		local xFac = Matrix.zeros(n, 2)
		cFactor:solveInto(xFac, b)
		assertMatricesNear(xFac, xOut, "CholeskyFactor:solveInto == choleskySolveInto")
		assertMatricesNear(cFactor:solve(b), xOut, "CholeskyFactor:solve == choleskySolveInto")

		local A20 = Matrix.zeros(20, 12)
		local b20 = Matrix.zeros(20, 2)
		for r = 1, 20 do
			for c = 1, 12 do
				s = (s * 1664525 + 1013904223) % 4294967296
				A20:setUnchecked(r, c, (s / 2147483648) - 1.0)
			end
			for k = 1, 2 do
				s = (s * 1664525 + 1013904223) % 4294967296
				b20:setUnchecked(r, k, (s / 2147483648) - 1.0)
			end
		end
		local qrRes = A20:qr()
		assertMatricesNear(qrRes.Q:transpose() * qrRes.Q, Matrix.eye(12), "20x12 QR Q^T * Q == I")
		assertMatricesNear(qrRes.Q * qrRes.R, A20, "20x12 QR Q * R == A")

		local xLst = Matrix.zeros(12, 2)
		local lstBuf = xLst.buf
		Matrix.lstsqInto(xLst, A20, b20)
		assert(xLst.buf == lstBuf, "lstsqInto must reuse output buffer")
		assertMatricesNear(A20:transpose() * (b20 - A20 * xLst), Matrix.zeros(12, 2), "20x12 lstsqInto normal eq")
	end
end


--------------------------------------------------------------------------------
-- 5. Utilities (Step 5-A)
--------------------------------------------------------------------------------
local function testUtilities(): ()
	do
		scratch.clear()
		local b1 = scratch.acquire(100)
		assert(buffer.len(b1) == 128, "bucket should round up to 128")
		scratch.release(b1)

		local b2 = scratch.acquire(120)
		assert(b2 == b1, "scratch pool should reuse released buffer of same bucket")
		scratch.release(b2)
	end

	do
		local D1 = Matrix.diag({ 2, -5, 8 })
		assertMatrixEq(D1, {
			{ 2, 0, 0 },
			{ 0, -5, 0 },
			{ 0, 0, 8 },
		}, "diag(array)", EPS_STRICT)

		local rowVec = Matrix.from2D({ { 3, 4, 5 } })
		assertMatrixEq(Matrix.diag(rowVec), {
			{ 3, 0, 0 },
			{ 0, 4, 0 },
			{ 0, 0, 5 },
		}, "diag(1x3)", EPS_STRICT)

		local colVec = rowVec:transpose()
		assertMatrixEq(Matrix.diag(colVec), {
			{ 3, 0, 0 },
			{ 0, 4, 0 },
			{ 0, 0, 5 },
		}, "diag(3x1 transposed)", EPS_STRICT)

		local M = Matrix.from2D({
			{ 10, 2, 3 },
			{ 4, 20, 6 },
			{ 7, 8, 30 },
		})
		assertMatrixEq(Matrix.diag(M), { { 10 }, { 20 }, { 30 } }, "diag(square matrix)", EPS_STRICT)
		assertMatrixEq(Matrix.diag(M:transpose()), { { 10 }, { 20 }, { 30 } }, "diag(transposed square)", EPS_STRICT)

		assertThrows(function() Matrix.diag({}) end, "diag empty array")
		assertThrows(function() Matrix.diag(Matrix.zeros(2, 3)) end, "diag non-square 2x3")
	end

	do
		local A = Matrix.from2D({
			{ 1, 2 },
			{ 3, 4 },
		})
		local B = Matrix.from2D({
			{ 5, 6, 7 },
			{ 8, 9, 10 },
		})
		local C = Matrix.from2D({
			{ 11, 12 },
		}):transpose()

		local H = Matrix.hstack({ A:transpose(), B:slice(1, 2, 2, 3), C })
		assertMatrixEq(H, {
			{ 1, 3, 6, 7, 11 },
			{ 2, 4, 9, 10, 12 },
		}, "hstack mixed views", EPS_STRICT)

		local V = Matrix.vstack({ A, A:transpose(), Matrix.from2D({ { 99, 100 } }) })
		assertMatrixEq(V, {
			{ 1, 2 },
			{ 3, 4 },
			{ 1, 3 },
			{ 2, 4 },
			{ 99, 100 },
		}, "vstack mixed views", EPS_STRICT)

		assertThrows(function() Matrix.hstack({}) end, "hstack empty")
		assertThrows(function() Matrix.vstack({}) end, "vstack empty")
		assertThrows(function() Matrix.hstack({ Matrix.zeros(2, 3), Matrix.zeros(3, 3) }) end, "hstack row mismatch")
		assertThrows(function() Matrix.vstack({ Matrix.zeros(2, 3), Matrix.zeros(2, 4) }) end, "vstack col mismatch")
	end

	do
		local A = Matrix.from2D({
			{ 1, -2, 3 },
			{ -4, 5, -6 },
			{ 7, -8, 9 },
		})
		assertNear(A:trace(), 15, "trace(A)", EPS_STRICT)
		assertNear(A:transpose():trace(), 15, "trace(A^T)", EPS_STRICT)
		assertThrows(function() Matrix.zeros(2, 3):trace() end, "trace non-square")

		local N = Matrix.from2D({
			{ 1, -7 },
			{ -2, -3 },
		})
		assertNear(N:norm(), math.sqrt(63), "norm default (fro)", EPS_STRICT)
		assertNear(N:norm("fro"), math.sqrt(63), "norm fro", EPS_STRICT)
		assertNear(N:norm("l1"), 10, "norm l1", EPS_STRICT)
		assertNear(N:norm("linf"), 8, "norm linf", EPS_STRICT)

		local Nt = N:transpose()
		assertNear(Nt:norm("fro"), math.sqrt(63), "norm(N^T, fro)", EPS_STRICT)
		assertNear(Nt:norm("l1"), 8, "norm(N^T, l1)", EPS_STRICT)
		assertNear(Nt:norm("linf"), 10, "norm(N^T, linf)", EPS_STRICT)

		local v = Matrix.from2D({ { 3 }, { -4 }, { 0 } })
		assertNear(v:norm("fro"), 5, "vector fro", EPS_STRICT)
		assertNear(v:norm("l1"), 7, "vector l1", EPS_STRICT)
		assertNear(v:norm("linf"), 4, "vector linf", EPS_STRICT)
		assertNear(Matrix.zeros(3, 3):norm("fro"), 0, "zero matrix fro", EPS_STRICT)
	end

	do
		local M = Matrix.from2D({
			{ 1, 2, 3 },
			{ 4, 5, 6 },
		})
		local mapped = M:map(function(val: number, r: number, c: number): number
			return val * 10 + r * 2 + c
		end)
		assertMatrixEq(M, { { 1, 2, 3 }, { 4, 5, 6 } }, "map preserves original", EPS_STRICT)
		assertMatrixEq(mapped, {
			{ 13, 24, 35 },
			{ 45, 56, 67 },
		}, "map result", EPS_STRICT)

		local sub = M:slice(1, 2, 2, 3):transpose()
		sub:mapInPlace(function(val: number, r: number, c: number): number
			return -val + r - c
		end)
		assertMatrixEq(M, {
			{ 1, -2, -2 },
			{ 4, -6, -6 },
		}, "mapInPlace on strided view mutates underlying buffer", EPS_STRICT)
	end
end


--------------------------------------------------------------------------------
-- 6. Eigen & SVD (Step 5-B & Step 5-C)
--------------------------------------------------------------------------------
local function verifyEigh(A: Matrix.Matrix, label: string): Matrix.EighResult
	local n = A.rows
	local A_orig = A:clone()
	local res = A:eigh()

	assertMatricesNear(A, A_orig, label .. " preserves input")
	assert(#res.values == n, label .. " eigenvalue count")
	assert(res.vectors.rows == n and res.vectors.cols == n, label .. " eigenvector shape")

	for i = 1, n - 1 do
		assert(
			res.values[i] >= res.values[i + 1] - 1e-12,
			string.format("%s eigenvalues not descending at %d: %.6g < %.6g", label, i, res.values[i], res.values[i + 1])
		)
	end

	local V = res.vectors
	local I = Matrix.eye(n)
	assertMatricesNear(V:transpose() * V, I, label .. " V^T * V == I")
	assertMatricesNear(V * V:transpose(), I, label .. " V * V^T == I")

	local D = Matrix.diag(res.values)
	assertMatricesNear(V * D * V:transpose(), A, label .. " V * diag(values) * V^T == A")
	assertMatricesNear(A * V, V * D, label .. " A * V == V * D")

	local eigSum = 0
	for _, v in res.values do
		eigSum += v
	end
	assertNear(eigSum, A:trace(), label .. " sum(values) == trace(A)")

	return res
end

local function verifySVDAndPinv(A: Matrix.Matrix, expectedRank: number, label: string): Matrix.SVDResult
	local m = A.rows
	local n = A.cols
	local k = math.min(m, n)
	local A_orig = A:clone()

	local res = A:svd()
	local U = res.U
	local S = res.S
	local V = res.V

	assertMatricesNear(A, A_orig, label .. " preserves input")
	assert(U.rows == m and U.cols == k, label .. " U shape")
	assert(#S == k, label .. " S length")
	assert(V.rows == n and V.cols == k, label .. " V shape")

	for i = 1, k do
		assert(S[i] >= 0, label .. " singular value must be non-negative")
		if i < k then
			assert(S[i] >= S[i + 1] - 1e-12, label .. " singular values must be descending")
		end
	end

	local Ik = Matrix.eye(k)
	assertMatricesNear(U:transpose() * U, Ik, label .. " U^T * U == I")
	assertMatricesNear(V:transpose() * V, Ik, label .. " V^T * V == I")

	local reconstructed = U * Matrix.diag(S) * V:transpose()
	assertMatricesNear(reconstructed, A, label .. " U * diag(S) * V^T == A")

	assert(A:rank() == expectedRank, string.format("%s rank: expected %d, got %d", label, expectedRank, A:rank()))

	local Ap = A:pinv()
	assert(Ap.rows == n and Ap.cols == m, label .. " pinv shape")
	assertMatricesNear(A * Ap * A, A, label .. " A * A^+ * A == A")
	assertMatricesNear(Ap * A * Ap, Ap, label .. " A^+ * A * A^+ == A^+")

	local AAp = A * Ap
	local ApA = Ap * A
	assertMatricesNear(AAp, AAp:transpose(), label .. " (A * A^+)^T == A * A^+")
	assertMatricesNear(ApA, ApA:transpose(), label .. " (A^+ * A)^T == A^+ * A")

	return res
end


local function testEigenAndSVD(): ()
	do
		local r1 = verifyEigh(Matrix.from2D({ { -7.5 } }), "1x1")
		assertNear(r1.values[1], -7.5, "1x1 eigenvalue")

		local rDiag = verifyEigh(Matrix.diag({ -2, 5, 5, 1 }), "diagonal with multiplicity")
		assertNear(rDiag.values[1], 5, "diag eig 1")
		assertNear(rDiag.values[2], 5, "diag eig 2")
		assertNear(rDiag.values[3], 1, "diag eig 3")
		assertNear(rDiag.values[4], -2, "diag eig 4")
	end

	do
		local A3 = Matrix.from2D({
			{ 4, 1, -2 },
			{ 1, 2, 0 },
			{ -2, 0, 3 },
		})
		verifyEigh(A3, "3x3 symmetric")

		local A4 = Matrix.from2D({
			{ 1, -3, 2, 0.5 },
			{ -3, -2, 4, -1 },
			{ 2, 4, 3, 2.5 },
			{ 0.5, -1, 2.5, -4 },
		})
		verifyEigh(A4, "4x4 indefinite symmetric")
	end

	do
		local big = Matrix.from2D({
			{ 0, 0, 0, 0, 0 },
			{ 0, 6, -2, 1, 0 },
			{ 0, -2, 5, 3, 0 },
			{ 0, 1, 3, -1, 0 },
			{ 0, 0, 0, 0, 0 },
		})
		local view = big:slice(2, 2, 4, 4):transpose()
		assert(not view:isContiguous(), "eigh view must be non-contiguous")
		verifyEigh(view, "3x3 strided symmetric")
	end

	do
		local seed = 987654321
		local function nextRand(): number
			seed = (seed * 1103515245 + 12345) % 2147483648
			return (seed / 1073741824) - 1.0
		end

		local n = 8
		local R = Matrix.zeros(n, n)
		for r = 1, n do
			for c = 1, n do
				R:set(r, c, nextRand() * 5)
			end
		end
		local A8 = 0.5 * (R + R:transpose())
		verifyEigh(A8, "8x8 random symmetric")
	end

	do
		assertThrows(function() Matrix.zeros(3, 4):eigh() end, "non-square eigh")
		local nonSym = Matrix.from2D({
			{ 1, 2, 3 },
			{ 2, 4, 5 },
			{ 3, 5.001, 6 },
		})
		assertThrows(function() nonSym:eigh() end, "non-symmetric eigh")
	end

	do
		local A = Matrix.from2D({
			{ 1, 2, -1 },
			{ 3, -1, 4 },
			{ -2, 5, 0 },
			{ 4, 1, 2 },
			{ 0, -3, 6 },
		})
		local res = verifySVDAndPinv(A, 3, "5x3 tall")
		assertNear(A:cond(), res.S[1] / res.S[3], "5x3 cond")

		local b = Matrix.from2D({ { 1 }, { -2 }, { 3 }, { 0.5 }, { 4 } })
		assertMatricesNear(A:pinv() * b, Matrix.lstsq(A, b), "5x3 pinv(A)*b == lstsq(A,b)")
	end

	do
		local A = Matrix.from2D({
			{ 2, -1, 3, 0, 4 },
			{ -1, 5, 2, -3, 1 },
			{ 3, 1, -4, 2, 6 },
		})
		local res = verifySVDAndPinv(A, 3, "3x5 wide")
		assertNear(A:cond(), res.S[1] / res.S[3], "3x5 cond")
		assertMatricesNear(A * A:pinv(), Matrix.eye(3), "3x5 A * pinv(A) == I")
	end

	do
		local R2 = Matrix.from2D({
			{ 1, 2, 5 },
			{ 3, -1, 1 },
			{ -2, 4, 6 },
			{ 5, 0, 5 },
		})
		verifySVDAndPinv(R2, 2, "4x3 rank-2")

		local u = Matrix.from2D({ { 2 }, { -1 }, { 3 } })
		local v = Matrix.from2D({ { 1, -2, 4, 0.5 } })
		local R1 = u * v
		verifySVDAndPinv(R1, 1, "3x4 rank-1")

		local S3 = Matrix.from2D({
			{ 1, 2, 3 },
			{ 4, 5, 6 },
			{ 5, 7, 9 },
		})
		verifySVDAndPinv(S3, 2, "3x3 singular rank-2")
		assert(S3:cond() == math.huge or S3:cond() > 1e12, "singular cond should be huge/inf")

		local Z = Matrix.zeros(3, 3)
		verifySVDAndPinv(Z, 0, "3x3 zero rank-0")
		assert(Z:cond() == math.huge, "zero matrix cond must be inf")
		assertMatricesNear(Z:pinv(), Z, "pinv(0) == 0")
	end

	do
		local big = Matrix.from2D({
			{ 0, 0, 0, 0, 0 },
			{ 0, 3, 1, 2, 0 },
			{ 0, 2, 6, -1, 0 },
			{ 0, -1, 2, 5, 0 },
			{ 0, 0, 0, 0, 0 },
		})
		local view = big:slice(2, 2, 4, 4):transpose()
		assert(not view:isContiguous(), "SVD view must be non-contiguous")

		verifySVDAndPinv(view, 3, "3x3 strided invertible")
		assertMatricesNear(view:pinv(), view:inv(), "invertible pinv == inv")
	end

	-- Step 3: Large (n > 8) Householder tridiagonal + STEQR eigh, and bidiagonal + BDSQR svd
	do
		local function makeDet(rows: number, cols: number, seed: number): Matrix.Matrix
			local m = Matrix.zeros(rows, cols)
			local s = seed
			for r = 1, rows do
				for c = 1, cols do
					s = (s * 1664525 + 1013904223) % 4294967296
					m:setUnchecked(r, c, (s / 2147483648) - 1.0)
				end
			end
			return m
		end

		-- n = 16 and n = 24 symmetric eigh (Householder + STEQR)
		for _, n in { 16, 24 } do
			local R = makeDet(n, n, 7000 + n)
			local S = 0.5 * (R + R:transpose())
			verifyEigh(S, string.format("%dx%d symmetric tridiag+steqr", n, n))
		end

		-- n > 8 SVD: square 16x16, tall 20x12, wide 12x20, rank-deficient 14x14 (rank 9)
		verifySVDAndPinv(makeDet(16, 16, 8001), 16, "16x16 bidiag+bdsqr square")
		verifySVDAndPinv(makeDet(20, 12, 8002), 12, "20x12 bidiag+bdsqr tall")
		verifySVDAndPinv(makeDet(12, 20, 8003), 12, "12x20 bidiag+bdsqr wide")

		local L14 = makeDet(14, 9, 8004)
		local R14 = makeDet(9, 14, 8005)
		local rankDef14 = L14 * R14
		verifySVDAndPinv(rankDef14, 9, "14x14 bidiag+bdsqr rank-9")
	end
end

--------------------------------------------------------------------------------
-- Runner
--------------------------------------------------------------------------------
type TestSection = {
	name: string,
	fn: () -> (),
}

local sections: { TestSection } = {
	{ name = "Core & Views", fn = testCoreAndViews },
	{ name = "BLAS", fn = testBLAS },
	{ name = "LU & Solvers", fn = testLUAndSolvers },
	{ name = "Cholesky & QR", fn = testCholeskyAndQR },
	{ name = "Utilities", fn = testUtilities },
	{ name = "Eigen & SVD", fn = testEigenAndSVD },
}

print("=== linalu Test Suite ===")

local totalStart = os.clock()
local passedCount = 0
local failures: { string } = {}

for _, section in sections do
	local t0 = os.clock()
	local ok, err = pcall(section.fn)
	local elapsedMs = (os.clock() - t0) * 1000
	if ok then
		passedCount += 1
		print(string.format("[PASS] %-16s (%.2f ms)", section.name, elapsedMs))
	else
		table.insert(failures, string.format("%s: %s", section.name, tostring(err)))
		print(string.format("[FAIL] %-16s (%.2f ms)\n       %s", section.name, elapsedMs, tostring(err)))
	end
end

local totalMs = (os.clock() - totalStart) * 1000
print("-------------------------")
print(string.format("Result: %d/%d sections passed in %.2f ms", passedCount, #sections, totalMs))

if #failures > 0 then
	error(string.format("Test suite failed (%d section(s)):\n- %s", #failures, table.concat(failures, "\n- ")))
end

return true

