--!strict

local Matrix = require("../src/Matrix")

local EPS = 1e-9

local function assertNear(actual: number, expected: number, label: string): ()
	assert(
		math.abs(actual - expected) < EPS,
		string.format("%s: expected %.12g, got %.12g (diff=%.3e)", label, expected, actual, math.abs(actual - expected))
	)
end

local function assertMatricesNear(actual: Matrix.Matrix, expected: Matrix.Matrix, label: string): ()
	assert(
		actual.rows == expected.rows and actual.cols == expected.cols,
		string.format("%s: shape mismatch (%dx%d vs %dx%d)", label, actual.rows, actual.cols, expected.rows, expected.cols)
	)
	for r = 1, actual.rows do
		for c = 1, actual.cols do
			assertNear(actual:get(r, c), expected:get(r, c), string.format("%s(%d,%d)", label, r, c))
		end
	end
end

local function assertThrows(fn: () -> (), label: string): ()
	local ok = pcall(fn)
	assert(not ok, "Expected error to be thrown for: " .. label)
end

-- 1. Cholesky 분해 및 SPD 해법 검증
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

-- 2. Householder QR 분해 검증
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

-- 3. 선형 최소제곱법 lstsq 검증: 직선 & 2차 다항식 피팅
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

print("All step 3-B Cholesky & QR tests passed!")
