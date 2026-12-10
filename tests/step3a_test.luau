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

-- 1. 3x3 행렬 (대각 원소가 0이어서 부분 피벗팅이 필수인 케이스)
do
	local A = Matrix.from2D({
		{ 0, 2, 1 },
		{ 1, -2, -3 },
		{ -1, 1, 2 },
	})
	local A_orig = A:clone()

	-- LU 분해 검증: PA = LU, L은 단위 하삼각, U는 상삼각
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

	-- solve(A, b) 검증 (단일 벡터 & 다중 우변)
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

	-- inv() 검증: A * A^-1 == I, A^-1 * A == I
	local Ainv = A:inv()
	local I3 = Matrix.eye(3)
	assertMatricesNear(A * Ainv, I3, "3x3 A * A:inv() == I")
	assertMatricesNear(Ainv * A, I3, "3x3 A:inv() * A == I")

	-- det() 검증: 0*(...) - 2*(2 - 3) + 1*(1 - 2) = 2 - 1 = 1
	assertNear(A:det(), 1, "3x3 det(A)")
	assertNear(Ainv:det(), 1, "3x3 det(A^-1)")
end

-- 2. 4x4 행렬 검증 (solve, inv, det, PA = LU)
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

	-- det(A) = 2 * 1 * 2 * 2 = 8
	assertNear(A:det(), 8, "4x4 det(A)")
	assertNear(A:det() * Ainv:det(), 1, "4x4 det(A) * det(A^-1) == 1")
end

-- 3. 비연속 Strided 뷰(slice + transpose)에 대한 LU / solve / inv / det 검증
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
	local b_view = b_big:slice(1, 2, 1, 4):transpose() -- 3x1 strided view

	local x = Matrix.solve(A_view, b_view)
	assertMatricesNear(A_view * x, b_view, "strided A_view * solve == b_view")

	local Ainv = A_view:inv()
	assertMatricesNear(A_view * Ainv, Matrix.eye(3), "strided A_view * inv == I")
	assertNear(A_view:det() * Ainv:det(), 1, "strided det(A) * det(A^-1) == 1")
end

-- 4. 특이 행렬(Singular) 및 거의 특이 행렬(pivot < 1e-12), 차원 불일치 에러 검증
do
	-- 행 3 = 행 1 + 행 2 (특이 행렬)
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

	-- 피벗 < 1e-12인 거의 특이 행렬
	local nearSingular = Matrix.from2D({
		{ 1, 0, 0 },
		{ 0, 1, 0 },
		{ 0, 0, 1e-13 },
	})
	assertThrows(function() nearSingular:lu() end, "nearly singular lu()")
	assertThrows(function() Matrix.solve(nearSingular, b3) end, "nearly singular solve()")
	assertThrows(function() nearSingular:inv() end, "nearly singular inv()")
	assertNear(nearSingular:det(), 0, "nearly singular det() == 0")

	-- 영행렬
	local Z4 = Matrix.zeros(4, 4)
	assertThrows(function() Z4:lu() end, "zero 4x4 lu()")
	assertThrows(function() Z4:inv() end, "zero 4x4 inv()")

	-- 비정방행렬 및 차원 불일치
	local rect = Matrix.zeros(3, 4)
	assertThrows(function() rect:lu() end, "non-square lu()")
	assertThrows(function() rect:inv() end, "non-square inv()")
	assertThrows(function() rect:det() end, "non-square det()")
	assertThrows(function() Matrix.solve(rect, b3) end, "non-square solve()")
	assertThrows(function() Matrix.solve(Matrix.eye(3), Matrix.zeros(4, 1)) end, "solve rhs rows mismatch")
end

print("All step 3-A LU & solve tests passed!")
