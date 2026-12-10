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

local function verifyEigh(A: Matrix.Matrix, label: string): Matrix.EighResult
	local n = A.rows
	local A_orig = A:clone()
	local res = A:eigh()

	-- 원본 비훼손 검증
	assertMatricesNear(A, A_orig, label .. " preserves input")
	assert(#res.values == n, label .. " eigenvalue count")
	assert(res.vectors.rows == n and res.vectors.cols == n, label .. " eigenvector shape")

	-- 내림차순 정렬 검증
	for i = 1, n - 1 do
		assert(
			res.values[i] >= res.values[i + 1] - 1e-12,
			string.format("%s eigenvalues not descending at %d: %.6g < %.6g", label, i, res.values[i], res.values[i + 1])
		)
	end

	-- 직교성 검증: V^T * V == I, V * V^T == I
	local V = res.vectors
	local I = Matrix.eye(n)
	assertMatricesNear(V:transpose() * V, I, label .. " V^T * V == I")
	assertMatricesNear(V * V:transpose(), I, label .. " V * V^T == I")

	-- 스펙트럼 복원 검증: V * diag(values) * V^T == A
	local D = Matrix.diag(res.values)
	assertMatricesNear(V * D * V:transpose(), A, label .. " V * diag(values) * V^T == A")

	-- 고유방정식 검증: A * V == V * D
	assertMatricesNear(A * V, V * D, label .. " A * V == V * D")

	-- Trace 불변량 검증: sum(values) == trace(A)
	local eigSum = 0
	for _, v in res.values do
		eigSum += v
	end
	assertNear(eigSum, A:trace(), label .. " sum(values) == trace(A)")

	return res
end

-- 1. 1x1 및 중복 고유값 대각 행렬
do
	local r1 = verifyEigh(Matrix.from2D({ { -7.5 } }), "1x1")
	assertNear(r1.values[1], -7.5, "1x1 eigenvalue")

	local rDiag = verifyEigh(Matrix.diag({ -2, 5, 5, 1 }), "diagonal with multiplicity")
	assertNear(rDiag.values[1], 5, "diag eig 1")
	assertNear(rDiag.values[2], 5, "diag eig 2")
	assertNear(rDiag.values[3], 1, "diag eig 3")
	assertNear(rDiag.values[4], -2, "diag eig 4")
end

-- 2. 3x3 및 4x4 일반 실수 대칭 행렬 (부정부호 포함)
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

-- 3. 비연속 Strided 뷰 대칭 행렬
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

-- 4. 결정적 의사난수 8x8 대칭 행렬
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

-- 5. 에러 검증 (비정방 / 비대칭)
do
	assertThrows(function() Matrix.zeros(3, 4):eigh() end, "non-square eigh")
	local nonSym = Matrix.from2D({
		{ 1, 2, 3 },
		{ 2, 4, 5 },
		{ 3, 5.001, 6 },
	})
	assertThrows(function() nonSym:eigh() end, "non-symmetric eigh")
end

print("All step 5-B symmetric eigh tests passed!")
