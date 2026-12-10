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

local function verifySVDAndPinv(A: Matrix.Matrix, expectedRank: number, label: string): Matrix.SVDResult
	local m = A.rows
	local n = A.cols
	local k = math.min(m, n)
	local A_orig = A:clone()

	local res = A:svd()
	local U = res.U
	local S = res.S
	local V = res.V

	-- 원본 비훼손 및 차원 검증
	assertMatricesNear(A, A_orig, label .. " preserves input")
	assert(U.rows == m and U.cols == k, label .. " U shape")
	assert(#S == k, label .. " S length")
	assert(V.rows == n and V.cols == k, label .. " V shape")

	-- 특이값 비음수 및 내림차순 정렬 검증
	for i = 1, k do
		assert(S[i] >= 0, label .. " singular value must be non-negative")
		if i < k then
			assert(S[i] >= S[i + 1] - 1e-12, label .. " singular values must be descending")
		end
	end

	-- 직교성 검증: U^T * U == I_k, V^T * V == I_k
	local Ik = Matrix.eye(k)
	assertMatricesNear(U:transpose() * U, Ik, label .. " U^T * U == I")
	assertMatricesNear(V:transpose() * V, Ik, label .. " V^T * V == I")

	-- 원본 복원 검증: U * diag(S) * V^T == A
	local reconstructed = U * Matrix.diag(S) * V:transpose()
	assertMatricesNear(reconstructed, A, label .. " U * diag(S) * V^T == A")

	-- rank 검증
	assert(A:rank() == expectedRank, string.format("%s rank: expected %d, got %d", label, expectedRank, A:rank()))

	-- 무어-펜로즈 의사역행렬 4대 조건 검증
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

-- 1. 5x3 세로 직사각 행렬 (Full column rank = 3)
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

	-- 과결정계에서 pinv(A) * b == lstsq(A, b)
	local b = Matrix.from2D({ { 1 }, { -2 }, { 3 }, { 0.5 }, { 4 } })
	assertMatricesNear(A:pinv() * b, Matrix.lstsq(A, b), "5x3 pinv(A)*b == lstsq(A,b)")
end

-- 2. 3x5 가로 직사각 행렬 (Full row rank = 3)
do
	local A = Matrix.from2D({
		{ 2, -1, 3, 0, 4 },
		{ -1, 5, 2, -3, 1 },
		{ 3, 1, -4, 2, 6 },
	})
	local res = verifySVDAndPinv(A, 3, "3x5 wide")
	assertNear(A:cond(), res.S[1] / res.S[3], "3x5 cond")
	-- Full row rank => A * A^+ == I_3
	assertMatricesNear(A * A:pinv(), Matrix.eye(3), "3x5 A * pinv(A) == I")
end

-- 3. 랭크 부족 특이 행렬 (Rank-deficient matrices)
do
	-- 4x3 rank 2 (col3 = col1 + 2*col2)
	local R2 = Matrix.from2D({
		{ 1, 2, 5 },
		{ 3, -1, 1 },
		{ -2, 4, 6 },
		{ 5, 0, 5 },
	})
	verifySVDAndPinv(R2, 2, "4x3 rank-2")

	-- 3x4 rank 1 (outer product)
	local u = Matrix.from2D({ { 2 }, { -1 }, { 3 } })
	local v = Matrix.from2D({ { 1, -2, 4, 0.5 } })
	local R1 = u * v
	verifySVDAndPinv(R1, 1, "3x4 rank-1")

	-- 3x3 특이 행렬 (rank 2)
	local S3 = Matrix.from2D({
		{ 1, 2, 3 },
		{ 4, 5, 6 },
		{ 5, 7, 9 },
	})
	verifySVDAndPinv(S3, 2, "3x3 singular rank-2")
	assert(S3:cond() == math.huge or S3:cond() > 1e12, "singular cond should be huge/inf")

	-- 3x3 영행렬 (rank 0)
	local Z = Matrix.zeros(3, 3)
	verifySVDAndPinv(Z, 0, "3x3 zero rank-0")
	assert(Z:cond() == math.huge, "zero matrix cond must be inf")
	assertMatricesNear(Z:pinv(), Z, "pinv(0) == 0")
end

-- 4. 가역 정방행렬(pinv == inv) 및 비연속 Strided 뷰 검증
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

print("All step 5-C SVD & pinv tests passed!")
