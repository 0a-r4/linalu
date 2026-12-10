--!strict

local Matrix = require("../src/Matrix")

local EPS = 1e-12

local function assertNear(actual: number, expected: number, label: string): ()
	assert(
		math.abs(actual - expected) < EPS,
		string.format("%s: expected %.12g, got %.12g", label, expected, actual)
	)
end

local function assertMatrixEq(actual: Matrix.Matrix, expected: { { number } }, label: string): ()
	local rows = #expected
	local cols = #expected[1]
	assert(
		actual.rows == rows and actual.cols == cols,
		string.format("%s: shape mismatch (%dx%d vs %dx%d)", label, actual.rows, actual.cols, rows, cols)
	)
	for r = 1, rows do
		for c = 1, cols do
			assertNear(actual:get(r, c), expected[r][c], string.format("%s(%d,%d)", label, r, c))
		end
	end
end

local function assertThrows(fn: () -> (), label: string): ()
	local ok = pcall(fn)
	assert(not ok, "Expected error to be thrown for: " .. label)
end

-- 1. 기본 사칙연산, 스칼라 곱, 단항 음수, 메타메서드 검증
do
	local A = Matrix.from2D({
		{ 1, 2, 3 },
		{ 4, 5, 6 },
	})
	local B = Matrix.from2D({
		{ 10, 20, 30 },
		{ 40, 50, 60 },
	})

	assertMatrixEq(A:add(B), { { 11, 22, 33 }, { 44, 55, 66 } }, "A:add(B)")
	assertMatrixEq(A + B, { { 11, 22, 33 }, { 44, 55, 66 } }, "A + B")
	assertMatrixEq(B:sub(A), { { 9, 18, 27 }, { 36, 45, 54 } }, "B:sub(A)")
	assertMatrixEq(B - A, { { 9, 18, 27 }, { 36, 45, 54 } }, "B - A")
	assertMatrixEq(A:scale(2.5), { { 2.5, 5, 7.5 }, { 10, 12.5, 15 } }, "A:scale(2.5)")
	assertMatrixEq(A * 2.5, { { 2.5, 5, 7.5 }, { 10, 12.5, 15 } }, "A * 2.5")
	assertMatrixEq(2.5 * A, { { 2.5, 5, 7.5 }, { 10, 12.5, 15 } }, "2.5 * A")
	assertMatrixEq(-A, { { -1, -2, -3 }, { -4, -5, -6 } }, "-A")

	local C = Matrix.from2D({
		{ 7, 8 },
		{ 9, 10 },
		{ 11, 12 },
	})
	assertMatrixEq(A:mul(C), { { 58, 64 }, { 139, 154 } }, "A:mul(C)")
	assertMatrixEq(A * C, { { 58, 64 }, { 139, 154 } }, "A * C")
end

-- 2. Stride가 꼬인 뷰(transpose, slice)끼리의 곱셈 및 사칙연산 검증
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

	-- At = A:transpose() (4x3, rowStride=1, colStride=4)
	-- Bs = B:slice(2, 2, 4, 3) (3x2, offset=5, rowStride=4, colStride=1) -> {{5,-2},{2,6},{0,-1}}
	local At = A:transpose()
	local Bs = B:slice(2, 2, 4, 3)
	assert(not At:isContiguous() and not Bs:isContiguous(), "views must be non-contiguous")

	assertMatrixEq(At * Bs, {
		{ 15, 19 },
		{ 22, 22 },
		{ 29, 25 },
		{ 36, 28 },
	}, "A:transpose() * B:slice(2,2,4,3)")

	-- As = {{2,3},{6,7},{10,11}}, Bts = {{5,2},{-2,6},{1,-4}}
	local As = A:slice(1, 2, 3, 3)
	local Bts = B:transpose():slice(2, 2, 4, 3)
	assert(not As:isContiguous() and not Bts:isContiguous(), "As and Bts must be non-contiguous")

	assertMatrixEq(As + Bts, { { 7, 5 }, { 4, 13 }, { 11, 7 } }, "As + Bts")
	assertMatrixEq(As - Bts, { { -3, 1 }, { 8, 1 }, { 9, 15 } }, "As - Bts")
	assertMatrixEq(-2 * Bts, { { -10, -4 }, { 4, -12 }, { -2, 8 } }, "-2 * Bts")

	-- Strided 출력 뷰(outView)에 In-place mulInto 쓰기 검증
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
	}, "mulInto into non-contiguous view")
	assertNear(canvas:get(1, 1), 0, "canvas boundary untouched")
	assertNear(canvas:get(5, 5), 0, "canvas boundary untouched")

	-- addInto / subInto / scaleInto in-place aliasing 테스트
	local target = As:clone()
	local targetBuf = target.buf
	Matrix.addInto(target, target, Bts)
	assert(target.buf == targetBuf, "addInto must reuse buffer")
	assertMatrixEq(target, { { 7, 5 }, { 4, 13 }, { 11, 7 } }, "addInto aliased")

	Matrix.subInto(target, target, Bts)
	assertMatrixEq(target, { { 2, 3 }, { 6, 7 }, { 10, 11 } }, "subInto aliased")

	Matrix.scaleInto(target, target, 0.5)
	assertMatrixEq(target, { { 1, 1.5 }, { 3, 3.5 }, { 5, 5.5 } }, "scaleInto aliased")
end

-- 3. 벡터 내적 dot(1xN, Nx1 및 strided 뷰) 검증
do
	local A = Matrix.from2D({
		{ 1, 2, 3 },
		{ 4, 5, 6 },
		{ 7, 8, 9 },
	})
	local rowVec = A:slice(2, 1, 2, 3) -- 1x3: {4, 5, 6}
	local colVec = A:slice(1, 3, 3, 3) -- 3x1 (rowStride=3): {3, 6, 9}
	local transCol = colVec:transpose() -- 1x3 (colStride=3): {3, 6, 9}

	assertNear(rowVec:dot(colVec), 96, "dot(1x3, 3x1)")
	assertNear(colVec:dot(rowVec), 96, "dot(3x1, 1x3)")
	assertNear(rowVec:dot(transCol), 96, "dot(1x3, transposed 1x3)")
	assertNear(colVec:dot(colVec), 126, "dot(3x1, 3x1)")
end

-- 4. 차원 불일치 및 aliasing 에러 검증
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

print("All step 2 BLAS tests passed!")
