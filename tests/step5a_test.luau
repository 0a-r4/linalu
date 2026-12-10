--!strict

local Matrix = require("../src/Matrix")
local scratch = require("../src/kernels/scratch")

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

-- 1. scratch 버퍼 풀 재사용 검증
do
	scratch.clear()
	local b1 = scratch.acquire(100) -- 128B bucket
	assert(buffer.len(b1) == 128, "bucket should round up to 128")
	scratch.release(b1)

	local b2 = scratch.acquire(120) -- 동일 128B 버킷 재사용
	assert(b2 == b1, "scratch pool should reuse released buffer of same bucket")
	scratch.release(b2)
end

-- 2. Matrix.diag 검증 (1D 배열, 1xN/Nx1 벡터, 정방행렬, strided 뷰)
do
	local D1 = Matrix.diag({ 2, -5, 8 })
	assertMatrixEq(D1, {
		{ 2, 0, 0 },
		{ 0, -5, 0 },
		{ 0, 0, 8 },
	}, "diag(array)")

	local rowVec = Matrix.from2D({ { 3, 4, 5 } })
	assertMatrixEq(Matrix.diag(rowVec), {
		{ 3, 0, 0 },
		{ 0, 4, 0 },
		{ 0, 0, 5 },
	}, "diag(1x3)")

	local colVec = rowVec:transpose()
	assertMatrixEq(Matrix.diag(colVec), {
		{ 3, 0, 0 },
		{ 0, 4, 0 },
		{ 0, 0, 5 },
	}, "diag(3x1 transposed)")

	local M = Matrix.from2D({
		{ 10, 2, 3 },
		{ 4, 20, 6 },
		{ 7, 8, 30 },
	})
	assertMatrixEq(Matrix.diag(M), { { 10 }, { 20 }, { 30 } }, "diag(square matrix)")
	assertMatrixEq(Matrix.diag(M:transpose()), { { 10 }, { 20 }, { 30 } }, "diag(transposed square)")

	assertThrows(function() Matrix.diag({}) end, "diag empty array")
	assertThrows(function() Matrix.diag(Matrix.zeros(2, 3)) end, "diag non-square 2x3")
end

-- 3. Matrix.hstack & Matrix.vstack 검증 (strided 뷰 혼합 포함)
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
	}):transpose() -- 2x1 non-contiguous view

	local H = Matrix.hstack({ A:transpose(), B:slice(1, 2, 2, 3), C })
	-- A^T = {{1,3},{2,4}}, B[:,2:3] = {{6,7},{9,10}}, C = {{11},{12}}
	assertMatrixEq(H, {
		{ 1, 3, 6, 7, 11 },
		{ 2, 4, 9, 10, 12 },
	}, "hstack mixed views")

	local V = Matrix.vstack({ A, A:transpose(), Matrix.from2D({ { 99, 100 } }) })
	assertMatrixEq(V, {
		{ 1, 2 },
		{ 3, 4 },
		{ 1, 3 },
		{ 2, 4 },
		{ 99, 100 },
	}, "vstack mixed views")

	assertThrows(function() Matrix.hstack({}) end, "hstack empty")
	assertThrows(function() Matrix.vstack({}) end, "vstack empty")
	assertThrows(function() Matrix.hstack({ Matrix.zeros(2, 3), Matrix.zeros(3, 3) }) end, "hstack row mismatch")
	assertThrows(function() Matrix.vstack({ Matrix.zeros(2, 3), Matrix.zeros(2, 4) }) end, "vstack col mismatch")
end

-- 4. trace & norm 검증
do
	local A = Matrix.from2D({
		{ 1, -2, 3 },
		{ -4, 5, -6 },
		{ 7, -8, 9 },
	})
	assertNear(A:trace(), 15, "trace(A)")
	assertNear(A:transpose():trace(), 15, "trace(A^T)")
	assertThrows(function() Matrix.zeros(2, 3):trace() end, "trace non-square")

	local N = Matrix.from2D({
		{ 1, -7 },
		{ -2, -3 },
	})
	-- fro = sqrt(1 + 49 + 4 + 9) = sqrt(63)
	-- l1 (max col sum) = max(|1|+|-2|, |-7|+|-3|) = max(3, 10) = 10
	-- linf (max row sum) = max(|1|+|-7|, |-2|+|-3|) = max(8, 5) = 8
	assertNear(N:norm(), math.sqrt(63), "norm default (fro)")
	assertNear(N:norm("fro"), math.sqrt(63), "norm fro")
	assertNear(N:norm("l1"), 10, "norm l1")
	assertNear(N:norm("linf"), 8, "norm linf")

	-- 전치 뷰의 l1 <-> linf 교환 확인
	local Nt = N:transpose()
	assertNear(Nt:norm("fro"), math.sqrt(63), "norm(N^T, fro)")
	assertNear(Nt:norm("l1"), 8, "norm(N^T, l1)")
	assertNear(Nt:norm("linf"), 10, "norm(N^T, linf)")

	-- 열벡터에서 l1 = sum(|x|), linf = max(|x|)
	local v = Matrix.from2D({ { 3 }, { -4 }, { 0 } })
	assertNear(v:norm("fro"), 5, "vector fro")
	assertNear(v:norm("l1"), 7, "vector l1")
	assertNear(v:norm("linf"), 4, "vector linf")
	assertNear(Matrix.zeros(3, 3):norm("fro"), 0, "zero matrix fro")
end

-- 5. map & mapInPlace 검증
do
	local M = Matrix.from2D({
		{ 1, 2, 3 },
		{ 4, 5, 6 },
	})
	local mapped = M:map(function(val: number, r: number, c: number): number
		return val * 10 + r * 2 + c
	end)
	-- 원본 비훼손
	assertMatrixEq(M, { { 1, 2, 3 }, { 4, 5, 6 } }, "map preserves original")
	assertMatrixEq(mapped, {
		{ 13, 24, 35 },
		{ 45, 56, 67 },
	}, "map result")

	-- 뷰에 대한 mapInPlace가 원본 버퍼에 직접 반영되는지 검증
	local sub = M:slice(1, 2, 2, 3):transpose() -- {{2,5},{3,6}}
	sub:mapInPlace(function(val: number, r: number, c: number): number
		return -val + r - c
	end)
	-- sub(1,1)=M(1,2): -2+0 = -2
	-- sub(1,2)=M(2,2): -5-1 = -6
	-- sub(2,1)=M(1,3): -3+1 = -2
	-- sub(2,2)=M(2,3): -6+0 = -6
	assertMatrixEq(M, {
		{ 1, -2, -2 },
		{ 4, -6, -6 },
	}, "mapInPlace on strided view mutates underlying buffer")
end

print("All step 5-A utility & scratch pool tests passed!")
