--!strict

local Matrix = require("../src/Matrix")
local blas = require("../src/kernels/blas")

local EPS = 1e-9

-- Deterministic PRNG (LCG) for reproducible matrices
local rngState = 123456789
local function nextRand(): number
	rngState = (rngState * 1103515245 + 12345) % 2147483648
	return (rngState / 1073741824) - 1.0 -- [-1, 1)
end

local function makeRandomMatrix(rows: number, cols: number): Matrix.Matrix
	local m = Matrix.zeros(rows, cols)
	for r = 1, rows do
		for c = 1, cols do
			m:set(r, c, nextRand())
		end
	end
	return m
end

local function maxAbsDiff(a: Matrix.Matrix, b: Matrix.Matrix): number
	assert(a.rows == b.rows and a.cols == b.cols, "Shape mismatch in maxAbsDiff")
	local maxDiff = 0
	for r = 1, a.rows do
		for c = 1, a.cols do
			local d = math.abs(a:get(r, c) - b:get(r, c))
			if d > maxDiff then
				maxDiff = d
			end
		end
	end
	return maxDiff
end

type BenchCase = {
	label: string,
	n: number,
	iters: number,
	transposeA: boolean,
	transposeB: boolean,
}

local cases: { BenchCase } = {
	{ label = "16x16", n = 16, iters = 200, transposeA = false, transposeB = false },
	{ label = "64x64", n = 64, iters = 15, transposeA = false, transposeB = false },
	{ label = "128x128", n = 128, iters = 4, transposeA = false, transposeB = false },
	{ label = "256x256", n = 256, iters = 1, transposeA = false, transposeB = false },
	{ label = "64x64 (A^T * B)", n = 64, iters = 15, transposeA = true, transposeB = false },
	{ label = "64x64 (A * B^T)", n = 64, iters = 15, transposeA = false, transposeB = true },
	{ label = "128x128 (A^T * B^T)", n = 128, iters = 4, transposeA = true, transposeB = true },
}

print(
	string.format(
		"%-22s | %11s | %11s | %9s | %10s",
		"Case",
		"Naive (ms)",
		"Fast (ms)",
		"Speedup",
		"MaxDiff"
	)
)
print(string.rep("-", 76))

for _, tc in cases do
	local baseA = makeRandomMatrix(tc.n, tc.n)
	local baseB = makeRandomMatrix(tc.n, tc.n)
	local A = if tc.transposeA then baseA:transpose() else baseA
	local B = if tc.transposeB then baseB:transpose() else baseB

	local outNaive = Matrix.zeros(tc.n, tc.n)
	local outFast = Matrix.zeros(tc.n, tc.n)

	-- Warm-up & accuracy check
	blas.gemmNaiveInto(outNaive, A, B)
	blas.gemmFastInto(outFast, A, B)

	local diff = maxAbsDiff(outNaive, outFast)
	assert(
		diff < EPS,
		string.format("Accuracy check failed for %s: maxDiff=%.3e >= %.1e", tc.label, diff, EPS)
	)

	-- Also verify Matrix:mul auto-dispatch matches naive reference
	local outAuto = A * B
	local autoDiff = maxAbsDiff(outNaive, outAuto)
	assert(
		autoDiff < EPS,
		string.format("Matrix:mul dispatch check failed for %s: maxDiff=%.3e", tc.label, autoDiff)
	)

	-- Measure naive
	local t0 = os.clock()
	for _ = 1, tc.iters do
		blas.gemmNaiveInto(outNaive, A, B)
	end
	local naiveMs = ((os.clock() - t0) / tc.iters) * 1000

	-- Measure fast
	local t1 = os.clock()
	for _ = 1, tc.iters do
		blas.gemmFastInto(outFast, A, B)
	end
	local fastMs = ((os.clock() - t1) / tc.iters) * 1000

	local speedup = if fastMs > 0 then naiveMs / fastMs else 0
	print(
		string.format(
			"%-22s | %11.3f | %11.3f | %8.2fx | %10.2e",
			tc.label,
			naiveMs,
			fastMs,
			speedup,
			diff
		)
	)
end

-- Additional non-multiple-of-4 rectangular & strided output view check
do
	local A = makeRandomMatrix(13, 17):transpose() -- 17x13 non-contiguous
	local B = makeRandomMatrix(19, 13):transpose() -- 13x19 non-contiguous
	local outNaive = Matrix.zeros(17, 19)
	local canvas = Matrix.zeros(20, 20)
	local outFastView = canvas:slice(2, 2, 18, 20) -- 17x19 non-contiguous output view
	assert(not outFastView:isContiguous(), "outFastView must be non-contiguous")

	blas.gemmNaiveInto(outNaive, A, B)
	blas.gemmFastInto(outFastView, A, B)
	local diff = maxAbsDiff(outNaive, outFastView)
	assert(diff < EPS, string.format("Rectangular strided gemmFastInto failed: maxDiff=%.3e", diff))
end

print("\nAll step 4 GEMM accuracy checks & benchmarks completed!")
