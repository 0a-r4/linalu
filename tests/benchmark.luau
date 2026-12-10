--!strict
--!native
--!optimize 2

local Matrix = require("../src/Matrix")

local function makeRandomMatrix(rows: number, cols: number, seed: number): Matrix.Matrix
	local m = Matrix.zeros(rows, cols)
	local buf = m.buf
	local s = seed
	local off = 0
	for _ = 1, rows * cols do
		s = (s * 1664525 + 1013904223) % 4294967296
		local v = (s / 2147483648) - 1.0
		buffer.writef64(buf, off, v)
		off += 8
	end
	return m
end

local function makeSPDMatrix(n: number, seed: number): Matrix.Matrix
	local A = makeRandomMatrix(n, n, seed)
	local S = A * A:transpose()
	for i = 1, n do
		S:set(i, i, S:get(i, i) + n)
	end
	return S
end

local function bench(name: string, iters: number, fn: () -> (), flopsPerIter: number?): ()
	-- Warmup
	fn()
	local t0 = os.clock()
	for _ = 1, iters do
		fn()
	end
	local elapsed = os.clock() - t0
	local msPerIter = (elapsed / iters) * 1000
	if flopsPerIter ~= nil then
		local gflops = (flopsPerIter * iters) / (elapsed * 1e9)
		print(string.format("%-28s : %8.3f ms/op  (%5.2f GFLOP/s)  [%d iters]", name, msPerIter, gflops, iters))
	else
		print(string.format("%-28s : %8.3f ms/op  [%d iters]", name, msPerIter, iters))
	end
end

print("=== linalu Benchmark ===")

-- 1. Small GEMM (3x3, 4x4)
do
	local A3 = makeRandomMatrix(3, 3, 11)
	local B3 = makeRandomMatrix(3, 3, 12)
	local C3 = Matrix.zeros(3, 3)
	bench("mulInto 3x3 (x1000)", 100, function()
		for _ = 1, 1000 do
			Matrix.mulInto(C3, A3, B3)
		end
	end, 1000 * 2 * 3 * 3 * 3)

	local A4 = makeRandomMatrix(4, 4, 21)
	local B4 = makeRandomMatrix(4, 4, 22)
	local C4 = Matrix.zeros(4, 4)
	bench("mulInto 4x4 (x1000)", 100, function()
		for _ = 1, 1000 do
			Matrix.mulInto(C4, A4, B4)
		end
	end, 1000 * 2 * 4 * 4 * 4)
end

-- 2. Medium & Large GEMM (16, 64, 128, 256)
for _, cfg in {
	{ n = 16, iters = 2000 },
	{ n = 64, iters = 100 },
	{ n = 128, iters = 20 },
	{ n = 256, iters = 5 },
} do
	local n = cfg.n
	local A = makeRandomMatrix(n, n, 100 + n)
	local B = makeRandomMatrix(n, n, 200 + n)
	local C = Matrix.zeros(n, n)
	local flops = 2 * n * n * n
	bench(string.format("mulInto %dx%d", n, n), cfg.iters, function()
		Matrix.mulInto(C, A, B)
	end, flops)
end

-- 3. Transposed B GEMM (A * B^T)
for _, cfg in {
	{ n = 128, iters = 20 },
	{ n = 256, iters = 5 },
} do
	local n = cfg.n
	local A = makeRandomMatrix(n, n, 300 + n)
	local B = makeRandomMatrix(n, n, 400 + n)
	local Bt = B:transpose()
	local C = Matrix.zeros(n, n)
	local flops = 2 * n * n * n
	bench(string.format("mulInto %dx%d (A*B^T)", n, n), cfg.iters, function()
		Matrix.mulInto(C, A, Bt)
	end, flops)
end

-- 4. Rectangular / Non-multiple-of-8/16 GEMM (odd sizes for tail kernel coverage)
do
	local A = makeRandomMatrix(135, 97, 501)
	local B = makeRandomMatrix(97, 141, 502)
	local C = Matrix.zeros(135, 141)
	bench("mulInto 135x97x141 (odd)", 15, function()
		Matrix.mulInto(C, A, B)
	end, 2 * 135 * 97 * 141)
end

-- 4b. f32 Vector SIMD GEMM (Step 5)
for _, cfg in {
	{ n = 64, iters = 200 },
	{ n = 128, iters = 40 },
	{ n = 256, iters = 10 },
} do
	local n = cfg.n
	local A = makeRandomMatrix(n, n, 100 + n)
	local B = makeRandomMatrix(n, n, 200 + n)
	local C = Matrix.zeros(n, n)
	local flops = 2 * n * n * n
	bench(string.format("mulFastF32Into %dx%d", n, n), cfg.iters, function()
		Matrix.mulFastF32Into(C, A, B)
	end, flops)
end
do
	local A = makeRandomMatrix(135, 97, 501)
	local B = makeRandomMatrix(97, 141, 502)
	local C = Matrix.zeros(135, 141)
	bench("mulFastF32 135x97x141 (odd)", 30, function()
		Matrix.mulFastF32Into(C, A, B)
	end, 2 * 135 * 97 * 141)
end

-- 5. Element access (get vs getUnchecked)
do
	local M = makeRandomMatrix(64, 64, 601)
	bench("get 64x64 (x50)", 50, function()
		local s = 0
		for r = 1, 64 do
			for c = 1, 64 do
				s += M:get(r, c)
			end
		end
		if s == 1e300 then
			print(s)
		end
	end)
	local anyM: any = M
	if anyM.getUnchecked ~= nil then
		bench("getUnchecked 64x64 (x50)", 50, function()
			local s = 0
			for r = 1, 64 do
				for c = 1, 64 do
					s += anyM:getUnchecked(r, c)
				end
			end
			if s == 1e300 then
				print(s)
			end
		end)
	end
end

-- 6. Decompositions (64x64)
do
	local A64 = makeRandomMatrix(64, 64, 701)
	local b64 = makeRandomMatrix(64, 1, 702)
	for i = 1, 64 do
		A64:set(i, i, A64:get(i, i) + 10)
	end
	local S64 = makeSPDMatrix(64, 703)

	bench("solve 64x64", 20, function()
		local _ = Matrix.solve(A64, b64)
	end)
	local luFac = A64:luFactor()
	local xOut = Matrix.zeros(64, 1)
	bench("luFactor:solveInto 64x64", 200, function()
		luFac:solveInto(xOut, b64)
	end)
	bench("inv 64x64", 10, function()
		local _ = A64:inv()
	end)
	bench("cholesky 64x64", 20, function()
		local _ = S64:cholesky()
	end)
	local cholFac = S64:choleskyFactor()
	bench("cholFactor:solveInto 64x64", 200, function()
		cholFac:solveInto(xOut, b64)
	end)
	bench("qr 64x64", 10, function()
		local _ = A64:qr()
	end)
	bench("eigh 64x64", 3, function()
		local _ = S64:eigh()
	end)
	bench("svd 64x64", 3, function()
		local _ = A64:svd()
	end)
	bench("rank 64x64", 3, function()
		local _ = A64:rank()
	end)
end
