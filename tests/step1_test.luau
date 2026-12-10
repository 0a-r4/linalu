--!strict

local Matrix = require("../src/Matrix")

local function assertThrows(fn: () -> (), label: string): ()
	local ok = pcall(fn)
	assert(not ok, "Expected error to be thrown for: " .. label)
end

-- 1. zeros & eye 생성자 검증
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

-- 2. from2D (3x4) -> transpose() -> slice() 연쇄 호출 및 버퍼 공유 검증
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

	-- 전치 뷰 T (4x3)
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

	-- 전치 뷰에 slice 적용 S = T:slice(2, 1, 4, 2) (3x2): {{2,6},{3,7},{4,8}}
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

	-- S에서 다시 transpose + slice 연쇄 호출: {{3,4},{7,8}}
	local ST_slice = S:transpose():slice(1, 2, 2, 3)
	assert(ST_slice.buf == M.buf, "chained view must still share original buffer")
	assert(ST_slice.rows == 2 and ST_slice.cols == 2, "ST_slice dimensions mismatch")
	assert(ST_slice:get(1, 1) == 3 and ST_slice:get(1, 2) == 4, "ST_slice row 1 mismatch")
	assert(ST_slice:get(2, 1) == 7 and ST_slice:get(2, 2) == 8, "ST_slice row 2 mismatch")

	-- 뷰(S)를 통한 set -> T, ST_slice, 원본 M 모두 반영 검증 (원래 값 7)
	S:set(2, 2, 777.5)
	assert(S:get(2, 2) == 777.5, "S:set did not update S")
	assert(T:get(3, 2) == 777.5, "S:set did not reflect in T")
	assert(M:get(2, 3) == 777.5, "S:set did not reflect in original M")
	assert(ST_slice:get(2, 1) == 777.5, "S:set did not reflect in ST_slice")

	-- 원본 M을 통한 set -> T, S, ST_slice 모두 반영 검증 (원래 값 4)
	M:set(1, 4, -42.25)
	assert(T:get(4, 1) == -42.25, "M:set did not reflect in T")
	assert(S:get(3, 1) == -42.25, "M:set did not reflect in S")
	assert(ST_slice:get(1, 2) == -42.25, "M:set did not reflect in ST_slice")

	-- 3. clone() 검증: 비연속 뷰 S를 연속 새 버퍼로 압축 복사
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

	-- 4. isContiguous() 경계 케이스 검증
	local rowSlice = M:slice(2, 1, 3, 4)
	assert(rowSlice:isContiguous(), "full-width row slice must be contiguous")
	local rowSliceClone = rowSlice:clone()
	assert(rowSliceClone.buf ~= M.buf and rowSliceClone:isContiguous(), "contiguous clone failed")
	assert(rowSliceClone:get(1, 3) == 777.5, "contiguous clone value mismatch")

	assert(not M:slice(1, 2, 3, 3):isContiguous(), "partial-column slice must not be contiguous")
	assert(M:slice(2, 2, 2, 4):isContiguous(), "single-row slice must be contiguous")
	assert(not M:slice(1, 2, 3, 2):isContiguous(), "strided single-column slice must not be contiguous")
	assert(M:slice(2, 3, 2, 3):isContiguous(), "1x1 slice must be contiguous")

	-- 5. __tostring 출력 검증
	local str = tostring(M)
	assert(string.find(str, "Matrix%(3x4%)") ~= nil, "__tostring header missing")
	print(str)
	print("")
	print(tostring(S))
end

-- 6. 1-based 범위 및 입력 유효성 assert 검증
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

print("\nAll step 1 tests passed!")
