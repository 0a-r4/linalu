--!strict
--!native
--!optimize 2

local MIN_BUCKET_BYTES = 64
local MAX_PER_BUCKET = 16

local buckets: { [number]: { buffer } } = {}
local slots: { [number]: buffer } = setmetatable({}, { __mode = "v" }) :: any

local function nextBucketSize(minBytes: number): number
	local cap = MIN_BUCKET_BYTES
	while cap < minBytes do
		cap *= 2
	end
	return cap
end

local scratch = {}

function scratch.slot(id: number, minBytes: number): buffer
	local buf = slots[id]
	if buf ~= nil and buffer.len(buf) >= minBytes then
		return buf
	end
	local size = if minBytes > MIN_BUCKET_BYTES then minBytes else MIN_BUCKET_BYTES
	local newBuf = buffer.create(size)
	slots[id] = newBuf
	return newBuf
end

function scratch.acquire(minBytes: number): buffer
	if not (minBytes >= 0 and minBytes == math.floor(minBytes) and minBytes < math.huge) then
		error(
			string.format(
				"scratch.acquire: minBytes must be a non-negative integer (got %s)",
				tostring(minBytes)
			)
		)
	end

	local cap = nextBucketSize(minBytes)
	local stack = buckets[cap]
	if stack ~= nil then
		local count = #stack
		if count > 0 then
			local buf = stack[count]
			stack[count] = nil
			return buf
		end
	end

	return buffer.create(cap)
end

function scratch.release(buf: buffer): ()
	local cap = buffer.len(buf)
	if cap < MIN_BUCKET_BYTES then
		return
	end

	local stack = buckets[cap]
	if stack == nil then
		buckets[cap] = { buf }
	elseif #stack < MAX_PER_BUCKET then
		table.insert(stack, buf)
	end
end

function scratch.clear(): ()
	table.clear(buckets)
	table.clear(slots)
end

return scratch
