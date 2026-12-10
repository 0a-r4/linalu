# Linalu

A performance-oriented linear algebra library for Luau.

## Documentation

- [Documentation Home](https://0a-r4.github.io/linalu/) - Overview and feature highlights
- [Getting Started](https://0a-r4.github.io/linalu/getting-started) - Installation (Wally, pesde, GitHub) and quick start guide
- [API Reference](https://0a-r4.github.io/linalu/api/) - Types, constructors, views, operations, and decompositions

## Features

- **Native buffer storage:** Uses flat `f64` buffers instead of nested Lua tables, built for `--!native` codegen.
- **Zero-copy views & low GC:** Strided `transpose` and `slice` without copying memory, paired with **scratch buffer pooling** and in-place (`*Into`) APIs.
- **Complete solver suite:** Ships with `LU`, `Cholesky`, `QR`, `eigh`, `svd`, `solve`, `lstsq`, and `pinv` in **dependency-free** `--!strict` Luau (runs on **Roblox** and **Lune**).

## Quick Start

### Installation

- **Wally (Roblox):** `linalu = "0a-r4/linalu@0.1.0"`
- **pesde (Luau / Lute / Roblox):** `pesde add 0a_r4/linalu`
- **GitHub:** Clone `https://github.com/0a-r4/linalu.git` and copy `src/` into your project

See the [Getting Started](https://0a-r4.github.io/linalu/getting-started) guide for full setup details.

### Example

```luau
--!strict
local Matrix = require("./src")

-- Create matrices from 2D arrays
local A = Matrix.from2D({
	{ 2, 1 },
	{ 1, 3 },
})

local b = Matrix.from2D({
	{ 1 },
	{ 2 },
})

-- Solve the linear system Ax = b using LU decomposition
local x = A:solve(b)
print(x)

-- Transpose view & matrix multiplication
local At = A:transpose()
local C = At * A

-- In-place multiplication for hot loops
local out = Matrix.zeros(2, 2)
Matrix.mulInto(out, A, C)
```