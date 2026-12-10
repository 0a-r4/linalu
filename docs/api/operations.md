# Operations & Operators

Provides basic matrix arithmetic operations, dot product, in-place (`*Into`) methods for zero allocation, and metamethod operator overloading.

## Basic Operation Methods

Allocates and returns a new `Matrix` (or scalar value).

### `add`

Performs element-wise addition of two matrices (`A + B`).

```luau
matrix:add(other: Matrix): Matrix
```

#### Parameters

- `other: Matrix` — Matrix to add (must have the same `rows` and `cols` as `self`)

#### Returns

- `Matrix` — Result matrix of the addition

### `sub`

Performs element-wise subtraction of two matrices (`A - B`).

```luau
matrix:sub(other: Matrix): Matrix
```

#### Parameters

- `other: Matrix` — Matrix to subtract (must have the same `rows` and `cols` as `self`)

#### Returns

- `Matrix` — Result matrix of the subtraction

### `scale`

Multiplies all elements of the matrix by a scalar value (`s * A`).

```luau
matrix:scale(scalar: number): Matrix
```

#### Parameters

- `scalar: number` — Scalar value to multiply by

#### Returns

- `Matrix` — Scaled matrix

### `mul`

Performs matrix multiplication of two matrices (`A * B`).

```luau
matrix:mul(other: Matrix): Matrix
```

#### Parameters

- `other: Matrix` — Right-hand operand matrix (`self.cols == other.rows` required)

#### Returns

- `Matrix` — Matrix product of size `self.rows x other.cols`

### `dot`

Computes the dot product of two vectors (`1xN` or `Nx1` matrices).

```luau
matrix:dot(other: Matrix): number
```

#### Parameters

- `other: Matrix` — Vector to compute the dot product with (must have the same number of elements as `self`, regardless of row/column orientation)

#### Returns

- `number` — Dot product of the two vectors

## In-place Operation Methods (Zero Allocation)

Writes results directly into a pre-allocated `out` matrix without allocating a new buffer. Use these to avoid memory allocations inside per-frame loops.

### `Matrix.addInto`

Writes `a + b` into `out`.

```luau
Matrix.addInto(out: Matrix, a: Matrix, b: Matrix): Matrix
```

#### Parameters

- `out: Matrix` — Output matrix to write the result into (same size as `a` and `b`)
- `a: Matrix` — First input matrix
- `b: Matrix` — Second input matrix

#### Returns

- `Matrix` — The output matrix `out`

### `Matrix.subInto`

Writes `a - b` into `out`.

```luau
Matrix.subInto(out: Matrix, a: Matrix, b: Matrix): Matrix
```

#### Parameters

- `out: Matrix` — Output matrix to write the result into (same size as `a` and `b`)
- `a: Matrix` — First input matrix
- `b: Matrix` — Second input matrix

#### Returns

- `Matrix` — The output matrix `out`

### `Matrix.scaleInto`

Writes `a * scalar` into `out`.

```luau
Matrix.scaleInto(out: Matrix, a: Matrix, scalar: number): Matrix
```

#### Parameters

- `out: Matrix` — Output matrix to write the result into (same size as `a`)
- `a: Matrix` — Input matrix
- `scalar: number` — Scalar value to multiply by

#### Returns

- `Matrix` — The output matrix `out`

### `Matrix.mulInto`

Writes the matrix product `a * b` into `out`.

```luau
Matrix.mulInto(out: Matrix, a: Matrix, b: Matrix): Matrix
```

#### Parameters

- `out: Matrix` — Output matrix to write the result into (size `a.rows x b.cols`)
- `a: Matrix` — Left input matrix
- `b: Matrix` — Right input matrix (`a.cols == b.rows` required)

#### Returns

- `Matrix` — The output matrix `out`

::: warning No Buffer Aliasing
The internal `buffer` of `out` must not be the same as `a` or `b` (an error is raised if `out.buf == a.buf` or `out.buf == b.buf`).
:::

## Operator Overloading (Metamethods)

`Matrix` supports intuitive mathematical expressions and string formatting via Luau metamethods.

| Operator / Function | Metamethod | Behavior |
|  |  |  |
| `A + B` | `__add` | Calls `A:add(B)` |
| `A - B` | `__sub` | Calls `A:sub(B)` |
| `-A` | `__unm` | Calls `A:scale(-1)` |
| `A * B` | `__mul` | Calls `A:mul(B)` |
| `s * A` / `A * s` | `__mul` | Calls `A:scale(s)` (`s` is a `number`) |
| `tostring(A)` | `__tostring` | Returns a formatted string with dimensions and column-aligned elements |
