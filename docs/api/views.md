# Element Access & Views

Methods for reading and writing individual elements, creating zero-copy views, cloning matrices, and applying element-wise transformations.

## `get`

Returns the element value at the specified position.

```luau
matrix:get(r: number, c: number): number
```

### Parameters

- `r: number` — Row index (`1 <= r <= rows`)
- `c: number` — Column index (`1 <= c <= cols`)

### Returns

- `number` — Element value at `(r, c)`

## `set`

Updates the element value at the specified position.

```luau
matrix:set(r: number, c: number, value: number): ()
```

### Parameters

- `r: number` — Row index (`1 <= r <= rows`)
- `c: number` — Column index (`1 <= c <= cols`)
- `value: number` — Numeric value to store

### Returns

- `()` — None

## `transpose`

Returns a transposed view (`Aᵀ`) of the matrix.

```luau
matrix:transpose(): Matrix
```

### Parameters

None

### Returns

- `Matrix` — Transposed matrix view with swapped `rows`/`cols` and `rowStride`/`colStride`

::: tip Zero-Copy
`transpose` does not copy the internal `buffer`; it shares the original buffer. Call `:clone()` if you need an independent copy.
:::

## `slice`

Returns a submatrix view for the specified region. Both start and end bounds are inclusive.

```luau
matrix:slice(r1: number, c1: number, r2: number, c2: number): Matrix
```

### Parameters

- `r1: number` — Start row index (`1 <= r1 <= r2 <= rows`)
- `c1: number` — Start column index (`1 <= c1 <= c2 <= cols`)
- `r2: number` — End row index (inclusive)
- `c2: number` — End column index (inclusive)

### Returns

- `Matrix` — Submatrix view of size `(r2 - r1 + 1) x (c2 - c1 + 1)`

::: tip Zero-Copy
`slice` returns a view that shares the original `buffer`. Modifying elements in the sliced matrix also modifies the original matrix.
:::

## `isContiguous`

Returns whether the matrix has a contiguous row-major layout in memory.

```luau
matrix:isContiguous(): boolean
```

### Parameters

None

### Returns

- `boolean` — `true` if the view is contiguous row-major; `false` if non-contiguous (e.g., due to transposition or column slicing)

## `clone`

Deep-copies the matrix data into a new `buffer`, returning an independent contiguous row-major matrix.

```luau
matrix:clone(): Matrix
```

### Parameters

None

### Returns

- `Matrix` — New matrix that does not share a buffer with the original

## `map`

Creates a new matrix by applying a callback function to every element.

```luau
matrix:map(fn: (val: number, r: number, c: number) -> number): Matrix
```

### Parameters

- `fn: (val: number, r: number, c: number) -> number` — Callback receiving each element's value and 1-based coordinates `(r, c)` and returning the new value

### Returns

- `Matrix` — New matrix with the transformed elements

## `mapInPlace`

Applies a callback function to every element and overwrites the existing buffer in place.

```luau
matrix:mapInPlace(fn: (val: number, r: number, c: number) -> number): Matrix
```

### Parameters

- `fn: (val: number, r: number, c: number) -> number` — Callback receiving each element's value and 1-based coordinates `(r, c)` and returning the new value

### Returns

- `Matrix` — Modified `self`
