# API Overview & Types

All public APIs of `Linalu` are exposed through the `Matrix` module (`src/Matrix.luau`).

## Conventions

- **1-based Indexing**: All public APIs (`get`, `set`, `slice`, `map`, etc.) use 1-based indices (`1 <= r <= rows`, `1 <= c <= cols`), following Luau conventions.
- **Precision**: All elements are stored in a `buffer` as `f64` (8 bytes per element).
- **Strided View (Zero-Copy)**: Operations such as `transpose` and `slice` return a view sharing the underlying `buffer` without allocating new memory. Modifying elements in a view also updates the original matrix.
- **Dimension Validation**: Incompatible dimensions, out-of-bounds indices, or singular matrices raise an error with a clear message.

## Public Types

### `MatrixData`

Represents the internal memory and view layout of a `Matrix` object.

```luau
export type MatrixData = {
	buf: buffer,
	rows: number,
	cols: number,
	offset: number,
	rowStride: number,
	colStride: number,
}
```

| Field | Type | Description |
| --- | --- | --- |
| `buf` | `buffer` | Internal buffer storing `f64` element data |
| `rows` | `number` | Number of rows |
| `cols` | `number` | Number of columns |
| `offset` | `number` | Starting element offset (in elements, not bytes) |
| `rowStride` | `number` | Element stride to move to the next row |
| `colStride` | `number` | Element stride to move to the next column |

### `Matrix`

The matrix instance type with the `Matrix` metatable attached.

```luau
export type Matrix = typeof(setmetatable({} :: MatrixData, Matrix))
```

### `LUResult`

Return type of [`Matrix:lu`](/api/decompositions#lu).

```luau
export type LUResult = {
	L: Matrix,
	U: Matrix,
	piv: { number },
	sign: number,
}
```

| Field | Type | Description |
| --- | --- | --- |
| `L` | `Matrix` | Unit lower triangular matrix (`n x n`) |
| `U` | `Matrix` | Upper triangular matrix (`n x n`) |
| `piv` | `{ number }` | Row permutation (partial pivoting) index array (1-based) |
| `sign` | `number` | Permutation sign based on row swap parity (`1` or `-1`) |

### `QRResult`

Return type of [`Matrix:qr`](/api/decompositions#qr).

```luau
export type QRResult = {
	Q: Matrix,
	R: Matrix,
}
```

| Field | Type | Description |
| --- | --- | --- |
| `Q` | `Matrix` | Matrix with orthonormal columns (`m x k`, `k = min(m, n)`) |
| `R` | `Matrix` | Upper triangular matrix (`k x n`) |

### `EighResult`

Return type of [`Matrix:eigh`](/api/decompositions#eigh).

```luau
export type EighResult = {
	values: { number },
	vectors: Matrix,
}
```

| Field | Type | Description |
| --- | --- | --- |
| `values` | `{ number }` | Array of eigenvalues sorted in descending order |
| `vectors` | `Matrix` | Matrix whose columns are the corresponding orthonormal eigenvectors (`n x n`) |

### `SVDResult`

Return type of [`Matrix:svd`](/api/decompositions#svd).

```luau
export type SVDResult = {
	U: Matrix,
	S: { number },
	V: Matrix,
}
```

| Field | Type | Description |
| --- | --- | --- |
| `U` | `Matrix` | Left singular vector matrix (`m x k`, `k = min(m, n)`) |
| `S` | `{ number }` | Array of singular values sorted in descending order (length `k`) |
| `V` | `Matrix` | Right singular vector matrix (`n x k`, `A = U * diag(S) * Vᵀ`) |

### `NormKind`

Norm kinds supported by [`Matrix:norm`](/api/properties#norm).

```luau
export type NormKind = "fro" | "l1" | "linf"
```

| Value | Description |
| --- | --- |
| `"fro"` | Frobenius norm (default) |
| `"l1"` | Matrix 1-norm (maximum absolute column sum) |
| `"linf"` | Matrix ∞-norm (maximum absolute row sum) |
