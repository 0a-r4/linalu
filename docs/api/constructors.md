# Constructors

Static functions for creating new `Matrix` instances. Newly created matrices have a contiguous row-major memory layout.

## `Matrix.zeros`

Creates a matrix initialized with `0` for all elements.

```luau
Matrix.zeros(rows: number, cols: number): Matrix
```

### Parameters

- `rows: number` — Number of rows (positive integer)
- `cols: number` — Number of columns (positive integer)

### Returns

- `Matrix` — Zero matrix of size `rows x cols`

## `Matrix.from2D`

Creates a matrix from a 2D array of numbers.

```luau
Matrix.from2D(data: { { number } }): Matrix
```

### Parameters

- `data: { { number } }` — Rectangular 2D number array with at least 1 row and 1 column

### Returns

- `Matrix` — New matrix with values copied from the input array

::: warning Warning
All rows must have the same length (number of columns). A jagged array or an empty array will raise an error.
:::

## `Matrix.eye`

Creates an `n x n` identity matrix (`1` on the main diagonal, `0` elsewhere).

```luau
Matrix.eye(n: number): Matrix
```

### Parameters

- `n: number` — Size of the matrix (positive integer)

### Returns

- `Matrix` — Identity matrix of size `n x n`

## `Matrix.diag`

Creates a diagonal matrix from a vector (or number array), or extracts the main diagonal from a square matrix.

```luau
Matrix.diag(values: { number } | Matrix): Matrix
```

### Parameters

- `values: { number } | Matrix` — Non-empty number array, vector matrix (`1xN` or `Nx1`), or square matrix (`NxN`)

### Returns

- `Matrix` — If `values` is a number array or vector matrix (`1xN`, `Nx1`), an `N x N` diagonal matrix with those values on the main diagonal
- `Matrix` — If `values` is a square matrix (`NxN`), an `N x 1` column vector containing the main diagonal elements

## `Matrix.hstack`

Concatenates multiple matrices horizontally (column-wise) into a new matrix.

```luau
Matrix.hstack(matrices: { Matrix }): Matrix
```

### Parameters

- `matrices: { Matrix }` — Non-empty array of matrices to stack horizontally (all matrices must have the same `rows`)

### Returns

- `Matrix` — Combined matrix of size `rows x (cols_1 + cols_2 + ...)`

## `Matrix.vstack`

Concatenates multiple matrices vertically (row-wise) into a new matrix.

```luau
Matrix.vstack(matrices: { Matrix }): Matrix
```

### Parameters

- `matrices: { Matrix }` — Non-empty array of matrices to stack vertically (all matrices must have the same `cols`)

### Returns

- `Matrix` — Combined matrix of size `(rows_1 + rows_2 + ...) x cols`
