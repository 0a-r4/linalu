# Decompositions & Linear Solvers

Numerically stable matrix decompositions (LU, Cholesky, QR, Eigh, SVD) and solvers for linear systems and least-squares problems.

## `lu`

Performs LU decomposition with partial pivoting (`PA = LU`).

```luau
matrix:lu(): LUResult
```

### Parameters

None (`self` must be a square matrix)

### Returns

- [`LUResult`](/api/#luresult) — `{ L: Matrix, U: Matrix, piv: { number }, sign: number }`

::: warning Warning
Raises an error if the matrix is not square, contains `NaN`, or is singular (pivot magnitude `< 1e-12`).
:::

## `solve`

Solves the linear system `Ax = b` using partial-pivoted LU decomposition with forward and backward substitution.

```luau
Matrix.solve(A: Matrix, b: Matrix): Matrix
-- or method syntax: A:solve(b)
```

### Parameters

- `A: Matrix` — Coefficient matrix (`n x n` square matrix)
- `b: Matrix` — Right-hand side vector or matrix (`n x k`, `A.rows == b.rows` required)

### Returns

- `Matrix` — Solution matrix `x` (`n x k`)

## `inv`

Computes the inverse `A⁻¹` of a square matrix using LU decomposition.

```luau
matrix:inv(): Matrix
```

### Parameters

None (`self` must be a square matrix)

### Returns

- `Matrix` — Inverse matrix `A⁻¹` (`n x n`)

::: tip
When solving a linear system `Ax = b`, prefer [`solve`](#solve) over `A:inv() * b` for better numerical stability and performance.
:::

## `det`

Computes the determinant `det(A)` of a square matrix using LU decomposition.

```luau
matrix:det(): number
```

### Parameters

None (`self` must be a square matrix)

### Returns

- `number` — Determinant value (`0` if the matrix is singular)

## `cholesky`

Performs Cholesky decomposition on a symmetric positive definite (SPD) matrix, returning the lower triangular matrix `L` (`A = L * Lᵀ`).

```luau
matrix:cholesky(): Matrix
```

### Parameters

None (`self` must be a symmetric positive definite square matrix)

### Returns

- `Matrix` — Lower triangular matrix `L` (`n x n`)

::: warning Warning
Raises an error if the matrix is not square, not symmetric, or not positive definite.
:::

## `choleskySolve`

Solves the linear system `Ax = b` for a symmetric positive definite coefficient matrix `A` using Cholesky decomposition.

```luau
Matrix.choleskySolve(A: Matrix, b: Matrix): Matrix
-- or method syntax: A:choleskySolve(b)
```

### Parameters

- `A: Matrix` — Symmetric positive definite coefficient matrix (`n x n`)
- `b: Matrix` — Right-hand side vector or matrix (`n x k`, `A.rows == b.rows` required)

### Returns

- `Matrix` — Solution matrix `x` (`n x k`)

## `qr`

Performs reduced QR decomposition using Householder reflections (`A = Q * R`).

```luau
matrix:qr(): QRResult
```

### Parameters

None (supports any `m x n` matrix)

### Returns

- [`QRResult`](/api/#qrresult) — `{ Q: Matrix, R: Matrix }`
  - `Q`: Matrix with orthonormal columns of size `m x k` (`k = min(m, n)`)
  - `R`: Upper triangular matrix of size `k x n`

## `lstsq`

Computes the least-squares solution `argmin ||Ax - b||₂` for an overdetermined linear system `Ax ≈ b` using QR decomposition.

```luau
Matrix.lstsq(A: Matrix, b: Matrix): Matrix
-- or method syntax: A:lstsq(b)
```

### Parameters

- `A: Matrix` — Coefficient matrix (`m x n`, `m >= n` required)
- `b: Matrix` — Target vector or matrix (`m x p`, `A.rows == b.rows` required)

### Returns

- `Matrix` — Least-squares solution matrix `x` (`n x p`)

## `eigh`

Computes the eigenvalues and orthonormal eigenvectors of a real symmetric matrix (`A = V * diag(values) * Vᵀ`).

```luau
matrix:eigh(): EighResult
```

### Parameters

None (`self` must be a real symmetric square matrix)

### Returns

- [`EighResult`](/api/#eighresult) — `{ values: { number }, vectors: Matrix }`
  - `values`: Array of eigenvalues sorted in descending order
  - `vectors`: `n x n` matrix whose columns are the corresponding orthonormal eigenvectors

::: warning Warning
Raises an error if the matrix is not square or does not satisfy the symmetry condition (`|A[i,j] - A[j,i]| < 1e-9`).
:::

## `svd`

Performs reduced Singular Value Decomposition (SVD) on an arbitrary `m x n` matrix (`A = U * diag(S) * Vᵀ`).

```luau
matrix:svd(): SVDResult
```

### Parameters

None (supports any `m x n` matrix)

### Returns

- [`SVDResult`](/api/#svdresult) — `{ U: Matrix, S: { number }, V: Matrix }`
  - `U`: Left singular vector matrix (`m x k`, `k = min(m, n)`)
  - `S`: Array of singular values sorted in descending order (length `k`)
  - `V`: Right singular vector matrix (`n x k`)
