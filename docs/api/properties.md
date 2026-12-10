# Properties & Analysis

Methods for computing matrix trace, norms, numerical rank, condition number, and Moore-Penrose pseudoinverse.

## `trace`

Returns the sum of the main diagonal elements of a square matrix (`tr(A) = ∑ A[i, i]`).

```luau
matrix:trace(): number
```

### Parameters

None (`self` must be a square matrix)

### Returns

- `number` — Trace value

## `norm`

Computes the matrix norm.

```luau
matrix:norm(kind: NormKind?): number
```

### Parameters

- `kind: NormKind?` — Norm kind ([`NormKind`](/api/#normkind)). One of `"fro"` (default), `"l1"`, or `"linf"`

### Returns

- `number` — Matrix norm value of the specified kind
  - `"fro"`: Frobenius norm `sqrt(∑ |A[i, j]|²)` (scaled to prevent overflow/underflow)
  - `"l1"`: Maximum absolute column sum `max_j ∑_i |A[i, j]|`
  - `"linf"`: Maximum absolute row sum `max_i ∑_j |A[i, j]|`

## `rank`

Computes the numerical rank of a matrix using SVD.

```luau
matrix:rank(tol: number?): number
```

### Parameters

- `tol: number?` — Singular value threshold below which values are treated as zero. Defaults to `max(rows, cols) * S[1] * 1e-12`

### Returns

- `number` — Number of singular values strictly greater than `tol`

## `cond`

Computes the 2-norm condition number (`σ_max / σ_min`) of a matrix using SVD.

```luau
matrix:cond(): number
```

### Parameters

None

### Returns

- `number` — Condition number (`math.huge` if the matrix is singular, i.e., maximum singular value is `0` or minimum singular value is `<= 0`)

## `pinv`

Computes the Moore-Penrose pseudoinverse (`A⁺ = V * Σ⁺ * Uᵀ`) of a matrix using SVD.

```luau
matrix:pinv(tol: number?): Matrix
```

### Parameters

- `tol: number?` — Singular value cutoff threshold below which values are treated as zero. Defaults to `max(rows, cols) * S[1] * 1e-12`

### Returns

- `Matrix` — Pseudoinverse matrix `A⁺` of size `cols x rows`
