---
layout: home

hero:
  name: "linalu"
  text: "Luau Linear Algebra Library"
  tagline: High-performance, zero-dependency general-purpose matrix computation library built on f64 buffers
  actions:
    - theme: brand
      text: API Reference
      link: /api/
    - theme: alt
      text: View Constructors
      link: /api/constructors

features:
  - title: Runtime-Agnostic & Zero Dependencies
    details: Built solely on the Luau standard library (buffer, math, table, string), running identically on both Roblox and Lute runtimes.
  - title: f64 Strided View Architecture
    details: Uses 64-bit floating-point (f64) buffers with strided views (offset, rowStride, colStride) for zero-copy transpose and slicing.
  - title: Numerically Stable Decompositions & Zero-Allocation Ops
    details: Provides LU, Cholesky, QR, Eigh, and SVD decompositions and linear solvers, plus in-place (*Into) methods for real-time loops.
---


