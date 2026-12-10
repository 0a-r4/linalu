---
layout: home

hero:
  name: "Linalu"
  text: "Luau Linear Algebra Library"
  tagline: High-Performance Linear Algebra Library for Luau.
  actions:
    - theme: brand
      text: Getting Started
      link: /getting-started
    - theme: alt
      text: API Reference
      link: /api/

features:
  - title: Native buffer storage
    details: Uses flat f64 buffers instead of nested Lua tables, built for --!native codegen.
  - title: Zero-copy views & low GC
    details: Strided transpose and slice without copying memory, paired with scratch buffer pooling and in-place (*Into) APIs.
  - title: Complete solver suite
    details: Ships with LU, Cholesky, QR, eigh, svd, solve, lstsq, and pinv in dependency-free --!strict Luau (runs on Roblox and Lune).
