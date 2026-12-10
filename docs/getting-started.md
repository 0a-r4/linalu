# Getting Started

**Linalu** is a zero-dependency, performance-oriented linear algebra library for Luau built on `f64` `buffer`s and strided views. It runs identically on both **Roblox** and standalone Luau runtimes such as **Lute**.

## Installation

Choose an installation method below to view the setup instructions:

<script setup>
import { reactive } from 'vue'

const open = reactive({
  wally: false,
  pesde: false,
  github: false
})

function toggle(key) {
  open[key] = !open[key]
}
</script>

<div class="install-item" :class="{ 'is-open': open.wally }">
<button type="button" class="install-trigger" @click="toggle('wally')" :aria-expanded="open.wally">
  <span class="install-title">
    <strong>Wally</strong>
  </span>
  <span class="install-chevron" :class="{ open: open.wally }">▾</span>
</button>
<div v-show="open.wally" class="install-content">

Add `Linalu` to your `wally.toml`:

```toml
[dependencies]
linalu = "0a-r4/linalu@0.1.0"
```

Then run:

```bash
wally install
```

Require it in your Roblox project (assuming Wally packages are synced to `ReplicatedStorage.Packages`):

```luau
local ReplicatedStorage = game:GetService("ReplicatedStorage")
local Matrix = require(ReplicatedStorage.Packages.linalu)
```

</div>
</div>

<div class="install-item" :class="{ 'is-open': open.pesde }">
<button type="button" class="install-trigger" @click="toggle('pesde')" :aria-expanded="open.pesde">
  <span class="install-title">
    <strong>pesde</strong>
  </span>
  <span class="install-chevron" :class="{ open: open.pesde }">▾</span>
</button>
<div v-show="open.pesde" class="install-content">

Install `Linalu` via the pesde CLI:

```bash
pesde add 0a_r4/linalu
pesde install
```

Or add it directly to your `pesde.toml`:

```toml
[dependencies]
linalu = { name = "0a_r4/linalu", version = "^0.1.0" }
```

Then require it in your Luau code:

```luau
local Matrix = require("@pkg/linalu")
```

</div>
</div>

<div class="install-item" :class="{ 'is-open': open.github }">
<button type="button" class="install-trigger" @click="toggle('github')" :aria-expanded="open.github">
  <span class="install-title">
    <strong>GitHub</strong>
  </span>
  <span class="install-chevron" :class="{ open: open.github }">▾</span>
</button>
<div v-show="open.github" class="install-content">

You can download or clone the repository directly from GitHub:

```bash
git clone https://github.com/0a-r4/linalu.git
```

Or download the source archive from [github.com/0a-r4/linalu](https://github.com/0a-r4/linalu) and copy the `src/` directory into your project.

- **Standalone Luau / Lute**: Require the entry point `src/init.luau` (e.g. `local Matrix = require("./path/to/linalu/src")`).
- **Rojo**: Reference the `src/` directory in your `default.project.json` (or include `default.project.json` directly).

</div>
</div>

<style scoped>
.install-item {
  margin-bottom: 10px;
  border: 1px solid var(--vp-c-border);
  border-radius: 8px;
  background-color: var(--vp-c-bg-soft);
  overflow: hidden;
  transition: border-color 0.2s;
}

.install-item:last-of-type {
  margin-bottom: 24px;
}

.install-item:hover,
.install-item.is-open {
  border-color: var(--vp-c-brand-1);
}

.install-trigger {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 16px;
  border: none;
  background: transparent;
  color: var(--vp-c-text-1);
  font-size: 15px;
  cursor: pointer;
  text-align: left;
}

.install-title {
  display: flex;
  align-items: center;
  gap: 10px;
}

.install-badge {
  font-size: 12px;
  padding: 2px 8px;
  border-radius: 999px;
  background-color: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
  font-weight: 500;
}

.install-chevron {
  font-size: 13px;
  color: var(--vp-c-text-2);
  transition: transform 0.2s;
}

.install-chevron.open {
  transform: rotate(180deg);
}

.install-content {
  padding: 4px 16px 16px;
  border-top: 1px solid var(--vp-c-divider);
  background-color: var(--vp-c-bg);
}

.install-content > :first-child {
  margin-top: 12px;
}

.install-content > :last-child {
  margin-bottom: 0;
}
</style>

## Quick Example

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

## Next Steps

- Explore [Overview & Types](/api/) to learn about `MatrixData`, `f64` buffers, and strided views.
- Browse [Constructors](/api/constructors), [Operations & Operators](/api/operations), and [Decompositions & Solvers](/api/decompositions).
