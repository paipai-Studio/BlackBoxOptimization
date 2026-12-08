# 新算法添加流程 (Build Guide)

> 每次向 BlackBoxOptimization 框架添加一个新算法时，按照本流程执行。
> 目标：**零编译器警告 + 100% 测试通过 + 预算守卫严格 + 解始终在 bounds 内**。

## 流程概览（7 步，严格按序）

```
Phase 0: 设计 — 回答 3 个问题（查重/预期/evaluate 调用点数）
Phase 1: 实现 — Config + 守卫 + MoonBit 坑 + 预算守卫清单
Phase 2: 注册 — benchmark.mbt + moon check 零警告
Phase 3: 探针验证（⚠️ 正式步骤，不可跳过）— 5 函数 × 4 维度 × 参照算法均值对比
Phase 4: 测试 — 5 层测试（注册/EdgeAlgo/收敛/硬约束/反例）+ 探针数据驱动断言
Phase 5: 终验 — moon check && moon test && moon test --release
```

**Phase 3 探针为什么是正式步骤？**
- 前 15 个新算法走"实现→写测试→pass"，看起来顺利
- **直到 RED**：没跑探针就不会发现它赢 CD 9 个数量级的 SOTA 性能，也不会写对应的强断言测试
- 探针是连接 Phase 0 的 Q2 假设和 Phase 4 测试断言的**唯一桥梁**。没有探针，测试就是瞎写。
- 参数扫描探针（Phase 3.5）可以发现"参数无解的结构性失败"（如 AGS 在 Rosenbrock 上）

---

## 0. 设计阶段：先回答 3 个问题

在开始写代码之前，明确以下几点：

### Q1: 这个算法引入了什么**全新的搜索范式**？
❌ 不要做已有算法的轻微变体（如"把 GA 的交叉概率从 0.7 改成 0.8"）
✅ 要做现有框架里**没有的机制**。比如：
- 有限差分数值梯度（TRR、FDMD）→ 框架之前没有任何用数值梯度的
- 镜像采样（OBS）→ 之前所有算法都是随机扰动，没人利用 bounds 对称性
- 随机块坐标下降（SBCD）→ 框架有 CD（固定序）和 DDS（概率子集），但没有"块"这个概念
- **随机嵌入降维（RED）** → 所有 407 个现有算法都在 R^d 搜索，RED 是第一个真正降维到 R^k 的

**快速查重**：在 `lib/benchmark.mbt` 里 `grep -i 'name: "关键词"'` 确认没有。

### Q2: 它适用于哪类函数？（提前预期优缺点）
⚠️ **这是假设，不是结论。探针阶段会打脸或证实。**

| 耦合结构 | 好的搜索范式 | 坏的搜索范式 |
|---------|-------------|-------------|
| 邻维度耦合（Rosenbrock x[i+1]≈x[i]²） | 块结构（SBCD）、逐维精修（CD） | 随机投影（RED）、梯度法（TRR） |
| 全局乘积耦合（Griewank Πcos()） | 概率任意子集（DDS）、降维投影（RED） | 固定块（SBCD）、镜像（OBS） |
| 狭长谷底 + plateau（Rosenbrock） | 多起点、概率子集 | 梯度法（TRR/FDMD/AGS） |
| 多峰欺骗（Ackley） | 降维投影（RED）、重跳型 | 纯精修型（CD） |
| 平滑凸（Sphere） | 几乎所有算法 | 块结构（SBCD 在 k 太小时可能反卡） |

**RED 反直觉案例**（探针发现）：
- 我预测 "Sphere/Ackley 存疑" → 实测 RED 在 Sphere d=30 **赢 CD 9 个数量级**（6.8e-33 vs 8.7e-24）
- 我预测 "降维丢失耦合信息是劣势" → 实测降维在平滑凸和欺骗多峰上反而是**优势**
- 我预测 "Rosenbrock 有难度" → 实测部分赢 DDS（但确实不如 CD）

**教训**：写 Q2 的目的不是"猜对"，是**让你对探针结果有预期**，方便识别哪些结果是反直觉的、值得写反例测试固化。

### Q3: 算法核心循环里有**多少处** evaluate() 调用点？
每一个调用点都必须有**独立的预算守卫**。别指望循环顶部的 `while evaluations < max_evals` 能覆盖。
```
❌ 典型 bug：
   while evaluations < max_evals {
     // 循环内没有守卫，下面这行可能让 evaluations 越界
     if step < 1e-10 { x = random_solution(...); fx = evaluate(f, x); evaluations++ }
   }
✅ 正确：
   while evaluations < max_evals {
     if step < 1e-10 && evaluations + 1 < max_evals { ... }
   }
```

---

## 1. 实现阶段（`lib/classic_algorithms.mbt`）

### 1.1 必须包含的 3 个导出项
每个算法需要导出：Config 结构体 + make_config 构造函数 + 主算法函数

```moonbit
///|
pub struct XxxConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  // ... 算法特有参数
}

///|
pub fn make_xxx_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  // ...
) -> XxxConfig {
  XxxConfig::{ max_evaluations, dimension, bounds, /* ... */ }
}

///|
pub fn xxx_search(config : XxxConfig, f : (Array[Double]) -> Double, rng : RNG) -> OptimizationResult { ... }
```

### 1.2 强制前置守卫（**最容易忘！**）
```moonbit
if max_evals <= 0 || dim <= 0 {
  return OptimizationResult::{ best_solution: [], best_value: 1.0e308, evaluations: 0 }
}
```
1.0e308 是项目统一的 sentinel 值（在 `test/extra_test.mbt` 的 edge_algos 里所有算法都检查这个）。

### 1.3 MoonBit 语言坑（重要！）
| 陷阱 | 错误写法 | 正确写法 |
|------|---------|---------|
| **Array 是引用语义** | `let x_plus = x_best`（alias！） | 深拷贝 `let x_plus : Array[Double] = []; for d in 0..<dim { x_plus.push(x_best[d]) }` |
| **Assert_true 无 message** | `assert_true(cond, "msg")` | `assert_true(cond)` |
| **Double 字面量** | `1e10`（parse error） | `1.0e10` |
| **未使用变量必须处理** | 会触发 Error 级 warning | 不用的用 `_name` 或干脆删掉 |
| **闭包 + Ref 计数** | — | `let calls = Ref(0); let f = fn(x) { calls.val = calls.val + 1; target(x) }` |
| **for 循环变量未使用** | `for d in 0..<dim { array.push(0.0) }` | `for _d in 0..<dim { ... }` |

### 1.4 每处 evaluate() 调用点的预算守卫清单

```
入口 evaluate:  evaluate(f, x_initial)          → 循环前检查 max_evals <= 0
循环内 1:       evaluate(f, candidate)          → 调用前检查 evaluations + 1 <= max_evals
循环内 2（梯度类）: O(d) 次有限差分             → 调用前检查 evaluations + dim + 1 <= max_evals
循环内 3（重跳/重启）: evaluate(f, restarted_x)  → 调用前检查 evaluations + 1 <= max_evals
```

### 1.5 RNG 传递规范
算法签名统一用 `rng : RNG`，由 benchmark.mbt 的注册入口传入。算法内部调用 `RNG::next(rng)` 生成随机数，**不要自己创建 RNG**。

### 1.6 公共工具函数（复用）
以下函数已在 `classic_algorithms.mbt` 中，直接调用即可：
- `random_solution(dim, bounds, rng) → Array[Double]`
- `evaluate(f, x) → Double`
- `box_muller(u1, u2) → Double`（高斯扰动）
- `approx_gradient(f, x, fx, dim, eps, bounds) → Array[Double]`（有限差分梯度，TRR/FDMD 共用）

---

## 2. 注册阶段（`lib/benchmark.mbt`）

在 `default_algorithms()` 函数的 entries.push 列表末尾添加：

```moonbit
entries.push(AlgoEntry::{
  name: "Algorithm Display Name",
  run: (e, d, b, r, f) => {
    xxx_search(make_xxx_config(e, d, b, /* 默认参数 */), f, r)
  },
})
```

注册参数选择原则：
- `initial_step` / `step_scale` → 相对 bounds 跨度的合理比例（如 `span * 0.25` 或固定 `1.0`，搜索域大的函数在测试时单独调）
- `block_size` → 自适应 `if d >= 4 { 2 } else { 1 }`
- `epsilon_grad` → `1.0e-5`（不要太小，WASM 精度有限）

### 编译检查
```bash
export PATH="/home/alice/.moon/bin:$PATH"
cd /data/code/BlackBoxOptimization
moon check
# 必须零警告！Warning 在这个项目里按 Error 处理
```

---

## 3. 探针验证阶段（**正式步骤，不可跳过**）

> **为什么探针是正式步骤而不是可选？**
> 前 15 个新算法都是"写实现 → 写测试 → pass"，看起来很顺利。直到 RED：
> - 如果没跑探针，我会以为它"和 DDS/SBCD 差不多"，错过它**赢 CD 9 个数量级**的 SOTA 性能
> - 如果没跑探针，我会在测试里写过于保守的断言（比如用 `red.best_value < 1e-5` 而不是 `red.best_value * 1e10 < cd.best_value`）
> - 如果没跑探针，我不会发现 RED 在 Rosenbrock d=30 上**部分赢 DDS**（验证了"降维=丢失耦合"的假设不完全成立）
>
> **探针是连接 Q2 假设和 Step 4 测试的桥梁**。没有探针，测试就是瞎写。

### 3.1 探针文件模板

写临时文件到 `test/probe_xxx.mbt`，**只跑均值对比，不写任何断言**：

```moonbit
///|
test "PROBE_xxx: baseline stats" {
  let b = @lib.make_bounds(-5.0, 5.0)
  // 必跑函数集（覆盖所有耦合结构）
  let fns = [
    (@lib.sphere_function, "Sph"),      // 平滑凸 → sanity check
    (@lib.rosenbrock_function, "Ros"),  // 邻维耦合 + 狭长谷底 → 梯度法反例检测器
    (@lib.griewank_function, "Gri"),    // 全局乘积耦合 → 块结构 vs 概率子集
    (@lib.ackley_function, "Ack"),      // 欺骗性多峰 → 精修型反例检测器
    (@lib.rastrigin_function, "Ras"),  // 可分多峰 → 重跳型 sanity check
  ]
  // 必跑维度：d=5（默认）、d=10（中等）、d=20/d=30（极端）
  let dims = [5, 10, 20, 30]

  for fi in 0..<fns.length() {
    let (f, fname) = fns[fi]
    for di in 0..<dims.length() {
      let d = dims[di]
      let budget = d * 2000   // 预算随维度线性增长
      let mut new_sum = 0.0    // 新算法
      let mut cd_sum = 0.0     // 参照：CD（逐维精修 SOTA）
      let mut dds_sum = 0.0    // 参照：DDS（概率子集 SOTA）
      let mut rs_sum = 0.0     // 参照：Random Search（基线）
      for s in 0..<5 {
        let rng = @lib.make_rng((s * 17 + 1).to_double())
        new_sum = new_sum + @lib.xxx_search(@lib.make_xxx_config(budget, d, b, ...), f, rng.fork()).best_value
        cd_sum = cd_sum + @lib.coordinate_descent(@lib.make_coordinate_descent_config(budget, d, b, 1.0, 0.5), f, rng.fork()).best_value
        dds_sum = dds_sum + @lib.dds(@lib.make_dds_config(budget, d, b, 1.0), f, rng.fork()).best_value
        rs_sum = rs_sum + @lib.random_search(@lib.make_random_search_config(budget, d, b), f, rng.fork()).best_value
      }
      println("  \{fname} d=\{d}: NEW=\{new_sum/5.0} CD=\{cd_sum/5.0} DDS=\{dds_sum/5.0} RS=\{rs_sum/5.0}")
    }
  }
  assert_true(true)  // 让测试框架不报错
}
```

### 3.2 大搜索域补充测（必要时）

Griewank 的标准搜索域是 [-600, 600]（不是 [-5, 5]），单独加一轮：
```moonbit
let b600 = @lib.make_bounds(-600.0, 600.0)
println("  --- Griewank domain [-600,600] ---")
// ... 同上循环，只换 bounds 和 initial_step（建议调至 span 的 1/12）
```

### 3.3 探针结果怎么用？

跑完后回答 **3 个问题**，决定 Step 4 怎么写测试：

| 问题 | 如果答案是... | Step 4 测试怎么写 |
|------|-------------|-------------------|
| **新算法在哪几个函数上最好？** | 找到 SOTA 函数 | Layer 3 写"赢 CD 9 个数量级"这类强断言 |
| **新算法在哪几个函数上系统性差？** | 找到反例函数 | Layer 5 写反例测试固化知识（不是 bug！） |
| **新算法的性能随维度变化吗？** | 发现尺度规律 | 在高维/低维分别写测试 |

**RED 探针回答的 3 个问题：**

| 问题 | RED 答案 | Step 4 对应测试 |
|------|---------|----------------|
| 哪几个函数上最好？ | Sphere/Ackley/Griewank/Rastrigin 全部赢 CD 或完美 | Layer 3 四个收敛质量测试 |
| 哪几个函数上差？ | Rosenbrock d=30（降维丢失耦合） | Layer 3 反例测试：`still beats DDS but not CD` |
| 性能随维度变化吗？ | **不降反升**（d=30 Sphere 仍到 1e-33） | Layer 3 专门测 d=30 极端维度 |

### 3.4 RED 探针实测（完整原始数据）

```
Sphere:     d=5 k=3:  RED=2.1e-43  CD=1.6e-24  DDS=1.2e-5    RS=0.83
            d=30 k=5: RED=6.8e-33  CD=8.7e-24  DDS=3.3e-4    RS=88.0   ← 赢 CD 9 个数量级
Ackley:     d=30 k=5: RED=1.1e-14  CD=2.1e-12  DDS=0.013     RS=7.41   ← 赢 CD 2 个数量级
Griewank:   d=30 k=5: RED=0.0      CD=0.0      DDS=0.058     RS=1.01   ← 完美
Griewank[-600,600]: d=30: RED=0.0  CD=—       DDS=0.047     —         ← 完美
Rastrigin:  d=30 k=5: RED=0.0      CD=1.9e-13  DDS=0.065     RS=309    ← 完美
Rosenbrock: d=30 k=5: RED=28.9     CD=6.25     DDS=37.5      RS=66,998 ← 赢 DDS，但不如 CD
```

### 3.5 参数扫描探针（可选，当算法有敏感参数时）

如果探针发现某个参数（如 `adapt_factor`、`shrink_rate`、`block_size`）影响很大，可以写一个参数扫描探针：
```moonbit
///|
test "PROBE_xxx_param: adapt_factor scan" {
  let b = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function
  let factors = [1.2, 1.5, 2.0, 3.0, 4.0]
  for fi in 0..<factors.length() {
    let af = factors[fi]
    let mut sum = 0.0
    for s in 0..<10 {
      sum = sum + @lib.xxx_search(@lib.make_xxx_config(20000, 10, b, af, ...), f, @lib.make_rng((s*17+1).to_double())).best_value
    }
    println("  adapt=\{af}: mean=\{sum/10.0}")
  }
  assert_true(true)
}
```
**AGS 参数扫描案例**：adapt_factor ∈ [1.2, 1.5, 2.0, 3.0, 4.0] 全部 mean > 50（Rosenbrock d=10）→ 证明 AGS 在狭长谷底**参数无解**，是结构性失败。扫描结果用来写 Layer 5 反例测试。

### 3.6 探针后清理

```bash
rm test/probe_xxx.mbt
```

**不要保留探针文件**：它们会增加测试时间、污染测试输出、在 commit 历史里留下噪声。探针的唯一目的是获取基线数据，获取完就删。

---

## 4. 测试阶段（`test/extra_test.mbt`）

### 4.1 必须有的测试层

```
Layer 1: 注册确认（1 个 test）
  → 名字确实出现在 default_algorithms() 里

Layer 2: edge_algos() 扩展（自动覆盖边界异常）
  → 在已有的 EdgeAlgo 数组末尾加一个 run 闭包
  → 覆盖 budget=0 / budget=-1 / dim=0 / dim=-1 / bounds 退化

Layer 3: 核心收敛质量（1-2 个 test）
  → 在 Sphere / 最拿手的函数上跑 5 seed，ok_count >= 4

Layer 4: 硬约束验证（1 个 test）
  → evaluations == actual_calls
  → evaluations <= budget
  → best_value.is_finite()
  → best_solution 在 bounds 内
  → 用 Ref 闭包计数，见 lib_test.mbt 的范例

Layer 5: 反例/互补认知（0-2 个 test）
  → 利用探针发现的"这个算法在哪些函数上不行"来写反例
  → 反例不是 bug，是算法边界的知识！
  → 例：TRR/FDMD 在 Rosenbrock 上比 RS 还差、SBCD 在 Griewank 上失败
```

### 4.2 断言的鲁棒性设计
```moonbit
❌ 脆弱（1 seed 波动就挂）：
   assert_true(result.best_value < 0.001)
✅ 鲁棒（多 seed 容错）：
   let mut ok = 0
   for s in 0..<5 { if per_seed_threshold(result[s]) { ok = ok + 1 } }
   assert_true(ok >= 4)  // 允许 1 个 outlier
✅ 更鲁棒（跨算法逐 seed 比较）：
   for s in 0..<5 {
     let rng = @lib.make_rng(...)
     let a = algo_a(rng.fork())
     let b = algo_b(rng.fork())
     assert_true(a.best_value * 100.0 < b.best_value || a.best_value < threshold)
   }
```

### 4.3 梯度类算法的预算守卫特殊处理
有限差分每轮消耗 O(d) evaluations。循环顶部守卫不能只写 `evaluations < max_evals`，必须：
```moonbit
while evaluations < max_evals {
  if evaluations + dim + 1 > max_evals { break }  // 确保能负担梯度 + 候选
  let g = approx_gradient(...)
  evaluations = evaluations + dim
  // ... Cauchy 步 / 动量更新
  if evaluations >= max_evals { break }
  let f_new = evaluate(f, x_new)
  evaluations = evaluations + 1
}
```

### 4.4 EdgeAlgo 闭包模板
在 `test/extra_test.mbt` 的 `edge_algos()` 函数中添加：
```moonbit
EdgeAlgo::{
  run: fn(budget, dim, bounds, rng, f) {
    xxx_search(make_xxx_config(budget, dim, bounds, /*默认参数*/), f, rng)
  },
},
```
这个函数会被"registry stays within evaluation budget"测试遍历，**自动覆盖所有 edge case**！

---

## 5. 终验阶段

```bash
# 编译零警告
moon check
# 全部测试通过
moon test
# （可选）release 模式
moon test --release
```

通过后才算完成。

---

## 6. 已实现 15 个算法的速查表

| 批次 | 算法 | 核心机制 | 优势函数 | 劣势函数 |
|------|------|---------|---------|---------|
| 1 | RLS | 高斯扰动 + 固定衰减 0.995 | 一般 | 狭长谷底 |
| 1 | Metropolis | 固定温度 MCMC | 多峰 | 收敛慢 |
| 1 | Random Walk | 均匀 U(-s,s) + 固定步长 | 一般 | 步长难调 |
| 1 | CD | 固定序逐维贪心精修 | Sphere/Ackley | 邻维耦合弱 |
| 1 | PS | Compass stencil（坐标方向探测） | 一般 | 依赖初始步长 |
| 2 | DDS | 概率性子集选择，p→0 递减 | **所有耦合类型** | — |
| 2 | FI-HC | 第一个改进即接受的 Hill Climbing | Rosenbrock | 多峰欺骗 |
| 2 | Multi-Start | K 个随机起点 × Local Search | 多峰 | 每起点预算少 |
| 2 | AGS | 改进×adapt、未改进/adapt 的自适配步长 | — | **Rosenbrock 崩溃** |
| 2 | RDLS | 随机方向 + Armijo backtracking line search | 平滑凸 | 狭长谷底 |
| 3 | TRR | 局部二次模型 + 信赖域 Cauchy 步 | **Griewank/平滑凸** | **Rosenbrock 崩溃** |
| 3 | OBS | 边界镜像 x'=lb+ub-x + 随机扰动 | — | **所有函数比 RS 差** |
| 3 | **SBCD** | 随机块坐标下降 + 每轮重洗牌 | **Rosenbrock Ackley** | **Griewank 双峰** |
| 3 | FDMD | 有限差分梯度 + 重球动量 | 平滑凸（Sphere） | **Rosenbrock 崩溃** |
| 3 | ABS | 动态 λ Barrier 软约束 | — | **所有函数比 RS 差** |

---

## 7. 常见错误速查

| 错误 | 触发场景 | 修复 |
|------|---------|------|
| evaluations 越界 +1 | evaluate 在 if 分支里，分支本身没有预算守卫 | 每个 evaluate 调用点前都加独立的 `if evaluations + N < max_evals` |
| 解不收敛（均值 1000×） | 梯度法在狭长谷底（Rosenbrock）或 Barrier 失控 | 不是 bug，是算法不适用这类函数 → 写反例测试固化知识 |
| 解不收敛（多 seed 波动大） | SBCD 在 Griewank 上的双峰 | 不是 bug，是固定块边界 vs 全局耦合的本质矛盾 |
| evaluate 返回 sentinel 1.0e308 | max_evals <= 0 或 dim <= 0 但仍做了 evaluate | 检查入口守卫是不是覆盖了所有提前退出路径 |
| moon test 报 registry budget 失败 | EdgeAlgo 里的 run 闭包没有预算守卫 | 回到实现阶段修算法本身的守卫 |
| 步长衰减 0.5 后直接停 | 没有重启机制的纯递减 | 加 `if step < min_step { step = initial_step; x = random_solution(...) }` |
| moon check warning "unused_value" | 临时调试变量 / 解包没用的字段 | 删掉或用 `_name` 前缀 |
| Array 是 alias 不是 copy | `let x_new = x_best` 在 MoonBit 里 | 深拷贝：`let x_new : Array[Double] = []; for d in 0..<dim { x_new.push(x_best[d]) }` |
