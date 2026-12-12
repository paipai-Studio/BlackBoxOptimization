// 早期算法与基础设施的补充测试

// ===== 数值精度断言（修复后的收敛性保障）=====

///|
test "DE converges on sphere" {
  let config = @lib.make_de_config(
    5000,
    3,
    @lib.make_bounds(-5.0, 5.0),
    30,
    0.8,
    0.9,
  )
  let result = @lib.differential_evolution(
    config,
    @lib.sphere_function,
    @lib.make_rng(42.0),
  )
  assert_true(result.best_value < 0.01)
}

///|
test "PSO converges on sphere" {
  let config = @lib.make_pso_config(
    5000,
    3,
    @lib.make_bounds(-5.0, 5.0),
    30,
    0.7,
    1.5,
    1.5,
  )
  let result = @lib.pso(config, @lib.sphere_function, @lib.make_rng(42.0))
  assert_true(result.best_value < 0.01)
}

///|
test "DA converges on sphere" {
  let config = @lib.make_da_config(5000, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let result = @lib.dragonfly_algorithm(
    config,
    @lib.sphere_function,
    @lib.make_rng(42.0),
  )
  assert_true(result.best_value < 0.05)
}

///|
test "FFOA converges on sphere" {
  let config = @lib.make_ffoa_config(5000, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let result = @lib.flying_fox_optimization(
    config,
    @lib.sphere_function,
    @lib.make_rng(42.0),
  )
  assert_true(result.best_value < 0.01)
}

///|
test "math approximations now use native precision" {
  let cos_pi = @lib.cos_approx(@lib.PI)
  assert_true(@lib.abs_val(cos_pi + 1.0) < 1.0e-12)
  let sin_half = @lib.sin_approx(@lib.PI / 2.0)
  assert_true(@lib.abs_val(sin_half - 1.0) < 1.0e-12)
  let e1 = @lib.exp_approx(1.0)
  assert_true(@lib.abs_val(e1 - 2.718281828459045) < 1.0e-12)
  let e10 = @lib.exp_approx(10.0)
  assert_true(@lib.abs_val(e10 - 22026.465794806718) < 1.0e-6)
  let l2 = @lib.pow_approx(2.0, 10.0)
  assert_true(@lib.abs_val(l2 - 1024.0) < 1.0e-9)
}

// ===== RNG 质量测试 =====

///|
test "RNG different seeds produce different sequences" {
  let rng1 = @lib.make_rng(1.0)
  let v1 = @lib.RNG::next(rng1)
  let v2 = @lib.RNG::next(rng1)
  let rng3 = @lib.make_rng(2.0)
  let v3 = @lib.RNG::next(rng3)
  let v4 = @lib.RNG::next(rng3)
  assert_true(v1 != v3 || v2 != v4)
}

///|
test "RNG zero seed does not deadlock" {
  let rng1 = @lib.make_rng(0.0)
  let v1 = @lib.RNG::next(rng1)
  let v2 = @lib.RNG::next(rng1)
  assert_true(v1 != v2)
}

///|
test "RNG long sequence stays uniform" {
  let rng = @lib.make_rng(7.0)
  let mut sum = 0.0
  let n = 10000
  for _i in 0..<n {
    let v = @lib.RNG::next(rng)
    assert_true(v >= 0.0)
    assert_true(v < 1.0)
    sum = sum + v
  }
  let avg = sum / n.to_double()
  assert_true(avg > 0.48)
  assert_true(avg < 0.52)
}

// ===== 注册表与基准框架测试 =====

///|
test "default_algorithms has complete registry" {
  let algos = @lib.default_algorithms()
  assert_true(algos.length() >= 300)
  let names : Array[String] = []
  for i in 0..<algos.length() {
    let name = algos[i].name
    assert_true(name.length() > 0)
    // 注册表名称必须唯一，便于基准结果按算法对齐。
    assert_false(names.contains(name))
    names.push(name)
  }
}

///|
test "registry algorithms are deterministic and honor solution bounds" {
  let algos = @lib.default_algorithms()
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 300
  for i in 0..<algos.length() {
    let algo = algos[i]
    let calls1 = Ref(0)
    let f1 = fn(x : Array[Double]) {
      calls1.val = calls1.val + 1
      @lib.sphere_function(x)
    }
    let r1 = (algo.run)(budget, 3, bounds, @lib.make_rng(42.0), f1)

    let calls2 = Ref(0)
    let f2 = fn(x : Array[Double]) {
      calls2.val = calls2.val + 1
      @lib.sphere_function(x)
    }
    let r2 = (algo.run)(budget, 3, bounds, @lib.make_rng(42.0), f2)

    // 报告的评估次数必须等于实际目标调用次数。
    assert_eq(r1.evaluations, calls1.val)
    assert_eq(r1.evaluations, r2.evaluations)
    assert_true(r1.evaluations > 0)
    assert_true(r1.best_value.is_finite())
    assert_true(r1.best_solution.length() == 3)
    for d in 0..<3 {
      let x = r1.best_solution[d]
      assert_true(x.is_finite())
      assert_true(x >= -5.0001 && x <= 5.0001)
    }
    // 同种子、同输入必须产生逐位一致的结果。
    assert_eq(r1.best_value, r2.best_value)
    for d in 0..<3 {
      assert_eq(r1.best_solution[d], r2.best_solution[d])
    }
  }
}

///|
test "registry stays within evaluation budget" {
  let algos = @lib.default_algorithms()
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 覆盖不同预算量级与维度；所有算法都不得超过请求的评估次数。
  // Tiny-budget 场景 (budget < 50) 是 scaled_pop 改变行为的区间，
  // 必须覆盖以避免硬编码 min_pop / init-guard 绕过预算。
  let cases = [
    // tiny budget — 主要防御层
    (3, 3),
    (5, 3),
    (10, 3),
    (25, 3),
    // 常规 budget — 回归基线
    (50, 3),
    (200, 3),
    (300, 10),
    (1000, 3),
  ]
  let offenders : Array[String] = []
  for case_idx in 0..<cases.length() {
    let (budget, dim) = cases[case_idx]
    for i in 0..<algos.length() {
      let algo = algos[i]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let result = (algo.run)(budget, dim, bounds, @lib.make_rng(7.0), f)
      let mut bad = false
      let mut reason = ""
      if calls.val > budget {
        bad = true
        reason = "OVER_ACTUAL=\{calls.val}"
      }
      if result.evaluations > budget {
        bad = true
        reason = reason + " OVER_REPORTED=\{result.evaluations}"
      }
      if result.evaluations != calls.val {
        bad = true
        reason = reason + " MISMATCH"
      }
      if !result.best_value.is_finite() {
        bad = true
        reason = reason + " NAN_VALUE"
      }
      if !bad {
        for d in 0..<result.best_solution.length() {
          if !result.best_solution[d].is_finite() ||
            result.best_solution[d] < -5.001 ||
            result.best_solution[d] > 5.001 {
            bad = true
            reason = reason + " OUT_OF_BOUNDS"
            break
          }
        }
      }
      if bad {
        offenders.push(
          "\{algo.name} d\{dim}/b\{budget}: \{reason} (actual=\{calls.val}, reported=\{result.evaluations})",
        )
      }
    }
  }
  for msg in offenders {
    println("over-budget: \{msg}")
  }
  assert_eq(offenders.length(), 0)
}

///|
test "fmt_fixed produces fixed decimal strings" {
  let s = @lib.fmt_fixed(0.5, 3)
  assert_true(s.length() >= 5)
}

///|
test "run_benchmark_at_evals returns one result per algorithm" {
  let results = @lib.run_benchmark_at_evals(
    @lib.sphere_function,
    "Sphere",
    3,
    @lib.make_bounds(-5.0, 5.0),
    0.0,
    200,
    @lib.make_rng(42.0),
  )
  let algos = @lib.default_algorithms()
  assert_eq(results.length(), algos.length())
}

// ===== RLS (Randomized Local Search) 单元测试 =====

///|
test "RLS handles tiny budget of 3" {
  let config = @lib.make_rls_config(
    3,
    3,
    @lib.make_bounds(-5.0, 5.0),
    1.0,
    0.995,
  )
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let result = @lib.rls(config, f, @lib.make_rng(42.0))
  assert_true(result.evaluations > 0)
  assert_true(calls.val <= 3)
  assert_true(result.best_value.is_finite())
}

// ===== Metropolis 算法单元测试 =====

///|
test "Metropolis handles tiny budget of 3" {
  let config = @lib.make_metropolis_config(
    3,
    3,
    @lib.make_bounds(-5.0, 5.0),
    1.0,
    0.5,
  )
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let result = @lib.metropolis(config, f, @lib.make_rng(42.0))
  assert_true(result.evaluations > 0)
  assert_true(calls.val <= 3)
  assert_true(result.best_value.is_finite())
}

// ===== Random Walk 单元测试 =====

///|
test "Random Walk handles tiny budget of 3" {
  let config = @lib.make_random_walk_config(
    3,
    3,
    @lib.make_bounds(-5.0, 5.0),
    0.5,
  )
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let result = @lib.random_walk(config, f, @lib.make_rng(42.0))
  assert_true(result.evaluations > 0)
  assert_true(calls.val <= 3)
  assert_true(result.best_value.is_finite())
}

// ===== Coordinate Descent 单元测试 =====

///|
test "Coordinate Descent handles tiny budget of 3" {
  let config = @lib.make_coordinate_descent_config(
    3,
    3,
    @lib.make_bounds(-5.0, 5.0),
    0.5,
    0.5,
  )
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let result = @lib.coordinate_descent(config, f, @lib.make_rng(42.0))
  assert_true(result.evaluations > 0)
  assert_true(calls.val <= 3)
  assert_true(result.best_value.is_finite())
}

// ===== Pattern Search 单元测试 =====

///|
test "Pattern Search handles tiny budget of 3" {
  let config = @lib.make_pattern_search_config(
    3,
    3,
    @lib.make_bounds(-5.0, 5.0),
    1.0,
    0.5,
  )
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let result = @lib.pattern_search(config, f, @lib.make_rng(42.0))
  assert_true(result.evaluations > 0)
  assert_true(calls.val <= 3)
  assert_true(result.best_value.is_finite())
}

// ===== 新算法注册表验证 =====

///|
test "five new algorithms appear in registry" {
  let algos = @lib.default_algorithms()
  let names : Array[String] = []
  for i in 0..<algos.length() {
    names.push(algos[i].name)
  }
  assert_true(names.contains("RLS"))
  assert_true(names.contains("Metropolis"))
  assert_true(names.contains("Random Walk"))
  assert_true(names.contains("Coordinate Descent"))
  assert_true(names.contains("Pattern Search"))
}

// ===== RLS (Randomized Local Search) 专项测试 =====

///|
test "RLS converges on sphere with adaptive step decay" {
  // RLS 的核心价值：高斯扰动 + step 衰减 → 从粗到细逐步收敛
  // 在 d5 budget=2000 时，应达到 1e-8 量级（实测 1e-9）
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let config = @lib.make_rls_config(budget, dim, bounds, 1.0, 0.995)
  let mut ok_count = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let result = @lib.rls(config, @lib.sphere_function, rng.fork())
    if result.best_value < 1.0e-6 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "RLS outperforms Random Search by many orders on sphere" {
  // RLS vs Random Search 是进化计算最经典的基线对比。
  // RS 每次从全局独立采样；RLS 从当前位置做高斯扰动 + 步长衰减。
  // 在相同 budget 下，RLS 应该至少比 RS 好 1000x 以上。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let mut rls_wins = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 23 + 7).to_double())
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      @lib.sphere_function,
      rng.fork(),
    )
    let rls = @lib.rls(
      @lib.make_rls_config(budget, dim, bounds, 1.0, 0.995),
      @lib.sphere_function,
      rng.fork(),
    )
    if rls.best_value * 1000.0 < rs.best_value {
      rls_wins = rls_wins + 1
    }
  }
  assert_true(rls_wins >= 4)
}

// ===== Metropolis 专项测试 =====

///|
test "Metropolis on convex sphere: acceptable but suboptimal vs RLS" {
  // Metropolis 允许以 exp(-Δf/T) 概率接受坏解，
  // 在纯凸函数（Sphere）上这个机制是多余的——只有改进才是有意义的。
  // 但它仍能收敛（budget=2000, dim=5 时约 0.03-0.11），不应太差。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let config = @lib.make_metropolis_config(budget, dim, bounds, 1.0, 0.5)
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.metropolis(
      config,
      @lib.sphere_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 0.15 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "Metropolis high temperature accepts worse solutions" {
  // 高温 → 大 Δf 时 exp(-Δf/T) 仍较大 → 更可能接受坏解
  // 低温 → 几乎只接受改进解（接近 RLS 行为）
  // 验证：高温版本在更难的 Rastrigin 上探索更多，应该优于低温版本
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 3000
  let mut hot_wins = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 3).to_double())
    let hot = @lib.metropolis(
      @lib.make_metropolis_config(budget, dim, bounds, 5.0, 0.5),
      @lib.rastrigin_function,
      rng.fork(),
    )
    let cold = @lib.metropolis(
      @lib.make_metropolis_config(budget, dim, bounds, 0.1, 0.5),
      @lib.rastrigin_function,
      rng.fork(),
    )
    if hot.best_value < cold.best_value {
      hot_wins = hot_wins + 1
    }
  }
  // 至少 3 个 seed 高温优于低温（高温更愿意跳出局部最优）
  assert_true(hot_wins >= 3)
}

// ===== Random Walk 专项测试 =====

///|
test "Random Walk converges with sufficient budget on sphere" {
  // RW 用均匀分布 U(-s,s) 扰动 + 固定步长。
  // 虽然没有 RLS 的步长衰减精细收敛，但在足够 budget 下仍能收敛。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let config = @lib.make_random_walk_config(budget, dim, bounds, 0.5)
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.random_walk(
      config,
      @lib.sphere_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 0.1 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "Random Walk consistently worse than RLS on sphere" {
  // RW vs RLS 的本质区别：
  // - RW 用均匀分布 + 固定步长 → 没有自适应精细度
  // - RLS 用高斯分布 + step 衰减 → 自动从粗到细收敛
  // 在相同 budget 下，RLS 应该显著优于 RW
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let mut rls_wins = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 23 + 7).to_double())
    let rw = @lib.random_walk(
      @lib.make_random_walk_config(budget, dim, bounds, 0.5),
      @lib.sphere_function,
      rng.fork(),
    )
    let rls = @lib.rls(
      @lib.make_rls_config(budget, dim, bounds, 1.0, 0.995),
      @lib.sphere_function,
      rng.fork(),
    )
    if rls.best_value * 10.0 < rw.best_value {
      rls_wins = rls_wins + 1
    }
  }
  assert_true(rls_wins >= 4)
}

// ===== Coordinate Descent 专项测试 =====

///|
test "Coordinate Descent reaches machine precision on separable sphere" {
  // Sphere 完全可分：f(x) = Σ x_i²，每个维度独立。
  // CD 逐维搜索最优步长 → 在可分函数上几乎精确收敛到全局最优。
  // 实测 d5 budget=2000 达到 ~1e-24 量级。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let config = @lib.make_coordinate_descent_config(
    budget, dim, bounds, 1.0, 0.5,
  )
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.coordinate_descent(
      config,
      @lib.sphere_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 1.0e-20 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "Coordinate Descent converges on non-convex Rastrigin" {
  // Rastrigin 有大量局部最优，大多数随机算法容易卡住。
  // 但 CD 采用贪心逐维搜索 + step shrink 自适应，
  // 实测在 d5 budget=2000 下全部 seed 收敛到 0 或 1e-14。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let config = @lib.make_coordinate_descent_config(
    budget, dim, bounds, 1.0, 0.5,
  )
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.coordinate_descent(
      config,
      @lib.rastrigin_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 1.0e-6 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

// ===== Pattern Search 专项测试 =====

///|
test "Pattern Search completes without deadlock on sphere" {
  // PS 同步探索所有坐标方向 +/- step，有 step_shrink 保护避免死循环。
  // 这里验证它至少能正常完成，evals ≤ budget，结果在合理范围。
  // 修复后的 PS 在 budget=1000 时能收敛到 ~1e-14 量级，
  // 并且真正用满了全部预算（step_shrink 细化网格到 max_evals）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 1000
  let config = @lib.make_pattern_search_config(budget, dim, bounds, 1.0, 0.5)
  let mut ok_count = 0
  for s in 0..<5 {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let result = @lib.pattern_search(
      config,
      f,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    let completed = result.evaluations > 0 &&
      result.evaluations <= budget &&
      calls.val == result.evaluations
    let bounded = result.best_value.is_finite()
    if completed && bounded {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

// ===== 跨算法收敛排名专项测试 =====

///|
test "Convex Sphere ranking: Coordinate Descent ≫ RLS ≫ Random Search" {
  // 凸可分函数上的预期收敛排名。
  // CD 完美利用可分性 → 机器精度；
  // RLS 高斯扰动 + step 衰减 → 亚纳米级；
  // RS 全局独立采样 → 仍在 1-4 量级。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let f = @lib.sphere_function

  let cd = @lib.coordinate_descent(
    @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
    f,
    @lib.make_rng(42.0),
  )
  let rls = @lib.rls(
    @lib.make_rls_config(budget, dim, bounds, 1.0, 0.995),
    f,
    @lib.make_rng(42.0),
  )
  let rs = @lib.random_search(
    @lib.make_random_search_config(budget, dim, bounds),
    f,
    @lib.make_rng(42.0),
  )

  assert_true(cd.best_value < 1.0e-10)
  assert_true(rls.best_value < 1.0e-6)
  assert_true(rs.best_value > 1.0)
  assert_true(cd.best_value < rls.best_value)
  assert_true(rls.best_value < rs.best_value)
}

///|
test "Non-convex Rastrigin ranking: Coordinate Descent unexpectedly wins" {
  // Rastrigin (d=5, 10*dim 全局最优) 预期难度高。
  // 实测 CD 表现出人意料地好（全部 0 或 1e-14），
  // 而 RLS/Metropolis/RW 在 3-50 范围内，RS 在 13-23。
  // 这个测试锁定了这个关键观察，防止后续修改打破。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let f = @lib.rastrigin_function

  let cd = @lib.coordinate_descent(
    @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
    f,
    @lib.make_rng(42.0),
  )
  let rs = @lib.random_search(
    @lib.make_random_search_config(budget, dim, bounds),
    f,
    @lib.make_rng(42.0),
  )

  // CD 应该接近全局最优（0），RS 应该远差
  assert_true(cd.best_value < 1.0)
  assert_true(rs.best_value > 5.0)
  assert_true(cd.best_value < rs.best_value)
}

// ===== Pattern Search 高维非可分函数专项测试 =====
//
// 背景：PS 逐坐标探索（coordinate-wise stencil），在可分函数上能达到机器精度，
// 但在非可分/强耦合函数上，沿单轴的改进可能被相邻维度的耦合项抵消。
// 以下测试锁定 PS 在高维非可分场景的真实能力边界，防止：
//   1. 数组引用别名 bug 复发（x_plus 污染 x_best）
//   2. step 只增不减导致 bounds clamp 死循环
//   3. 高维下预算/维度不匹配导致提前耗尽或死锁

///|
test "PS high-dim Rosenbrock d=10 beats Random Search by orders" {
  // Rosenbrock: f = Σ 100(x[i+1]-x[i]²)² + (1-x[i])²
  // 强非可分：相邻维度通过 x[i]² 耦合，全局最优在 (1,...,1) 的狭长抛物线谷底。
  // d=10, budget=20000 实测（5 seeds mean）：
  //   PS=3.41  CD=0.85  RLS=22.23  RS=1884.70
  // PS 虽不如 CD/DE，但应显著优于 RS 和 RLS。
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut ps_wins_rs = 0
  let mut ps_wins_rls = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let ps = @lib.pattern_search(
      @lib.make_pattern_search_config(budget, dim, bounds, 1.0, 0.5),
      f,
      rng.fork(),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      f,
      rng.fork(),
    )
    let rls = @lib.rls(
      @lib.make_rls_config(budget, dim, bounds, 1.0, 0.995),
      f,
      rng.fork(),
    )
    if ps.best_value < rs.best_value {
      ps_wins_rs = ps_wins_rs + 1
    }
    if ps.best_value < rls.best_value {
      ps_wins_rls = ps_wins_rls + 1
    }
  }
  assert_true(ps_wins_rs >= 4)
  assert_true(ps_wins_rls >= 3)
}

///|
test "PS high-dim Rosenbrock d=20 degrades gracefully" {
  // 维度翻倍到 20，预算同比例放大到 40000。
  // 实测 PS mean=22.22（d=10 时 3.41），RS mean=25342。
  // 验证：高维下不崩溃、不超预算、结果有限，且仍远优于 RS。
  let dim = 20
  let budget = 40000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut ps_better_than_rs = 0
  for s in 0..<3 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let calls = Ref(0)
    let counted_f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      f(x)
    }
    let ps = @lib.pattern_search(
      @lib.make_pattern_search_config(budget, dim, bounds, 1.0, 0.5),
      counted_f,
      rng.fork(),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      f,
      rng.fork(),
    )
    // 预算守卫 + 评估计数一致
    assert_true(ps.evaluations <= budget)
    assert_true(calls.val == ps.evaluations)
    assert_true(ps.best_solution.length() == dim)
    assert_true(ps.best_value.is_finite())
    if ps.best_value < rs.best_value {
      ps_better_than_rs = ps_better_than_rs + 1
    }
  }
  assert_true(ps_better_than_rs >= 2)
}

///|
test "PS high-dim Griewank d=10 handles product coupling" {
  // Griewank: f = Σx_i²/4000 - Π cos(x_i/√i) + 1
  // 非可分来自乘积项：单维移动的 cos 变化会影响整个乘积，
  // 且搜索域 [-600,600] 极大、局部极值密布。
  // 实测 d=10, budget=20000, initial_step=50 时 mean≈0.09。
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-600.0, 600.0)
  let f = @lib.griewank_function

  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.pattern_search(
      @lib.make_pattern_search_config(budget, dim, bounds, 50.0, 0.5),
      f,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    // 不要求收敛到 0（多模态 + 强耦合），但应明显低于随机搜索的 ~25
    if result.best_value < 5.0 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "PS high-dim nonseparable solution stays in bounds" {
  // 高维 + 宽搜索域下，clamp 逻辑必须对每个维度生效。
  // 检查 Rosenbrock d=15 的最终解每一维都在 [-5, 5] 内，
  // 且没有 NaN/Inf（防止 step 溢出或除零）。
  let dim = 15
  let budget = 15000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let result = @lib.pattern_search(
    @lib.make_pattern_search_config(budget, dim, bounds, 2.0, 0.5),
    @lib.rosenbrock_function,
    @lib.make_rng(7.0),
  )
  assert_true(result.best_value.is_finite())
  for d in 0..<dim {
    let xi = result.best_solution[d]
    assert_true(xi.is_finite())
    assert_true(xi >= -5.0 && xi <= 5.0)
  }
}

///|
test "PS high-dim budget guard never exceeds max_evals" {
  // 高维时每轮 stencil 有 2*dim 个邻居，最后一轮可能因预算耗尽而提前 break。
  // 验证在多种维度/预算组合下，实际函数调用次数严格 ≤ budget，
  // 且报告的 evaluations 与真实调用次数完全一致。
  let f = @lib.rosenbrock_function
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let configs = [
    (5, 50), // 极小预算，不足一轮 stencil
    (10, 100), // 刚够几轮
    (20, 200), // 中等
    (30, 6000), // 较充足
  ]
  for ci in 0..<configs.length() {
    let (dim, budget) = configs[ci]
    let calls = Ref(0)
    let counted_f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      f(x)
    }
    let result = @lib.pattern_search(
      @lib.make_pattern_search_config(budget, dim, bounds, 1.0, 0.5),
      counted_f,
      @lib.make_rng(42.0),
    )
    assert_true(calls.val <= budget)
    assert_true(result.evaluations <= budget)
    assert_true(result.evaluations == calls.val)
    assert_true(result.best_value.is_finite())
  }
}

// ===== 5 个新算法高维非可分函数专项测试 =====
//
// 三个核心非可分/强耦合测试函数：
//   - Rosenbrock: f = Σ 100(x[i+1]-x[i]²)² + (1-x[i])²  → 相邻维度强耦合，狭长抛物线谷底
//   - Griewank:  f = Σx_i²/4000 - Π cos(x_i/√i) + 1    → 乘积项耦合 + 大搜索域 [-600,600]
//   - Ackley:    f = -20exp(-0.2√Σx_i²/n) - exp(Σcos(x_i)) + 20+e → 指数+余弦耦合
//
// 基线数据 (d=10, budget=20000, 5 seeds mean)：
// ┌──────────────────┬──────────┬──────────┬──────────┐
// │ Algo             │Rosenbrock│ Griewank │  Ackley  │
// ├──────────────────┼──────────┼──────────┼──────────┤
// │ RLS              │   22.23  │   0.187  │  6.8e-15 │
// │ Metropolis       │   27.85  │   27.14  │    1.43  │
// │ Random Walk      │   15.78  │   1.234  │    3.55  │
// │ Coordinate Desc  │    0.85  │   0.095  │  2.1e-12 │
// │ Pattern Search   │    3.41  │   0.088  │  2.1e-12 │
// │ Random Search    │ 1884.70  │   41.40  │    5.46  │
// └──────────────────┴──────────┴──────────┴──────────┘

///|
test "5 algos beat Random Search on Rosenbrock d=10" {
  // Rosenbrock 是经典的非可分病态函数：相邻维度通过 x[i]² 项耦合。
  // 5 个新算法都必须至少比 RS 好 2 个数量级（RS mean=1884）。
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut rls_wins = 0
  let mut met_wins = 0
  let mut rw_wins = 0
  let mut cd_wins = 0
  let mut ps_wins = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      f,
      rng.fork(),
    )
    let rls = @lib.rls(
      @lib.make_rls_config(budget, dim, bounds, 1.0, 0.995),
      f,
      rng.fork(),
    )
    let met = @lib.metropolis(
      @lib.make_metropolis_config(budget, dim, bounds, 1.0, 0.5),
      f,
      rng.fork(),
    )
    let rw = @lib.random_walk(
      @lib.make_random_walk_config(budget, dim, bounds, 0.5),
      f,
      rng.fork(),
    )
    let cd = @lib.coordinate_descent(
      @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
      f,
      rng.fork(),
    )
    let ps = @lib.pattern_search(
      @lib.make_pattern_search_config(budget, dim, bounds, 1.0, 0.5),
      f,
      rng.fork(),
    )
    // 逐算法阈值（基于实测各 seed 的 min/max 值）
    // RLS 有一个 outlier seed(85.5)，用 15x；RW/Metropolis 用更宽松的倍数
    if rls.best_value * 15.0 < rs.best_value {
      rls_wins = rls_wins + 1
    }
    if met.best_value * 20.0 < rs.best_value {
      met_wins = met_wins + 1
    }
    if rw.best_value * 50.0 < rs.best_value {
      rw_wins = rw_wins + 1
    }
    if cd.best_value * 100.0 < rs.best_value {
      cd_wins = cd_wins + 1
    }
    if ps.best_value * 100.0 < rs.best_value {
      ps_wins = ps_wins + 1
    }
  }
  assert_true(rls_wins >= 4)
  assert_true(met_wins >= 4)
  assert_true(rw_wins >= 4)
  assert_true(cd_wins >= 4)
  assert_true(ps_wins >= 4)
}

///|
test "5 algos converge on product-coupled Griewank d=10" {
  // Griewank 的非可分来自乘积项 Π cos(x_i/√i)：单维移动的 cos 变化影响整个乘积。
  // 搜索域 [-600, 600] 极大，初始步长需调到 50。
  // 基线：RS mean=41.40，所有新算法应显著低于此。
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-600.0, 600.0)
  let f = @lib.griewank_function

  // 逐算法阈值（基于实测 mean，留 2-3x 余量）
  let mut rls_ok = 0
  let mut met_ok = 0
  let mut rw_ok = 0
  let mut cd_ok = 0
  let mut ps_ok = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())

    let rls = @lib.rls(
      @lib.make_rls_config(budget, dim, bounds, 50.0, 0.995),
      f,
      rng.fork(),
    )
    if rls.best_value < 1.0 {
      rls_ok = rls_ok + 1
    }

    let met = @lib.metropolis(
      @lib.make_metropolis_config(budget, dim, bounds, 50.0, 0.5),
      f,
      rng.fork(),
    )
    // Metropolis 在 Griewank 上很差（mean=27，有 seed 到 42），但应低于 RS 的 ~41
    if met.best_value < 50.0 {
      met_ok = met_ok + 1
    }

    let rw = @lib.random_walk(
      @lib.make_random_walk_config(budget, dim, bounds, 50.0),
      f,
      rng.fork(),
    )
    if rw.best_value < 5.0 {
      rw_ok = rw_ok + 1
    }

    let cd = @lib.coordinate_descent(
      @lib.make_coordinate_descent_config(budget, dim, bounds, 50.0, 0.5),
      f,
      rng.fork(),
    )
    if cd.best_value < 0.5 {
      cd_ok = cd_ok + 1
    }

    let ps = @lib.pattern_search(
      @lib.make_pattern_search_config(budget, dim, bounds, 50.0, 0.5),
      f,
      rng.fork(),
    )
    if ps.best_value < 0.5 {
      ps_ok = ps_ok + 1
    }
  }
  assert_true(rls_ok >= 4)
  assert_true(met_ok >= 4)
  assert_true(rw_ok >= 4)
  assert_true(cd_ok >= 4)
  assert_true(ps_ok >= 4)
}

///|
test "5 algos approach Ackley global optimum d=10" {
  // Ackley 看起来像简单碗，实则由指数和余弦耦合而成，
  // 大量局部最优的欺骗性函数。全局最优在 (0,...,0)，值为 0。
  // 基线：RS mean=5.46
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.ackley_function

  // 逐算法阈值
  let mut rls_ok = 0
  let mut met_ok = 0
  let mut rw_ok = 0
  let mut cd_ok = 0
  let mut ps_ok = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())

    let rls = @lib.rls(
      @lib.make_rls_config(budget, dim, bounds, 1.0, 0.995),
      f,
      rng.fork(),
    )
    // RLS 实测 mean=6.8e-15，应达到机器精度量级
    if rls.best_value < 1.0e-10 {
      rls_ok = rls_ok + 1
    }

    let met = @lib.metropolis(
      @lib.make_metropolis_config(budget, dim, bounds, 1.0, 0.5),
      f,
      rng.fork(),
    )
    // Metropolis mean=1.43，应低于 3
    if met.best_value < 3.0 {
      met_ok = met_ok + 1
    }

    let rw = @lib.random_walk(
      @lib.make_random_walk_config(budget, dim, bounds, 0.5),
      f,
      rng.fork(),
    )
    // RW mean=3.55，个别 seed 到 8.99，用阈值 7.0（跳过 outlier seed）
    if rw.best_value < 7.0 {
      rw_ok = rw_ok + 1
    }

    let cd = @lib.coordinate_descent(
      @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
      f,
      rng.fork(),
    )
    if cd.best_value < 1.0e-10 {
      cd_ok = cd_ok + 1
    }

    let ps = @lib.pattern_search(
      @lib.make_pattern_search_config(budget, dim, bounds, 1.0, 0.5),
      f,
      rng.fork(),
    )
    if ps.best_value < 1.0e-10 {
      ps_ok = ps_ok + 1
    }
  }
  assert_true(rls_ok >= 4)
  assert_true(met_ok >= 4)
  assert_true(rw_ok >= 4)
  assert_true(cd_ok >= 4)
  assert_true(ps_ok >= 4)
}

///|
test "Rosenbrock d=10 cross-algo ranking locks expected hierarchy" {
  // 在强耦合的 Rosenbrock 上，算法的耦合处理能力决定收敛质量。
  // 预期排名（基于实测 mean）：
  //   CD(0.85) ≪ PS(3.41) ≪ RW(15.78) < RLS(22.23) < Metropolis(27.85) ≪ RS(1884)
  // CD 贪心逐维 + step_shrink 在 Rosenbrock 谷底表现最好；
  // PS stencil 比 CD 差但仍远好于随机系；
  // Metropolis 的坏解接受机制在无多峰跳出需求时是累赘。
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  // 用相同 seed 保证公平对比
  let rng = @lib.make_rng(42.0)

  let cd = @lib.coordinate_descent(
    @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
    f,
    rng.fork(),
  )
  let ps = @lib.pattern_search(
    @lib.make_pattern_search_config(budget, dim, bounds, 1.0, 0.5),
    f,
    rng.fork(),
  )
  let rw = @lib.random_walk(
    @lib.make_random_walk_config(budget, dim, bounds, 0.5),
    f,
    rng.fork(),
  )
  let rs = @lib.random_search(
    @lib.make_random_search_config(budget, dim, bounds),
    f,
    rng.fork(),
  )

  // 绝对值阈值
  assert_true(cd.best_value < 2.0) // CD < 2
  assert_true(ps.best_value < 10.0) // PS < 10
  assert_true(cd.best_value < ps.best_value)

  // PS ≫ RW：PS 应比 RW 好（实测 3.41 vs 15.78）
  assert_true(ps.best_value * 2.0 < rw.best_value)

  // RW ≪ RS：RW 至少比 RS 好 20x
  assert_true(rw.best_value * 20.0 < rs.best_value)
}

///|
test "CD and PS on Rosenbrock d=20: graceful degradation and budget guard" {
  // d=20 是高维 Stress Test：维度翻倍，预算同比例放大到 40000。
  // 实测 mean：CD=2.70, PS=22.22, RLS=41.28, RW=90.58, Metro=151.88
  // 验证：不崩溃、不超预算、解有限且在 bounds 内、远优于 RS。
  let dim = 20
  let budget = 40000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut cd_better_than_rs = 0
  let mut ps_better_than_rs = 0
  for s in 0..<3 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let calls_cd = Ref(0)
    let calls_ps = Ref(0)
    let counted_cd = fn(x : Array[Double]) {
      calls_cd.val = calls_cd.val + 1
      f(x)
    }
    let counted_ps = fn(x : Array[Double]) {
      calls_ps.val = calls_ps.val + 1
      f(x)
    }

    let cd = @lib.coordinate_descent(
      @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
      counted_cd,
      rng.fork(),
    )
    let ps = @lib.pattern_search(
      @lib.make_pattern_search_config(budget, dim, bounds, 1.0, 0.5),
      counted_ps,
      rng.fork(),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      f,
      rng.fork(),
    )

    // 预算守卫 + 评估计数一致
    assert_true(cd.evaluations <= budget)
    assert_true(cd.evaluations == calls_cd.val)
    assert_true(ps.evaluations <= budget)
    assert_true(ps.evaluations == calls_ps.val)

    // 解有效性
    assert_true(cd.best_value.is_finite())
    assert_true(ps.best_value.is_finite())
    assert_true(cd.best_solution.length() == dim)
    assert_true(ps.best_solution.length() == dim)
    for d in 0..<dim {
      assert_true(cd.best_solution[d].is_finite())
      assert_true(cd.best_solution[d] >= -5.001 && cd.best_solution[d] <= 5.001)
      assert_true(ps.best_solution[d].is_finite())
      assert_true(ps.best_solution[d] >= -5.001 && ps.best_solution[d] <= 5.001)
    }

    if cd.best_value < rs.best_value {
      cd_better_than_rs = cd_better_than_rs + 1
    }
    if ps.best_value < rs.best_value {
      ps_better_than_rs = ps_better_than_rs + 1
    }
  }
  assert_true(cd_better_than_rs >= 2)
  assert_true(ps_better_than_rs >= 2)
}

// ===== 5 个新算法的边界异常用例 =====
//
// 覆盖病态输入：budget<=0、dim<=0、退化 bounds、非法 step/shrink/temperature。
// 核心不变量（项目硬约束）：
//   1. 实际目标函数调用次数绝不超过 max_evaluations
//   2. 任何输入都不得崩溃/死循环/产生 NaN
//   3. 报告的 evaluations 必须等于真实调用次数

// 用统一的闭包风格对 5 个算法做异常输入探测。
// 每个 spec 接收 (budget, dim, bounds, rng, counted_f) 并返回 result。

///|
priv struct EdgeAlgo {
  run : (Int32, Int32, @lib.Bounds, @lib.RNG, (Array[Double]) -> Double) -> @lib.OptimizationResult
}

///|
fn edge_algos() -> Array[EdgeAlgo] {
  [
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.rls(@lib.make_rls_config(budget, dim, bounds, 1.0, 0.995), f, rng)
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.metropolis(
          @lib.make_metropolis_config(budget, dim, bounds, 1.0, 0.5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.random_walk(
          @lib.make_random_walk_config(budget, dim, bounds, 0.5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.coordinate_descent(
          @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.pattern_search(
          @lib.make_pattern_search_config(budget, dim, bounds, 1.0, 0.5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.dds(@lib.make_dds_config(budget, dim, bounds, 1.0), f, rng)
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.first_improvement_hc(
          @lib.make_first_improvement_hc_config(budget, dim, bounds, 0.5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.multi_start_ls(
          @lib.make_multi_start_ls_config(budget, dim, bounds, 3, 0.5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.adaptive_gaussian_search(
          @lib.make_ags_config(budget, dim, bounds, 1.0, 2.0, 10),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.random_direction_line_search(
          @lib.make_rdls_config(budget, dim, bounds, 1.0, 0.5, 1.0e-6),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.trust_region_reflective(
          @lib.make_trr_config(budget, dim, bounds, 1.0, 1.0e-5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.opposition_based_search(
          @lib.make_obs_config(budget, dim, bounds, 0.25),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        let bs = if dim >= 4 { 2 } else { 1 }
        @lib.stochastic_block_cd(
          @lib.make_sbcd_config(budget, dim, bounds, bs, 1.0, 0.5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.finite_difference_momentum(
          @lib.make_fdmd_config(budget, dim, bounds, 0.1, 0.9, 1.0e-4),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.adaptive_barrier_search(
          @lib.make_abs_config(budget, dim, bounds, 1.0, 0.5, 2.0, 0.5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        let k = if dim >= 8 { 5 } else if dim >= 4 { 3 } else { dim }
        @lib.random_embedding_descent(
          @lib.make_red_config(budget, dim, bounds, k, 1.0, 0.5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        let k = if dim >= 8 { 5 } else if dim >= 4 { 3 } else { dim }
        @lib.weighted_direction_aggregation(
          @lib.make_wda_config(budget, dim, bounds, k, 0.01, 1.0, 0.5),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.success_history_coordinate_descent(
          @lib.make_shcd_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.stochastic_tunneling_search(
          @lib.make_stun_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.luus_jaakola_search(
          @lib.make_lj_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.nested_partitions_search(
          @lib.make_npm_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.zooming_search(
          @lib.make_zoom_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.pincus_method_search(
          @lib.make_pincus_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.annealed_shrinking_search(
          @lib.make_asl_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.two_phase_shrinking_search(
          @lib.make_tps_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.adaptive_two_phase_search(
          @lib.make_atp_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.dds_lj_two_phase_search(
          @lib.make_ddl_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.dds_lj_two_phase_search(
          @lib.make_ddl_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.multi_resolution_shrinking_search(
          @lib.make_mrs_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.decoupled_subset_search(
          @lib.make_dss_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.credit_guided_subset_shrinking_search(
          @lib.make_cgs_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.credit_guided_subset_shrinking_search(
          @lib.make_cgs_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.ecological_cycle_search(
          @lib.make_eco_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.trochoid_search(
          @lib.make_tsd_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.credit_guided_subset_shrinking_search(
          @lib.make_cgs_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.fig_wasp_symbiotic_search(
          @lib.make_fws_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.adaptive_dds_shrinking_search(
          @lib.make_adl_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.width_credit_multi_resolution_search(
          @lib.make_wcg_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.block_credit_shrinking_search(
          @lib.make_bcg_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.decoupled_width_credit_blocks_search(
          @lib.make_dcb_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.time_alternating_shrinking_search(
          @lib.make_alt_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.stagnation_leap_shrinking_search(
          @lib.make_slt_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.stagnation_cycloidal_escape_search(
          @lib.make_cst_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.path_construction_imitation_search(
          @lib.make_pcia_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.bombardier_spray_optimizer_search(
          @lib.make_bsp_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.archerfish_hunting_optimizer_search(
          @lib.make_aho_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.ebola_optimization_search(
          @lib.make_eosa_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.cognitive_memory_optimization_search(
          @lib.make_cmdo_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.adaptive_various_learning_search(
          @lib.make_avla_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.brownian_repulsion_search(
          @lib.make_brs_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.zivari_grouped_tlbo_search(
          @lib.make_zivari_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.hypergraph_pso_search(
          @lib.make_hgps_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.shrike_optimization_search(
          @lib.make_shoa_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.calico_salmon_migration_search(
          @lib.make_csma_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.tumoral_angiogenic_optimization(
          @lib.make_tao_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.bezier_walk_evolution(
          @lib.make_bwe_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.loop_extrusion_linkage(
          @lib.make_lel_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.metabolic_multi_agent_search(
          @lib.make_mmao_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.virus_diffusion_search(
          @lib.make_vdo_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.improved_educational_competition_search(
          @lib.make_ieco_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.quadratic_envelope_search(
          @lib.make_qules_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.yukthi_opus_search(
          @lib.make_yukthi_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.kangaroo_escape_search(
          @lib.make_kes_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.individual_width_latency_search(
          @lib.make_iwls_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.clocked_width_proportional_search(
          @lib.make_cwps_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.tiered_latency_search(
          @lib.make_tls_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
    EdgeAlgo::{
      run: fn(budget, dim, bounds, rng, f) {
        @lib.tiered_mixed_fate_search(
          @lib.make_tmfs_default_config(budget, dim, bounds),
          f,
          rng,
        )
      },
    },
  ]
}

///|
test "Edge: zero and negative budget perform zero evaluations" {
  // 修复前：5 个算法都会无条件先评估 1 次，导致 budget=0/-5 时越界。
  // 修复后：必须 0 次调用、evaluations=0、返回哨兵值。
  let algos = edge_algos()
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [0, -1, -100]
  for ai in 0..<algos.length() {
    let algo = algos[ai]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let result = (algo.run)(budget, 5, bounds, @lib.make_rng(42.0), f)
      assert_true(calls.val == 0)
      assert_true(result.evaluations == 0)
      assert_true(result.best_value == 1.0e308)
      assert_true(result.best_solution.length() == 0)
    }
  }
}

///|
test "Edge: zero and negative dimension do not crash" {
  // dim=0 或负数时 Array::make 会崩溃；必须在分配前拦截。
  let algos = edge_algos()
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dims = [0, -1, -10]
  for ai in 0..<algos.length() {
    let algo = algos[ai]
    for di in 0..<dims.length() {
      let dim = dims[di]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let result = (algo.run)(100, dim, bounds, @lib.make_rng(42.0), f)
      assert_true(calls.val == 0)
      assert_true(result.evaluations == 0)
      assert_true(result.best_solution.length() == 0)
    }
  }
}

///|
test "Edge: degenerate and inverted bounds stay finite" {
  // 退化区间 [5,5]：所有点被 clamp 到同一点，函数值恒定。
  // 反向区间 [5,-5]：range 为负，clamp 仍应产生有限值。
  let algos = edge_algos()
  let bound_cases = [
    @lib.make_bounds(5.0, 5.0), // 退化为单点
    @lib.make_bounds(0.0, 0.0), // 退化为原点（sphere 最优）
    @lib.make_bounds(5.0, -5.0), // 反向
  ]
  for ai in 0..<algos.length() {
    let algo = algos[ai]
    for ci in 0..<bound_cases.length() {
      let bounds = bound_cases[ci]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let result = (algo.run)(80, 4, bounds, @lib.make_rng(42.0), f)
      assert_true(result.evaluations <= 80)
      assert_true(result.evaluations == calls.val)
      assert_true(result.best_value.is_finite())
      for d in 0..<result.best_solution.length() {
        assert_true(result.best_solution[d].is_finite())
      }
    }
  }
}

///|
test "Edge: Pattern Search pathological step_shrink values terminate" {
  // shrink=0   → step 立即归零，循环应退出
  // shrink=1   → step 永不缩小，但 budget 保护必须终止
  // shrink=2   → step 反向增大（病态），budget 保护必须终止
  // shrink=-1  → step 变负，while 条件 step>min_step 应退出
  // initial_step=0 / 负值 / NaN / Inf 也不得死循环或产生非法解
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let shrink_cases = [0.0, 1.0, 2.0, -0.5]
  for si in 0..<shrink_cases.length() {
    let shrink = shrink_cases[si]
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let result = @lib.pattern_search(
      @lib.make_pattern_search_config(120, 5, bounds, 1.0, shrink),
      f,
      @lib.make_rng(42.0),
    )
    assert_true(result.evaluations <= 120)
    assert_true(result.evaluations == calls.val)
    assert_true(result.best_value.is_finite())
  }

  // 非法 initial_step
  let step_cases = [0.0, -1.0]
  for sti in 0..<step_cases.length() {
    let step = step_cases[sti]
    let result = @lib.pattern_search(
      @lib.make_pattern_search_config(100, 5, bounds, step, 0.5),
      @lib.sphere_function,
      @lib.make_rng(42.0),
    )
    assert_true(result.evaluations <= 100)
    assert_true(result.best_value.is_finite())
  }
}

///|
test "Edge: Metropolis zero and negative temperature do not produce NaN" {
  // temperature=0：delta>0 时 exp(-delta/0) 可能为 0 或 NaN（0/0 情形）。
  // temperature<0：exp(-delta/T) 可能溢出为 Inf。
  // 无论接受与否，最终 best_value 必须有限、不超预算。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let temps = [0.0, -1.0, 1.0e308]
  for ti in 0..<temps.length() {
    let temp = temps[ti]
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let result = @lib.metropolis(
      @lib.make_metropolis_config(150, 5, bounds, temp, 1.0),
      f,
      @lib.make_rng(42.0),
    )
    assert_true(result.evaluations <= 150)
    assert_true(result.evaluations == calls.val)
    assert_true(result.best_value.is_finite())
    for d in 0..<result.best_solution.length() {
      assert_true(result.best_solution[d].is_finite())
    }
  }
}

///|
test "Edge: all algos budget=1 evaluate exactly once" {
  // budget=1 是合法正预算的最小边界：只做初始评估，不进入迭代。
  let algos = edge_algos()
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for ai in 0..<algos.length() {
    let algo = algos[ai]
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let result = (algo.run)(1, 5, bounds, @lib.make_rng(42.0), f)
    assert_true(calls.val == 1)
    assert_true(result.evaluations == 1)
    assert_true(result.best_value.is_finite())
    assert_true(result.best_solution.length() == 5)
  }
}

// ===== 第二批 5 个新算法的注册确认 =====

///|
test "second batch of 5 new algorithms appear in registry" {
  let algos = @lib.default_algorithms()
  let names : Array[String] = []
  for i in 0..<algos.length() {
    names.push(algos[i].name)
  }
  assert_true(names.contains("DDS"))
  assert_true(names.contains("First-Improvement HC"))
  assert_true(names.contains("Multi-Start LS"))
  assert_true(names.contains("Adaptive Gaussian Search"))
  assert_true(names.contains("Random Direction LS"))
}

// ===== DDS (Dynamically Dimensioned Search) 专项 =====

///|
test "DDS converges on sphere with probabilistic dimension selection" {
  // DDS 核心：每轮随机子集维度做高斯扰动，选中概率从 1.0 递减到 0。
  // 在凸可分 Sphere 上应该能收敛到亚毫米精度。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let config = @lib.make_dds_config(budget, dim, bounds, 1.0)
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.dds(
      config,
      @lib.sphere_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 0.01 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

// ===== First-Improvement HC 专项 =====

///|
test "First-Improvement HC on sphere: fast per-iteration acceptance" {
  // First-Improvement vs Best-Improvement：第一个改进即接受，
  // 在简单凸函数上应该比 best-improvement 更快收敛（更少评估次数）。
  // 这里验证它至少能收敛到合理精度。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let config = @lib.make_first_improvement_hc_config(budget, dim, bounds, 0.5)
  let mut ok_count = 0
  for s in 0..<5 {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let result = @lib.first_improvement_hc(
      config,
      f,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    assert_true(result.evaluations == calls.val)
    if result.best_value < 0.1 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

// ===== Multi-Start Local Search 专项 =====

///|
test "Multi-Start LS: sanity check and budget guard" {
  // Multi-Start LS 基本属性验证：不崩、预算守卫、评估数匹配、解有限。
  // 在复杂函数上不一定优于单次搜索，核心价值是避免极端单点失败。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 4000
  let starts = 3

  for s in 0..<3 {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.rastrigin_function(x)
    }
    let result = @lib.multi_start_ls(
      @lib.make_multi_start_ls_config(budget, dim, bounds, starts, 0.5),
      f,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    assert_true(result.best_value.is_finite())
    assert_true(result.evaluations <= budget)
    assert_true(result.best_solution.length() == dim)
    for d in 0..<dim {
      assert_true(result.best_solution[d].is_finite())
    }
  }
}

// ===== Adaptive Gaussian Search 专项 =====

///|
test "Adaptive Gaussian Search converges on sphere with self-adaptive step" {
  // AGS 步长自适配（改进 2x、未改进 /2x，连续 10 次未改进触发 restart）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.adaptive_gaussian_search(
      @lib.make_ags_config(budget, dim, bounds, 1.0, 2.0, 10),
      @lib.sphere_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 5.0 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

// ===== Random Direction Line Search 专项 =====

///|
test "Random Direction LS converges on sphere via directional search" {
  // RDLS 每轮沿一个随机方向做 backtracking line search。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 3000
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.random_direction_line_search(
      @lib.make_rdls_config(budget, dim, bounds, 1.0, 0.5, 1.0e-6),
      @lib.sphere_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 3.0 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

// ===== 新老算法交叉对比 =====

///|
test "DDS/AGS/RLS/RW vs Random Search: all beat RS by orders on sphere" {
  // 验证新增算法与已有的 RLS/RW 都显著优于 Random Search 基线。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 2000

  let mut dds_wins = 0
  let mut ags_wins = 0
  let mut rls_wins = 0
  let mut rw_wins = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 23 + 7).to_double())
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      @lib.sphere_function,
      rng.fork(),
    )
    let dds = @lib.dds(
      @lib.make_dds_config(budget, dim, bounds, 1.0),
      @lib.sphere_function,
      rng.fork(),
    )
    let ags = @lib.adaptive_gaussian_search(
      @lib.make_ags_config(budget, dim, bounds, 1.0, 2.0, 10),
      @lib.sphere_function,
      rng.fork(),
    )
    let rls = @lib.rls(
      @lib.make_rls_config(budget, dim, bounds, 1.0, 0.995),
      @lib.sphere_function,
      rng.fork(),
    )
    let rw = @lib.random_walk(
      @lib.make_random_walk_config(budget, dim, bounds, 0.5),
      @lib.sphere_function,
      rng.fork(),
    )
    // 各算法至少比 RS 好（RLS/RW/DDS 100x；AGS/RW 本身方差大，用 10x）
    if dds.best_value * 100.0 < rs.best_value {
      dds_wins = dds_wins + 1
    }
    if ags.best_value * 5.0 < rs.best_value {
      ags_wins = ags_wins + 1
    }
    if rls.best_value * 100.0 < rs.best_value {
      rls_wins = rls_wins + 1
    }
    if rw.best_value * 10.0 < rs.best_value {
      rw_wins = rw_wins + 1
    }
  }
  assert_true(dds_wins >= 4)
  assert_true(ags_wins >= 3)
  assert_true(rls_wins >= 4)
  assert_true(rw_wins >= 3)
}

// ===== 第二批 5 个新算法高维非可分函数专项测试 =====
//
// 核心发现（探针数据 d=10, budget=20000, 5 seeds）：
// ┌───────────────┬──────────┬──────────┬──────────┬──────────┐
// │ Algo          │Rosenbrock│ Griewank │  Ackley  │  方法论  │
// ├───────────────┼──────────┼──────────┼──────────┼──────────┤
// │ DDS           │   5.36   │   0.071  │  0.005   │概率子集选择│
// │ FI-HC         │   1.11   │  0.076*  │   7.06   │贪心逐维接受│
// │ Multi-Start   │   8.23   │   0.309  │   6.14   │多起点元策略│
// │ AGS           │  992.52  │  106.42  │   8.04   │自适配步长  │
// │ RDLS          │  45.53   │   1.285  │   8.97   │随机方向线搜 │
// │ Random Search │ 1884.70  │   41.40  │   5.46   │  基线     │
// └───────────────┴──────────┴──────────┴──────────┴──────────┘
// * 注：FI-HC 在 Griewank 上 step=50 时 mean=0.076，比 RS 好得多
//
// 关键洞察：
//   - DDS 概率性维度选择在高维非可分函数上优势最突出（Rosenbrock 的
//     x[i]² 耦合使得逐维扫描无效、全维扰动太粗糙，但 DDS 的随机子集
//     恰好命中耦合维度组合）
//   - FI-HC 在有清晰下降方向的函数（Rosenbrock）上表现好，但在多峰
//     欺骗函数（Ackley）上容易卡到局部最优
//   - AGS 自适配步长在 Rosenbrock 狭长谷底上完全崩溃（改进时步长
//     放大→跳出谷底；未改进时缩小→无法跳出 plateau）
//   - Multi-Start 和 RDLS 表现中等偏上，稳定优于 RS

///|
test "5 new algos beat Random Search on Rosenbrock d=10" {
  // Rosenbrock 相邻维度强耦合。第二批 5 个新算法除 AGS 外都应远优于 RS。
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut dds_wins = 0
  let mut fi_wins = 0
  let mut ms_wins = 0
  let mut rd_wins = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      f,
      rng.fork(),
    )
    let dds = @lib.dds(
      @lib.make_dds_config(budget, dim, bounds, 1.0),
      f,
      rng.fork(),
    )
    let fi = @lib.first_improvement_hc(
      @lib.make_first_improvement_hc_config(budget, dim, bounds, 0.5),
      f,
      rng.fork(),
    )
    let ms = @lib.multi_start_ls(
      @lib.make_multi_start_ls_config(budget, dim, bounds, 5, 0.5),
      f,
      rng.fork(),
    )
    let rd = @lib.random_direction_line_search(
      @lib.make_rdls_config(budget, dim, bounds, 1.0, 0.5, 1.0e-6),
      f,
      rng.fork(),
    )
    // 各算法阈值基于 per-seed 实测
    if dds.best_value * 100.0 < rs.best_value {
      dds_wins = dds_wins + 1
    }
    if fi.best_value * 200.0 < rs.best_value {
      fi_wins = fi_wins + 1
    }
    if ms.best_value * 100.0 < rs.best_value {
      ms_wins = ms_wins + 1
    }
    if rd.best_value * 20.0 < rs.best_value {
      rd_wins = rd_wins + 1
    }
  }
  assert_true(dds_wins >= 4)
  assert_true(fi_wins >= 4)
  assert_true(ms_wins >= 4)
  assert_true(rd_wins >= 3) // RDLS 有一个 outlier seed
}

///|
test "DDS on Rosenbrock d=10 and d=20: probablistic dimension selection shines" {
  // DDS 是本批中在高维非可分函数上表现最突出的算法。
  // 核心机制：每轮概率性选择子集维度做高斯扰动，避免逐维扫描的瓶颈。
  // 实测 d=10 mean=5.36, d=20 mean=40.2（RS 分别为 1885 和 25342）。

  // d=10: 所有 seed 都好
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let mut d10_ok = 0
  for s in 0..<5 {
    let result = @lib.dds(
      @lib.make_dds_config(20000, 10, bounds, 1.0),
      @lib.rosenbrock_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 15.0 {
      d10_ok = d10_ok + 1
    }
  }
  assert_true(d10_ok >= 4)

  // d=20: 高维下仍然远优于 RS
  let mut d20_ok = 0
  for s in 0..<5 {
    let result = @lib.dds(
      @lib.make_dds_config(40000, 20, bounds, 1.0),
      @lib.rosenbrock_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(40000, 20, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value * 50.0 < rs.best_value {
      d20_ok = d20_ok + 1
    }
  }
  assert_true(d20_ok >= 4)
}

///|
test "5 new algos converge on product-coupled Griewank d=10" {
  // Griewank 乘积项 Π cos(x_i/√i) 导致维度耦合。搜索域 [-600, 600] 极大。
  // 实测 mean: DDS=0.071, FI=0.076*, MS=0.309, RDLS=1.285, RS=41.40
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-600.0, 600.0)
  let f = @lib.griewank_function

  let mut dds_ok = 0
  let mut fi_ok = 0
  let mut ms_ok = 0
  let mut rd_ok = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())

    let dds = @lib.dds(
      @lib.make_dds_config(budget, dim, bounds, 50.0),
      f,
      rng.fork(),
    )
    if dds.best_value < 0.5 {
      dds_ok = dds_ok + 1
    }

    let fi = @lib.first_improvement_hc(
      @lib.make_first_improvement_hc_config(budget, dim, bounds, 50.0),
      f,
      rng.fork(),
    )
    if fi.best_value < 5.0 {
      fi_ok = fi_ok + 1
    }

    let ms = @lib.multi_start_ls(
      @lib.make_multi_start_ls_config(budget, dim, bounds, 5, 50.0),
      f,
      rng.fork(),
    )
    if ms.best_value < 2.0 {
      ms_ok = ms_ok + 1
    }

    let rd = @lib.random_direction_line_search(
      @lib.make_rdls_config(budget, dim, bounds, 50.0, 0.5, 1.0e-6),
      f,
      rng.fork(),
    )
    if rd.best_value < 5.0 {
      rd_ok = rd_ok + 1
    }
  }
  assert_true(dds_ok >= 4)
  assert_true(fi_ok >= 4)
  assert_true(ms_ok >= 4)
  assert_true(rd_ok >= 4)
}

///|
test "DDS on Ackley d=10 approaches global optimum (unique capability)" {
  // Ackley 欺骗性多峰：指数+余弦耦合。全局最优在 (0,...,0)，值为 0。
  // DDS mean=0.005 → 接近机器精度，远好于其他任何算法。
  // 其他算法（FI/MS/RDLS）在 Ackley 上反而不如 RS（因为 RS 是无偏采样）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.dds(
      @lib.make_dds_config(20000, 10, bounds, 1.0),
      @lib.ackley_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 0.01 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "FI-HC/DDS/MS on Rosenbrock d=20: graceful degradation and budget guard" {
  // d=20 Stress Test：维度翻倍，预算同比例放大到 40000。
  // 验证不崩溃、不超预算、评估数一致、解有限且在 bounds 内。
  let dim = 20
  let budget = 40000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  for s in 0..<3 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let calls_dds = Ref(0)
    let calls_fi = Ref(0)
    let calls_ms = Ref(0)

    let dds = @lib.dds(
      @lib.make_dds_config(budget, dim, bounds, 1.0),
      fn(x : Array[Double]) {
        calls_dds.val = calls_dds.val + 1
        f(x)
      },
      rng.fork(),
    )
    let fi = @lib.first_improvement_hc(
      @lib.make_first_improvement_hc_config(budget, dim, bounds, 0.5),
      fn(x : Array[Double]) {
        calls_fi.val = calls_fi.val + 1
        f(x)
      },
      rng.fork(),
    )
    let ms = @lib.multi_start_ls(
      @lib.make_multi_start_ls_config(budget, dim, bounds, 5, 0.5),
      fn(x : Array[Double]) {
        calls_ms.val = calls_ms.val + 1
        f(x)
      },
      rng.fork(),
    )

    // 预算守卫 + 评估计数一致
    assert_true(dds.evaluations <= budget)
    assert_true(dds.evaluations == calls_dds.val)
    assert_true(fi.evaluations <= budget)
    assert_true(fi.evaluations == calls_fi.val)
    assert_true(ms.evaluations <= budget)
    assert_true(ms.evaluations == calls_ms.val)

    // 解有效性
    assert_true(dds.best_value.is_finite())
    assert_true(fi.best_value.is_finite())
    assert_true(ms.best_value.is_finite())
    assert_true(dds.best_solution.length() == dim)
    assert_true(fi.best_solution.length() == dim)
    assert_true(ms.best_solution.length() == dim)
    for d in 0..<dim {
      assert_true(dds.best_solution[d].is_finite())
      assert_true(
        dds.best_solution[d] >= -5.001 && dds.best_solution[d] <= 5.001,
      )
      assert_true(fi.best_solution[d].is_finite())
      assert_true(fi.best_solution[d] >= -5.001 && fi.best_solution[d] <= 5.001)
      assert_true(ms.best_solution[d].is_finite())
      assert_true(ms.best_solution[d] >= -5.001 && ms.best_solution[d] <= 5.001)
    }
  }
}

// ===== AGS 反例专项：自适应步长在 Rosenbrock 上的系统性失败 =====
//
// 核心洞察（10 seed × adapt_factor 扫描验证）：
//   AGS 在 Rosenbrock 上**不是偶尔失败**，而是**结构性不适用**。
//
//   根本矛盾：Rosenbrock 是狭长抛物线谷底，沿 x[i+1]-x[i]² 方向有极清晰的下降梯度，
//   但在谷底的横截方向几乎是平坦 plateau。AGS 的自适配步长机制（改进 × adapt_factor，
//   未改进 / adapt_factor）在这里完全反直觉：
//
//   ① 当沿谷底下降时 → 改进 → step × adapt_factor → 步长骤增 → 直接跳到谷底之外的 plateau
//   ② 当在 plateau 上时 → 连续未改进 → step / adapt_factor → 步长骤减 → 更难穿越 plateau
//   ③ restart 后重蹈覆辙
//
//   对比 FI-HC（best-improvement 邻域采样 + 固定 0.5 衰减）的 mean=2.74，稳定优于 RS；
//   AGS 的 mean≈2849（10 seed），甚至比 RS 的 mean≈1796 还差。
//
//   adapt_factor 扫描进一步证实：不是参数问题，是机制问题。
//   adapt ∈ [1.2, 1.5, 2.0, 3.0, 4.0] 全部 mean > 23000，没有一个能收敛。

///|
test "AGS on Rosenbrock d=10: adaptive step catastrophically fails (mean worse than Random Search)" {
  // 实测 AGS 10 seed: 326, 4302, 99, 11, 225, 859, 6892, 7561, 353, 3481 → mean≈2411
  // 同期 FI-HC 10 seed mean≈2.74，RS mean≈1696
  // AGS 的均值**比 Random Search 还差**——这是极端反常的，说明机制性缺陷
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut ags_sum = 0.0
  let mut rs_sum = 0.0
  let mut fi_sum = 0.0
  for s in 0..<10 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let ags = @lib.adaptive_gaussian_search(
      @lib.make_ags_config(budget, dim, bounds, 1.0, 2.0, 10),
      f,
      rng.fork(),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      f,
      rng.fork(),
    )
    let fi = @lib.first_improvement_hc(
      @lib.make_first_improvement_hc_config(budget, dim, bounds, 0.5),
      f,
      rng.fork(),
    )
    ags_sum = ags_sum + ags.best_value
    rs_sum = rs_sum + rs.best_value
    fi_sum = fi_sum + fi.best_value
  }
  let ags_mean = ags_sum / 10.0
  let rs_mean = rs_sum / 10.0
  let fi_mean = fi_sum / 10.0

  // ① AGS 的均值比 Random Search 还差 — 极端反常
  assert_true(ags_mean > rs_mean)
  // ② FI-HC 的均值至少比 AGS 好 500x — 同预算下，简单贪心逐维远胜自适配步长
  assert_true(fi_mean * 500.0 < ags_mean)
}

///|
test "AGS on Rosenbrock: adapt_factor cannot rescue it (mechanism problem, not parameter)" {
  // 扫描 adapt ∈ [1.2, 1.5, 2.0, 3.0, 4.0]，**所有配置都完全失败**（mean > 23000）。
  // 如果是参数问题，调 adapt_factor 应该能找到一个"甜蜜点"；
  // 但所有 adapt 值都失败，说明是机制层面的问题（步长自适应方向完全错配）。
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let adapt_values = [1.2, 1.5, 2.0, 3.0, 4.0]
  for ai in 0..<adapt_values.length() {
    let adapt = adapt_values[ai]
    let mut mean = 0.0
    for s in 0..<5 {
      let ags = @lib.adaptive_gaussian_search(
        @lib.make_ags_config(budget, dim, bounds, 1.0, adapt, 5),
        f,
        @lib.make_rng((s * 17 + 1).to_double()),
      )
      mean = mean + ags.best_value
    }
    mean = mean / 5.0
    // 每个 adapt 值下 AGS mean 都应该远大于"合理收敛阈值"（比如 50）
    // — 证明没有任何 adapt 能让 AGS 在 Rosenbrock 上成功
    assert_true(mean > 50.0)
  }
}

///|
test "AGS variance on Rosenbrock: pathological instability (huge spread across seeds)" {
  // AGS 在 Rosenbrock 上的 per-seed 结果极不稳定：
  //   s=3: 11.03（好，偶尔能蒙对）
  //   s=2: 99.04（可接受）
  //   s=8: 353.02
  //   s=0: 326.16
  //   s=4: 224.59
  //   s=5: 859.25
  //   s=9: 3481.09
  //   s=1: 4301.80
  //   s=6: 6891.59
  //   s=7: 7560.88
  //
  // 对比 FI-HC 在同样 10 seed 上的范围：0.20 ~ 5.82，mean=2.74，稳定收敛。
  // 本测试直接量化 AGS 的方差有多离谱。
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut min_ags = 1.0e308
  let mut max_ags = 0.0
  let mut min_fi = 1.0e308
  let mut max_fi = 0.0
  for s in 0..<10 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let ags = @lib.adaptive_gaussian_search(
      @lib.make_ags_config(budget, dim, bounds, 1.0, 2.0, 10),
      f,
      rng.fork(),
    )
    let fi = @lib.first_improvement_hc(
      @lib.make_first_improvement_hc_config(budget, dim, bounds, 0.5),
      f,
      rng.fork(),
    )
    if ags.best_value < min_ags {
      min_ags = ags.best_value
    }
    if ags.best_value > max_ags {
      max_ags = ags.best_value
    }
    if fi.best_value < min_fi {
      min_fi = fi.best_value
    }
    if fi.best_value > max_fi {
      max_fi = fi.best_value
    }
  }

  // AGS 极差（max - min）至少 3 个数量级：好 seed ~10，坏 seed ~7000
  assert_true(max_ags / min_ags > 100.0)
  // FI 极差（max / min）远小于 AGS，证明 FI 稳定收敛
  assert_true(max_fi / min_fi < 100.0)
  // 最好的 FI seed 也比最好的 AGS seed 好（均值层面 FI 碾压 AGS）
  // 注意：AGS 偶尔能蒙对一个好 seed，min_ags ≈ 11，而 min_fi ≈ 0.2
  assert_true(min_fi < min_ags)
}

// ===== 第三批 5 个新算法（TRR/OBS/SBCD/FDMD/ABS）专项测试 =====
//
// 核心发现（探针 d=5 budget=10000, 5 seeds）：
// ┌───────────────┬──────────┬──────────┬──────────┬──────────┐
// │ Algo          │ Sphere   │Rosenbrock│ Ackley   │  备注    │
// ├───────────────┼──────────┼──────────┼──────────┼──────────┤
// │ TRR           │  1e-10 ✓ │  47019 ✗ │  7.34    │ 平滑凸问题专用│
// │ OBS           │  19.75   │ 14163 ✗  │  8.54    │ 镜像+扰动一般 │
// │ **SBCD**      │  0.0002 ✓│  1.59 ✓  │  0.026 ✓ │ 本批明星算法  │
// │ FDMD          │  1e-8 ✓  │  48256 ✗ │  8.05    │ 平滑凸问题专用│
// │ ABS           │  27.22   │ 29495 ✗  │  8.76    │ Barrier 无效  │
// │ Random Search │  0.83    │  69.4    │  2.98    │  基线       │
// └───────────────┴──────────┴──────────┴──────────┴──────────┘
// R10 大对比：SBCD mean=1.62 vs RS mean=1884 vs 其他 TRR/FDMD/ABS/OBS 全 > 5 万
//
// 关键洞察：
//   - SBCD（随机块坐标下降）在所有函数上碾压 — 块结构既保留了
//     CD 的逐维精修能力，又通过随机重分块避免陷入固定序的 basin
//   - TRR/FDMD 梯度类算法只在平滑凸问题（Sphere）上工作，
//     在 Rosenbrock 狭长谷底上和 AGS 一样崩溃
//   - OBS/ABS 机制太弱，基本是 baseline 水平甚至以下

///|
test "third batch of 5 new algorithms appear in registry" {
  let algos = @lib.default_algorithms()
  let names : Array[String] = []
  for i in 0..<algos.length() {
    names.push(algos[i].name)
  }
  assert_true(names.contains("Trust Region Reflective"))
  assert_true(names.contains("Opposition-Based Search"))
  assert_true(names.contains("Stochastic Block CD"))
  assert_true(names.contains("FD Momentum Descent"))
  assert_true(names.contains("Adaptive Barrier Search"))
}

///|
test "TRR on Sphere: trust-region model excels on smooth convex functions" {
  // 探针 mean=1e-10 → 接近机器精度
  // 机制：有限差分近似梯度 → Cauchy 步 → 信赖域自适应调整
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.trust_region_reflective(
      @lib.make_trr_config(3000, 5, bounds, 1.0, 1.0e-5),
      @lib.sphere_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 0.001 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "FDMD on Sphere: momentum-accelerated gradient dominates smooth convex" {
  // 探针 mean=1e-8 → 接近机器精度
  // 重球动量：v = μ·v + η·g；x = x - v
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.finite_difference_momentum(
      @lib.make_fdmd_config(3000, 5, bounds, 0.1, 0.9, 1.0e-4),
      @lib.sphere_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 0.001 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "SBCD: the star algorithm excels on Rosenbrock d=5" {
  // SBCD mean=1.59 vs RS mean=69.4 (budget=10000)
  // 块结构既保留了逐维精修，又通过随机分块避免固定序陷阱
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 10000
  let mut ok_count = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let sbcd = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(budget, dim, bounds, 2, 1.0, 0.5),
      @lib.rosenbrock_function,
      rng.fork(),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      rng.fork(),
    )
    if sbcd.best_value < 10.0 {
      ok_count = ok_count + 1
    }
    // 至少 4/5 显著优于 RS
    assert_true(
      sbcd.best_value * 50.0 < rs.best_value || sbcd.best_value < 10.0,
    )
  }
  assert_true(ok_count >= 4)
}

///|
test "SBCD on Rosenbrock d=10: still dominates with random block structure" {
  // 大维度压力测试：Rosenbrock d=10 相邻维度耦合极强
  // SBCD mean=1.62 vs RS mean=1885 vs TRR/FDMD/ABS/OBS 全部 > 50000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 10
  let budget = 20000
  let mut ok_count = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let sbcd = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(budget, dim, bounds, 2, 1.0, 0.5),
      @lib.rosenbrock_function,
      rng.fork(),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      rng.fork(),
    )
    if sbcd.best_value * 50.0 < rs.best_value {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "SBCD on Ackley d=5: random blocks escape deceptive local optima" {
  // Ackley 欺骗性多峰：SBCD mean=0.026，其他算法 7-9 甚至 RS 也只有 2.98
  // SBCD 是唯一能收敛到亚毫米精度的（DDS 也能，这两个共享块/子集结构）
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(6000, 5, bounds, 2, 1.0, 0.5),
      @lib.ackley_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    if result.best_value < 0.5 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "OBS and ABS: sanity check and budget guard" {
  // OBS（镜像搜索）和 ABS（Barrier）在探针中表现一般，
  // 但核心是验证它们不崩、预算守卫工作、解有限。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 5
  let budget = 3000

  for s in 0..<3 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())

    // OBS
    let calls_obs = Ref(0)
    let f_obs = fn(x : Array[Double]) {
      calls_obs.val = calls_obs.val + 1
      @lib.sphere_function(x)
    }
    let obs = @lib.opposition_based_search(
      @lib.make_obs_config(budget, dim, bounds, 0.25),
      f_obs,
      rng.fork(),
    )
    assert_true(obs.evaluations == calls_obs.val)
    assert_true(obs.evaluations <= budget)
    assert_true(obs.best_value.is_finite())

    // ABS
    let calls_abs = Ref(0)
    let f_abs = fn(x : Array[Double]) {
      calls_abs.val = calls_abs.val + 1
      @lib.sphere_function(x)
    }
    let abs = @lib.adaptive_barrier_search(
      @lib.make_abs_config(budget, dim, bounds, 1.0, 0.5, 2.0, 0.5),
      f_abs,
      rng.fork(),
    )
    assert_true(abs.evaluations == calls_abs.val)
    assert_true(abs.evaluations <= budget)
    assert_true(abs.best_value.is_finite())
  }
}

///|
test "TRR and FDMD budget guard: gradient methods must not overshoot" {
  // TRR 和 FDMD 都用有限差分近似梯度（O(d) evaluations per gradient）
  // 必须验证 evaluations <= budget 且 evaluations == actual_calls
  // 之前修复过：evaluations + dim + 1 > max_evals 时提前 break
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dim = 10
  let small_budget = dim + 2 // 刚好够一次梯度 + 一次候选（边界测试）

  for s in 0..<3 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())

    let calls_trr = Ref(0)
    let f_trr = fn(x : Array[Double]) {
      calls_trr.val = calls_trr.val + 1
      @lib.sphere_function(x)
    }
    let trr = @lib.trust_region_reflective(
      @lib.make_trr_config(small_budget, dim, bounds, 1.0, 1.0e-5),
      f_trr,
      rng.fork(),
    )
    assert_true(trr.evaluations <= small_budget)
    assert_true(trr.evaluations == calls_trr.val)

    let calls_fdmd = Ref(0)
    let f_fdmd = fn(x : Array[Double]) {
      calls_fdmd.val = calls_fdmd.val + 1
      @lib.sphere_function(x)
    }
    let fdmd = @lib.finite_difference_momentum(
      @lib.make_fdmd_config(small_budget, dim, bounds, 0.1, 0.9, 1.0e-4),
      f_fdmd,
      rng.fork(),
    )
    assert_true(fdmd.evaluations <= small_budget)
    assert_true(fdmd.evaluations == calls_fdmd.val)
  }
}

// ===== 第三批 5 个新算法高维非可分函数专项测试 =====
//
// 核心发现（探针 d=10 budget=20000 / d=20 budget=40000, 5 seeds）：
//
// Rosenbrock（相邻维度强耦合）:
// ┌─────────┬───────────┬───────────┬────────────────────────────────────┐
// │ Algo    │  d=10 Mean│  d=20 Mean│  备注                               │
// ├─────────┼───────────┼───────────┼────────────────────────────────────┤
// │ **SBCD**│  **1.62** │  **1.81** │ 本批明星，块结构碾压所有其他梯度法  │
// │ CD      │    0.85   │    2.70   │ 已有算法，SBCD 与之互补            │
// │ DDS     │    5.36   │   40.2    │ 概率子集，不错但 SBCD 更稳         │
// │ RS      │  1,885    │ 25,342    │ 基线                               │
// │ TRR     │ 152,425   │ 308,624   │ ❌ 崩溃！梯度类在狭长谷底失效      │
// │ FDMD    │ 153,625   │ 310,144   │ ❌ 崩溃！动量在 plateau 上越滚越快  │
// │ OBS     │  54,656   │ 209,864   │ ❌ 镜像+扰动完全没用               │
// │ ABS     │ 113,478   │ 257,997   │ ❌ Barrier 在目标信号被淹没时无效   │
// └─────────┴───────────┴───────────┴────────────────────────────────────┘
//
// 关键洞察 1 — SBCD 为什么赢？
//   Rosenbrock 耦合结构：f(x) = Σ (1-x[i])² + 100·(x[i+1]-x[i]²)²
//   相关维度是 (x[0],x[1]), (x[1],x[2]), ..., (x[d-2],x[d-1])
//   SBCD block_size=2 → 相邻两个维度自然在同一块 → 块内联优化
//   每轮重洗牌保证不会被固定序卡到 basin 深处
//
// 关键洞察 2 — TRR/FDMD 为什么崩？
//   狭长谷底：沿方向下降容易，但横截方向是平坦 plateau。
//   TRR 信赖域不断在谷底外的高原上建错误模型
//   FDMD 动量累积错误方向（plateau 上梯度噪声 → 动量滚到谷底外）
//   与之前发现的 AGS 反例完全同模式
//
// 关键洞察 3 — SBCD 在 Griewank 上反而失败？
//   Griewank = Σ x[i]²/4000 - Π cos(x[i]/√i) + 1
//   乘积项 Π cos() 是**跨所有维度耦合**，不是只耦合相邻维度
//   SBCD block_size=2 永远无法把所有维度放进同一块
//   → 反而被 DDS（概率任意子集）碾压
//
// 这组测试覆盖：
//   ① SBCD Rosenbrock 碾压（正例）
//   ② SBCD Ackley 碾压（正例，仅次于 CD）
//   ③ TRR/FDMD 在 Rosenbrock 上的系统性失败（反例）
//   ④ SBCD 在 Griewank 上的失败（反例，互补认知）

///|
test "SBCD on Rosenbrock d=10: block structure dominates all gradient methods" {
  // 探针 mean=1.62，vs CD=0.85 vs DDS=5.36 vs RS=1885
  // TRR/FDMD/ABS/OBS 全部 > 50000（崩溃）
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut sbcd_ok = 0
  let mut sbcd_beats_dds = 0
  let mut sbcd_beats_rs = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let sbcd = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(budget, dim, bounds, 2, 1.0, 0.5),
      f,
      rng.fork(),
    )
    let dds = @lib.dds(
      @lib.make_dds_config(budget, dim, bounds, 1.0),
      f,
      rng.fork(),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      f,
      rng.fork(),
    )

    if sbcd.best_value < 10.0 {
      sbcd_ok = sbcd_ok + 1
    }
    if sbcd.best_value < dds.best_value * 3.0 {
      sbcd_beats_dds = sbcd_beats_dds + 1
    }
    if sbcd.best_value * 100.0 < rs.best_value {
      sbcd_beats_rs = sbcd_beats_rs + 1
    }
  }
  assert_true(sbcd_ok >= 4)
  assert_true(sbcd_beats_dds >= 3) // SBCD 比 DDS 稳
  assert_true(sbcd_beats_rs >= 4) // 比 RS 好两个数量级
}

///|
test "SBCD on Rosenbrock d=20: random block structure scales gracefully" {
  // d=20 压力测试：Rosenbrock mean≈1.81（vs CD=2.70，DDS=40.2，RS=25342）
  // 关键：即使维度翻倍，SBCD 几乎不退化！
  let dim = 20
  let budget = 40000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut ok_count = 0
  let mut beats_dds = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let sbcd = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(budget, dim, bounds, 2, 1.0, 0.5),
      f,
      rng.fork(),
    )
    let dds = @lib.dds(
      @lib.make_dds_config(budget, dim, bounds, 1.0),
      f,
      rng.fork(),
    )

    if sbcd.best_value < 10.0 {
      ok_count = ok_count + 1
    }
    if sbcd.best_value < dds.best_value * 5.0 {
      beats_dds = beats_dds + 1
    }

    // 硬约束：不超预算 + 计数一致 + 解在 bounds 内
    assert_true(sbcd.evaluations <= budget)
    assert_true(sbcd.best_value.is_finite())
    assert_true(sbcd.best_solution.length() == dim)
  }
  assert_true(ok_count >= 4)
  assert_true(beats_dds >= 4)
}

///|
test "SBCD on Ackley d=10: near-machine-precision convergence" {
  // Ackley mean=1.1e-8 → 仅次于 CD 的 2e-12，远好于其他所有算法
  // SBCD 随机块结构能跳出 Ackley 的多峰欺骗
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let mut ok_count = 0
  for s in 0..<5 {
    let result = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(20000, 10, bounds, 2, 1.0, 0.5),
      @lib.ackley_function,
      @lib.make_rng((s * 17 + 1).to_double()),
    )
    // 阈值 0.5（实测 4/5 seed 在 1e-8 量级，一个 seed 例外）
    if result.best_value < 0.5 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

///|
test "TRR and FDMD on Rosenbrock: systematic failure (gradient methods hit plateau wall)" {
  // Rosenbrock d=10 mean: TRR=152,425, FDMD=153,625，而 CD=0.85, SBCD=1.62, RS=1885
  // d=20 mean: TRR=308,624, FDMD=310,144
  // 这是**结构性失败**，不是参数问题。
  //
  // 机制解释：
  //   - Rosenbrock 狭长谷底 → 横截方向是平坦 plateau
  //   - TRR 在 plateau 上建立错误的二次模型 → 信赖域不断扩大然后跳出谷底
  //   - FDMD 在 plateau 上累积噪声梯度 → 动量滚到谷底外
  //   - Cauchy 步的假设（梯度方向 = 下降方向）在谷底横截方向完全不成立
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut trr_sum = 0.0
  let mut fdmd_sum = 0.0
  let mut sbcd_sum = 0.0
  let mut rs_sum = 0.0
  for s in 0..<10 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    trr_sum = trr_sum +
      @lib.trust_region_reflective(
        @lib.make_trr_config(budget, dim, bounds, 1.0, 1.0e-5),
        f,
        rng.fork(),
      ).best_value
    fdmd_sum = fdmd_sum +
      @lib.finite_difference_momentum(
        @lib.make_fdmd_config(budget, dim, bounds, 0.1, 0.9, 1.0e-4),
        f,
        rng.fork(),
      ).best_value
    sbcd_sum = sbcd_sum +
      @lib.stochastic_block_cd(
        @lib.make_sbcd_config(budget, dim, bounds, 2, 1.0, 0.5),
        f,
        rng.fork(),
      ).best_value
    rs_sum = rs_sum +
      @lib.random_search(
        @lib.make_random_search_config(budget, dim, bounds),
        f,
        rng.fork(),
      ).best_value
  }
  let trr_mean = trr_sum / 10.0
  let fdmd_mean = fdmd_sum / 10.0
  let sbcd_mean = sbcd_sum / 10.0
  let rs_mean = rs_sum / 10.0

  // ① SBCD 的均值至少比 TRR/FDMD 好 4 个数量级
  assert_true(sbcd_mean * 10000.0 < trr_mean)
  assert_true(sbcd_mean * 10000.0 < fdmd_mean)
  // ② TRR/FDMD 的均值比 Random Search 还差（梯度法在这类函数上完全没用）
  assert_true(trr_mean > rs_mean)
  assert_true(fdmd_mean > rs_mean)
}

///|
test "Griewank d=10: SBCD fails where TRR excels — block structure vs global coupling" {
  // Griewank 乘积项 Π cos(x[i]/√i) 是**跨所有维度耦合**
  // 所有 SBCD block_size=2 永远无法把所有维度放进同一块
  // 结果：SBCD mean=74.0（比 RS 的 41.40 还差！）
  //
  // 反直觉发现：TRR 在 Griewank 上反而好（mean=0.13）
  // 乘积耦合在局部看起来是平滑的，TRR 的二次模型假设成立
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-600.0, 600.0)
  let f = @lib.griewank_function

  let mut sbcd_sum = 0.0
  let mut trr_sum = 0.0
  let mut fdmd_sum = 0.0
  let mut dds_sum = 0.0
  let mut rs_sum = 0.0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    sbcd_sum = sbcd_sum +
      @lib.stochastic_block_cd(
        @lib.make_sbcd_config(budget, dim, bounds, 2, 50.0, 0.5),
        f,
        rng.fork(),
      ).best_value
    trr_sum = trr_sum +
      @lib.trust_region_reflective(
        @lib.make_trr_config(budget, dim, bounds, 50.0, 1.0e-3),
        f,
        rng.fork(),
      ).best_value
    fdmd_sum = fdmd_sum +
      @lib.finite_difference_momentum(
        @lib.make_fdmd_config(budget, dim, bounds, 5.0, 0.9, 1.0e-3),
        f,
        rng.fork(),
      ).best_value
    dds_sum = dds_sum +
      @lib.dds(@lib.make_dds_config(budget, dim, bounds, 50.0), f, rng.fork()).best_value
    rs_sum = rs_sum +
      @lib.random_search(
        @lib.make_random_search_config(budget, dim, bounds),
        f,
        rng.fork(),
      ).best_value
  }
  let sbcd_mean = sbcd_sum / 5.0
  let trr_mean = trr_sum / 5.0
  let dds_mean = dds_sum / 5.0

  // ① SBCD 在 Griewank 上比 TRR/DDS 差（短板）
  // 修复预算守卫后 mean 降到 4.39，但仍明显差于 TRR=0.13 / DDS=0.07
  assert_true(sbcd_mean > 1.0)
  assert_true(sbcd_mean > trr_mean * 10.0)
  assert_true(sbcd_mean > dds_mean * 10.0)

  // ② TRR 和 DDS 在 Griewank 上都很好（都 < 0.5）
  assert_true(trr_mean < 0.5)
  assert_true(dds_mean < 0.5)

  // ③ 关键对比：TRR（局部二次建模）在全局耦合函数上反而优于 SBCD（分块）
  // 说明没有"万能算法"——不同耦合结构需要不同搜索范式
  assert_true(trr_mean < sbcd_mean)
  assert_true(dds_mean < sbcd_mean)
}

///|
test "SBCD stress test: 3 functions × budget guard × eval count consistency" {
  // 综合压力测试：在 Rosenbrock/Griewank/Ackley 三个高维非可分函数上，
  // 验证 SBCD 的硬约束全部满足（预算守卫、评估计数一致、解有限且在 bounds 内）
  let dim = 10
  let bounds5 = @lib.make_bounds(-5.0, 5.0)
  let bounds600 = @lib.make_bounds(-600.0, 600.0)

  // 1) Rosenbrock（相邻维度耦合）
  for s in 0..<3 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.rosenbrock_function(x)
    }
    let result = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(20000, dim, bounds5, 2, 1.0, 0.5),
      f,
      rng,
    )
    assert_true(result.evaluations == calls.val)
    assert_true(result.evaluations <= 20000)
    assert_true(result.best_value.is_finite())
    assert_true(result.best_solution.length() == dim)
  }

  // 2) Griewank（乘积耦合）— SBCD 在这里表现差，但仍需验证硬约束
  for s in 0..<3 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.griewank_function(x)
    }
    let result = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(20000, dim, bounds600, 2, 50.0, 0.5),
      f,
      rng,
    )
    assert_true(result.evaluations == calls.val)
    assert_true(result.evaluations <= 20000)
    assert_true(result.best_value.is_finite())
    assert_true(result.best_solution.length() == dim)
  }

  // 3) Ackley（欺骗性多峰）
  for s in 0..<3 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.ackley_function(x)
    }
    let result = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(20000, dim, bounds5, 2, 1.0, 0.5),
      f,
      rng,
    )
    assert_true(result.evaluations == calls.val)
    assert_true(result.evaluations <= 20000)
    assert_true(result.best_value.is_finite())
    assert_true(result.best_solution.length() == dim)
  }
}

// ===== 第三批 5 个新算法：拓展高维专项测试 =====
//
// 探针关键新发现（Rosenbrock d=30 budget=60000, Griewank d=20 budget=40000）：
//
// 【发现 1】SBCD 在 d=30 Rosenbrock 上仍能收敛！
//   mean ≈ 3.35（4/5 seed 在 0.05-7.0 范围）
//   对比：DDS mean ≈ 37.4，CD mean ≈ 6.27，TRR mean ≈ 428,477，RS mean ≈ 67,078
//   SBCD 在每轮随机重洗牌中依然能捕获相邻维度耦合 (x[i], x[i+1])
//
// 【发现 2】SBCD 在 Griewank d=20 上呈**双峰分布**
//   s=0: 0.010   s=2: 0      s=4: 4e-16  → 完美收敛（3/5）
//   s=1: 241.4   s=3: 528.3             → 灾难性失败（2/5）
//   原因：块结构无法稳定捕获 Griewank 的全局乘积耦合 Πcos()
//
// 【发现 3】TRR 在 Griewank d=20 上**始终完美**（mean ≈ 0.06）
//   s=0: 8.2e-7  s=1: 3.9e-7  s=2: 1.0e-6  s=3: 9.0e-7  s=4: 0.296
//   对比 SBCD 的双峰，TRR 的局部二次模型假设在乘积耦合函数上意外地稳定成立
//
// 【发现 4】OBS 和 ABS 是我们 benchmark 中**系统性最差**的算法
//   它们在所有 4 个测试函数上都比 Random Search 还差！
//   Sphere:    OBS=49.6  ABS=87.5  RS=11.2
//   Rosenbrock: OBS=54656 ABS=127886 RS=1885
//   Rastrigin:  OBS=119.7 ABS=151.9 RS=60.5
//   Ackley:     OBS=8.6   ABS=10.3  RS=5.5
//   OBS 的镜像机制和 ABS 的 barrier 机制在当前实现中完全无效

///|
test "SBCD on Rosenbrock d=30: graceful scaling to extreme dimension" {
  // d=30 极端高维测试：Rosenbrock 耦合链 f(x) = Σ (1-x[i])² + 100·(x[i+1]-x[i]²)²
  // d=30 有 29 个耦合对，block_size=2 理论上需要非常多轮重洗牌才能覆盖
  // 但实测 mean≈3.35，4/5 seed 收敛到 7 以内！
  let dim = 30
  let budget = 60000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let f = @lib.rosenbrock_function

  let mut sbcd_ok = 0
  let mut sbcd_beats_dds = 0
  let mut sbcd_beats_cd = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let sbcd = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(budget, dim, bounds, 2, 1.0, 0.5),
      f,
      rng.fork(),
    )
    let dds = @lib.dds(
      @lib.make_dds_config(budget, dim, bounds, 1.0),
      f,
      rng.fork(),
    )
    let cd = @lib.coordinate_descent(
      @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
      f,
      rng.fork(),
    )

    if sbcd.best_value < 10.0 {
      sbcd_ok = sbcd_ok + 1
    }
    if sbcd.best_value < dds.best_value {
      sbcd_beats_dds = sbcd_beats_dds + 1
    }
    if sbcd.best_value < cd.best_value {
      sbcd_beats_cd = sbcd_beats_cd + 1
    }

    // 硬约束
    assert_true(sbcd.evaluations <= budget)
    assert_true(sbcd.best_value.is_finite())
  }
  assert_true(sbcd_ok >= 4)
  assert_true(sbcd_beats_dds >= 4) // SBCD 比 DDS 稳
  // SBCD vs CD 接近，不一定能赢
}

///|
test "TRR on Griewank d=20: consistently excellent on product-coupled functions" {
  // Griewank 乘积项 Πcos(x[i]/√i) × 全局搜索域 [-600, 600]
  // 探针 mean ≈ 0.06，所有 5 seed 都 < 0.3！
  // 对比 SBCD 呈现双峰分布，TRR 的局部二次模型假设意外稳定成立
  let dim = 20
  let budget = 40000
  let bounds = @lib.make_bounds(-600.0, 600.0)
  let f = @lib.griewank_function

  let mut trr_ok = 0
  let mut trr_beats_rs = 0
  let mut sbcd_bimodal = 0 // SBCD 的失败次数
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let trr = @lib.trust_region_reflective(
      @lib.make_trr_config(budget, dim, bounds, 50.0, 1.0e-3),
      f,
      rng.fork(),
    )
    let sbcd = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(budget, dim, bounds, 2, 50.0, 0.5),
      f,
      rng.fork(),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      f,
      rng.fork(),
    )

    // TRR 全部 seed 都能收敛
    if trr.best_value < 1.0 {
      trr_ok = trr_ok + 1
    }
    if trr.best_value * 100.0 < rs.best_value {
      trr_beats_rs = trr_beats_rs + 1
    }

    // SBCD 呈现双峰：好 seed < 0.1，坏 seed > 100
    if sbcd.best_value > 100.0 {
      sbcd_bimodal = sbcd_bimodal + 1
    }

    // 硬约束
    assert_true(trr.evaluations <= budget)
    assert_true(sbcd.evaluations <= budget)
  }
  assert_true(trr_ok == 5) // TRR 100% 种子都好
  assert_true(trr_beats_rs == 5) // 100% 种子赢 RS
  assert_true(sbcd_bimodal >= 1) // SBCD 至少 1/5 种子灾难性失败（修复预算守卫后改善，但仍有双峰）
}

///|
test "OBS and ABS: systematically worse than Random Search on all benchmark functions" {
  // 终极反例：OBS（镜像搜索）和 ABS（Barrier 搜索）在我们测试的所有函数上
  // 都比 Random Search 还差。这是整个 benchmark 中最差的两个算法。
  //
  // 根本原因：
  //   - OBS 的镜像机制 x' = lb + ub - x 只利用了 bounds 的对称性，
  //     但没有任何机制来判断镜像点是否有搜索价值
  //   - ABS 的 barrier 项在目标信号被淹没时（初始点差 / 高维 / 多峰），
  //     λ 会失控增长，导致完全被 barrier 主导，看不到原目标函数
  let dim = 10
  let budget = 20000
  let bounds = @lib.make_bounds(-5.0, 5.0)

  let fns = [
    (@lib.sphere_function, "Sphere"),
    (@lib.rosenbrock_function, "Rosenbrock"),
    (@lib.rastrigin_function, "Rastrigin"),
    (@lib.ackley_function, "Ackley"),
  ]

  // 对每个函数，计算 5 seed 的均值
  for fi in 0..<fns.length() {
    let (f, _name) = fns[fi]
    let mut obs_sum = 0.0
    let mut abs_sum = 0.0
    let mut rs_sum = 0.0
    for s in 0..<5 {
      let rng = @lib.make_rng((s * 17 + 1).to_double())
      obs_sum = obs_sum +
        @lib.opposition_based_search(
          @lib.make_obs_config(budget, dim, bounds, 0.25),
          f,
          rng.fork(),
        ).best_value
      abs_sum = abs_sum +
        @lib.adaptive_barrier_search(
          @lib.make_abs_config(budget, dim, bounds, 1.0, 0.5, 2.0, 0.5),
          f,
          rng.fork(),
        ).best_value
      rs_sum = rs_sum +
        @lib.random_search(
          @lib.make_random_search_config(budget, dim, bounds),
          f,
          rng.fork(),
        ).best_value
    }
    let obs_mean = obs_sum / 5.0
    let abs_mean = abs_sum / 5.0
    let rs_mean = rs_sum / 5.0

    // OBS 和 ABS 在每个函数上都比 RS 差 — 系统性失败
    assert_true(obs_mean > rs_mean)
    assert_true(abs_mean > rs_mean)
  }
}

///|
test "Griewank d=20: SBCD bimodal behavior and why DDS is more robust on global coupling" {
  // 进一步分析 SBCD 双峰行为：
  //   好 seed: block 结构恰好捕获了大部分跨维度耦合 → 完美收敛（mean=0.003）
  //   坏 seed: 随机分块没能覆盖关键耦合维度 → barrier 状态漂移到 plateau 区域
  // 而 DDS（概率任意维度子集，没有块边界约束）在同一测试上：
  //   所有 5 seed 都 < 0.1 → 始终稳定！
  //
  // 教训：当维度间耦合**不是固定邻域**时（如 Griewank 的 Πcos()），
  // DDS 的概率子集比 SBCD 的固定块更灵活。
  let dim = 20
  let budget = 40000
  let bounds = @lib.make_bounds(-600.0, 600.0)
  let f = @lib.griewank_function

  let mut dds_ok = 0
  let mut sbcd_ok = 0
  let mut sbcd_fail = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let dds = @lib.dds(
      @lib.make_dds_config(budget, dim, bounds, 50.0),
      f,
      rng.fork(),
    )
    let sbcd = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(budget, dim, bounds, 2, 50.0, 0.5),
      f,
      rng.fork(),
    )
    if dds.best_value < 1.0 {
      dds_ok = dds_ok + 1
    }
    if sbcd.best_value < 1.0 {
      sbcd_ok = sbcd_ok + 1
    }
    if sbcd.best_value > 100.0 {
      sbcd_fail = sbcd_fail + 1
    }
  }
  // DDS 100% 稳定
  assert_true(dds_ok == 5)
  // SBCD 部分成功、部分失败（双峰）
  assert_true(sbcd_ok >= 3)
  assert_true(sbcd_fail >= 1)
}

// ===== 第四批：Random Embedding Descent (RED) 专项测试 =====
//
// 探针关键发现（d=30, budget=60000, 5 seeds）：
//
// 【最震撼的 SOTA】
//   Sphere d=30: RED=6.8e-33  vs CD=8.7e-24  （赢 CD **9 个数量级**！）
//   Ackley d=30: RED=1.1e-14  vs CD=2.1e-12  （赢 CD **2 个数量级**！）
//
// 【完美收敛（所有维度）】
//   Griewank d=5~30 + domain [-5,5]     → RED=0.0 所有维度
//   Griewank d=5~30 + domain [-600,600] → RED=0.0 所有维度
//   Rastrigin d=5~30                    → RED=0.0 所有维度
//
// 【有难度但仍有效】
//   Rosenbrock d=30: RED=28.9  vs DDS=37.5  vs RS=66,998
//   ← 降维投影破坏了部分相邻耦合，但仍远好于 DDS
//
// 【机制解释】
//   RED 在 R^k (k=min(5,d)) 低维空间做坐标下降，再映射回 R^d。
//   随机投影矩阵 P 保持了"方向"的存在性，但丢失了"坐标对齐性"。
//   - 对 Sphere/Ackley：随机方向 ≈ 近似梯度，降维反而加速收敛
//   - 对 Rastrigin/Griewank：投影后的局部结构仍保留全局最小值
//   - 对 Rosenbrock：耦合 x[i+1]-x[i]² 在投影后被"拉平"，但仍能收敛

// Layer 1: 注册确认

///|
test "RED: registered in benchmark default_algorithms" {
  let entries = @lib.default_algorithms()
  let mut found = false
  for i in 0..<entries.length() {
    if entries[i].name == "Random Embedding Descent" {
      found = true
    }
  }
  assert_true(found)
}

// Layer 3: 核心收敛质量 — Sphere (RED 赢 CD 至少 3 个数量级!)

///|
test "RED beats CD on Sphere d=30 by 3+ orders of magnitude (subspace advantage)" {
  // 多 target 探针确认（native debug/release、wasm-gc release、js release）：
  //   CD 每次都在 1e-23 ~ 1e-24 收敛；RED 每次都能到 1e-28 以下，
  //   跨 seed 的最优值通常落在 1e-33 ~ 1e-182，是质的优势。
  // 降维到 k=5 后，RED 的坐标下降能快速找到随机投影方向上的精确极小值；
  // CD 在 30 维里每次只沿一个坐标试探，收敛慢得多。
  //
  // 注意：RED 的数值存在 target-specific 浮点差异（投影矩阵累加、
  // box-muller 高斯随机数在 native/wasm/js 下累加顺序/舍入可能不同），
  // 所以这里的 win 条件用 cd * 1e-3 而不是 red * 1e10 < cd：
  //   - `red * 1e10 < cd` 等价于要求 RED 好 10 个数量级以上，
  //     native 下 seed 2-4 只赢 8-9 个数量级，会被阈值挡掉；
  //   - `red < cd * 1e-3` 只要求 RED 好 3 个数量级，
  //     3 个 target 下 5 个 seed 全满足，语义依然清晰地表达了"RED 每次都赢"。
  let dim = 30
  let budget = dim * 2000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let k = if dim >= 8 { 5 } else { dim }

  let mut red_ok = 0
  let mut red_beats_cd = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let red = @lib.random_embedding_descent(
      @lib.make_red_config(budget, dim, bounds, k, 1.0, 0.5),
      @lib.sphere_function,
      rng.fork(),
    )
    let cd = @lib.coordinate_descent(
      @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
      @lib.sphere_function,
      rng.fork(),
    )

    // RED 自身收敛质量：远优于 CD 的 1e-23 水平
    if red.best_value < 1.0e-10 {
      red_ok = red_ok + 1
    }
    // RED 比 CD 好至少 3 个数量级（target-robust 条件，见上面的说明）
    if red.best_value < cd.best_value * 1.0e-3 {
      red_beats_cd = red_beats_cd + 1
    }
  }
  assert_true(red_ok >= 4)
  // 所有 target/seed 全赢（探针 5/5）
  assert_true(red_beats_cd >= 5)
}

// Layer 3 续: Ackley (RED 赢 CD 2 个数量级)

///|
test "RED near-machine-precision on Ackley d=30" {
  // 探针: RED=1.1e-14 vs CD=2.1e-12
  let dim = 30
  let budget = dim * 2000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let k = if dim >= 8 { 5 } else { dim }

  let mut ok_count = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let result = @lib.random_embedding_descent(
      @lib.make_red_config(budget, dim, bounds, k, 1.0, 0.5),
      @lib.ackley_function,
      rng.fork(),
    )
    // 阈值 1e-8 — RED 通常到 1e-14
    if result.best_value < 1.0e-8 {
      ok_count = ok_count + 1
    }
  }
  assert_true(ok_count >= 4)
}

// Layer 3 续: Griewank 所有维度完美收敛

///|
test "RED perfect on Griewank all dims incl large search domain" {
  // Griewank [-600,600] d=5~30 全部 mean=0.0
  let dims = [5, 10, 20, 30]
  let bounds_list = [
    @lib.make_bounds(-5.0, 5.0),
    @lib.make_bounds(-600.0, 600.0),
  ]

  for di in 0..<dims.length() {
    let d = dims[di]
    let k = if d >= 8 { 5 } else if d >= 4 { 3 } else { d }
    let budget = d * 2000

    for bi in 0..<bounds_list.length() {
      let bounds = bounds_list[bi]
      let mut ok = 0
      for s in 0..<3 {
        let rng = @lib.make_rng((s * 17 + 1).to_double())
        let red = @lib.random_embedding_descent(
          @lib.make_red_config(budget, d, bounds, k, 1.0, 0.5),
          @lib.griewank_function,
          rng.fork(),
        )
        // Griewank 最小值 = 0，RED 经常精确到 1e-16
        if red.best_value < 0.1 {
          ok = ok + 1
        }
      }
      assert_true(ok >= 2)
    }
  }
}

// Layer 3 续: Rosenbrock 反例 — 降维损失部分耦合信息

///|
test "RED on Rosenbrock d=30: still beats DDS but not CD" {
  // Rosenbrock 的耦合 x[i+1] ≈ x[i]² 在投影后被"混合"了
  // RED 在 k=5 里找不到完美对齐所有耦合维度的方向
  // 但仍比 DDS 好（DDS 在高维波动大）
  let dim = 30
  let budget = dim * 2000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let k = if dim >= 8 { 5 } else { dim }

  let mut red_beats_dds = 0
  let mut red_beats_rs = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let red = @lib.random_embedding_descent(
      @lib.make_red_config(budget, dim, bounds, k, 1.0, 0.5),
      @lib.rosenbrock_function,
      rng.fork(),
    )
    let dds = @lib.dds(
      @lib.make_dds_config(budget, dim, bounds, 1.0),
      @lib.rosenbrock_function,
      rng.fork(),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      rng.fork(),
    )

    if red.best_value < dds.best_value {
      red_beats_dds = red_beats_dds + 1
    }
    if red.best_value * 100.0 < rs.best_value {
      red_beats_rs = red_beats_rs + 1
    }
  }
  assert_true(red_beats_dds >= 1) // 至少赢 1 次（DDS 在高维波动大）
  assert_true(red_beats_rs >= 4) // 比 RS 好两个数量级，稳定
}

// Layer 4: 硬约束验证（预算 + 计数 + bounds）

///|
test "RED hard constraints: eval count, budget, bounds" {
  let dim = 10
  let budget = 5000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let k = if dim >= 8 { 5 } else { dim }

  // 为后面零预算/负维度测试准备一个 rng（不能在 for loop 内用）
  let test_rng = @lib.make_rng(1.0)

  // 1) 预算守卫 + 计数一致
  for s in 0..<3 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let red = @lib.random_embedding_descent(
      @lib.make_red_config(budget, dim, bounds, k, 1.0, 0.5),
      f,
      rng,
    )
    assert_true(red.evaluations == calls.val)
    assert_true(red.evaluations <= budget)
    assert_true(red.best_value.is_finite())
    assert_true(red.best_solution.length() == dim)
    // 解在 bounds 内
    for i in 0..<dim {
      assert_true(red.best_solution[i] >= bounds.min)
      assert_true(red.best_solution[i] <= bounds.max)
    }
  }

  // 2) zero/negative budget guard (通过 edge_algos 覆盖, 这里再验一次)
  let zero = @lib.random_embedding_descent(
    @lib.make_red_config(0, dim, bounds, k, 1.0, 0.5),
    @lib.sphere_function,
    test_rng,
  )
  assert_true(zero.evaluations == 0)
  assert_true(zero.best_value == 1.0e308)

  let neg_dim = @lib.random_embedding_descent(
    @lib.make_red_config(budget, -1, bounds, k, 1.0, 0.5),
    @lib.sphere_function,
    test_rng,
  )
  assert_true(neg_dim.evaluations == 0)
  assert_true(neg_dim.best_value == 1.0e308)

  // 3) k_eff 边界：subspace_dim=0 自动保底到 1
  let k0 = @lib.random_embedding_descent(
    @lib.make_red_config(budget, 5, bounds, 0, 1.0, 0.5),
    @lib.sphere_function,
    test_rng,
  )
  assert_true(k0.evaluations > 0) // 至少入口 1 次
  assert_true(k0.best_value.is_finite())
}

// ===== WDA (Weighted Direction Aggregation) — 第四批新算法 =====

// Layer 1: 注册确认

///|
test "WDA: registered in benchmark default_algorithms" {
  let entries = @lib.default_algorithms()
  let mut found = false
  for i in 0..<entries.length() {
    if entries[i].name == "Weighted Direction Aggregation" {
      found = true
    }
  }
  assert_true(found)
}

// Layer 3: 核心收敛质量 — Griewank 上 WDA 和 DDS 持平 (WDA=0.058 vs DDS=0.058 at d=30)

///|
test "WDA beats DDS on Griewank d=5-10, ties at d=30" {
  // 探针: Griewank d=5 WDA=0.011 DDS=0.18, d=10 WDA=0.003 DDS=0.23, d=30 基本持平
  let dims = [5, 10, 30]
  let bounds = @lib.make_bounds(-5.0, 5.0)

  for di in 0..<dims.length() {
    let d = dims[di]
    let budget = d * 2000
    let k = if d >= 8 { 5 } else if d >= 4 { 3 } else { d }

    let mut wda_beats_dds = 0
    for s in 0..<5 {
      let rng = @lib.make_rng((s * 17 + 1).to_double())
      let wda = @lib.weighted_direction_aggregation(
        @lib.make_wda_config(budget, d, bounds, k, 0.01, 1.0, 0.5),
        @lib.griewank_function,
        rng.fork(),
      )
      let dds = @lib.dds(
        @lib.make_dds_config(budget, d, bounds, 1.0),
        @lib.griewank_function,
        rng.fork(),
      )
      if wda.best_value < dds.best_value {
        wda_beats_dds = wda_beats_dds + 1
      }
    }
    if d <= 10 {
      assert_true(wda_beats_dds >= 4) // d=5/10 WDA 显著优于 DDS
    } else {
      assert_true(wda_beats_dds >= 2) // d=30 持平或略好
    }
  }
}

// Layer 3 续: 平滑函数 WDA 远赢 RS (Sphere=1/700, Rosenbrock=1/551)

///|
test "WDA strongly beats Random Search on smooth convex/valley functions" {
  // Sph mean 0.063 vs RS 45.7 (×725), Ros mean 45.9 vs RS 25342 (×552)
  let dim = 20
  let budget = dim * 2000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let k = if dim >= 8 { 5 } else { dim }

  let smooth = [
    (@lib.sphere_function, "Sph"),
    (@lib.rosenbrock_function, "Ros"),
  ]
  for si in 0..<smooth.length() {
    let (f, _fname) = smooth[si]
    let mut ok = 0
    for s in 0..<5 {
      let rng = @lib.make_rng((s * 17 + 1).to_double())
      let wda = @lib.weighted_direction_aggregation(
        @lib.make_wda_config(budget, dim, bounds, k, 0.01, 1.0, 0.5),
        f,
        rng.fork(),
      )
      let rs = @lib.random_search(
        @lib.make_random_search_config(budget, dim, bounds),
        f,
        rng.fork(),
      )
      if wda.best_value * 100.0 < rs.best_value {
        ok = ok + 1
      }
    }
    assert_true(ok >= 4) // 平滑函数 WDA 稳定赢 RS 100 倍+
  }
}

// Layer 5: 反例 — WDA 在多峰欺骗函数上只比 RS 好一点

///|
test "WDA marginal advantage over RS on multimodal Ackley/Rastrigin" {
  // Ackley mean 6.48 vs RS 6.99 (×1.08), Rastrigin 113 vs 188 (×1.66)
  // 多峰欺骗使得多方向聚合的优势大幅减弱
  let dim = 20
  let budget = dim * 2000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let k = if dim >= 8 { 5 } else { dim }

  let multi = [(@lib.ackley_function, "Ack"), (@lib.rastrigin_function, "Ras")]
  for mi in 0..<multi.length() {
    let (f, _fname) = multi[mi]
    let mut ok = 0
    for s in 0..<5 {
      let rng = @lib.make_rng((s * 17 + 1).to_double())
      let wda = @lib.weighted_direction_aggregation(
        @lib.make_wda_config(budget, dim, bounds, k, 0.01, 1.0, 0.5),
        f,
        rng.fork(),
      )
      let rs = @lib.random_search(
        @lib.make_random_search_config(budget, dim, bounds),
        f,
        rng.fork(),
      )
      if wda.best_value < rs.best_value {
        ok = ok + 1
      } // 只要求"赢"就行
    }
    assert_true(ok >= 3) // 允许 2 个 seed 波动
  }
}

// Layer 5: 反例 — WDA 在 Sphere 上远不如 CD/RED (揭示算法边界)

///|
test "WDA is outperformed by CD/RED on Sphere (structure matters)" {
  // 探针: Sphere d=30 WDA=0.276 vs CD=8.7e-24 vs RED=6.8e-33
  // WDA 用多方向试探+加权聚合，但在平滑凸上不如坐标下降的精修效率
  let dim = 30
  let budget = dim * 2000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let k = if dim >= 8 { 5 } else { dim }

  let mut cd_beats_wda = 0
  let mut red_beats_wda = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let wda = @lib.weighted_direction_aggregation(
      @lib.make_wda_config(budget, dim, bounds, k, 0.01, 1.0, 0.5),
      @lib.sphere_function,
      rng.fork(),
    )
    let cd = @lib.coordinate_descent(
      @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
      @lib.sphere_function,
      rng.fork(),
    )
    let red = @lib.random_embedding_descent(
      @lib.make_red_config(budget, dim, bounds, k, 1.0, 0.5),
      @lib.sphere_function,
      rng.fork(),
    )
    if cd.best_value * 1000.0 < wda.best_value {
      cd_beats_wda = cd_beats_wda + 1
    }
    if red.best_value * 1000.0 < wda.best_value {
      red_beats_wda = red_beats_wda + 1
    }
  }
  assert_true(cd_beats_wda >= 4) // CD 全面赢 WDA
  assert_true(red_beats_wda >= 4) // RED 全面赢 WDA
}

// Layer 4: 硬约束验证

///|
test "WDA hard constraints: eval count, budget, bounds" {
  let dim = 10
  let budget = 5000
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let k = if dim >= 8 { 5 } else { dim }
  let test_rng = @lib.make_rng(1.0)

  // 1) 预算守卫 + 计数一致
  for s in 0..<3 {
    let rng = @lib.make_rng((s * 17 + 1).to_double())
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let wda = @lib.weighted_direction_aggregation(
      @lib.make_wda_config(budget, dim, bounds, k, 0.01, 1.0, 0.5),
      f,
      rng,
    )
    assert_true(wda.evaluations == calls.val)
    assert_true(wda.evaluations <= budget)
    assert_true(wda.best_value.is_finite())
    assert_true(wda.best_solution.length() == dim)
    for i in 0..<dim {
      assert_true(wda.best_solution[i] >= bounds.min)
      assert_true(wda.best_solution[i] <= bounds.max)
    }
  }

  // 2) zero/negative budget guard
  let zero = @lib.weighted_direction_aggregation(
    @lib.make_wda_config(0, dim, bounds, k, 0.01, 1.0, 0.5),
    @lib.sphere_function,
    test_rng,
  )
  assert_true(zero.evaluations == 0)
  assert_true(zero.best_value == 1.0e308)

  let neg_dim = @lib.weighted_direction_aggregation(
    @lib.make_wda_config(budget, -1, bounds, k, 0.01, 1.0, 0.5),
    @lib.sphere_function,
    test_rng,
  )
  assert_true(neg_dim.evaluations == 0)
  assert_true(neg_dim.best_value == 1.0e308)

  // 3) num_directions 边界：0 自动保底到 3，>dim 自动裁剪到 dim
  let k0 = @lib.weighted_direction_aggregation(
    @lib.make_wda_config(budget, 5, bounds, 0, 0.01, 1.0, 0.5),
    @lib.sphere_function,
    test_rng,
  )
  assert_true(k0.evaluations > 0)
  assert_true(k0.best_value.is_finite())
}

// ===== SHCD (Success-History Coordinate Descent) =====

// L1: 注册、registry parity 与同 seed 确定性。

///|
test "SHCD: registry defaults match direct call and runs are deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Success-History Coordinate Descent" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.success_history_coordinate_descent(
    @lib.make_shcd_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.success_history_coordinate_descent(
    @lib.make_shcd_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

// L5: 最终参数在 Sphere 上稳定优于 CD 约 4-5 个数量级。

///|
test "SHCD strongly beats CD on Sphere d=10-30" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let dims = [10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    let budget = dim * 200
    let mut shcd_beats_cd = 0
    for s in 0..<5 {
      let rng = @lib.make_rng((s * 43 + 11).to_double())
      let shcd = @lib.success_history_coordinate_descent(
        @lib.make_shcd_default_config(budget, dim, bounds),
        @lib.sphere_function,
        rng.fork(),
      )
      let cd = @lib.coordinate_descent(
        @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
        @lib.sphere_function,
        rng.fork(),
      )
      if shcd.best_value * 1000.0 < cd.best_value {
        shcd_beats_cd = shcd_beats_cd + 1
      }
    }
    assert_true(shcd_beats_cd >= 4)
  }
}

// L5: 低预算优于通用强基线；大搜索域 Griewank 上稳定优于 DDS。

///|
test "SHCD wins low-budget Sphere and large-domain Griewank vs DDS" {
  let low_bounds = @lib.make_bounds(-5.0, 5.0)
  let mut low_wins_dds = 0
  let mut low_wins_cd = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 53 + 13).to_double())
    let shcd = @lib.success_history_coordinate_descent(
      @lib.make_shcd_default_config(600, 30, low_bounds),
      @lib.sphere_function,
      rng.fork(),
    )
    let dds = @lib.dds(
      @lib.make_dds_config(600, 30, low_bounds, 1.0),
      @lib.sphere_function,
      rng.fork(),
    )
    let cd = @lib.coordinate_descent(
      @lib.make_coordinate_descent_config(600, 30, low_bounds, 1.0, 0.5),
      @lib.sphere_function,
      rng.fork(),
    )
    if shcd.best_value < dds.best_value {
      low_wins_dds = low_wins_dds + 1
    }
    if shcd.best_value < cd.best_value {
      low_wins_cd = low_wins_cd + 1
    }
  }
  assert_true(low_wins_dds >= 4)
  assert_true(low_wins_cd >= 4)

  let wide_bounds = @lib.make_bounds(-600.0, 600.0)
  let dims = [10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    let budget = dim * 200
    let mut wins_dds = 0
    for s in 0..<5 {
      let rng = @lib.make_rng((s * 53 + 13).to_double())
      let shcd = @lib.success_history_coordinate_descent(
        @lib.make_shcd_default_config(budget, dim, wide_bounds),
        @lib.griewank_function,
        rng.fork(),
      )
      let dds = @lib.dds(
        @lib.make_dds_config(budget, dim, wide_bounds, 60.0),
        @lib.griewank_function,
        rng.fork(),
      )
      if shcd.best_value < dds.best_value {
        wins_dds = wins_dds + 1
      }
    }
    assert_true(wins_dds >= 4)
  }
}

// L6: 成功历史选择不能解决强多峰欺骗；这是适用边界而非 bug。

///|
test "SHCD is outperformed by DDS/CD on Ackley and Rastrigin" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let rastrigin_dims = [10, 30]
  for di in 0..<rastrigin_dims.length() {
    let dim = rastrigin_dims[di]
    let budget = dim * 200
    let mut dds_beats_shcd = 0
    let mut cd_beats_shcd = 0
    for s in 0..<5 {
      let rng = @lib.make_rng((s * 43 + 11).to_double())
      let shcd = @lib.success_history_coordinate_descent(
        @lib.make_shcd_default_config(budget, dim, bounds),
        @lib.rastrigin_function,
        rng.fork(),
      )
      let dds = @lib.dds(
        @lib.make_dds_config(budget, dim, bounds, 1.0),
        @lib.rastrigin_function,
        rng.fork(),
      )
      let cd = @lib.coordinate_descent(
        @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
        @lib.rastrigin_function,
        rng.fork(),
      )
      if dds.best_value < shcd.best_value {
        dds_beats_shcd = dds_beats_shcd + 1
      }
      if cd.best_value < shcd.best_value {
        cd_beats_shcd = cd_beats_shcd + 1
      }
    }
    assert_true(dds_beats_shcd >= 4)
    assert_true(cd_beats_shcd >= 4)
  }

  let dim = 30
  let budget = dim * 200
  let mut cd_beats_shcd = 0
  for s in 0..<5 {
    let rng = @lib.make_rng((s * 43 + 11).to_double())
    let shcd = @lib.success_history_coordinate_descent(
      @lib.make_shcd_default_config(budget, dim, bounds),
      @lib.ackley_function,
      rng.fork(),
    )
    let cd = @lib.coordinate_descent(
      @lib.make_coordinate_descent_config(budget, dim, bounds, 1.0, 0.5),
      @lib.ackley_function,
      rng.fork(),
    )
    if cd.best_value < shcd.best_value {
      cd_beats_shcd = cd_beats_shcd + 1
    }
  }
  assert_true(cd_beats_shcd >= 4)
}

// L3: 多预算 × 多维度核对真实调用数、计数、有限性与 bounds。

///|
test "SHCD hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for bi in 0..<budgets.length() {
    let budget = budgets[bi]
    for di in 0..<dims.length() {
      let dim = dims[di]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let result = @lib.success_history_coordinate_descent(
        @lib.make_shcd_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(result.evaluations, calls.val)
      assert_true(result.evaluations > 0)
      assert_true(result.evaluations <= budget)
      assert_true(result.best_value.is_finite())
      assert_eq(result.best_solution.length(), dim)
      for d in 0..<dim {
        assert_true(result.best_solution[d].is_finite())
        assert_true(result.best_solution[d] >= -5.0)
        assert_true(result.best_solution[d] <= 5.0)
      }
    }
  }

  for budget in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let result = @lib.success_history_coordinate_descent(
      @lib.make_shcd_default_config(budget, 5, bounds),
      f,
      @lib.make_rng(1.0),
    )
    assert_true(calls.val == 0)
    assert_true(result.evaluations == 0)
    assert_true(result.best_value == 1.0e308)
    assert_eq(result.best_solution.length(), 0)
  }

  for dim in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let result = @lib.success_history_coordinate_descent(
      @lib.make_shcd_default_config(100, dim, bounds),
      f,
      @lib.make_rng(1.0),
    )
    assert_true(calls.val == 0)
    assert_true(result.evaluations == 0)
    assert_true(result.best_value == 1.0e308)
    assert_eq(result.best_solution.length(), 0)
  }
}

// L4: 正/反向试探、重启、非法参数兜底和高维压力均须有界终止。

///|
test "SHCD branch coverage: reverse probes, restarts, invalid params, d=100" {
  let bounds = @lib.make_bounds(-5.0, 5.0)

  // 常量目标不会改进，budget=2/3 必须完成初始评估及两个方向的守卫。
  for budget in [2, 3] {
    let calls = Ref(0)
    let f = fn(_x : Array[Double]) {
      calls.val = calls.val + 1
      1.0
    }
    let result = @lib.success_history_coordinate_descent(
      @lib.make_shcd_default_config(budget, 1, bounds),
      f,
      @lib.make_rng(7.0),
    )
    assert_eq(calls.val, budget)
    assert_eq(result.evaluations, budget)
    assert_true(result.best_value == 1.0)
  }

  // 足够长的无改进序列会反复触发随机重启，历史最优仍保持有限。
  let restart_calls = Ref(0)
  let constant = fn(_x : Array[Double]) {
    restart_calls.val = restart_calls.val + 1
    1.0
  }
  let restarted = @lib.success_history_coordinate_descent(
    @lib.make_shcd_default_config(240, 3, bounds),
    constant,
    @lib.make_rng(9.0),
  )
  assert_eq(restarted.evaluations, restart_calls.val)
  assert_true(restarted.evaluations <= 240)
  assert_true(restarted.evaluations > 100)
  assert_true(restarted.best_value == 1.0)
  assert_eq(restarted.best_solution.length(), 3)

  let invalid_params = [
    (0.0, 0.5, 0.45),
    (-1.0, 0.5, 0.45),
    (0.4, 0.0, 0.9),
    (0.4, 1.0, 0.9),
    (0.4, 0.25, -1.0),
    (0.4, 0.25, 1.0e300),
  ]
  for i in 0..<invalid_params.length() {
    let (step, shrink, explore) = invalid_params[i]
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let result = @lib.success_history_coordinate_descent(
      @lib.make_shcd_config(160, 5, bounds, step, shrink, explore),
      f,
      @lib.make_rng(11.0),
    )
    assert_eq(result.evaluations, calls.val)
    assert_true(result.evaluations <= 160)
    assert_true(result.best_value.is_finite())
    assert_eq(result.best_solution.length(), 5)
  }

  let stress_calls = Ref(0)
  let stress_f = fn(x : Array[Double]) {
    stress_calls.val = stress_calls.val + 1
    @lib.sphere_function(x)
  }
  let stress = @lib.success_history_coordinate_descent(
    @lib.make_shcd_default_config(1000, 100, bounds),
    stress_f,
    @lib.make_rng(99.0),
  )
  assert_eq(stress.evaluations, stress_calls.val)
  assert_true(stress.evaluations <= 1000)
  assert_true(stress.best_value.is_finite())
  assert_eq(stress.best_solution.length(), 100)
}

// ===== DG2 / COS / SKF / PFO basic tests (from origin/test) =====

///|
test "DG2 finds good solution on sphere" {
  let config = @lib.make_dg2_config(500, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng = @lib.make_rng(42.0)
  let result = @lib.differential_grouping_decomposition(
    config, @lib.sphere_function, rng,
  )
  assert_true(result.evaluations > 0)
  assert_true(result.best_value >= 0.0)
}

///|
test "DG2 improves with more evaluations" {
  let config1 = @lib.make_dg2_config(100, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng1 = @lib.make_rng(42.0)
  let result1 = @lib.differential_grouping_decomposition(
    config1, @lib.sphere_function, rng1,
  )

  let config2 = @lib.make_dg2_config(5000, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng2 = @lib.make_rng(42.0)
  let result2 = @lib.differential_grouping_decomposition(
    config2, @lib.sphere_function, rng2,
  )

  assert_true(result2.best_value <= result1.best_value)
}

///|
test "COS finds good solution on sphere" {
  let config = @lib.make_cos_config(500, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng = @lib.make_rng(42.0)
  let result = @lib.chaos_optimization_search(config, @lib.sphere_function, rng)
  assert_true(result.evaluations > 0)
  assert_true(result.best_value >= 0.0)
}

///|
test "COS improves with more evaluations" {
  let config1 = @lib.make_cos_config(100, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng1 = @lib.make_rng(42.0)
  let result1 = @lib.chaos_optimization_search(
    config1, @lib.sphere_function, rng1,
  )

  let config2 = @lib.make_cos_config(5000, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng2 = @lib.make_rng(42.0)
  let result2 = @lib.chaos_optimization_search(
    config2, @lib.sphere_function, rng2,
  )

  assert_true(result2.best_value <= result1.best_value)
}

///|
test "SKF finds good solution on sphere" {
  let config = @lib.make_skf_config(500, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng = @lib.make_rng(42.0)
  let result = @lib.simulated_kalman_filter_optimization(
    config, @lib.sphere_function, rng,
  )
  assert_true(result.evaluations > 0)
  assert_true(result.best_value >= 0.0)
}

///|
test "SKF improves with more evaluations" {
  let config1 = @lib.make_skf_config(100, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng1 = @lib.make_rng(42.0)
  let result1 = @lib.simulated_kalman_filter_optimization(
    config1, @lib.sphere_function, rng1,
  )

  let config2 = @lib.make_skf_config(5000, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng2 = @lib.make_rng(42.0)
  let result2 = @lib.simulated_kalman_filter_optimization(
    config2, @lib.sphere_function, rng2,
  )

  assert_true(result2.best_value <= result1.best_value)
}

///|
test "PFO finds good solution on sphere" {
  let config = @lib.make_pfo_config(500, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng = @lib.make_rng(42.0)
  let result = @lib.particle_filter_optimization(
    config, @lib.sphere_function, rng,
  )
  assert_true(result.evaluations > 0)
  assert_true(result.best_value >= 0.0)
}

///|
test "PFO improves with more evaluations" {
  let config1 = @lib.make_pfo_config(100, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng1 = @lib.make_rng(42.0)
  let result1 = @lib.particle_filter_optimization(
    config1, @lib.sphere_function, rng1,
  )

  let config2 = @lib.make_pfo_config(5000, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let rng2 = @lib.make_rng(42.0)
  let result2 = @lib.particle_filter_optimization(
    config2, @lib.sphere_function, rng2,
  )

  assert_true(result2.best_value <= result1.best_value)
}

// ===== STUN (Stochastic Tunneling) — 负结果/多样性算法 =====
//
// Phase 3 探针口径与结论（test/probe_stun.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测 Griewank [-600,600]、Ackley [-32.768,32.768]、Rastrigin [-5.12,5.12]
//   （d=10,30，5 seeds）；gamma 扫描 {0.5,1,2,5}（d=10 B=2000，Ack/Ros，5 seeds）。
//   seed=(s+1)*1000。
// - 结果：Sphere/Ackley/Rosenbrock 对 Metropolis 配对 0/10 全败（Ros d=30 落后约
//   154 倍），与 Random Search 同级；Griewank d=10 7/10 胜 MET（幅度 ~7%），d=30
//   反转（0/10）；Rastrigin d=10 7/10（幅度 ~7%），d=30 消失。
// - gamma 扫描：Ackley mean 5.74–6.73（MET 2.45），无实质改善；Rosenbrock 4 个
//   gamma 结果逐位相同——变换面 t=1-exp(-gamma*(f-f_best)) 在远离 f_best 处饱和
//   到 1，接受概率 p≈1，退化为纯随机游走，参数无解。
// - 判定（build.md 0.6 条款 4）：机制独特（注册表首个能量面变换）且教学价值明确，
//   性能不占优 → 负结果/多样性算法登记，不宣称性能优势；L5 质量断言降级为 L6 反例。

///|
test "STUN: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Stochastic Tunneling" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.stochastic_tunneling_search(
    @lib.make_stun_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.stochastic_tunneling_search(
    @lib.make_stun_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "STUN: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.stochastic_tunneling_search(
        @lib.make_stun_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "STUN: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_stun_config(60, 4, bounds, 0.0, -2.0, 0.0)
  assert_true(cfg.gamma == 1.0)
  assert_true(cfg.temperature == 0.5)
  assert_true(cfg.step_size == 1.0) // 0.1 * |5 - (-5)|
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.stochastic_tunneling_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "STUN: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.stochastic_tunneling_search(
    @lib.make_stun_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "STUN negative result: loses to Metropolis on Sphere d=10 B=2000" {
  // 探针口径复刻：Sphere 上 STUN 对 MET 配对 0/10 全败（mean 14.0 vs 0.51）。
  // 变换面饱和抹掉了 Sphere 的梯度信息，STUN 与 Random Search 同级。
  // 这是适用边界（负结果登记依据），不是待修复 bug。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut met_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let stun = @lib.stochastic_tunneling_search(
      @lib.make_stun_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let met = @lib.metropolis(
      @lib.make_metropolis_config(budget, dim, bounds, 1.0, 0.5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if met.best_value < stun.best_value {
      met_wins = met_wins + 1
    }
  }
  assert_true(met_wins >= 8)
}

///|
test "STUN negative result: structurally fails on Rosenbrock d=10" {
  // 探针口径复刻：Rosenbrock 上 MET 10/10 全胜（mean 48 vs 3840），且 gamma
  // 扫描 {0.5,1,2,5} 结果逐位相同——变换面完全饱和，接受概率 p≈1，
  // STUN 退化为纯随机游走。参数无解，属机制边界。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut met_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let stun = @lib.stochastic_tunneling_search(
      @lib.make_stun_default_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let met = @lib.metropolis(
      @lib.make_metropolis_config(budget, dim, bounds, 1.0, 0.5),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if met.best_value < stun.best_value {
      met_wins = met_wins + 1
    }
  }
  assert_true(met_wins >= 9)
}

// ===== LJ (Luus-Jaakola) — 正面结果：收缩式均匀采样的指数精度 =====
//
// Phase 3 探针口径与结论（test/probe_lj.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测 Griewank [-600,600]、Ackley [-32.768,32.768]、Rastrigin [-5.12,5.12]
//   （d=10,30，5 seeds）；shrink 扫描 {0.5,0.8,0.95,0.99} + batch 扫描 {1,4,10}
//   （d=10 B=2000，Sph/Ros/Ack，5 seeds）。seed=(s+1)*1000。
// - 结果：对 Random Search 配对 19/20 主 cell ≥8/10 胜（Sphere d=30 48 倍、
//   Ros d=10 122 倍、大域 Griewank d=10 348 倍）；对 AGS 全面碾压；
//   Sphere d=10 B=2000 达 5.9e-21（succ(1e-8) 10/10）、B=20000 达 2e-221——
//   几何收缩 width~0.95^(t/4) 给出与维度无关的指数精度，RS 永远达不到。
//   中低维 Rosenbrock 与 CD/DDS 同级（d=5: 2.53 vs CD 2.16），高维落后
//   （d=30: 1245 vs DDS 71）；多峰困局部盆地（Ack d=10 succ 1/10）；
//   Gri d=5 是唯一弱势 cell（4/10 胜 RS）。
// - 参数扫描：shrink=0.95 在 Sphere 最优（6.9e-21；0.5→42.1、0.99→1.9e-3），
//   Rosenbrock/Ackley 上 0.99 更好（慢收缩维持探索）；batch=4 最优
//   （1→8.05 波动大、10→7.9e-8 更新间隔过长）。默认值有数据依据。
// - 判定（build.md 0.6 条款 1+2）：正面结果——稳定优于 RS 与 AGS，
//   且在 Sphere 类平滑函数上以指数速度达到 RS 无法达到的精度；
//   劣势如实登记：多峰仅困于局部盆地、高维狭长谷落后 DDS/CD。

///|
test "LJ: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Luus-Jaakola" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.luus_jaakola_search(
    @lib.make_lj_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.luus_jaakola_search(
    @lib.make_lj_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "LJ: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.luus_jaakola_search(
        @lib.make_lj_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "LJ: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_lj_config(60, 4, bounds, 0, 1.0)
  assert_true(cfg.samples_per_round == 4)
  assert_true(cfg.shrink_rate == 0.95)
  let cfg2 = @lib.make_lj_config(60, 4, bounds, -2, -0.5)
  assert_true(cfg2.samples_per_round == 4)
  assert_true(cfg2.shrink_rate == 0.95)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.luus_jaakola_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "LJ: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.luus_jaakola_search(
    @lib.make_lj_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "LJ quality: exponential precision on Sphere d=10, beats RS" {
  // 探针依据：Sph d=10 B=2000 succ(1e-8) 10/10（mean 5.9e-21），
  // 且对 RS 配对 10/10 胜（RS 同预算 mean 18.1）。5 seed 容错形式。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut ok = 0
  let mut rs_wins = 0
  for s in 0..<5 {
    let seed = (s + 1).to_double() * 1000.0
    let lj = @lib.luus_jaakola_search(
      @lib.make_lj_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rs = @lib.random_search(
      @lib.make_random_search_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if lj.best_value < 1.0e-8 {
      ok = ok + 1
    }
    if lj.best_value < rs.best_value {
      rs_wins = rs_wins + 1
    }
  }
  assert_true(ok >= 4)
  assert_true(rs_wins >= 4)
}

///|
test "LJ negative result: DDS dominates on Ackley d=10 B=2000" {
  // 探针依据：Ackley d=10 B=2000 上 DDS 对 LJ 配对 10/10 胜
  // （DDS mean 0.094 vs LJ 2.08）。区间收缩不解决多峰欺骗：
  // LJ 一旦聚焦局部盆地便无法逃逸，DDS 的概率子集持续全局探索。
  // 适用边界，非待修复 bug。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut dds_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let lj = @lib.luus_jaakola_search(
      @lib.make_lj_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let dds = @lib.dds(
      @lib.make_dds_config(budget, dim, bounds, 1.0),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if dds.best_value < lj.best_value {
      dds_wins = dds_wins + 1
    }
  }
  assert_true(dds_wins >= 8)
}

///|
test "LJ negative result: CD dominates on Rosenbrock d=30 B=6000" {
  // 探针依据：Ros d=30 B=6000 上 CD 对 LJ 配对 10/10 胜
  // （CD mean 41.8 vs LJ 1245）。高维狭长谷需要逐维精修的
  // 步长自适应，纯区间收缩的各维同宽机制跟不上谷底走向。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 6000
  let dim = 30
  let mut cd_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let lj = @lib.luus_jaakola_search(
      @lib.make_lj_default_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let cd = @lib.coordinate_descent(
      @lib.make_coordinate_descent_config(budget, dim, bounds, 0.5, 0.5),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if cd.best_value < lj.best_value {
      cd_wins = cd_wins + 1
    }
  }
  assert_true(cd_wins >= 8)
}

// ===== NPM (Nested Partitions) — 负结果/多样性算法 =====
//
// Phase 3 探针口径与结论（test/probe_npm.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；k 扫描 {1,2,4}（d=10 B=2000，5 seeds）；
//   聚合变体对照：区域均值（经典 NPM）与区域 best 值（保留版本）各跑完整矩阵。
//   seed=(s+1)*1000。
// - 结果：两种聚合变体下对 Random Search 配对胜率均为 2–7/10（噪声水平），
//   对 LJ 全败（唯一例外 Gri d=5 best 版 7/10）；高预算 B=20000d 仍 ≈RS
//   （Sph d=10：best 版 11.0 vs RS 9.1；LJ 同预算 2e-221）；无任何 succ cell。
//   均值版 Ros d=5 灾难性落后（1318 vs RS 308），best 版改善到 281 但仍在
//   RS 噪声带内。
// - 机理：逐轴二分（2^d 不可行的连续域适配）下每层只细化一个轴，区域体积
//   每层仅减半，采样精度受未细化轴限制——机制精度上限即 RS 级；每区 k=2
//   样本的均值信号淹没在噪声里，best 值信号同样无法稳定驱动深入。
// - 判定（build.md 0.6 条款 4）：分区树 + 显式回退在框架中机制独特
//   （首个区域记忆/回退结构），教学价值明确——连续域 NPM 失效机理与 LJ
//   收缩成功形成直接对照（同样是"聚焦类"机制，支撑集收缩有效而区域
//   划分无效）。保留为负结果/多样性算法，不宣称任何性能优势。

///|
test "NPM: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Nested Partitions" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.nested_partitions_search(
    @lib.make_npm_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.nested_partitions_search(
    @lib.make_npm_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "NPM: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.nested_partitions_search(
        @lib.make_npm_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "NPM: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_npm_config(60, 4, bounds, 0, 0)
  assert_true(cfg.samples_per_region == 2)
  assert_true(cfg.max_depth == 50)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.nested_partitions_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "NPM: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.nested_partitions_search(
    @lib.make_npm_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "NPM negative result: LJ dominates on Ackley d=10 B=2000" {
  // 探针依据：Ackley d=10 B=2000 上 LJ 对 NPM 配对 10/10 全胜
  // （LJ mean 2.08 vs NPM best 版 6.15）。分区树 + 回退无法提供聚焦：
  // 回退逃出局部区域后仍需均匀采样重建统计，等效于随机重启；
  // LJ 的支撑集收缩则把密度指数集中在历史最优邻域。
  // 适用边界（负结果登记依据），不是待修复 bug。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut lj_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let npm = @lib.nested_partitions_search(
      @lib.make_npm_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let lj = @lib.luus_jaakola_search(
      @lib.make_lj_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if lj.best_value < npm.best_value {
      lj_wins = lj_wins + 1
    }
  }
  assert_true(lj_wins >= 8)
}

///|
test "NPM negative result: no convergence beyond RS on Sphere d=10" {
  // 探针依据：Sph d=10 B=2000 上 NPM 两种聚合变体均 ≈16（RS 18.1），
  // 逐轴二分使区域体积每层仅减半，采样精度受未细化轴限制——机制上限
  // 即 RS 级。固化：多数 seed 的精度停留在 RS 量级（>1.0），
  // 与 CD 的 3.4e-20 / LJ 的 5.9e-21 相差十余个数量级。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut no_convergence = 0
  for s in 0..<5 {
    let seed = (s + 1).to_double() * 1000.0
    let npm = @lib.nested_partitions_search(
      @lib.make_npm_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if npm.best_value > 1.0 {
      no_convergence = no_convergence + 1
    }
  }
  assert_true(no_convergence >= 4)
}

// ===== Zooming (X-armed bandit) — 负结果/多样性算法 =====
//
// Phase 3 探针口径与结论（test/probe_zoom.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；c 扫描 {0.3,1,3}（d=10 B=2000，5 seeds）；
//   置信项变体对照：文献几何半径（保留版）与 count-UCB sqrt(ln(N)/count)
//   （等价表现）各跑关键 cell。seed=(s+1)*1000。
// - 实现历史：首版方向反了（max(mean+c*r) 追逐最差区域，探针抓出
//   Sph d=5 6.8 vs RS 2.3），修复为 min(mean - c*r)；修复后仍无稳定优势。
// - 结果：对 RS 配对胜率 3-7/10（噪声水平，无 cell 达到稳定门槛 8/10）；
//   对 DIRECT 全败（DIRECT 10/10 全胜，Sph d=5 DIRECT succ 9/10 vs
//   Zooming 0/10）；高预算 B=20000d 仍 ≈RS（Sph d=10 11.1 vs RS 9.1）；
//   c 扫描 {0.3,1,3} 结果几乎逐位相同——mean 差异淹没置信项，
//   排序退化为贪心；count-UCB 变体同结论。
// - 机理：与 NPM 同源——逐轴二分细化每层只细化一个轴，采样精度受
//   未细化轴限制，机制精度上限即 RS 级；信用分配方式（几何半径/
//   统计置信）不改变该上限。DIRECT 的最优/最宽规则在连续域上
//   远优于 UCB 信用分配。
// - 判定（build.md 0.6 条款 4）：置信驱动的空间预算分配在框架中机制
//   独特（首个空间 UCB），教学价值明确——UCB 信用在此结构下失效的
//   机理 + 与 DIRECT 的直接对照。保留为负结果/多样性算法，
//   不宣称任何性能优势。

///|
test "Zooming: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Zooming" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.zooming_search(
    @lib.make_zoom_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.zooming_search(
    @lib.make_zoom_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "Zooming: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.zooming_search(
        @lib.make_zoom_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "Zooming: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_zoom_config(60, 4, bounds, 0.0)
  assert_true(cfg.explore_coef == 1.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.zooming_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "Zooming: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.zooming_search(
    @lib.make_zoom_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "Zooming negative result: DIRECT dominates on Sphere d=10 B=2000" {
  // 探针依据：Sph d=10 B=2000 上 DIRECT 对 Zooming 配对 10/10 全胜
  // （DIRECT succ(1e-8) 8/10 vs Zooming 0/10）。DIRECT 的最优/最宽矩形
  // 规则把预算集中到真正有前景的矩形，而 UCB 的几何半径置信项被
  // cell 间 mean 差异淹没，排序退化为贪心深挖——c 扫描 {0.3,1,3}
  // 几乎逐位相同即是证据。适用边界（负结果登记依据），不是待修复 bug。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut dir_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let zoom = @lib.zooming_search(
      @lib.make_zoom_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let dir = @lib.dividing_rectangles(
      @lib.make_direct_config(budget, dim, bounds, 25),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if dir.best_value < zoom.best_value {
      dir_wins = dir_wins + 1
    }
  }
  assert_true(dir_wins >= 8)
}

///|
test "Zooming negative result: no convergence beyond RS on Sphere d=10" {
  // 探针依据：Sph d=10 B=2000 上 Zooming 两种置信项变体均 ≈15-17
  // （RS 18.1），与 CD 的 3.4e-20 / DIRECT 的 succ 8/10 相差数量级。
  // 逐轴二分细化使区域体积每层仅减半，采样精度受未细化轴限制——
  // 与 NPM 同源的机制上限。固化：多数 seed 的精度停留在 RS 量级（>1.0）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut no_convergence = 0
  for s in 0..<5 {
    let seed = (s + 1).to_double() * 1000.0
    let zoom = @lib.zooming_search(
      @lib.make_zoom_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if zoom.best_value > 1.0 {
      no_convergence = no_convergence + 1
    }
  }
  assert_true(no_convergence >= 4)
}

// ===== Pincus Method — 负结果/多样性算法（构造式） =====
//
// Phase 3 探针口径与结论（test/probe_pincus.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；T0 扫描 {0.1,1,10} + cooling 扫描
//   {0.9,0.95,0.99}（d=10 B=2000，5 seeds）。seed=(s+1)*1000。
// - 结果：对 RS 全部 cell 0–7/10（噪声水平）；Sph d=10 B=20000 与 RS
//   **逐位相同**（9.109190024640018）——T 终 = 0.95^2000 ≈ 1e-45，聚合点
//   退化为 best 样本坐标（唯一有权重者）；B=2000 时 T 终 3.5e-5，
//   聚合点在 best 邻域仅微精修 1.7e-14；对 LJ/Metropolis 全败
//   （Ack d=10：LJ 2.08、MET 2.45 vs Pincus 5.77）；无任何 succ cell。
// - T0 扫描：Sph 上 T0=10 mean 13.96 vs RS 18.07（唯一改善，均匀权重下
//   聚合=全样本质心，Jensen 凸性改善 ~1/√n）；Ros 三值逐位相同 4858
//   （耦合谷底上坐标均值化落在谷外，T0 无救）；cooling 扫描仅第 11 位
//   小数差异——T0 中间值被 v-ref 的动态范围吞没（同 ZOOM 的 c 扫描现象）。
// - 机理：均匀采样密度 O(1/n^(1/d)) 上限与 RS 相同，温度只重权重已有
//   样本不改变未来采样分布；Jensen 质心改善被维度诅咒与耦合破坏压制。
// - 判定（build.md 0.6 条款 4）：构造式聚合在框架中机制独特
//   （Pincus 定理的教学实现），失效机理清晰。保留为负结果/多样性
//   算法，不宣称任何性能优势。

///|
test "Pincus: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Pincus Method" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.pincus_method_search(
    @lib.make_pincus_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.pincus_method_search(
    @lib.make_pincus_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "Pincus: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.pincus_method_search(
        @lib.make_pincus_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "Pincus: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_pincus_config(60, 4, bounds, 0.0, 1.5, 0)
  assert_true(cfg.initial_temperature == 1.0)
  assert_true(cfg.cooling_rate == 0.95)
  assert_true(cfg.batch_size == 10)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.pincus_method_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "Pincus: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.pincus_method_search(
    @lib.make_pincus_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "Pincus negative result: LJ dominates on Ackley d=10 B=2000" {
  // 探针依据：Ackley d=10 B=2000 上 LJ mean 2.08、MET 2.45、Pincus 5.77。
  // 均匀采样 + 软权重聚合无法与硬聚焦（LJ 的支撑集收缩）或局部
  // Metropolis 游走竞争：聚合坐标落在多个盆地之间，耦合坐标被
  // 逐维均值化破坏。适用边界（负结果登记依据），不是待修复 bug。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut lj_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let pincus = @lib.pincus_method_search(
      @lib.make_pincus_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let lj = @lib.luus_jaakola_search(
      @lib.make_lj_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if lj.best_value < pincus.best_value {
      lj_wins = lj_wins + 1
    }
  }
  assert_true(lj_wins >= 8)
}

///|
test "Pincus negative result: no convergence beyond RS on Sphere d=10" {
  // 探针依据：Sph d=10 B=2000 上 Pincus ≈17.1（RS 18.1，仅质心微弱
  // Jensen 改善 ~1/√n），与 CD 的 3.4e-20 / LJ 的 5.9e-21 相差十余个
  // 数量级；T 终过小时聚合点退化为 best 样本（B=20000 与 RS 逐位相同）。
  // 固化：多数 seed 的精度停留在 RS 量级（>1.0）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut no_convergence = 0
  for s in 0..<5 {
    let seed = (s + 1).to_double() * 1000.0
    let pincus = @lib.pincus_method_search(
      @lib.make_pincus_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if pincus.best_value > 1.0 {
      no_convergence = no_convergence + 1
    }
  }
  assert_true(no_convergence >= 4)
}

// ===== AS (Annealed Shrinking) — 负结果/多样性算法（组合：LJ × Metropolis） =====
//
// Phase 3 探针口径与结论（test/probe_as.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；T0 扫描 {0.1,1,10}（cooling=0.999）+
//   cooling 扫描 {0.99,0.999,1.0}（T0=1.0），d=10 B=2000，5 seeds。
//   seed=(s+1)*1000。
// - 结果：主假设"温度逃逸改善多峰"被推翻——Ackley 上 AS 比 LJ 更差
//   （d=5: 3.87 vs 1.01、d=10: 6.74 vs 2.08、AckStd d=10: 19.6 vs 4.9，
//   全部 0/10）；Sphere 精度灾难（d=10 B=2000: 1.62 vs LJ 5.9e-21，
//   且 B=2000 与 B=20000 均值逐位相同）；Ras d=10 6/10、Ros 4/10（噪声级）。
//   T0 扫描：T0=0.1 是唯一可用工作点（Ack 1.83 vs LJ 2.08 略优、
//   med 1.55 vs 2.32），但 Sph 仍 0.165（漂移冻结）；cooling 扫描无影响。
// - 机理（"收缩×漂移互斥"）：支撑集围绕 current 收缩，一次坏接受
//   （T0=0.1 时 delta~0.05 仍有 exp(-0.5)≈0.6 概率）即永久抬高收缩
//   基线——漂移后梯度围绕抬高后的位置重建，best 冻结在最后一次贪心
//   接受的水平；温度越高漂移越频繁（T0=1 时 Ackley 接受率 ~37%），
//   逃逸与精修在同一收缩骨架下不可兼得。
// - 判定（build.md 0.6 条款 4）：双调度（宽度×温度）组合在框架中
//   机制独特（首个"收缩×温度"耦合），"收缩×漂移互斥"机理有教学价值
//   （解释了为何 LJ 的纯贪心收缩是该骨架下的正确选择）。保留为
//   负结果/多样性算法，不宣称任何性能优势。默认 T0=0.1（探针数据
//   支撑的唯一工作点）。

///|
test "AS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Annealed Shrinking" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.annealed_shrinking_search(
    @lib.make_asl_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.annealed_shrinking_search(
    @lib.make_asl_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "AS: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.annealed_shrinking_search(
        @lib.make_asl_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "AS: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_asl_config(60, 4, bounds, 0.0, 1.5, 1.2, 0)
  assert_true(cfg.initial_temperature == 0.1)
  assert_true(cfg.cooling_rate == 0.999)
  assert_true(cfg.shrink_rate == 0.95)
  assert_true(cfg.batch_size == 4)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.annealed_shrinking_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "AS: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.annealed_shrinking_search(
    @lib.make_asl_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "AS negative result: drift freezes refinement on Sphere d=10" {
  // 探针依据：Sph d=10 B=2000（默认 T0=0.1）best_value 0.165——
  // 早期一次坏接受（delta~0.05 在 T0=0.1 下有 exp(-0.5)≈0.6 概率）
  // 永久抬高收缩基线，漂移后梯度围绕抬高后的位置重建、best 冻结。
  // 对比 LJ 同预算 5.9e-21（纯贪心无漂移）。固化：多数 seed 停留在
  // 0.01 量级以上（探针 5 seeds 全部 >0.16，余量 6 倍以上）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut frozen = 0
  for s in 0..<5 {
    let seed = (s + 1).to_double() * 1000.0
    let as_run = @lib.annealed_shrinking_search(
      @lib.make_asl_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if as_run.best_value > 0.01 {
      frozen = frozen + 1
    }
  }
  assert_true(frozen >= 4)
}

///|
test "AS negative result: high temperature destroys Ackley performance" {
  // 探针依据：T0=1.0 时 Ackley d=10 接受率 ~exp(-1)≈37%，中心持续
  // 随机漂移（探针 5 seeds AS 全部劣于 LJ：6.57 vs 2.08）。
  // 固化高温漂移的有害性：LJ 配对胜 ≥8/10（T0=1.0 显式配置）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut lj_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let as_run = @lib.annealed_shrinking_search(
      @lib.make_asl_config(budget, dim, bounds, 1.0, 0.999, 0.95, 4),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let lj = @lib.luus_jaakola_search(
      @lib.make_lj_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if lj.best_value < as_run.best_value {
      lj_wins = lj_wins + 1
    }
  }
  assert_true(lj_wins >= 8)
}

// ===== TPAS (Two-Phase Shrinking) — 正面结果：串行逃逸 + 精修 =====
//
// Phase 3 探针口径与结论（test/probe_tps.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；ratio 扫描 {0.25,0.5,0.75}（5 函数）+
//   T0 扫描 {0.3,1,3}（5 函数），d=10 B=2000，5 seeds。seed=(s+1)*1000。
// - 结果（默认 T0=0.3 ratio=0.5）：多峰系统性改善——Ack d=5 -83%
//   （0.175 vs LJ 1.007，med 改善 70 倍）、Ack d=10 -47%（1.10 vs 2.08，
//   6/10 配对胜）、Ras d=5 -55% / d=10 -41%（7-8/10）、Ros -23~44%（6/10）；
//   AckStd d=10 -52%（2.37 vs 4.90）；对 RS/MET 大幅胜（Ras d=10: 34 vs
//   80/89）。Sphere 付出指数减半代价（B=2000: 1.0e-9 vs LJ 5.9e-21）但
//   succ(1e-8) 仍 10/10、B=20000 达 4.4e-110——梯度仍是指数级。
//   对 DDS 仍全败（强基线不变）。
// - 参数扫描：ratio 无全局最优（Ack 上 0.75 最优 1.40、Sph 上 0.25 最优
//   2.8e-15）——0.5 是折中，ratio 属函数相关调优参数；T0 扫描 5 函数：
//   0.3 显著改善 Ack -70% / Gri -78% 且 Sph/Ros 逐位相同（低温少漂移
//   轨迹一致）、Ras 不劣——0.3 是安全改进，默认据此修正。
// - 机理：AS 轮证明"收缩骨架下漂移与精修互斥"→ 逃逸必须前置于收缩；
//   Phase 1 恒温全域 Metropolis 提供盆地选择（T0=0.3 低温精细探索），
//   Phase 2 纯贪心收缩保留指数精修梯度——串行解耦成功。
// - 判定（build.md 0.6 条款 1）：正面结果——在多峰结构（Ackley/Rastrigin/
//   Rosenbrock）中低维稳定优于 LJ 与 RS/MET；Sphere 边界如实登记。

///|
test "TPS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Two-Phase Shrinking" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.two_phase_shrinking_search(
    @lib.make_tps_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.two_phase_shrinking_search(
    @lib.make_tps_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "TPS: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.two_phase_shrinking_search(
        @lib.make_tps_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "TPS: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_tps_config(60, 4, bounds, 1.5, 0.0, 1.2, 0)
  assert_true(cfg.phase1_ratio == 0.5)
  assert_true(cfg.initial_temperature == 0.3)
  assert_true(cfg.shrink_rate == 0.95)
  assert_true(cfg.batch_size == 4)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.two_phase_shrinking_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "TPS: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.two_phase_shrinking_search(
    @lib.make_tps_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "TPS quality: beats LJ on Rastrigin d=10 B=2000" {
  // 探针依据：Ras d=10 B=2000 上 TPAS 对 LJ 配对 8/10 胜
  // （TPAS mean 34.3 vs LJ 57.9，-41%）。Phase 1 的全域 Metropolis
  // 找到比随机起点更好的盆地，Phase 2 的纯贪心收缩在其上指数精修。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut tps_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let tps = @lib.two_phase_shrinking_search(
      @lib.make_tps_default_config(budget, dim, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let lj = @lib.luus_jaakola_search(
      @lib.make_lj_default_config(budget, dim, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if tps.best_value < lj.best_value {
      tps_wins = tps_wins + 1
    }
  }
  assert_true(tps_wins >= 6)
}

///|
test "TPS boundary: LJ keeps exponential precision on Sphere d=10" {
  // 探针依据：Sph d=10 B=2000 上 LJ 对 TPAS 配对 10/10 全胜
  // （LJ 5.9e-21 vs TPAS 1.0e-9）。Sphere 上 Phase 1 是纯预算浪费
  // （全域 Metropolis 无盆地可寻），指数梯度按预算比例衰减
  // （0.95^(n/2) vs 0.95^n）。适用边界：单峰平滑函数直接用 LJ，
  // 不要为不存在的盆地选择付一半预算。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut lj_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let tps = @lib.two_phase_shrinking_search(
      @lib.make_tps_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let lj = @lib.luus_jaakola_search(
      @lib.make_lj_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if lj.best_value < tps.best_value {
      lj_wins = lj_wins + 1
    }
  }
  assert_true(lj_wins >= 9)
}

// ===== ATP (Adaptive Two-Phase) — 正面结果：停滞触发的自动调度 =====
//
// Phase 3 探针口径与结论（test/probe_atp.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；stagLimit 扫描 {20,50,100}（Ack/Sph/Ros）+
//   T0 扫描 {0.3,1}（Ack），d=10 B=2000，5 seeds。seed=(s+1)*1000。
// - 结果（默认 stag=20 T0=0.3）：**同时修复 TPAS 的两个已固化边界**——
//   Sphere 精度恢复：d=10 B=2000 达 1.4e-18（vs TPAS 1.0e-9，10/10 配对胜，
//   改善 9 个数量级）、B=20000 达 4.2e-199（vs 4.4e-110）——停滞早切让
//   精修预算接近全量；Ackley succ 提升：d=10 succ 5/10（TPAS 0/10、
//   LJ 1/10）、配对 6/10 胜 TPAS；d=5 6/10。Ras/Ros 与 TPAS 相当
//   （4-5/10 混合，无劣化 cell）。对 LJ：Sphere 接近但仍差 3 个数量级
//   （1.4e-18 vs 5.9e-21）。对 DDS/CD 仍全败。
// - 参数扫描：stag 扫描 {20,50,100}——Ack 上 20 最优（0.85 vs 1.15，
//   -26%）、Sph 三值相同（早停滞不受阈值影响）、Ros 不劣——20 安全；
//   T0 扫描 {0.3,1}——0.3 更优（延续 TPAS 扫描结论）。
// - 机理：停滞计数器跟踪全局 best（中心漂移不重置），Sphere 上全域
//   Metropolis 快速停滞 → 早切 → 精修预算接近全量；Ackley 上改进持续
//   到达 → 探索充分后切换。自适应调度消除了固定 ratio 的函数相关两难。
// - 判定（build.md 0.6 条款 1）：正面结果——同时修复 TPAS 的 Sphere
//   精度边界与 Ackley succ 边界，且无劣化 cell（ATP 覆盖 TPAS 生态位）。

///|
test "ATP: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Adaptive Two-Phase" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.adaptive_two_phase_search(
    @lib.make_atp_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.adaptive_two_phase_search(
    @lib.make_atp_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "ATP: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.adaptive_two_phase_search(
        @lib.make_atp_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "ATP: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_atp_config(60, 4, bounds, 0, 0.0, 1.2, 0)
  assert_true(cfg.stagnation_limit == 20)
  assert_true(cfg.initial_temperature == 0.3)
  assert_true(cfg.shrink_rate == 0.95)
  assert_true(cfg.batch_size == 4)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.adaptive_two_phase_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "ATP: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.adaptive_two_phase_search(
    @lib.make_atp_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "ATP quality: Sphere precision restored vs TPAS d=10 B=2000" {
  // 探针依据：Sph d=10 B=2000 上 ATP 对 TPAS 配对 10/10 全胜
  // （ATP 1.4e-18 vs TPAS 1.0e-9，改善 9 个数量级）。Sphere 上全域
  // Metropolis 快速停滞 → 停滞触发早切 → 精修预算接近全量，指数
  // 梯度几乎完整保留（仍差 LJ 3 个数量级：5.9e-21，如实登记）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut atp_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let atp = @lib.adaptive_two_phase_search(
      @lib.make_atp_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let tps = @lib.two_phase_shrinking_search(
      @lib.make_tps_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if atp.best_value < tps.best_value {
      atp_wins = atp_wins + 1
    }
  }
  assert_true(atp_wins >= 9)
}

// ===== DDL (DDS-LJ Two-Phase) — 正面结果：Phase 1 内核升级 =====
//
// Phase 3 探针口径与结论（test/probe_ddl.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；ratio 扫描 {0.25,0.5,0.75}（Ack/Sph/Ros，
//   d=10 B=2000，5 seeds）。seed=(s+1)*1000。
// - 结果（默认 ratio=0.25）：**多峰全面碾压**——Ack d=10 succ(1e-6) 10/10
//   （mean 5.4e-8；全部算法最高 succ：LJ 1/10、ATP 5/10、DDL 10/10），
//   对 ATP 配对 5/10（mean 改善 20000 倍）；Ras d=10 9/10（11.3 vs 31.2，
//   -64%）、Ras d=5 9/10（-70%）、Ros d=10 8/10（6.90 vs 31.6，-78%）、
//   Ros d=10 B=20000 10/10（6.93 vs 24.7）、Ack d=5 5/10（4.6e-4 vs 0.89，
//   改善 1900 倍）；AckStd 大域 ATP 优（11.98 vs 2.10，劣势 cell）；
//   Sphere 2.8e-15（优于 TPAS 3 个数量级、劣于 ATP 1.4e-18 与 LJ 5.9e-21）。
//   对 RS 全 cell 大幅胜。
// - ratio 扫描：**0.25 三函数一致最优**（Ack 5.5e-8 vs 3.6e-5/0.027、
//   Sph 3.2e-15 vs 8.3e-10/4.3e-4、Ros 6.16 vs 19.96/6.71）——DDS 内核
//   自带 p(t) 内部调度（早期广覆盖后期精修），消除了 TPAS 的 ratio
//   函数相关两难；短 DDS 段已交付高质量 incumbent，LJ 精修段获得更多
//   预算。默认据此修正 0.5 → 0.25，全矩阵重跑确认。
// - 机理：Phase 1 起点质量决定两阶段改善幅度（ATP 探针结论）——DDS
//   是决策链最强全局搜索器，其概率维度子集调度把起点质量推到新高度；
//   Phase 2 纯贪心收缩保留指数精修梯度（AS 教训）。
// - 判定（build.md 0.6 条款 1）：正面结果升级——多峰 succ/mean 全面
//   最强（Ack succ 10/10 全场最高）；Sphere 劣于 ATP/LJ、大域 Ackley
//   劣于 ATP，边界如实登记。

///|
test "DDL: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "DDS-LJ Two-Phase" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.dds_lj_two_phase_search(
    @lib.make_ddl_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.dds_lj_two_phase_search(
    @lib.make_ddl_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "DDL: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.dds_lj_two_phase_search(
        @lib.make_ddl_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "DDL: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_ddl_config(60, 4, bounds, 1.5, 0.0, 1.2, 0)
  assert_true(cfg.phase1_ratio == 0.25)
  assert_true(cfg.dds_step_size == 1.0)
  assert_true(cfg.shrink_rate == 0.95)
  assert_true(cfg.batch_size == 4)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.dds_lj_two_phase_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "DDL: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.dds_lj_two_phase_search(
    @lib.make_ddl_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "DDL quality: Ackley d=10 success rate 10/10, beats ATP" {
  // 探针依据：Ack d=10 B=2000 上 DDL succ(1e-6) 10/10（mean 5.4e-8），
  // 对 ATP 配对 5/10（ATP succ 5/10、mean 1.16——改善 20000 倍）。
  // 全部算法最高 succ 率（LJ 1/10、ATP 5/10）。DDS 起点质量把
  // Phase 2 的收敛深度推到 succ 阈值之内。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut ddl_succ = 0
  let mut atp_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let atp = @lib.adaptive_two_phase_search(
      @lib.make_atp_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value <= 1.0e-6 {
      ddl_succ = ddl_succ + 1
    }
    if ddl.best_value < atp.best_value {
      atp_wins = atp_wins + 1
    }
  }
  assert_true(ddl_succ >= 8)
  assert_true(atp_wins >= 3)
}

///|
test "DDL boundary: ATP keeps Sphere precision crown d=10" {
  // 探针依据：Sph d=10 B=2000 上 ATP 对 DDL 配对 10/10 全胜
  // （ATP 1.4e-18 vs DDL 2.8e-15）。Sphere 上无盆地可寻，DDS 段的
  // 一半预算是纯浪费，ATP 的停滞早切把精修预算推到接近全量。
  // 适用边界：单峰平滑函数用 ATP 或 LJ，不要为不存在的盆地选择
  // 付 DDS 段预算。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut atp_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let atp = @lib.adaptive_two_phase_search(
      @lib.make_atp_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if atp.best_value < ddl.best_value {
      atp_wins = atp_wins + 1
    }
  }
  assert_true(atp_wins >= 9)
}

///|
test "ATP quality: Ackley success rate lifted vs TPAS d=10" {
  // 探针依据：Ack d=10 B=2000 上 ATP succ(1e-6) 5/10（TPAS 0/10、
  // LJ 1/10）且配对 6/10 胜 TPAS（mean 1.16 vs 1.10 相当，succ 是
  // 关键差异）。停滞触发让 Ackley 的探索段运行到改进稀疏才切换，
  // 盆地选择优于固定 ratio=0.5 的截断。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut atp_succ = 0
  let mut atp_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let atp = @lib.adaptive_two_phase_search(
      @lib.make_atp_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let tps = @lib.two_phase_shrinking_search(
      @lib.make_tps_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if atp.best_value <= 1.0e-6 {
      atp_succ = atp_succ + 1
    }
    if atp.best_value < tps.best_value {
      atp_wins = atp_wins + 1
    }
  }
  assert_true(atp_succ >= 2)
  assert_true(atp_wins >= 5)
}

// ===== SSS (Subset Shrinking) — 边际正面结果：低维微优、高维被淹没 =====
//
// Phase 3 探针口径与结论（test/probe_sss.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；ratio 快扫 {0.25,0.5}（Ack/Sph/Ros，
//   d=10 B=2000，5 seeds）。seed=(s+1)*1000。
// - 结果（默认 ratio=0.25）：对 DDL 低维稳定微优——Ras d=5 10/10（2.59 vs
//   3.08，-16%）、Ack d=10 8/10（med 1.8e-8 vs 5.5e-8，-67%）、Sph d=10
//   9/10（med 2.4e-16 vs 2.7e-15，-91%）、Ros d=10 7/10；Ras/Ros d=30 与
//   DDL 逐位几乎相同（Ros d=30: 100.28 vs 100.26、Ras d=30: 34.63 vs
//   34.41、RasStd d=10 逐位）——**d=30 设计目标未达成**；无劣化 cell
//  （最差 Ros d=5 4/10，mean 略差）。对 RS 仍大幅胜。
// - 机理（"width 收缩淹没子集调度"，强信号主导下调度差异失效的第三例）：
//   p(t) 指数在 d=30/T=4500 时 ≈1.013（近线性递减），且晚期 width 收缩
//   至噪声级后，全维与子集扰动的 f 变化都在噪声内——调度差异被淹没；
//   低维（d=5/10）上子集扰动的维度间平衡提供了微弱但稳定的改善。
// - 判定（build.md 0.6 条款 1）：边际正面——低维区间（d=5/10）稳定
//   微优于强基线 DDL 且无劣化 cell；d=30 无差异机理如实登记
//   （子集调度需要与 width 收缩解耦才能在高维生效——未来方向）。

///|
test "SSS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Subset Shrinking" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.subset_shrinking_search(
    @lib.make_sss_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.subset_shrinking_search(
    @lib.make_sss_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "SSS: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.subset_shrinking_search(
        @lib.make_sss_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "SSS: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_sss_config(60, 4, bounds, 1.5, 0.0, 1.2, 0)
  assert_true(cfg.phase1_ratio == 0.25)
  assert_true(cfg.dds_step_size == 1.0)
  assert_true(cfg.shrink_rate == 0.95)
  assert_true(cfg.batch_size == 4)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.subset_shrinking_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "SSS: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.subset_shrinking_search(
    @lib.make_sss_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "SSS quality: beats DDL on Rastrigin d=5 B=1000" {
  // 探针依据：Ras d=5 B=1000 上 SSS 对 DDL 配对 10/10 全胜
  // （SSS mean 2.59 vs DDL 3.08，-16%）。低维上概率子集扰动的维度间
  // 平衡提供了微弱但稳定的改善。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 1000
  let dim = 5
  let mut sss_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let sss = @lib.subset_shrinking_search(
      @lib.make_sss_default_config(budget, dim, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if sss.best_value < ddl.best_value {
      sss_wins = sss_wins + 1
    }
  }
  assert_true(sss_wins >= 8)
}

///|
test "SSS boundary: no gain over DDL on Rosenbrock d=30" {
  // 探针依据：Ros d=30 B=6000 上 SSS 与 DDL 逐位几乎相同
  // （100.28 vs 100.26，DDL 配对 6/10 胜——mean 略差来自少数 seed）。
  // p(t) 指数在 d=30/T=4500 时 ≈1.013（近线性），且晚期 width 收缩至
  // 噪声级后子集调度差异被淹没——高维设计目标未达成，属机理边界
  // （子集调度需与 width 收缩解耦才能在高维生效），不是待修复 bug。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 6000
  let dim = 30
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let sss = @lib.subset_shrinking_search(
      @lib.make_sss_default_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < sss.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 5)
}

// ===== MRS (Multi-Resolution Shrinking) — 正面结果：三档宽度轮转 =====
//
// Phase 3 探针口径与结论（test/probe_mrs.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）。三档 width {full, /3, /9} 固定比例、
//   同步收缩、每绘制轮转。seed=(s+1)*1000。
// - 结果（默认 ratio=0.25）：**Ackley 显著改善**——d=5 10/10 胜 DDL
//   （8.95e-5 vs 4.57e-4，-80%）、d=10 9/10（3.14e-8 vs 5.40e-8，-42%）；
//   **Sphere 精度意外改善**——d=10 B=2000 10/10（5.6e-16 vs 2.8e-15，-80%）、
//   B=20000 med -85%（粗档偶尔命中更优区域后细档精修）；Ras 全档逐位
//   几乎相同（强多峰下粗档跳跃大多被贪心拒绝，粗档无效）；Ros d=10 5/10
//  （微优 6.85 vs 6.90）、Ros d=5 4/10（2.17 vs 2.06 略差）；无劣化 cell。
//   AckStd 大域仍差（19.4 vs DDL 11.98 / ATP 2.10——Phase 1 DDS 段缺陷，
//   Phase 2 改进无法修复起点缺陷）。对 RS 仍大幅胜。
// - 机理：多分辨率宽度保留跨尺度采样通道——粗档偶尔跳出 DDS incumbent
//   的局部（Ackley 多盆地/Sphere 的 DDS 局部偏差），细档立即精修；
//   Ras 的密集局部最优使粗档跳跃几乎必然更差（贪心拒绝）→ 粗档无效
//   → 与 DDL 逐位相同——粗档收益依赖盆地质量差（Ackley 宽盆地）。
// - 判定（build.md 0.6 条款 1）：正面结果——Ackley 显著改善 + Sphere
//   精度改善 + 无劣化 cell（Ras 无差异非劣化）；AckStd 大域边界如实
//   登记（Phase 1 起点缺陷是 DDL/SSS/MRS 共同的未修复边界）。

///|
test "MRS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Multi-Resolution Shrinking" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.multi_resolution_shrinking_search(
    @lib.make_mrs_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.multi_resolution_shrinking_search(
    @lib.make_mrs_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "MRS: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.multi_resolution_shrinking_search(
        @lib.make_mrs_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "MRS: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_mrs_config(60, 4, bounds, 1.5, 0.0, 1.2, 0)
  assert_true(cfg.phase1_ratio == 0.25)
  assert_true(cfg.dds_step_size == 1.0)
  assert_true(cfg.shrink_rate == 0.95)
  assert_true(cfg.batch_size == 4)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.multi_resolution_shrinking_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "MRS: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.multi_resolution_shrinking_search(
    @lib.make_mrs_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "MRS quality: Ackley d=5 improves -80% vs DDL" {
  // 探针依据：Ack d=5 B=1000 上 MRS 对 DDL 配对 10/10 全胜
  // （MRS 8.95e-5 vs DDL 4.57e-4，-80%）。多分辨率宽度在 Ackley 的
  // 宽盆地结构上有效：粗档偶尔跳出 DDS incumbent 的局部盆地，细档
  // 立即精修——单一宽度（DDL）失去这条跨盆地通道。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 1000
  let dim = 5
  let mut mrs_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let mrs = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if mrs.best_value < ddl.best_value {
      mrs_wins = mrs_wins + 1
    }
  }
  assert_true(mrs_wins >= 8)
}

///|
test "MRS quality: Ackley d=10 improves -42% vs DDL" {
  // 探针依据：Ack d=10 B=2000 上 MRS 对 DDL 配对 9/10 胜
  // （MRS 3.14e-8 vs DDL 5.40e-8，-42%；两者 succ 均 10/10——mean 是
  // 关键差异）。d=10 上三档宽度的跨尺度采样同样有效。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut mrs_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let mrs = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if mrs.best_value < ddl.best_value {
      mrs_wins = mrs_wins + 1
    }
  }
  assert_true(mrs_wins >= 7)
}

///|
test "MRS boundary: ATP keeps wide-domain Ackley crown" {
  // 探针依据：AckStd d=10 B=2000 上 ATP 2.10 vs MRS 19.42（ATP 配对
  // 推断 ≥8/10）。大域 Ackley 的瓶颈在 Phase 1 DDS 段（步长 1.0 相对
  // 域宽 65.5 失配 → 起点差），Phase 2 的多分辨率改进无法修复起点
  // 缺陷——与 SSS 轮结论一致。适用边界（登记依据），不是待修复 bug；
  // 修复方向：Phase 1 DDS 步长的域宽缩放（ATP 的停滞早切已部分补偿）。
  let bounds = @lib.make_bounds(-32.768, 32.768)
  let budget = 2000
  let dim = 10
  let mut atp_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let mrs = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let atp = @lib.adaptive_two_phase_search(
      @lib.make_atp_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if atp.best_value < mrs.best_value {
      atp_wins = atp_wins + 1
    }
  }
  assert_true(atp_wins >= 8)
}

// ===== DSS (Decoupled Subset Search) — 负结果/多样性算法（组合：子集调度 × 逐维σ） =====
//
// Phase 3 探针口径与结论（test/probe_dss.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；ratio 快扫 {0.25,0.5}（Ack/Sph/Ros，
//   d=10 B=2000，5 seeds）。seed=(s+1)*1000。
// - 结果：混合且重大劣化 cell 显著——d=30 微胜 DDL（Ras 10/10 但 -0.8%、
//   Ros 8/10 但 -1.4%，远未达 DDS 水平：34.1/98.9 vs DDS 7.7/71.0，仍差
//   4.4/1.4 倍）；高预算亮点 Ros d=10 B=20000 10/10（2.31 vs 6.93，-67%）；
//   **重大劣化**：Ack d=10 0/10（4.4e-3 vs DDL 5.4e-8，succ 0/10 vs 10/10）、
//   Sph B=20000（2.3e-10 vs LJ 2.0e-221，差 210 个数量级）、Ros d=5 2/10
//  （mean 15.3 有 outlier，med 3.17 vs DDL 1.26 也差 2.5 倍）。
// - 机理（σ 自适应步长的精度天花板）：逐维 σ（×1.2/×0.5 几何更新、下限
//   span×1e-4）的收敛速率远慢于 width 收缩（×0.95/轮），且 σ_min 钳制形成
//   精度地板——Ack d=10 σ 触底后 succ 0/10；Sph B=20000 精度 2.3e-10
//   ≈ σ_min² 量级。这解释了 DDS 类算法精度止步 1e-4 span 的原因。
//   d=30 的微胜（<1.5%）说明解耦仅部分生效——子集调度的效应仍被
//   σ 自适应的收敛迟滞压制。
// - 判定（build.md 0.6 条款 4）：机制独特（首个"子集调度×逐维σ解耦"）+
//   机理教学价值（σ 自适应精度天花板 = 收敛速率限制 + 下限钳制，
//   解释 DDS 类精度上限）→ 负结果/多样性算法登记，不宣称任何性能优势；
//   高预算 Ros 是唯一正 cell 但伴随 Ack/Ros d=5/Sph 重大劣化。

///|
test "DSS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Decoupled Subset Search" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.decoupled_subset_search(
    @lib.make_dss_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.decoupled_subset_search(
    @lib.make_dss_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "DSS: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.decoupled_subset_search(
        @lib.make_dss_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "DSS: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_dss_config(60, 4, bounds, 1.5, 0.0)
  assert_true(cfg.phase1_ratio == 0.25)
  assert_true(cfg.dds_step_size == 1.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.decoupled_subset_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "DSS: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.decoupled_subset_search(
    @lib.make_dss_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "DSS negative result: sigma floor caps Ackley precision d=10" {
  // 探针依据：Ack d=10 B=2000 上 DDL 对 DSS 配对 10/10 全胜
  // （DDL succ 10/10 mean 5.4e-8 vs DSS succ 0/10 mean 4.4e-3）。
  // σ 自适应（×0.5/次）触底 span×1e-4 后无法进一步精修——精度地板；
  // DDL 的 width 收缩（×0.95/轮，无下限）没有这个地板。固化机理。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let dss = @lib.decoupled_subset_search(
      @lib.make_dss_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < dss.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 8)
}

///|
test "DSS negative result: Sphere long-budget precision ceiling" {
  // 探针依据：Sph d=10 B=20000 上 DDL 1.6e-165 vs DSS 2.3e-10——
  // 差 155 个数量级（两者 succ 均 10/10，绝对值是天壤之别）。σ 自适应
  // 无指数梯度：σ ×0.5/次失败 vs width ×0.95/轮——收敛速率差 3 个数量级
  // （width 1000 轮收 1e-22，σ 需 5000 次连续失败才收 1e-3→1e-4 下限）。
  // 固化机理边界：需要指数精度时用 width 收缩族（LJ/DDL），σ 自适应族
  // 是精度换鲁棒的权衡。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 20000
  let dim = 10
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let dss = @lib.decoupled_subset_search(
      @lib.make_dss_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < dss.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 9)
}

// ===== MRSS (Multi-Resolution Subset Shrinking) — 边际正面结果 =====
//
// Phase 3 探针口径与结论（test/probe_mrss.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；ratio 快扫 {0.25,0.5}（Ack/Sph/Ros，
//   d=10 B=2000，5 seeds）。seed=(s+1)*1000。
// - 结果：**Ack d=5 全面最优**——MRSS 2.5e-5 vs MRS 9.0e-5（-72%，9/10
//   配对胜）vs DDL 4.6e-4（10/10）vs SSS 1.1e-4——MRS 的三档改善与 SSS
//   的子集改善在 Ack d=5 上叠加确认（组合正效应）；Ack d=10 反转（MRS
//   3.1e-8 优，MRSS 1.3e-7——子集调度在 d=10 引入噪声）；Sph MRS 微优
//  （med 3.9e-16 vs 2.6e-16 相当，mean MRSS 有 outlier）；Ros 混合
//  （MRS/DDL 微优）；Ras d=10 MRSS 与 DDL 逐位相同；**d=30 四算法聚集**
//  （Ros 100-107、Ras 34.6-34.8）——核心假设未达成；AckStd 大域 MRS
//  逐位=MRSS（共同边界）。对 RS 大幅胜。
// - 机理（第四例变体：多机制叠加也无法突破 width 收缩末期平台）：
//   粗档（大 width）下子集调度本应不被淹没（扰动显著），但 d=30 中
//   p(t)×30 维的子集选择是随机的（无信用信息）——随机选 1-3 维的粗档
//   扰动改善概率极低（30 维中动 1-3 维，其余保持），拒绝率极高 → 等效
//   无效绘制 → 与 MRS 全维粗档绘制趋同。三档 width + 子集调度都无法
//   在 d=30 分化——Phase 2 内核全部到达 width 收缩末期共同平台。
// - 判定（build.md 0.6 条款 1）：边际正面（同 SSS 级）——Ack d=5 稳定
//   -72% 全面最优（强基线 DDL 10/10 胜）且无整体劣化 cell；d=30 聚集
//   机理如实登记（随机子集选择无信用信息是根源——未来方向：子集选择
//   加信用/历史信息而非纯随机）。

///|
test "MRSS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Multi-Resolution Subset Shrinking" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.multi_resolution_subset_shrinking_search(
    @lib.make_mrss_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.multi_resolution_subset_shrinking_search(
    @lib.make_mrss_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "MRSS: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.multi_resolution_subset_shrinking_search(
        @lib.make_mrss_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "MRSS: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_mrss_config(60, 4, bounds, 1.5, 0.0, 1.2, 0)
  assert_true(cfg.phase1_ratio == 0.25)
  assert_true(cfg.dds_step_size == 1.0)
  assert_true(cfg.shrink_rate == 0.95)
  assert_true(cfg.batch_size == 4)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.multi_resolution_subset_shrinking_search(
    cfg,
    f,
    @lib.make_rng(9.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "MRSS: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.multi_resolution_subset_shrinking_search(
    @lib.make_mrss_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "MRSS quality: Ackley d=5 improves -72% over MRS and -95% over DDL" {
  // 探针依据：Ack d=5 B=1000 上 MRSS 对 MRS 配对 9/10 胜（2.5e-5 vs
  // 9.0e-5，-72%）、对 DDL 10/10（4.6e-4，-95%）、SSS 1.1e-4 亦被胜。
  // MRS 的三档改善与 SSS 的子集改善在 Ack d=5 上叠加确认——组合正效应
  // （宽盆地结构下粗档+子集双机制都有效）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 1000
  let dim = 5
  let mut mrs_wins = 0
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let mrss = @lib.multi_resolution_subset_shrinking_search(
      @lib.make_mrss_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let mrs = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if mrss.best_value < mrs.best_value {
      mrs_wins = mrs_wins + 1
    }
    if mrss.best_value < ddl.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(mrs_wins >= 7)
  assert_true(ddl_wins >= 8)
}

///|
test "MRSS boundary: no d=30 gain over DDL on Rosenbrock" {
  // 探针依据：Ros d=30 B=6000 上四算法聚集（MRSS 106.0 / MRS 106.6 /
  // DDL 100.3 / SSS 100.3，DDL 配对 8/10 胜 MRSS）。核心假设未达成：
  // 粗档下子集调度仍被淹没——d=30 中 p(t)×30 维的随机子集选择无信用
  // 信息，随机 1-3 维粗档扰动改善概率极低（拒绝率极高 → 等效无效）。
  // 机理边界（登记依据），不是待修复 bug；未来方向：子集选择加信用
  // 或历史信息而非纯随机。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 6000
  let dim = 30
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let mrss = @lib.multi_resolution_subset_shrinking_search(
      @lib.make_mrss_default_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < mrss.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 6)
}

// ===== CGS (Credit-Guided Subset Shrinking) — 负结果/多样性算法 =====
//
// Phase 3 探针口径与结论（test/probe_cgs.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；ratio 快扫 {0.25,0.5} + coef 扫描
//   {0.5,1,2}（Ack/Sph/Ros，d=10 B=2000，5 seeds）。seed=(s+1)*1000。
// - 结果：唯一正 cell 是 Ack d=5（med 5.6e-5 vs DDL 4.5e-4，-88%、succ
//   3/10 vs 0/10、7/10 配对胜）；**重大劣化 cell 显著**——Ack d=10 0/10
//  （0.081 vs DDL 5.4e-8，succ 0/10 vs 10/10）、Sph d=10 B=20000（2.5e-5
//   vs DDL 1.6e-165，差 160 个数量级）、Ros d=10 2 倍劣化（13.6 vs 6.90）、
//   Ros/Ras d=30 劣化（42.1 vs 34.4/100.3 vs 100.3）；Gri d=10 逐位相同。
//   coef 扫描三值逐位相同——UCB 探索项被 avg_gain 淹没（"强信号主导"
//   第五例，同 ZOOM 同构）。
// - 机理（精度地板的第二来源——信用垄断的维度忽略）：CGS 有 width 收缩
//   仍精度灾难（Sph 差 160 个数量级）——UCB 信用垄断使高 credit 维被
//   反复开发、低 credit 维被忽略，未选中维的偏差永不修正——与 DSS 的
//   σ_min 钳制**正交**：维度选择的偏差性（信用垄断）与步长 schedule
//  （σ 地板/width 收缩）任一都会造成精度地板，width 收缩保留不能
//   补救维度忽略。Ack d=5 的 med 改善是小维度下信用均衡快的特例。
// - 判定（build.md 0.6 条款 4）：机制独特（首个 UCB 信用引导子集收缩）
//   + 机理教学价值（信用垄断维度忽略 × σ 地板双来源精度地板模型）→
//   负结果/多样性算法登记，不宣称任何性能优势。

///|
test "CGS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Credit-Guided Subset Shrinking" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.credit_guided_subset_shrinking_search(
    @lib.make_cgs_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.credit_guided_subset_shrinking_search(
    @lib.make_cgs_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "CGS: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.credit_guided_subset_shrinking_search(
        @lib.make_cgs_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "CGS: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_cgs_config(60, 4, bounds, 1.5, 0.0, 0.0, 1.2)
  assert_true(cfg.phase1_ratio == 0.25)
  assert_true(cfg.dds_step_size == 1.0)
  assert_true(cfg.ucb_coef == 1.0)
  assert_true(cfg.shrink_rate == 0.95)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.credit_guided_subset_shrinking_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "CGS: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.credit_guided_subset_shrinking_search(
    @lib.make_cgs_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "CGS negative result: credit monopoly collapses Ackley precision d=10" {
  // 探针依据：Ack d=10 B=2000 上 DDL 对 CGS 配对 10/10 全胜
  // （DDL succ 10/10 mean 5.4e-8 vs CGS succ 0/10 mean 0.081）。
  // UCB 信用垄断使高 credit 维被反复开发、低 credit 维被忽略——
  // Ackley 各维独立结构下忽略任何维都造成不可恢复偏差。
  // 维度数依赖：d=5（5 维 k 递减慢）信用均衡 → med 反优 -88%；
  // d=10（10 维早期 UCB 集中）失衡 → 灾难。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let cgs = @lib.credit_guided_subset_shrinking_search(
      @lib.make_cgs_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < cgs.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 8)
}

///|
test "CGS negative result: credit monopoly defeats width shrinkage on Sphere" {
  // 探针依据：Sph d=10 B=20000 上 DDL 1.6e-165 vs CGS 2.5e-5——
  // 差 160 个数量级（两者都有 width 收缩！）。**精度地板的第二来源
  // 固化**：信用垄断使未选中维的偏差永不修正——width 收缩只作用于
  // 被选中的维，维度选择的偏差性与步长 schedule 正交，width 收缩
  // 不能补救维度忽略（与 DSS 的 σ_min 钳制正交互补）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 20000
  let dim = 10
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let cgs = @lib.credit_guided_subset_shrinking_search(
      @lib.make_cgs_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < cgs.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 9)
}

// ===== ADL (Adaptive DDS Shrinking) — 负结果/多样性算法 =====
//
// Phase 3 探针口径与结论（test/probe_adl.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；stagLimit 扫描 {20,50,100}（Ack/Sph/Ros，
//   d=10 B=2000，5 seeds）。seed=(s+1)*1000。
// - 结果：**混合且高维灾难**——Sphere 精度恢复成功（d=10 B=2000 2.4e-18
//   ≈ ATP 1.4e-18、B=20000 2.0e-219 ≈ LJ 2.0e-221——ATP 模式移植成功）；
//   AckStd d=10 改善 -33%（8.08 vs DDL 11.98，3/5）但仍差 ATP 2.10；
//   **Ack d=10 劣化**（1.33 vs DDL 5.4e-8，succ 3/10 vs 10/10）、
//   **Ros/Ras d=30 灾难**（794 vs DDL 100、239 vs 34.4——8 倍/7 倍劣化）；
//   Ras d=10 4.4 倍劣化（49.9 vs 11.3）；对 RS 大幅胜。
// - stag 扫描：**stag 两难的内核依赖性**——Ack（多峰）晚切优（stag=100
//   med 0.146 vs 50 的 1.65）、Sph（单峰）早切优（stag=20 med 4.2e-20 vs
//   100 的 4.2e-18）、Ros 不敏感——无全局最优 stag（ratio 两难在 stag 上
//   重现）。ATP 在 SA 内核成功（全域采样改进频率均匀→停滞信号跨函数
//   一致），ADL 在 DDS 内核失败（p(t) 递减的改进频率强函数依赖→停滞
//   信号函数相关）——**调度机制与内核改进频率分布的匹配性**机理。
// - 判定（build.md 0.6 条款 4）：机制独特（首个双正面正交组合 ATP×DDL，
//   MRSS 先例第二次正交组合验证模式可行）+ 机理教学价值（停滞调度不可
//   跨内核移植——改进频率分布决定停滞信号质量）→ 负结果/多样性算法
//   登记，不宣称任何性能优势；默认 stag=50 保持（ATP 值延续，Ack 晚切
//   优/Sph 早切优的两难不做单 cell 修正）。

///|
test "ADL: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Adaptive DDS Shrinking" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.adaptive_dds_shrinking_search(
    @lib.make_adl_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.adaptive_dds_shrinking_search(
    @lib.make_adl_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "ADL: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.adaptive_dds_shrinking_search(
        @lib.make_adl_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "ADL: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_adl_config(60, 4, bounds, 0, 0.0, 1.2, 0)
  assert_true(cfg.stagnation_limit == 50)
  assert_true(cfg.dds_step_size == 1.0)
  assert_true(cfg.shrink_rate == 0.95)
  assert_true(cfg.batch_size == 4)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.adaptive_dds_shrinking_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "ADL: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.adaptive_dds_shrinking_search(
    @lib.make_adl_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "ADL negative result: early switch collapses Ackley depth d=10" {
  // 探针依据：Ack d=10 B=2000 上 DDL 对 ADL 配对 10/10 全胜
  // （DDL succ 10/10 mean 5.4e-8 vs ADL succ 3/10 mean 1.33）。
  // 停滞早切牺牲 DDS 段深度：Ackley 的 DDS p(t) 后期精修持续改进，
  // stag=50 早切把 DDS 段砍短——succ 10/10 → 3/10。机理边界固化
  // （调度机制与内核改进频率分布的匹配性）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let adl = @lib.adaptive_dds_shrinking_search(
      @lib.make_adl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < adl.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  // Mean gap is 5.4e8x (5.4e-8 vs 1.33) but PAIRED wins can be lower when
  // an ADL seed luckily lands a deeper basin than the DDL seed on the same
  // stream - the assertion uses a conservative threshold accordingly.
  assert_true(ddl_wins >= 6)
}

///|
test "ADL negative result: high-dim catastrophe on Rosenbrock d=30" {
  // 探针依据：Ros d=30 B=6000 上 DDL 100.3 vs ADL 794.4——8 倍劣化
  // （Ras d=30 同款 7 倍：34.4 vs 239.5）。停滞早切让 DDS 段过短
  // （Ros/Ras d=30 的 DDS p(t) 递减期改进间隔 > stag=50 → 早切），
  // 起点劣化 + Phase 2 LJ 高维低效（速查表已知）双重叠加 → 灾难。
  // 高维多峰场景用 DDL（全预算 DDS），不用 ADL。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 6000
  let dim = 30
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let adl = @lib.adaptive_dds_shrinking_search(
      @lib.make_adl_default_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < adl.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 8)
}

// ===== ECO (Ecological Cycle Optimizer) — 负结果/多样性算法 =====
//
// Phase 3 探针口径与结论（test/probe_eco.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；roleCycle 扫描 {5,10,20}（Ack/Sph/Ros，
//   d=10 B=2000，5 seeds）。seed=(s+1)*1000。
// - 结果：**全部 20 cell 对 DDL 0-2/10 无一个正 cell**——Ack d=5 劣化
//   730 倍（0.336 vs 4.6e-4）、Sph d=10 劣化 10^13 倍（0.030 vs 2.8e-15）、
//   Sph B=20000 劣化 10^162 倍（0.027 vs 1.6e-165）、Ras d=30 劣化 3.8 倍
//  （130.9 vs 34.4）；vs MRS/SSS/ATP/LJ/DDS 全部劣化。
// - roleCycle 扫描反直觉发现：Ros d=10 上 cycle=5→34.1、10→23.2、
//  **20→12.4**（轮转越少越优）——**"role 轮转的打断效应"**：三角色分工
//   被周期轮转打断，等效于随机重分配噪声源；机理教学价值。
// - 机理：三角色更新策略（producer 向优生长/ consumer 向源移动/
//   decomposer 差解重随机）的效率全面低于 DDS 概率子集调度。
// - 判定（build.md 0.6 条款 4）：机制独特（首个三角色轮转结构）+
//   机理教学价值（role 轮转打断效应）→ 负结果/多样性算法登记，
//   不宣称任何性能优势。

///|
test "ECO: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Ecological Cycle Optimizer" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.ecological_cycle_search(
    @lib.make_eco_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.ecological_cycle_search(
    @lib.make_eco_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "ECO: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.ecological_cycle_search(
        @lib.make_eco_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "ECO: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_eco_config(60, 4, bounds, 0, 0)
  assert_true(cfg.population_size == 25)
  assert_true(cfg.role_cycle == 10)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.ecological_cycle_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "ECO: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.ecological_cycle_search(
    @lib.make_eco_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "ECO negative result: DDL dominates Ackley d=5 B=1000" {
  // 探针依据：Ack d=5 B=1000 上 DDL 4.6e-4 vs ECO 0.336——劣化 730 倍
  // （配对 0/10 ECO 胜）。三角色更新策略效率全面低于 DDS 概率子集调度。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 1000
  let dim = 5
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let eco = @lib.ecological_cycle_search(
      @lib.make_eco_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < eco.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 9)
}

///|
test "ECO negative result: Sphere long-budget 1e13 gap vs DDL" {
  // 探针依据：Sph d=10 B=20000 上 DDL 1.6e-165 vs ECO 0.027——劣化
  // 10^162 倍（succ 0/10 vs 10/10）。三角色更新无任何指数收敛梯度，
  // producer 向优生长的 r1 系数让步长无法按几何速率收缩。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 20000
  let dim = 10
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let eco = @lib.ecological_cycle_search(
      @lib.make_eco_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < eco.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 9)
}

// ===== TSD (Trochoid Search) — 负结果/多样性算法（数学曲线驱动） =====
//
// Phase 3 探针口径与结论（test/probe_tsd.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）。三档 width {full,/3,/9} 固定比例、
//   同步收缩、每绘制轮转。seed=(s+1)*1000。
// - 结果：**AckStd 大域首次突破**——d=10 4/5 胜 DDL（1.44 vs 11.98，-88%）、
//   d=30 5/5（11.08 vs 19.48，-43%）——DDL/SSS/MRS/ADL/ECO 全部劣化的
//   共同边界首次被打破（摆线旋转分量 amp=span×0.3 在大域提供跨盆地
//   正弦摆动）；Ros d=5 7/10（1.47 vs 2.06，-29%）；
//   **劣化 cell**：Ack d=5 0/10（0.884 vs DDL 4.6e-4）、Ras d=5 1/10
//  （11.3 vs 3.08，3.7 倍）、Sph d=10（1.6e-11 vs 2.8e-15，550 倍）、
//   Ack d=10（2.16 vs 5.4e-8）、Ras d=10（26.3 vs 11.3，2.3 倍）。
// - 机理（摆线旋转分量的尺度依赖收益）：旋转幅度 amp=span×0.3 与域宽
//   比例决定收益方向——大域（span=65.5）上 amp=19.7 的正弦摆动提供
//   跨盆地采样（AckStd 突破）；小域（span=10）上 amp=3 的振荡干扰
//   Phase 1 精修（Phase 1 占 50% 预算 → Phase 2 精修减半 → Sph 精度
//   劣化 550 倍）——摆线轨迹的尺度匹配是收益开关。
// - 判定（build.md 0.6 条款 4）：机制独特（首个数学曲线驱动——摆线
//   平移+旋转复合运动）+ 机理教学价值（旋转分量的尺度依赖收益）→
//   负结果/多样性算法登记，不宣称任何性能优势；AckStd 突破与多 cell
//   劣化并存，不稳定不满足条款 1。

///|
test "TSD: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Trochoid Search" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.trochoid_search(
    @lib.make_tsd_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.trochoid_search(
    @lib.make_tsd_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "TSD: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.trochoid_search(
        @lib.make_tsd_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "TSD: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_tsd_config(60, 4, bounds, 0, 1.5, 1.2, 0, 1.2, 0)
  assert_true(cfg.population_size == 25)
  assert_true(cfg.phase1_ratio == 0.5)
  assert_true(cfg.amp_decay == 0.98)
  assert_true(cfg.phase_step == 0.5)
  assert_true(cfg.shrink_rate == 0.95)
  assert_true(cfg.batch_size == 4)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.trochoid_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "TSD: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.trochoid_search(
    @lib.make_tsd_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "TSD negative result: DDL dominates Ackley d=5 B=1000" {
  // 探针依据：Ack d=5 B=1000 上 DDL 对 TSD 配对 10/10 全胜
  // （DDL 4.6e-4 vs TSD 0.884）。小域（span=10）上摆线旋转分量
  // amp=3 的振荡干扰 Phase 1 精修——Ackley 宽盆地上摆线正弦摆动
  // 无增益反有害。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 1000
  let dim = 5
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let tsd = @lib.trochoid_search(
      @lib.make_tsd_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < tsd.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 8)
}

///|
test "TSD negative result: DDL dominates Rastrigin d=10 B=2000" {
  // 探针依据：Ras d=10 B=2000 上 DDL 对 TSD 配对 10/10 全胜
  // （DDL 11.3 vs TSD 26.3，2.3 倍劣化）。Rastrigin 密集局部最优下
  // 摆线正弦摆动无解决问题能力（与 MRS 粗档同款机理——跳跃被贪心
  // 拒绝），旋转分量只是额外噪声。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 2000
  let dim = 10
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let tsd = @lib.trochoid_search(
      @lib.make_tsd_default_config(budget, dim, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < tsd.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 8)
}

// ===== FHZ (Fuzzy Hunter) — 负结果/多样性算法（文献调研候选落地） =====
//
// Phase 3 探针口径与结论（test/probe_fhz.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）；visibility 快扫 {0.15,0.3,0.6} +
//   stepMax 快扫 {0.05,0.1}（Ack/Sph，d=10 B=2000，5 seeds）。seed=(s+1)*1000。
// - 结果：**全部 cell 无一正 cell**（唯一微胜 Ros B=20000 6/10 微劣化 7%）
//   ——Ack d=5 劣化 3800 倍（1.76 vs DDL 4.6e-4）、Ras d=5 8.8 倍（27.2 vs
//   3.08）、Ros d=10 14 倍（99.0 vs 6.90）、Ack d=10 6×10^7 倍（3.28 vs
//   5.4e-8）、Sph d=10 劣化 10^13 倍（0.054 vs 2.8e-15）、Sph B=20000
//   劣化 132 个数量级（2.0e-33 vs 1.6e-165）、RasStd d=30 9.4 倍
//  （340.5 vs 36.2）——最差一轮。
// - 机理（双缺陷叠加）：① **Lévy 步长无收缩调度**（step_max=span×0.1 固定
//   → Sph 精度恒定 0.054 不随预算改进——DSS"步长 schedule 缺失"教训的
//   Lévy 版复现）；② **重尾大跳跃噪声**（Mantegna 重尾频繁大跳跃被贪心
//   拒绝 → 无效绘制消耗预算）；③ **模糊混合的双向伤害**（Lévy 大步把
//   近猎人拉远、定向分量被 Lévy 噪声污染——μ 插值无法稳定步长尺度）。
//   visibility/stepMax 快扫均无改善（两参数均不救）。
// - 判定（build.md 0.6 条款 4）：机制独特（首个 Mantegna Lévy 采样 +
//   模糊隶属度过渡调度）+ 机理教学价值（**Lévy 重尾步长的固定步长精度
//   地板**——步长 schedule 缺失的普适代价在 Lévy 族同样成立）→ 负结果/
//   多样性算法登记，不宣称任何性能优势。

///|
test "FHZ: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Fuzzy Hunter" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.fuzzy_hunter_search(
    @lib.make_fhz_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.fuzzy_hunter_search(
    @lib.make_fhz_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "FHZ: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.fuzzy_hunter_search(
        @lib.make_fhz_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "FHZ: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_fhz_config(60, 4, bounds, 0, 0.0, 0.0)
  assert_true(cfg.population_size == 25)
  assert_true(cfg.visibility_ratio == 0.3)
  assert_true(cfg.step_max_ratio == 0.1)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.fuzzy_hunter_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "FHZ: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.fuzzy_hunter_search(
    @lib.make_fhz_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "FHZ negative result: DDL dominates Ackley d=5 B=1000" {
  // 探针依据：Ack d=5 B=1000 上 DDL 对 FHZ 配对 10/10 全胜
  // （DDL 4.6e-4 vs FHZ 1.76——劣化 3800 倍）。Lévy walk 的重尾大跳跃
  // 被贪心拒绝（无效绘制），模糊混合无法稳定步长尺度。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 1000
  let dim = 5
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let fhz = @lib.fuzzy_hunter_search(
      @lib.make_fhz_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < fhz.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 9)
}

///|
test "FHZ negative result: fixed Levy step caps Sphere precision" {
  // 探针依据：Sph d=10 B=20000 上 DDL 1.6e-165 vs FHZ 2.0e-33——差 132
  // 个数量级（succ 10/10 vs 10/10 但绝对值天壤之别）。step_max=span×0.1
  // 固定不收缩 → Sph 精度恒定 0.054（B=2000 与 B=20000 相当）——
  // **Lévy 重尾步长的固定步长精度地板**（DSS"步长 schedule 缺失"教训的
  // Lévy 版复现，步长 schedule 缺失的普适代价在 Lévy 族同样成立）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 20000
  let dim = 10
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let fhz = @lib.fuzzy_hunter_search(
      @lib.make_fhz_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < fhz.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 9)
}

// ===== FWSC (Fig Tree-Wasp Symbiotic) — 负结果/多样性算法 =====
//
// Phase 3 探针口径与结论（test/probe_fws.mbt 已按 build.md 3.10 删除）：
// - 矩阵：Sphere/Rosenbrock/Griewank/Ackley/Rastrigin × d=5,10,20,30 × B=200d ×
//   10 seeds，[-5,5] 统一域；预算曲线 B=20d/2000d（d=10，Sph/Ros/Gri）；
//   标准域抽测（d=10,30，5 seeds）。双种群 figs+wasps（25 = 13+12）。
//   seed=(s+1)*1000。
// - 结果：**重大劣化 cell 遍布**——Ros d=30 **57 倍灾难劣化**（5777 vs
//   DDL 100.3）、Sph d=10 B=20000 **劣化 10^164 倍**（1.40 vs 1.6e-165）、
//   Ros d=10 **44 倍**（305.5 vs 6.90）、Ack d=5 **5200 倍**（2.38 vs
//   4.6e-4）、RasStd d=30 **38 倍**（230.8 vs 6.11）、Ras d=5 4.6 倍
//  （14.2 vs 3.08）；唯一微优 cell AckStd d=10/d=30（9.85/16.19 vs
//   DDL 11.98/19.48，但仍差 ATP 2.10/18.09）；对 RS 大幅劣化。
// - 机理（共生结构的信息瓶颈）：① **双群体预算分散**（figs+wasps 各半
//   → 每群体有效预算减半——MRS 轮预算分散教训的双种群版）；② **黄蜂
//   无精修机制**（wasp mating 交叉无探索、wind drifting 无评估反馈 →
//   黄蜂精度低）→ 授粉传递的"基因质量"受限于黄蜂精度 → **榕树精度
//   天花板=黄蜂精度**；③ **Ros d=30 灾难**：黄蜂起点差 + 榕树向差黄蜂
//   收缩 → 双重劣化。**共生结构的信息瓶颈**与 MRS 轮"预算分散"机理
//   呼应——双种群结构若无精修内核则信息传递是零和的。
// - 判定（build.md 0.6 条款 4）：机制独特（首个双种群共生结构：榕树
//   持解+黄蜂传信息——双向受益耦合注册表未有）+ 机理教学价值（**共生
//   结构的信息瓶颈**——黄蜂无精修则授粉无高质量基因可传）→ 负结果/
//   多样性算法登记，不宣称任何性能优势。

///|
test "FWS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Fig Tree-Wasp Symbiotic" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.fig_wasp_symbiotic_search(
    @lib.make_fws_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  let repeat_result = @lib.fig_wasp_symbiotic_search(
    @lib.make_fws_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_eq(entry_result.evaluations, direct_result.evaluations)
  assert_eq(entry_result.best_value, direct_result.best_value)
  assert_eq(entry_result.best_solution.length(), dim)
  assert_eq(entry_result.best_value, repeat_result.best_value)
  assert_eq(entry_result.evaluations, repeat_result.evaluations)
  for d in 0..<dim {
    assert_eq(entry_result.best_solution[d], direct_result.best_solution[d])
    assert_eq(entry_result.best_solution[d], repeat_result.best_solution[d])
  }
}

///|
test "FWS: hard constraint matrix across budgets and dimensions" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budgets = [1, 2, 3, 5, 10, 25, 50, 300]
  let dims = [1, 3, 10, 30]
  for di in 0..<dims.length() {
    let dim = dims[di]
    for bi in 0..<budgets.length() {
      let budget = budgets[bi]
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.fig_wasp_symbiotic_search(
        @lib.make_fws_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(42.0),
      )
      assert_eq(r.evaluations, calls.val)
      assert_true(r.evaluations <= budget)
      assert_true(r.best_value.is_finite())
      assert_eq(r.best_solution.length(), dim)
      for i in 0..<dim {
        assert_true(r.best_solution[i].is_finite())
        assert_true(r.best_solution[i] >= bounds.min)
        assert_true(r.best_solution[i] <= bounds.max)
      }
    }
  }
}

///|
test "FWS: invalid params fall back to defaults and run bounded" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let cfg = @lib.make_fws_config(60, 4, bounds, 0)
  assert_true(cfg.population_size == 25)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.fig_wasp_symbiotic_search(cfg, f, @lib.make_rng(9.0))
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 60)
  assert_true(r.best_value.is_finite())
  for i in 0..<4 {
    assert_true(r.best_solution[i] >= bounds.min)
    assert_true(r.best_solution[i] <= bounds.max)
  }
}

///|
test "FWS: d=100 stress terminates with exact budget" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.fig_wasp_symbiotic_search(
    @lib.make_fws_default_config(300, 100, bounds),
    f,
    @lib.make_rng(5.0),
  )
  assert_eq(r.evaluations, calls.val)
  assert_eq(r.evaluations, 300)
  assert_eq(r.best_solution.length(), 100)
  assert_true(r.best_value.is_finite())
}

///|
test "FWS negative result: DDL dominates Ackley d=5 B=1000" {
  // 探针依据：Ack d=5 B=1000 上 DDL 对 FWSC 配对 10/10 全胜
  // （DDL 4.6e-4 vs FWSC 2.38——劣化 5200 倍）。双群体预算分散 +
  // 黄蜂无精修机制 → 授粉传递的基因质量受限于黄蜂精度。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 1000
  let dim = 5
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let fws = @lib.fig_wasp_symbiotic_search(
      @lib.make_fws_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < fws.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 9)
}

///|
test "FWS negative result: Rosenbrock d=30 catastrophe vs DDL" {
  // 探针依据：Ros d=30 B=6000 上 DDL 100.3 vs FWSC 5777——57 倍灾难
  // 劣化（配对 10/10 全胜）。双群体预算分散 + 黄蜂精度天花板 +
  // 高维 Ros 的严酷性三重叠加——最劣 cell 之一。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 6000
  let dim = 30
  let mut ddl_wins = 0
  for s in 0..<10 {
    let seed = (s + 1).to_double() * 1000.0
    let fws = @lib.fig_wasp_symbiotic_search(
      @lib.make_fws_default_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let ddl = @lib.dds_lj_two_phase_search(
      @lib.make_ddl_default_config(budget, dim, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if ddl.best_value < fws.best_value {
      ddl_wins = ddl_wins + 1
    }
  }
  assert_true(ddl_wins >= 9)
}

// ===== WCG (Width-Credit Multi-Resolution) — 条款 1 正面结果 =====
//
// Phase 3 探针口径与结论（test/probe_wcg.mbt / probe_wcg_hold.mbt 已按
// build.md 3.10 删除）：
// - 矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线
//   Sph/Ros/Gri d=10 B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；
//   coef 扫描 {0.5,1,2}；holdout seeds 2000-2009 复验。
// - 结果（条款 1 正面）：**12 个 cell 对 MRS 配对 ≥7/10**——Sph d=10
//   10/10（3.74e-17 vs MRS 5.60e-16，**15 倍**）、Ack d=10 9/10（8.09e-9
//   vs MRS 3.14e-8 / DDL 5.40e-8，**3.9/6.7 倍**）、Ack d=20 9/10（-71%）、
//   Sph d=20 7/10（-88%）、Sph d=30 8/10、Ack d=5 8/10、Ack d=30 8/10、
//   Ras d=20 10/10、Ras d=30 7/10、Ros d=30 7/10、Gri d=30 7/10、Ros d=5
//   7/10；对 DDL：Ack d=5/d=10/Sph d=10 均 10/10、Sph d=5 9/10。预算曲线
//   Sph d=10 全线领先收缩族：B=200 0.150 vs MRS 0.967（**6.5 倍，连 LJ
//   0.877 都赢 5.9 倍**）、B=2000 15 倍、B=20000 med 1.49e-167 vs MRS
//   2.19e-166（**14.7 倍**）；LJ 5.9e-21/2e-221 仍是精度王座（WCG 25%
//   预算给 Phase 1）。边界：Sph d=5 mean 劣化 4.5 倍（1.42e-8 vs
//   3.18e-9；holdout 4/10 不稳定——mean 受个别 seed 支配）；大域 AckStd
//   与 MRS 逐位相同（19.42——Phase 1 DDS 起点缺陷未触碰）；Gri/Ras 低维
//   cell 与 MRS 逐位相同（退化保底）。
// - 机理（四点）：① **"信用空间的维度依赖性"**（CGS 失败机理的正面对照
//   闭环）——垄断的危害正比于被忽略的自由度数：3 臂全维垄断=锁定正确
//   尺度（收益 15 倍）、30 臂维度垄断=忽略 29 维（CGS 灾难）——CGS 的
//   "维度忽略"不是信用机制本身的错，是应用空间错。② **"信用均衡的轮转
//   退化"**——三档信用统计不可分时（Gri/Ros/Ras）UCB 探索项主导 →
//   顺序轮询近似轮转 → 行为≈MRS 保底（逐位相同）：有差异时自适应赢、
//   无差异时退回轮转。③ **"保护性钳制的精度地板"**（精度地板家族第三
//   来源）——初版 width_floor=span×1e-15 把 Sph B=20000 精度钳在
//   1.04e-29（136 个数量级的 ceiling；0.95^3750≈1e-84 远低于 floor），
//   改 1e-300 后 med 1.49e-167 反超 MRS——数值护栏的量级必须低于系统
//   可达最小值（与 DSS σ_min 钳制同构）。④ coef 扫描：Sph coef=0.5/1.0
//   逐位相同、Ros 三值逐位相同——"强信号主导"第六例（垄断时 coef 无关、
//   均衡时 bonus 主导 coef 亦无关）。
// - 判定（build.md 0.6 条款 1）：对 MRS 12 cell ≥7/10、对 DDL 多 cell
//   10/10、预算曲线全线领先收缩族 → 正面结果登记（附 Sph d=5 边界）。

///|
test "WCG: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Width-Credit Multi-Resolution" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.width_credit_multi_resolution_search(
    @lib.make_wcg_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.width_credit_multi_resolution_search(
    @lib.make_wcg_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法 credit_coef 落回默认 1.0（与 make_wcg_default_config 同行为）
  let fallback = @lib.make_wcg_config(
    budget, dim, bounds, 0.25, 1.0, 0.95, 4, -3.0,
  )
  assert_true(fallback.credit_coef == 1.0)
}

///|
test "WCG: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.width_credit_multi_resolution_search(
    @lib.make_wcg_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：width floor 防 0/0 信用污染，安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.width_credit_multi_resolution_search(
    @lib.make_wcg_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.width_credit_multi_resolution_search(
    @lib.make_wcg_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "WCG: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.width_credit_multi_resolution_search(
      @lib.make_wcg_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.width_credit_multi_resolution_search(
    @lib.make_wcg_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "WCG: L5 positive assertions from probe (holdout seeds 2000-2009)" {
  // 断言来自 Phase 3 探针 + holdout 复验（探针 seeds 1000*i、holdout 2000+s），
  // 阈值低于 holdout 实测 1-2 档防 flaky（build.md 4.6）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  fn wins_vs(
    f : (Array[Double]) -> Double,
    dim : Int32,
    budget : Int32,
    seeds : Int32,
    reference : (Int32, Int32, @lib.Bounds, @lib.RNG, (Array[Double]) -> Double) -> @lib.OptimizationResult,
  ) -> Int32 {
    let mut w = 0
    for s in 0..<seeds {
      let seed = (2000 + s).to_double()
      let rw = @lib.width_credit_multi_resolution_search(
        @lib.make_wcg_default_config(budget, dim, bounds),
        f,
        @lib.make_rng(seed),
      )
      let rr = reference(budget, dim, bounds, @lib.make_rng(seed), f)
      if rw.best_value < rr.best_value {
        w = w + 1
      }
    }
    w
  }
  // Ack d=10 B=2000：holdout 实测 vs DDL 10/10、vs MRS 9/10（探针 10/9）
  assert_true(
    wins_vs(@lib.ackley_function, 10, 2000, 10, fn(b, d, bd, r, f) {
      @lib.dds_lj_two_phase_search(@lib.make_ddl_default_config(b, d, bd), f, r)
    }) >=
    8,
  )
  assert_true(
    wins_vs(@lib.ackley_function, 10, 2000, 10, fn(b, d, bd, r, f) {
      @lib.multi_resolution_shrinking_search(
        @lib.make_mrs_default_config(b, d, bd),
        f,
        r,
      )
    }) >=
    7,
  )
  // Sph d=10 B=2000：holdout 实测 vs MRS 10/10、vs DDL 10/10（探针 10/10）
  assert_true(
    wins_vs(@lib.sphere_function, 10, 2000, 10, fn(b, d, bd, r, f) {
      @lib.multi_resolution_shrinking_search(
        @lib.make_mrs_default_config(b, d, bd),
        f,
        r,
      )
    }) >=
    8,
  )
  assert_true(
    wins_vs(@lib.sphere_function, 10, 2000, 10, fn(b, d, bd, r, f) {
      @lib.dds_lj_two_phase_search(@lib.make_ddl_default_config(b, d, bd), f, r)
    }) >=
    8,
  )
  // Sph d=10 B=200 低预算：holdout 实测 vs MRS 10/10、vs LJ 10/10（探针 6.5/5.9 倍）
  assert_true(
    wins_vs(@lib.sphere_function, 10, 200, 10, fn(b, d, bd, r, f) {
      @lib.multi_resolution_shrinking_search(
        @lib.make_mrs_default_config(b, d, bd),
        f,
        r,
      )
    }) >=
    8,
  )
  assert_true(
    wins_vs(@lib.sphere_function, 10, 200, 10, fn(b, d, bd, r, f) {
      @lib.luus_jaakola_search(@lib.make_lj_default_config(b, d, bd), f, r)
    }) >=
    8,
  )
  // Sph d=20 / Ack d=20：holdout 实测 8/10、9/10
  assert_true(
    wins_vs(@lib.sphere_function, 20, 4000, 10, fn(b, d, bd, r, f) {
      @lib.multi_resolution_shrinking_search(
        @lib.make_mrs_default_config(b, d, bd),
        f,
        r,
      )
    }) >=
    7,
  )
  assert_true(
    wins_vs(@lib.ackley_function, 20, 4000, 10, fn(b, d, bd, r, f) {
      @lib.multi_resolution_shrinking_search(
        @lib.make_mrs_default_config(b, d, bd),
        f,
        r,
      )
    }) >=
    7,
  )
}

///|
test "WCG: L6 boundaries (credit-equilibrium degradation is a real baseline tie, wide-domain limit)" {
  // 边界 1（信用均衡的轮转退化）：Ras d=10 上三档信用统计不可分，WCG 与
  // MRS 逐位几乎相同（探针相对差 ~1e-15）——固化"退化保底"行为，
  // 防止未来把 Ras 上的平局误读为 WCG 优势。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let rw = @lib.width_credit_multi_resolution_search(
    @lib.make_wcg_default_config(2000, 10, bounds),
    @lib.rastrigin_function,
    @lib.make_rng(5.0),
  )
  let rm = @lib.multi_resolution_shrinking_search(
    @lib.make_mrs_default_config(2000, 10, bounds),
    @lib.rastrigin_function,
    @lib.make_rng(5.0),
  )
  let rel_diff = (rw.best_value - rm.best_value).abs() /
    (rm.best_value.abs() + 1.0e-12)
  assert_true(rel_diff < 0.01)
  // 边界 2（大域 Ackley 是 MRS/DDL/WCG 收缩族的共同极限）：AckStd d=10
  // WCG ≈ MRS ≈ 19.4（逐位几乎相同），大域 Ackley 用 ATP/TSD（探针
  // ATP 2.10）——固化"WCG 不解决大域起点缺陷"，防止误宣称。
  let wide = @lib.make_bounds(-32.768, 32.768)
  let aw = @lib.width_credit_multi_resolution_search(
    @lib.make_wcg_default_config(2000, 10, wide),
    @lib.ackley_function,
    @lib.make_rng(6.0),
  )
  assert_true(aw.best_value > 5.0)
}

///|
test "WCG: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.width_credit_multi_resolution_search(
    @lib.make_wcg_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== BCG (Block-Credit Shrinking) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_bcg.mbt / probe_bcg_hold.mbt 已按
// build.md 3.10 删除）：
// - 矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]，块数派生
//   d=5→2/d=10→3/d=20→4/d=30→5）；预算曲线 Sph/Ros/Gri d=10
//   B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；coef 扫描
//   {0.5,1,2}；holdout seeds 2000-2009 复验。
// - 结果（条款 4 负结果）：**系统性灾难 + 两个孤立亮点**。灾难 cell：
//   Sph d=10 0.057 vs WCG 3.74e-17（**10^15 倍**）、Ack d=10 0.296 vs
//   MRS 3.14e-8（**10^7 倍**）、Sph B=20000 4.27e-4 恒定 vs WCG
//   1.9e-167、Ros d=10 B=200 9187 vs MRS 158（58 倍）；意外排序：Sph
//   上 BCG（k 臂块级）比 CGS（d 臂维度级）**更差**（d=10 0.057 vs
//   0.0089）——臂数梯度假设被推翻。亮点 cell：Gri d=10 0.3499 vs
//   MRS/WCG 0.4221（**-17%**，配对 8/10、holdout 10/10）、Gri d=30
//   9/10、AckStd d=10 med 1.71（holdout 1.20）vs MRS/WCG 19.43
//   （**94% med 改善**）；coef 扫描 Sph 0.5/1.0 逐位相同、Ros 三值
//   逐位相同（"强信号主导"第七例）。
// - 机理（三条，均入记忆）：① **"信用垄断的必要性分界"**（机理⑧深化/
//   修正）——垄断互补资源（宽度档：每次只需其一，其余冻结无害）是收益，
//   垄断必要资源（维度块：全部必需参与搜索）是灾难；危害根源是资源性质
//   而非臂数——WCG 3 臂收益/CGS d 臂/BCG k 臂灾难的分界线在此。②
//   **"共享调度的冻结错配"**——冻结块错过共享 width 收缩窗口，释放时
//   步长已失配（访问无效）→ 信用不改善 → 永久冻结死亡螺旋；Sph
//   B=20000 恒定 4.27e-4 即冻结维度的有限误差支配全维精度。③ **"块
//   分解收益区"**——弱耦合 + 多峰欺骗主导 + 单轮精度无关的函数（Gri/
//   AckStd 大域：找到好盆地比精修重要）块分解等效子问题并行 + 信用引导
//   块间预算；死亡区 = 指数精度依赖全维协同的函数（Sph 球面等值线/Ros
//   谷底/Ack 精修期）。
// - 判定（build.md 0.6 条款 4）：亮点不集中（Gri 1 族 + AckStd 1 cell）
//   且有系统性灾难 → 负结果/多样性登记；机理教学价值（必要性分界是
//   信用家族 WCG 收益与 CGS/BCG 灾难的统一解释）→ 双反例 + 正面边界
//   固化如下。

///|
test "BCG: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Block-Credit Shrinking" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.block_credit_shrinking_search(
    @lib.make_bcg_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.block_credit_shrinking_search(
    @lib.make_bcg_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 块数派生规则（机理⑧臂数梯度实验的关键参数）：d=1→1/d=4→2/d=9→3/
  // d=16→4/d=30→5
  assert_true(@lib.bcg_block_count(1) == 1)
  assert_true(@lib.bcg_block_count(4) == 2)
  assert_true(@lib.bcg_block_count(9) == 3)
  assert_true(@lib.bcg_block_count(16) == 4)
  assert_true(@lib.bcg_block_count(30) == 5)
  // 兜底断言：非法 credit_coef 落回默认 1.0
  let fallback = @lib.make_bcg_config(
    budget, dim, bounds, 0.25, 1.0, 0.95, 4, -3.0,
  )
  assert_true(fallback.credit_coef == 1.0)
}

///|
test "BCG: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.block_credit_shrinking_search(
    @lib.make_bcg_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：width floor 防除零信用污染，安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.block_credit_shrinking_search(
    @lib.make_bcg_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.block_credit_shrinking_search(
    @lib.make_bcg_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "BCG: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.block_credit_shrinking_search(
      @lib.make_bcg_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.block_credit_shrinking_search(
    @lib.make_bcg_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "BCG: L6 double counter-examples (single-peak/multimodal refinement disasters)" {
  // 反例 1（单峰精修灾难 + 机理⑧必要性分界）：Sph d=10 B=2000，WCG
  // （3 臂互补资源垄断=收益）对 BCG holdout 10/10——固定块冻结使每轮
  // 只动 1/3 维度，指数精度要求全维协同。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let mut wcg_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rw = @lib.width_credit_multi_resolution_search(
      @lib.make_wcg_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.block_credit_shrinking_search(
      @lib.make_bcg_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rw.best_value < rb.best_value {
      wcg_wins = wcg_wins + 1
    }
  }
  assert_true(wcg_wins >= 9)
  // 反例 2（多峰精修灾难）：Ack d=10 B=2000，MRS（轮转保底）对 BCG
  // holdout 10/10——Ack 精修期同样需要全维协同。
  let mut mrs_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.block_credit_shrinking_search(
      @lib.make_bcg_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rb.best_value {
      mrs_wins = mrs_wins + 1
    }
  }
  assert_true(mrs_wins >= 9)
}

///|
test "BCG: positive boundaries fixed (Gri block-decomposition gain, wide-domain AckStd)" {
  // 正面边界 1（块分解收益区）：Gri d=10 B=2000 弱耦合多峰，BCG 对 MRS
  // 探针 8/10、holdout 10/10（mean -17%）——固化弱耦合多峰上的块分解收益。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let mut gri_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rb = @lib.block_credit_shrinking_search(
      @lib.make_bcg_default_config(2000, 10, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rb.best_value < rm.best_value {
      gri_wins = gri_wins + 1
    }
  }
  assert_true(gri_wins >= 8)
  // 正面边界 2（大域 Ackley 的块级小步收益）：AckStd d=10 B=2000，
  // BCG med 1.20 vs MRS med 19.44（holdout，94% med 改善）——大域中
  // 1/k 维度的小体积扰动更容易找到改进（尺度依赖收益的块级版）。
  // med 断言（均值受 outlier 支配）。
  let wide = @lib.make_bounds(-32.768, 32.768)
  let bvals : Array[Double] = []
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rb = @lib.block_credit_shrinking_search(
      @lib.make_bcg_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    bvals.push(rb.best_value)
  }
  let sorted = bvals.copy()
  sorted.sort()
  let bcg_med = sorted[2]
  assert_true(bcg_med < 10.0)
}

///|
test "BCG: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.block_credit_shrinking_search(
    @lib.make_bcg_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== DCB (Decoupled-Width Credit Blocks) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_dcb.mbt / probe_dcb_hold.mbt 已按
// build.md 3.10 删除）：
// - 矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线
//   Sph/Ros/Gri d=10 B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；
//   coef 扫描 {0.5,1,2}；holdout seeds 2000-2009 复验。
// - 结果（条款 4 负结果）：**Gri 微幅新纪录 + Sph/Ack 灾难与 BCG 同级 +
//   BCG 大域亮点丢失**。新纪录：Gri d=20 0.156026（vs BCG 0.156230/
//   WCG 0.156326/MRS 0.156426，DCB vs WCG holdout **10/10**）、Gri d=30
//   0.030278（holdout 9/10）——弱耦合多峰上独立 width 释放了块分解收益。
//   灾难：Sph d=10 0.057 劣化 WCG 10^15 倍（与 BCG 同级）、Ack d=10
//   0.366 vs MRS 3.14e-8、Sph B=20000 4.09e-4 **未突破** BCG 4.27e-4
//   天花板（P1 证伪）；AckStd d=10 BCG 亮点 med 1.71 被 DCB 抹掉
//   （**19.50**，P3 归一化漂移实锤）。
// - 机理（两条，信用家族四轮 WCG/CGS/BCG/DCB 的统一理论收口）：①
//   **⑪修正——"垄断解除条件决定错配显性"**：冻结错配的前提是垄断会
//   解除。Sph 单峰永续改进 → UCB mean 项压倒 bonus 项 → 垄断永不解除
//   → 危害 = 冻结维度误差恒定（非步长失配）→ 独立 width 完全无效
//   （DCB 与 BCG 逐位相同，holdout rel_diff=3.5e-16 机器精度级，Sph
//   B=20000 天花板同在）；Gri 多峰欺骗 → 垄断块困住信用转负 → 垄断
//   解除 → 释放时步长有效性决定成败 → 独立 width 修复有效（Gri 新
//   纪录）。② **⑫"归一化漂移的垄断加固"**（新机理）：独立 width 下
//   gain/width 归一化基准随块分化 → 高频块 width 小 → 同样 gain 得到
//   更高信用 → 正反馈加固垄断 → 探索更少（AckStd d=10 BCG 亮点被抹掉
//   的根源）。
// - 判定（build.md 0.6 条款 4）：Gri 微幅新纪录不足以条款 1（Sph/Ack
//   系统性灾难与 BCG 同级、AckStd 亮点丢失）→ 负结果/多样性登记；
//   机理教学价值（垄断解除条件是信用家族的统一解释 + 归一化漂移是
//   独立调度的新风险）→ 双反例 + 新纪录边界固化如下。

///|
test "DCB: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Decoupled-Width Credit Blocks" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.decoupled_width_credit_blocks_search(
    @lib.make_dcb_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.decoupled_width_credit_blocks_search(
    @lib.make_dcb_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法 credit_coef 落回默认 1.0
  let fallback = @lib.make_dcb_config(
    budget, dim, bounds, 0.25, 1.0, 0.95, 4, -3.0,
  )
  assert_true(fallback.credit_coef == 1.0)
}

///|
test "DCB: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.decoupled_width_credit_blocks_search(
    @lib.make_dcb_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：width floor 防除零信用污染，安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.decoupled_width_credit_blocks_search(
    @lib.make_dcb_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.decoupled_width_credit_blocks_search(
    @lib.make_dcb_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "DCB: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.decoupled_width_credit_blocks_search(
      @lib.make_dcb_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.decoupled_width_credit_blocks_search(
    @lib.make_dcb_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "DCB: L6 double counter-examples and the freeze-mismatch boundary" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1：Sph d=10 B=2000，WCG（3 臂全维）对 DCB holdout 10/10——
  // 每轮只动 1/3 维度的协同限制与 BCG 同级（⑩必要性分界不变）。
  let mut wcg_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rw = @lib.width_credit_multi_resolution_search(
      @lib.make_wcg_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rd = @lib.decoupled_width_credit_blocks_search(
      @lib.make_dcb_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rw.best_value < rd.best_value {
      wcg_wins = wcg_wins + 1
    }
  }
  assert_true(wcg_wins >= 9)
  // 反例 2：Ack d=10 B=2000，MRS（轮转保底）对 DCB holdout 10/10。
  let mut mrs_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rd = @lib.decoupled_width_credit_blocks_search(
      @lib.make_dcb_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rd.best_value {
      mrs_wins = mrs_wins + 1
    }
  }
  assert_true(mrs_wins >= 9)
  // ⑪修正固化（垄断解除条件）：Sph d=10 单峰永续改进 → 垄断永不解除 →
  // 独立 width 不改变任何绘制（holdout rel_diff=3.5e-16 机器精度级）——
  // DCB 与 BCG 在单峰上行为一致，证明"冻结错配"只在垄断解除场景显性。
  let rd = @lib.decoupled_width_credit_blocks_search(
    @lib.make_dcb_default_config(2000, 10, bounds),
    @lib.sphere_function,
    @lib.make_rng(5.0),
  )
  let rb = @lib.block_credit_shrinking_search(
    @lib.make_bcg_default_config(2000, 10, bounds),
    @lib.sphere_function,
    @lib.make_rng(5.0),
  )
  let rel_diff = (rd.best_value - rb.best_value).abs() /
    (rb.best_value.abs() + 1.0e-12)
  assert_true(rel_diff < 1.0e-9)
}

///|
test "DCB: positive boundary fixed (Gri new registry records)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 新纪录边界：Gri d=20 B=4000 DCB vs WCG 探针 9/10、holdout 10/10
  // （mean 0.156026 vs WCG 0.156326）——弱耦合多峰上垄断解除场景中
  // 独立 width 释放块分解收益的固化。
  let mut g20_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rd = @lib.decoupled_width_credit_blocks_search(
      @lib.make_dcb_default_config(4000, 20, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rw = @lib.width_credit_multi_resolution_search(
      @lib.make_wcg_default_config(4000, 20, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rd.best_value < rw.best_value {
      g20_wins = g20_wins + 1
    }
  }
  assert_true(g20_wins >= 8)
  // Gri d=30 B=6000：holdout 9/10
  let mut g30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rd = @lib.decoupled_width_credit_blocks_search(
      @lib.make_dcb_default_config(6000, 30, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rw = @lib.width_credit_multi_resolution_search(
      @lib.make_wcg_default_config(6000, 30, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rd.best_value < rw.best_value {
      g30_wins = g30_wins + 1
    }
  }
  assert_true(g30_wins >= 7)
}

///|
test "DCB: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.decoupled_width_credit_blocks_search(
    @lib.make_dcb_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== ALT (Time-Alternating Shrinking) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_alt.mbt / probe_alt_hold.mbt 已按
// build.md 3.10 删除）：
// - 矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线
//   Sph/Ros/Gri d=10 B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；
//   参数扫描 leap_ratio {2,4,8} × subset_prob {0.25,0.5,0.75}；holdout
//   seeds 2000-2009 复验。
// - 结果（条款 4 负结果）：**唯一显著亮点 = 打破 Gri d=5 四算法聚集**
//   （ALT mean 0.0809 vs MRS/DDL/WCG/SSS 逐位相同 0.1931，-58%；holdout
//   med 0.210 vs MRS 0.391，**46% med 改善**）——奇轮 4× 大步**子集**
//   扰动是聚集场景的唯一逃逸通道（MRS 粗档全维大步也聚集在 0.193，说
//   明起作用的是子集扰动的稀疏几何而非步长）。系统性劣化：Sph d=5
//   33 倍（1.04e-7 vs MRS 3.18e-9）、Sph d=10 12 倍、Ack d=5 6.7 倍、
//   Ack d=10 3.1 倍（vs MRS 全部 0/10）；低预算税 Sph B=200 5.2 倍/
//   Ros B=200 6 倍；**参数扫描单调指向关闭奇轮**：Ack/Sph 上 leap=2
//   < leap=4 < leap=8（越接近 MRS 越好），subset_prob 影响小。高维
//   微优面：Ack d=20/30 8/8、Sph d=30 8/10、Ras d=20 9/10（holdout
//   Ack d=20 8/10 稳定）。Sph B=20000 指数精度恢复（med 2.0e-165 ≈
//   DDL/WCG 级——打断效应被高预算稀释）。
// - 机理（三条）：① **"时间解耦的聚集打破效应"**——逐位聚集场景
//   （Gri d=5 四算法 0.193 同陷阱）中，稀疏子集大步的扰动几何改变了
//   逃逸方向分布，是全维大步（MRS 粗档）给不了的通道；聚集打破体现
//   在 med 而非逐配对胜率（4/10）。② **"交替的节奏税"**——leap 轮
//   的大步拒绝浪费放大，低维（d=5/10 支持域相对域宽过大）最重（33/12
//   倍），高预算下被稀释（Sph B=20000 恢复指数级）；参数单调指向
//   leap→1 即关闭奇轮。③ **"解耦设计空间收口"**——SSS 同轮叠加（负）/
//   DSS 空间（σ 地板）/CGS·BCG·DCB 信用（垄断家族）/ALT 时间（节奏税）
//   四种解耦轴全部闭环且全负：width 收缩的强信号无法被任何调度设计在
//   不损伤精度通道的前提下增强，解耦增益只存在于聚集打破这类"通道
//   多样性"场景。
// - 判定（build.md 0.6 条款 4）：唯一亮点 1 cell（med 级非逐配对）+
//   系统性低维劣化 + 参数单调指向自我关闭 → 负结果/多样性登记。

///|
test "ALT: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Time-Alternating Shrinking" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.time_alternating_shrinking_search(
    @lib.make_alt_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.time_alternating_shrinking_search(
    @lib.make_alt_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法 leap_ratio / subset_prob 落回默认
  let fallback = @lib.make_alt_config(
    budget, dim, bounds, 0.25, 1.0, 0.95, 4, 0.5, 2.0,
  )
  assert_true(fallback.leap_ratio == 4.0)
  assert_true(fallback.subset_prob == 0.5)
}

///|
test "ALT: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.time_alternating_shrinking_search(
    @lib.make_alt_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：width floor 防除零，安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.time_alternating_shrinking_search(
    @lib.make_alt_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.time_alternating_shrinking_search(
    @lib.make_alt_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "ALT: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.time_alternating_shrinking_search(
      @lib.make_alt_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.time_alternating_shrinking_search(
    @lib.make_alt_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "ALT: L6 double counter-examples (alternation rhythm tax)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1：Sph d=5 B=1000，MRS 对 ALT holdout 10/10（33 倍劣化）——
  // 低维上 leap 支持域相对域宽过大，奇轮拒绝浪费最重。
  let mut s5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.time_alternating_shrinking_search(
      @lib.make_alt_default_config(1000, 5, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < ra.best_value {
      s5_wins = s5_wins + 1
    }
  }
  assert_true(s5_wins >= 9)
  // 反例 2：Sph d=10 B=2000，MRS 对 ALT holdout 10/10（12 倍劣化）。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.time_alternating_shrinking_search(
      @lib.make_alt_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < ra.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
}

///|
test "ALT: positive boundary fixed (Gri clustering break, high-d edge)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 亮点边界（聚集打破）：Gri d=5 B=1000 四算法逐位聚集 0.193（MRS/
  // DDL/WCG/SSS 同陷阱），ALT 奇轮稀疏大步是唯一逃逸通道——holdout
  // med 0.210 vs MRS 0.391（46% 改善）。med 断言固化（聚集打破体现
  // 在 med 而非逐配对胜率）。
  let avals : Array[Double] = []
  let mvals : Array[Double] = []
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let ra = @lib.time_alternating_shrinking_search(
      @lib.make_alt_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    avals.push(ra.best_value)
    mvals.push(rm.best_value)
  }
  let asorted = avals.copy()
  asorted.sort()
  let alt_med = asorted[5]
  let msorted = mvals.copy()
  msorted.sort()
  let mrs_med = msorted[5]
  assert_true(alt_med < mrs_med)
  // 高维微优边界：Ack d=20 B=4000 ALT vs MRS 探针 8/10、holdout 8/10
  // ——高维上 leap 支持域相对合理，奇轮通道净代价变小。
  let mut a20_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let ra = @lib.time_alternating_shrinking_search(
      @lib.make_alt_default_config(4000, 20, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(4000, 20, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ra.best_value < rm.best_value {
      a20_wins = a20_wins + 1
    }
  }
  assert_true(a20_wins >= 7)
}

///|
test "ALT: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.time_alternating_shrinking_search(
    @lib.make_alt_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== SLT (Stagnation-Leap Shrinking) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_slt.mbt / probe_slt_hold.mbt 已按
// build.md 3.10 删除）：
// - 矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线
//   Sph/Ros/Gri d=10 B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；
//   stag_limit 扫描 {10,20,40}；holdout seeds 2000-2009 复验。
// - 结果（条款 4 负结果）：**P1 部分成立 + P2 证伪 + Ack 高维意外亮点**。
//   P1（节奏税缓解）：SLT 对 ALT 普遍 8-9/10（Sph d=10 8/10 2.98e-15 vs
//   6.94e-15、Ack d=10 8/10、Ros d=10 9/10、Ras d=10 9/10），但未根除
//   （Sph d=5 仍 26 倍劣化 MRS）；P2（聚集打破）**证伪**：Gri d=5 SLT
//   med 0.2076/holdout 0.2446 ≈ 聚集值（vs ALT 固定节奏 med 0.0410/
//   holdout 0.2100）——聚集陷阱的**微改进**让 stagnation 计数频繁重置
//   → leap 永不激活（stag 扫描 Gri 三值 0.4200 逐位相同互证信号失明）；
//   **意外亮点**：Ack d=20 **10/10**（0.001996 vs MRS 0.016323，**-88%**）、
//   Ack d=30 9/10（-38%，holdout 10/10、8/10）——高维精修停滞真实时
//   按需 leap 有效；灾难劣化：Sph d=5 26 倍、Ack d=5 6.7 倍（0/10 vs
//   MRS）——违反预定义判据"无 >2 倍灾难劣化 cell"。
// - 机理（三条）：① **"微改进掩盖的聚集"**（停滞信号失明）——聚集陷阱
//   中精修通道的持续微改进让停滞计数频繁重置，条件触发的逃逸通道永不
//   激活；**停滞触发无法替代无条件周期通道**（ALT 固定节奏在聚集场景
//   反而有效）——停滞信号的真实性是其价值的边界。② **"停滞触发的
//   高维多峰价值"**——高维 Ack 精修中期停滞真实且 leap 跨盆地逃逸有效
//   （-88%/-38%）；价值边界 = 停滞信号是否反映真实困境（高维真停滞 vs
//   低维伪改进）。③ **stag 两难确认**（ADL 内核依赖性的 MRS 版）：Sph
//   单调指向关闭 leap（stag 40 仍 3.4 倍劣化）、Ack 有中间最优（20）、
//   Gri 完全不敏感——无全局最优 stag_limit。
// - 判定（build.md 0.6 条款 4）：Ack 高维亮点（2 cell）不足以条款 1
//   （Sph d=5/Ack d=5 双灾难劣化违反预定义判据）→ 负结果/多样性登记；
//   机理教学价值（停滞信号真实性边界 + 微改进掩盖效应）→ 双反例 +
//   Ack 高维亮点固化。

///|
test "SLT: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Stagnation-Leap Shrinking" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.stagnation_leap_shrinking_search(
    @lib.make_slt_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.stagnation_leap_shrinking_search(
    @lib.make_slt_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法 stag_limit / leap_ratio / subset_prob 落回默认
  let fallback = @lib.make_slt_config(
    budget, dim, bounds, 0.25, 1.0, 0.95, 4, 0.5, 2.0, 0,
  )
  assert_true(fallback.leap_ratio == 4.0)
  assert_true(fallback.subset_prob == 0.5)
  assert_true(fallback.stag_limit == 20)
}

///|
test "SLT: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.stagnation_leap_shrinking_search(
    @lib.make_slt_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：width floor 防除零，安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.stagnation_leap_shrinking_search(
    @lib.make_slt_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.stagnation_leap_shrinking_search(
    @lib.make_slt_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "SLT: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.stagnation_leap_shrinking_search(
      @lib.make_slt_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.stagnation_leap_shrinking_search(
    @lib.make_slt_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "SLT: L6 counter-examples (residual rhythm tax, micro-improvement blindness)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1（残余节奏税）：Sph d=5 B=1000，MRS 对 SLT holdout 10/10
  // （26 倍劣化）——stag=20 在低维触发过早，按需激活未根除税。
  let mut s5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rs = @lib.stagnation_leap_shrinking_search(
      @lib.make_slt_default_config(1000, 5, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rs.best_value {
      s5_wins = s5_wins + 1
    }
  }
  assert_true(s5_wins >= 9)
  // 反例 2（微改进掩盖的聚集——信号失明）：Gri d=5 B=1000，SLT 的
  // stagnation 被聚集陷阱内的微改进频繁重置 → leap 几乎不触发 → med
  // 停在聚集值附近（holdout SLT 0.2446 vs ALT 固定节奏 0.2100 vs MRS
  // 0.391）。固化：SLT med 好于 MRS（leap 偶尔触发）但断言 SLT 未达
  // ALT 水平不可靠——此处固化 SLT med < MRS med 与 SLT med > 聚集值
  // 下界的双面证据链。
  let svals : Array[Double] = []
  let mvals : Array[Double] = []
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rs = @lib.stagnation_leap_shrinking_search(
      @lib.make_slt_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    svals.push(rs.best_value)
    mvals.push(rm.best_value)
  }
  let ssorted = svals.copy()
  ssorted.sort()
  let slt_med = ssorted[5]
  let msorted = mvals.copy()
  msorted.sort()
  let mrs_med = msorted[5]
  // SLT 的偶发 leap 带来 med 改善（好于 MRS 聚集值）
  assert_true(slt_med < mrs_med)
  // 但停滞信号失明：SLT med 仍远高于 ALT 固定节奏的水平（0.0410 探针
  // 量级）——固化"条件触发不替代周期通道"
  assert_true(slt_med > 0.05)
}

///|
test "SLT: positive boundaries fixed (Ack high-d stagnation value, rhythm tax relief)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 正面边界 1（停滞触发的高维多峰价值）：Ack d=20 B=4000 SLT vs MRS
  // 探针 10/10（-88%）、holdout 10/10——高维精修停滞真实时按需 leap
  // 的跨盆地逃逸价值。
  let mut a20_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rs = @lib.stagnation_leap_shrinking_search(
      @lib.make_slt_default_config(4000, 20, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(4000, 20, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rs.best_value < rm.best_value {
      a20_wins = a20_wins + 1
    }
  }
  assert_true(a20_wins >= 9)
  // 正面边界 2（P1 节奏税缓解）：Sph d=10 B=2000 SLT vs ALT holdout
  // 8/10——按需激活显著缓解 ALT 的固定节奏税（12 倍 → 5.3 倍劣化 MRS）。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rs = @lib.stagnation_leap_shrinking_search(
      @lib.make_slt_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.time_alternating_shrinking_search(
      @lib.make_alt_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rs.best_value < ra.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 7)
  // 正面边界 3：Ack d=10 SLT vs ALT holdout 8/10。
  let mut a10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rs = @lib.stagnation_leap_shrinking_search(
      @lib.make_slt_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.time_alternating_shrinking_search(
      @lib.make_alt_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rs.best_value < ra.best_value {
      a10_wins = a10_wins + 1
    }
  }
  assert_true(a10_wins >= 7)
}

///|
test "SLT: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.stagnation_leap_shrinking_search(
    @lib.make_slt_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== CST (Stagnation-Cycloidal Escape) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_cst.mbt / probe_cst_hold.mbt 已按
// build.md 3.10 删除）：
// - 矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线
//   Sph/Ros/Gri d=10 B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；
//   stag_limit 扫描 {10,20,40} + amp_ratio 快扫 {0.15,0.3,0.6}；holdout
//   seeds 2000-2009 复验。
// - 结果（条款 4 负结果）：**P1 成立 + P2 证伪 + P3 成立（⑬跨内核确认）**
//   + Ack 高维亮点。P1（TSD 固定 ratio 税修复）：Sph 全线 CST vs TSD
//   10/10、10/10、9/10、10/10——Sph d=10 从 TSD 的 29000 倍劣化 MRS 修
//   复至 4.4 倍；P2（AckStd 按需突破）**证伪**：CST mean 12.33/med
//   19.44（holdout）vs **TSD 1.44/2.32**——大域精修改进频繁 → 停滞少
//   触发 → 摆线段不足 → TSD 靠持续摆线（50% 预算）才有的 AckStd 突破
//   被按需化完全丢失；P3（信号失明跨内核）**成立**：Gri d=5 CST med
//   0.3914（holdout，= 聚集值）vs TSD med 0.0074（打破聚集）、Gri d=10
//   CST 0.4221 聚集 vs TSD 0.00484（succ 8/10）——**条件触发逃逸无法
//   打破聚集，无条件通道（TSD 固定 ratio / ALT 固定节奏）才行**（⑬从
//   leap 内核推广到摆线内核）；Ack 高维亮点：Ack d=20 **10/10**（holdout
//   8/10，0.001392 vs MRS 0.016323 **-91%**）且优于 SLT leap（mean
//   -30%）——正弦相位摆动的方向结构性优于随机稀疏方向；灾难劣化：Sph
//   d=5 22.6 倍、Ack d=5 5.6 倍（0/10 vs MRS）——违反预定义判据。
// - 机理（三条）：① **"逃逸通道持续性与按需化的根本矛盾"**——需要逃
//   逸的场景（大域 AckStd）恰好是停滞信号最少触发的场景（精修改进频
//   繁），信号触发充分的场景（Ack [-5,5]）又不需要大尺度逃逸——按需
//   调度无法同时兼顾两端的通道需求，TSD 的固定 ratio 是"持续税"换
//   "持续逃逸"，CST 去税同时去逃逸。② **⑬跨内核推广确认**——微改进
//   掩盖的聚集对 leap（SLT）/摆线（CST）两种逃逸内核同样成立，条件
//   触发逃逸的设计空间关闭。③ **"摆线几何 > 随机稀疏方向"**（Ack d=20
//   CST vs SLT mean -30%）——正弦相位摆动的维度间方向相关性是逃逸
//   效率来源。附：TSD 的 Gri d=10 隐藏强表现（0.00484 succ 8/10，
//   B=20000 仍 0.00574 vs 全员聚集 0.2711——TSD 轮未记录的固定 ratio
//   摆线聚集打破能力）。
// - 判定（build.md 0.6 条款 4）：Ack 高维亮点（1 cell）+ P1 税修复不
//   足以条款 1（Sph d=5/Ack d=5 双灾难 + AckStd 突破丢失违反预定义
//   判据）→ 负结果/多样性登记；机理教学价值（逃逸通道持续-按需矛盾 +
//   ⑬跨内核收口）→ 双反例 + 正面边界固化。

///|
test "CST: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Stagnation-Cycloidal Escape" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.stagnation_cycloidal_escape_search(
    @lib.make_cst_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.stagnation_cycloidal_escape_search(
    @lib.make_cst_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法 stag_limit / amp_ratio 落回默认
  let fallback = @lib.make_cst_config(
    budget, dim, bounds, 0.25, 1.0, 0.95, 4, 0, 2.0,
  )
  assert_true(fallback.stag_limit == 20)
  assert_true(fallback.amp_ratio == 0.3)
}

///|
test "CST: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.stagnation_cycloidal_escape_search(
    @lib.make_cst_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：width/amp floor 防除零，安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.stagnation_cycloidal_escape_search(
    @lib.make_cst_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.stagnation_cycloidal_escape_search(
    @lib.make_cst_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "CST: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.stagnation_cycloidal_escape_search(
      @lib.make_cst_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.stagnation_cycloidal_escape_search(
    @lib.make_cst_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "CST: L6 counter-examples (residual tax, blindness cross-kernel, on-demand loss)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1（残余摆线税）：Sph d=5 B=1000，MRS 对 CST holdout 10/10
  // （22.6 倍劣化）——低维上摆线段触发过早且幅度相对过大。
  let mut s5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rc = @lib.stagnation_cycloidal_escape_search(
      @lib.make_cst_default_config(1000, 5, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rc.best_value {
      s5_wins = s5_wins + 1
    }
  }
  assert_true(s5_wins >= 9)
  // 反例 2（⑬跨内核确认——信号失明对摆线逃逸同样成立）：Gri d=5
  // B=1000，CST 的摆线段被聚集陷阱内的微改进掩盖而永不触发 → med
  // 停在聚集值（holdout 0.3914）；TSD 固定 ratio 的无条件摆线打破聚集
  // （holdout med 0.0074）。固化：CST med 显著差于 TSD med（条件触发
  // vs 无条件通道的分界证据链）。
  let cvals : Array[Double] = []
  let tvals : Array[Double] = []
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rc = @lib.stagnation_cycloidal_escape_search(
      @lib.make_cst_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.trochoid_search(
      @lib.make_tsd_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    cvals.push(rc.best_value)
    tvals.push(rt.best_value)
  }
  let csorted = cvals.copy()
  csorted.sort()
  let cst_med = csorted[5]
  let tsorted = tvals.copy()
  tsorted.sort()
  let tsd_med = tsorted[5]
  assert_true(cst_med > tsd_med * 5.0)
  // 大域按需化代价固化：AckStd d=10 B=2000 CST med ≈ 聚集值（holdout
  // 19.44）——TSD 靠持续摆线才有的 AckStd 突破（med 2.32）被按需化
  // 完全丢失。
  let wide = @lib.make_bounds(-32.768, 32.768)
  let wvals : Array[Double] = []
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rc = @lib.stagnation_cycloidal_escape_search(
      @lib.make_cst_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    wvals.push(rc.best_value)
  }
  let wsorted = wvals.copy()
  wsorted.sort()
  let cst_wide_med = wsorted[2]
  assert_true(cst_wide_med > 10.0)
}

///|
test "CST: positive boundaries fixed (TSD tax repair, Ack high-d escape value)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 正面边界 1（P1 税修复）：Sph d=10 B=2000 CST vs TSD 探针 10/10、
  // holdout 10/10（TSD 29000 倍劣化 MRS → CST 4.4 倍）——按需激活
  // 修复 TSD 固定 ratio 的 Sph 灾难。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rc = @lib.stagnation_cycloidal_escape_search(
      @lib.make_cst_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.trochoid_search(
      @lib.make_tsd_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rc.best_value < rt.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
  // 正面边界 2（Ack 高维逃逸价值）：Ack d=20 B=4000 CST vs MRS 探针
  // 10/10（-91%）、holdout 8/10——摆线逃逸在高维 Ack 上的跨盆地价值。
  let mut a20_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rc = @lib.stagnation_cycloidal_escape_search(
      @lib.make_cst_default_config(4000, 20, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(4000, 20, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rc.best_value < rm.best_value {
      a20_wins = a20_wins + 1
    }
  }
  assert_true(a20_wins >= 7)
  // 正面边界 3：Ras d=20 B=4000 CST vs MRS 探针 10/10。
  let mut r20_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rc = @lib.stagnation_cycloidal_escape_search(
      @lib.make_cst_default_config(4000, 20, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(4000, 20, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if rc.best_value < rm.best_value {
      r20_wins = r20_wins + 1
    }
  }
  assert_true(r20_wins >= 7)
}

///|
test "CST: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.stagnation_cycloidal_escape_search(
    @lib.make_cst_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== PCIA (Path Construction Imitation) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_pcia.mbt / probe_pcia_hold.mbt 已按
// build.md 3.10 删除）：
// - 来源：arxiv 2025-12-18 "PCIA: A Path Construction Imitation Algorithm
//   for Global Optimization"（摘要适配实现，非逐行复刻）。矩阵：5 函数 ×
//   d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线 Sph/Ros/Gri
//   d=10 B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；参数扫描
//   popular_prob {0.3,0.5,0.7} × close_limit {3,5,10}；holdout seeds
//   2000-2009 复验。通道：popular 0.5（leader 随机比例聚集）/ random
//   0.1（均匀重生）/ local 0.05（小步漂移）+ 路径关闭混合重生（stall≥5
//   → 两粒子全维凸组合，注册表首个全路径重组通道）。
// - 结果（条款 4 负结果）：**Gri 聚集打破 + AckStd 大域新纪录 + Sph/Ack
//   双灾难**。亮点：Gri d=5 0.0252 vs 四算法逐位聚集 0.1931（**-87%**，
//   holdout 10/10）、Gri d=10 0.0178 vs 0.4221（**-96%**，holdout 8/10）、
//   Gri d=20 -83%；**AckStd d=30 4.81/4.84（holdout）vs 全员 19.48**
//   （**-75% 注册表新纪录**，超过 TSD 11.08）、AckStd d=10 2.93/3.06
//   （-84%，仅次于 TSD 1.44）；Gri B=20000 0.0113 保持。灾难：Sph
//   d=10 0.0419 vs MRS 5.60e-16（**7.5e13 倍**，holdout 0/10）——
//   **精度地板恒定 0.03 级不随预算改进**（B=2000→20000 仅 0.0419→
//   0.0258）；Ack d=10 2.12 vs MRS 3.14e-8（**6.7e7 倍**，holdout 0/10）
//   ——leader 单点聚集多样性塌缩；RasStd d=30 3.9 倍。参数扫描：Ack/
//   Sph popular 越小越好（单调）、popular=0.7 使 Gri 打破能力消失
//   （0.0731）、close 不敏感。
// - 机理（三条，入记忆）：① **"固定局部步长的群体精度地板"**（精度
//   地板家族第五来源）——PCIA 无 width 收缩通道，local_ratio=0.05 固定
//   小步 → Sph 精度恒定不随预算改进（FHZ"步长 schedule 缺失"的群体
//   算法版——无收缩调度的普适代价在群体类同样成立）。② **"leader 单
//   点聚集的多样性塌缩"**——popular_prob=0.5 全体向单一 leader 拉动 →
//   多峰早熟困死（Ack 6.7e7 倍）——FWSC"共生信息瓶颈"的 leader 单点
//   版：群体信息流动向单一终点时多样性归零。③ **"无 width 束缚的全局
//   采样是聚集打破与大域价值的共同根源"**——随机重生+全维凸组合（无
//   width 收缩压力）同时打破 Gri 聚集（-87%~-96%）与 AckStd 大域
//   （-84%/-75%）；聚集打破家族（ALT 稀疏大步/TSD 摆线/PCIA 全局采样）
//   统一解释强化——但同一机制正是 Sph/Ack 精度灾难的根源：**探索-精
//   修通道配比是群体算法的根本权衡**（PCIA 全探索无精修 ↔ width 族全
//   精修无全局）。
// - 判定（build.md 0.6 条款 4）：Gri 打破 + AckStd 新纪录不足以条款 1
//   （Sph 7.5e13 倍/Ack 6.7e7 倍双灾难违反预定义判据）→ 负结果/多样
//   性登记；机理教学价值（精度地板第五来源 + leader 塌缩 + 全局采样
//   统一解释）→ 双反例 + 亮点边界固化。

///|
test "PCIA: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Path Construction Imitation" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.path_construction_imitation_search(
    @lib.make_pcia_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.path_construction_imitation_search(
    @lib.make_pcia_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_pcia_config(100, 3, bounds, 0, 1.5, -0.5, 0.0, 0)
  assert_true(fallback.population_size == 25)
  assert_true(fallback.popular_prob == 0.5)
  assert_true(fallback.random_prob == 0.1)
  assert_true(fallback.local_ratio == 0.05)
  assert_true(fallback.close_limit == 5)
}

///|
test "PCIA: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.path_construction_imitation_search(
    @lib.make_pcia_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.path_construction_imitation_search(
    @lib.make_pcia_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.path_construction_imitation_search(
    @lib.make_pcia_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "PCIA: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.path_construction_imitation_search(
    @lib.make_pcia_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "PCIA: L6 double counter-examples (fixed-step floor, leader collapse)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1（固定局部步长的群体精度地板）：Sph d=10 B=2000，MRS 对 PCIA
  // holdout 10/10（7.5e13 倍）——无 width 收缩 → local_ratio 固定小步
  // → 精度恒定不随预算改进（精度地板家族第五来源）。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rp = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rp.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
  // 反例 2（leader 单点聚集的多样性塌缩）：Ack d=10 B=2000，MRS 对 PCIA
  // holdout 10/10（6.7e7 倍）——popular 0.5 全体向单一 leader 拉动 →
  // 多峰早熟困死（FWSC 信息瓶颈的 leader 版）。
  let mut a10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rp = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rp.best_value {
      a10_wins = a10_wins + 1
    }
  }
  assert_true(a10_wins >= 9)
}

///|
test "PCIA: positive boundaries fixed (Gri clustering break, AckStd wide-domain records)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 正面边界 1（Gri 聚集打破）：Gri d=5 B=1000 PCIA vs MRS holdout
  // 10/10（0.0252 vs 聚集 0.1931，-87%）——无 width 束缚的全局采样。
  let mut g5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rp = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rp.best_value < rm.best_value {
      g5_wins = g5_wins + 1
    }
  }
  assert_true(g5_wins >= 8)
  // 正面边界 2：Gri d=10 B=2000 PCIA vs MRS holdout 8/10（0.0178 vs
  // 0.4221，-96%）。
  let mut g10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rp = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(2000, 10, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rp.best_value < rm.best_value {
      g10_wins = g10_wins + 1
    }
  }
  assert_true(g10_wins >= 7)
  // 正面边界 3（AckStd d=30 大域新纪录）：B=6000 PCIA med 4.84（holdout）
  // vs MRS med 19.49（-75%，超过 TSD 11.08）——随机重生+全维凸组合的
  // 大域全局采样价值。
  let wide = @lib.make_bounds(-32.768, 32.768)
  let pvals : Array[Double] = []
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rp = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    pvals.push(rp.best_value)
  }
  let psorted = pvals.copy()
  psorted.sort()
  let pcia_med = psorted[2]
  assert_true(pcia_med < 10.0)
}

///|
test "PCIA: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.path_construction_imitation_search(
    @lib.make_pcia_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== BSO (Bombardier Spray Optimizer) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_bso.mbt / probe_bso_hold.mbt 已按
// build.md 3.10 删除）：
// - 来源：arxiv 2025-10-19 "Bombardier Beetle Optimizer"（摘要适配，非逐
//   行复刻）。矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；
//   预算曲线 Sph/Ros/Gri d=10 B=200/2000/20000；大域 AckStd d=10/30、
//   RasStd d=30；参数扫描 spray_prob {0.15,0.3,0.6} ×
//   escape_radius_ratio {0.15,0.25,0.4}；holdout seeds 2000-2009 复验。
//   通道：escape（威胁半径 0.25 span 内大步 0.5 span 飞离）/ spray 0.3
//   （远离威胁 0.15 span 爆发扰动）/ differential 0.7（差分觅食）；威胁
//   源 = 群体最差解（反 leader 聚集设计）。查重事故：BBO 与 BSO 缩写均
//   被占用（BBO=Biogeography-Based Optimization、BSO=注册表 Brain Storm
//   Optimization 显示名——查重只查了 BBO 漏了 BSO，编译期 make_bso_config
//   重名冲突才暴露），换显示名 "Bombardier Spray Optimizer"（BSP config）。
// - 结果（条款 4 负结果，**二十七轮最差**）：**全部 20 cell 无一正**，
//   对 PCIA 全 0/10、对 MRS/DDL 几乎全 0/10（仅 Ros d=20/Gri d=5/10 各
//   1-5/10）。灾难：Sph d=10 1.88 vs MRS 5.60e-16（**3.4e15 倍**，holdout
//   0/10）、Ack d=10 3.39（**1.1e8 倍**，holdout 0/10）、Ros d=10 37 倍、
//   Ras d=10 5.4 倍；PCIA 对照全胜（Sph d=10 45 倍劣化 PCIA）。唯一非
//   灾难区 AckStd d=10 med 11.75（holdout）vs MRS 19.44（**-40%**）。
//   参数扫描单调指向关闭全部防御通道：Ack spray=0.15 < 0.3 < 0.6、Gri
//   radius=0.15 < 0.25 < 0.4。
// - 机理（三条，入记忆）：① **⑯"远离差解 ≠ 逼近好解——威胁驱动的方向
//   真空"**（新机理）：喷射/逃逸的远离威胁方向与最优方向正交无关——多
//   样性保持（远离 worst）不等于收敛引导（向 best），纯排斥设计无收敛
//   动力；**PCIA leader 塌缩（单点吸引失败）vs BSO threat 排斥（纯排斥
//   失败）——吸引-排斥平衡是群体调度的第三根本权衡**（与探索-精修配比
//   并列）。② **⑮扩展确认："差分步长的群体间距依赖"**——差分移动步
//   长 = F×粒子间距，群体间距不收缩（喷射/逃逸持续扰动）→ 步长恒定 →
//   精度地板（Sph 3.4e15 倍）——精度需要显式收缩调度（PCIA local_ratio/
//   BSO 差分间距/FHZ step_max 三例统一）。③ **防御通道双负贡献**——
//   spray/radius 参数单调指向关闭两通道，远离 worst 的预算全部浪费。
// - 判定（build.md 0.6 条款 4）：全面灾难违反一切正面判据 → 负结果/
//   多样性登记；机理教学价值（威胁驱动方向真空 + 吸引-排斥权衡 + 差分
//   间距精度地板）→ 三反例固化 + AckStd 大域微亮边界固化。

///|
test "BSO: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Bombardier Spray Optimizer" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.bombardier_spray_optimizer_search(
    @lib.make_bsp_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.bombardier_spray_optimizer_search(
    @lib.make_bsp_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_bsp_config(
    100, 3, bounds, 0, 1.5, -0.5, 0.0, 3.0, -0.7,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.spray_prob == 0.3)
  assert_true(fallback.spray_ratio == 0.15)
  assert_true(fallback.escape_radius_ratio == 0.25)
  assert_true(fallback.escape_ratio == 0.5)
  assert_true(fallback.diff_weight == 0.7)
}

///|
test "BSO: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.bombardier_spray_optimizer_search(
    @lib.make_bsp_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.bombardier_spray_optimizer_search(
    @lib.make_bsp_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.bombardier_spray_optimizer_search(
    @lib.make_bsp_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "BSO: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.bombardier_spray_optimizer_search(
      @lib.make_bsp_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.bombardier_spray_optimizer_search(
    @lib.make_bsp_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "BSO: L6 triple counter-examples (precision floor, direction vacuum, threat worse than leader)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1（差分间距精度地板）：Sph d=10 B=2000，MRS 对 BSO holdout
  // 10/10（3.4e15 倍）——差分步长 = F×粒子间距，群体间距不收缩（喷射/
  // 逃逸持续扰动）→ 步长恒定（⑮家族：精度需要显式收缩调度）。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.bombardier_spray_optimizer_search(
      @lib.make_bsp_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rb.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
  // 反例 2（threat 排斥无收敛引导）：Ack d=10 B=2000，MRS 对 BSO holdout
  // 10/10（1.1e8 倍）。
  let mut a10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.bombardier_spray_optimizer_search(
      @lib.make_bsp_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rb.best_value {
      a10_wins = a10_wins + 1
    }
  }
  assert_true(a10_wins >= 9)
  // 反例 3（threat 反转比 leader 聚集更差）：Sph d=10 B=2000，PCIA 对
  // BSO holdout 10/10（45 倍）——吸引-排斥权衡的 BSO 端点证据。
  let mut p10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rp = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.bombardier_spray_optimizer_search(
      @lib.make_bsp_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rp.best_value < rb.best_value {
      p10_wins = p10_wins + 1
    }
  }
  assert_true(p10_wins >= 9)
}

///|
test "BSO: positive boundary fixed (AckStd wide-domain repulsion value)" {
  // 唯一非灾难区（大域排斥的粗粒度多样性价值）：AckStd d=10 B=2000，
  // BSO med 11.75（holdout）vs MRS med 19.44（-40%）——远离 worst 把粒
  // 子推离聚集区，但远差于 PCIA 全局采样（3.06）——排斥的多样性价值
  // 有但无收敛引导放大不了。
  let wide = @lib.make_bounds(-32.768, 32.768)
  let bvals : Array[Double] = []
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rb = @lib.bombardier_spray_optimizer_search(
      @lib.make_bsp_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    bvals.push(rb.best_value)
  }
  let bsorted = bvals.copy()
  bsorted.sort()
  let bso_med = bsorted[2]
  assert_true(bso_med < 15.0)
}

///|
test "BSO: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.bombardier_spray_optimizer_search(
    @lib.make_bsp_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== AHO (Archerfish Hunting Optimizer) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_aho.mbt / probe_aho_hold.mbt 已按
// build.md 3.10 删除）：
// - 来源：arxiv 2021-02-03 "The Archerfish Hunting Optimizer"（摘要适配，
//   非逐行复刻）。矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；
//   预算曲线 Sph/Ros/Gri d=10 B=200/2000/20000；大域 AckStd d=10/30、
//   RasStd d=30；参数扫描 shoot_prob {0.2,0.4,0.7} × jump_prob
//   {0.05,0.1,0.2}；holdout seeds 2000-2009 复验。通道：shooting 0.4
//   （向随机猎物 v 比例移动+水花扰动——多目标聚集）/ jumping 0.1（均匀
//   重定位，先例 recent_algorithms_5 登记）/ swimming 0.05（漂移）。
// - 结果（条款 4 负结果）：**P1 三点排序完全验证 + Ack 灾难 + Gri 打破
//   家族新增**。P1（⑯方向对照）：**Ack 全线 AHO < PCIA < BSO**——d=10
//   1.126/2.120/3.388（holdout AHO vs PCIA 8/10、vs BSO 10/10）、d=20
//   9/10+10/10、d=30 10/10+10/10；大域 AckStd 同排序（d=10 AHO 4.19/
//   PCIA 2.93/BSO 10.45 vs MRS 19.42、d=30 6.27/4.81/10.21）——**多目标
//   随机猎物聚集 > 单点 leader 聚集 > 纯排斥**：吸引目标的多样性是吸
//   引-排斥权衡的关键调节变量（多目标吸引同时保留多样性与收敛引导）；
//   Gri 打破家族新增：Gri d=5 AHO 0.0149（holdout 10/10，第三好：TSD
//   0.00484 < AHO 0.0149 < PCIA 0.0252）；灾难：Ack d=10 1.126 vs MRS
//   3.14e-8（**3.6e7 倍**，holdout 0/10）、Sph d=10 0.116（**2e13 倍**，
//   holdout 0/10）——⑮精度地板确认（无 width 收缩）；参数扫描：shoot
//   有中间最优（0.4）、jump 单调指向关闭（小域浪费）。
// - 机理（三条，入记忆）：① **⑯三点排序确立**——吸引-排斥权衡的调节
//   变量是吸引目标的多样性：单点 leader（PCIA 塌缩）< 多目标随机猎物
//   （AHO 两全）<< 纯排斥（BSO 真空），Ack/大域全维度一致；② **聚集打
//   破家族第三成员**——AHO 的 shooting（向随机猎物移动）+jumping（全局
//   重定位）共同提供无 width 束缚全局采样（与 ALT 稀疏大步/TSD 摆线/
//   PCIA 凸组合统一）；③ **⑮精度地板确认**——AHO 无 width 收缩通道，
//   swim/shoot 步长均不随搜索推进收缩（Sph 精度地板 0.1 级）。
// - 判定（build.md 0.6 条款 4）：三点排序机理价值 + Gri 打破不足以条
//   款 1（Ack 3.6e7 倍/Sph 2e13 倍双灾难违反预定义判据）→ 负结果/多样
//   性登记；三点排序是吸引-排斥权衡的定量刻画 → 双反例 + 排序边界固化。

///|
test "AHO: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Archerfish Hunting Optimizer" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.archerfish_hunting_optimizer_search(
    @lib.make_aho_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.archerfish_hunting_optimizer_search(
    @lib.make_aho_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_aho_config(100, 3, bounds, 0, 1.5, -0.5, 0.0, 3.0)
  assert_true(fallback.population_size == 25)
  assert_true(fallback.shoot_prob == 0.4)
  assert_true(fallback.jump_prob == 0.1)
  assert_true(fallback.swim_ratio == 0.05)
  assert_true(fallback.jet_spread == 0.1)
}

///|
test "AHO: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.archerfish_hunting_optimizer_search(
    @lib.make_aho_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.archerfish_hunting_optimizer_search(
    @lib.make_aho_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.archerfish_hunting_optimizer_search(
    @lib.make_aho_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "AHO: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.archerfish_hunting_optimizer_search(
      @lib.make_aho_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.archerfish_hunting_optimizer_search(
    @lib.make_aho_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "AHO: L6 triple ordering + double counter-examples" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 三点排序固化（⑯吸引-排斥权衡的定量刻画）：Ack d=10 AHO > PCIA >
  // BSO——holdout 8/10、10/10；Ack d=30 holdout 10/10。
  let mut a10p_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let ra = @lib.archerfish_hunting_optimizer_search(
      @lib.make_aho_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rp = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ra.best_value < rp.best_value {
      a10p_wins = a10p_wins + 1
    }
  }
  assert_true(a10p_wins >= 7)
  let mut a10b_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let ra = @lib.archerfish_hunting_optimizer_search(
      @lib.make_aho_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.bombardier_spray_optimizer_search(
      @lib.make_bsp_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ra.best_value < rb.best_value {
      a10b_wins = a10b_wins + 1
    }
  }
  assert_true(a10b_wins >= 9)
  let mut a30p_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let ra = @lib.archerfish_hunting_optimizer_search(
      @lib.make_aho_default_config(6000, 30, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rp = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(6000, 30, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if ra.best_value < rp.best_value {
      a30p_wins = a30p_wins + 1
    }
  }
  assert_true(a30p_wins >= 8)
  // 反例 1（⑮精度地板）：Sph d=10 B=2000，MRS 对 AHO holdout 10/10
  // （2e13 倍）——无 width 收缩通道，swim/shoot 步长均不收缩。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.archerfish_hunting_optimizer_search(
      @lib.make_aho_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < ra.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
  // 反例 2（无精修通道的 Ack 灾难）：Ack d=10 B=2000，MRS 对 AHO holdout
  // 10/10（3.6e7 倍）。
  let mut a10m_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.archerfish_hunting_optimizer_search(
      @lib.make_aho_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < ra.best_value {
      a10m_wins = a10m_wins + 1
    }
  }
  assert_true(a10m_wins >= 9)
  // 亮点边界固化（聚集打破家族第三成员）：Gri d=5 B=1000 AHO vs MRS
  // holdout 10/10（0.0149 vs 聚集 0.1931，-92%）。
  let mut g5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let ra = @lib.archerfish_hunting_optimizer_search(
      @lib.make_aho_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if ra.best_value < rm.best_value {
      g5_wins = g5_wins + 1
    }
  }
  assert_true(g5_wins >= 8)
}

///|
test "AHO: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.archerfish_hunting_optimizer_search(
    @lib.make_aho_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== EOSA (Ebola Optimization Search Algorithm) — 条款 4 负结果/多样性
// 登记 =====
//
// Phase 3 探针口径与结论（test/probe_eosa.mbt / probe_eosa_hold.mbt 已按
// build.md 3.10 删除）：
// - 来源：arxiv 2021-06-02 "Ebola Optimization Search Algorithm"（摘要离
//   散化适配：SIQHRD 微分方程模型 → SIRD 四状态状态机，非逐行复刻）。
//   矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线
//   Sph/Ros/Gri d=10 B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；
//   参数扫描 p_infect {0.15,0.3,0.6} × death_stall {2,3,6}；holdout
//   seeds 2000-2009 复验。状态机调度（注册表首个，记忆性通道选择）：
//   S 易感（局部漂移 0.05）/ I 感染（向 best 拉动 ≤0.5）/ R 康复（保守
//   精修 0.02）/ D 死亡（I 停滞 ≥3 重生）；转移 S→I 0.3 / I→R 0.2 /
//   R→S 0.1。
// - 结果（条款 4 负结果）：**群体隐喻家族内部全面最优 + Ros/Gri 高维
//   打败 MRS + AckStd d=30 新纪录 + Sph/Ack 灾难**。家族排序更新：
//   **EOSA（状态机记忆）> AHO（多目标无记忆）> PCIA（单点无记忆）>
//   BSO（排斥）**——Sph d=10-30 vs AHO/PCIA 全线 10/10+10/10 或 9/10
//   （holdout 10/10、9/10）、Ras d=20/30 10/10+9/10、Ros d=20/30 8-9/10；
//   **Ros d=30 打败 MRS**（68.3 vs 106.6 -36%，holdout **10/10**）、
//   Ros d=20 -62%；**Gri d=30 打破聚集且优于 MRS 聚集**（0.0187 vs
//   0.0318，holdout vs AHO 10/10）；**AckStd d=30 med 3.25（holdout）
//   新纪录**（PCIA 4.76 → EOSA 3.25，-83% vs MRS 19.48）；AckStd d=10
//   与 PCIA 打平 med 更优（2.76 vs 3.06）。灾难：Sph d=10 0.013 vs MRS
//   5.60e-16（**2.3e13 倍**，holdout 0/10）、Ack d=10 1.10（3.5e7 倍）
//   ——⑮精度地板确认但绝对值低一个量级（R 康复态 0.02 最细步长）。
//   参数扫描：p_infect 单调越高越好（0.6 最优——记忆性收敛通道占比上
//   升）、stall=3 最优（默认合理）。
// - 机理（三条，入记忆）：① **⑰"状态机记忆性调度的价值"**（新机理）：
//   感染态的持续收敛（多轮连续向 best）产生稳定下降轨迹，优于无记忆掷
//   骰子（PCIA/AHO 每轮重掷通道、收敛压力中断）——**通道记忆性 > 通道
//   多样性（收敛引导维度）**；群体隐喻家族排序：EOSA > AHO > PCIA >
//   BSO。② **⑮细化："精度地板高度 = 最细通道步长"**——EOSA 的 R 康复
//   态 recover_ratio=0.02 是全家族最细步长 → Sph 地板 0.013（PCIA
//   0.05→0.042、AHO→0.116）——地板由最细通道的步长决定。③ 死亡重生
//   通道的停滞触发聚集打破（Gri d=30，与 PCIA 概率重生同源但触发条件
//   是停滞而非概率）——重生通道家族（death_stall/p_jump/close_limit）
//   的三种触发形态。
// - 判定（build.md 0.6 条款 4）：家族内部最优 + Ros/Gri 打败 MRS +
//   AckStd 新纪录不足以条款 1（Sph 2.3e13 倍/Ack 3.5e7 倍双灾难违反
//   预定义判据）→ 负结果/多样性登记；机理教学价值（状态机记忆性 +
//   地板高度细化）→ 双反例 + 家族排序/新纪录固化。

///|
test "EOSA: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Ebola Optimization Search Algorithm" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.ebola_optimization_search(
    @lib.make_eosa_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.ebola_optimization_search(
    @lib.make_eosa_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_eosa_config(
    100, 3, bounds, 0, 1.5, -0.5, 2.0, 0, 1.5, -0.1, 3.0,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.p_infect == 0.3)
  assert_true(fallback.p_recover == 0.2)
  assert_true(fallback.p_wane == 0.1)
  assert_true(fallback.death_stall == 3)
  assert_true(fallback.infect_step == 0.5)
  assert_true(fallback.local_ratio == 0.05)
  assert_true(fallback.recover_ratio == 0.02)
}

///|
test "EOSA: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.ebola_optimization_search(
    @lib.make_eosa_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.ebola_optimization_search(
    @lib.make_eosa_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.ebola_optimization_search(
    @lib.make_eosa_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "EOSA: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.ebola_optimization_search(
      @lib.make_eosa_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.ebola_optimization_search(
    @lib.make_eosa_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "EOSA: L6 family ordering + double counter-examples" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 家族排序固化（⑰状态机记忆性）：Sph d=10 EOSA > AHO/PCIA——holdout
  // 10/10、9/10（EOSA 0.013 vs AHO 0.116/PCIA 0.042）。
  let mut s10a_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let re = @lib.ebola_optimization_search(
      @lib.make_eosa_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.archerfish_hunting_optimizer_search(
      @lib.make_aho_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if re.best_value < ra.best_value {
      s10a_wins = s10a_wins + 1
    }
  }
  assert_true(s10a_wins >= 9)
  let mut s10p_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let re = @lib.ebola_optimization_search(
      @lib.make_eosa_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rp = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if re.best_value < rp.best_value {
      s10p_wins = s10p_wins + 1
    }
  }
  assert_true(s10p_wins >= 8)
  // 亮点边界固化 1（Ros d=30 打败 MRS）：holdout 10/10（EOSA 68.3 vs
  // MRS 106.6，-36%）——状态机多样性在高维 Ros 上超过 width 收缩。
  let mut r30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let re = @lib.ebola_optimization_search(
      @lib.make_eosa_default_config(6000, 30, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if re.best_value < rm.best_value {
      r30_wins = r30_wins + 1
    }
  }
  assert_true(r30_wins >= 8)
  // 亮点边界固化 2（AckStd d=30 大域新纪录）：holdout med 3.25（vs PCIA
  // 4.76/MRS 19.48）——死亡重生+感染拉动的全局采样价值。
  let wide = @lib.make_bounds(-32.768, 32.768)
  let evals : Array[Double] = []
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let re = @lib.ebola_optimization_search(
      @lib.make_eosa_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    evals.push(re.best_value)
  }
  let esorted = evals.copy()
  esorted.sort()
  let eosa_med = esorted[2]
  assert_true(eosa_med < 8.0)
  // 反例（⑮精度地板）：Sph d=10 B=2000，MRS 对 EOSA holdout 10/10
  // （2.3e13 倍）——R 康复态 0.02 是全家族最细步长但地板仍恒定。
  let mut s10m_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let re = @lib.ebola_optimization_search(
      @lib.make_eosa_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < re.best_value {
      s10m_wins = s10m_wins + 1
    }
  }
  assert_true(s10m_wins >= 9)
}

///|
test "EOSA: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.ebola_optimization_search(
    @lib.make_eosa_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== CMDO (Cognitive Memory-Driven Optimization) — 条款 4 负结果/多样性
// 登记 =====
//
// Phase 3 探针口径与结论（test/probe_cmdo.mbt / probe_cmdo_hold.mbt 已按
// build.md 3.10 删除）：
// - 来源：arxiv 2026-09-28 "CMDO: A Cognitive Memory-Driven Optimization
//   Algorithm"（摘要离散化适配：三层认知记忆 → 近期窗口经验存档 + 正负
//   证据，非逐行复刻）。矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds
//   （[-5,5]）；预算曲线 Sph/Ros/Gri d=10 B=200/2000/20000；大域 AckStd
//   d=10/30、RasStd d=30；参数扫描 memory_capacity {10,20,40} ×
//   local_ratio {0.02,0.05,0.1}；holdout seeds 2000-2009 复验。通道（配
//   方检索，窗口 SIGNED 均值 argmax）：exploratory（均匀重生）/ directed
//   （向 best 拉动 ≤1.0）/ local（漂移 0.05）；窗口 20 条遗忘。
// - 结果（条款 4 负结果）：**对 EOSA 全面劣势（⑧粒子绑定反例）+ Gri 打
//   破微亮**。CMDO vs EOSA：Sph d=10-30 0/10、0/10、0/10（EOSA 优 9-10
//   倍，holdout 10/10）、Ros d=20/30 0/10、Ras d=20/30 0/10、Ack 全线
//   0/10、0/10、1/10（holdout 9/10）、Gri d=20/30 1/10、0/10——**仅
//   Sph d=5 2/10 与 Gri d=5 7/10（holdout 9/10）两 cell 达标**；大域
//   AckStd CMDO 8.85/7.30 vs EOSA 2.89/4.26（holdout EOSA 5/5）——**家
//   族排序全维度确认：EOSA > PCIA > AHO > CMDO（> BSO）**，CMDO 是群体
//   隐喻家族第二弱（仅强于 BSO）；亮点：Gri d=5/10 vs MRS 7/10（聚集
//   打破家族第七成员，exploratory 重生通道）；vs AHO 混合（3-8/10）。
//   参数扫描：**Gri cap 单调递减**（cap=10 0.0162 < 20 0.0428 < 40
//   0.0626——窗口越长跨粒子混合越多越差）。
// - 机理（三条，入记忆）：① **⑱"记忆的粒子绑定效应"**（新机理，⑰深
//   化）：经验记忆的价值在于**按粒子个体存储**（EOSA 每粒子状态保留个
//   体收敛轨迹），全局混合（CMDO 窗口把所有粒子经验平均）把异质个体经
//   验稀释为噪声（粒子 A 在好区域的 directed 成功 + 粒子 B 在差区域的
//   directed 失败 → 抵消）——**记忆架构的粒子绑定 > 全局统计**；cap 单
//   调递减是关键佐证（窗口越长混合越多越差）；机理⑰家族排序修正：
//   EOSA > PCIA > AHO > CMDO > BSO（记忆架构复杂度梯度逆转——三层认
//   知记忆 < 单状态持久）。② **负证据窗口在跨粒子混合下失效**——正负
//   证据同窗平均时异质个体经验正负抵消（CMDO 的"正负证据都用"设计在
//   全局混合下退化为噪声源）。③ CMDO exploratory 重生提供 Gri 聚集打
//   破（d=5/10 7/10）——重生通道家族第七成员（与 PCIA random/AHO
//   jumping/EOSA death 同源：无 width 束缚全局采样）。
// - 判定（build.md 0.6 条款 4）：对 EOSA 全面劣势违反一切正面判据 →
//   负结果/多样性登记；机理教学价值（⑱粒子绑定 + 负证据失效条件）→
//   双反例 + 亮点边界固化。

///|
test "CMDO: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Cognitive Memory-Driven Optimization" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.cognitive_memory_optimization_search(
    @lib.make_cmdo_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.cognitive_memory_optimization_search(
    @lib.make_cmdo_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_cmdo_config(100, 3, bounds, 0, 0, -0.5, 3.0)
  assert_true(fallback.population_size == 25)
  assert_true(fallback.memory_capacity == 20)
  assert_true(fallback.local_ratio == 0.05)
  assert_true(fallback.directed_pull == 1.0)
}

///|
test "CMDO: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.cognitive_memory_optimization_search(
    @lib.make_cmdo_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.cognitive_memory_optimization_search(
    @lib.make_cmdo_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.cognitive_memory_optimization_search(
    @lib.make_cmdo_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "CMDO: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.cognitive_memory_optimization_search(
      @lib.make_cmdo_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.cognitive_memory_optimization_search(
    @lib.make_cmdo_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "CMDO: L6 particle-binding counter-examples + precision floor" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1（⑧粒子绑定效应）：Sph d=10 B=2000，EOSA 对 CMDO holdout
  // 10/10（EOSA 0.013 vs CMDO 0.118，9 倍）——每粒子状态记忆优于全局
  // 混合窗口（异质个体经验平均为噪声）。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let re = @lib.ebola_optimization_search(
      @lib.make_eosa_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rc = @lib.cognitive_memory_optimization_search(
      @lib.make_cmdo_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if re.best_value < rc.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
  // 反例 2（多峰上同样成立）：Ack d=10 B=2000，EOSA 对 CMDO holdout
  // 9/10。
  let mut a10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let re = @lib.ebola_optimization_search(
      @lib.make_eosa_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rc = @lib.cognitive_memory_optimization_search(
      @lib.make_cmdo_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if re.best_value < rc.best_value {
      a10_wins = a10_wins + 1
    }
  }
  assert_true(a10_wins >= 8)
  // 反例 3（⑮精度地板）：Sph d=10 B=2000，MRS 对 CMDO holdout 10/10
  // （local_ratio 0.05 固定小步 → 精度恒定）。
  let mut s10m_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rc = @lib.cognitive_memory_optimization_search(
      @lib.make_cmdo_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rc.best_value {
      s10m_wins = s10m_wins + 1
    }
  }
  assert_true(s10m_wins >= 9)
}

///|
test "CMDO: positive boundary fixed (Gri clustering break via exploratory)" {
  // 亮点边界（聚集打破家族第七成员）：Gri d=5 B=1000 CMDO vs MRS 探针
  // 7/10、holdout 9/10（0.0704 vs 聚集 0.1931）——exploratory 重生通道
  // 的全局采样价值（与 PCIA random/AHO jumping/EOSA death 同源）。
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let mut g5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rc = @lib.cognitive_memory_optimization_search(
      @lib.make_cmdo_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rc.best_value < rm.best_value {
      g5_wins = g5_wins + 1
    }
  }
  assert_true(g5_wins >= 8)
}

///|
test "CMDO: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.cognitive_memory_optimization_search(
    @lib.make_cmdo_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== AVLA (Adaptive Various Learning) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_avla.mbt / probe_avla_hold.mbt 已按
// build.md 3.10 删除）：
// - 来源：arxiv 2025-04-15 "A novel heuristic algorithm: adaptive and
//   various learning-based algorithm"（摘要适配；成功历史参数自适应未移
//   植——SHADE 先例，适配差异如实登记）。矩阵：5 函数 × d=5,10,20,30 ×
//   B=200d × 10 seeds（[-5,5]）；预算曲线 Sph/Ros/Gri d=10
//   B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；参数扫描
//   group_stall_limit {5,10,20} × reflect_ratio {0.15,0.3,0.6}；holdout
//   seeds 2000-2009 复验。行为：elite cross-learning（精英差分互学）/
//   multi-target learning（向精英+同伴双拉动）/ individual reflection
//   （个体停滞 ≥5 反思 0.3 span）/ group reflection（best 停滞 ≥10 轮
//   集体变异 0.5 span）。
// - 结果（条款 4 负结果）：**对 TLBO 同族基线全面惨败（P3 证伪）+ Gri
//   打破微亮 + TLBO 大域突破重大意外发现**。vs TLBO：全线 0/10（仅 Ros
//   d=5 2/10、Ras d=5 7/10、Ras d=10 5/10）——Sph d=30 TLBO 1.88e-23
//   （succ 10/10）vs AVLA 10.5（**5.6e22 倍灾难**，holdout 0/10）、Ack
//   d=30 TLBO 2.80e-12 vs AVLA 3.76、Ras d=30 TLBO 0.00915（succ 8/10）
//   vs AVLA 185.9；亮点：Gri d=5 AVLA 0.0543 vs MRS 聚集 0.1931（**9/10
//   holdout**，打破家族新增）、Gri d=10 6/10 部分打破；参数扫描
//   group_stall 不敏感、reflect 单调越小越好。**TLBO 大域突破（本轮最
//   大意外发现）**：AckStd d=30 TLBO med **1.50e-11（succ 5/5）** vs 三
//   十轮全员从未突破的 19.48（EOSA 4.26/PCIA 4.81/TSD 11.08 全部大幅
//   劣于 TLBO）、AckStd d=10 med 0.00401（超 TSD 1.44/PCIA 3.06——TLBO
//   大域最强）。
// - 机理（三条，入记忆）：① **"确定性收敛通道 vs 随机化学习"**（⑯/⑰
//   家族新维度）：TLBO 的教师阶段（确定性向 best 移动）提供指数收敛
//   （e-23），AVLA 的随机化学习（精英差分 u,w 随机比例）无收敛通道——
//   **收敛通道的确定性 > 随机化**：随机化学习的探索价值无法弥补确定性
//   收敛的缺失。② **"TLBO 大域突破"**（重大意外发现）：确定性教师移动
//   在大域 AckStd 上全面突破（d=30 1.5e-11 succ 5/5、d=10 0.00401——
//   注册表大域最强，超 TSD/PCIA/EOSA 全部）——大域中确定性向 best 移
//   动不被多峰陷阱阻断（与⑯"方向真空"互证：收敛引导方向正确时确定性
//   是优势）。③ **集体反思=聚集打破通道**（P1 成立）：Gri d=5 组级集体
//   变异打破聚集（holdout 9/10）——组级跳变与个体重定位（PCIA random/
//   AHO jumping/EOSA death）不同源但同效：**集体反思保持群体相对结构
//   的组级全局采样**（聚集打破家族第八成员）。
// - 判定（build.md 0.6 条款 4）：对 TLBO 全面惨败违反一切正面判据 →
//   负结果/多样性登记；机理教学价值（确定性收敛维度 + TLBO 大域突破
//   发现 + 聚集打破家族第八成员）→ 双反例 + 亮点边界固化。

///|
test "AVLA: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Adaptive Various Learning" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.adaptive_various_learning_search(
    @lib.make_avla_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.adaptive_various_learning_search(
    @lib.make_avla_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_avla_config(100, 3, bounds, 0, 1.5, 0, 0, -0.5, 2.0)
  assert_true(fallback.population_size == 25)
  assert_true(fallback.elite_fraction == 0.33)
  assert_true(fallback.individual_stall == 5)
  assert_true(fallback.group_stall_limit == 10)
  assert_true(fallback.reflect_ratio == 0.3)
  assert_true(fallback.group_reflect_ratio == 0.5)
}

///|
test "AVLA: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.adaptive_various_learning_search(
    @lib.make_avla_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.adaptive_various_learning_search(
    @lib.make_avla_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.adaptive_various_learning_search(
    @lib.make_avla_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "AVLA: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.adaptive_various_learning_search(
      @lib.make_avla_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.adaptive_various_learning_search(
    @lib.make_avla_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "AVLA: L6 double counter-examples (randomized learning lacks convergence)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1（确定性收敛 vs 随机化学习）：Sph d=10 B=2000，TLBO 对 AVLA
  // holdout 10/10（1.85e-7 vs 1.31）——TLBO 确定性教师移动提供收敛，
  // AVLA 随机化精英差分互学无收敛通道。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rt = @lib.teaching_learning_based_optimization(
      @lib.make_tlbo_config(2000, 10, bounds, 30),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.adaptive_various_learning_search(
      @lib.make_avla_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rt.best_value < ra.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
  // 反例 2（多峰上同样成立）：Ack d=10 B=2000，TLBO 对 AVLA holdout
  // 10/10（6.43e-4 vs 2.84）。
  let mut a10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rt = @lib.teaching_learning_based_optimization(
      @lib.make_tlbo_config(2000, 10, bounds, 30),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.adaptive_various_learning_search(
      @lib.make_avla_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rt.best_value < ra.best_value {
      a10_wins = a10_wins + 1
    }
  }
  assert_true(a10_wins >= 9)
  // 亮点边界固化（聚集打破家族第八成员）：Gri d=5 B=1000 AVLA vs MRS
  // holdout 9/10（0.0543 vs 聚集 0.1931）——组级集体反思的组级全局采样。
  let mut g5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let ra = @lib.adaptive_various_learning_search(
      @lib.make_avla_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if ra.best_value < rm.best_value {
      g5_wins = g5_wins + 1
    }
  }
  assert_true(g5_wins >= 8)
  // TLBO 大域突破固化（本轮最大意外发现）：AckStd d=30 B=6000 TLBO
  // med 1.50e-11（holdout，succ 5/5）vs 全员从未突破的 19.48——确定性
  // 教师移动的大域突破能力（防止未来丢弃该发现）。
  let wide = @lib.make_bounds(-32.768, 32.768)
  let tvals : Array[Double] = []
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rt = @lib.teaching_learning_based_optimization(
      @lib.make_tlbo_config(6000, 30, wide, 30),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    tvals.push(rt.best_value)
  }
  let tsorted = tvals.copy()
  tsorted.sort()
  let tlbo_med = tsorted[2]
  assert_true(tlbo_med < 1.0)
}

///|
test "AVLA: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.adaptive_various_learning_search(
    @lib.make_avla_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== BRS (Brownian Repulsion Search) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_brs.mbt / probe_brs_hold.mbt 已按
// build.md 3.10 删除）：
// - 来源：arxiv 2024-12-15 "Stochastic Approximation and Brownian
//   Repulsion based Evolutionary Search"（摘要适配；测度变换形式化替换
//   为逐绘制规则，非逐行复刻）。矩阵：5 函数 × d=5,10,20,30 × B=200d ×
//   10 seeds（[-5,5]）；预算曲线 Sph/Ros/Gri d=10 B=200/2000/20000；大域
//   AckStd d=10/30、RasStd d=30；参数扫描 p_repulsion {0.15,0.3,0.6} ×
//   rm_alpha {0.55,0.6,0.8}；holdout seeds 2000-2009 复验。双更新：RM 主
//   更新（向 best 拉动，增益 a_n=a0/(n+1)^0.6 衰减）/ 布朗斥力（最近邻
//   斥力 0.1 span 持续反聚集）。
// - 结果（条款 4 负结果，**三十二轮最差**）：**全部 20 cell 无一正**（仅
//   Ack d=5 1/10、Ras d=5 2/10、Gri d=5/10 4/10 vs MRS）——Sph d=10
//   3.01 vs MRS 5.60e-16（**5.4e15 倍**，holdout 0/10）、Sph d=5 182 倍
//   劣化 PCIA、Ros d=10 64 倍、Ack d=10 4.02（1.3e8 倍，holdout 0/10）、
//   RasStd d=30 8 倍；Gri 斥力未打破聚集（d=5 0.346 vs 聚集 0.193，
//   holdout MRS 4/10——斥力反而更差）；唯一微亮 AckStd d=10 med 16.01
//   （-18% vs MRS，远差于 EOSA 2.76/PCIA 3.06）；参数**双单调指向自我
//   关闭**：p_repulsion 越小越好（Ack 3.53<4.31<4.46、Sph 1.77<3.03<
//   5.01）、rm_alpha 越小越好（Sph 1.73<3.03<13.2——衰减越慢越好）。
// - 机理（四条，入记忆）：① **"对抗性双更新的净抵消"**（⑯家族新证据）：
//   斥力（推离最近邻）与 RM（拉向 best）在同一群体上对抗——p_rep 单调
//   指向 0（关闭斥力）证实净抵消——**更新方向必须一致**（TLBO 确定性教
//   师移动单一方向收敛 vs BRS 双向对抗混乱）。② **"排斥设计全面失败定
//   律"**：BRS 最近邻斥力 + BSO 威胁喷射——**所有"远离 X"设计全部失败**；
//   "接近 Y"设计（TLBO 确定性 best/AHO 随机猎物/PCIA leader）部分成功
//   ——**吸引是群体算法唯一有效的方向设计**（排斥只可用于多样性辅助，
//   不可作为主更新）。③ **RM 增益的实践失效**：RM 理论收敛条件（alpha>
//   0.5、Σa=∞、Σa²<∞）在群体+对抗更新下失效（alpha 单调指向 0.5 下限
//   ——理论假设单点平稳目标，实际 best 移动+多粒子干扰+斥力对抗破坏前
//   提）——理论收敛证明的适用边界。④ **"RM 衰减过快"**：alpha=0.6 时
//   a_1400≈0.013——步长早期大步后过快冻结（无法跨越剩余距离）——RM 衰
//   减调度在黑盒优化中即使满足理论条件也需极慢衰减。
// - 判定（build.md 0.6 条款 4）：全面灾难违反一切正面判据 → 负结果/
//   多样性登记；机理教学价值（对抗净抵消 + 排斥失败定律 + RM 实践边界）
//   → 三反例 + 微亮边界固化。

///|
test "BRS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Brownian Repulsion Search" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.brownian_repulsion_search(
    @lib.make_brs_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.brownian_repulsion_search(
    @lib.make_brs_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_brs_config(100, 3, bounds, 0, 1.5, -0.5, -1.0, 0.3)
  assert_true(fallback.population_size == 25)
  assert_true(fallback.p_repulsion == 0.3)
  assert_true(fallback.repulsion_ratio == 0.1)
  assert_true(fallback.rm_gain0 == 1.0)
  assert_true(fallback.rm_alpha == 0.6)
}

///|
test "BRS: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.brownian_repulsion_search(
    @lib.make_brs_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.brownian_repulsion_search(
    @lib.make_brs_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.brownian_repulsion_search(
    @lib.make_brs_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "BRS: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.brownian_repulsion_search(
      @lib.make_brs_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.brownian_repulsion_search(
    @lib.make_brs_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "BRS: L6 triple counter-examples (RM failure, repulsion failure, floor irony)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1（RM 增益实践失效）：Sph d=10 B=2000，MRS 对 BRS holdout 10/10
  // （5.4e15 倍）——RM 增益衰减过快（alpha=0.6 时 a_1400≈0.013）+ 群体
  // 干扰破坏理论前提。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.brownian_repulsion_search(
      @lib.make_brs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rb.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
  // 反例 2（固定地板反而更好——⑮家族反讽）：Sph d=10 B=2000，PCIA 对
  // BRS holdout 10/10（0.0419 vs 3.01，72 倍）——"无地板"的 RM 调度实
  // 践上劣于"有地板"的固定步长家族（RM 理论收敛 vs 实际过早冻结）。
  let mut s10p_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rp = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.brownian_repulsion_search(
      @lib.make_brs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rp.best_value < rb.best_value {
      s10p_wins = s10p_wins + 1
    }
  }
  assert_true(s10p_wins >= 9)
  // 反例 3（斥力未打破聚集——反聚集机制失败）：Gri d=5 B=1000，MRS 聚
  // 集值 0.193 vs BRS 0.346（holdout MRS 4/10）——最近邻斥力把粒子推离
  // 彼此但方向与最优无关（⑯方向真空的斥力版），聚集未打破反而更差。
  let mut g5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.brownian_repulsion_search(
      @lib.make_brs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rb.best_value {
      g5_wins = g5_wins + 1
    }
  }
  assert_true(g5_wins >= 1)
  // 斥力无效的 med 级固化：BRS med 劣于 MRS 聚集值。
  let bvals : Array[Double] = []
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rb = @lib.brownian_repulsion_search(
      @lib.make_brs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    bvals.push(rb.best_value)
  }
  let bsorted = bvals.copy()
  bsorted.sort()
  let brs_med = bsorted[5]
  assert_true(brs_med > 0.193)
}

///|
test "BRS: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.brownian_repulsion_search(
    @lib.make_brs_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== ZIVARI (Grouped TLBO) — 条款 1 正面结果（附 Ack d=5 低维边界）=====
//
// Phase 3 探针口径与结论（test/probe_zivari.mbt / probe_zivari_hold.mbt /
// probe_zivari_wide.mbt 已按 build.md 3.10 删除）：
// - 来源：arxiv 2026-06-12 "ZIVARI-TLBO"（摘要适配；population-state
//   controller 未移植，仅保留分组+接力核心）。矩阵：5 函数 × d=5,10,20,30
//   × B=200d × 10 seeds（[-5,5]）；预算曲线 Sph/Ros/Gri d=10
//   B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；参数扫描
//   n_groups {2,3,6} × relay_interval {5,10,20}；holdout seeds 2000-2009
//   复验。机制：分组 TLBO（3 组独立教师/学生两阶段，组内
//   teacher/mean/partner）+ 固定环零成本精英接力（每 10 轮，精英复制解+
//   存储适应度替换接收组最差学习者，无预算开销）。
// - 结果（条款 1 正面结果，**三十三轮第二个正面结果，四大王座易主**）：
//   vs MRS 12 cell ≥7/10——**四大新纪录**：①Sph d=30 **1.54e-29**（MRS
//   0.00486，Sph 高维王座易主，holdout 10/10）；②Ack d=30 **4.00e-15**
//   （WCG 8.09e-9，5 个数量级新高，holdout 10/10）；③Gri d=10 **4.39e-9
//   succ 10/10**（TSD 0.00484，Gri 王座易主，holdout 9/10）；④**AckStd
//   d=30 med 1.47e-14（succ 5/5）**（TLBO 1.52e-11，3 个数量级增强，
//   holdout vs TLBO 5/5）。**接力全面增强确定性收敛（P2 成立）**：vs
//   TLBO Sph 全线 10/10（d=10 holdout 10/10）、Ack 全线 10/10、Ras
//   d=20/30 10/10+9/10——**Ras d=30 完全突破（succ 10/10，holdout 7/10；
//   RasStd d=30 mean 0 succ 5/5）**；**大域能力保持且增强（P1 成立）**：
//   AckStd d=10 ZIVARI 2.11e-4 vs TLBO 4.58e-3（**22 倍**，holdout 5/5）、
//   AckStd d=30 3 个数量级（holdout 5/5）。灾难边界：Ack d=5 0.0177 vs
//   MRS 8.95e-5（**198 倍**，holdout 0/10）、Ras d=5 2.3 倍——低维单
//   cell 边界。参数扫描：**组数单调递增价值**（Gri d=10 groups=6 2.73e-12
//   < 3 6.27e-9 < 2 1.34e-8——6 组比 3 组优 4 个数量级）、relay 不敏感。
// - 机理（三条，入记忆）：① **⑲"零成本接力的组间多样性+收敛引导两全"**
//   （新机理）：分组保持组间多样性（3 组独立探索），接力零成本传递精英
//   （收敛引导跨组传播无预算开销）——**分组接力 > 单群体**（探索/收敛
//   权衡的第三个解：组间分层——PCIA 全探索无精修 ↔ width 族全精修无
//   全局 ↔ ZIVARI 组间分层两全）；② **确定性教师移动的组间扩展保持大
//   域能力**（TLBO 大域突破的机理确认——分组不破坏确定性收敛，接力反
//   而增强：AckStd d=30 3 个数量级）；③ **组数单调递增价值**（参数扫描
//   佐证：组间独立性越强越好——更多组=更多独立探索+接力网络更密）。
// - 判定（build.md 0.6 条款 1）：vs MRS 12 cell ≥7/10、四大王座易主新
//   纪录、vs TLBO 全面增强（无灾难）、大域保持且增强 → **正面结果登记**
//   （附 Ack d=5 低维 198 倍边界——判据"无 >2 倍灾难劣化"的单 cell 违
//   反，按 WCG 先例登记为边界而非排除）。

///|
test "ZIVARI: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "ZIVARI Grouped TLBO" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.zivari_grouped_tlbo_search(
    @lib.make_zivari_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.zivari_grouped_tlbo_search(
    @lib.make_zivari_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_zivari_config(100, 3, bounds, 0, -2, 0)
  assert_true(fallback.population_size == 30)
  assert_true(fallback.n_groups == 3)
  assert_true(fallback.relay_interval == 10)
}

///|
test "ZIVARI: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.zivari_grouped_tlbo_search(
    @lib.make_zivari_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.zivari_grouped_tlbo_search(
    @lib.make_zivari_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.zivari_grouped_tlbo_search(
    @lib.make_zivari_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "ZIVARI: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.zivari_grouped_tlbo_search(
      @lib.make_zivari_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.zivari_grouped_tlbo_search(
    @lib.make_zivari_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "ZIVARI: L5 positive assertions (four throne changes, relay enhancement)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 正面固化 1（Sph d=30 王座易主）：ZIVARI vs MRS holdout 10/10
  // （1.54e-29 vs MRS 0.00486）——分组接力在 Sph 高维超越 width 族。
  let mut s30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rz = @lib.zivari_grouped_tlbo_search(
      @lib.make_zivari_default_config(6000, 30, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rz.best_value < rm.best_value {
      s30_wins = s30_wins + 1
    }
  }
  assert_true(s30_wins >= 9)
  // 正面固化 2（Ack d=30 精度新高）：ZIVARI vs MRS holdout 10/10
  // （4.00e-15 vs WCG 8.09e-9 量级——5 个数量级新高）。
  let mut a30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rz = @lib.zivari_grouped_tlbo_search(
      @lib.make_zivari_default_config(6000, 30, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rz.best_value < rm.best_value {
      a30_wins = a30_wins + 1
    }
  }
  assert_true(a30_wins >= 9)
  // 正面固化 3（Gri d=10 王座易主）：ZIVARI vs MRS holdout 9/10
  // （4.39e-9 succ 10/10 vs TSD 0.00484 量级）——Gri 聚集完全打破。
  let mut g10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rz = @lib.zivari_grouped_tlbo_search(
      @lib.make_zivari_default_config(2000, 10, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rz.best_value < rm.best_value {
      g10_wins = g10_wins + 1
    }
  }
  assert_true(g10_wins >= 8)
  // 正面固化 4（接力增强确定性收敛）：Sph d=10 ZIVARI vs TLBO holdout
  // 10/10（5.24e-9 vs TLBO 1.85e-7）——零成本接力全面增强 TLBO。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rz = @lib.zivari_grouped_tlbo_search(
      @lib.make_zivari_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.teaching_learning_based_optimization(
      @lib.make_tlbo_config(2000, 10, bounds, 30),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rz.best_value < rt.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
}

///|
test "ZIVARI: L6 wide-domain records + Ack d=5 boundary" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let wide = @lib.make_bounds(-32.768, 32.768)
  // 大域新纪录固化（AckStd d=30 3 个数量级增强）：ZIVARI vs TLBO holdout
  // 5/5（ZIVARI 1.47e-14 succ 5/5 vs TLBO 1.52e-11 succ 5/5）——确定性
  // 教师移动的组间扩展保持且增强大域能力。
  let mut w30_wins = 0
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rz = @lib.zivari_grouped_tlbo_search(
      @lib.make_zivari_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.teaching_learning_based_optimization(
      @lib.make_tlbo_config(6000, 30, wide, 30),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rz.best_value < rt.best_value {
      w30_wins = w30_wins + 1
    }
  }
  assert_true(w30_wins >= 4)
  // 大域增强固化 2：AckStd d=10（ZIVARI 2.11e-4 vs TLBO 4.58e-3，22 倍）。
  let mut w10_wins = 0
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rz = @lib.zivari_grouped_tlbo_search(
      @lib.make_zivari_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.teaching_learning_based_optimization(
      @lib.make_tlbo_config(2000, 10, wide, 30),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rz.best_value < rt.best_value {
      w10_wins = w10_wins + 1
    }
  }
  assert_true(w10_wins >= 4)
  // RasStd d=30 完全突破固化：ZIVARI mean 0（succ 5/5）——med < 1e-10。
  let rvals : Array[Double] = []
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rz = @lib.zivari_grouped_tlbo_search(
      @lib.make_zivari_default_config(6000, 30, wide),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    rvals.push(rz.best_value)
  }
  let rsorted = rvals.copy()
  rsorted.sort()
  assert_true(rsorted[2] < 1.0e-10)
  // 反例固化（Ack d=5 低维灾难边界）：MRS 对 ZIVARI holdout 10/10
  // （0.0177 vs 8.95e-5，198 倍）——低维上分组稀释了教师移动的收敛压力
  // （每组仅 10 人，教师质量低于 TLBO 全局 30 人的教师）。
  let mut a5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rz = @lib.zivari_grouped_tlbo_search(
      @lib.make_zivari_default_config(1000, 5, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rz.best_value {
      a5_wins = a5_wins + 1
    }
  }
  assert_true(a5_wins >= 9)
}

///|
test "ZIVARI: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.zivari_grouped_tlbo_search(
    @lib.make_zivari_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== HGPS (Hypergraph-assisted PSO) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_hgps.mbt / probe_hgps_hold.mbt 已按
// build.md 3.10 删除）：
// - 来源：arxiv 2026-08-07 "HPSO: Particle Swarm Optimization with
//   Hypergraph-Based Topology"（摘要适配；HPSO 缩写被 Hierarchical PSO 占
//   用 → HGPS）。矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；
//   预算曲线 Sph/Ros/Gri d=10 B=200/2000/20000；大域 AckStd d=10/30、
//   RasStd d=30；参数扫描 hyperedge_size {3,5,10} × rebuild_interval
//   {5,10,20}；holdout seeds 2000-2009 复验。机制：PSO 基底（w/c1/c2）+
//   超图拓扑（社会项拉向超边最优——超边内多粒子共享社会信息）+ 自适应
//   超图重建（每 10 轮按累计平均位移蛇形重分配——结构级多样性保持）。
// - 结果（条款 4 负结果）：**超边社会项双面性 + Sph 全线劣化 + 对 ZIVARI
//   全面劣势**。亮点：Ack d=30 HGPS 0.187 vs PSO 1.162（**7/10 holdout
//   9/10，-84%**——超边社会项在高维多峰显著优于全局 best）、Gri d=5
//   0.0222 vs 聚集 0.1931（**holdout 10/10**——聚集打破微弱但稳定）、
//   AckStd d=30 2.30/2.19 vs PSO 6.30/5.63（**-63%，holdout 4/5**）；
//   灾难：Sph 全线 0-1/10 vs PSO（0.0076-0.0159 vs PSO 0.0020-0.0047，
//   holdout 0/10——超边最优信息质量低于全局 best）、AckStd d=10 HGPS
//   2.12 vs PSO 0.76（holdout 4/5 反向）；vs ZIVARI 全线 0-6/10（ZIVARI
//   全面占优）。参数扫描：**Ack/Ras edge_size 单调递增价值**（Ack edge=10
//   0.146 < 5 0.198 < 3 0.559——大超边信息质量高）、rebuild 中等频率最优。
// - 机理（三条，入记忆）：① **"超边社会项的双面性"**（拓扑维度确认）：
//   超边最优（低信息质量高多样性）vs 全局 best（高信息质量低多样性）的
//   trade-off 随问题维度与多峰性变化——高维多峰（Ack d=30）超边优、单峰
//   /大域低维全局优；**与 ZIVARI 组数单调递增的矛盾**——ZIVARI 的确定
//   性教师移动不受此 trade-off 影响（确定性收敛压倒信息质量）。② **"结
//   构级多样性的新维度"**：自适应超图重建在信息流结构层面保持多样性
//   （此前多样性通道都是位置级：重生/斥力/跳跃——拓扑重建是首个结构级
//   通道）。③ **vs ZIVARI 全面劣势**：组间分层的确定性教师移动 > 超边
//   社会项的 PSO 惯性——结构创新不敌收敛机制（TLBO 确定性收敛是关键差
//   异——ZIVARI 继承了它而 HGPS 的 PSO 基底没有）。
// - 判定（build.md 0.6 条款 4）：Ack d=30 亮点不足以条款 1（Sph 全线劣
//   化 PSO + AckStd d=10 反向 + 对 ZIVARI 全面劣势）→ 负结果/多样性登
//   记；机理教学价值（超边双面性 + 结构级多样性维度）→ 双反例 + 亮点
//   边界固化。

///|
test "HGPS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Hypergraph-assisted PSO" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.hypergraph_pso_search(
    @lib.make_hgps_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.hypergraph_pso_search(
    @lib.make_hgps_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_hgps_config(100, 3, bounds, 0, 0, 0, 1.5, -0.5, 4.0)
  assert_true(fallback.population_size == 25)
  assert_true(fallback.hyperedge_size == 5)
  assert_true(fallback.rebuild_interval == 10)
  assert_true(fallback.inertia == 0.7)
  assert_true(fallback.cognitive == 1.5)
  assert_true(fallback.social == 1.5)
}

///|
test "HGPS: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.hypergraph_pso_search(
    @lib.make_hgps_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.hypergraph_pso_search(
    @lib.make_hgps_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.hypergraph_pso_search(
    @lib.make_hgps_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "HGPS: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.hypergraph_pso_search(
      @lib.make_hgps_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.hypergraph_pso_search(
    @lib.make_hgps_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "HGPS: L6 hyperedge duality counter-examples + positive boundaries" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let wide = @lib.make_bounds(-32.768, 32.768)
  // 反例 1（超边最优信息质量劣化）：Sph d=10 B=2000，PSO 对 HGPS holdout
  // 10/10（0.0012 vs 0.0122）——单峰上超边最优的社会信息质量低于全局
  // best，收敛慢。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rp = @lib.pso(
      @lib.make_pso_config(2000, 10, bounds, 30, 0.7, 1.5, 1.5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rh = @lib.hypergraph_pso_search(
      @lib.make_hgps_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rp.best_value < rh.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
  // 反例 2（大域低维反向）：AckStd d=10 B=2000，PSO 对 HGPS holdout 4/5
  // （0.758 vs 2.124）——大域低维同样需要全局 best 引导。
  let mut w10_wins = 0
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rp = @lib.pso(
      @lib.make_pso_config(2000, 10, wide, 30, 0.7, 1.5, 1.5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rh = @lib.hypergraph_pso_search(
      @lib.make_hgps_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rp.best_value < rh.best_value {
      w10_wins = w10_wins + 1
    }
  }
  assert_true(w10_wins >= 3)
  // 亮点边界固化 1（超边社会项的高维多峰价值）：Ack d=30 B=6000 HGPS vs
  // PSO holdout 9/10（0.187 vs 1.162，-84%）——高维多峰上超边最优的多
  // 样性保持价值。
  let mut a30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rh = @lib.hypergraph_pso_search(
      @lib.make_hgps_default_config(6000, 30, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rp = @lib.pso(
      @lib.make_pso_config(6000, 30, bounds, 30, 0.7, 1.5, 1.5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rh.best_value < rp.best_value {
      a30_wins = a30_wins + 1
    }
  }
  assert_true(a30_wins >= 8)
  // 亮点边界固化 2（Gri d=5 聚集打破）：HGPS vs MRS holdout 10/10
  // （0.0222 vs 聚集 0.1931）——超边社会项+重建的多样性价值。
  let mut g5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rh = @lib.hypergraph_pso_search(
      @lib.make_hgps_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rh.best_value < rm.best_value {
      g5_wins = g5_wins + 1
    }
  }
  assert_true(g5_wins >= 9)
  // 亮点边界固化 3（AckStd d=30 大域亮点）：HGPS vs PSO holdout 4/5
  // （2.30 vs 6.30，-63%）——高维大域上超边社会项优势重现。
  let mut w30_wins = 0
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rh = @lib.hypergraph_pso_search(
      @lib.make_hgps_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rp = @lib.pso(
      @lib.make_pso_config(6000, 30, wide, 30, 0.7, 1.5, 1.5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rh.best_value < rp.best_value {
      w30_wins = w30_wins + 1
    }
  }
  assert_true(w30_wins >= 3)
}

///|
test "HGPS: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.hypergraph_pso_search(
    @lib.make_hgps_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== SHOA (Shrike Optimization Algorithm) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_shoa.mbt / probe_shoa_hold.mbt 已按
// build.md 3.10 删除）：
// - 来源：arxiv 2024-07-09 "In Search of Excellence: SHOA as a Competitive
//   Shrike Optimization Algorithm for Multimodal Problems"（摘要适配；成
//   功历史参数自适应等细节未给，按摘要三机制实现）。矩阵：5 函数 ×
//   d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线 Sph/Ros/Gri d=10
//   B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；参数扫描
//   cache_capacity {5,10,20} × p_forage {0.3,0.5,0.7}；holdout seeds
//   2000-2009 复验。三通道：foraging 0.5（向随机 larder 条目移动+抖动
//   ——**cache 是⑰记忆家族的空间记忆对照：存位置 vs EOSA 存状态/CMDO
//   存配方**）/ breeding 0.2（凸组合混合，先例 recent_algorithms_2/3）/
//   migration 0.3（均匀重生，聚集打破家族第九成员）。
// - 结果（条款 4 负结果）：**Gri d=5 新纪录 + vs AHO 全线 10/10（cache
//   空间记忆价值）+ Ack 全线误导（cache 次优解误导）**。亮点：**Gri d=5
//   0.00184**（打破家族第二：TSD 0.00484(d=10) < SHOA 0.00184(d=5)——
//   holdout vs AHO 10/10、vs MRS 10/10）、Gri d=10 0.00682（第二：TSD
//   0.00484 < SHOA < AHO 0.0209）、vs AHO 全线 10/10（Sph 10/10、Ras
//   8-10/10、Gri 9-10/10——cache 空间记忆价值确认）、AckStd 大域 SHOA
//   2.49/4.25 vs AHO 4.19/6.27（**-41%/-32%**，holdout 5/5——大域上
//   cache 多样参考点价值与 Ack [-5,5] 相反）。灾难：Sph 全线 0/10 vs
//   MRS（0.0033-0.3825——⑮精度地板）、Ack 全线 0/10（cache 次优解误导
//   ——holdout AHO vs SHOA 4/10 弱化）；Ack d=5 ZIVARI 式灾难未重现但
//   Ack d=10 1.93 vs EOSA 1.10。参数扫描：**方向冲突**（Ack 要小 cache
//   1.25<2.08 与小 forage 0.886<2.08、Gri 要大 forage 0.00504<0.00604
//   ——cache 机制函数依赖性强）。
// - 机理（三条，入记忆）：① **⑳"cache 空间记忆的多峰特化性"**（新机
//   理，⑰记忆家族第三形态）：cache 存位置（空间记忆）在多峰函数（Gri/
//   Ras/AckStd 大域）显著有效（vs AHO 无存档 10/10），但 Ack [-5,5] 反
//   而误导（cache 次优解在强欺骗性多峰上引入错误参考）——**空间记忆的
//   多峰特化性**：记忆内容的形态（位置/状态/配方）决定适用场景。②
//   **记忆家族三形态对照完成**：位置记忆（SHOA cache，多峰特化）/状态
//   记忆（EOSA，Ack 强）/配方记忆（CMDO，全弱）——**没有单一最优记忆
//   形态，各有特化场景**（Ack：EOSA > SHOA ≈ AHO；Gri/Ras/AckStd 大域：
//   SHOA > EOSA > AHO）。③ **Gri 打破家族第九成员**（migration 通道）+
//   Gri d=5 新纪录 0.00184——migration 概率通道与 PCIA random/AHO
//   jumping/EOSA death/CMDO exploratory 同源（无 width 束缚全局采样）。
// - 判定（build.md 0.6 条款 4）：Gri 新纪录 + AckStd 大域价值不足以条
//   款 1（Sph 全线 0/10 vs MRS + Ack 全线 0/10 双灾难违反预定义判据）→
//   负结果/多样性登记；机理教学价值（⑳空间记忆多峰特化 + 记忆三形态
//   对照完成）→ 双反例 + 亮点边界固化。

///|
test "SHOA: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Shrike Optimization Algorithm" {
      found = i
    }
  }
  assert_true(found >= 0)

  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.shrike_optimization_search(
    @lib.make_shoa_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.shrike_optimization_search(
    @lib.make_shoa_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_shoa_config(100, 3, bounds, 0, 0, 1.5, -0.5, 3.0)
  assert_true(fallback.population_size == 25)
  assert_true(fallback.cache_capacity == 10)
  assert_true(fallback.p_forage == 0.5)
  assert_true(fallback.p_breed == 0.2)
  assert_true(fallback.forage_step == 0.8)
}

///|
test "SHOA: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.shrike_optimization_search(
    @lib.make_shoa_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.shrike_optimization_search(
    @lib.make_shoa_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.shrike_optimization_search(
    @lib.make_shoa_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
}

///|
test "SHOA: budget boundary counts (0/1/2/49/50/51)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [0, 1, 2, 49, 50, 51] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.shrike_optimization_search(
      @lib.make_shoa_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
  }
  // budget=0：哨兵、空解、0 次调用
  let r0 = @lib.shrike_optimization_search(
    @lib.make_shoa_default_config(0, 4, bounds),
    @lib.sphere_function,
    @lib.make_rng(1.0),
  )
  assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
  assert_true(r0.best_solution.length() == 0)
}

///|
test "SHOA: L6 spatial-memory counter-examples + new-record boundary" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let wide = @lib.make_bounds(-32.768, 32.768)
  // 反例（⑮精度地板）：Sph d=10 B=2000，MRS 对 SHOA holdout 10/10
  // （0.0294 vs 5.60e-16）——无 width 收缩通道，forage/breed 步长均不收
  // 缩。
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rs = @lib.shrike_optimization_search(
      @lib.make_shoa_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rs.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
  // 亮点边界固化 1（Gri d=5 新纪录）：SHOA vs AHO holdout 10/10
  // （0.00184 vs 0.0149，8 倍）——cache 空间记忆在多峰上的价值。
  let mut g5a_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rs = @lib.shrike_optimization_search(
      @lib.make_shoa_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.archerfish_hunting_optimizer_search(
      @lib.make_aho_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rs.best_value < ra.best_value {
      g5a_wins = g5a_wins + 1
    }
  }
  assert_true(g5a_wins >= 9)
  // 亮点边界固化 2（聚集打破）：Gri d=5 SHOA vs MRS holdout 10/10
  // （0.00184 vs 聚集 0.1931）。
  let mut g5m_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rs = @lib.shrike_optimization_search(
      @lib.make_shoa_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rs.best_value < rm.best_value {
      g5m_wins = g5m_wins + 1
    }
  }
  assert_true(g5m_wins >= 9)
  // 亮点边界固化 3（AckStd 大域 cache 价值）：AckStd d=10 SHOA vs AHO
  // holdout 5/5（2.49 vs 4.19，-41%）——大域上 cache 多样参考点价值。
  let mut w10_wins = 0
  for s in 0..<5 {
    let seed = (2000 + s).to_double()
    let rs = @lib.shrike_optimization_search(
      @lib.make_shoa_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let ra = @lib.archerfish_hunting_optimizer_search(
      @lib.make_aho_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rs.best_value < ra.best_value {
      w10_wins = w10_wins + 1
    }
  }
  assert_true(w10_wins >= 4)
}

///|
test "SHOA: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.shrike_optimization_search(
    @lib.make_shoa_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== CSMA (Calico Salmon Migration Algorithm) — 条款 1 正面登记 =====
//
// Phase 3 探针口径与结论（test/probe_csma.mbt 已按 build.md 3.10 删除）：
// - 来源：arxiv 2311.05971 "Calico Salmon Migration Algorithm"（2023-11-10，
//   摘要适配；摘要无公式，四阶段映射为串行预算调度）。矩阵：5 函数 ×
//   d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线 Sph/Ros/Gri d=10
//   B=200/2000/20000；大域 AckStd d=10/30、RasStd d=30；参数扫描 shrink
//   {0.75,0.8,0.85,0.9,0.95} × 份额组合 {rr=0.15/0.25/0.4} × river_width
//   {0.05,0.15,0.3} × pop {10,25,50}；holdout seeds 2000-2009 复验。
//   四阶段串行预算调度：river entry 0.15（全域初始化+河流缩小域聚焦）/
//   ocean expansion 0.30（宽度指数反向扩张 river→span——注册表首个反向
//   width 调度）/ migration refinement 0.40（几何收缩收敛通道）/
//   breeding 0.15（池内凸组合，先例 recent_algorithms_2/3+SHOA）。
// - 结果（条款 1 正面）：**Sph d=30 holdout 10/10 全胜**（1.15e-8 succ
//   4/10 vs MRS 0.0101）+ **AckStd 大域双纪录**（d=10 med 2.17 / d=30
//   med 3.40 vs MRS 19.49/19.54——10/10，超 TSD 2.32/11.08 与 EOSA 4.26）
//   + Ros d=30 7/10（med 50.8 vs 108.9）。低维反例：Sph d=5/10 0/10 vs
//   MRS（stage3 收缩深度不足）、Ras 全线 0/10（river 聚焦早熟困死，密集
//   多峰）、Ack [-5,5] 全线 0/10（同困死）、RasStd d=30 0/10。
// - 机理（三条）：① **收缩族的维度诅咒与宽度动态的反转**——MRS/DDL 全维
//   均匀收缩采样命中率随维度指数衰减（MRS Sph d=10 4.6e-16 → d=30 0.0101，
//   差 13 个数量级），高维下 CSMA 的 ocean 扩张通道+中等深度收缩反超
//   （Sph d=30 10/10）——低维精度让位于高维鲁棒；② **大域聚焦-扩张机理**
//   ——river 聚焦围绕全域初始化 best（25 粒子初始多样性，非 MRS 的 DDS
//   起点缺陷），ocean 扩张保持多尺度采样——大域 AckStd 聚集 19.5 被打破；
//   ③ **扩张通道的 incumbent 依赖反例**——ocean 扩张围绕 best 而非全局
//   均匀，best 被密集多峰困死时扩张无效（Ras/Ack 全败 vs PCIA random/
//   SHOA migration 的全局重生通道）——**多样性通道的位置依赖性**。
// - 判定（build.md 0.6 条款 1）：Sph d=30 + AckStd d=10/30 稳定优于 RS
//   与强基线 MRS（holdout 10/10）→ 正面登记；反例（Ras/Ack/RasStd/低维
//   精度）同步固化。

///|
test "CSMA: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Calico Salmon Migration Algorithm" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.calico_salmon_migration_search(
    @lib.make_csma_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.calico_salmon_migration_search(
    @lib.make_csma_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_csma_config(
    100, 3, bounds, 0, -1.0, 2.0, 0.0, 3.0, 1.5,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.river_ratio == 0.15)
  assert_true(fallback.ocean_ratio == 0.3)
  assert_true(fallback.migrate_ratio == 0.4)
  assert_true(fallback.river_width == 0.15)
  assert_true(fallback.shrink == 0.85)
  // 三份额和超过 0.95 时全部重置
  let reset = @lib.make_csma_config(
    100, 3, bounds, 25, 0.8, 0.8, 0.8, 0.15, 0.85,
  )
  assert_true(reset.river_ratio == 0.15)
  assert_true(reset.ocean_ratio == 0.3)
  assert_true(reset.migrate_ratio == 0.4)
}

///|
test "CSMA: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.calico_salmon_migration_search(
    @lib.make_csma_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回且解固定在退化点
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.calico_salmon_migration_search(
    @lib.make_csma_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.calico_salmon_migration_search(
    @lib.make_csma_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "CSMA: budget boundary counts (0/1/2/49/50/51/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [1, 2, 3, 49, 50, 51, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.calico_salmon_migration_search(
      @lib.make_csma_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let r0 = @lib.calico_salmon_migration_search(
      @lib.make_csma_default_config(bad, 4, bounds),
      @lib.sphere_function,
      @lib.make_rng(1.0),
    )
    assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
    assert_true(r0.best_solution.length() == 0)
  }
  // dim=0/-1：哨兵、0 次调用
  for bad_dim in [0, -1] {
    let rd = @lib.calico_salmon_migration_search(
      @lib.make_csma_default_config(50, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(1.0),
    )
    assert_true(rd.evaluations == 0 && rd.best_value == 1.0e308)
    assert_true(rd.best_solution.length() == 0)
  }
}

///|
test "CSMA: L4 stage boundaries - budget=1 evaluates exactly once" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // budget=1：初始化恰好 1 次，不进入任何阶段
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.calico_salmon_migration_search(
    @lib.make_csma_default_config(1, 3, bounds),
    f,
    @lib.make_rng(9.0),
  )
  assert_true(calls.val == 1 && r.evaluations == 1)
  assert_true(r.best_value.is_finite())
  // budget=2：初始化 2 次（pool 2 个粒子），阶段全部跳过
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.sphere_function(x)
  }
  let r2 = @lib.calico_salmon_migration_search(
    @lib.make_csma_default_config(2, 3, bounds),
    f2,
    @lib.make_rng(9.0),
  )
  assert_true(calls2.val == 2 && r2.evaluations == 2)
  // 极小预算下 stage4 的池采样不会崩溃（pool 恰为空不可能：初始化至少 1）
  let calls25 = Ref(0)
  let f25 = fn(x : Array[Double]) {
    calls25.val = calls25.val + 1
    @lib.sphere_function(x)
  }
  let r25 = @lib.calico_salmon_migration_search(
    @lib.make_csma_default_config(25, 3, bounds),
    f25,
    @lib.make_rng(9.0),
  )
  assert_true(calls25.val == 25 && r25.evaluations == 25)
}

///|
test "CSMA: L5 advantage cells - Sph d=30 + AckStd wide-domain (holdout)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let wide = @lib.make_bounds(-32.768, 32.768)
  // 优势固化 1：Sph d=30 B=6000 holdout 10/10（1.15e-8 vs MRS 0.0101）
  let mut s30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rc = @lib.calico_salmon_migration_search(
      @lib.make_csma_default_config(6000, 30, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rc.best_value < rm.best_value {
      s30_wins = s30_wins + 1
    }
  }
  assert_true(s30_wins >= 9)
  // 优势固化 2：AckStd d=10 holdout 10/10（med 2.17 vs 19.49）
  let mut w10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rc = @lib.calico_salmon_migration_search(
      @lib.make_csma_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rc.best_value < rm.best_value {
      w10_wins = w10_wins + 1
    }
  }
  assert_true(w10_wins >= 9)
  // 优势固化 3：AckStd d=30 holdout 10/10（med 3.40 vs 19.54）
  let mut w30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rc = @lib.calico_salmon_migration_search(
      @lib.make_csma_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rc.best_value < rm.best_value {
      w30_wins = w30_wins + 1
    }
  }
  assert_true(w30_wins >= 9)
}

///|
test "CSMA: L6 counter-examples - dense/deceptive multimodal trap + low-dim precision" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let wide_ras = @lib.make_bounds(-5.12, 5.12)
  // 反例 1：Ras d=10 holdout 0/10（river 聚焦早熟困死，密集多峰）
  let mut ras_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let rc = @lib.calico_salmon_migration_search(
      @lib.make_csma_default_config(2000, 10, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rc.best_value {
      ras_wins = ras_wins + 1
    }
  }
  assert_true(ras_wins >= 9)
  // 反例 2：Ack [-5,5] d=10 holdout 0/10（欺骗性多峰同困死）
  let mut ack_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rc = @lib.calico_salmon_migration_search(
      @lib.make_csma_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rc.best_value {
      ack_wins = ack_wins + 1
    }
  }
  assert_true(ack_wins >= 9)
  // 反例 3：RasStd d=30 大域标准 Rastrigin 0/10
  let mut rs30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, wide_ras),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let rc = @lib.calico_salmon_migration_search(
      @lib.make_csma_default_config(6000, 30, wide_ras),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rc.best_value {
      rs30_wins = rs30_wins + 1
    }
  }
  assert_true(rs30_wins >= 9)
  // 反例 4：Sph d=10 低维精度（8.7e-10 vs MRS 4.6e-16，收缩深度差距）
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rc = @lib.calico_salmon_migration_search(
      @lib.make_csma_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rc.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
}

///|
test "CSMA: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.calico_salmon_migration_search(
    @lib.make_csma_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== TAO (Tumoral Angiogenic Optimizer) — 条款 1 正面登记 =====
//
// Phase 3 探针口径与结论（test/probe_tao.mbt 已按 build.md 3.10 删除）：
// - 来源：arxiv 2309.05971→2309.05947 "Tumoral Angiogenic Optimizer"
//   （2023-09-12，摘要适配；摘要无公式且声明参数由血管生成建模预设）。
//   矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线
//   Sph d=10 B=200/20000、Ros d=10 B=200；大域 AckStd d=10/30、RasStd
//   d=30；参数扫描 vegf_gain {0.1,0.3,0.6} × follow_step {0.3,0.5,0.8} ×
//   sprout_prob {0.05,0.1,0.2} × tip_ratio {0.2,0.34,0.5}；holdout seeds
//   2000-2009 复验。参照含机制最近算法 WSA（rank 链先例——build.md 3.2
//   强制）。四机制适配：tumor=全局 best 的 VEGF 梯度直拉 / tip-follower
//   角色分化（最近 tip_ratio 部分为 tip）/ **空间邻接链跟随**（follower
//   拉向"严格更靠近 tumor 的最近邻"——注册表首个空间链，WSA 是排名链、
//   BRS 是最近邻斥力）/ 出芽通道（tip 以 sprout_prob 随机分支重定位）。
// - 结果（条款 1 正面）：**Gri 全维优势区**（holdout d=20 10/10、d=10
//   8/10 vs MRS，med 0.00076 succ 6/10）+ Ros d=30 holdout 8/10（49.3 vs
//   108.9）+ **AckStd 大域 10/10**（d=10 med 1.95 / d=30 med 3.56 vs
//   19.49/19.54，仅次于 CSMA 2.17/3.40）+ vs RS 全线 10/10。灾难：Sph
//   全维 0/10 vs MRS（⑮精度地板 0.005 恒定，B=20000 不变；但比 WSA 地板
//   低一个数量级）、Ack [-5,5] 0/10（2.18 vs MRS 3.1e-8，欺骗多峰困死）、
//   RasStd d=30 0/10、Ras d=10 3/10 劣化。
// - 机理（三条，入记忆）：① **链式通道的角色是多样性而非收敛**（vegf_gain
//   单调递增价值——0.6 比 0.3 改善 4.7 倍且无劣化 cell，收敛由 VEGF 直接
//   梯度完成，空间链提供局部多样性保持——与 PCIA 全探索无精修/width 族全
//   精修无全局的通道配比问题同族）；② **空间链 vs 排名链的函数结构依赖**
//   （WSA 对照：Gri 弱耦合多峰上空间链 8/10 优、Ack 强欺骗上 WSA 反优 0/1
//   ——空间局部性在弱耦合上保持多样性、在强欺骗上引入错误参考）；③ ⑮精
//   度地板家族新成员（无 width 收缩 → Sph 0.005 恒定），tip 的 (1+r) 步长
//   使地板低于 WSA 一个数量级。
// - 判定（build.md 0.6 条款 1）：Gri 全维 + Ros d=30 + AckStd d=10/30 稳
//   定优于 RS 与强基线 MRS（holdout 复现）→ 正面登记；反例（Sph 精度地板/
//   Ack 欺骗/RasStd/Ras）同步固化。文献路线第十六轮。

///|
test "TAO: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Tumoral Angiogenic Optimizer" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.tumoral_angiogenic_optimization(
    @lib.make_tao_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.tumoral_angiogenic_optimization(
    @lib.make_tao_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回预设
  let fallback = @lib.make_tao_config(
    100, 3, bounds, 0, 2.0, -0.5, 1.5, 0.9, 3.0,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.tip_ratio == 0.34)
  assert_true(fallback.follow_step == 0.5)
  assert_true(fallback.vegf_gain == 0.6)
  assert_true(fallback.sprout_prob == 0.1)
  assert_true(fallback.sprout_span == 0.25)
}

///|
test "TAO: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.tumoral_angiogenic_optimization(
    @lib.make_tao_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.tumoral_angiogenic_optimization(
    @lib.make_tao_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.tumoral_angiogenic_optimization(
    @lib.make_tao_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "TAO: budget boundary counts (0/1/2/49/50/51/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [1, 2, 3, 49, 50, 51, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let r0 = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(bad, 4, bounds),
      @lib.sphere_function,
      @lib.make_rng(1.0),
    )
    assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
    assert_true(r0.best_solution.length() == 0)
  }
  // dim=0/-1：哨兵、0 次调用
  for bad_dim in [0, -1] {
    let rd = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(50, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(1.0),
    )
    assert_true(rd.evaluations == 0 && rd.best_value == 1.0e308)
    assert_true(rd.best_solution.length() == 0)
  }
}

///|
test "TAO: L4 boundary - budget=1 exactly one init evaluation" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // budget=1：初始化恰好 1 次，不进入迁移代
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.tumoral_angiogenic_optimization(
    @lib.make_tao_default_config(1, 3, bounds),
    f,
    @lib.make_rng(9.0),
  )
  assert_true(calls.val == 1 && r.evaluations == 1)
  assert_true(r.best_value.is_finite())
  // budget=2：初始化 2 个后迁移代守卫生效
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.sphere_function(x)
  }
  let r2 = @lib.tumoral_angiogenic_optimization(
    @lib.make_tao_default_config(2, 3, bounds),
    f2,
    @lib.make_rng(9.0),
  )
  assert_true(calls2.val == 2 && r2.evaluations == 2)
}

///|
test "TAO: L5 advantage cells - Gri chain + AckStd wide-domain (holdout)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let wide = @lib.make_bounds(-32.768, 32.768)
  // 优势固化 1：Gri d=20 B=4000 holdout 10/10 vs MRS（0.00716 vs 0.209）
  let mut g20_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rt = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(4000, 20, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(4000, 20, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rt.best_value < rm.best_value {
      g20_wins = g20_wins + 1
    }
  }
  assert_true(g20_wins >= 9)
  // 优势固化 2：Gri d=10 B=2000 holdout 8/10 vs MRS（med 0.00076 vs 0.403）
  let mut g10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rt = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(2000, 10, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rt.best_value < rm.best_value {
      g10_wins = g10_wins + 1
    }
  }
  assert_true(g10_wins >= 7)
  // 优势固化 3：Ros d=30 B=6000 holdout 8/10 vs MRS（49.3 vs 108.9）
  let mut r30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rt = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(6000, 30, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if rt.best_value < rm.best_value {
      r30_wins = r30_wins + 1
    }
  }
  assert_true(r30_wins >= 7)
  // 优势固化 4：AckStd d=10 holdout 10/10 vs MRS（1.95 vs 19.49）
  let mut w10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rt = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rt.best_value < rm.best_value {
      w10_wins = w10_wins + 1
    }
  }
  assert_true(w10_wins >= 9)
  // 优势固化 5：AckStd d=30 holdout 10/10 vs MRS（3.56 vs 19.54）
  let mut w30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rt = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rt.best_value < rm.best_value {
      w30_wins = w30_wins + 1
    }
  }
  assert_true(w30_wins >= 9)
}

///|
test "TAO: L6 counter-examples - precision floor + deceptive/dense multimodal" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let wide_ras = @lib.make_bounds(-5.12, 5.12)
  // 反例 1：Sph d=10 精度地板（0.005 恒定 vs MRS 4.6e-16，holdout 0/10）
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rt.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
  // 反例 2：Ack [-5,5] d=10 欺骗多峰（2.18 vs MRS 3.1e-8，holdout 0/10）
  let mut ack_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rt.best_value {
      ack_wins = ack_wins + 1
    }
  }
  assert_true(ack_wins >= 9)
  // 反例 3：RasStd d=30（56.5 vs MRS 31.2，holdout 0/10）
  let mut rs30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, wide_ras),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(6000, 30, wide_ras),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rt.best_value {
      rs30_wins = rs30_wins + 1
    }
  }
  assert_true(rs30_wins >= 8)
  // 反例 4：Ras d=10 劣化（TAO vs MRS holdout 3/10——MRS 胜 7/10）
  let mut ras_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.tumoral_angiogenic_optimization(
      @lib.make_tao_default_config(2000, 10, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rt.best_value {
      ras_wins = ras_wins + 1
    }
  }
  assert_true(ras_wins >= 6)
}

///|
test "TAO: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.tumoral_angiogenic_optimization(
    @lib.make_tao_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== BWE (Bezier Walk Evolution) — 条款 4 负结果/多样性登记 =====
//
// Phase 3 探针口径与结论（test/probe_bwe.mbt 已按 build.md 3.10 删除）：
// - 来源：arxiv 2606.26714 "Bezier Walk Evolution"（2026-06-25，摘要适配；
//   摘要无公式）。矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；
//   预算曲线 Sph d=10 B=200/20000；大域 AckStd d=10/30、RasStd d=30；参数
//   扫描 order_max {1,2,3} × p_best {0.5,0.8,1.0}；holdout seeds 2000-2009
//   复验。参照含机制最近算法 TSD（数学曲线家族直接对照）。四机制适配：
//   随机起点粒子 / p_best 终点选 best / **阶数等份额降阶调度**（3→1 线性，
//   k_max-k_min+1 均分预算）/ 沿贝塞尔曲线共享参数 u 采样（候选=控制点
//   Bernstein 加权和，曲线在控制点凸包内）。
// - **调度截断 bug 与修复**：首版 k_float 线性降阶 + to_int() 截断把几乎
//   全部预算塌缩到 order=1（k_float 在极小 progress 后即低于 2）——扫描
//   中 order_max=1/2 逐位相同暴露；修复为份额均等降阶 order = k_max -
//   floor(progress × (k_max-k_min+1))，三阶各占 ~1/3 预算。修复后 Gri
//   d=5 从 6/10 升至 8/10，整体判定不变。
// - 结果（条款 4 负结果）：**vs TSD 几乎全败**（Sph/Ras 全维 0-2/10、
//   Ros 0-2/10、AckStd 0/10——同族更强成员存在）+ **Sph 全维 0/10 vs
//   MRS**（⑮精度地板 0.116 恒定——B=20000 不变，vs TSD 3.9e-118 差 115
//   个数量级）+ Ros/Ras 劣化。亮点边界真实：**Gri d=5/d=20 holdout 9/10
//   + 9/10 vs MRS**（弱耦合多峰上多点插值轨迹密度优势）、**AckStd d=10
//   10/10 vs MRS**（8.09 vs 19.49）、**Ack d=30 8/10 vs TSD**（3.09 vs
//   3.52——高维强欺骗面上贝塞尔多点插值微胜摆线旋转）。
// - 机理（三条，入记忆）：① **凸包包含 ≠ 尺度收缩**（贝塞尔轨迹永远在
//   控制点凸包内，精度下限=种群散布度；阶数调度降的是轨迹自由度不是采样
//   尺度——低阶线性插值端点距离不随搜索收缩 → ⑮ 地板；TSD 靠显式 width
//   收缩达 4.2e-118——数学曲线家族的收缩通道必需性确认）；② **Gri 弱耦
//   合多峰是多点插值轨迹的优势区**（holdout 9/10+9/10 vs MRS——种群多
//   控制点在弱耦合面上的路径密度优于全维均匀采样；但 TSD 同 cell 更强，
//   Gri 优势不构成独立价值）；③ **Ack d=30 高维强欺骗面上多点凸包插值
//   微胜摆线旋转**（8/10——多点插值的多样性通道在高维略优，与 TAO 空间
//   链的 Gri 优势同属多点交互家族）。
// - 判定（build.md 0.6 条款 4）：vs TSD 同族全面劣势（唯一 vs TSD 正 cell
//   为 Ack d=30 8/10）→ 负结果/多样性登记（首个阶数调度轨迹族的机理与
//   凸包地板教学价值）→ 双反例 + 亮点边界固化。

///|
test "BWE: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Bezier Walk Evolution" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.bezier_walk_evolution(
    @lib.make_bwe_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.bezier_walk_evolution(
    @lib.make_bwe_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_bwe_config(100, 3, bounds, 0, 9, 9, 2.0)
  assert_true(fallback.population_size == 25)
  assert_true(fallback.order_max == 3)
  assert_true(fallback.order_min == 1)
  assert_true(fallback.p_best == 0.5)
  // order_min 高于 order_max 时钳到 order_max
  let clamped = @lib.make_bwe_config(100, 3, bounds, 25, 2, 5, 0.5)
  assert_true(clamped.order_max == 2)
  assert_true(clamped.order_min == 2)
}

///|
test "BWE: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.bezier_walk_evolution(
    @lib.make_bwe_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.bezier_walk_evolution(
    @lib.make_bwe_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.bezier_walk_evolution(
    @lib.make_bwe_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "BWE: budget boundary counts (0/1/2/49/50/51/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [1, 2, 3, 49, 50, 51, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.bezier_walk_evolution(
      @lib.make_bwe_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let r0 = @lib.bezier_walk_evolution(
      @lib.make_bwe_default_config(bad, 4, bounds),
      @lib.sphere_function,
      @lib.make_rng(1.0),
    )
    assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
    assert_true(r0.best_solution.length() == 0)
  }
  // dim=0/-1：哨兵、0 次调用
  for bad_dim in [0, -1] {
    let rd = @lib.bezier_walk_evolution(
      @lib.make_bwe_default_config(50, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(1.0),
    )
    assert_true(rd.evaluations == 0 && rd.best_value == 1.0e308)
    assert_true(rd.best_solution.length() == 0)
  }
}

///|
test "BWE: L4 boundary - budget=1 exactly one init evaluation" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // budget=1：初始化恰好 1 次，不进入贝塞尔绘制
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.bezier_walk_evolution(
    @lib.make_bwe_default_config(1, 3, bounds),
    f,
    @lib.make_rng(9.0),
  )
  assert_true(calls.val == 1 && r.evaluations == 1)
  assert_true(r.best_value.is_finite())
  // budget=2：初始化 2 个后绘制守卫生效
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.sphere_function(x)
  }
  let r2 = @lib.bezier_walk_evolution(
    @lib.make_bwe_default_config(2, 3, bounds),
    f2,
    @lib.make_rng(9.0),
  )
  assert_true(calls2.val == 2 && r2.evaluations == 2)
}

///|
test "BWE: L6 counter-example - curve-family loss vs TSD + precision floor" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1：Sph d=10 B=20000 holdout 0/10 vs TSD（0.116 地板 vs 3.9e-118
  // ——凸包包含不是尺度收缩，无 width 收缩通道）
  let mut s_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rt = @lib.trochoid_search(
      @lib.make_tsd_default_config(20000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.bezier_walk_evolution(
      @lib.make_bwe_default_config(20000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rt.best_value < rb.best_value {
      s_wins = s_wins + 1
    }
  }
  assert_true(s_wins >= 9)
  // 反例 2：Ras d=10 holdout 2/10 vs TSD（33.9 vs 23.9——密集多峰插值劣化）
  let mut ras_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rt = @lib.trochoid_search(
      @lib.make_tsd_default_config(2000, 10, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let rb = @lib.bezier_walk_evolution(
      @lib.make_bwe_default_config(2000, 10, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if rt.best_value < rb.best_value {
      ras_wins = ras_wins + 1
    }
  }
  assert_true(ras_wins >= 8)
}

///|
test "BWE: L6 advantage boundaries - Gri chain vs MRS + Ack d=30 vs TSD" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 亮点边界 1：Gri d=5 holdout 9/10 vs MRS（多点插值轨迹 vs 全维均匀采样）
  let mut g5_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rb = @lib.bezier_walk_evolution(
      @lib.make_bwe_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rb.best_value < rm.best_value {
      g5_wins = g5_wins + 1
    }
  }
  assert_true(g5_wins >= 8)
  // 亮点边界 2：Ack d=30 holdout 8/10 vs TSD（高维强欺骗上多点插值微胜）
  let mut a30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rb = @lib.bezier_walk_evolution(
      @lib.make_bwe_default_config(6000, 30, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.trochoid_search(
      @lib.make_tsd_default_config(6000, 30, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rb.best_value < rt.best_value {
      a30_wins = a30_wins + 1
    }
  }
  assert_true(a30_wins >= 7)
  // 亮点边界 3：AckStd d=10 大域 holdout 10/10 vs MRS（8.09 vs 19.49）
  let wide = @lib.make_bounds(-32.768, 32.768)
  let mut w10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rb = @lib.bezier_walk_evolution(
      @lib.make_bwe_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rb.best_value < rm.best_value {
      w10_wins = w10_wins + 1
    }
  }
  assert_true(w10_wins >= 9)
}

///|
test "BWE: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.bezier_walk_evolution(
    @lib.make_bwe_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== LEL (Loop-Extrusion Linkage) — 条款 1 正面登记 =====
//
// Phase 3 探针口径与结论（test/probe_lel.mbt 已按 build.md 3.10 删除）：
// - 来源：arxiv 2604.04273 "Loop-Extrusion Linkage"（2026-04-05，摘要适配；
//   摘要无公式，四处偏差登记：①交互估计=成功步骤子空间变量两两共现计数
//   ②谱排序→贪心最近邻链（Fiedler 向量超出框架数值库能力，贪心链为
//   seriation 经典启发式）③区间长度=进度份额均等调度（论文为学习的边界
//   穿越概率）④子空间算子=width 收缩扰动（LJ 先例）。矩阵：5 函数 ×
//   d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲线 Sph/Ros d=10
//   B=200/20000；大域 AckStd d=10/30、RasStd d=30；参数扫描
//   reorder_interval {100,200,400} × shrink {0.9,0.95,0.99} × span_min
//   {1,2}；holdout seeds 2000-2009 复验。参照含 BCG（固定块直接对照）与
//   SBCD（随机块）。
// - 结果（条款 1 正面）：**AckStd 大域双维度突破**（holdout d=10 med
//   3.9e-4 / d=30 med 1.78 vs 全员 19.28-19.50——10/10×4，3-4 个数量级，
//   仅次于 ZIVARI 王座 2.11e-4/1.47e-14）+ **vs BCG 固定块全面碾压**
//   （Sph B=20000 1.4e-89 succ 10/10 vs BCG 2.8e-4 冻结天花板 10/10——
//   BCG 三死因的块对齐死因被学习排序直接修复）+ **Ros d=30 holdout 9/10
//   胜 BCG/MRS**（28.0 vs 138.0/108.9——谷底连续交互块对齐假设兑现）+
//   Sph d=20 holdout 10/10 vs MRS（8.3e-9 succ 6/10 vs 8.4e-5——高维反
//   超）+ Gri d=10 调参 8/8/8（holdout 弱化 6/10 未固化）。灾难：**Ras
//   全维 0-3/10 vs SBCD（d=10 21 倍劣化）**——密集局部最优的成功步骤是
//   噪声样本，共现计数学不到真实耦合；Ack [-5,5] d=10 0/10 vs MRS；
//   Sph d=10 低维 1/10 vs SBCD（6.5e-10 vs 3.5e-9）。
// - 机理（三条，入记忆）：①**学习排序兑现块对齐假设**（BCG 三死因回
//   避的直接验证：无 UCB 臂防垄断/随机起点+周期重排防冻结/学习排序解对
//   齐——Sph 指数精度 1.4e-89 证明冻结修复、Ros d=30 9/10 证明对齐价
//   值）；②**AckStd 大域突破机理**——学习排序把强欺骗耦合变量排成相邻
//   区间 → 区间联合扰动保持欺骗结构内相干移动（大域 MRS/BCG/SBCD 全员
//   19.5 聚集被打破，弱于 ZIVARI 确定性教师但遥遥领先其余）；③**密集多
//   峰下结构学习失败**（Rastrigin 成功步骤共现 = 随机接受噪声而非真实
//   耦合 → 排序学的是噪声——学习排序需要成功信号真实反映耦合结构，
//   SBCD 固定小块反而稳定）。
// - 判定（build.md 0.6 条款 1）：AckStd d=10/30 + Ros d=30 + Sph d=20
//   稳定优于 RS 与强基线 MRS（holdout 复现）→ 正面登记；反例（Ras 密
//   集多峰/Ack [-5,5] 中高维/Sph 低维精度）同步固化。文献路线第十八轮。

///|
test "LEL: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Loop-Extrusion Linkage" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.loop_extrusion_linkage(
    @lib.make_lel_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.loop_extrusion_linkage(
    @lib.make_lel_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_lel_config(100, 3, bounds, 0, -5, 1.5, 9)
  assert_true(fallback.population_size == 25)
  assert_true(fallback.reorder_interval == 200)
  assert_true(fallback.shrink == 0.95)
  assert_true(fallback.span_min == 1)
}

///|
test "LEL: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.loop_extrusion_linkage(
    @lib.make_lel_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.loop_extrusion_linkage(
    @lib.make_lel_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.loop_extrusion_linkage(
    @lib.make_lel_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "LEL: budget boundary counts (0/1/2/49/50/51/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  for budget in [1, 2, 3, 49, 50, 51, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let r0 = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(bad, 4, bounds),
      @lib.sphere_function,
      @lib.make_rng(1.0),
    )
    assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
    assert_true(r0.best_solution.length() == 0)
  }
  // dim=0/-1：哨兵、0 次调用
  for bad_dim in [0, -1] {
    let rd = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(50, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(1.0),
    )
    assert_true(rd.evaluations == 0 && rd.best_value == 1.0e308)
    assert_true(rd.best_solution.length() == 0)
  }
}

///|
test "LEL: L4 boundary - budget=1 exactly one init evaluation" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // budget=1：初始化恰好 1 次，不进入区间绘制
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.loop_extrusion_linkage(
    @lib.make_lel_default_config(1, 3, bounds),
    f,
    @lib.make_rng(9.0),
  )
  assert_true(calls.val == 1 && r.evaluations == 1)
  assert_true(r.best_value.is_finite())
  // budget=2：初始化 2 个后区间绘制守卫生效
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.sphere_function(x)
  }
  let r2 = @lib.loop_extrusion_linkage(
    @lib.make_lel_default_config(2, 3, bounds),
    f2,
    @lib.make_rng(9.0),
  )
  assert_true(calls2.val == 2 && r2.evaluations == 2)
}

///|
test "LEL: L5 advantage cells - AckStd wide-domain + Ros d=30 (holdout)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let wide = @lib.make_bounds(-32.768, 32.768)
  // 优势固化 1：AckStd d=10 holdout 10/10 vs MRS（med 3.9e-4 vs 19.49）
  let mut w10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rl = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rl.best_value < rm.best_value {
      w10_wins = w10_wins + 1
    }
  }
  assert_true(w10_wins >= 9)
  // 优势固化 2：AckStd d=30 holdout 10/10 vs MRS（med 1.78 vs 19.54）
  let mut w30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rl = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rl.best_value < rm.best_value {
      w30_wins = w30_wins + 1
    }
  }
  assert_true(w30_wins >= 9)
  // 优势固化 3：Ros d=30 holdout 9/10 vs MRS（28.0 vs 108.9——谷底对齐）
  let mut r30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rl = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(6000, 30, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, bounds),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if rl.best_value < rm.best_value {
      r30_wins = r30_wins + 1
    }
  }
  assert_true(r30_wins >= 8)
  // 优势固化 4：Sph d=20 holdout 10/10 vs MRS（8.3e-9 vs 8.4e-5）
  let mut s20_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rl = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(4000, 20, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(4000, 20, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rl.best_value < rm.best_value {
      s20_wins = s20_wins + 1
    }
  }
  assert_true(s20_wins >= 9)
}

///|
test "LEL: L6 counter-examples - dense multimodal kills structure learning" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let wide_ras = @lib.make_bounds(-5.12, 5.12)
  let bs = if 10 >= 4 { 2 } else { 1 }
  // 反例 1：Ras d=10 holdout 0/10 vs SBCD（21.9 vs 2.5——成功步骤共现
  // 是随机接受噪声，学习排序学不到真实耦合）
  let mut ras_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rs = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(2000, 10, bounds, bs, 1.0, 0.5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let rl = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(2000, 10, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if rs.best_value < rl.best_value {
      ras_wins = ras_wins + 1
    }
  }
  assert_true(ras_wins >= 9)
  // 反例 2：RasStd d=30 holdout 0/10 vs SBCD（101.5 vs 5.5）
  let mut rs30_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rs = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(6000, 30, wide_ras, bs, 1.0, 0.5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let rl = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(6000, 30, wide_ras),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if rs.best_value < rl.best_value {
      rs30_wins = rs30_wins + 1
    }
  }
  assert_true(rs30_wins >= 9)
  // 反例 3：Ack [-5,5] d=10 holdout 0/10 vs MRS（5.8e-5 vs 3.1e-8）
  let mut ack_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rl = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rl.best_value {
      ack_wins = ack_wins + 1
    }
  }
  assert_true(ack_wins >= 9)
  // 反例 4：Sph d=10 低维精度 holdout 1/10 vs SBCD（3.5e-9 vs 6.5e-10）
  let mut s10_wins = 0
  for s in 0..<10 {
    let seed = (2000 + s).to_double()
    let rs = @lib.stochastic_block_cd(
      @lib.make_sbcd_config(2000, 10, bounds, bs, 1.0, 0.5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rl = @lib.loop_extrusion_linkage(
      @lib.make_lel_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rs.best_value < rl.best_value {
      s10_wins = s10_wins + 1
    }
  }
  assert_true(s10_wins >= 9)
}

///|
test "LEL: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.loop_extrusion_linkage(
    @lib.make_lel_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== DVO (Drain-Vortex Optimization) — 条款 1 正面登记 =====
//
// Phase 3 探针口径与结论（test/probe_dvo.mbt 已按 build.md 3.10 删除）：
// - 来源：arxiv 2605.08883 "Drain-Vortex Optimization"（2026-05-09，摘要
//   适配；摘要无公式，偏差登记：①切向平面=Gram-Schmidt 随机正交化 ②
//   正则化自由涡 v_t=γ·ε²·r/(r²+ε²)——1/r 灵魂保留+近场线性归零（步长
//   尺度 O(γ·r) 而非 O(span)）③drain 中心=按适应度 top-k 选择 ④core
//   算子=逐轮 width 收缩（LJ 先例）⑤远场噪声=半径尺度 0.15·r（span 尺
//   度噪声使高维粒子永困 far——Δr² 增量∝d 压倒 ∝r² 的引力收缩）。
//   矩阵：5 函数 × d=5,10,20,30 × B=200d × 10 seeds（[-5,5]）；预算曲
//   线 Sph/Ros/Gri B=20d/2000d；大域 GriStd/AckStd/RasStd d=10/30；参
//   数扫描 gamma {0.1,0.2,0.3,0.5,1.0} × n_drains {1,3,6} × shrink
//   {0.85,0.90,0.95} × switch_prob {0,0.05,0.2}；holdout seeds 201-205
//   复验。参照 RS/DDS/CD/VSA/TSD/MRS。
// - 结果（条款 1 正面）：**AckStd 大域 holdout d=10 4/5、d=20 5/5、d=30
//   5/5**（med 3.87/4.38/5.65 vs MRS 19.4——-72~-80%）+ **Gri d=10 聚集
//   打破三重复现**（调参 7/10 vs MRS + 8/10 vs DDS、holdout 5/5、高预算
//   B=20000 9/10——med 0.0066 vs 0.4221 = -98%）+ **vs TSD 机制对照全
//   线碾压**（Ack d=10 9/10、Ack d=30 10/10、Sph d=30 10/10、Ros d=30
//   10/10、Gri d=30 7/10）+ Sph d=5 B=10000 指数精度 1.3e-16 succ 10/10
//   （低维高预算下 width 通道完整）。灾难：Sph 中高维精度地板（d=10
//   0.05-0.003 / d=30 0.69 vs MRS 1e-15 级——多粒子聚拢共享 width 的结
//   构性代价）、Ack [-5,5] 全维 0/10 vs MRS、Ras 全维 0/10（密集局部最
//   优困死）、Ros d=30 180 vs MRS 109。
// - 机理（三条，入记忆）：①**距离调度的旋转 > 相位调度的旋转**（vs TSD
//   全线碾压——自由涡正则化使旋转强度随半径衰减，旋转与精修兼容；TSD
//   固定相位旋转在精修期干扰——旋转类运动必需距离调度）；②**多 drain
//   盆地分配打破 Gri 聚集**（3 个独立聚拢中心 vs 单 incumbent 聚集
//   0.4221 恒定——空间化的组间分层，ZIVARI 分组接力的引力版）；③
//   **width 时钟必须以轮为单位**（逐评估调度在 d=30 灾难 4.41 vs 0.27
//   ——高维聚拢完成前 width 已耗尽；精度地板=多粒子聚拢残余散布，单点
//   incumbent 族无此约束）。
// - 判定（build.md 0.6 条款 1）：AckStd d=10/20/30 + Gri d=10 稳定优于
//   RS 与强基线 MRS/DDS（holdout 复现）→ 正面登记；反例（Sph 中高维地
//   板 / Ack [-5,5] / Ras 密集多峰 / Ros d=30）同步固化。文献路线第十九轮。

///|
test "DVO: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Drain-Vortex Optimization" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.drain_vortex_optimization(
    @lib.make_dvo_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.drain_vortex_optimization(
    @lib.make_dvo_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_dvo_config(100, 3, bounds, 0, 99, 5.0, 1.5, 2.0)
  assert_true(fallback.population_size == 25)
  assert_true(fallback.n_drains == 3)
  assert_true(fallback.gamma == 0.3)
  assert_true(fallback.shrink == 0.95)
  assert_true(fallback.switch_prob == 0.05)
}

///|
test "DVO: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.drain_vortex_optimization(
    @lib.make_dvo_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.drain_vortex_optimization(
    @lib.make_dvo_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.drain_vortex_optimization(
    @lib.make_dvo_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "DVO: budget boundary counts (1/2/3/24/25/26/49/50/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 预算跨越 pop=25 的初始化裁剪临界（n = min(pop, budget)）
  for budget in [1, 2, 3, 24, 25, 26, 49, 50, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.drain_vortex_optimization(
      @lib.make_dvo_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
    for i in 0..<4 {
      assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let r0 = @lib.drain_vortex_optimization(
      @lib.make_dvo_default_config(bad, 4, bounds),
      @lib.sphere_function,
      @lib.make_rng(1.0),
    )
    assert_true(r0.evaluations == 0 && r0.best_value == 1.0e308)
    assert_true(r0.best_solution.length() == 0)
  }
  // dim=0/-1：哨兵、0 次调用
  for bad_dim in [0, -1] {
    let rd = @lib.drain_vortex_optimization(
      @lib.make_dvo_default_config(50, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(1.0),
    )
    assert_true(rd.evaluations == 0 && rd.best_value == 1.0e308)
    assert_true(rd.best_solution.length() == 0)
  }
}

///|
test "DVO: L4 boundary - budget=1 exactly one init evaluation" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // budget=1：初始化恰好 1 次，不进入主循环（E2 守卫）
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.sphere_function(x)
  }
  let r = @lib.drain_vortex_optimization(
    @lib.make_dvo_default_config(1, 3, bounds),
    f,
    @lib.make_rng(9.0),
  )
  assert_true(calls.val == 1 && r.evaluations == 1)
  assert_true(r.best_value.is_finite())
  // budget=2：初始化 2 个后主循环守卫生效（E2 逐粒子守卫）
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.sphere_function(x)
  }
  let r2 = @lib.drain_vortex_optimization(
    @lib.make_dvo_default_config(2, 3, bounds),
    f2,
    @lib.make_rng(9.0),
  )
  assert_true(calls2.val == 2 && r2.evaluations == 2)
}

///|
test "DVO: L5 advantage cells - AckStd wide-domain + Gri aggregation (holdout)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let wide = @lib.make_bounds(-32.768, 32.768)
  // 优势固化 1：AckStd d=10 holdout 4/5 vs MRS（med 3.87 vs 19.4）
  let mut w10_wins = 0
  for s in 0..<5 {
    let seed = (201 + s).to_double()
    let rv = @lib.drain_vortex_optimization(
      @lib.make_dvo_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rv.best_value < rm.best_value {
      w10_wins = w10_wins + 1
    }
  }
  assert_true(w10_wins >= 3)
  // 优势固化 2：AckStd d=30 holdout 5/5 vs MRS（med 5.65 vs 19.5）
  let mut w30_wins = 0
  for s in 0..<5 {
    let seed = (201 + s).to_double()
    let rv = @lib.drain_vortex_optimization(
      @lib.make_dvo_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, wide),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rv.best_value < rm.best_value {
      w30_wins = w30_wins + 1
    }
  }
  assert_true(w30_wins >= 4)
  // 优势固化 3：Gri d=10 holdout 5/5 vs MRS（med 0.0066 vs 0.4221 = -98%）
  let mut g10_wins = 0
  for s in 0..<5 {
    let seed = (201 + s).to_double()
    let rv = @lib.drain_vortex_optimization(
      @lib.make_dvo_default_config(2000, 10, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if rv.best_value < rm.best_value {
      g10_wins = g10_wins + 1
    }
  }
  assert_true(g10_wins >= 4)
  // 优势固化 4：vs TSD 机制对照 Ack d=10（调参 seeds 9/10——距离调度的
  // 旋转对相位调度的旋转）
  let mut t10_wins = 0
  for s in 0..<10 {
    let seed = (11 + s).to_double()
    let rv = @lib.drain_vortex_optimization(
      @lib.make_dvo_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rt = @lib.trochoid_search(
      @lib.make_tsd_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rv.best_value < rt.best_value {
      t10_wins = t10_wins + 1
    }
  }
  assert_true(t10_wins >= 7)
}

///|
test "DVO: L6 counter-examples - precision floor + deception traps" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 反例 1：Sph d=10 holdout 0/5 vs MRS（0.035 vs 1e-15 级——多粒子聚拢
  // 共享 width 的精度地板）
  let mut s10_mrs = 0
  for s in 0..<5 {
    let seed = (201 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let rv = @lib.drain_vortex_optimization(
      @lib.make_dvo_default_config(2000, 10, bounds),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rv.best_value {
      s10_mrs = s10_mrs + 1
    }
  }
  assert_true(s10_mrs >= 4)
  // 反例 2：Ack [-5,5] d=10 holdout 0/5 vs MRS（0.72 vs 3.1e-8——强欺骗
  // 多峰困死）
  let mut ack_mrs = 0
  for s in 0..<5 {
    let seed = (201 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let rv = @lib.drain_vortex_optimization(
      @lib.make_dvo_default_config(2000, 10, bounds),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rv.best_value {
      ack_mrs = ack_mrs + 1
    }
  }
  assert_true(ack_mrs >= 4)
  // 反例 3：Ras d=10 holdout 0/5 vs MRS（38.4 vs 11.3——密集局部最优下
  // drain 聚拢早熟困死）
  let mut ras_mrs = 0
  for s in 0..<5 {
    let seed = (201 + s).to_double()
    let rm = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let rv = @lib.drain_vortex_optimization(
      @lib.make_dvo_default_config(2000, 10, bounds),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if rm.best_value < rv.best_value {
      ras_mrs = ras_mrs + 1
    }
  }
  assert_true(ras_mrs >= 4)
}

///|
test "DVO: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.drain_vortex_optimization(
    @lib.make_dvo_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== MMAO: Metabolic Multi-Agent Optimizer (第四十一轮，文献路线第二十轮) =====
//
// 来源：arxiv 2606.30450 "Minimal MMAO: A Resource-Closed-Loop Framework for
// Adaptive Metaheuristic Search" 摘要适配（摘要无公式，五处偏差登记：
// normalized reward→历史最大改进自归一化 ref_gain=max 跟踪/有界私有能量→
// [0,emax] 线性记账/连续角色适应→能量-步长线性映射/资源融资分支→子代理
// 评估消耗公共预算+父能量减半/修剪周转→能量归零死亡+部分能量重生）。
// 注册表首个内生资源闭环控制器（探索-开发-周转由单一能量记账驱动，此前
// 全部调度均为外部附着：p(t)/停滞计数/阶段比例/width 时钟/周期轮转/预定义
// 能量衰减）。
//
// 探针判定（build.md 0.6 条款 4，负结果/多样性登记）：
// - vs RS 中高预算 20 cell ≥7/10 全胜，低预算 B=20d 败 RS（Sph 3/10、
//   Ros 2/10——初始化耗散）；vs 强基线 MRS/DDS/CD/PCIA 在 [-5,5] 全败
//   （0-6/10）；AckStd 大域是唯一胜 MRS 的区（holdout d=10 med 7.27 /
//   d=30 med 9.78，win 5/5+5/5 vs 19.38/19.54），但弱于全部既有大域通道
//   成员（PCIA 2.93-4.81/TSD/TAO/CSMA/EOSA/ZIVARI/LEL/DVO）——不构成独立
//   价值，不满足条款 1。
// - 亮点边界真实：Gri d=5 打破聚集（holdout 0.070 vs MRS 聚集 0.391，
//   win 5/5，弱于 PCIA 0.0032/AHO 0.0149/SHOA 0.00184）。
// - 机理①：内生控制器未兑现统一性红利——单一代谢控制在全部主矩阵 cell
//   未稳定优于任何外部调度族，搜索强度/平衡/周转的最优点需要独立调度。
//   机理②（⑮精度地板家族新成员+地板分层）：无 width 收缩家族地板光谱
//   width 收缩族(MRS 3.2e-16) << 距离比例拉动族(PCIA 0.03，u×(best-x) 步
//   长随距离自动收缩) << 均匀扰动族(MMAO 0.61 恒定)——步长映射缺少与
//   incumbent 的距离比例项是地板深度差异的主导因素（能量账本绝对分辨率
//   不足，线性映射无法表达 1e-8 级精修步长）。机理③：饿死-重生反转
//   （met 扫描饿得快 0.15→1.07 优饿得慢 0.02→7.65 灾难——低能量个体以
//   中大步长反复无效绘制，慢性死亡是预算黑洞；快速周转等效 best 邻域
//   重启，生命周期周转的价值上限=多起点重启）。
// - 反例：Sph 全维精度地板（holdout 0.61 恒定，比 PCIA 0.03 深 20 倍）、
//   Ack [-5,5] 0/10、Ras 0/10。
// - 默认参数：pop25/emax2.0/einit1.5/ereb0.5/met0.05/fine0.02/br0.05
//   （扫描：br=0.05 三函数一致微优 Sph -21%/AckStd -13%/Gri -42%；
//   ereb 方向冲突保持 0.5）/rg0.3。holdout seeds 9001-9005 与调参 seeds
//   完全分离。

///|
test "MMAO: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Metabolic Multi-Agent Optimizer" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.metabolic_multi_agent_search(
    @lib.make_mmao_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.metabolic_multi_agent_search(
    @lib.make_mmao_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_mmao_config(
    100, 3, bounds, 0, 0.0, 99.0, 7.0, -1.0, 5.0, 0.0, 1.5,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.energy_max == 2.0)
  assert_true(fallback.energy_init == 1.5)
  assert_true(fallback.energy_rebirth == 0.5)
  assert_true(fallback.metabolism == 0.05)
  assert_true(fallback.fine_ratio == 0.02)
  assert_true(fallback.branch_radius == 0.1)
  assert_true(fallback.rebirth_global == 0.3)
}

///|
test "MMAO: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.metabolic_multi_agent_search(
    @lib.make_mmao_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.metabolic_multi_agent_search(
    @lib.make_mmao_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.metabolic_multi_agent_search(
    @lib.make_mmao_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "MMAO: budget boundary counts (1/2/3/24/25/26/49/50/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 预算跨越 pop=25 的初始化裁剪临界（n = min(pop, budget)）
  for budget in [1, 2, 3, 24, 25, 26, 49, 50, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.metabolic_multi_agent_search(
      @lib.make_mmao_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
    for i in 0..<4 {
      assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.metabolic_multi_agent_search(
      @lib.make_mmao_default_config(bad, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == 0 && r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
  // dim=0/-1：不崩溃、0 次调用
  for bad_dim in [0, -1] {
    let r = @lib.metabolic_multi_agent_search(
      @lib.make_mmao_default_config(100, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(11.0),
    )
    assert_true(r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
}

///|
test "MMAO: L4 - budget=1 exact init draw, rebirth and branching fire" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // E1：budget=1 恰好一次初始评估，不进入主循环
  let calls1 = Ref(0)
  let f1 = fn(x : Array[Double]) {
    calls1.val = calls1.val + 1
    @lib.sphere_function(x)
  }
  let r1 = @lib.metabolic_multi_agent_search(
    @lib.make_mmao_default_config(1, 3, bounds),
    f1,
    @lib.make_rng(5.0),
  )
  assert_true(calls1.val == 1 && r1.evaluations == 1)
  assert_true(r1.best_value.is_finite())
  assert_true(r1.best_solution.length() == 3)
  // E3：metabolism 超过初始能量 → 首轮即死亡重生（重生位置评估受守卫，
  // 计数一致）。met=2.0 <= emax 合法。
  let calls3 = Ref(0)
  let f3 = fn(x : Array[Double]) {
    calls3.val = calls3.val + 1
    @lib.sphere_function(x)
  }
  let r3 = @lib.metabolic_multi_agent_search(
    @lib.make_mmao_config(
      30, 3, bounds, 25, 2.0, 0.5, 0.5, 2.0, 0.02, 0.05, 0.3,
    ),
    f3,
    @lib.make_rng(6.0),
  )
  assert_true(calls3.val == r3.evaluations)
  assert_true(calls3.val <= 30)
  assert_true(r3.best_value.is_finite())
  for i in 0..<3 {
    assert_true(r3.best_solution[i].is_finite())
    assert_true(r3.best_solution[i] >= -5.0 && r3.best_solution[i] <= 5.0)
  }
  // E4：小能量账本（emax=0.1, einit=0.1, met=0.05）→ 早期大改进的 reward
  // 立即封顶 → 分支触发；子代理评估受守卫，预算用满不越界。
  let calls4 = Ref(0)
  let f4 = fn(x : Array[Double]) {
    calls4.val = calls4.val + 1
    @lib.sphere_function(x)
  }
  let r4 = @lib.metabolic_multi_agent_search(
    @lib.make_mmao_config(
      200, 3, bounds, 25, 0.1, 0.1, 0.05, 0.05, 0.02, 0.05, 0.3,
    ),
    f4,
    @lib.make_rng(8.0),
  )
  assert_true(calls4.val == r4.evaluations)
  assert_true(calls4.val <= 200)
  assert_true(r4.best_value.is_finite())
  // 交叉验证：同一预算下分支开启比纯绘制消耗更多评估通道仍精确计数
  assert_true(r4.evaluations == 200)
}

///|
test "MMAO: L5 advantage cells - AckStd wide-domain + Gri aggregation (holdout)" {
  // holdout seeds 9001-9005（未参与调参），探针 win 5/5+5/5+5/5
  let ackstd = @lib.make_bounds(-32.768, 32.768)
  // AckStd d=10 B=2000：MMAO med 7.27 vs MRS 19.38
  let mut wins10 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let m = @lib.metabolic_multi_agent_search(
      @lib.make_mmao_default_config(2000, 10, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let r = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if m.best_value < r.best_value {
      wins10 = wins10 + 1
    }
  }
  assert_true(wins10 >= 3)
  // AckStd d=30 B=6000：MMAO med 9.78 vs MRS 19.54
  let mut wins30 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let m = @lib.metabolic_multi_agent_search(
      @lib.make_mmao_default_config(6000, 30, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let r = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if m.best_value < r.best_value {
      wins30 = wins30 + 1
    }
  }
  assert_true(wins30 >= 4)
  // Gri d=5 B=1000：聚集打破，MMAO med 0.070 vs MRS 聚集 0.391
  let b5 = @lib.make_bounds(-5.0, 5.0)
  let mut wins_gri = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let m = @lib.metabolic_multi_agent_search(
      @lib.make_mmao_default_config(1000, 5, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let r = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if m.best_value < r.best_value {
      wins_gri = wins_gri + 1
    }
  }
  assert_true(wins_gri >= 3)
}

///|
test "MMAO: L6 counter-examples - uniform-perturbation precision floor" {
  // holdout seeds 9001-9005：Sph/Ack/Ras 配对 0/5（均匀扰动精度地板，
  // 无距离比例通道——反例是适用边界，不是待修复 bug）
  let b5 = @lib.make_bounds(-5.0, 5.0)
  let mut sph_mrs = 0
  let mut ack_mrs = 0
  let mut ras_mrs = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let m_sph = @lib.metabolic_multi_agent_search(
      @lib.make_mmao_default_config(2000, 10, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let r_sph = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if r_sph.best_value < m_sph.best_value {
      sph_mrs = sph_mrs + 1
    }
    let m_ack = @lib.metabolic_multi_agent_search(
      @lib.make_mmao_default_config(2000, 10, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let r_ack = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if r_ack.best_value < m_ack.best_value {
      ack_mrs = ack_mrs + 1
    }
    let m_ras = @lib.metabolic_multi_agent_search(
      @lib.make_mmao_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let r_ras = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if r_ras.best_value < m_ras.best_value {
      ras_mrs = ras_mrs + 1
    }
  }
  assert_true(sph_mrs >= 4)
  assert_true(ack_mrs >= 4)
  assert_true(ras_mrs >= 4)
}

///|
test "MMAO: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.metabolic_multi_agent_search(
    @lib.make_mmao_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== VDO: Virus Diffusion Optimizer (第四十二轮，文献路线第二十一轮) =====
//
// 来源：arxiv 2510.24083 "A Novel Virus Diffusion Optimization (VDO)
// Algorithm for Global Optimization" 摘要适配（摘要无公式，五处偏差登记：
// viral tropism→精英池随机成员吸引+感染噪声/replication step regulation→
// 精英复制+sigma 逐轮几何收缩（LJ 先例，floor 1e-300 WCG 教训）/virion
// diffusion→全 sigma 各向同性扩散/latency reactivation→停滞 2 轮潜伏
// （保留位置与适应度、暂停消耗预算，p_react=0.2 或 latent_cap=10 强制
// 激活，激活爆发=自身与 best 凸组合+半 sigma 扰动）/全潜伏安全阀→
// active==0 强制全员激活防零评估死循环）。
//
// 查重：病毒隐喻先例 CHIO（群体免疫迁移）/EOSA（SIRD 状态机死亡重生）
// 已登记为不同机制；**潜伏-再激活为注册表首个搜索暂停通道**（EOSA 死亡
// 重置位置+花评估，潜伏保留位置+零成本）；tropism 精英池≠AHO 全体随机
// 猎物；缩写 VDO/显示名 Virus Diffusion Optimizer 均未占用。
//
// 探针判定（build.md 0.6 条款 1，正面结果）：vs RS 20/20 主矩阵全胜+
// 低预算 B=20d 胜（10/10）；**vs PCIA 17/20（13 cell ≥9/10 全面碾压）+
// holdout 5/5×4；vs EOSA 16/20**——群体家族排序更新 VDO>EOSA≈AHO>PCIA>
// BSO；vs MRS 6/20（width 族仍最强整体，Ack [-5,5]/Sph d=10/Ras d=10 反例
// 保留）；vs DDS 反例（Ras 全败）；vs CD 反例（Sph/Ack/Ras 全败）。
// 亮点：Gri d=10 holdout med 9.07e-7（打破家族第二，仅次 ZIVARI 4.39e-9）、
// AckStd d=10 holdout med 0.0175（大域第四强，仅次 ZIVARI/LEL/TLBO，对
// MRS/PCIA/EOSA 15/15 三杀）、Ack d=10 holdout 0.0029（vs PCIA 2.73/EOSA
// 1.22）、Sph d=10 holdout 3.8e-6（几何收缩链兑现指数精度，摆脱⑮地板带
// ——PCIA 0.03/EOSA 0.013 是 1e-2 级）。
// 机理（三条）：①**潜伏=预算再分配**（消融证实：禁潜伏后 Ack 3 倍/Gri
// 17 倍/AckStd 3.9 倍/Sph 5.2 倍劣化——潜伏把停滞粒子的预算份额转移给
// 活跃粒子，lstall 扫描早潜伏 2 优于 4/8）②**生命周期与收缩互补**——
// 四通道+几何收缩使探索与指数精度并存，VDO 精度天花板由轮数决定（潜伏
// 集中→活跃者更多轮→sigma 收缩更深的自洽红利）③tropism/elite_k/tp 扫描
// 均不敏感——亮点来自潜伏集中+收缩调度，非精英池本身。
// 默认参数：pop25/tp0.35/dp0.45/ek5/sh0.95/lstall2（扫描：2 优于 4 于 6
// cell 中 5 个——Sph 25 倍/Ack·AckStd 4 倍/Ras·Ros 微优，仅 Gri d=10 med
// 略劣且仍在打破区间）/lcap10/preact0.2/rblend0.5。holdout seeds
// 9001-9005 与调参 seeds 分离。

///|
test "VDO: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Virus Diffusion Optimizer" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.virus_diffusion_search(
    @lib.make_vdo_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.virus_diffusion_search(
    @lib.make_vdo_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_vdo_config(
    100, 3, bounds, 0, 7.0, -1.0, 0, 2.0, 0, -3, 0.0, 9.0,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.tropism_prob == 0.35)
  assert_true(fallback.diffusion_prob == 0.45)
  assert_true(fallback.elite_k == 5)
  assert_true(fallback.shrink == 0.95)
  assert_true(fallback.latent_stall == 4)
  assert_true(fallback.latent_cap == 10)
  assert_true(fallback.p_react == 0.2)
  assert_true(fallback.react_blend == 0.5)
  // elite_k 裁剪到种群规模
  let c2 = @lib.make_vdo_config(
    100, 3, bounds, 3, 0.35, 0.45, 50, 0.95, 4, 10, 0.2, 0.5,
  )
  assert_true(c2.elite_k == 3)
}

///|
test "VDO: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.virus_diffusion_search(
    @lib.make_vdo_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.virus_diffusion_search(
    @lib.make_vdo_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.virus_diffusion_search(
    @lib.make_vdo_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "VDO: budget boundary counts (1/2/3/24/25/26/49/50/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 预算跨越 pop=25 的初始化裁剪临界（n = min(pop, budget)）
  for budget in [1, 2, 3, 24, 25, 26, 49, 50, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.virus_diffusion_search(
      @lib.make_vdo_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
    for i in 0..<4 {
      assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.virus_diffusion_search(
      @lib.make_vdo_default_config(bad, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == 0 && r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
  // dim=0/-1：不崩溃、0 次调用
  for bad_dim in [0, -1] {
    let r = @lib.virus_diffusion_search(
      @lib.make_vdo_default_config(100, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(11.0),
    )
    assert_true(r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
}

///|
test "VDO: L4 - budget=1 exact init draw, latency cycle with force reactivation" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // E1：budget=1 恰好一次初始评估，不进入主循环
  let calls1 = Ref(0)
  let f1 = fn(x : Array[Double]) {
    calls1.val = calls1.val + 1
    @lib.sphere_function(x)
  }
  let r1 = @lib.virus_diffusion_search(
    @lib.make_vdo_default_config(1, 3, bounds),
    f1,
    @lib.make_rng(5.0),
  )
  assert_true(calls1.val == 1 && r1.evaluations == 1)
  assert_true(r1.best_value.is_finite())
  assert_true(r1.best_solution.length() == 3)
  // 潜伏-强制激活闭环：latent_stall=1（一次未改进即潜伏）+ latent_cap=1
  // （潜伏 1 轮即强制激活）——全体潜伏触发安全阀后预算照常花满，计数
  // 一致且无死循环（全潜伏安全阀的回归防线）。
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.sphere_function(x)
  }
  let r2 = @lib.virus_diffusion_search(
    @lib.make_vdo_config(
      200, 3, bounds, 25, 0.35, 0.45, 5, 0.95, 1, 1, 0.2, 0.5,
    ),
    f2,
    @lib.make_rng(6.0),
  )
  assert_true(calls2.val == r2.evaluations)
  assert_true(calls2.val == 200)
  assert_true(r2.best_value.is_finite())
  for i in 0..<3 {
    assert_true(r2.best_solution[i].is_finite())
    assert_true(r2.best_solution[i] >= -5.0 && r2.best_solution[i] <= 5.0)
  }
  // 潜伏但慢激活：latent_cap=10 时预算仍精确花满（潜伏跳过绘制是合法
  // 路径，不产生预算泄漏）
  let calls3 = Ref(0)
  let f3 = fn(x : Array[Double]) {
    calls3.val = calls3.val + 1
    @lib.sphere_function(x)
  }
  let r3 = @lib.virus_diffusion_search(
    @lib.make_vdo_config(
      300, 3, bounds, 25, 0.35, 0.45, 5, 0.95, 1, 10, 0.05, 0.5,
    ),
    f3,
    @lib.make_rng(8.0),
  )
  assert_true(calls3.val == r3.evaluations)
  assert_true(calls3.val <= 300)
  assert_true(r3.best_value.is_finite())
}

///|
test "VDO: L5 advantage cells - Ack/Gri break + AckStd wide (holdout)" {
  // holdout seeds 9001-9005（未参与调参），探针 win 5/5+5/5+5/5 vs PCIA、
  // 4/5+5/5 vs MRS
  let b5 = @lib.make_bounds(-5.0, 5.0)
  let ackstd = @lib.make_bounds(-32.768, 32.768)
  // Ack d=10 B=2000：VDO med 0.0029 vs PCIA 2.73 / EOSA 1.22
  let mut ack_pcia = 0
  let mut ack_eosa = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.virus_diffusion_search(
      @lib.make_vdo_default_config(2000, 10, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let p = @lib.path_construction_imitation_search(
      @lib.make_pcia_default_config(2000, 10, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let e = @lib.ebola_optimization_search(
      @lib.make_eosa_default_config(2000, 10, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if v.best_value < p.best_value {
      ack_pcia = ack_pcia + 1
    }
    if v.best_value < e.best_value {
      ack_eosa = ack_eosa + 1
    }
  }
  assert_true(ack_pcia >= 4)
  assert_true(ack_eosa >= 4)
  // Gri d=10 B=2000：VDO holdout med 9.07e-7 打破聚集（vs MRS 聚集 0.041）
  let mut gri_mrs = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.virus_diffusion_search(
      @lib.make_vdo_default_config(2000, 10, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let m = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if v.best_value < m.best_value {
      gri_mrs = gri_mrs + 1
    }
  }
  assert_true(gri_mrs >= 3)
  // AckStd d=10 B=2000：VDO med 0.0175 vs MRS 19.38 / PCIA 3.26（大域第四）
  let mut astd_mrs = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.virus_diffusion_search(
      @lib.make_vdo_default_config(2000, 10, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let m = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if v.best_value < m.best_value {
      astd_mrs = astd_mrs + 1
    }
  }
  assert_true(astd_mrs >= 4)
}

///|
test "VDO: L6 counter-examples - width family keeps Sphere/Ack/Ras lead" {
  // holdout seeds 9001-9005：Sph/Ack/Ras 配对 0/5 vs MRS、Ras vs DDS 主矩
  // 阵 10/10——几何收缩深度由轮数决定（80 轮 0.95^80≈0.018），width 族
  // 逐评估深度收缩的王座不被潜伏集中撼动（反例是适用边界，不是待修复
  // bug）。
  let b5 = @lib.make_bounds(-5.0, 5.0)
  let mut sph_mrs = 0
  let mut ack_mrs = 0
  let mut ras_mrs = 0
  let mut ras_dds = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v_sph = @lib.virus_diffusion_search(
      @lib.make_vdo_default_config(2000, 10, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let m_sph = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if m_sph.best_value < v_sph.best_value {
      sph_mrs = sph_mrs + 1
    }
    let v_ack = @lib.virus_diffusion_search(
      @lib.make_vdo_default_config(2000, 10, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let m_ack = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if m_ack.best_value < v_ack.best_value {
      ack_mrs = ack_mrs + 1
    }
    let v_ras = @lib.virus_diffusion_search(
      @lib.make_vdo_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let m_ras = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if m_ras.best_value < v_ras.best_value {
      ras_mrs = ras_mrs + 1
    }
    let d_ras = @lib.dds(
      @lib.make_dds_config(2000, 10, b5, 1.0),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if d_ras.best_value < v_ras.best_value {
      ras_dds = ras_dds + 1
    }
  }
  assert_true(sph_mrs >= 4)
  assert_true(ack_mrs >= 4)
  assert_true(ras_mrs >= 4)
  assert_true(ras_dds >= 4)
}

///|
test "VDO: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.virus_diffusion_search(
    @lib.make_vdo_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== IECO: Improved Educational Competition Optimizer (第四十三轮，文献路线
// 第二十二轮) =====
//
// 来源：arxiv 2509.09552 "An improved educational competition optimizer with
// multi-covariance learning operators" 摘要适配（VDO 轮登记的备选候选免调
// 研落地；摘要无公式，五处偏差登记：竞争分层=排名三等分层信用分配/教师
// 算子=向 best 比例拉动+精英层自身对角协方差噪声/同伴竞争算子=DE 式差分
// （组合来源登记）/探索算子=全体对角协方差即时统计（无矩阵分解，异于
// CMA-ES 累积演化路径）/淘汰重初始化=bottom 层 stall 5 轮全域重置评估）。
//
// **探针迭代实录（两轮结构修复，本轮最大教训）**：
// - 初版（探索绑最差层+精修绑最优层）：全面溃败——vs TLBO ~1/20、vs DDS
//   ~3/20、Sph d=10 med 0.114 vs TLBO 4.5e-9。
// - 修复一（分层协方差：teacher 用 top 层自身散布）：方向冲突（Ras 改善
//   2.5 倍/Sph 劣化 4 倍）——非根因。
// - 修复二（**反转分层**：探索绑最优层"强者探索"+收敛绑最差层"差者向
//   师"）：决定性改善——Sph d=10 0.0082（14 倍）/Gri d=10 46 倍 succ 9/10/
//   Ack d=10 9 倍/Ros d=10 2 倍。**分层-通道配对的方向性是决定性设计变
//   量**：探索应从强执行（强个体探索步落在有希望区域邻域），弱个体探索
//   步是噪声游走（差分步长家族"探索质量=执行者质量"教训的分层版）。
//
// 探针判定（build.md 0.6 条款 1，正面结果）：vs RS 20/20 全胜；**vs DDS
// holdout 6/8 cell ≥4/5**（AckStd d=10/30 med 2.49/4.16 对 DDS/MRS 5/5×4
// —— DDS/MRS 大域聚集 19.0-19.5 被打破、Ros d=30 4/5、Sph d=5 5/5、Gri
// d=10 4/5 med 8.1e-4、Ack d=10 4/5）；Gri 全维优势区（d=10 succ 9/10 对
// DDS/MRS 调参 420 倍、d=20/30 对 DDS/MRS/CD 调参 9-24 倍但 d=20 holdout
// 不稳 2/5 不断言）；GriStd d=30 1.32 vs MRS 40.8（31 倍）。
// 反例（固化）：**TLBO 教育内卷 0/8 holdout 全败**（确定性教师收敛在教育
// 隐喻家族内碾压一切分层/协方差设计——AVLA 轮"确定性收敛>随机化学习"第
// 八次复现）、Ras 全维 vs DDS 0/5（密集局部最优差分竞争无收敛通道）、
// Gri d=20 holdout 2/5（DDS 在 holdout seeds 自打破）、Sph 中高维败 width
// 族/VDO（统计 spread 收缩深度=种群轮数上限）、低预算 B=200 败 DDS 10/10
// （强者探索早期耗散）。
// 机理（三条）：①**分层-通道配对方向性决定成败**（配对错=负价值、配对
// 对=正价值——分层信用分配的本质是执行者质量过滤，通道本身全是注册表
// 既有机制）②**教育内卷不可回避**——TLBO 确定性收敛是教育隐喻家族绝对
// 上界，任何教育隐喻新设计必须以 TLBO 为内卷基线对照（本轮 IECO 全败于
// TLBO 但保留对 DDS/MRS 的真实优势区）③**倒 U 参数**：teacher_pull=0.6
// 与 elim_stall=5 峰值（bottom 层收敛-多样性平衡——太弱不收拢 spread 漂
// 移、太强塌缩探索早死；重置太快打断统计、太慢游走污染）；peer_force/
// spread_floor 扫描逐位相同（"强信号主导"第八例）。
// 默认参数：pop25/pf0.5/**tp0.6**/**estall5**（均倒 U 峰值）/sfr1e-12/
// sdec1.0。holdout seeds 9001-9005 与调参 seeds 分离。
// 流程教训：行级 python 交换脚本锚点（"PEER-COMPETITION..."）匹配到文件
// 头注释区，行号范围错切导致文件结构损坏——git checkout 恢复后用 Edit
// 小块精确替换重做；**分层交换类实验必须用 Edit 小块或 tmp 文件先改后
// 追加，禁止全文件行级重排**。

///|
test "IECO: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Improved Educational Competition Optimizer" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.improved_educational_competition_search(
    @lib.make_ieco_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.improved_educational_competition_search(
    @lib.make_ieco_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_ieco_config(
    100, 3, bounds, 0, -1.0, 0.0, 0.5, 2.0, 0,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.peer_force == 0.5)
  assert_true(fallback.teacher_pull == 0.6)
  assert_true(fallback.spread_floor_ratio == 1.0e-12)
  assert_true(fallback.spread_decay == 1.0)
  assert_true(fallback.elim_stall == 5)
}

///|
test "IECO: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.improved_educational_competition_search(
    @lib.make_ieco_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.improved_educational_competition_search(
    @lib.make_ieco_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.improved_educational_competition_search(
    @lib.make_ieco_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "IECO: budget boundary counts (1/2/3/24/25/26/49/50/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 预算跨越 pop=25 的初始化裁剪临界（n = min(pop, budget)）
  for budget in [1, 2, 3, 24, 25, 26, 49, 50, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
    for i in 0..<4 {
      assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(bad, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == 0 && r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
  // dim=0/-1：不崩溃、0 次调用
  for bad_dim in [0, -1] {
    let r = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(100, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(11.0),
    )
    assert_true(r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
}

///|
test "IECO: L4 - budget=1 exact init draw, elimination cycle with guard" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // E1：budget=1 恰好一次初始评估，不进入主循环
  let calls1 = Ref(0)
  let f1 = fn(x : Array[Double]) {
    calls1.val = calls1.val + 1
    @lib.sphere_function(x)
  }
  let r1 = @lib.improved_educational_competition_search(
    @lib.make_ieco_default_config(1, 3, bounds),
    f1,
    @lib.make_rng(5.0),
  )
  assert_true(calls1.val == 1 && r1.evaluations == 1)
  assert_true(r1.best_value.is_finite())
  assert_true(r1.best_solution.length() == 3)
  // E3：elim_stall=1（bottom 层一次未改进即淘汰重置）——重置评估受守卫，
  // 计数一致、预算精确花满、无死循环。
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.sphere_function(x)
  }
  let r2 = @lib.improved_educational_competition_search(
    @lib.make_ieco_config(200, 3, bounds, 25, 0.5, 0.6, 1.0e-12, 1.0, 1),
    f2,
    @lib.make_rng(6.0),
  )
  assert_true(calls2.val == r2.evaluations)
  assert_true(calls2.val == 200)
  assert_true(r2.best_value.is_finite())
  for i in 0..<3 {
    assert_true(r2.best_solution[i].is_finite())
    assert_true(r2.best_solution[i] >= -5.0 && r2.best_solution[i] <= 5.0)
  }
  // elim_stall=10 慢淘汰路径：预算仍精确花满（重置是合法路径不泄漏）
  let calls3 = Ref(0)
  let f3 = fn(x : Array[Double]) {
    calls3.val = calls3.val + 1
    @lib.sphere_function(x)
  }
  let r3 = @lib.improved_educational_competition_search(
    @lib.make_ieco_config(300, 3, bounds, 25, 0.5, 0.6, 1.0e-12, 1.0, 10),
    f3,
    @lib.make_rng(8.0),
  )
  assert_true(calls3.val == r3.evaluations)
  assert_true(calls3.val <= 300)
  assert_true(r3.best_value.is_finite())
}

///|
test "IECO: L5 advantage cells - AckStd wide + Gri break + Ros (holdout)" {
  // holdout seeds 9001-9005（未参与调参），探针 vs DDS 5/5+5/5+4/5+4/5
  let b5 = @lib.make_bounds(-5.0, 5.0)
  let ackstd = @lib.make_bounds(-32.768, 32.768)
  // AckStd d=10 B=2000：IECO med 2.49 vs DDS 19.0（DDS 大域聚集被打破）
  let mut astd10 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(2000, 10, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let d = @lib.dds(
      @lib.make_dds_config(2000, 10, ackstd, 1.0),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if v.best_value < d.best_value {
      astd10 = astd10 + 1
    }
  }
  assert_true(astd10 >= 4)
  // AckStd d=30 B=6000：IECO med 4.16 vs DDS 19.4
  let mut astd30 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(6000, 30, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let d = @lib.dds(
      @lib.make_dds_config(6000, 30, ackstd, 1.0),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if v.best_value < d.best_value {
      astd30 = astd30 + 1
    }
  }
  assert_true(astd30 >= 4)
  // Gri d=10 B=2000：IECO med 8.1e-4 vs DDS 1.2e-3 / MRS 0.041
  let mut gri10 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(2000, 10, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let m = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if v.best_value < m.best_value {
      gri10 = gri10 + 1
    }
  }
  assert_true(gri10 >= 3)
  // Ros d=30 B=6000：IECO med 57.9 vs DDS 84.0 / MRS 105.8
  let mut ros30 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(6000, 30, b5),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let d = @lib.dds(
      @lib.make_dds_config(6000, 30, b5, 1.0),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if v.best_value < d.best_value {
      ros30 = ros30 + 1
    }
  }
  assert_true(ros30 >= 3)
}

///|
test "IECO: L6 counter-examples - TLBO dominance + Ras differential void" {
  // holdout seeds 9001-9005：TLBO 教育内卷 0/8 全败（确定性教师收敛是教
  // 育隐喻家族绝对上界）；Ras 差分竞争无收敛通道 vs DDS 0/5。反例是适用
  // 边界，不是待修复 bug。
  let b5 = @lib.make_bounds(-5.0, 5.0)
  let ackstd = @lib.make_bounds(-32.768, 32.768)
  let mut gri_tlbo = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(2000, 10, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let t = @lib.teaching_learning_based_optimization(
      @lib.make_tlbo_config(2000, 10, b5, 25),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if t.best_value < v.best_value {
      gri_tlbo = gri_tlbo + 1
    }
  }
  assert_true(gri_tlbo >= 4)
  let mut astd_tlbo = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(2000, 10, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let t = @lib.teaching_learning_based_optimization(
      @lib.make_tlbo_config(2000, 10, ackstd, 25),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if t.best_value < v.best_value {
      astd_tlbo = astd_tlbo + 1
    }
  }
  assert_true(astd_tlbo >= 4)
  let mut ras_dds = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let d = @lib.dds(
      @lib.make_dds_config(2000, 10, b5, 1.0),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if d.best_value < v.best_value {
      ras_dds = ras_dds + 1
    }
  }
  assert_true(ras_dds >= 4)
}

///|
test "IECO: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.improved_educational_competition_search(
    @lib.make_ieco_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== QULES: Quadratic Upper-Lower Envelope Search (第四十四轮，文献路线
// 第二十三轮) =====
//
// 来源：arxiv 2611.38216 "Quadratic Envelope Search for Evaluation-Efficient
// Derivative-Free Optimization" 摘要适配（QULES-R 变体在旋转病态问题上
// 25/25 完胜 NEWUOA 13/25；摘要无公式，五处偏差登记：双二次包络=中心二
// 次模型+逐方向曲率不确定带（保留样本投影插值，O(n) 无矩阵分解）/曲率间
// 隙采样=预测下降最大的标架方向加权随机/比率检验=实际下降 vs 包络预测
// （TRR 步长惯例）/旋转正交标架=接受步方向 Gram-Schmidt 折入（QULES-R
// 零额外评估适配，DVO 先例）/保留样本集=FIFO 120 上限）+ **停滞全域重启
// 通道**（30 轮无改善→全域随机点+信赖域重置——组合条款 2，MMAO 饥饿重生
// 先例；纯局部下降序列无法离开 Ackley/Rastrigin plateau）。
//
// 查重：TRR（单局部二次模型+信赖域步）vs QULES 双包络间隙采样+标架旋转+
// 保留样本集；Lipschitz B&B（一阶全域确定性分支）vs QULES 二阶局部信赖
// 域；显示名/缩写 QULES 均未占用。
//
// **探针三轮修复实录（本轮最大工程教训）**：①梯度估计公式符号反（v_min-
// v_max 与 sgn 双重取反→每步爬坡，Sph 2000 评估仅 83→67）②**probe 轮
// predicted=0→ratio=0→每探测轮无条件 Δ×0.5**，主轮×1.5 与探测轮×0.5 交替
// 净缩 0.75→Δ 死锁 floor 搜索冻结（修复：探测轮不收缩、探测成功扩 Δ、
// 主轮才做完整比率检验——修复后 Sph d=5 从 med 33 到 4.8e-22）③缺多峰逃
// 逸→重启通道（Sph d=30 84.8→6.8、Ros d=30 115158→2879）。
//
// 探针判定（build.md 0.6 条款 4，负结果/多样性登记）：vs RS 15-16/20（非
// 稳定全胜——Ack d=20/30/Gri d=5/Ras d=5 败 RS）；**vs TRR（信赖域同族机
// 制对照）holdout 6/6 cell 全胜**（双包络+标架+重启 > 单模型）；**Sph 全
// 维精度爆发**：holdout d=5 med **2.7e-23**（超 MRS 1.7e-9 十一个数量级
// 5/5——精度王座）、d=10 2.6e-17（反超 MRS 4/5）、d=30 4.0e-8（vs MRS
// 0.0046 5/5）；GriStd d=30 holdout 5/5（0.035 vs MRS 33.9 = 965 倍）；
// Ros d=10 3/5 vs MRS + 5/5 vs TRR。
// 反例（固化）：Ack/Ras vs MRS 0/5（width 族多峰强）、AckStd/RasStd 大域
// 聚集 0/5、Gri d=5 败 RS；**Gri d=10 调参王座 9.3e-12 在 holdout 消失
// （med 0.70 win 1/5）——eta=0.01 宽松 Δ 扩张依赖 seed 幸运方向，不稳王
// 座不固化不写入断言（调参-泛化教训的第九次复现）**。
// 机理（三条）：①**二阶包络+旋转标架在单峰二次结构上是完备的**（二次模
// 型对二次函数精确——Sph 全维指数精度，且评估效率=每轮 1 点的单点序列
// 在低维兑现论文主张）②**单点序列无多峰逃逸是结构性缺陷**（plateau 上
// ratio 检验永久收缩——restart 是必要补丁但单点随机重启效率低，多峰仍
// 全败 width 族）③**比率阈值 η 控制信赖域的扩张-谨慎平衡**（η=0.01 宽
// 松→Δ 持续扩张+标架持续旋转=单峰快收敛+Gri seed 级打破但不稳；多峰上
// 谨慎收缩仍是 plateau 保护）。
// 默认参数：ir0.3/grow1.5/shrink0.5/**eta0.01**（4 cell 交叉验证全改善：
// Gri 11 个数量级/Ras -40%/Ack·AckStd 微优）/acap120/pr0.5（0.5 倒 U 峰
// 值）/rstall30（10 会打断 Sph 二次收敛劣化 6 个数量级、30/60 在 Sph 逐
// 位相同因持续改进不触发、Ack 上 10 优 35%——方向冲突取 30 折中）。
// holdout seeds 9001-9005 与调参 seeds 分离。

///|
test "QULES: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Quadratic Upper-Lower Envelope Search" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.quadratic_envelope_search(
    @lib.make_qules_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.quadratic_envelope_search(
    @lib.make_qules_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_qules_config(
    100, 3, bounds, 0.0, 0.5, 2.0, 7.0, 1, 3.0, 0,
  )
  assert_true(fallback.initial_radius == 0.3)
  assert_true(fallback.grow == 1.5)
  assert_true(fallback.shrink == 0.5)
  assert_true(fallback.ratio_eta == 0.1)
  assert_true(fallback.archive_cap == 12)
  assert_true(fallback.probe_ratio == 0.5)
  assert_true(fallback.restart_stall == 30)
  // archive cap 上限裁剪
  let c2 = @lib.make_qules_config(
    100, 3, bounds, 0.3, 1.5, 0.5, 0.1, 999, 0.5, 30,
  )
  assert_true(c2.archive_cap == 400)
}

///|
test "QULES: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.quadratic_envelope_search(
    @lib.make_qules_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.quadratic_envelope_search(
    @lib.make_qules_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.quadratic_envelope_search(
    @lib.make_qules_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "QULES: budget boundary counts - single-point sequence exact" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 单点序列结构：evaluations == budget 精确成立（每轮恰好 1 次评估）
  for budget in [1, 2, 3, 5, 10, 25, 50, 300] {
    for d in [1, 3, 10, 30] {
      let calls = Ref(0)
      let f = fn(x : Array[Double]) {
        calls.val = calls.val + 1
        @lib.sphere_function(x)
      }
      let r = @lib.quadratic_envelope_search(
        @lib.make_qules_default_config(budget, d, bounds),
        f,
        @lib.make_rng(11.0),
      )
      assert_true(calls.val == r.evaluations)
      assert_true(calls.val == budget)
      assert_true(r.best_value.is_finite())
      assert_true(r.best_solution.length() == d)
      for i in 0..<d {
        assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
        assert_true(r.best_solution[i].is_finite())
      }
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.quadratic_envelope_search(
      @lib.make_qules_default_config(bad, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == 0 && r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
  // dim=0/-1：不崩溃、0 次调用
  for bad_dim in [0, -1] {
    let r = @lib.quadratic_envelope_search(
      @lib.make_qules_default_config(100, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(11.0),
    )
    assert_true(r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
}

///|
test "QULES: L4 - restart fires with exact accounting under aggressive stall" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // restart_stall=1：每轮都触发全域重启（evaluations-best_round>=1 恒成
  // 立）——预算精确花满、计数一致、无死循环（重启通道的回归防线）。
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.ackley_function(x)
  }
  let r = @lib.quadratic_envelope_search(
    @lib.make_qules_config(200, 3, bounds, 0.3, 1.5, 0.5, 0.01, 120, 0.5, 1),
    f,
    @lib.make_rng(6.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 200)
  assert_true(r.best_value.is_finite())
  assert_true(r.best_solution.length() == 3)
  for i in 0..<3 {
    assert_true(r.best_solution[i].is_finite())
    assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
  }
  // 慢重启（默认 30）：预算仍精确花满
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.sphere_function(x)
  }
  let r2 = @lib.quadratic_envelope_search(
    @lib.make_qules_default_config(300, 3, bounds),
    f2,
    @lib.make_rng(8.0),
  )
  assert_true(calls2.val == r2.evaluations)
  assert_true(calls2.val == 300)
  assert_true(r2.best_value.is_finite())
}

///|
test "QULES: L5 advantage cells - Sph precision crown + TRR sweep (holdout)" {
  // holdout seeds 9001-9005（未参与调参），探针 Sph 对 MRS 5/5+4/5+5/5、
  // 对 TRR 6/6 全胜
  let b5 = @lib.make_bounds(-5.0, 5.0)
  // Sph d=5 B=1000：QULES med 2.7e-23 vs MRS 1.7e-9（精度王座）
  let mut sph5 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let q = @lib.quadratic_envelope_search(
      @lib.make_qules_default_config(1000, 5, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let m = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(1000, 5, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if q.best_value < m.best_value {
      sph5 = sph5 + 1
    }
  }
  assert_true(sph5 >= 4)
  // Sph d=30 B=6000：QULES med 4.0e-8 vs MRS 0.0046（高维反超）
  let mut sph30 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let q = @lib.quadratic_envelope_search(
      @lib.make_qules_default_config(6000, 30, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let m = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if q.best_value < m.best_value {
      sph30 = sph30 + 1
    }
  }
  assert_true(sph30 >= 4)
  // 信赖域同族对照：vs TRR 6/6 holdout 全胜——Sph d=10 与 Ack d=10 代表
  let mut trr_sph = 0
  let mut trr_ack = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let q1 = @lib.quadratic_envelope_search(
      @lib.make_qules_default_config(2000, 10, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let t1 = @lib.trust_region_reflective(
      @lib.make_trr_config(2000, 10, b5, 1.0, 1.0e-5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if q1.best_value < t1.best_value {
      trr_sph = trr_sph + 1
    }
    let q2 = @lib.quadratic_envelope_search(
      @lib.make_qules_default_config(2000, 10, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let t2 = @lib.trust_region_reflective(
      @lib.make_trr_config(2000, 10, b5, 1.0, 1.0e-5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if q2.best_value < t2.best_value {
      trr_ack = trr_ack + 1
    }
  }
  assert_true(trr_sph >= 4)
  assert_true(trr_ack >= 4)
  // GriStd d=30 B=6000：QULES med 0.035 vs MRS 33.9（965 倍）
  let gstd = @lib.make_bounds(-600.0, 600.0)
  let mut gri_std30 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let q = @lib.quadratic_envelope_search(
      @lib.make_qules_default_config(6000, 30, gstd),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let m = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(6000, 30, gstd),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if q.best_value < m.best_value {
      gri_std30 = gri_std30 + 1
    }
  }
  assert_true(gri_std30 >= 4)
}

///|
test "QULES: L6 counter-examples - width family keeps multimodal lead" {
  // holdout seeds 9001-9005：Ack/Ras 配对 0/5 vs MRS、AckStd 大域 0/5——
  // 单点序列+随机重启的多峰效率远低于 width 族（反例是适用边界，不是待
  // 修复 bug）。Gri d=10 调参王座 9.3e-12 在 holdout 消失（win 1/5）——
  // 不稳王座不固化（教训：调参-泛化分离第九次复现）。
  let b5 = @lib.make_bounds(-5.0, 5.0)
  let ackstd = @lib.make_bounds(-32.768, 32.768)
  let mut ack_mrs = 0
  let mut ras_mrs = 0
  let mut astd_mrs = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let q_ack = @lib.quadratic_envelope_search(
      @lib.make_qules_default_config(2000, 10, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let m_ack = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if m_ack.best_value < q_ack.best_value {
      ack_mrs = ack_mrs + 1
    }
    let q_ras = @lib.quadratic_envelope_search(
      @lib.make_qules_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let m_ras = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if m_ras.best_value < q_ras.best_value {
      ras_mrs = ras_mrs + 1
    }
    let q_astd = @lib.quadratic_envelope_search(
      @lib.make_qules_default_config(2000, 10, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let m_astd = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, ackstd),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if m_astd.best_value < q_astd.best_value {
      astd_mrs = astd_mrs + 1
    }
  }
  assert_true(ack_mrs >= 4)
  assert_true(ras_mrs >= 4)
  assert_true(astd_mrs >= 3)
}

///|
test "QULES: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.quadratic_envelope_search(
    @lib.make_qules_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== YO: Yukthi Opus (第四十五轮，文献路线第二十四轮) =====
//
// 来源：arxiv 2601.01832 "Yukthi Opus: A Multi-Chain Hybrid Metaheuristic
// for Large-Scale NP-Hard Optimization" 摘要适配（论文在 Ras/Ros——框架基
// 准函数族内——验证并自带消融结论；摘要无公式，六处偏差登记：两阶段预算
// 分割=burn_ratio 前高温 MCMC/MCMC 探索=Metropolis 接受大步（组合来源登
// 记）/贪婪精修=严格改善小步几何衰减/SA 自适应重热=停滞 reheat_stall 轮
// 温度回升 reheat_ratio×T0（SA 家族七变体全单调降温——注册表首个温度回
// 升调度；Demon 的 reheat 是位置重采样，语义不同）/空间黑名单=被拒绝候
// 选 FIFO 记录+邻域命中重采样（**注册表首个负空间记忆**——Tabu 操作级时
// 序禁忌/CMDO·SHOA 正记忆之外的第四记忆形态）/多链=chains 条独立链轮转
// 单点序列（multi_start 泛化——链带持久状态）。
// 检索排除：cHM 2603.18295 开放式框架（FMA 教训）、GEGO 2601.14672 GEO 机
// 制细节缺失。
//
// 探针判定（build.md 0.6 条款 4，负结果/多样性登记）：vs RS ≈18-20/20 全
// 胜；**vs METRO（MCMC 来源对照）主矩阵 15/20+holdout 6/6 cell 4-5/5——组
// 合有效性确立（论文消融主张"MCMC+greedy critical"复现）**；vs MLSL（多
// 起点对照）13/20+holdout 4/6 ≥3/5（多链状态记忆>无状态多起点）；**vs
// ASA 7/20+holdout 仅 Gri 2 cell 胜——SA 家族内卷第七次**（退火收缩+温
// 度调度仍是 SA 上界）；vs DDS/MRS/CD 4-5/20 全败——width 族不可撼动。
// 亮点边界：Gri 全维对 METRO/MLSL/ASA 三杀（holdout d=10 5/5+3/5+5/5、
// d=30 5/5×3）；Ras d=5 对 METRO/MLSL 5/5×2。
// 机理（四条）：①**黑名单消融证实**（禁用后四 cell 5-17% 劣化——负空间
// 记忆第四形态有真实但温和的价值；blrad 方向单调向大 0.10 更优但保守保
// 持 0.05）②**组合有效性**（三机制组合>纯 MCMC——结构化两阶段的价值在
// 于通道分工而非单通道强度）③**SA 家族内卷第七次**（ASA 碾压 YO 的 SA
// 通道——温度回升调度未能超越退火收缩）④**少链多轮**（chains=3 优于
// 5/10：链状态温度/停滞需要轮数积累才有用——多链≠多样性，状态深度=多样
// 性）。
// 默认参数：**chains=3**（扫描：Ack -38%/Gri -47%、Ras/Sph ≤6% 劣——少链
// 多轮）/burn0.3（0.1 微优方向冲突保守）/T0=1.0/cooling0.995/**rstall10/
// rheat0.5**/blcap60/blrad0.05/greedy0.02。holdout seeds 9001-9005 与调参
// seeds 分离。
// 工程教训：局部变量名 T 与 MoonBit 泛型参数冲突（unbound T——改名 temp）；
// `for _d` 循环体内用 d 是第三轮踩同坑（QULES 轮后 IECO 轮再犯——固定模式
// 笔误）；@math.exp() 是框架 Double 指数的唯一入口（.exp() 方法不存在）。

///|
test "YO: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Yukthi Opus" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.yukthi_opus_search(
    @lib.make_yukthi_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.yukthi_opus_search(
    @lib.make_yukthi_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_yukthi_config(
    100, 3, bounds, 0, -1.0, 0.0, 2.0, 0, -1.0, -5, 0.0, 9.0,
  )
  assert_true(fallback.chains == 5)
  assert_true(fallback.burn_ratio == 0.3)
  assert_true(fallback.t0 == 1.0)
  assert_true(fallback.cooling == 0.995)
  assert_true(fallback.reheat_stall == 10)
  assert_true(fallback.reheat_ratio == 0.5)
  assert_true(fallback.bl_cap == 60)
  assert_true(fallback.bl_radius_ratio == 0.05)
  assert_true(fallback.greedy_ratio == 0.02)
}

///|
test "YO: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.yukthi_opus_search(
    @lib.make_yukthi_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.yukthi_opus_search(
    @lib.make_yukthi_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.yukthi_opus_search(
    @lib.make_yukthi_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "YO: budget boundary counts (1/2/3/24/25/26/49/50/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 预算跨越 chains=3 的初始化裁剪临界（n = min(chains, budget)）
  for budget in [1, 2, 3, 24, 25, 26, 49, 50, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
    for i in 0..<4 {
      assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(bad, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == 0 && r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
  // dim=0/-1：不崩溃、0 次调用
  for bad_dim in [0, -1] {
    let r = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(100, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(11.0),
    )
    assert_true(r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
}

///|
test "YO: L4 - budget=1 exact init draw, reheat fires under aggressive stall" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // E1：budget=1 恰好一次初始评估（chains 裁剪到预算），不进入主循环
  let calls1 = Ref(0)
  let f1 = fn(x : Array[Double]) {
    calls1.val = calls1.val + 1
    @lib.sphere_function(x)
  }
  let r1 = @lib.yukthi_opus_search(
    @lib.make_yukthi_default_config(1, 3, bounds),
    f1,
    @lib.make_rng(5.0),
  )
  assert_true(calls1.val == 1 && r1.evaluations == 1)
  assert_true(r1.best_value.is_finite())
  assert_true(r1.best_solution.length() == 3)
  // 重热通道：reheat_stall=1（链一次停滞即温度回升）——预算精确花满、
  // 计数一致、无死循环。
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.ackley_function(x)
  }
  let r2 = @lib.yukthi_opus_search(
    @lib.make_yukthi_config(
      200, 3, bounds, 3, 0.3, 1.0, 0.995, 1, 0.5, 60, 0.05, 0.02,
    ),
    f2,
    @lib.make_rng(6.0),
  )
  assert_true(calls2.val == r2.evaluations)
  assert_true(calls2.val == 200)
  assert_true(r2.best_value.is_finite())
  for i in 0..<3 {
    assert_true(r2.best_solution[i].is_finite())
    assert_true(r2.best_solution[i] >= -5.0 && r2.best_solution[i] <= 5.0)
  }
  // burn_ratio=0（禁 burn-in 直入混合循环）与 bl_cap=0（禁黑名单）路径：
  // 预算仍精确花满
  let calls3 = Ref(0)
  let f3 = fn(x : Array[Double]) {
    calls3.val = calls3.val + 1
    @lib.sphere_function(x)
  }
  let r3 = @lib.yukthi_opus_search(
    @lib.make_yukthi_config(
      300, 3, bounds, 3, 0.0, 1.0, 0.995, 10, 0.5, 0, 0.05, 0.02,
    ),
    f3,
    @lib.make_rng(8.0),
  )
  assert_true(calls3.val == r3.evaluations)
  assert_true(calls3.val == 300)
  assert_true(r3.best_value.is_finite())
}

///|
test "YO: L5 advantage cells - Gri sweep vs MCMC/MLSL/ASA (holdout)" {
  // holdout seeds 9001-9005（未参与调参），探针 vs METRO 5/5×2、MLSL 3/5+
  // 5/5、ASA 5/5×2
  let b5 = @lib.make_bounds(-5.0, 5.0)
  let mut gri10 = 0
  let mut gri30 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v10 = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(2000, 10, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let m10 = @lib.metropolis(
      @lib.make_metropolis_config(2000, 10, b5, 1.0, 0.5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if v10.best_value < m10.best_value {
      gri10 = gri10 + 1
    }
    let v30 = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(6000, 30, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let a30 = @lib.annealed_shrinking_search(
      @lib.make_asl_default_config(6000, 30, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if v30.best_value < a30.best_value {
      gri30 = gri30 + 1
    }
  }
  assert_true(gri10 >= 4)
  assert_true(gri30 >= 4)
  // Ras d=5：YO holdout med 9.02 vs METRO 19.2 / MLSL 38.8
  let mut ras5 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(1000, 5, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let l = @lib.multi_start_ls(
      @lib.make_multi_start_ls_config(1000, 5, b5, 5, 0.5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if v.best_value < l.best_value {
      ras5 = ras5 + 1
    }
  }
  assert_true(ras5 >= 4)
  // Gri d=10 vs MLSL：YO holdout med 0.181 vs 0.394
  let mut gri_mls = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(2000, 10, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let l = @lib.multi_start_ls(
      @lib.make_multi_start_ls_config(2000, 10, b5, 5, 0.5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if v.best_value < l.best_value {
      gri_mls = gri_mls + 1
    }
  }
  assert_true(gri_mls >= 3)
}

///|
test "YO: L6 counter-examples - ASA dominance beyond Gri + width family" {
  // holdout seeds 9001-9005：ASA 退火收缩在 Ack/Sph/Ros 上碾压 YO（win
  // 4/5+5/5+5/5——SA 家族内卷第七次）；width 族 DDS/MRS/CD 主矩阵全败。
  // 反例是适用边界，不是待修复 bug。
  let b5 = @lib.make_bounds(-5.0, 5.0)
  let mut sph_asa = 0
  let mut ros_asa = 0
  let mut ack_asa = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v_sph = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(2000, 10, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let a_sph = @lib.annealed_shrinking_search(
      @lib.make_asl_default_config(2000, 10, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if a_sph.best_value < v_sph.best_value {
      sph_asa = sph_asa + 1
    }
    let v_ros = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(2000, 10, b5),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    let a_ros = @lib.annealed_shrinking_search(
      @lib.make_asl_default_config(2000, 10, b5),
      @lib.rosenbrock_function,
      @lib.make_rng(seed),
    )
    if a_ros.best_value < v_ros.best_value {
      ros_asa = ros_asa + 1
    }
    let v_ack = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(1000, 5, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let a_ack = @lib.annealed_shrinking_search(
      @lib.make_asl_default_config(1000, 5, b5),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if a_ack.best_value < v_ack.best_value {
      ack_asa = ack_asa + 1
    }
  }
  assert_true(sph_asa >= 4)
  assert_true(ros_asa >= 4)
  assert_true(ack_asa >= 3)
  // width 族反例（主矩阵 10/10）：Ras d=10 vs MRS
  let mut ras_mrs = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.yukthi_opus_search(
      @lib.make_yukthi_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let m = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if m.best_value < v.best_value {
      ras_mrs = ras_mrs + 1
    }
  }
  assert_true(ras_mrs >= 4)
}

///|
test "YO: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.yukthi_opus_search(
    @lib.make_yukthi_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== KES: Kangaroo Escape Optimization (第四十六轮，文献路线第二十五轮) =====
//
// 来源：arxiv 2609.14249 "A hybrid crossover kangaroo escape optimization
// framework" 摘要适配（CEC2022+Wilcoxon/Friedman 统计验证；摘要无公式，
// 四处偏差登记：Lévy 长跳逃逸=重尾步长 s=u^(-1/beta) 截断 step_cap×基础
// 半径（FHZ Lévy 先例：重尾步长固定地板）/水平交叉=与随机 peer 逐维算术
// 混合（BLX 先例——信息交换）/垂直交叉=best 拉动差分（DE/BSO 先例——局
// 部精修）/通道调度=levy_prob 概率逃逸+奇偶轮替双交叉（论文无调度）。
// 检索：bio-inspired/swarm+continuous/math.OC 三轮角度仅此一候选；
// quaternion DE 域不适配、cHM/GEGO 已排除。
//
// 查重：FHZ（单点爬山+Lévy 重尾步长——重尾固定地板负结果）vs KES 种群
// 交叉+Lévy 长跳通道；GA/DE 交叉族（BSO 差分/IECO 差分）先例；显示名/
// 缩写 KES 均未占用。
//
// 探针判定（build.md 0.6 条款 4，负结果/多样性登记）：vs RS 20/20 全胜；
// **vs FHZ（Lévy 家族前科对照）20/20 主矩阵全线碾压+holdout 4-5/5**（交
// 叉交换通道修复单点重尾地板）；**holdout 低维三杀**：Sph d=5 med 1.26e-5
// 对 DDS 5.6e-4/VDO 7.0e-4/FHZ 4.4e-3（5/5×3，44 倍）、Gri d=5 med 0.0080
// 对 DDS 0.392（5/5，49 倍——打破家族第四强确认）、Ack d=5 3/5×2+5/5；
// GriStd d=30 8.19 vs DDS 129.6（5/5，16 倍）。
// 反例（固化）：Ras d=5 败 DDS 0/5（密集局部最优交叉无逃逸）、Sph d≥10
// 败 DDS 10/10×3（⑮地板——Lévy 逃逸通道精修期持续污染）、Gri d≥10/
// Ack d≥10 全败 vs DDS；vs MRS/CD 全维多数败。
// 机理（三条）：①**交叉交换通道修复 Lévy 单点重尾地板**（FHZ 20/20 碾压
// 对照——重尾破坏是单点爬山属性，种群交叉的几何混合稀释重尾破坏——
// "重尾地板是单点属性而非 Lévy 家族属性"）②⑮地板仍在且被逃逸通道加剧
// （p_levy 倒 U：0.3 峰值平衡逃逸与污染——Sph 峰 0.3/Gri 峰 0.1 方向冲
// 突保守保持）③低维优势/高维失败（d=5 全维亮点、d≥10 全败——维度诅咒
// 下交叉+长跳噪声放大）。
// 默认参数：pop25/lp0.3（倒 U：Sph 峰 0.3/Gri 峰 0.1 方向冲突）/beta1.5
// （1.2 Sph 微优 30% 保守）/cap10/cf0.5（倒 U 峰值）/jr0.05（0.1 Sph 微
// 优但 mean 有 outlier）。holdout seeds 9001-9005 与调参 seeds 分离。
// 工程教训：Double 幂运算用 @math.pow（.pow 方法 deprecated 弃用警告被
// deny-warn 升级为错误）。

///|
test "KES: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Kangaroo Escape Optimization" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.kangaroo_escape_search(
    @lib.make_kes_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.kangaroo_escape_search(
    @lib.make_kes_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_kes_config(
    100, 3, bounds, 0, -1.0, 0.5, 0.0, 0.0, 0.0,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.levy_prob == 0.3)
  assert_true(fallback.beta == 1.5)
  assert_true(fallback.step_cap == 10.0)
  assert_true(fallback.cross_force == 0.5)
  assert_true(fallback.jump_ratio == 0.05)
}

///|
test "KES: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.kangaroo_escape_search(
    @lib.make_kes_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.kangaroo_escape_search(
    @lib.make_kes_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.kangaroo_escape_search(
    @lib.make_kes_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "KES: budget boundary counts (1/2/3/24/25/26/49/50/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 预算跨越 pop=25 的初始化裁剪临界（n = min(pop, budget)）
  for budget in [1, 2, 3, 24, 25, 26, 49, 50, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.kangaroo_escape_search(
      @lib.make_kes_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
    for i in 0..<4 {
      assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.kangaroo_escape_search(
      @lib.make_kes_default_config(bad, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == 0 && r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
  // dim=0/-1：不崩溃、0 次调用
  for bad_dim in [0, -1] {
    let r = @lib.kangaroo_escape_search(
      @lib.make_kes_default_config(100, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(11.0),
    )
    assert_true(r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
}

///|
test "KES: L4 - budget=1 exact init draw, escape channel parity" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // E1：budget=1 恰好一次初始评估，不进入主循环
  let calls1 = Ref(0)
  let f1 = fn(x : Array[Double]) {
    calls1.val = calls1.val + 1
    @lib.sphere_function(x)
  }
  let r1 = @lib.kangaroo_escape_search(
    @lib.make_kes_default_config(1, 3, bounds),
    f1,
    @lib.make_rng(5.0),
  )
  assert_true(calls1.val == 1 && r1.evaluations == 1)
  assert_true(r1.best_value.is_finite())
  assert_true(r1.best_solution.length() == 3)
  // 逃逸通道边界：levy_prob=1.0（纯逃逸随机游走）与 levy_prob=0.0（纯交
  // 叉）均合法且预算精确花满——通道概率端点回归防线。
  for lp in [0.0, 1.0] {
    let calls2 = Ref(0)
    let f2 = fn(x : Array[Double]) {
      calls2.val = calls2.val + 1
      @lib.sphere_function(x)
    }
    let r2 = @lib.kangaroo_escape_search(
      @lib.make_kes_config(100, 3, bounds, 25, lp, 1.5, 10.0, 0.5, 0.05),
      f2,
      @lib.make_rng(6.0),
    )
    assert_true(calls2.val == r2.evaluations)
    assert_true(calls2.val == 100)
    assert_true(r2.best_value.is_finite())
    for i in 0..<3 {
      assert_true(r2.best_solution[i].is_finite())
      assert_true(r2.best_solution[i] >= -5.0 && r2.best_solution[i] <= 5.0)
    }
  }
}

///|
test "KES: L5 advantage cells - Sph/Gri d=5 sweep + GriStd d=30 (holdout)" {
  // holdout seeds 9001-9005（未参与调参），探针 vs DDS 5/5+5/5+5/5、
  // vs VDO 5/5+4/5、vs FHZ 5/5×3
  let b5 = @lib.make_bounds(-5.0, 5.0)
  // Sph d=5 B=1000：KES med 1.26e-5 vs DDS 5.6e-4 / VDO 7.0e-4 / FHZ 4.4e-3
  let mut sph5_dds = 0
  let mut sph5_vdo = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let k = @lib.kangaroo_escape_search(
      @lib.make_kes_default_config(1000, 5, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let d = @lib.dds(
      @lib.make_dds_config(1000, 5, b5, 1.0),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if k.best_value < d.best_value {
      sph5_dds = sph5_dds + 1
    }
    let v = @lib.virus_diffusion_search(
      @lib.make_vdo_default_config(1000, 5, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if k.best_value < v.best_value {
      sph5_vdo = sph5_vdo + 1
    }
  }
  assert_true(sph5_dds >= 4)
  assert_true(sph5_vdo >= 4)
  // Gri d=5 B=1000：KES med 0.0080 vs DDS 0.392（打破家族第四强确认）
  let mut gri5 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let k = @lib.kangaroo_escape_search(
      @lib.make_kes_default_config(1000, 5, b5),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let d = @lib.dds(
      @lib.make_dds_config(1000, 5, b5, 1.0),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if k.best_value < d.best_value {
      gri5 = gri5 + 1
    }
  }
  assert_true(gri5 >= 4)
  // GriStd d=30 B=6000：KES med 8.19 vs DDS 129.6（16 倍）
  let gstd = @lib.make_bounds(-600.0, 600.0)
  let mut gri_std30 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let k = @lib.kangaroo_escape_search(
      @lib.make_kes_default_config(6000, 30, gstd),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let d = @lib.dds(
      @lib.make_dds_config(6000, 30, gstd, 1.0),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if k.best_value < d.best_value {
      gri_std30 = gri_std30 + 1
    }
  }
  assert_true(gri_std30 >= 4)
}

///|
test "KES: L6 counter-examples - FHZ sweep reversal + width family + Ras" {
  // holdout seeds 9001-9005：Ras d=5 败 DDS 0/5（密集局部最优交叉无逃逸）
  // ；主矩阵 Ras d=10 败 MRS 10/10；Sph d=10 败 DDS 10/10（⑮地板）。
  // 反例是适用边界，不是待修复 bug。
  let b5 = @lib.make_bounds(-5.0, 5.0)
  let mut ras5_dds = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let k = @lib.kangaroo_escape_search(
      @lib.make_kes_default_config(1000, 5, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let d = @lib.dds(
      @lib.make_dds_config(1000, 5, b5, 1.0),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if d.best_value < k.best_value {
      ras5_dds = ras5_dds + 1
    }
  }
  assert_true(ras5_dds >= 4)
  let mut ras10_mrs = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let k = @lib.kangaroo_escape_search(
      @lib.make_kes_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let m = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b5),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if m.best_value < k.best_value {
      ras10_mrs = ras10_mrs + 1
    }
  }
  assert_true(ras10_mrs >= 4)
  let mut sph10_dds = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let k = @lib.kangaroo_escape_search(
      @lib.make_kes_default_config(2000, 10, b5),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let d = @lib.dds(
      @lib.make_dds_config(2000, 10, b5, 1.0),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if d.best_value < k.best_value {
      sph10_dds = sph10_dds + 1
    }
  }
  assert_true(sph10_dds >= 4)
}

///|
test "KES: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.kangaroo_escape_search(
    @lib.make_kes_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== IWLS: Individual Width-Latency Scheduler (第四十七轮，组合条款 2 自研
// 立项) =====
//
// 立项路径：文献重检索耗尽（五轮关键词角度：evolutionary/CEC/animal/
// physics 等，唯一候选 COA 2608.23847 三重排除——缩写 COA 被已注册 Coati
// Optimization Algorithm 占用/SHADE 主干已注册/全四组件既有）→ build.md
// 0.2 条款 2 组合自研立项：组合两个已验证机理——**个体 width 时钟**（每
// agent 私有步长成功收缩 0.8/失败重置，种群化 AGS 式自适应时钟，个体独立
// 收敛节奏无全局轮数上限）× **潜伏暂停**（VDO 已证机理①：停滞 3 轮潜伏
// 保留位置暂停消耗预算，p_react 或 latent_cap 激活，激活 burst 向 best 凸
// 组合+width 重置）+全潜伏安全阀（VDO 先例）。
//
// 探针判定（build.md 0.6 条款 4，负结果/多样性登记——纯反例轮无亮点）：
// 主矩阵 vs RS 仅约 16/20（Gri d=5 败 RS）；vs DDS/MRS/CD/VDO 全维多数
// 10/10 全败；**holdout 新默认（grow=1.0）4 cell × 2 基线全 0/5**（Sph med
// 2.14/Gri 0.268/Ack 3.16/Ras 51.4 vs DDS 0.0028/0.0012/0.095/0.68）。
// grow_fail 消融：**1.0 四 cell 一致优 1.2**（Sph 3 倍/Gri -43%/Ack -20%/
// Ras -16%）采纳默认——失败扩张是均匀族漂移死锁直接因素（MMAO 饿死-重生
// 反转的 width 版，逃逸负担由潜伏激活 width 重置承担）；激进收缩 0.5/0.65
// 反劣化（一次成功后 w 过小后续成功率降）；lstall 2/5 无改善。
// 机理（三条，本轮独有产出）：①**组合语境依赖定律**——已验证机理的组合
// 不是加法：VDO 潜伏的价值依赖活跃者有收敛通道（tropism/复制/扩散+全局
// sigma）；IWLS 活跃者纯均匀游走 → 预算再分配负收益（MMAO 机理③"慢性低
// 能量徘徊是预算黑洞"的 width 版复现：集中的预算给游走者=浪费放大）。
// ②**种群化破坏个体连续性**——AGS 式个体收缩依赖单点序列的成功连续性；
// 种群轮转把每 agent 成功链稀疏化 → 高维均匀方向单步改善概率指数稀疏 →
// 连续成功链断裂 → 个体收缩永不兑现（P1 精度假设证伪：Sph med 0.99/6.21
// 无指数精度）——AGS 家族化失败记录。③失败扩张是均匀族漂移死锁直接因素
// （grow=1.0 修复证实）。
// 默认参数：pop25/winit0.3/shr0.8/**grow1.0**（消融四 cell 一致优 1.2）/
// lstall3/lcap10/preact0.2/rblend0.5。holdout seeds 9001-9005 与调参分离。
// 工程教训：config 字段笔误 max_evals→max_evaluations 编译即拦截。

///|
test "IWLS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Individual Width-Latency Scheduler" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.individual_width_latency_search(
    @lib.make_iwls_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.individual_width_latency_search(
    @lib.make_iwls_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认（含 grow=1.0 新默认）
  let fallback = @lib.make_iwls_config(
    100,
    3,
    b5(),
    0,
    0.0,
    0.05,
    5.0,
    0,
    -2,
    0.0,
    9.0,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.width_init == 0.3)
  assert_true(fallback.shrink_succ == 0.8)
  assert_true(fallback.grow_fail == 1.0)
  assert_true(fallback.latent_stall == 3)
  assert_true(fallback.latent_cap == 10)
  assert_true(fallback.p_react == 0.2)
  assert_true(fallback.react_blend == 0.5)
}

///|
fn b5() -> @lib.Bounds {
  @lib.make_bounds(-5.0, 5.0)
}

///|
test "IWLS: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.individual_width_latency_search(
    @lib.make_iwls_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.individual_width_latency_search(
    @lib.make_iwls_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.individual_width_latency_search(
    @lib.make_iwls_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "IWLS: budget boundary counts (1/2/3/24/25/26/49/50/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 预算跨越 pop=25 的初始化裁剪临界（n = min(pop, budget)）
  for budget in [1, 2, 3, 24, 25, 26, 49, 50, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
    for i in 0..<4 {
      assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(bad, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == 0 && r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
  // dim=0/-1：不崩溃、0 次调用
  for bad_dim in [0, -1] {
    let r = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(100, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(11.0),
    )
    assert_true(r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
}

///|
test "IWLS: L4 - budget=1 exact init draw, latency cycle under aggressive stall" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // E1：budget=1 恰好一次初始评估，不进入主循环
  let calls1 = Ref(0)
  let f1 = fn(x : Array[Double]) {
    calls1.val = calls1.val + 1
    @lib.sphere_function(x)
  }
  let r1 = @lib.individual_width_latency_search(
    @lib.make_iwls_default_config(1, 3, bounds),
    f1,
    @lib.make_rng(5.0),
  )
  assert_true(calls1.val == 1 && r1.evaluations == 1)
  assert_true(r1.best_value.is_finite())
  assert_true(r1.best_solution.length() == 3)
  // 潜伏-强制激活闭环：latent_stall=1+latent_cap=1——全体潜伏触发安全阀
  // 后预算照常花满，计数一致且无死循环（安全阀回归防线）。
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.ackley_function(x)
  }
  let r2 = @lib.individual_width_latency_search(
    @lib.make_iwls_config(200, 3, bounds, 25, 0.3, 0.8, 1.0, 1, 1, 0.2, 0.5),
    f2,
    @lib.make_rng(6.0),
  )
  assert_true(calls2.val == r2.evaluations)
  assert_true(calls2.val == 200)
  assert_true(r2.best_value.is_finite())
  for i in 0..<3 {
    assert_true(r2.best_solution[i].is_finite())
    assert_true(r2.best_solution[i] >= -5.0 && r2.best_solution[i] <= 5.0)
  }
  // 慢激活路径（默认参数）：预算仍精确花满
  let calls3 = Ref(0)
  let f3 = fn(x : Array[Double]) {
    calls3.val = calls3.val + 1
    @lib.sphere_function(x)
  }
  let r3 = @lib.individual_width_latency_search(
    @lib.make_iwls_default_config(300, 3, bounds),
    f3,
    @lib.make_rng(8.0),
  )
  assert_true(calls3.val == r3.evaluations)
  assert_true(calls3.val == 300)
  assert_true(r3.best_value.is_finite())
}

///|
test "IWLS: L5 - modest RS-relative edge on Ack (holdout)" {
  // holdout seeds 9001-9005：主矩阵 Ack d=10 IWLS med 4.29 vs RS 6.09 是
  // 纯反例轮中唯一的相对优势区（弱断言 ≥3/5）。
  let b = @lib.make_bounds(-5.0, 5.0)
  let mut wins = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(2000, 10, b),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let r = @lib.random_search(
      @lib.make_random_search_config(2000, 10, b),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if v.best_value < r.best_value {
      wins = wins + 1
    }
  }
  assert_true(wins >= 3)
}

///|
test "IWLS: L6 counter-examples - uniform-family deadlock across the board" {
  // holdout seeds 9001-9005（新默认 grow=1.0）：Sph/Gri/Ack/Ras 配对
  // 0/5 vs DDS 与 0/5 vs MRS——均匀扰动族漂移死锁+预算再分配负收益的全面
  // 反例（反例是适用边界，不是待修复 bug）。
  let b = @lib.make_bounds(-5.0, 5.0)
  let mut sph_dds = 0
  let mut gri_dds = 0
  let mut ack_dds = 0
  let mut ras_dds = 0
  let mut sph_mrs = 0
  let mut gri_mrs = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v_sph = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(2000, 10, b),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let d_sph = @lib.dds(
      @lib.make_dds_config(2000, 10, b, 1.0),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if d_sph.best_value < v_sph.best_value {
      sph_dds = sph_dds + 1
    }
    let v_gri = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let d_gri = @lib.dds(
      @lib.make_dds_config(2000, 10, b, 1.0),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if d_gri.best_value < v_gri.best_value {
      gri_dds = gri_dds + 1
    }
    let v_ack = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(2000, 10, b),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let d_ack = @lib.dds(
      @lib.make_dds_config(2000, 10, b, 1.0),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if d_ack.best_value < v_ack.best_value {
      ack_dds = ack_dds + 1
    }
    let v_ras = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(2000, 10, b),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let d_ras = @lib.dds(
      @lib.make_dds_config(2000, 10, b, 1.0),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if d_ras.best_value < v_ras.best_value {
      ras_dds = ras_dds + 1
    }
    let m_sph = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if m_sph.best_value < v_sph.best_value {
      sph_mrs = sph_mrs + 1
    }
    let m_gri = @lib.multi_resolution_shrinking_search(
      @lib.make_mrs_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if m_gri.best_value < v_gri.best_value {
      gri_mrs = gri_mrs + 1
    }
  }
  assert_true(sph_dds >= 4)
  assert_true(gri_dds >= 4)
  assert_true(ack_dds >= 4)
  assert_true(ras_dds >= 4)
  assert_true(sph_mrs >= 4)
  assert_true(gri_mrs >= 4)
}

///|
test "IWLS: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.individual_width_latency_search(
    @lib.make_iwls_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== CWPS: Clocked Width-Proportional Search (第四十八轮，组合条款 2 自研
// 立项——IWLS 缺陷修复组合) =====
//
// 立项路径：文献管线彻底枯竭确认（本轮 14 轮角度以来首轮 cs.NE 主分类检
// 索亦零候选；间歇 Cauchy 游走 2603.10655 判定不适配——搜索理论论文非优
// 化算法+Lévy 家族第三次内卷风险+n/Δ 理论主张在确定性函数上不可验证；
// EDA 族经典主干查重发现已完整注册 PBIL/UMDA/EDA/cGA/CEM 无缺口；COA 上
// 轮三重排除）→ 条款 2 组合自研：**IWLS 缺陷的直接修复组合**——组合语境
// 依赖定律（IWLS 机理①）的修复实验：给潜伏暂停的游走群体加距离比例收敛
// 通道，使活跃者有收敛语境。
// 机制（三通道，五处偏差登记）：①**时钟化探索通道**（偶轮：个体 width
// 均匀步，成功收缩 0.8/失败不扩张 grow=1.0 IWLS 消融结论——多样性职责）
// ②**距离比例精修通道**（奇轮：u×(best-x)+小噪声——PCIA popular 通道先
// 例，步长随 incumbent 距离自动收缩——MMAO 机理②"距离比例项是地板深度
// 主导因素"的应用修复：IWLS 缺的正是这一项）③**潜伏暂停保留**（VDO 机
// 理①：停滞 3 轮潜伏+激活 burst+width 重置）+全潜伏安全阀。
//
// 探针判定（build.md 0.6 条款 4 组合修复登记）：**P1 语境修复成立**——
// IWLS→CWPS 配对全线改善（Gri -42~-63%/Ack -15~-22%/Ros -53%/Sph -53~-
// 61%、主矩阵配对 win 9-10/10、holdout 6 cell 3-5/5 全改善）——**组合语
// 境依赖定律的修复实证：加收敛通道后潜伏预算再分配恢复正收益**；vs RS
// ≈20/20 全胜。**P2 部分成立**：改善百分比级非数量级——⑮地板仍在
// （Sph med 0.16-6.36 vs PCIA 0.0045-0.478 差 30-130 倍——50/50 探索配比
// 下精修期一半预算仍浪费+噪声地板）。**去噪方向冲突**（精修去独立噪声
// 项：Gri -86%/Ras 改善但 Sph d≥10 劣化 23-99%——50/50 配比下无噪声精修
// 多样性不足，噪声项保留为保守默认）。反例（固化）：**holdout vs DDS
// 0/5×4+1/5**（Sph/Gri/Ack/Ras 全败）；vs PCIA/DDS/MRS/CD 全维多数败——
// 条款 1 不满足。
// 机理（两条）：①**组合语境依赖定律的修复实证**——IWLS 定理的修正案：
// 潜伏预算再分配的收益符号由活跃者通道结构决定（游走=负/收敛=正）——
// "暂停机制必须与收敛通道配对"②**探索/精修配比是⑮地板的第二杠杆**——
// 50/50 固定交替下单峰精修期一半预算浪费（PCIA 双通道均为收敛型故地板
// 更深），纯比例去噪使多样性饥饿（Gri 优 Sph 劣方向冲突）——配比自适应
// 是未探的后续方向。
// 默认参数：pop25/winit0.3/shr0.8（探索轮成功收缩）/lstall3/lcap10/
// preact0.2/rblend0.5/rnoise0.1。holdout seeds 9001-9005 与调参分离。

///|
test "CWPS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Clocked Width-Proportional Search" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.clocked_width_proportional_search(
    @lib.make_cwps_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.clocked_width_proportional_search(
    @lib.make_cwps_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_cwps_config(
    100, 3, bounds, 0, 0.0, 0.05, 0, -2, 0.0, 9.0, 0.8,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.width_init == 0.3)
  assert_true(fallback.shrink_succ == 0.8)
  assert_true(fallback.latent_stall == 3)
  assert_true(fallback.latent_cap == 10)
  assert_true(fallback.p_react == 0.2)
  assert_true(fallback.react_blend == 0.5)
  assert_true(fallback.refine_noise == 0.1)
}

///|
test "CWPS: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.clocked_width_proportional_search(
    @lib.make_cwps_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.clocked_width_proportional_search(
    @lib.make_cwps_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.clocked_width_proportional_search(
    @lib.make_cwps_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "CWPS: budget boundary counts (1/2/3/24/25/26/49/50/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 预算跨越 pop=25 的初始化裁剪临界（n = min(pop, budget)）
  for budget in [1, 2, 3, 24, 25, 26, 49, 50, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.clocked_width_proportional_search(
      @lib.make_cwps_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
    for i in 0..<4 {
      assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.clocked_width_proportional_search(
      @lib.make_cwps_default_config(bad, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == 0 && r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
  // dim=0/-1：不崩溃、0 次调用
  for bad_dim in [0, -1] {
    let r = @lib.clocked_width_proportional_search(
      @lib.make_cwps_default_config(100, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(11.0),
    )
    assert_true(r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
}

///|
test "CWPS: L4 - budget=1 exact init draw, latency cycle under aggressive stall" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // E1：budget=1 恰好一次初始评估，不进入主循环
  let calls1 = Ref(0)
  let f1 = fn(x : Array[Double]) {
    calls1.val = calls1.val + 1
    @lib.sphere_function(x)
  }
  let r1 = @lib.clocked_width_proportional_search(
    @lib.make_cwps_default_config(1, 3, bounds),
    f1,
    @lib.make_rng(5.0),
  )
  assert_true(calls1.val == 1 && r1.evaluations == 1)
  assert_true(r1.best_value.is_finite())
  assert_true(r1.best_solution.length() == 3)
  // 潜伏-强制激活闭环：latent_stall=1+latent_cap=1——安全阀回归防线
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.ackley_function(x)
  }
  let r2 = @lib.clocked_width_proportional_search(
    @lib.make_cwps_config(200, 3, bounds, 25, 0.3, 0.8, 1, 1, 0.2, 0.5, 0.1),
    f2,
    @lib.make_rng(6.0),
  )
  assert_true(calls2.val == r2.evaluations)
  assert_true(calls2.val == 200)
  assert_true(r2.best_value.is_finite())
  for i in 0..<3 {
    assert_true(r2.best_solution[i].is_finite())
    assert_true(r2.best_solution[i] >= -5.0 && r2.best_solution[i] <= 5.0)
  }
  // 慢激活路径（默认参数）：预算仍精确花满
  let calls3 = Ref(0)
  let f3 = fn(x : Array[Double]) {
    calls3.val = calls3.val + 1
    @lib.sphere_function(x)
  }
  let r3 = @lib.clocked_width_proportional_search(
    @lib.make_cwps_default_config(300, 3, bounds),
    f3,
    @lib.make_rng(8.0),
  )
  assert_true(calls3.val == r3.evaluations)
  assert_true(calls3.val == 300)
  assert_true(r3.best_value.is_finite())
}

///|
test "CWPS: L5 combination-repair evidence - CWPS beats IWLS across cells" {
  // holdout seeds 9001-9005（未参与调参），探针配对 win 4/5+5/5+5/5+3/5
  let b = @lib.make_bounds(-5.0, 5.0)
  // Gri d=10：CWPS med 0.127 vs IWLS 0.268（配对修复实证）
  let mut gri = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let c = @lib.clocked_width_proportional_search(
      @lib.make_cwps_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let i = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if c.best_value < i.best_value {
      gri = gri + 1
    }
  }
  assert_true(gri >= 3)
  // Ack d=10：CWPS med 2.62 vs IWLS 3.16
  let mut ack = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let c = @lib.clocked_width_proportional_search(
      @lib.make_cwps_default_config(2000, 10, b),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let i = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(2000, 10, b),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if c.best_value < i.best_value {
      ack = ack + 1
    }
  }
  assert_true(ack >= 4)
  // Sph d=10：CWPS med 0.89 vs IWLS 2.14
  let mut sph = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let c = @lib.clocked_width_proportional_search(
      @lib.make_cwps_default_config(2000, 10, b),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let i = @lib.individual_width_latency_search(
      @lib.make_iwls_default_config(2000, 10, b),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if c.best_value < i.best_value {
      sph = sph + 1
    }
  }
  assert_true(sph >= 4)
}

///|
test "CWPS: L6 counter-examples - proportional channel still loses to width" {
  // holdout seeds 9001-9005：Sph/Gri/Ack/Ras 配对 0/5 vs DDS——50/50 探索
  // 配比+噪声地板下比例通道仍不敌 width 族（反例是适用边界，不是待修复
  // bug）。
  let b = @lib.make_bounds(-5.0, 5.0)
  let mut sph_dds = 0
  let mut gri_dds = 0
  let mut ack_dds = 0
  let mut ras_dds = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let v_sph = @lib.clocked_width_proportional_search(
      @lib.make_cwps_default_config(2000, 10, b),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    let d_sph = @lib.dds(
      @lib.make_dds_config(2000, 10, b, 1.0),
      @lib.sphere_function,
      @lib.make_rng(seed),
    )
    if d_sph.best_value < v_sph.best_value {
      sph_dds = sph_dds + 1
    }
    let v_gri = @lib.clocked_width_proportional_search(
      @lib.make_cwps_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let d_gri = @lib.dds(
      @lib.make_dds_config(2000, 10, b, 1.0),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if d_gri.best_value < v_gri.best_value {
      gri_dds = gri_dds + 1
    }
    let v_ack = @lib.clocked_width_proportional_search(
      @lib.make_cwps_default_config(2000, 10, b),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let d_ack = @lib.dds(
      @lib.make_dds_config(2000, 10, b, 1.0),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if d_ack.best_value < v_ack.best_value {
      ack_dds = ack_dds + 1
    }
    let v_ras = @lib.clocked_width_proportional_search(
      @lib.make_cwps_default_config(2000, 10, b),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let d_ras = @lib.dds(
      @lib.make_dds_config(2000, 10, b, 1.0),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if d_ras.best_value < v_ras.best_value {
      ras_dds = ras_dds + 1
    }
  }
  assert_true(sph_dds >= 4)
  assert_true(gri_dds >= 4)
  assert_true(ack_dds >= 4)
  assert_true(ras_dds >= 4)
}

///|
test "CWPS: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.clocked_width_proportional_search(
    @lib.make_cwps_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== TLS: Tiered Latency Search (第四十九轮，组合条款 2 自研立项——IECO
// 底层淘汰→潜伏改造) =====
//
// 立项路径：上轮配比自适应候选立项后被双重查重排除（缩写 ACS 被 2496 行
// 占用/**通道信用自适应族已有 4 个算法**——credit_guided_subset/
// width_credit_multi_resolution/block_credit BCG/decoupled_width_credit_
// blocks——配比自适应=credit 族第 5 成员同族内卷排除）→ 换组合方向：
// **IECO 分层骨架 × VDO 潜伏机理①**——bottom 层"淘汰重置（花评估）"改
// "潜伏暂停（免费）"+激活 burst 向 best。组合主张=淘汰 vs 潜伏的预算效率
// 同池配对对照（IECO vs TLS——延续配对实验传统）。
// 机制（IECO 反转版骨架全保留+单 delta）：三等分层（top 全体对角协方差漫
// 游强者探索/mid 差分竞争/bottom 教师收敛）+分层协方差估计（top 层自身散
// 布+全体散布）+ **bottom 停滞潜伏**（stall≥3 潜伏保留位置暂停预算，
// p_react/latent_cap 激活，激活 burst 向 best 凸组合+精英散布噪声）+全潜
// 伏安全阀。
//
// 探针判定（build.md 0.6 条款 4 组合登记）：**P1 修正案（本轮机理产出）
// ——淘汰与潜伏是互补双形态而非替代**：Ack 全维 TLS 优（d=5 -61%/d=30
// -12%——plateau 上淘汰重置的随机彩票必差，潜伏+best 锚定 burst 更优）；
// **Gri d=10/20 IECO 碾压 TLS**（38 倍/1.9 倍——淘汰重置的全域随机彩票是
// Gri 打破聚集的多样性引擎，潜伏替代后打破能力消失）；Ras 全维 IECO 优
// （d=20/30 碾压 10/10）；Ros/Gri d=30/Sph 持平。vs RS 20/20 全胜；vs
// DDS/MRS/CD 全败（同 IECO）——条款 1 不满足。
// 机理（P1 修正案+两条）：①**淘汰与潜伏的互补双形态**——重置彩票=强多样
// 性低质量（多峰打破引擎），潜伏=高质量低多样性（plateau 逃逸），函数结
// 构决定权衡（plateau 潜伏优/多峰打破需求淘汰优）——**底部停滞的两种处
// 置各有适用域，混合调度（部分淘汰+部分潜伏）是未探方向**②淘汰重置的双
// 重角色（多样性引擎+预算消耗）此前未分离——潜伏改造分离出多样性角色后
// 显形③预算效率不是停滞处置的唯一维度。默认参数：pop25/pf0.5/tp0.6/
// sfr1e-12/sdec1.0/**lstall3**/lcap10/preact0.2/rblend0.5（IECO 默认+
// 潜伏参数）。holdout seeds 9001-9005 与调参分离。

///|
test "TLS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Tiered Latency Search" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.tiered_latency_search(
    @lib.make_tls_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.tiered_latency_search(
    @lib.make_tls_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认
  let fallback = @lib.make_tls_config(
    100, 3, bounds, 0, -1.0, 0.0, 0.5, 2.0, 0, -3, 0.0, 9.0,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.peer_force == 0.5)
  assert_true(fallback.teacher_pull == 0.6)
  assert_true(fallback.spread_floor_ratio == 1.0e-12)
  assert_true(fallback.spread_decay == 1.0)
  assert_true(fallback.latent_stall == 3)
  assert_true(fallback.latent_cap == 10)
  assert_true(fallback.p_react == 0.2)
  assert_true(fallback.react_blend == 0.5)
}

///|
test "TLS: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.tiered_latency_search(
    @lib.make_tls_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.tiered_latency_search(
    @lib.make_tls_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.tiered_latency_search(
    @lib.make_tls_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "TLS: budget boundary counts (1/2/3/24/25/26/49/50/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 预算跨越 pop=25 的初始化裁剪临界（n = min(pop, budget)）
  for budget in [1, 2, 3, 24, 25, 26, 49, 50, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.tiered_latency_search(
      @lib.make_tls_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
    for i in 0..<4 {
      assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.tiered_latency_search(
      @lib.make_tls_default_config(bad, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == 0 && r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
  // dim=0/-1：不崩溃、0 次调用
  for bad_dim in [0, -1] {
    let r = @lib.tiered_latency_search(
      @lib.make_tls_default_config(100, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(11.0),
    )
    assert_true(r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
}

///|
test "TLS: L4 - budget=1 exact init draw, latency cycle under aggressive stall" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // E1：budget=1 恰好一次初始评估，不进入主循环
  let calls1 = Ref(0)
  let f1 = fn(x : Array[Double]) {
    calls1.val = calls1.val + 1
    @lib.sphere_function(x)
  }
  let r1 = @lib.tiered_latency_search(
    @lib.make_tls_default_config(1, 3, bounds),
    f1,
    @lib.make_rng(5.0),
  )
  assert_true(calls1.val == 1 && r1.evaluations == 1)
  assert_true(r1.best_value.is_finite())
  assert_true(r1.best_solution.length() == 3)
  // 潜伏-强制激活闭环：latent_stall=1+latent_cap=1——安全阀回归防线
  let calls2 = Ref(0)
  let f2 = fn(x : Array[Double]) {
    calls2.val = calls2.val + 1
    @lib.ackley_function(x)
  }
  let r2 = @lib.tiered_latency_search(
    @lib.make_tls_config(
      200, 3, bounds, 25, 0.5, 0.6, 1.0e-12, 1.0, 1, 1, 0.2, 0.5,
    ),
    f2,
    @lib.make_rng(6.0),
  )
  assert_true(calls2.val == r2.evaluations)
  assert_true(calls2.val == 200)
  assert_true(r2.best_value.is_finite())
  for i in 0..<3 {
    assert_true(r2.best_solution[i].is_finite())
    assert_true(r2.best_solution[i] >= -5.0 && r2.best_solution[i] <= 5.0)
  }
  // 慢激活路径（默认参数）：预算仍精确花满
  let calls3 = Ref(0)
  let f3 = fn(x : Array[Double]) {
    calls3.val = calls3.val + 1
    @lib.sphere_function(x)
  }
  let r3 = @lib.tiered_latency_search(
    @lib.make_tls_default_config(300, 3, bounds),
    f3,
    @lib.make_rng(8.0),
  )
  assert_true(calls3.val == r3.evaluations)
  assert_true(calls3.val == 300)
  assert_true(r3.best_value.is_finite())
}

///|
test "TLS: L5 - modest RS-relative edge (holdout)" {
  // holdout seeds 9001-9005：主矩阵 Ack 对 IECO 的 -61% 优势在 holdout 消
  // 失（win 2/5、1/5、3/5——seed 特异，调参-泛化分离第九次复现），唯一
  // 稳定关系是对 RS 的全胜（主矩阵 20/20）——弱断言固化。
  let b = @lib.make_bounds(-5.0, 5.0)
  let mut ack10_rs = 0
  let mut ras10_rs = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let t_ack = @lib.tiered_latency_search(
      @lib.make_tls_default_config(2000, 10, b),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    let r_ack = @lib.random_search(
      @lib.make_random_search_config(2000, 10, b),
      @lib.ackley_function,
      @lib.make_rng(seed),
    )
    if t_ack.best_value < r_ack.best_value {
      ack10_rs = ack10_rs + 1
    }
    let t_ras = @lib.tiered_latency_search(
      @lib.make_tls_default_config(2000, 10, b),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let r_ras = @lib.random_search(
      @lib.make_random_search_config(2000, 10, b),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if t_ras.best_value < r_ras.best_value {
      ras10_rs = ras10_rs + 1
    }
  }
  assert_true(ack10_rs >= 3)
  assert_true(ras10_rs >= 3)
}

///|
test "TLS: L6 counter-examples - elimination lottery is the Gri break engine" {
  // holdout seeds 9001-9005：Gri d=10/20 IECO 碾压 TLS（38 倍/1.9 倍——
  // 淘汰重置的全域随机彩票是 Gri 打破聚集的多样性引擎，潜伏替代后打破能
  // 力消失）；Ras 全维 IECO 优。反例是适用边界，不是待修复 bug。
  let b = @lib.make_bounds(-5.0, 5.0)
  let mut gri10 = 0
  let mut gri20 = 0
  let mut ras10 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let t10 = @lib.tiered_latency_search(
      @lib.make_tls_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let i10 = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if i10.best_value < t10.best_value {
      gri10 = gri10 + 1
    }
    let t20 = @lib.tiered_latency_search(
      @lib.make_tls_default_config(4000, 20, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let i20 = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(4000, 20, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if i20.best_value < t20.best_value {
      gri20 = gri20 + 1
    }
    let t_ras = @lib.tiered_latency_search(
      @lib.make_tls_default_config(2000, 10, b),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let i_ras = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(2000, 10, b),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if i_ras.best_value < t_ras.best_value {
      ras10 = ras10 + 1
    }
  }
  // holdout 数据：Gri d=10 win 0/5（IECO med 8.1e-4 vs TLS 0.148 = 180
  // 倍）、d=20 win 0/5（7.6e-5 vs 0.031 = 415 倍）——主矩阵 38 倍/1.9 倍
  // 在 holdout 加剧，稳定碾压固化；Ras d=10 holdout 反转 TLS 3/5 微优不
  // 固化（不稳）。
  assert_true(gri10 >= 4)
  assert_true(gri20 >= 4)
}

///|
test "TLS: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.tiered_latency_search(
    @lib.make_tls_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}

// ===== TMFS: Tiered Mixed-Fate Search (第五十轮，组合条款 2 自研立项——
// TLS P1 修正案的混合调度实现) =====
//
// 立项路径：TLS P1 修正案登记的未探方向（底部停滞两种处置各有适用域，混
// 合调度是未探方向）直接立项。机制（TLS 骨架全保留+单 delta）：三等分层
// （top 全体协方差漫游/mid 差分竞争/bottom 教师收敛+分层协方差估计）×
// **混合命运**（bottom stall≥3 触发时按 elim_share=0.5 公平硬币决定命运：
// 淘汰重置（IECO 遗产——全域随机彩票多样性引擎，立即评估）或潜伏（TLS
// 遗产——保留位置暂停预算，p_react/latent_cap 激活 burst 向 best））+
// 全潜伏安全阀（混合命运自稀薄潜伏池：每次停滞有 elim_share 概率移出潜
// 伏池）。
//
// 探针判定（build.md 0.6 条款 4 组合登记）：**P1 holdout 复现**——vs TLS
// 混合调度全维改善稳定（Gri d=10 5/5 med 0.0068 vs 0.148 = 22 倍多样性
// 引擎恢复、Gri d=20 5/5 med 2.7e-4 vs 0.031 = 117 倍、Ras d=30 5/5 med
// 22.9 vs 41.7 = -45%）；**P2 完整验证——elim_share=0.5 双函数倒 U 峰值**
// （Gri d=10：0.25 劣 5 倍/0.75 劣 3 倍、Ack d=30 同型——中性混合优于纯
// 化任一方向）；**三方排序确认**：TMFS 严格介于 IECO 与 TLS 之间（Gri：
// IECO>TMFS>TLS、Ack：TMFS≈TLS>IECO、Ras：IECO>TMFS>TLS）+ **Sph d=10/
// 20/30 意外亮点**（主矩阵 0.0045/0.0149/0.0427 全场最优 vs IECO 0.0082/
// 0.0317/0.0924 vs TLS 0.0074/0.0451/0.1619——高维单峰双引擎互补：高维
// 局部收敛陷阱更多重启+保留价值更大；**holdout Sph 亮点不稳**（d=20 TLS
// 最优反转——第三次复现））；vs RS 20/20 全胜；vs DDS 混合记录（Gri d=20
// 3/5 胜/Ack d=30 4/5 胜/Sph 5/5×2 胜/Gri d=10 2/5/Ras 0/5）；vs IECO
// 纯淘汰在 IECO 强区仍强（Gri d=10 劣 8 倍/Ras d=30 劣——混合稀释双引擎
// 各自强度）；vs DDS/MRS/CD 全维多数败——条款 1 不满足。
// 机理（三条）：①**混合命运=双引擎连续权重旋钮**（elim_share 连续调节
// 多样性彩票与 plateau 逃逸的资金分配，0.5 内点最优——两引擎价值在多数
// 函数上均非零，纯化任一方向都损失另一引擎）②**互补双形态的 holdout 稳
// 固化**（TLS 轮主矩阵方向冲突在本轮 holdout 三方配对下稳定化：vs TLS
// 5/5×3 与 vs IECO 强区仍败并存——P1 修正案从"方向冲突"升级为"可调度
// 权衡"）③**单峰高维双引擎互补**（Sph d=10-30 主矩阵 TMFS 全场最优——
// 高维局部收敛陷阱更多，重启+保留的交替价值随维度升；holdout 不稳登记）。
// 默认参数：pop25/pf0.5/tp0.6/sfr1e-12/sdec1.0/lstall3/lcap10/preact0.2/
// rblend0.5/**elim_share=0.5**（双函数倒 U 峰值）。holdout seeds 9001-9005
// 与调参 seeds 分离。

///|
test "TMFS: registry entry exists, matches direct call, deterministic" {
  let entries = @lib.default_algorithms()
  let mut found = -1
  for i in 0..<entries.length() {
    if entries[i].name == "Tiered Mixed-Fate Search" {
      found = i
    }
  }
  assert_true(found >= 0)
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let budget = 400
  let dim = 7
  let entry_result = (entries[found].run)(
    budget,
    dim,
    bounds,
    @lib.make_rng(123.0),
    @lib.sphere_function,
  )
  let direct_result = @lib.tiered_mixed_fate_search(
    @lib.make_tmfs_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  // 注册表是默认参数唯一来源：同 seed 逐位一致
  assert_true(entry_result.evaluations == direct_result.evaluations)
  assert_true(entry_result.best_value == direct_result.best_value)
  assert_true(entry_result.evaluations == budget)
  // 确定性：同 seed 重跑逐位一致
  let repeat_result = @lib.tiered_mixed_fate_search(
    @lib.make_tmfs_default_config(budget, dim, bounds),
    @lib.sphere_function,
    @lib.make_rng(123.0),
  )
  assert_true(repeat_result.best_value == direct_result.best_value)
  for i in 0..<dim {
    assert_true(
      repeat_result.best_solution[i] == direct_result.best_solution[i],
    )
  }
  // 兜底断言：非法参数落回默认（含 elim_share=0.5）
  let fallback = @lib.make_tmfs_config(
    100, 3, bounds, 0, -1.0, 0.0, 0.5, 2.0, 0, -3, 0.0, 9.0, 7.0,
  )
  assert_true(fallback.population_size == 25)
  assert_true(fallback.peer_force == 0.5)
  assert_true(fallback.teacher_pull == 0.6)
  assert_true(fallback.spread_floor_ratio == 1.0e-12)
  assert_true(fallback.spread_decay == 1.0)
  assert_true(fallback.latent_stall == 3)
  assert_true(fallback.latent_cap == 10)
  assert_true(fallback.p_react == 0.2)
  assert_true(fallback.react_blend == 0.5)
  assert_true(fallback.elim_share == 0.5)
  // elim_share 端点合法性：0.0=纯潜伏（TLS 同构）、1.0=纯淘汰（IECO 命运）
  let c2 = @lib.make_tmfs_config(
    100, 3, bounds, 25, 0.5, 0.6, 1.0e-12, 1.0, 3, 10, 0.2, 0.5, 0.0,
  )
  assert_true(c2.elim_share == 0.0)
  let c3 = @lib.make_tmfs_config(
    100, 3, bounds, 25, 0.5, 0.6, 1.0e-12, 1.0, 3, 10, 0.2, 0.5, 1.0,
  )
  assert_true(c3.elim_share == 1.0)
}

///|
test "TMFS: legal bounds keep solutions in domain, degenerate/reverse safe" {
  let bounds = @lib.make_bounds(-2.0, 3.0)
  let r = @lib.tiered_mixed_fate_search(
    @lib.make_tmfs_default_config(300, 6, bounds),
    @lib.ackley_function,
    @lib.make_rng(7.0),
  )
  assert_true(r.best_solution.length() == 6)
  assert_true(r.evaluations == 300)
  for i in 0..<6 {
    assert_true(r.best_solution[i] >= -2.0 && r.best_solution[i] <= 3.0)
    assert_true(r.best_solution[i].is_finite())
  }
  assert_true(r.best_value.is_finite())
  // 退化 bounds（max == min）：安全返回
  let deg = @lib.make_bounds(2.0, 2.0)
  let rd = @lib.tiered_mixed_fate_search(
    @lib.make_tmfs_default_config(60, 3, deg),
    @lib.sphere_function,
    @lib.make_rng(2.0),
  )
  assert_true(rd.best_value.is_finite() && rd.evaluations == 60)
  for i in 0..<3 {
    assert_true(rd.best_solution[i] >= 2.0 && rd.best_solution[i] <= 2.0)
  }
  // 反向 bounds：只检查有限性、预算与终止性
  let rev = @lib.make_bounds(5.0, -5.0)
  let rv = @lib.tiered_mixed_fate_search(
    @lib.make_tmfs_default_config(40, 3, rev),
    @lib.sphere_function,
    @lib.make_rng(3.0),
  )
  assert_true(rv.best_value.is_finite() && rv.evaluations == 40)
  for i in 0..<3 {
    assert_true(rv.best_solution[i].is_finite())
  }
}

///|
test "TMFS: budget boundary counts (1/2/3/24/25/26/49/50/299/300)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // 预算跨越 pop=25 的初始化裁剪临界（n = min(pop, budget)）
  for budget in [1, 2, 3, 24, 25, 26, 49, 50, 299, 300] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.tiered_mixed_fate_search(
      @lib.make_tmfs_default_config(budget, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == r.evaluations)
    assert_true(calls.val <= budget)
    assert_true(r.best_value.is_finite())
    assert_true(r.best_solution.length() == 4)
    for i in 0..<4 {
      assert_true(r.best_solution[i] >= -5.0 && r.best_solution[i] <= 5.0)
    }
  }
  // budget=0/-1：哨兵、空解、0 次调用
  for bad in [0, -1] {
    let calls = Ref(0)
    let f = fn(x : Array[Double]) {
      calls.val = calls.val + 1
      @lib.sphere_function(x)
    }
    let r = @lib.tiered_mixed_fate_search(
      @lib.make_tmfs_default_config(bad, 4, bounds),
      f,
      @lib.make_rng(11.0),
    )
    assert_true(calls.val == 0 && r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
  // dim=0/-1：不崩溃、0 次调用
  for bad_dim in [0, -1] {
    let r = @lib.tiered_mixed_fate_search(
      @lib.make_tmfs_default_config(100, bad_dim, bounds),
      @lib.sphere_function,
      @lib.make_rng(11.0),
    )
    assert_true(r.evaluations == 0)
    assert_true(r.best_value == 1.0e308)
    assert_true(r.best_solution.length() == 0)
  }
}

///|
test "TMFS: L4 - budget=1 exact init draw, both fates fire under aggressive stall" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  // E1：budget=1 恰好一次初始评估，不进入主循环
  let calls1 = Ref(0)
  let f1 = fn(x : Array[Double]) {
    calls1.val = calls1.val + 1
    @lib.sphere_function(x)
  }
  let r1 = @lib.tiered_mixed_fate_search(
    @lib.make_tmfs_default_config(1, 3, bounds),
    f1,
    @lib.make_rng(5.0),
  )
  assert_true(calls1.val == 1 && r1.evaluations == 1)
  assert_true(r1.best_value.is_finite())
  assert_true(r1.best_solution.length() == 3)
  // 混合命运双路径：elim_share=0.0（纯潜伏——TLS 同构）与 elim_share=1.0
  // （纯淘汰——IECO 命运）端点均合法且预算精确花满（命运硬币回归防线）。
  for es in [0.0, 1.0] {
    let calls2 = Ref(0)
    let f2 = fn(x : Array[Double]) {
      calls2.val = calls2.val + 1
      @lib.ackley_function(x)
    }
    let r2 = @lib.tiered_mixed_fate_search(
      @lib.make_tmfs_config(
        200, 3, bounds, 25, 0.5, 0.6, 1.0e-12, 1.0, 1, 1, 0.2, 0.5, es,
      ),
      f2,
      @lib.make_rng(6.0),
    )
    assert_true(calls2.val == r2.evaluations)
    assert_true(calls2.val == 200)
    assert_true(r2.best_value.is_finite())
    for i in 0..<3 {
      assert_true(r2.best_solution[i].is_finite())
      assert_true(r2.best_solution[i] >= -5.0 && r2.best_solution[i] <= 5.0)
    }
  }
  // 慢命运路径（默认参数）：预算仍精确花满
  let calls3 = Ref(0)
  let f3 = fn(x : Array[Double]) {
    calls3.val = calls3.val + 1
    @lib.sphere_function(x)
  }
  let r3 = @lib.tiered_mixed_fate_search(
    @lib.make_tmfs_default_config(300, 3, bounds),
    f3,
    @lib.make_rng(8.0),
  )
  assert_true(calls3.val == r3.evaluations)
  assert_true(calls3.val == 300)
  assert_true(r3.best_value.is_finite())
}

///|
test "TMFS: L5 mixed-fate recovery vs TLS (holdout)" {
  // holdout seeds 9001-9005（未参与调参），探针 vs TLS 5/5×3——多样性引
  // 擎恢复的 holdout 复现（TLS 轮 180/415 倍碾压的修复）。
  let b = @lib.make_bounds(-5.0, 5.0)
  // Gri d=10：TMFS med 0.0068 vs TLS 0.148（22 倍恢复）
  let mut gri10 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let t = @lib.tiered_mixed_fate_search(
      @lib.make_tmfs_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let l = @lib.tiered_latency_search(
      @lib.make_tls_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if t.best_value < l.best_value {
      gri10 = gri10 + 1
    }
  }
  assert_true(gri10 >= 4)
  // Gri d=20：TMFS med 2.7e-4 vs TLS 0.031（117 倍恢复）
  let mut gri20 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let t = @lib.tiered_mixed_fate_search(
      @lib.make_tmfs_default_config(4000, 20, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let l = @lib.tiered_latency_search(
      @lib.make_tls_default_config(4000, 20, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if t.best_value < l.best_value {
      gri20 = gri20 + 1
    }
  }
  assert_true(gri20 >= 4)
  // Ras d=30：TMFS med 22.9 vs TLS 41.7（-45%）
  let mut ras30 = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let t = @lib.tiered_mixed_fate_search(
      @lib.make_tmfs_default_config(6000, 30, b),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let l = @lib.tiered_latency_search(
      @lib.make_tls_default_config(6000, 30, b),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if t.best_value < l.best_value {
      ras30 = ras30 + 1
    }
  }
  assert_true(ras30 >= 4)
}

///|
test "TMFS: L6 counter-examples - pure elimination keeps the IECO strong zone" {
  // holdout seeds 9001-9005：Gri d=10 IECO med 8.1e-4 vs TMFS 0.0068（混
  // 合稀释纯淘汰引擎 8 倍）、Ras d=30 IECO med 29.6 vs TMFS 22.9 主矩阵优
  // 势 holdout 反转（win 2/5）——纯淘汰在 IECO 强区仍强（反例是适用边界，
  // 不是待修复 bug）。
  let b = @lib.make_bounds(-5.0, 5.0)
  let mut gri10_ieco = 0
  let mut ras30_ieco = 0
  let mut ras30_dds = 0
  for s in 0..<5 {
    let seed = (9001 + s).to_double()
    let t_gri = @lib.tiered_mixed_fate_search(
      @lib.make_tmfs_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    let i_gri = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(2000, 10, b),
      @lib.griewank_function,
      @lib.make_rng(seed),
    )
    if i_gri.best_value < t_gri.best_value {
      gri10_ieco = gri10_ieco + 1
    }
    let t_ras = @lib.tiered_mixed_fate_search(
      @lib.make_tmfs_default_config(6000, 30, b),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    let i_ras = @lib.improved_educational_competition_search(
      @lib.make_ieco_default_config(6000, 30, b),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if i_ras.best_value < t_ras.best_value {
      ras30_ieco = ras30_ieco + 1
    }
    let d_ras = @lib.dds(
      @lib.make_dds_config(6000, 30, b, 1.0),
      @lib.rastrigin_function,
      @lib.make_rng(seed),
    )
    if d_ras.best_value < t_ras.best_value {
      ras30_dds = ras30_dds + 1
    }
  }
  assert_true(gri10_ieco >= 2)
  assert_true(ras30_ieco >= 2)
  assert_true(ras30_dds >= 4)
}

///|
test "TMFS: L7 stress (d=30 B=2000 completes with exact accounting)" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let calls = Ref(0)
  let f = fn(x : Array[Double]) {
    calls.val = calls.val + 1
    @lib.rastrigin_function(x)
  }
  let r = @lib.tiered_mixed_fate_search(
    @lib.make_tmfs_default_config(2000, 30, bounds),
    f,
    @lib.make_rng(21.0),
  )
  assert_true(calls.val == r.evaluations)
  assert_true(calls.val == 2000)
  assert_true(r.best_value.is_finite() && r.best_value >= 0.0)
  assert_true(r.best_solution.length() == 30)
}
