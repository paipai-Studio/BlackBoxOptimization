// BlackBox Optimization 测试 - 基础设施部分

///|
test "cos_approx basic values" {
  assert_eq(@lib.cos_approx(0.0), 1.0)
  let cos_pi = @lib.cos_approx(@lib.PI)
  assert_true(cos_pi > -1.05)
  assert_true(cos_pi < -0.95)
  let cos_pi_half = @lib.cos_approx(@lib.PI / 2.0)
  assert_true(cos_pi_half > -0.05)
  assert_true(cos_pi_half < 0.05)
}

///|
test "cos_approx periodicity" {
  let result = @lib.cos_approx(3.0 * @lib.PI)
  assert_true(result > -1.05)
  assert_true(result < -0.95)
}

///|
test "exp_approx basic values" {
  assert_eq(@lib.exp_approx(0.0), 1.0)
  let result = @lib.exp_approx(1.0)
  assert_true(result > 2.5)
  assert_true(result < 3.0)
}

///|
test "exp_approx negative values" {
  let result = @lib.exp_approx(-1.0)
  assert_true(result > 0.0)
  assert_true(result < 1.0)
}

///|
test "max and min functions" {
  assert_eq(@lib.max(3.0, 5.0), 5.0)
  assert_eq(@lib.max(-1.0, -5.0), -1.0)
  assert_eq(@lib.min(3.0, 5.0), 3.0)
  assert_eq(@lib.min(-1.0, -5.0), -5.0)
}

///|
test "abs_val function" {
  assert_eq(@lib.abs_val(5.0), 5.0)
  assert_eq(@lib.abs_val(-5.0), 5.0)
  assert_eq(@lib.abs_val(0.0), 0.0)
}

///|
test "reduce_to_pi" {
  let result = @lib.reduce_to_pi(0.0)
  assert_eq(result, 0.0)
}

///|
test "RNG generates values in [0,1)" {
  let rng = @lib.make_rng(42.0)
  let val = @lib.RNG::next(rng)
  assert_true(val >= 0.0)
  assert_true(val < 1.0)
}

///|
test "RNG deterministic with same seed" {
  let rng1 = @lib.make_rng(123.0)
  let val1 = @lib.RNG::next(rng1)
  let val2 = @lib.RNG::next(rng1)

  let rng3 = @lib.make_rng(123.0)
  let val3 = @lib.RNG::next(rng3)
  let val4 = @lib.RNG::next(rng3)

  assert_eq(val1, val3)
  assert_eq(val2, val4)
}

///|
test "RNG advances state across successive calls" {
  let rng = @lib.make_rng(42.0)
  let values : Array[Double] = []
  for _i in 0..<16 {
    values.push(@lib.RNG::next(rng))
  }
  let mut all_same = true
  for i in 1..<values.length() {
    if values[i] != values[0] {
      all_same = false
    }
  }
  assert_false(all_same)
}

///|
test "RNG fork restarts an independent stream from current state" {
  let rng = @lib.make_rng(7.0)
  let first = @lib.RNG::next(rng)
  let forked = rng.fork()

  // fork 与原句柄从同一状态出发，但后续互不影响。
  let second_original = @lib.RNG::next(rng)
  let first_forked = @lib.RNG::next(forked)
  let second_forked = @lib.RNG::next(forked)

  let fresh = @lib.make_rng(7.0)
  let expected_first = @lib.RNG::next(fresh)
  let expected_second = @lib.RNG::next(fresh)
  let expected_third = @lib.RNG::next(fresh)

  assert_eq(first, expected_first)
  assert_eq(second_original, expected_second)
  assert_eq(first_forked, expected_second)
  assert_eq(second_forked, expected_third)
}

///|
test "RNG independent seeds produce independent streams" {
  let rng1 = @lib.make_rng(1.0)
  let rng2 = @lib.make_rng(2.0)
  let v1 = @lib.RNG::next(rng1)
  let v2 = @lib.RNG::next(rng2)
  assert_true(v1 != v2)
}

///|
test "random search samples distinct points with one RNG handle" {
  let visited : Array[Array[Double]] = []
  let f = fn(x : Array[Double]) {
    visited.push(x)
    @lib.sphere_function(x)
  }
  let config = @lib.make_random_search_config(
    50,
    3,
    @lib.make_bounds(-5.0, 5.0),
  )
  let result = @lib.random_search(config, f, @lib.make_rng(42.0))

  assert_eq(result.evaluations, 50)
  let mut distinct = 0
  for i in 1..<visited.length() {
    if visited[i][0] != visited[0][0] {
      distinct = distinct + 1
    }
  }
  assert_true(distinct > 40)
}

///|
test "benchmark run does not consume caller RNG stream" {
  let rng = @lib.make_rng(42.0)
  let expected = @lib.make_rng(42.0)

  let _ = @lib.run_benchmark_at_evals(
    @lib.sphere_function,
    "Sphere",
    3,
    @lib.make_bounds(-5.0, 5.0),
    0.0,
    200,
    rng,
  )

  // 若 benchmark 直接把共享 rng 传给算法，调用方的下一个随机数会被推进很多步。
  assert_eq(@lib.RNG::next(rng), @lib.RNG::next(expected))
}

///|
test "Bounds::clamp clips both sides" {
  let b = @lib.make_bounds(-2.0, 3.0)
  assert_eq(b.clamp(-5.0), -2.0)
  assert_eq(b.clamp(0.5), 0.5)
  assert_eq(b.clamp(9.0), 3.0)
  assert_eq(b.clamp(-2.0), -2.0)
  assert_eq(b.clamp(3.0), 3.0)
}

///|
test "sort_indices orders ascending and preserves input" {
  let values = [3.0, -1.0, 2.0, -1.0, 0.0]
  let snapshot = [3.0, -1.0, 2.0, -1.0, 0.0]
  let idx = @lib.sort_indices(values)
  assert_eq(idx.length(), 5)
  for k in 1..<idx.length() {
    assert_true(values[idx[k - 1]] <= values[idx[k]])
  }
  // 等值时按下标升序，保证确定性。
  assert_eq(idx[0], 1)
  assert_eq(idx[1], 3)
  assert_eq(idx[2], 4)
  for i in 0..<values.length() {
    assert_eq(values[i], snapshot[i])
  }
}

///|
test "sort_indices handles empty and single element" {
  let empty : Array[Double] = []
  assert_eq(@lib.sort_indices(empty).length(), 0)
  let single = [42.0]
  let idx = @lib.sort_indices(single)
  assert_eq(idx.length(), 1)
  assert_eq(idx[0], 0)
}

///|
test "MultiBounds normalize and denormalize round-trip" {
  let mb = @lib.make_multi_bounds([-100.0, 0.0, 5.0], [100.0, 10.0, 5.0])
  let physical = [0.0, 5.0, 5.0]
  let u = mb.normalize(physical)
  assert_eq(u[0], 0.5)
  assert_eq(u[1], 0.5)
  // 退化区间归一化为 0。
  assert_eq(u[2], 0.0)
  let back = mb.denormalize(u)
  assert_eq(back[0], 0.0)
  assert_eq(back[1], 5.0)
  assert_eq(back[2], 5.0)
}

///|
test "AlgoEntry.run_multi maps coordinates and reports physical solution" {
  let algos = @lib.default_algorithms()
  let random_search = algos[0]
  // x0 ∈ [-1000,1000], x1 ∈ [0,1], x2 ∈ [10,20]；最优点取各维下界。
  let mb = @lib.make_multi_bounds([-1000.0, 0.0, 10.0], [1000.0, 1.0, 20.0])
  let observed : Array[Array[Double]] = []
  let f = fn(x : Array[Double]) {
    observed.push(x.copy())
    (x[0] + 1000.0) * (x[0] + 1000.0) +
    x[1] * x[1] +
    (x[2] - 10.0) * (x[2] - 10.0)
  }
  let result = random_search.run_multi(60, mb, @lib.make_rng(5.0), f)
  assert_eq(result.evaluations, 60)
  for x in observed {
    assert_true(x[0] >= -1000.0 && x[0] <= 1000.0)
    assert_true(x[1] >= 0.0 && x[1] <= 1.0)
    assert_true(x[2] >= 10.0 && x[2] <= 20.0)
  }
  assert_true(
    result.best_solution[0] >= -1000.0 && result.best_solution[0] <= 1000.0,
  )
  assert_true(result.best_solution[1] >= 0.0 && result.best_solution[1] <= 1.0)
  assert_true(
    result.best_solution[2] >= 10.0 && result.best_solution[2] <= 20.0,
  )
  assert_true(result.best_value < 1.0e8)
}

///|
test "MDS respects total evaluation budget" {
  let config = @lib.make_mds_config(200, 3, @lib.make_bounds(-5.0, 5.0), 25)
  let result = @lib.multi_directional_search(
    config,
    @lib.sphere_function,
    @lib.make_rng(42.0),
  )
  assert_true(result.evaluations <= 200)
}

///|
test "sphere function at origin" {
  let zeros : Array[Double] = [0.0, 0.0, 0.0]
  let result = @lib.sphere_function(zeros)
  assert_eq(result, 0.0)
}

///|
test "sphere function at non-origin" {
  let input : Array[Double] = [1.0, 2.0, 3.0]
  let result = @lib.sphere_function(input)
  assert_eq(result, 14.0)
}

///|
test "rastrigin function at origin" {
  let zeros : Array[Double] = [0.0, 0.0, 0.0]
  let result = @lib.rastrigin_function(zeros)
  assert_eq(result, 0.0)
}

///|
test "rastrigin function non-negative" {
  let input : Array[Double] = [1.0, 2.0, 3.0]
  let result = @lib.rastrigin_function(input)
  assert_true(result >= 0.0)
}

///|
test "rosenbrock function at origin" {
  let input : Array[Double] = [1.0, 1.0, 1.0]
  let result = @lib.rosenbrock_function(input)
  assert_eq(result, 0.0)
}

///|
test "rosenbrock function at non-optimal" {
  let input : Array[Double] = [0.0, 0.0, 0.0]
  let result = @lib.rosenbrock_function(input)
  assert_true(result > 0.0)
}

///|
test "array_sum function" {
  let arr : Array[Double] = [1.0, 2.0, 3.0, 4.0]
  let result = @lib.array_sum(arr)
  assert_eq(result, 10.0)
}

///|
test "array_min function" {
  let arr : Array[Double] = [3.0, 1.0, 4.0, 1.0, 5.0]
  let result = @lib.array_min(arr)
  assert_eq(result, 1.0)
}

///|
test "array_max function" {
  let arr : Array[Double] = [3.0, 1.0, 4.0, 1.0, 5.0]
  let result = @lib.array_max(arr)
  assert_eq(result, 5.0)
}

///|
test "array_avg function" {
  let arr : Array[Double] = [2.0, 4.0, 6.0]
  let result = @lib.array_avg(arr)
  assert_eq(result, 4.0)
}

///|
test "calc_relative_error with zero optimal" {
  let error1 = @lib.calc_relative_error(0.0, 0.0)
  assert_eq(error1, 0.0)

  let error2 = @lib.calc_relative_error(5.0, 0.0)
  assert_eq(error2, 5.0)
}

///|
test "calc_relative_error with non-zero optimal" {
  let error = @lib.calc_relative_error(110.0, 100.0)
  assert_eq(error, 0.1)
}

///|
test "random_solution generates within bounds" {
  let bounds = @lib.make_bounds(-5.0, 5.0)
  let rng = @lib.make_rng(42.0)
  let solution = @lib.random_solution(5, bounds, rng)

  for i in 0..<solution.length() {
    assert_true(solution[i] >= -5.0)
    assert_true(solution[i] <= 5.0)
  }
}

///|
test "evaluate function works" {
  let f = @lib.sphere_function
  let solution : Array[Double] = [1.0, 2.0]
  let result = @lib.evaluate(f, solution)
  assert_eq(result, 5.0)
}

///|
test "pow_approx works correctly" {
  let result1 = @lib.pow_approx(2.0, 3.0)
  assert_true(result1 > 7.0 && result1 < 9.0)

  let result2 = @lib.pow_approx(4.0, 0.5)
  assert_true(result2 > 1.5 && result2 < 2.5)
}

///|
test "sin_approx basic values" {
  assert_true(@lib.abs_val(@lib.sin_approx(0.0)) < 0.001)
  let sin_half = @lib.sin_approx(@lib.PI / 2.0)
  assert_true(sin_half > 0.99 && sin_half < 1.01)
  let sin_pi = @lib.sin_approx(@lib.PI)
  assert_true(@lib.abs_val(sin_pi) < 0.01)
}

