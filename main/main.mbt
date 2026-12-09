///|
struct FuncConfig {
  f : (Array[Double]) -> Double
  name : String
  bounds : @lib.Bounds
  optimal : Double
  base_seed : Double
}

///|
fn make_func_configs() -> Array[FuncConfig] {
  [
    FuncConfig::{
      f: @lib.sphere_function,
      name: "Sphere",
      bounds: @lib.make_bounds(-5.0, 5.0),
      optimal: 0.0,
      base_seed: 100.0,
    },
    FuncConfig::{
      f: @lib.rastrigin_function,
      name: "Rastrigin",
      bounds: @lib.make_bounds(-5.12, 5.12),
      optimal: 0.0,
      base_seed: 200.0,
    },
    FuncConfig::{
      f: @lib.rosenbrock_function,
      name: "Rosenbrock",
      bounds: @lib.make_bounds(-5.0, 5.0),
      optimal: 0.0,
      base_seed: 300.0,
    },
    FuncConfig::{
      f: @lib.ackley_function,
      name: "Ackley",
      bounds: @lib.make_bounds(-32.768, 32.768),
      optimal: 0.0,
      base_seed: 400.0,
    },
    FuncConfig::{
      f: @lib.griewank_function,
      name: "Griewank",
      bounds: @lib.make_bounds(-600.0, 600.0),
      optimal: 0.0,
      base_seed: 500.0,
    },
    FuncConfig::{
      f: @lib.schwefel_function,
      name: "Schwefel",
      bounds: @lib.make_bounds(-500.0, 500.0),
      optimal: 0.0,
      base_seed: 600.0,
    },
  ]
}

///|
fn main {
  // ===== Markdown 基准表生成 =====
  // 生成所有 registry 算法在经典基准函数上的 Markdown 对比表，
  // 直接输出到 stdout，可重定向到 README 或单独文件。
  //
  // 口径与 README 现有基准表一致：
  //   维度 = 5, 预算 = 10000, trials = 20
  //   seed = base_seed + trial * 1000（每函数一个 base_seed）
  //   同一 trial 内每个算法从相同的随机流起点独立 fork，
  //   结果与注册表顺序无关、可单独复现。

  let dim = 5
  let budget = 10000
  let trials = 20
  let funcs = make_func_configs()

  let cfgs : Array[@lib.BenchFuncCfg] = []
  for i in 0..<funcs.length() {
    let f = funcs[i]
    cfgs.push(
      @lib.make_bench_func_cfg(f.f, f.name, f.bounds, f.optimal, f.base_seed),
    )
  }

  println("=== Markdown 基准表 ===")
  println("维度: \{dim}, 预算: \{budget}, trials: \{trials}")
  println("算法数: \{@lib.default_algorithms().length()}")
  println("")

  let md = @lib.generate_markdown_benchmark(cfgs, dim, budget, trials)
  println(md)
}
