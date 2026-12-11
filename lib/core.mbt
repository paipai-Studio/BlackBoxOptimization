// Black-Box Optimization Framework - 核心库

// ===== 数学常量 =====

///|
pub const PI : Double = 3.14159265358979323846

///|
pub const TWO_PI : Double = 6.28318530717958647692

// ===== 工具函数 =====

///|
pub struct RNG {
  mut seed : UInt64
}

///|
pub fn RNG::next(self : RNG) -> Double {
  let mut s = self.seed
  s = s ^ (s >> 12)
  s = s ^ (s << 25)
  s = s ^ (s >> 27)
  let result = s * 0x2545F4914F6CDD1DUL
  self.seed = s
  (result >> 11).to_double() / 9007199254740992.0
}

///|
/// 创建一个与 `self` 当前状态相同、但后续独立推进的副本。
/// 用于让多次算法运行从相同随机流起点出发，避免共享 RNG 时
/// 结果依赖算法执行顺序或注册表顺序。
pub fn RNG::fork(self : RNG) -> RNG {
  RNG::{ seed: self.seed, }
}

///|
pub fn make_rng(seed : Double) -> RNG {
  let mut z = seed.to_uint64() + 0x9E3779B97F4A7C15UL
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL
  RNG::{ seed: (z ^ (z >> 31)) | 1UL, }
}

///|
pub fn reduce_to_pi(x : Double) -> Double {
  let k = (x / TWO_PI).round()
  x - k * TWO_PI
}

///|
pub fn cos_approx(x : Double) -> Double {
  @math.cos(x)
}

///|
pub fn sin_approx(x : Double) -> Double {
  @math.sin(x)
}

///|
pub fn exp_approx(x : Double) -> Double {
  @math.exp(x)
}

///|
pub fn pow_approx(base : Double, exp : Double) -> Double {
  @math.pow(if base <= 0.0 { 0.0001 } else { base }, exp)
}

///|
pub fn max(a : Double, b : Double) -> Double {
  if a > b {
    a
  } else {
    b
  }
}

///|
pub fn min(a : Double, b : Double) -> Double {
  if a < b {
    a
  } else {
    b
  }
}

///|
fn max_int(a : Int32, b : Int32) -> Int32 {
  if a > b {
    a
  } else {
    b
  }
}

///|
fn min_int(a : Int32, b : Int32) -> Int32 {
  if a < b {
    a
  } else {
    b
  }
}

///|
/// 预算成比例的种群缩放：以 budget=50 为基准按比例缩放默认种群，
/// clamp 到 [auto_min(default), default]。
///
/// auto_min 规则：max(4, default / 6)，即设计值越大的算法最小种子越大
/// （SFLA default=30 → auto_min=5；BA default=100 → auto_min=16）。
/// 保证低预算时仍能满足算法的语义最低需求（memeplex 分组、狼群头狼等）。
///
/// registry 层只传默认值（通常 25），population 自适应逻辑完全在框架内。
pub fn scaled_pop(budget : Int32, default : Int32) -> Int32 {
  let auto_min = max_int(4, default / 6)
  let ratio = budget.to_double() / 50.0
  let scaled = (default.to_double() * ratio).to_int()
  let lower = max_int(
    auto_min,
    if default > auto_min {
      auto_min
    } else {
      default
    },
  )
  let raw = if scaled < lower {
    lower
  } else if scaled > default {
    default
  } else {
    scaled
  }
  // population 绝对不能超过 budget —— 否则初始化就直接超预算
  min_int(raw, budget)
}

///|
pub fn abs_val(x : Double) -> Double {
  if x < 0.0 {
    -x
  } else {
    x
  }
}

///|
/// 标准 Box-Muller 变换：由两个 (0,1) 均匀分布样本生成标准正态样本。
pub fn box_muller(u1 : Double, u2 : Double) -> Double {
  let safe_u1 = if u1 <= 0.0 { 1.0e-300 } else { u1 }
  let sqrt_val = (-2.0 * @math.ln(safe_u1)).sqrt()
  sqrt_val * @math.cos(2.0 * PI * u2)
}

///|
/// 返回按 `values` 升序排列的下标（不修改原数组）。
/// 使用标准库 O(n log n) 排序；等值时按（当前）下标确定次序。
pub fn sort_indices(values : Array[Double]) -> Array[Int32] {
  let indices = Array::makei(values.length(), fn(i) { i })
  indices.sort_by(fn(a, b) {
    let cmp = values[a].compare(values[b])
    if cmp == 0 {
      a.compare(b)
    } else {
      cmp
    }
  })
  indices
}

// ===== 核心类型定义 =====

///|
pub struct Bounds {
  min : Double
  max : Double
}

///|
pub fn make_bounds(min : Double, max : Double) -> Bounds {
  Bounds::{ min, max, }
}

///|
/// 将数值裁剪到 `[self.min, self.max]`。
pub fn Bounds::clamp(self : Bounds, x : Double) -> Double {
  max(self.min, min(self.max, x))
}

///|
/// Per-dimension bounds for problems with mixed-scale variables
/// (e.g. x_0 in [-100,100] while x_1 in [-1,1]).
pub struct MultiBounds {
  mins : Array[Double]
  maxs : Array[Double]
}

///|
pub fn make_multi_bounds(
  mins : Array[Double],
  maxs : Array[Double],
) -> MultiBounds {
  MultiBounds::{ mins, maxs, }
}

///|
/// Build uniform per-dimension bounds from a single Bounds object.
pub fn MultiBounds::from_bounds(dim : Int32, bounds : Bounds) -> MultiBounds {
  let mins : Array[Double] = []
  let maxs : Array[Double] = []
  for _i in 0..<dim {
    mins.push(bounds.min)
    maxs.push(bounds.max)
  }
  MultiBounds::{ mins, maxs, }
}

///|
pub fn MultiBounds::dimension(self : MultiBounds) -> Int32 {
  min_int(self.mins.length(), self.maxs.length())
}

///|
pub fn MultiBounds::get_min(self : MultiBounds, d : Int32) -> Double {
  self.mins[d]
}

///|
pub fn MultiBounds::get_max(self : MultiBounds, d : Int32) -> Double {
  self.maxs[d]
}

///|
/// 将物理坐标映射到逐维 `[0, 1]` 归一化坐标。
/// 退化区间（max == min）统一映射为 0。
pub fn MultiBounds::normalize(
  self : MultiBounds,
  x : Array[Double],
) -> Array[Double] {
  let n = min_int(min_int(self.mins.length(), self.maxs.length()), x.length())
  let u = Array::make(n, 0.0)
  for d in 0..<n {
    let range = self.maxs[d] - self.mins[d]
    u[d] = if range == 0.0 { 0.0 } else { (x[d] - self.mins[d]) / range }
  }
  u
}

///|
/// 将 `[0, 1]` 归一化坐标映射回物理坐标。
pub fn MultiBounds::denormalize(
  self : MultiBounds,
  u : Array[Double],
) -> Array[Double] {
  let n = min_int(min_int(self.mins.length(), self.maxs.length()), u.length())
  let x = Array::make(n, 0.0)
  for d in 0..<n {
    x[d] = self.mins[d] + u[d] * (self.maxs[d] - self.mins[d])
  }
  x
}

///|
/// Clamp a vector against the per-dimension bounds.
pub fn MultiBounds::clamp(
  self : MultiBounds,
  x : Array[Double],
) -> Array[Double] {
  let n = min_int(self.mins.length(), x.length())
  let out : Array[Double] = []
  for d in 0..<n {
    out.push(max(self.mins[d], min(self.maxs[d], x[d])))
  }
  out
}

///|
/// Random solution within per-dimension bounds.
pub fn random_solution_mb(
  dim : Int32,
  mb : MultiBounds,
  rng : RNG,
) -> Array[Double] {
  let n = min_int(dim, mb.mins.length())
  let solution = Array::make(n, 0.0)
  for i in 0..<n {
    let r = RNG::next(rng)
    solution[i] = mb.mins[i] + r * (mb.maxs[i] - mb.mins[i])
  }
  solution
}

///|
pub struct OptimizationResult {
  best_solution : Array[Double]
  best_value : Double
  evaluations : Int32
}

///|
pub struct BenchmarkResult {
  algorithm_name : String
  best_value : Double
  evaluations : Int32
  relative_error : Double
}

// ===== 辅助函数 =====

///|
pub fn random_solution(
  dim : Int32,
  bounds : Bounds,
  rng : RNG,
) -> Array[Double] {
  let solution = Array::make(dim, 0.0)
  let range = bounds.max - bounds.min
  for i in 0..<dim {
    let r = RNG::next(rng)
    solution[i] = bounds.min + r * range
  }
  solution
}

///|
pub fn evaluate(
  f : (Array[Double]) -> Double,
  solution : Array[Double],
) -> Double {
  f(solution)
}
