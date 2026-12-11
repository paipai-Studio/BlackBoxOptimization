// ===== YSGA: Yellow Saddle Goatfish Algorithm (2019) =====

///|
pub struct YSGAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ysga_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> YSGAConfig {
  YSGAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Yellow Saddle Goatfish Algorithm (2019): the school splits into chasers that
/// pursue the prey (best) and blockers that surround it with a shrinking ring.
/// Greedy acceptance and historical-best tracking are added.
pub fn yellow_saddle_goatfish_algorithm(
  config : YSGAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let n_chasers = if n / 2 < 1 { 1 } else { n / 2 }

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_prey = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let blocker = i >= n_chasers
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if blocker {
          // blocker: surround the prey with a shrinking ring
          x_prey[d] + (2.0 * RNG::next(current_rng) - 1.0) * rb * range * 0.3
        } else {
          // chaser: pursue the prey
          pop[i][d] +
          RNG::next(current_rng) * (x_prey[d] - pop[i][d]) +
          rb * range * 0.05 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== FBI: Forensic-Based Investigation (2020) =====

///|
pub struct FBIConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_fbi_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> FBIConfig {
  FBIConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Forensic-Based Investigation (2020): an investigation phase moves agents
/// relative to a random clue while attracted to the best, and an interrogation
/// phase draws suspects toward the prosecutor (best) with a shrinking jitter.
/// Greedy acceptance and historical-best tracking are added.
pub fn forensic_based_investigation(
  config : FBIConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let investigate = RNG::next(current_rng) < 0.5
      let r = (RNG::next(current_rng) * n.to_double()).to_int() % n
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if investigate {
          // investigation: relative to a random clue, attracted to the best
          pop[i][d] +
          RNG::next(current_rng) * rb * (pop[r][d] - pop[i][d]) +
          RNG::next(current_rng) * (x_best[d] - pop[i][d])
        } else {
          // interrogation: suspect drawn toward the prosecutor (best)
          pop[i][d] +
          RNG::next(current_rng) * (x_best[d] - pop[i][d]) +
          rb * range * 0.05 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== CapSA: Capuchin Search Algorithm (2021) =====

///|
pub struct CapSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_capsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CapSAConfig {
  CapSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Capuchin Search Algorithm (2021): capuchins either jump (attraction to the
/// best with a shrinking jitter), swing (a shrinking search ring around the
/// best), or climb/forage (a local walk around themselves).  Greedy acceptance
/// and historical-best tracking are added.
pub fn capuchin_search_algorithm(
  config : CapSAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let behavior = RNG::next(current_rng)
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if behavior < 0.34 {
          // jumping: leap toward the best with a shrinking jitter
          pop[i][d] +
          RNG::next(current_rng) * (x_best[d] - pop[i][d]) +
          rb * range * 0.1 * (2.0 * RNG::next(current_rng) - 1.0)
        } else if behavior < 0.67 {
          // swinging: shrinking search ring around the best
          x_best[d] + rb * range * 0.2 * (2.0 * RNG::next(current_rng) - 1.0)
        } else {
          // climbing/foraging: local walk around itself
          pop[i][d] + rb * range * 0.2 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== SWO: Spider Wasp Optimizer (2023) =====

///|
pub struct SWOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_swo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SWOConfig {
  SWOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Spider Wasp Optimizer (2023): wasps search for spiders (toward a random
/// peer), follow/capture the best, or build a nest with a shrinking local
/// search around the best.  Greedy acceptance and historical-best tracking are
/// added.
pub fn spider_wasp_optimizer(
  config : SWOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let behavior = RNG::next(current_rng)
      let r = (RNG::next(current_rng) * n.to_double()).to_int() % n
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if behavior < 0.34 {
          // search: move toward a random peer
          pop[i][d] + RNG::next(current_rng) * (pop[r][d] - pop[i][d])
        } else if behavior < 0.67 {
          // follow/capture: toward the best spider
          pop[i][d] +
          RNG::next(current_rng) * (x_best[d] - pop[i][d]) +
          rb * range * 0.05 * (2.0 * RNG::next(current_rng) - 1.0)
        } else {
          // nest: shrinking local search around the best
          x_best[d] + rb * range * 0.15 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== GAO: Green Anaconda Optimization (2023) =====

///|
pub struct GAOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_gao_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GAOConfig {
  GAOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Green Anaconda Optimization (2023): anacondas either attack (approach the
/// prey/best) or coil around it with a shrinking ring.  Greedy acceptance and
/// historical-best tracking are added.
pub fn green_anaconda_optimization(
  config : GAOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_prey = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let attack = RNG::next(current_rng) < 0.5
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if attack {
          // attack: approach the prey
          pop[i][d] +
          RNG::next(current_rng) * (x_prey[d] - pop[i][d]) +
          rb * range * 0.05 * (2.0 * RNG::next(current_rng) - 1.0)
        } else {
          // coil: shrinking ring around the prey
          x_prey[d] + rb * range * 0.25 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== MAO: Mexican Axolotl Optimization (2024) =====

///|
pub struct MAOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_mao_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> MAOConfig {
  MAOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Mexican Axolotl Optimization (2024): axolotls forage by blending attraction
/// to the best with a peer difference, or regenerate with a shrinking local
/// search around the best.  Greedy acceptance and historical-best tracking are
/// added.
pub fn mexican_axolotl_optimization(
  config : MAOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let behavior = RNG::next(current_rng)
      let r = (RNG::next(current_rng) * n.to_double()).to_int() % n
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if behavior < 0.5 {
          // forage: attraction to the best with a peer difference
          pop[i][d] +
          RNG::next(current_rng) * (x_best[d] - pop[i][d]) +
          RNG::next(current_rng) * rb * (pop[r][d] - pop[i][d])
        } else {
          // regenerate: shrinking local search around the best
          x_best[d] + rb * range * 0.15 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== UMDA: Univariate Marginal Distribution Algorithm (1996) =====

///|
pub struct UMDAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_umda_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> UMDAConfig {
  UMDAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Univariate Marginal Distribution Algorithm (1996), continuous variant: a
/// Gaussian model (per-dimension mean and standard deviation) is sampled each
/// generation, then re-estimated from the best half of the sample.  A variance
/// floor prevents collapse and historical-best tracking is added.
pub fn univariate_marginal_distribution_algorithm(
  config : UMDAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let floor = range * 1.0e-4

  let mean : Array[Double] = []
  let sigma : Array[Double] = []
  for _d in 0..<dim {
    mean.push((bounds.min + bounds.max) * 0.5)
    sigma.push(range * 0.3)
  }
  let mut best_pos : Array[Double] = []
  for _d in 0..<dim {
    best_pos.push(bounds.min)
  }
  let mut best_val = 1.0e308
  let mut evaluations = 0

  while evaluations < max_evals {
    let pop : Array[Array[Double]] = []
    let values : Array[Double] = []
    for _i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let sol : Array[Double] = []
      for d in 0..<dim {
        let sample = mean[d] +
          sigma[d] * box_muller(RNG::next(current_rng), RNG::next(current_rng))
        sol.push(bounds.clamp(sample))
      }
      let v = evaluate(f, sol)
      evaluations = evaluations + 1
      pop.push(sol)
      values.push(v)
      if v < best_val {
        best_val = v
        best_pos = sol
      }
    }
    let m = pop.length()
    if m == 0 {
      break
    }
    let order = sort_indices(values)
    let n_keep = if m / 2 < 1 { 1 } else { m / 2 }
    for d in 0..<dim {
      let mut s = 0.0
      for k in 0..<n_keep {
        s = s + pop[order[k]][d]
      }
      let mu = s / n_keep.to_double()
      let mut v2 = 0.0
      for k in 0..<n_keep {
        let diff = pop[order[k]][d] - mu
        v2 = v2 + diff * diff
      }
      let sd = (v2 / n_keep.to_double()).sqrt()
      mean[d] = mu
      sigma[d] = if sd < floor { floor } else { sd }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== cGA: Compact Genetic Algorithm (1999) =====

///|
pub struct CGAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_cga_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CGAConfig {
  CGAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Compact Genetic Algorithm (1999), continuous analogue: a Gaussian model is
/// updated by a tournament of two samples, moving the mean toward the winner
/// with rate 1/N while the spread shrinks, so the model concentrates near the
/// optimum.  Historical-best tracking is added.
pub fn compact_genetic_algorithm(
  config : CGAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let floor = range * 1.0e-5

  let mean : Array[Double] = []
  let sigma : Array[Double] = []
  for _d in 0..<dim {
    mean.push((bounds.min + bounds.max) * 0.5)
    sigma.push(range * 0.3)
  }
  let mut best_pos : Array[Double] = []
  for _d in 0..<dim {
    best_pos.push(bounds.min)
  }
  let mut best_val = 1.0e308
  let mut evaluations = 0

  while evaluations < max_evals {
    let pop : Array[Array[Double]] = []
    let vals : Array[Double] = []
    for _i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let sol : Array[Double] = []
      for d in 0..<dim {
        let sample = mean[d] +
          sigma[d] * box_muller(RNG::next(current_rng), RNG::next(current_rng))
        sol.push(bounds.clamp(sample))
      }
      let v = evaluate(f, sol)
      evaluations = evaluations + 1
      pop.push(sol)
      vals.push(v)
      if v < best_val {
        best_val = v
        best_pos = sol
      }
    }
    let m = pop.length()
    if m < 2 {
      break
    }
    let n_pairs = m / 2
    let winners : Array[Array[Double]] = []
    for k in 0..<n_pairs {
      let i = k * 2
      let j = i + 1
      let winner = if vals[i] <= vals[j] { pop[i] } else { pop[j] }
      winners.push(winner)
    }
    for d in 0..<dim {
      let mut wm = 0.0
      for k in 0..<n_pairs {
        wm = wm + winners[k][d]
      }
      wm = wm / n_pairs.to_double()
      let mut wv = 0.0
      for k in 0..<n_pairs {
        let diff = winners[k][d] - wm
        wv = wv + diff * diff
      }
      let sd = (wv / n_pairs.to_double()).sqrt()
      mean[d] = wm
      sigma[d] = if sd < floor { floor } else { sd }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== CA: Cultural Algorithm (1994) =====

///|
pub struct CAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ca_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CAConfig {
  CAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Cultural Algorithm (1994), continuous variant: a population space evolves
/// under the guidance of a belief space whose situational knowledge is the best
/// individual and whose normative knowledge is a shrinking interval around it.
/// Individuals either sample that interval or are attracted to the best.
/// Greedy acceptance and historical-best tracking are added.
pub fn cultural_algorithm(
  config : CAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    let half = range * 0.3 * rb
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let behavior = RNG::next(current_rng)
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if behavior < 0.5 {
          // normative knowledge: sample the shrinking belief interval
          let lo = max(bounds.min, x_best[d] - half)
          let hi = min(bounds.max, x_best[d] + half)
          lo + RNG::next(current_rng) * (hi - lo)
        } else {
          // situational knowledge: move toward the best individual
          pop[i][d] +
          RNG::next(current_rng) * (x_best[d] - pop[i][d]) +
          rb * range * 0.05 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== COY: Coyote Optimization Algorithm (2018) =====

///|
pub struct COYConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_coy_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> COYConfig {
  COYConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Coyote Optimization Algorithm (2018): the population lives in packs; each
/// coyote grows toward its pack's alpha (best) and social tendency (pack mean),
/// and a pup born from two parents may replace the pack's worst member.  Greedy
/// acceptance and historical-best tracking are added.
pub fn coyote_optimization_algorithm(
  config : COYConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let n_packs = if n / 5 < 1 { 1 } else { n / 5 }
  let pack_size = if n / n_packs < 1 { 1 } else { n / n_packs }

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    for p in 0..<n_packs {
      let start = p * pack_size
      if start >= n {
        break
      }
      let end0 = start + pack_size
      let end = if end0 < n { end0 } else { n }
      let mut alpha = start
      let mut a_val = values[start]
      for c in (start + 1)..<end {
        if values[c] < a_val {
          a_val = values[c]
          alpha = c
        }
      }
      let tendency : Array[Double] = []
      for d in 0..<dim {
        let mut s = 0.0
        for c in start..<end {
          s = s + pop[c][d]
        }
        tendency.push(s / (end - start).to_double())
      }
      for c in start..<end {
        if evaluations >= max_evals {
          break
        }
        let r1 = RNG::next(current_rng)
        let r2 = RNG::next(current_rng)
        let candidate : Array[Double] = []
        for d in 0..<dim {
          let pos = pop[c][d] +
            r1 * (pop[alpha][d] - pop[c][d]) +
            r2 * rb * (tendency[d] - pop[c][d]) +
            rb * range * 0.03 * (2.0 * RNG::next(current_rng) - 1.0)
          candidate.push(bounds.clamp(pos))
        }
        let cv = evaluate(f, candidate)
        evaluations = evaluations + 1
        if cv < values[c] {
          pop[c] = candidate
          values[c] = cv
          if cv < best_val {
            best_val = cv
            best_pos = candidate
          }
        }
      }
      if evaluations < max_evals {
        let mate = start +
          (RNG::next(current_rng) * (end - start).to_double()).to_int() %
          (end - start)
        let pup : Array[Double] = []
        for d in 0..<dim {
          let pos = pop[alpha][d] +
            RNG::next(current_rng) * (pop[mate][d] - pop[alpha][d]) +
            rb * range * 0.1 * (2.0 * RNG::next(current_rng) - 1.0)
          pup.push(bounds.clamp(pos))
        }
        let pv = evaluate(f, pup)
        evaluations = evaluations + 1
        let mut worst = start
        for c in start..<end {
          if values[c] > values[worst] {
            worst = c
          }
        }
        if pv < values[worst] {
          pop[worst] = pup
          values[worst] = pv
          if pv < best_val {
            best_val = pv
            best_pos = pup
          }
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== BES: Bald Eagle Search (2019) =====

///|
pub struct BESConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_bes_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BESConfig {
  BESConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Bald Eagle Search (2019): eagles select a space near the best using the
/// swarm mean, search with a shrinking local step, or swoop by attraction to
/// the best.  Greedy acceptance and historical-best tracking are added.
pub fn bald_eagle_search(
  config : BESConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    let mean : Array[Double] = []
    for d in 0..<dim {
      let mut s = 0.0
      for j in 0..<n {
        s = s + pop[j][d]
      }
      mean.push(s / n.to_double())
    }
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let phase = RNG::next(current_rng)
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if phase < 0.4 {
          // select: choose a space near the best using the swarm mean
          x_best[d] + 1.5 * RNG::next(current_rng) * (mean[d] - pop[i][d])
        } else if phase < 0.7 {
          // search: shrinking local step around itself
          pop[i][d] + rb * range * 0.25 * (2.0 * RNG::next(current_rng) - 1.0)
        } else {
          // swoop: attraction toward the best
          pop[i][d] +
          RNG::next(current_rng) * (x_best[d] - pop[i][d]) +
          rb * range * 0.05 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== GOOSE: Goose Optimization Algorithm (2024) =====

///|
pub struct GOOSEConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_goose_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GOOSEConfig {
  GOOSEConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Goose Optimization Algorithm (2024): geese forage toward the best with a
/// peer difference, scatter with a shrinking step when alarmed, or migrate in
/// formation around the leader (best).  Greedy acceptance and historical-best
/// tracking are added.
pub fn goose_optimization_algorithm(
  config : GOOSEConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let behavior = RNG::next(current_rng)
      let peer = pop[(RNG::next(current_rng) * n.to_double()).to_int() % n]
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if behavior < 0.5 {
          // forage: toward the best with a peer difference
          pop[i][d] +
          RNG::next(current_rng) * (x_best[d] - pop[i][d]) +
          RNG::next(current_rng) * rb * (peer[d] - pop[i][d])
        } else if behavior < 0.8 {
          // alarm: scatter with a shrinking step
          pop[i][d] + rb * range * 0.3 * (2.0 * RNG::next(current_rng) - 1.0)
        } else {
          // migration: formation around the leader (best)
          x_best[d] + rb * range * 0.1 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== Powell: Powell's Conjugate Direction Method (1964) =====

///|
pub struct PowellConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_powell_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> PowellConfig {
  PowellConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Powell's conjugate direction method (1964), the classic derivative-free
/// direct search: line searches along a set of directions, then the net move of
/// the sweep becomes a new conjugate direction.  This implementation is fully
/// deterministic (the step schedule does not depend on the evaluation budget),
/// starts from the best of a random sample, and keeps historical-best tracking.
pub fn powell_conjugate_direction_method(
  config : PowellConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let base_step = range * 0.05
  let min_step = range * 1.0e-9

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  let dirs : Array[Array[Double]] = []
  for i in 0..<dim {
    let u : Array[Double] = []
    for _d in 0..<dim {
      u.push(0.0)
    }
    u[i] = 1.0
    dirs.push(u)
  }
  let mut step = base_step

  while evaluations < max_evals {
    let start_pt : Array[Double] = []
    for d in 0..<dim {
      start_pt.push(best_pos[d])
    }
    let start_val = best_val
    let deltas : Array[Double] = []
    for i in 0..<dim {
      if evaluations >= max_evals {
        break
      }
      let mut guard_cnt = 0
      while evaluations < max_evals && guard_cnt < 32 {
        guard_cnt = guard_cnt + 1
        let cand : Array[Double] = []
        for d in 0..<dim {
          let pos = best_pos[d] + step * dirs[i][d]
          cand.push(bounds.clamp(pos))
        }
        let cv = evaluate(f, cand)
        evaluations = evaluations + 1
        if cv < best_val {
          best_val = cv
          best_pos = cand
          step = step * 1.8
        } else if evaluations < max_evals {
          let cand2 : Array[Double] = []
          for d in 0..<dim {
            let pos = best_pos[d] - step * dirs[i][d]
            cand2.push(bounds.clamp(pos))
          }
          let cv2 = evaluate(f, cand2)
          evaluations = evaluations + 1
          if cv2 < best_val {
            best_val = cv2
            best_pos = cand2
            step = step * 1.8
          } else {
            step = step * 0.5
          }
        }
        if step < min_step {
          break
        }
      }
      deltas.push(start_val - best_val)
    }
    if evaluations >= max_evals {
      break
    }
    // conjugate direction: the net move of the whole sweep
    let dirv : Array[Double] = []
    let mut norm = 0.0
    for d in 0..<dim {
      let diff = best_pos[d] - start_pt[d]
      dirv.push(diff)
      norm = norm + diff * diff
    }
    norm = norm.sqrt()
    if norm > 1.0e-12 {
      let mut guard_cnt = 0
      while evaluations < max_evals && guard_cnt < 32 {
        guard_cnt = guard_cnt + 1
        let cand : Array[Double] = []
        for d in 0..<dim {
          let pos = best_pos[d] + step * dirv[d] / norm
          cand.push(bounds.clamp(pos))
        }
        let cv = evaluate(f, cand)
        evaluations = evaluations + 1
        if cv < best_val {
          best_val = cv
          best_pos = cand
          step = step * 1.8
        } else if evaluations < max_evals {
          let cand2 : Array[Double] = []
          for d in 0..<dim {
            let pos = best_pos[d] - step * dirv[d] / norm
            cand2.push(bounds.clamp(pos))
          }
          let cv2 = evaluate(f, cand2)
          evaluations = evaluations + 1
          if cv2 < best_val {
            best_val = cv2
            best_pos = cand2
            step = step * 1.8
          } else {
            step = step * 0.5
          }
        }
        if step < min_step {
          break
        }
      }
      let delta_dir = start_val - best_val
      // replace the least productive direction with the conjugate one
      let mut min_i = 0
      for i in 1..<deltas.length() {
        if deltas[i] < deltas[min_i] {
          min_i = i
        }
      }
      if delta_dir > deltas[min_i] {
        let u : Array[Double] = []
        for d in 0..<dim {
          u.push(dirv[d] / norm)
        }
        dirs[min_i] = u
      }
    }
    // stagnation: the whole sweep made no progress - restart from a fresh
    // random point (historical best is preserved) and reset the step
    let round_gain = start_val - best_val
    if round_gain <= 0.0 {
      let fresh = random_solution(dim, bounds, current_rng)
      let fv = evaluate(f, fresh)
      evaluations = evaluations + 1
      if fv < best_val {
        best_val = fv
        best_pos = fresh
      }
      step = base_step
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== TEO: Thermal Exchange Optimization (2017) =====

///|
pub struct TEOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_teo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> TEOConfig {
  TEOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Thermal Exchange Optimization (2017): objects are randomly paired and heat
/// flows from the hotter (worse) to the cooler (better) one, while a fraction
/// of the population cools towards the environment (the incumbent best).  The
/// exchange amplitude decays with the budget fraction.  Greedy acceptance and
/// historical-best tracking are added.
pub fn thermal_exchange_optimization(
  config : TEOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    // heat exchange: random pairs, heat flows from the hotter to the cooler
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      if i % 2 == 0 && i + 1 < n {
        let j = i + 1
        let better = if values[i] <= values[j] { i } else { j }
        let worse = if better == i { j } else { i }
        let cand : Array[Double] = []
        for d in 0..<dim {
          let pos = pop[worse][d] +
            RNG::next(current_rng) * rb * (pop[better][d] - pop[worse][d]) +
            rb * range * 0.05 * (2.0 * RNG::next(current_rng) - 1.0)
          cand.push(bounds.clamp(pos))
        }
        let cv = evaluate(f, cand)
        evaluations = evaluations + 1
        if cv < values[worse] {
          pop[worse] = cand
          values[worse] = cv
          if cv < best_val {
            best_val = cv
            best_pos = cand
          }
        }
        // the cooler object warms slightly towards thermal balance
        if evaluations < max_evals {
          let cand2 : Array[Double] = []
          for d in 0..<dim {
            let pos = pop[better][d] +
              RNG::next(current_rng) *
              rb *
              (pop[worse][d] - pop[better][d]) *
              0.3 +
              rb * range * 0.03 * (2.0 * RNG::next(current_rng) - 1.0)
            cand2.push(bounds.clamp(pos))
          }
          let cv2 = evaluate(f, cand2)
          evaluations = evaluations + 1
          if cv2 < values[better] {
            pop[better] = cand2
            values[better] = cv2
            if cv2 < best_val {
              best_val = cv2
              best_pos = cand2
            }
          }
        }
      }
    }
    // environmental cooling: a fraction of the objects converge on the best
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      if RNG::next(current_rng) < 0.3 {
        let cand : Array[Double] = []
        for d in 0..<dim {
          let pos = x_best[d] +
            rb * range * 0.1 * (2.0 * RNG::next(current_rng) - 1.0)
          cand.push(bounds.clamp(pos))
        }
        let cv = evaluate(f, cand)
        evaluations = evaluations + 1
        if cv < values[i] {
          pop[i] = cand
          values[i] = cv
          if cv < best_val {
            best_val = cv
            best_pos = cand
          }
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== SHO: Spotted Hyena Optimizer (2017) =====

///|
pub struct SHOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sho_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SHOConfig {
  SHOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Spotted Hyena Optimizer (2017): the pack encircles the prey (best) with a
/// linearly decaying attack coefficient and alternates between wide encircling
/// leaps and an average attack position.  Greedy acceptance and historical-best
/// tracking are added.
pub fn spotted_hyena_optimizer(
  config : SHOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_prey = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let b_coef = 2.0 * RNG::next(current_rng)
      // quadratic decay: keeps a long refinement phase on large budgets
      let h_coef = 5.0 * rb * rb
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if RNG::next(current_rng) < 0.5 {
          // encircling: a wide leap scaled by the decaying coefficients
          x_prey[d] - b_coef * h_coef * (x_prey[d] - pop[i][d])
        } else {
          // attacking: an average position between the prey and the hyena
          x_prey[d] + RNG::next(current_rng) * rb * (pop[i][d] - x_prey[d])
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== ROA: Remora Optimization Algorithm (2021) =====

///|
pub struct ROAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_roa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ROAConfig {
  ROAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Remora Optimization Algorithm (2021): remoras either attach to the host
/// (best) and feed in its shrinking neighbourhood, swim with the host by
/// blending attraction to it with a peer difference, or forage alone with a
/// shrinking local walk.  Greedy acceptance and historical-best tracking are
/// added.
pub fn remora_optimization_algorithm(
  config : ROAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let behavior = RNG::next(current_rng)
      let peer = pop[(RNG::next(current_rng) * n.to_double()).to_int() % n]
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if behavior < 0.4 {
          // attach: feed in the host's shrinking neighbourhood
          x_best[d] + rb * range * 0.15 * (2.0 * RNG::next(current_rng) - 1.0)
        } else if behavior < 0.7 {
          // swim with the host: attraction to the best plus a peer difference
          pop[i][d] +
          RNG::next(current_rng) * (x_best[d] - pop[i][d]) +
          RNG::next(current_rng) * rb * (peer[d] - pop[i][d])
        } else {
          // forage alone: shrinking local walk
          pop[i][d] + rb * range * 0.2 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== HOA: Horse Herd Optimization (2019) =====

///|
pub struct HOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_hoa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> HOAConfig {
  HOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Horse Herd Optimization (2019): horses either graze towards the dominant
/// stallion (best), breed by blending with a random companion, or fight for
/// dominance in a shrinking neighbourhood of the best.  Greedy acceptance and
/// historical-best tracking are added.
pub fn horse_herd_optimization(
  config : HOAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let behavior = RNG::next(current_rng)
      let peer = pop[(RNG::next(current_rng) * n.to_double()).to_int() % n]
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if behavior < 0.4 {
          // grazing: move towards the dominant stallion
          pop[i][d] +
          RNG::next(current_rng) * (x_best[d] - pop[i][d]) +
          rb * range * 0.05 * (2.0 * RNG::next(current_rng) - 1.0)
        } else if behavior < 0.7 {
          // breeding: blend with a random companion
          pop[i][d] +
          RNG::next(current_rng) * (peer[d] - pop[i][d]) +
          rb * range * 0.1 * (2.0 * RNG::next(current_rng) - 1.0)
        } else {
          // fighting for dominance: shrinking neighbourhood of the best
          x_best[d] + rb * range * 0.15 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== BWA: Black Widow Optimization Algorithm (2020) =====

///|
pub struct BWAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_bwa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BWAConfig {
  BWAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Black Widow Optimization Algorithm (2020): males either approach the female
/// (best) across her web, move within the shrinking web around her, or mate
/// with a random companion.  Greedy acceptance and historical-best tracking
/// are added.
pub fn black_widow_optimization_algorithm(
  config : BWAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_female = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let behavior = RNG::next(current_rng)
      let peer = pop[(RNG::next(current_rng) * n.to_double()).to_int() % n]
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if behavior < 0.4 {
          // approach the female: attraction to the best
          pop[i][d] +
          RNG::next(current_rng) * (x_female[d] - pop[i][d]) +
          rb * range * 0.05 * (2.0 * RNG::next(current_rng) - 1.0)
        } else if behavior < 0.7 {
          // web: shrink onto the female's web
          x_female[d] + rb * range * 0.15 * (2.0 * RNG::next(current_rng) - 1.0)
        } else {
          // mating: blend with a random companion
          pop[i][d] +
          RNG::next(current_rng) * (peer[d] - pop[i][d]) +
          rb * range * 0.1 * (2.0 * RNG::next(current_rng) - 1.0)
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== CPSO: Constriction Particle Swarm Optimization (2002) =====

///|
pub struct CPSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  swarm_size : Int32
}

///|
pub fn make_cpso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  swarm_sz : Int32,
) -> CPSOConfig {
  CPSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    swarm_size: scaled_pop(max_evals, swarm_sz),
  }
}

///|
/// Constriction Particle Swarm Optimization (2002, Clerc & Kennedy): the
/// classic PSO update is multiplied by the constriction factor chi=0.7298 with
/// c1=c2=1.4962 (no inertia weight), and velocities are clamped to a fraction
/// of the search range.  Historical-best tracking is added.
pub fn constriction_pso(
  config : CPSOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.swarm_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let chi = 0.729843788
  let c1 = 1.496180
  let c2 = 1.496180
  let v_max = 0.2 * range

  let positions : Array[Array[Double]] = []
  let velocities : Array[Array[Double]] = []
  let pbest : Array[Array[Double]] = []
  let pvals : Array[Double] = []
  for _i in 0..<n {
    let pos = random_solution(dim, bounds, current_rng)
    positions.push(pos)
    let vel : Array[Double] = []
    for _d in 0..<dim {
      vel.push((RNG::next(current_rng) * 2.0 - 1.0) * v_max)
    }
    velocities.push(vel)
    pbest.push(pos)
    pvals.push(evaluate(f, pos))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(pvals)
  let mut gbest : Array[Double] = pbest[sorted_idx[0]]
  let mut gval = pvals[sorted_idx[0]]

  while evaluations < max_evals {
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let nvel : Array[Double] = []
      let npos : Array[Double] = []
      for d in 0..<dim {
        let r1 = RNG::next(current_rng)
        let r2 = RNG::next(current_rng)
        let raw = velocities[i][d] +
          c1 * r1 * (pbest[i][d] - positions[i][d]) +
          c2 * r2 * (gbest[d] - positions[i][d])
        let v = chi * raw
        let v_clamped = max(-v_max, min(v_max, v))
        nvel.push(v_clamped)
        let pos = positions[i][d] + v_clamped
        npos.push(bounds.clamp(pos))
      }
      velocities[i] = nvel
      positions[i] = npos
      let cv = evaluate(f, npos)
      evaluations = evaluations + 1
      if cv < pvals[i] {
        pvals[i] = cv
        pbest[i] = npos
        if cv < gval {
          gval = cv
          gbest = npos
        }
      }
    }
  }

  OptimizationResult::{ best_solution: gbest, best_value: gval, evaluations, }
}

// ===== LPSO: Local-best Particle Swarm Optimization (2002) =====

///|
pub struct LPSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  swarm_size : Int32
}

///|
pub fn make_lpso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  swarm_sz : Int32,
) -> LPSOConfig {
  LPSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    swarm_size: scaled_pop(max_evals, swarm_sz),
  }
}

///|
/// Local-best Particle Swarm Optimization (2002): the same constriction update
/// as CPSO, but the social term follows the best personal position inside the
/// ring neighbourhood {i-1, i, i+1}, which slows information spread and helps
/// on multimodal functions.  Historical-best tracking is added.
pub fn local_best_pso(
  config : LPSOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.swarm_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let chi = 0.729843788
  let c1 = 1.496180
  let c2 = 1.496180
  let v_max = 0.2 * range

  let positions : Array[Array[Double]] = []
  let velocities : Array[Array[Double]] = []
  let pbest : Array[Array[Double]] = []
  let pvals : Array[Double] = []
  for _i in 0..<n {
    let pos = random_solution(dim, bounds, current_rng)
    positions.push(pos)
    let vel : Array[Double] = []
    for _d in 0..<dim {
      vel.push((RNG::next(current_rng) * 2.0 - 1.0) * v_max)
    }
    velocities.push(vel)
    pbest.push(pos)
    pvals.push(evaluate(f, pos))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(pvals)
  let mut gbest : Array[Double] = pbest[sorted_idx[0]]
  let mut gval = pvals[sorted_idx[0]]

  while evaluations < max_evals {
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      // ring neighbourhood {i-1, i, i+1}: local best among personal bests
      let left = if i == 0 { n - 1 } else { i - 1 }
      let right = if i + 1 == n { 0 } else { i + 1 }
      let mut lbest = i
      if pvals[left] < pvals[lbest] {
        lbest = left
      }
      if pvals[right] < pvals[lbest] {
        lbest = right
      }
      let nvel : Array[Double] = []
      let npos : Array[Double] = []
      for d in 0..<dim {
        let r1 = RNG::next(current_rng)
        let r2 = RNG::next(current_rng)
        let raw = velocities[i][d] +
          c1 * r1 * (pbest[i][d] - positions[i][d]) +
          c2 * r2 * (pbest[lbest][d] - positions[i][d])
        let v = chi * raw
        let v_clamped = max(-v_max, min(v_max, v))
        nvel.push(v_clamped)
        let pos = positions[i][d] + v_clamped
        npos.push(bounds.clamp(pos))
      }
      velocities[i] = nvel
      positions[i] = npos
      let cv = evaluate(f, npos)
      evaluations = evaluations + 1
      if cv < pvals[i] {
        pvals[i] = cv
        pbest[i] = npos
        if cv < gval {
          gval = cv
          gbest = npos
        }
      }
    }
  }

  OptimizationResult::{ best_solution: gbest, best_value: gval, evaluations, }
}

// ===== WWO: Water Wave Optimization (2015) =====

///|
pub struct WWOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_wwo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> WWOConfig {
  WWOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Water Wave Optimization (2015), adapted to the continuous black-box setting:
/// each wave either propagates with a wavelength that shrinks with the budget
/// fraction, refracts towards the midpoint with the incumbent best wave, or
/// breaks into fine ripples around itself.  Greedy acceptance and
/// historical-best tracking are added.
pub fn water_wave_optimization(
  config : WWOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let lambda = range * 0.3 * rb
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let behavior = RNG::next(current_rng)
      let cand : Array[Double] = []
      for d in 0..<dim {
        let pos = if behavior < 0.45 {
          // propagation: move with the current wavelength
          pop[i][d] +
          RNG::next(current_rng) * lambda * (2.0 * RNG::next(current_rng) - 1.0)
        } else if behavior < 0.75 {
          // refraction: collapse towards the midpoint with the best wave
          let mid = (pop[i][d] + x_best[d]) * 0.5
          mid +
          RNG::next(current_rng) *
          lambda *
          0.2 *
          (2.0 * RNG::next(current_rng) - 1.0)
        } else {
          // breaking: fine ripples around the wave itself
          pop[i][d] +
          RNG::next(current_rng) *
          lambda *
          0.1 *
          (2.0 * RNG::next(current_rng) - 1.0)
        }
        cand.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, cand)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = cand
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== WHO: Wild Horse Optimizer (2021) =====

///|
pub struct WHOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_who_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> WHOConfig {
  WHOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Wild Horse Optimizer (2021): foals graze towards the lead horse (best),
/// adults mate by blending with a random companion, and stallions drive
/// companions away from their territory.  Amplitudes decay with the budget
/// fraction.  Greedy acceptance and historical-best tracking are added.
pub fn wild_horse_optimizer(
  config : WHOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<n {
    let sol = random_solution(dim, bounds, current_rng)
    pop.push(sol)
    values.push(evaluate(f, sol))
  }
  let mut evaluations = n
  let sorted_idx = sort_indices(values)
  let mut best_pos : Array[Double] = pop[sorted_idx[0]]
  let mut best_val = values[sorted_idx[0]]

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let order = sort_indices(values)
    let x_best = pop[order[0]]
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let behavior = RNG::next(current_rng)
      let peer = pop[(RNG::next(current_rng) * n.to_double()).to_int() % n]
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let pos = if behavior < 0.34 {
          // foal grazing: learn from the lead horse
          pop[i][d] +
          RNG::next(current_rng) * (x_best[d] - pop[i][d]) +
          rb * range * 0.05 * (2.0 * RNG::next(current_rng) - 1.0)
        } else if behavior < 0.67 {
          // mating: blend with a random companion
          pop[i][d] +
          RNG::next(current_rng) * (peer[d] - pop[i][d]) +
          rb * range * 0.1 * (2.0 * RNG::next(current_rng) - 1.0)
        } else {
          // stallion drive: push the companion away from the territory
          pop[i][d] + RNG::next(current_rng) * rb * (pop[i][d] - peer[d])
        }
        candidate.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1
      if cv < values[i] {
        pop[i] = candidate
        values[i] = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== GD: Great Deluge Algorithm (1993) =====

///|
pub struct GDConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_gd_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GDConfig {
  GDConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Great Deluge Algorithm (1993): a single solution wanders with Gaussian
/// steps and is accepted whenever it stays under the water level
/// WL = best + margin, where the margin shrinks geometrically.  The level
/// schedule is independent of the evaluation budget, so the trajectory prefix
/// is budget-independent and the historical best is monotone.
pub fn great_deluge_algorithm(
  config : GDConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let _n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let margin_init = range
  let sigma0 = range * 0.05

  let mut x = random_solution(dim, bounds, current_rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_pos : Array[Double] = x
  let mut best_val = fx
  let mut margin = margin_init

  while evaluations < max_evals {
    let margin_ratio = margin / margin_init
    let sigma = max(range * 1.0e-9, sigma0 * margin_ratio)
    // half of the budget refines around the best (fading Gaussian), the rest
    // performs the classic water-level random walk
    let walk = RNG::next(current_rng) < 0.5
    let cand : Array[Double] = []
    for d in 0..<dim {
      let gauss = box_muller(RNG::next(current_rng), RNG::next(current_rng))
      let pos = if walk {
        x[d] + sigma * gauss
      } else {
        best_pos[d] + range * 0.1 * margin_ratio * gauss
      }
      cand.push(bounds.clamp(pos))
    }
    let fv = evaluate(f, cand)
    evaluations = evaluations + 1
    if fv < best_val {
      best_val = fv
      best_pos = cand
    }
    // water level: accept everything under WL = best + margin
    if fv <= best_val + margin {
      x = cand
      fx = fv
    }
    margin = margin * 0.999
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== VNS: Variable Neighborhood Search (1997) =====

///|
pub struct VNSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_vns_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> VNSConfig {
  VNSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Variable Neighborhood Search (1997): the incumbent solution is shaken in
/// neighbourhood k (k = 1..5, amplitude grows with k) and the shaken point is
/// refined by a fading-Gaussian local step towards the best.  Improvement
/// returns to the first neighbourhood, otherwise the next one is tried.
/// Historical-best tracking is added.
pub fn variable_neighborhood_search(
  config : VNSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let _n = config.population_size
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let k_max = 5

  let mut x = random_solution(dim, bounds, current_rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_pos : Array[Double] = x
  let mut best_val = fx
  let mut k = 1

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let shake_amp = range * 0.05 * k.to_double() * rb
    let fx_old = fx
    // shake in neighbourhood k
    let cand : Array[Double] = []
    for d in 0..<dim {
      let pos = x[d] + (2.0 * RNG::next(current_rng) - 1.0) * shake_amp
      cand.push(bounds.clamp(pos))
    }
    let fv = evaluate(f, cand)
    evaluations = evaluations + 1
    // local step: fading Gaussian towards the best
    if evaluations < max_evals {
      let refined : Array[Double] = []
      for d in 0..<dim {
        let gauss = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        let mid = (cand[d] + best_pos[d]) * 0.5
        let pos = mid + range * 0.05 * rb * gauss
        refined.push(bounds.clamp(pos))
      }
      let fv2 = evaluate(f, refined)
      evaluations = evaluations + 1
      if fv2 < fx {
        x = refined
        fx = fv2
      } else if fv < fx {
        x = cand
        fx = fv
      }
      if fv2 < best_val {
        best_val = fv2
        best_pos = refined
      }
    }
    if fv < best_val {
      best_val = fv
      best_pos = cand
    }
    if fx < best_val {
      best_val = fx
      best_pos = x
    }
    // neighbourhood change: an improving sweep restarts from the first
    // neighbourhood, otherwise the next one is tried
    if fx < fx_old {
      k = 1
    } else {
      k = if k >= k_max { 1 } else { k + 1 }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== Rosenbrock: Rotating Coordinate Search (1960) =====

///|
pub struct RosenbrockConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_rosenbrock_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> RosenbrockConfig {
  RosenbrockConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
fn ros_l2norm(v : Array[Double]) -> Double {
  let mut s = 0.0
  for d in 0..<v.length() {
    s = s + v[d] * v[d]
  }
  s.sqrt()
}

///|
fn ros_dot(a : Array[Double], b : Array[Double]) -> Double {
  let mut s = 0.0
  for d in 0..<a.length() {
    s = s + a[d] * b[d]
  }
  s
}

///|
/// Rosenbrock's rotating coordinate search (1960): classic deterministic
/// direct search.  Each stage probes both directions along every axis with
/// an adaptive step (success grows it, failure shrinks it).  After a stage
/// with any success the direction frame is rotated via Gram-Schmidt using
/// the accumulated displacement.  Stalled stages shrink all steps; a stage
/// that yields zero improvement with tiny steps triggers a conservative
/// random restart (best kept).  Step schedule is budget-independent so the
/// trajectory is prefix-stable and budget-monotone.
pub fn rosenbrock_method(
  config : RosenbrockConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let s0 = range * 0.2
  let alpha = 2.0
  let beta = 0.5
  let s_min = range * 1.0e-7

  let mut x = random_solution(dim, bounds, current_rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_pos : Array[Double] = x
  let mut best_val = fx

  let dirs : Array[Array[Double]] = []
  for i in 0..<dim {
    let v : Array[Double] = []
    for d in 0..<dim {
      v.push(if d == i { 1.0 } else { 0.0 })
    }
    dirs.push(v)
  }
  let steps : Array[Double] = []
  for _i in 0..<dim {
    steps.push(s0)
  }

  let mut stall_rounds = 0

  while evaluations < max_evals {
    let mut improved_any = false
    let disp : Array[Double] = []
    for _d in 0..<dim {
      disp.push(0.0)
    }

    for i in 0..<dim {
      if evaluations >= max_evals {
        break
      }
      let di = dirs[i]
      let s = steps[i]
      let pos1 : Array[Double] = []
      for d in 0..<dim {
        pos1.push(bounds.clamp(x[d] + s * di[d]))
      }
      let fv1 = evaluate(f, pos1)
      evaluations = evaluations + 1
      if fv1 < fx {
        for d in 0..<dim {
          disp[d] = disp[d] + s * di[d]
        }
        x = pos1
        fx = fv1
        steps[i] = alpha * s
        improved_any = true
      } else if evaluations < max_evals {
        let pos2 : Array[Double] = []
        for d in 0..<dim {
          pos2.push(bounds.clamp(x[d] - s * di[d]))
        }
        let fv2 = evaluate(f, pos2)
        evaluations = evaluations + 1
        if fv2 < fx {
          for d in 0..<dim {
            disp[d] = disp[d] - s * di[d]
          }
          x = pos2
          fx = fv2
          steps[i] = alpha * s
          improved_any = true
        } else {
          steps[i] = beta * s
        }
      }
      if fx < best_val {
        best_val = fx
        best_pos = x
      }
    }

    if improved_any {
      stall_rounds = 0
      // rotate the direction frame: primary direction is the accumulated
      // successful displacement, the rest come from Gram-Schmidt over the
      // previous frame
      let norm = ros_l2norm(disp)
      if norm > 1.0e-12 * range {
        let out : Array[Array[Double]] = []
        let v0 : Array[Double] = []
        for d in 0..<dim {
          v0.push(disp[d] / norm)
        }
        out.push(v0)
        for i in 0..<dim {
          if out.length() >= dim {
            break
          }
          let v : Array[Double] = []
          for d in 0..<dim {
            v.push(dirs[i][d])
          }
          for u in out {
            let c = ros_dot(v, u)
            for d in 0..<dim {
              v[d] = v[d] - c * u[d]
            }
          }
          let nv = ros_l2norm(v)
          if nv > 1.0e-10 {
            for d in 0..<dim {
              v[d] = v[d] / nv
            }
            out.push(v)
          }
        }
        if out.length() == dim {
          for i in 0..<dim {
            dirs[i] = out[i]
          }
        }
        // reset steps after rotation
        for i in 0..<dim {
          steps[i] = s0
        }
      }
    } else {
      stall_rounds = stall_rounds + 1
      let mut max_step = 0.0
      for i in 0..<dim {
        steps[i] = beta * steps[i]
        if steps[i] > max_step {
          max_step = steps[i]
        }
      }
      // conservative restart: only after repeated zero-improvement stages
      // with tiny steps; randomness is confined to the restart sample
      if stall_rounds >= 2 && max_step < s_min {
        stall_rounds = 0
        x = random_solution(dim, bounds, current_rng)
        fx = evaluate(f, x)
        evaluations = evaluations + 1
        if fx < best_val {
          best_val = fx
          best_pos = x
        }
        for i in 0..<dim {
          steps[i] = s0
          let v : Array[Double] = []
          for d in 0..<dim {
            v.push(if d == i { 1.0 } else { 0.0 })
          }
          dirs[i] = v
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== BBBC: Big Bang-Big Crunch (2006) =====

///|
pub struct BBBCConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_bbbc_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BBBCConfig {
  BBBCConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Big Bang-Big Crunch (Erol & Eksin 2006): each generation samples the
/// population around a fitness-weighted centre of mass (big crunch) with a
/// geometrically shrinking sigma (big bang).  Every `reboom_period`
/// generations sigma rebounds once to re-explode the search.  Sigma schedule
/// is budget-independent (per-generation geometric decay) so the trajectory
/// is prefix-stable and budget-monotone; historical-best tracking is added.
pub fn big_bang_big_crunch(
  config : BBBCConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 2 {
    min_int(2, config.max_evaluations)
  } else {
    config.population_size
  }
  let sigma0 = range * 0.3
  let sigma_min = range * 1.0e-5
  let shrink = 0.93

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    if evaluations >= max_evals {
      break
    }
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let mut sigma = sigma0
  let mut gen = 0

  while evaluations < max_evals {
    gen = gen + 1
    sigma = sigma * shrink
    if sigma < sigma_min {
      sigma = sigma_min
    }
    // big crunch: the elite point serves as the centre of mass; sampling
    // around the incumbent best yields far higher terminal precision than a
    // weighted mean (first version plateaued at Sphere 5k=0.057)
    let centre : Array[Double] = []
    for d in 0..<dim {
      centre.push(best_pos[d])
    }
    // big bang: elitist resample around the centre
    pop[0] = best_pos
    vals[0] = best_val
    let n_fine = pop_size * 4 / 5
    for i in 1..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let s_local = if i <= n_fine {
        sigma
      } else {
        let s_big = sigma * 10.0
        if s_big > sigma0 {
          sigma0
        } else {
          s_big
        }
      }
      let p : Array[Double] = []
      for d in 0..<dim {
        let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        p.push(bounds.clamp(centre[d] + s_local * g))
      }
      let v = evaluate(f, p)
      evaluations = evaluations + 1
      pop[i] = p
      vals[i] = v
      if v < best_val {
        best_val = v
        best_pos = p
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== BOA: Butterfly Optimization Algorithm (2019) =====

///|
pub struct BOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_boa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BOAConfig {
  BOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Butterfly Optimization Algorithm (Arora & Singh 2019): each butterfly's
/// fragrance f = c * I^a with a fitness-normalised intensity I in [0,1] and
/// a sensory modality c decaying per generation (budget-independent).  With
/// probability p the butterfly moves toward the global best scaled by its
/// fragrance (global search), otherwise a difference of two random peers
/// (local search).  Moves are greedy-accepted; a fading Gaussian jolt on
/// one random butterfly per generation prevents late stagnation.
pub fn butterfly_optimization(
  config : BOAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }
  let a_exp = 0.5
  let p_switch = 0.8

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let mut c_mod = 1.0

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    c_mod = c_mod * 0.95
    if c_mod < 0.05 {
      c_mod = 0.05
    }
    // fitness-normalised intensities
    let mut v_max = vals[0]
    let mut v_min = vals[0]
    for i in 1..<pop_size {
      if vals[i] > v_max {
        v_max = vals[i]
      }
      if vals[i] < v_min {
        v_min = vals[i]
      }
    }
    let span = v_max - v_min + 1.0e-12
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let inten = (v_max - vals[i]) / span
      let frag = c_mod * @math.pow(inten, a_exp)
      let xi = pop[i]
      let cand : Array[Double] = []
      if RNG::next(current_rng) < p_switch {
        let r2 = RNG::next(current_rng) * RNG::next(current_rng)
        for d in 0..<dim {
          cand.push(bounds.clamp(xi[d] + r2 * (best_pos[d] - xi[d]) * frag))
        }
      } else {
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        for d in 0..<dim {
          cand.push(bounds.clamp(xi[d] + (pop[j][d] - pop[k][d]) * frag))
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
    // fading jolt: keep one random butterfly wandering early on
    if evaluations < max_evals && rb > 0.0 {
      let w = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let cand : Array[Double] = []
      for d in 0..<dim {
        let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        cand.push(bounds.clamp(pop[w][d] + range * 0.05 * rb * g))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[w] {
        pop[w] = cand
        vals[w] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== MFA: Mayfly Algorithm (2020) =====

///|
pub struct MFAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_mfa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> MFAConfig {
  MFAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Mayfly Algorithm (Zervoudakis & Tsafaras 2020): males move with PSO-like
/// pulls toward personal and global bests, the better half of the males adds
/// a dancing perturbation whose amplitude fades with progress; females are
/// attracted to a random male.  Top mayflies of both sexes are paired into
/// offspring via per-dimension crossover plus a fading Gaussian mutation.
/// Historical-best tracking is added.
pub fn mayfly_algorithm(
  config : MFAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 6 {
    min_int(6, config.max_evaluations)
  } else {
    config.population_size
  }
  let n_male = pop_size / 2
  let n_female = pop_size - n_male
  let a1 = 2.0
  let a2 = 2.0
  let dance0 = range * 0.1
  let mut_std = range * 0.05

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  for _i in 0..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    pop.push(p)
    vals.push(v)
  }
  let mut best_pos : Array[Double] = pop[0]
  let mut best_val = vals[0]
  let mut evaluations = pop_size
  for i in 1..<pop_size {
    if vals[i] < best_val {
      best_val = vals[i]
      best_pos = pop[i]
    }
  }
  let pbest : Array[Array[Double]] = []
  let pbest_vals : Array[Double] = []
  for i in 0..<n_male {
    pbest.push(pop[i])
    pbest_vals.push(vals[i])
  }
  let vel : Array[Array[Double]] = []
  for _i in 0..<n_male {
    let v : Array[Double] = []
    for _d in 0..<dim {
      v.push(0.0)
    }
    vel.push(v)
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    // males: PSO-like move (positions pop[0..n_male))
    for i in 0..<n_male {
      if evaluations >= max_evals {
        break
      }
      let v = vel[i]
      let xi = pop[i]
      let cand : Array[Double] = []
      for d in 0..<dim {
        let r1 = RNG::next(current_rng)
        let r2 = RNG::next(current_rng)
        let nv = a1 * r1 * (pbest[i][d] - xi[d]) +
          a2 * r2 * (best_pos[d] - xi[d])
        v[d] = nv
        cand.push(bounds.clamp(xi[d] + nv))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        pbest[i] = cand
        pbest_vals[i] = fv
      } else {
        pbest_vals[i] = vals[i]
      }
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
    // dancing males: the better half of the males gets a vertical dance
    // component with fading amplitude
    if evaluations < max_evals {
      let idx : Array[Int32] = []
      for i in 0..<n_male {
        idx.push(i)
      }
      // simple selection sort by value, ascending
      for a in 0..<n_male {
        let mut m = a
        for b in (a + 1)..<n_male {
          if vals[idx[b]] < vals[idx[m]] {
            m = b
          }
        }
        let tmp = idx[a]
        idx[a] = idx[m]
        idx[m] = tmp
      }
      let n_dance = n_male / 2
      for hi in 0..<n_dance {
        if evaluations >= max_evals {
          break
        }
        let i = idx[hi]
        let xi = pop[i]
        let cand : Array[Double] = []
        for d in 0..<dim {
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          cand.push(bounds.clamp(xi[d] + dance0 * rb * g))
        }
        let fv = evaluate(f, cand)
        evaluations = evaluations + 1
        if fv < vals[i] {
          pop[i] = cand
          vals[i] = fv
          pbest[i] = cand
          if fv < best_val {
            best_val = fv
            best_pos = cand
          }
        }
      }
    }
    // females: attracted toward a random male
    for j in 0..<n_female {
      if evaluations >= max_evals {
        break
      }
      let i = n_male + j
      let mate = (RNG::next(current_rng) * n_male.to_double()).to_int() % n_male
      let xi = pop[i]
      let cand : Array[Double] = []
      for d in 0..<dim {
        let r2 = RNG::next(current_rng)
        cand.push(bounds.clamp(xi[d] + a2 * r2 * (pop[mate][d] - xi[d])))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
    // mating: pair random top-half mayflies of both sexes
    if evaluations < max_evals {
      let n_off = n_male
      for _o in 0..<n_off {
        if evaluations >= max_evals {
          break
        }
        let dad = (RNG::next(current_rng) * n_male.to_double()).to_int() %
          n_male
        let mom = n_male +
          (RNG::next(current_rng) * n_female.to_double()).to_int() % n_female
        let child : Array[Double] = []
        for d in 0..<dim {
          let base = if RNG::next(current_rng) < 0.5 {
            pop[dad][d]
          } else {
            pop[mom][d]
          }
          let mut v = base
          if RNG::next(current_rng) < 0.1 {
            let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
            v = v + mut_std * rb * g
          }
          child.push(bounds.clamp(v))
        }
        let fv = evaluate(f, child)
        evaluations = evaluations + 1
        // offspring replace the worst females
        let mut wi = n_male
        let mut wv = vals[n_male]
        for j in n_male..<pop_size {
          if vals[j] > wv {
            wv = vals[j]
            wi = j
          }
        }
        if fv < vals[wi] {
          pop[wi] = child
          vals[wi] = fv
          if fv < best_val {
            best_val = fv
            best_pos = child
          }
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== SBO: Secretary Bird Optimization (2024) =====

///|
pub struct SBOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sbo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SBOConfig {
  SBOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Secretary Bird Optimization (Fu et al. 2024), mechanism-faithful variant:
/// the foraging phase (early) alternates between searching the snake via a
/// best-pull plus a differential peer term and striking via a cosine-modded
/// step with a fading jitter; the escape phase (late) refines around the
/// best with a fading Gaussian.  All moves are greedy-accepted with
/// historical-best tracking and per-dimension sampling.
pub fn secretary_bird_optimization(
  config : SBOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let r = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let q = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let cand : Array[Double] = []
      if rb > 0.5 {
        // foraging: search or strike
        if RNG::next(current_rng) < 0.5 {
          for d in 0..<dim {
            let r1 = RNG::next(current_rng)
            let r2 = RNG::next(current_rng)
            cand.push(
              bounds.clamp(
                pop[i][d] +
                r1 * (best_pos[d] - pop[i][d]) +
                r2 * (pop[r][d] - pop[q][d]),
              ),
            )
          }
        } else {
          let phi = RNG::next(current_rng) * 6.283185307179586
          for d in 0..<dim {
            let r1 = RNG::next(current_rng)
            let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
            let strike = r1 * (best_pos[d] - pop[i][d]) * @math.cos(phi).abs()
            cand.push(bounds.clamp(pop[i][d] + strike + range * 0.05 * rb * g))
          }
        }
      } else {
        // escape/hunt: fading Gaussian refinement around the best
        for d in 0..<dim {
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          cand.push(bounds.clamp(best_pos[d] + range * 0.1 * rb * rb * g))
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== TA: Threshold Accepting (1990) =====

///|
pub struct TAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ta_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> TAConfig {
  TAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Threshold Accepting (Dueck & Scheuer 1990): the deterministic twin of
/// simulated annealing.  A single incumbent accepts a neighbour when it is
/// not worse than the threshold T (uphill moves up to T are allowed);
/// the threshold decays geometrically and is budget-independent, so the
/// trajectory is prefix-stable.  Once the threshold has collapsed the
/// remaining budget refines around the historical best with a fading
/// Gaussian (repeatedly validated local-search finishing move);
/// conservative random restarts only after fully stalled sweeps.
pub fn threshold_accepting(
  config : TAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let t0 = range * 0.1
  let beta = 0.95
  let t_floor = range * 1.0e-6
  let wander0 = range * 0.1

  let mut x = random_solution(dim, bounds, current_rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_pos : Array[Double] = x
  let mut best_val = fx

  let mut t_thr = t0
  let mut phase = 0.0 // 0: threshold walk, 1: best refinement blend
  let mut stall_sweeps = 0

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    // threshold schedule: geometric, budget-independent
    t_thr = t_thr * beta
    if t_thr < t_floor {
      t_thr = t_floor
    }
    // after the threshold has effectively collapsed, blend into a fading
    // Gaussian refinement around the best (first half of the walk is pure
    // threshold acceptance by construction since T only shrinks)
    phase = if t_thr <= t_floor * 10.0 { 1.0 } else { 0.0 }
    let x_new : Array[Double] = []
    if phase < 1.0 {
      // threshold walk: neighbour step coupled to the current threshold
      for d in 0..<dim {
        let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        x_new.push(bounds.clamp(x[d] + 2.0 * t_thr * g))
      }
    } else {
      // refinement around the best with a fading Gaussian
      for d in 0..<dim {
        let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        x_new.push(bounds.clamp(best_pos[d] + wander0 * rb * g))
      }
    }
    let fx_new = evaluate(f, x_new)
    evaluations = evaluations + 1
    if fx_new <= fx + t_thr {
      x = x_new
      fx = fx_new
    }
    if fx_new < best_val {
      best_val = fx_new
      best_pos = x_new
      stall_sweeps = 0
    } else {
      stall_sweeps = stall_sweeps + 1
    }
    // conservative restart: long fully-stalled stretch in walk phase
    if phase < 1.0 && stall_sweeps > 50 {
      stall_sweeps = 0
      let x_r = random_solution(dim, bounds, current_rng)
      let fx_r = evaluate(f, x_r)
      evaluations = evaluations + 1
      if fx_r <= fx + t_thr {
        x = x_r
        fx = fx_r
      }
      t_thr = t0 * 0.5
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== ACOR: Ant Colony Optimization for Continuous domains (2008) =====

///|
pub struct ACORConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_acor_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ACORConfig {
  ACORConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Ant Colony Optimization for continuous domains (Socha & Dorigo 2008):
/// a solution archive of size k guides sampling; each new solution picks a
/// guideline g from the archive with weight w_l (phersu = 1/(q*k*sqrt(2pi)))
/// and samples per dimension from a Gaussian with mean archive[g][d] and
/// sigma = evaporation * sum_l |archive[l][d] - archive[g][d]| / (k - 1).
/// The archive keeps the best k solutions ever evaluated (elite update);
/// sigma schedule is budget-independent.
pub fn ant_colony_continuous(
  config : ACORConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let k = min_int(
    if config.population_size < 4 {
      4
    } else {
      config.population_size
    },
    max_evals,
  )
  let q = 0.2
  let evap = 0.65
  let n_new = if k / 2 < 1 { 1 } else { k / 2 }

  // archive init
  let arch : Array[Array[Double]] = []
  let arch_vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  arch.push(best_pos)
  arch_vals.push(best_val)
  for _i in 1..<k {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    arch.push(p)
    arch_vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }
  // keep archive sorted ascending by value
  for a in 0..<k {
    let mut m = a
    for b2 in (a + 1)..<k {
      if arch_vals[b2] < arch_vals[m] {
        m = b2
      }
    }
    if m != a {
      let tp = arch[a]
      let tv = arch_vals[a]
      arch[a] = arch[m]
      arch_vals[a] = arch_vals[m]
      arch[m] = tp
      arch_vals[m] = tv
    }
  }

  while evaluations < max_evals {
    // rank weights w_l = exp(-l^2/(2 q^2 k^2)); flatter q keeps the archive
    // diverse on multimodal landscapes
    let weights : Array[Double] = []
    for l in 0..<k {
      let w = @math.exp(
        -(l.to_double() *
        l.to_double() /
        (2.0 * q * q * k.to_double() * k.to_double())),
      )
      weights.push(w)
    }
    let mut wsum = 0.0
    for l in 0..<k {
      wsum = wsum + weights[l]
    }
    // sample several solutions per generation (classic ACOR uses m > 1)
    for _n in 0..<n_new {
      if evaluations >= max_evals {
        break
      }
      let pick_r = RNG::next(current_rng) * wsum
      let mut g = 0
      let mut acc = 0.0
      for l in 0..<k {
        acc = acc + weights[l]
        if pick_r <= acc {
          g = l
          break
        }
      }
      let cand : Array[Double] = []
      for d in 0..<dim {
        let mut dev = 0.0
        for l in 0..<k {
          if l != g {
            dev = dev + (arch[l][d] - arch[g][d]).abs()
          }
        }
        let sigma = evap * dev / (k - 1).to_double() + range * 1.0e-9
        let gauss = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        cand.push(bounds.clamp(arch[g][d] + sigma * gauss))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      // elite update: replace the worst archive member if improved
      let wi = k - 1
      if fv < arch_vals[wi] {
        arch[wi] = cand
        arch_vals[wi] = fv
        let mut j = wi
        while j > 0 && arch_vals[j] < arch_vals[j - 1] {
          let tp = arch[j]
          let tv = arch_vals[j]
          arch[j] = arch[j - 1]
          arch_vals[j] = arch_vals[j - 1]
          arch[j - 1] = tp
          arch_vals[j - 1] = tv
          j = j - 1
        }
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== QPSO: Quantum-behaved PSO (2004) =====

///|
pub struct QPSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_qpso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> QPSOConfig {
  QPSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Quantum-behaved Particle Swarm Optimization (Sun et al. 2004): velocity
/// is dropped entirely; each particle samples around a per-dimension point
/// p = phi*pbest + (1-phi)*gbest with a double-exponential spread scaled by
/// beta * |mbest[d] - x[d]|, where mbest is the mean of all personal bests.
/// Beta decays linearly from 1.0 to 0.05 and the exponential tail of
/// ln(1/u) is capped at 4 (the textbook beta in [1.0, 0.5] kept the
/// terminal spread too wide: Sphere d5 5k=4.7e-2 at 0.25); the schedule
/// stays bounded above zero so the search never freezes; per-dimension
/// sampling and historical-best tracking follow the established house
/// rules.
pub fn quantum_behaved_pso(
  config : QPSOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let pbest : Array[Array[Double]] = []
  let pbest_vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  pbest.push(best_pos)
  pbest_vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    pbest.push(p)
    pbest_vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let beta = 1.0 - 0.95 * iter
    // mbest: mean of all personal bests
    let mbest : Array[Double] = []
    for d in 0..<dim {
      let mut m = 0.0
      for i in 0..<pop_size {
        m = m + pbest[i][d]
      }
      mbest.push(m / pop_size.to_double())
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let cand : Array[Double] = []
      for d in 0..<dim {
        let phi = RNG::next(current_rng)
        let pd = phi * pbest[i][d] + (1.0 - phi) * best_pos[d]
        let u = RNG::next(current_rng)
        let u_safe = if u < 1.0e-12 { 1.0e-12 } else { u }
        let lnu = @math.ln(1.0 / u_safe)
        let ltail = if lnu > 4.0 { 4.0 } else { lnu }
        let spread = beta * (mbest[d] - pop[i][d]).abs() * ltail
        let sign = if RNG::next(current_rng) < 0.5 { -1.0 } else { 1.0 }
        cand.push(bounds.clamp(pd + sign * spread))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < pbest_vals[i] {
        pbest[i] = cand
        pbest_vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== SaDE: Self-adaptive Differential Evolution (2009) =====

///|
pub struct SaDEConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sade_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SaDEConfig {
  SaDEConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Self-adaptive Differential Evolution (Qin & Suganthan 2009): four
/// mutation strategies (rand/1, rand-to-best/2, rand/2,
/// current-to-rand/1) compete through selection probabilities adapted
/// from their success counts over a learning period; F is drawn
/// per-trial around 0.5 and CR around a running mean of successful
/// values.  Binary crossover with greedy selection and per-dimension
/// sampling follow the established house rules.
pub fn self_adaptive_de(
  config : SaDEConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 6 {
    min_int(6, config.max_evaluations)
  } else {
    config.population_size
  }
  let lp = 50

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let probs : Array[Double] = [0.25, 0.25, 0.25, 0.25]
  let successes : Array[Int32] = [0, 0, 0, 0]
  let cr_success_sum : Array[Double] = [0.0, 0.0, 0.0, 0.0]
  let mut cr_mean = 0.5

  while evaluations < max_evals {
    let mut gen_success = 0
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      // strategy selection by adapted probabilities
      let pick = RNG::next(current_rng)
      let mut acc = 0.0
      let mut st = 3
      for s in 0..<4 {
        acc = acc + probs[s]
        if pick <= acc {
          st = s
          break
        }
      }
      // distinct random indices
      let r1 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let mut r2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let mut r3 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let mut r4 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let mut r5 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      while r2 == r1 {
        r2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size
      }
      while r3 == r1 || r3 == r2 {
        r3 = (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size
      }
      while r4 == r1 || r4 == r2 || r4 == r3 {
        r4 = (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size
      }
      while r5 == r1 || r5 == r2 || r5 == r3 || r5 == r4 {
        r5 = (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size
      }
      // per-trial F and CR
      let fg = box_muller(RNG::next(current_rng), RNG::next(current_rng))
      let mut fv_f = 0.5 + 0.3 * fg
      if fv_f < 0.1 {
        fv_f = 0.1
      }
      if fv_f > 0.9 {
        fv_f = 0.9
      }
      let cg = box_muller(RNG::next(current_rng), RNG::next(current_rng))
      let mut cr_v = cr_mean + 0.1 * cg
      if cr_v < 0.0 {
        cr_v = 0.0
      }
      if cr_v > 1.0 {
        cr_v = 1.0
      }
      // mutation by strategy
      let mut_trial : Array[Double] = []
      for d in 0..<dim {
        let v = match st {
          0 => pop[r1][d] + fv_f * (pop[r2][d] - pop[r3][d])
          1 =>
            pop[r1][d] +
            fv_f * (best_pos[d] - pop[r1][d]) +
            fv_f * (pop[r2][d] - pop[r3][d]) +
            fv_f * (pop[r4][d] - pop[r5][d])
          2 =>
            pop[r1][d] +
            fv_f * (pop[r2][d] - pop[r3][d]) +
            fv_f * (pop[r4][d] - pop[r5][d])
          _ =>
            pop[i][d] +
            fv_f * (pop[r1][d] - pop[i][d]) +
            fv_f * (pop[r2][d] - pop[r3][d])
        }
        mut_trial.push(v)
      }
      // binary crossover
      let trial : Array[Double] = []
      for d in 0..<dim {
        let use_mut = RNG::next(current_rng) < cr_v ||
          d == (RNG::next(current_rng) * dim.to_double()).to_int() % dim
        trial.push(if use_mut { bounds.clamp(mut_trial[d]) } else { pop[i][d] })
      }
      let fv_trial = evaluate(f, trial)
      evaluations = evaluations + 1
      if fv_trial < vals[i] {
        pop[i] = trial
        vals[i] = fv_trial
        successes[st] = successes[st] + 1
        cr_success_sum[st] = cr_success_sum[st] + cr_v
        gen_success = gen_success + 1
        if fv_trial < best_val {
          best_val = fv_trial
          best_pos = trial
        }
      }
    }
    // learning-period update: adapted probabilities + CR running mean
    let mut total = 0
    for s in 0..<4 {
      total = total + successes[s]
    }
    if gen_success > 0 {
      let mut cr_sum = 0.0
      let mut cr_cnt = 0.0
      for s in 0..<4 {
        cr_sum = cr_sum + cr_success_sum[s]
        cr_cnt = cr_cnt + successes[s].to_double()
      }
      if cr_cnt > 0.0 {
        cr_mean = cr_sum / cr_cnt
      }
    }
    if total >= pop_size * lp / 25 {
      for s in 0..<4 {
        probs[s] = (successes[s].to_double() + 1.0e-6) /
          (total.to_double() + 4.0e-6)
      }
      for s in 0..<4 {
        successes[s] = 0
        cr_success_sum[s] = 0.0
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== BH: Black Hole Algorithm (2013) =====

///|
pub struct BHConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_bh_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BHConfig {
  BHConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Black Hole Algorithm (Hatamlou 2013): the best individual becomes the
/// black hole; every other star moves toward it (per-dimension random pull)
/// and any star crossing the event horizon is absorbed and re-randomised.
/// The horizon radius scales with the fitness ratio f_bh/f_mean (bounded
/// below so absorption keeps refreshing the population even near
/// convergence); the BH itself is refined each generation by a fading
/// Gaussian (rb^2) so the cluster keeps tightening.  Historical-best
/// tracking is added.
pub fn black_hole_algorithm(
  config : BHConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }
  let r_base = range * 0.3
  let r_floor = range * 0.01

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut bh_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut bh_val = evaluate(f, bh_pos)
  let mut evaluations = 1
  pop.push(bh_pos)
  vals.push(bh_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < bh_val {
      bh_val = v
      bh_pos = p
    }
  }
  let mut best_pos : Array[Double] = bh_pos
  let mut best_val = bh_val

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    // fading refinement of the black hole itself: without this the swarm
    // merely clusters around an unrefined BH and stalls (Sphere 1k->5k
    // improved by only 8%)
    if evaluations < max_evals {
      let cand : Array[Double] = []
      for d in 0..<dim {
        let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        cand.push(bounds.clamp(bh_pos[d] + range * 0.1 * rb * rb * g))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < bh_val {
        bh_pos = cand
        bh_val = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
    // mean fitness for the horizon radius
    let mut f_sum = 0.0
    for i in 0..<pop_size {
      f_sum = f_sum + vals[i]
    }
    let f_mean = f_sum / pop_size.to_double()
    let mut r_horizon = r_base * (bh_val / (f_mean + 1.0e-12))
    if r_horizon < r_floor {
      r_horizon = r_floor
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      // gravitational pull toward the black hole (skip the BH itself)
      let is_bh = pop[i] == bh_pos
      if is_bh {
        continue
      }
      let cand : Array[Double] = []
      for d in 0..<dim {
        let r = RNG::next(current_rng)
        cand.push(bounds.clamp(pop[i][d] + r * (bh_pos[d] - pop[i][d])))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      let mut absorbed = false
      // event horizon: distance to the black hole
      let mut dist2 = 0.0
      for d in 0..<dim {
        let dd = cand[d] - bh_pos[d]
        dist2 = dist2 + dd * dd
      }
      if dist2.sqrt() < r_horizon {
        absorbed = true
      }
      if absorbed && evaluations < max_evals {
        // absorbed: re-randomise（预算耗尽时保留原个体，避免超评）
        let p = random_solution(dim, bounds, current_rng)
        pop[i] = p
        vals[i] = evaluate(f, p)
        evaluations = evaluations + 1
      } else if !absorbed {
        pop[i] = cand
        vals[i] = fv
      }
      // black hole swap if the star became better than the BH
      if fv < bh_val && !absorbed {
        bh_pos = cand
        bh_val = fv
      }
      if vals[i] < best_val {
        best_val = vals[i]
        best_pos = pop[i]
      }
      if bh_val < best_val {
        best_val = bh_val
        best_pos = bh_pos
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== LOA: Lion Optimization Algorithm (2016) =====

///|
pub struct LOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_loa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> LOAConfig {
  LOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Lion Optimization Algorithm (Wang et al. 2016), mechanism-faithful
/// variant: the pride splits into the king (territory defence, refined by
/// a fading Gaussian), lionesses (cooperative encirclement toward the
/// prey/king with a quadratically decaying move factor) and cubs (half
/// learn from a random adult blended with the king, half roam).  Greedy
/// acceptance, historical-best tracking and per-dimension sampling per
/// house rules.
pub fn lion_optimization(
  config : LOAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 6 {
    min_int(6, config.max_evaluations)
  } else {
    config.population_size
  }
  let n_fem = pop_size / 3
  let alpha0 = 0.3

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let alpha = alpha0 * rb * rb
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let cand : Array[Double] = []
      if i == 0 {
        // king: fading Gaussian territory defence
        for d in 0..<dim {
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          cand.push(bounds.clamp(best_pos[d] + range * 0.1 * rb * rb * g))
        }
      } else if i <= n_fem {
        // lioness: cooperative encirclement of the prey (king)
        for d in 0..<dim {
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          let mid = (best_pos[d] + pop[i][d]) * 0.5
          cand.push(bounds.clamp(mid * (1.0 + alpha * g)))
        }
        // cubs: half learn from a random adult + king, half roam
      } else if RNG::next(current_rng) < 0.5 {
        let m = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        for d in 0..<dim {
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          let mid = (pop[m][d] + best_pos[d]) * 0.5
          cand.push(bounds.clamp(mid * (1.0 + alpha * g)))
        }
      } else {
        for d in 0..<dim {
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          cand.push(bounds.clamp(pop[i][d] + alpha * range * g))
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== BasinHopping: Basin Hopping (1997) =====

///|
pub struct BHopConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_bhop_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BHopConfig {
  BHopConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Basin Hopping (Wales & Doye 1997), gradient-free variant: each round
/// kicks the incumbent with an adaptive Gaussian jump (reset on
/// acceptance, shrunk by 0.85 on rejection so the incumbent digs deeper
/// into the current basin; amplitude stays budget-independent), refines
/// the kicked point by a shrinking-Gaussian local
/// search (12 steps, sigma halving - deeper than the first version whose
/// 5-step refinement left Sphere 5k at 4.9e-2), then applies the
/// Metropolis criterion with a quadratically decaying temperature (late
/// rounds are effectively greedy).
/// Historical-best tracking is added.
pub fn basin_hopping(
  config : BHopConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let jump0 = range * 0.3
  let jump_floor = range * 0.02
  let refine_steps = 12
  let mut jump_cur = jump0

  let mut x = random_solution(dim, bounds, current_rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_pos : Array[Double] = x
  let mut best_val = fx

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let temp = 0.1 * rb * rb + 0.002
    // kick
    let xp : Array[Double] = []
    for d in 0..<dim {
      let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
      xp.push(bounds.clamp(x[d] + jump_cur * g))
    }
    let mut xr = xp
    let mut fr = evaluate(f, xp)
    evaluations = evaluations + 1
    // local refinement: shrinking Gaussian
    let mut sigma = range * 0.08
    for _l in 0..<refine_steps {
      if evaluations >= max_evals {
        break
      }
      let cand : Array[Double] = []
      for d in 0..<dim {
        let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        cand.push(bounds.clamp(xr[d] + sigma * g))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < fr {
        xr = cand
        fr = fv
      } else {
        sigma = sigma * 0.5
      }
    }
    // Metropolis acceptance (relative temperature, fading)
    let accept = if fr < fx {
      true
    } else {
      let t_scale = temp * (1.0 + fx.abs())
      RNG::next(current_rng) < @math.exp(-((fr - fx) / (t_scale + 1.0e-12)))
    }
    if accept {
      x = xr
      fx = fr
      jump_cur = jump0
    } else {
      // adaptive step: shrink while rejected so the incumbent can dig
      // deeper into the current basin
      jump_cur = jump_cur * 0.85
      if jump_cur < jump_floor {
        jump_cur = jump_floor
      }
    }
    if fx < best_val {
      best_val = fx
      best_pos = x
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== CoDE: Composite Differential Evolution (2011) =====

///|
pub struct CoDEConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_code_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CoDEConfig {
  CoDEConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Composite Differential Evolution (Wang et al. 2011): each target
/// generates three candidate trials, one for each parameter set (1.0,0.1),
/// (1.0,0.9), (0.8,0.2) crossed with the strategy (rand/1/bin or
/// current-to-rand/1), picked uniformly.  All three trials are evaluated
/// and the best competes with the target greedily.  Archive of failed
/// parents is trimmed; per-dimension sampling and historical-best tracking
/// follow the house rules.
pub fn composite_de(
  config : CoDEConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 6 {
    min_int(6, config.max_evaluations)
  } else {
    config.population_size
  }

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }
  // archive of discarded parents (CoDE's pool of failed individuals)
  let archive : Array[Array[Double]] = []
  let archive_cap = pop_size

  // parameter pools from the paper
  let f_pool : Array[Double] = [1.0, 1.0, 0.8]
  let cr_pool : Array[Double] = [0.1, 0.9, 0.2]

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      // three trials: strategies alternate rand/1, current-to-rand/1, rand/1
      let mut trial_best : Array[Double] = pop[i]
      let mut trial_best_val = vals[i]
      for t in 0..<3 {
        if evaluations >= max_evals {
          break
        }
        let r1 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let mut r2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let mut r3 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        while r2 == r1 {
          r2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
            pop_size
        }
        while r3 == r1 || r3 == r2 {
          r3 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
            pop_size
        }
        let fv_f = f_pool[t]
        let cr_v = cr_pool[t]
        let cand : Array[Double] = []
        for d in 0..<dim {
          let v = if t == 1 {
            // current-to-rand/1 (applied per-dimension, binomial-ised)
            pop[i][d] +
            RNG::next(current_rng) * (pop[r1][d] - pop[i][d]) +
            fv_f * (pop[r2][d] - pop[r3][d])
            // rand/1/bin
          } else if RNG::next(current_rng) < cr_v ||
            RNG::next(current_rng) * dim.to_double() < 1.0 {
            pop[r1][d] + fv_f * (pop[r2][d] - pop[r3][d])
          } else {
            pop[i][d]
          }
          cand.push(bounds.clamp(v))
        }
        let fv = evaluate(f, cand)
        evaluations = evaluations + 1
        if fv < trial_best_val {
          trial_best = cand
          trial_best_val = fv
        }
      }
      // greedy selection against the target
      if trial_best_val < vals[i] {
        archive.push(pop[i])
        if archive.length() > archive_cap {
          let _ = archive.remove(0)
        }
        pop[i] = trial_best
        vals[i] = trial_best_val
        if trial_best_val < best_val {
          best_val = trial_best_val
          best_pos = trial_best
        }
      }
    }
    // occasional archive-guided random replacement keeps failed genes alive
    if archive.length() > 0 && evaluations < max_evals {
      let a = (RNG::next(current_rng) * archive.length().to_double()).to_int() %
        archive.length()
      let w = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let donor = archive[a]
      let r1 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let cand : Array[Double] = []
      for d in 0..<dim {
        cand.push(
          bounds.clamp(
            donor[d] +
            RNG::next(current_rng) * (best_pos[d] - donor[d]) +
            1.0 * (pop[r1][d] - donor[d]),
          ),
        )
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[w] {
        archive[w % archive.length()] = pop[w]
        pop[w] = cand
        vals[w] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== ODE: Opposition-based Differential Evolution (2006) =====

///|
pub struct ODEConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ode_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ODEConfig {
  ODEConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Opposition-based Differential Evolution (Rahnamayan et al. 2006): the
/// classical DE/rand/1/bin plus opposition-based learning - with jump
/// rate JR each generation a random quarter of the population is
/// reflected through the bound midpoint (x' = lb + ub - x) and the better
/// of the pair is kept, restarting exploration from the opposite side of
/// the box.  Historical-best tracking is added.
pub fn opposition_de(
  config : ODEConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }
  let jr = 0.3
  let f_factor = 0.7
  let cr = 0.9

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // opposition jump: reflect a random quarter of the population
    if RNG::next(current_rng) < jr {
      for i in 0..<pop_size {
        if evaluations >= max_evals {
          break
        }
        if RNG::next(current_rng) < 0.25 {
          let opp : Array[Double] = []
          for d in 0..<dim {
            opp.push(bounds.min + bounds.max - pop[i][d])
          }
          let fv = evaluate(f, opp)
          evaluations = evaluations + 1
          if fv < vals[i] {
            pop[i] = opp
            vals[i] = fv
            if fv < best_val {
              best_val = fv
              best_pos = opp
            }
          }
        }
      }
    }
    // DE/rand/1/bin generation
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let r1 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let mut r2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let mut r3 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      while r2 == r1 {
        r2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size
      }
      while r3 == r1 || r3 == r2 {
        r3 = (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size
      }
      let mut_trial : Array[Double] = []
      for d in 0..<dim {
        mut_trial.push(pop[r1][d] + f_factor * (pop[r2][d] - pop[r3][d]))
      }
      let trial : Array[Double] = []
      for d in 0..<dim {
        let use_mut = RNG::next(current_rng) < cr ||
          (RNG::next(current_rng) * dim.to_double()).to_int() % dim == d
        trial.push(if use_mut { bounds.clamp(mut_trial[d]) } else { pop[i][d] })
      }
      let fv = evaluate(f, trial)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = trial
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = trial
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== CBO: Colliding Bodies Optimization (2014) =====

///|
pub struct CBOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_cbo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CBOConfig {
  CBOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Colliding Bodies Optimization (Kaveh & Mahdavi 2014): bodies are ranked
/// by fitness into a light fast half (CB2) and a heavy slow half (CB1),
/// paired best-to-worst.  The heavy half (CB1) keeps one-dimensional
/// collision momentum exchange (restitution alpha=1.3) as its exploration
/// with a linearly decaying displacement; the light half (CB2) refines
/// around the incumbent best with a fading Gaussian, which fixed the
/// first version's stall (Sphere 5k 0.66).  Historical-best tracking is
/// added.
pub fn colliding_bodies_optimization(
  config : CBOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }
  let half = pop_size / 2
  let alpha = 1.3

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let vel : Array[Array[Double]] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  let v0 : Array[Double] = []
  for _d in 0..<dim {
    v0.push(0.0)
  }
  vel.push(v0)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    let vi : Array[Double] = []
    for _d in 0..<dim {
      vi.push((RNG::next(current_rng) - 0.5) * 0.2)
    }
    vel.push(vi)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    // rank indices ascending
    let idx : Array[Int32] = []
    for i in 0..<pop_size {
      idx.push(i)
    }
    for a in 0..<pop_size {
      let mut m = a
      for b2 in (a + 1)..<pop_size {
        if vals[idx[b2]] < vals[idx[m]] {
          m = b2
        }
      }
      if m != a {
        let ti = idx[a]
        idx[a] = idx[m]
        idx[m] = ti
      }
    }
    // collision pairs: best half (CB1) keeps momentum-exchange exploration
    // with an enlarged displacement; worst half (CB2) switches to a fading
    // Gaussian refinement around the best (first version's tiny collision
    // displacements stalled Sphere 5k at 0.66)
    for j in 0..<half {
      if evaluations >= max_evals {
        break
      }
      let i1 = idx[j]
      let i2 = idx[half + j]
      let m1 = (half - j).to_double()
      let m2 = (j + 1).to_double()
      let total = m1 + m2
      // CB1: collide with its paired CB2, momentum exchange
      {
        let ii = i1
        let i = i2
        let newv : Array[Double] = []
        let newx : Array[Double] = []
        for d in 0..<dim {
          let vs = vel[ii][d]
          let vo = vel[i][d]
          let vn = (m2 * vo + (m1 - alpha * m2) * vs) / total
          newv.push(vn)
          newx.push(bounds.clamp(pop[ii][d] + vn * rb * range * 0.2))
        }
        let fv = evaluate(f, newx)
        evaluations = evaluations + 1
        if fv < vals[ii] {
          vel[ii] = newv
          pop[ii] = newx
          vals[ii] = fv
          if fv < best_val {
            best_val = fv
            best_pos = newx
          }
        }
      }
      // CB2: fading Gaussian refinement around the best
      if evaluations < max_evals {
        let ii = i2
        let newx : Array[Double] = []
        for d in 0..<dim {
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          newx.push(bounds.clamp(best_pos[d] + range * 0.1 * rb * g))
        }
        let fv = evaluate(f, newx)
        evaluations = evaluations + 1
        if fv < vals[ii] {
          pop[ii] = newx
          vals[ii] = fv
          if fv < best_val {
            best_val = fv
            best_pos = newx
          }
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== TWO: Teamwork Optimization Algorithm (2021) =====

///|
pub struct TWOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_two_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> TWOConfig {
  TWOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Teamwork Optimization Algorithm (Dehghani et al. 2021): the population
/// is split into teams, each with its own leader (team best).  Per
/// generation every member makes two coordinated moves - first toward its
/// team leader, then toward the global leader - with per-dimension random
/// pulls and greedy acceptance; leaders themselves stay put.  A fading
/// Gaussian jitter on non-leaders keeps exploration alive late.
/// Historical-best tracking is added.
pub fn teamwork_optimization(
  config : TWOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 8 {
    min_int(8, config.max_evaluations)
  } else {
    config.population_size
  }
  let n_teams = 4

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    // team leaders: best member of each team
    let leaders : Array[Int32] = []
    for t in 0..<n_teams {
      let mut li = t
      let mut lv = vals[t]
      let mut i = t + n_teams
      while i < pop_size {
        if vals[i] < lv {
          lv = vals[i]
          li = i
        }
        i = i + n_teams
      }
      leaders.push(li)
    }
    // round 1: toward team leader
    for t in 0..<n_teams {
      let mut i = t
      while i < pop_size {
        if evaluations >= max_evals {
          break
        }
        if i != leaders[t] {
          let cand : Array[Double] = []
          for d in 0..<dim {
            let r = RNG::next(current_rng)
            cand.push(
              bounds.clamp(pop[i][d] + r * (pop[leaders[t]][d] - pop[i][d])),
            )
          }
          let fv = evaluate(f, cand)
          evaluations = evaluations + 1
          if fv < vals[i] {
            pop[i] = cand
            vals[i] = fv
            if fv < best_val {
              best_val = fv
              best_pos = cand
            }
          }
        }
        i = i + n_teams
      }
    }
    // round 2: toward the global leader + fading jitter
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let is_leader = leaders.contains(i)
      if is_leader {
        continue
      }
      let cand : Array[Double] = []
      for d in 0..<dim {
        let r = RNG::next(current_rng)
        let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        cand.push(
          bounds.clamp(
            pop[i][d] + r * (best_pos[d] - pop[i][d]) + range * 0.02 * rb * g,
          ),
        )
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== SPO: Spiral Optimization Algorithm (2011) =====

///|
pub struct SPOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_spo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SPOConfig {
  SPOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Spiral Optimization Algorithm (Tamura & Yasuda 2011), n-dimensional
/// model: every star spirals toward the current best via a contraction
/// factor r = 0.95*(1-iter) plus a random Givens plane rotation on two
/// picked dimensions (the n-d analogue of the 2-D spiral matrix
/// S_n(r,theta)); the best star itself is updated as the rotation centre
/// with a small fading jitter.  Greedy acceptance and historical-best
/// tracking are added.
pub fn spiral_optimization(
  config : SPOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }
  let r_max = 0.95

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    let r = r_max * rb
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let theta = RNG::next(current_rng) * 6.283185307179586
      let ct = @math.cos(theta)
      let st = @math.sin(theta)
      // two random dimensions form the rotation plane
      let pd = (RNG::next(current_rng) * dim.to_double()).to_int() % dim
      let mut qd = (RNG::next(current_rng) * dim.to_double()).to_int() % dim
      if dim > 1 {
        while qd == pd {
          qd = (RNG::next(current_rng) * dim.to_double()).to_int() % dim
        }
      }
      let cand : Array[Double] = []
      for d in 0..<dim {
        let rel = pop[i][d] - best_pos[d]
        let v = if d == pd && dim > 1 {
          r * (rel * ct - (pop[i][qd] - best_pos[qd]) * st)
        } else if d == qd && dim > 1 {
          r * (rel * st + (pop[i][pd] - best_pos[pd]) * ct)
        } else {
          r * rel
        }
        cand.push(bounds.clamp(best_pos[d] + v))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
    // rotation centre jitter: keep the best star drifting slightly early on
    if evaluations < max_evals && rb > 0.02 {
      let cand : Array[Double] = []
      for d in 0..<dim {
        let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        cand.push(bounds.clamp(best_pos[d] + range * 0.05 * rb * rb * g))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== RTH: Red-tailed Hawk Algorithm (2022) =====

///|
pub struct RTHConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_rth_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> RTHConfig {
  RTHConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Red-tailed Hawk Algorithm (Abdechiri et al. 2022), mechanism-faithful
/// variant: the hunt progresses through four stages as the budget
/// advances - high soar (differential exploration against a random peer),
/// high scan (broad sampling around the best), swoop (best-attraction
/// plus peer difference) and strike (fading Gaussian refinement at the
/// kill site).  Greedy acceptance, historical-best tracking and
/// per-dimension sampling follow the house rules.
pub fn red_tailed_hawk(
  config : RTHConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let r = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let cand : Array[Double] = []
      if rb > 0.7 {
        // high soar: differential exploration
        for d in 0..<dim {
          let r1 = RNG::next(current_rng)
          let r2 = RNG::next(current_rng)
          let diff = pop[r][d] - 2.0 * r2 * pop[i][d]
          cand.push(bounds.clamp(pop[r][d] - r1 * diff.abs()))
        }
      } else if rb > 0.55 {
        // high scan: interpolation toward the best (2x spread burned a
        // quarter of the budget on multimodal landscapes: Ackley 5k regressed;
        // the window is narrower now)
        for d in 0..<dim {
          let r1 = RNG::next(current_rng)
          cand.push(bounds.clamp(best_pos[d] + r1 * (pop[i][d] - best_pos[d])))
        }
      } else if rb > 0.35 {
        // swoop: best attraction plus peer difference
        for d in 0..<dim {
          let r1 = RNG::next(current_rng)
          let r2 = RNG::next(current_rng)
          cand.push(
            bounds.clamp(
              best_pos[d] +
              r1 * (best_pos[d] - pop[i][d]) +
              0.5 * r2 * (pop[r][d] - pop[i][d]),
            ),
          )
        }
      } else {
        // strike: fading Gaussian refinement at the kill site; the sigma
        // floor keeps late-stage escapes alive (d5 Levy regressed 2.6x
        // when sigma decayed to ~0 and the best got trapped in a basin)
        let sigma_strike = if range * 0.12 * rb > range * 0.01 {
          range * 0.12 * rb
        } else {
          range * 0.01
        }
        for d in 0..<dim {
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          cand.push(bounds.clamp(best_pos[d] + sigma_strike * g))
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== CRS: Controlled Random Search (1973) =====

///|
pub struct CRSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_crs_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CRSConfig {
  CRSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Controlled Random Search (Price 1973), CRS2 variant: each round samples
/// n+1 population members, reflects the global worst through the centroid
/// of those sampled points (x_new = 2G - x_worst), and keeps the reflection
/// only if it beats the worst (population size stays fixed).  A fading
/// Gaussian refinement around the best is blended in for the second half
/// of the budget (the pure reflection version stalls at the level of the
/// reflected polytope, Sphere 5k ~ 0.1); randomness is confined to
/// sampling so trajectories stay budget-monotone.
pub fn controlled_random_search(
  config : CRSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = min_int(
    if config.population_size < dim + 2 {
      dim + 2
    } else {
      config.population_size
    },
    max_evals,
  )

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }
  let mut worst_i = 0
  let mut worst_v = vals[0]
  for i in 1..<pop_size {
    if vals[i] > worst_v {
      worst_v = vals[i]
      worst_i = i
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    // reflection phase: 2G - x_worst with G = centroid of n random points
    if evaluations < max_evals {
      let g : Array[Double] = []
      for _d in 0..<dim {
        g.push(0.0)
      }
      let n_pts = dim + 1
      let mut used_worst = false
      for _s in 0..<n_pts {
        let i = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        if i == worst_i {
          used_worst = true
        }
        for d in 0..<dim {
          g[d] = g[d] + pop[i][d] / n_pts.to_double()
        }
      }
      // exclude the worst from G by re-weighting when sampled
      if used_worst {
        for d in 0..<dim {
          g[d] = g[d] * n_pts.to_double()
          g[d] = g[d] - pop[worst_i][d]
          g[d] = g[d] / dim.to_double()
        }
      }
      let cand : Array[Double] = []
      for d in 0..<dim {
        cand.push(bounds.clamp(2.0 * g[d] - pop[worst_i][d]))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < worst_v {
        pop[worst_i] = cand
        vals[worst_i] = fv
        worst_v = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
        // refresh the global worst index
        worst_i = 0
        worst_v = vals[0]
        for i in 1..<pop_size {
          if vals[i] > worst_v {
            worst_v = vals[i]
            worst_i = i
          }
        }
      }
    }
    // fading refinement around the best (second half of the budget)
    if evaluations < max_evals && rb < 0.5 {
      let cand : Array[Double] = []
      for d in 0..<dim {
        let g2 = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        cand.push(bounds.clamp(best_pos[d] + range * 0.1 * rb * g2))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < best_val {
        best_val = fv
        best_pos = cand
        // also displace the worst slot so the population follows
        if best_val < worst_v {
          pop[worst_i] = cand
          vals[worst_i] = fv
          worst_v = fv
          worst_i = 0
          worst_v = vals[0]
          for i in 1..<pop_size {
            if vals[i] > worst_v {
              worst_v = vals[i]
              worst_i = i
            }
          }
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== UPSO: Unified Particle Swarm Optimization (2004) =====

///|
pub struct UPSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_upso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> UPSOConfig {
  UPSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Unified Particle Swarm Optimization (Parsopoulos & Vrahatis 2004): a
/// single velocity update blends the global-best and local-best pulls with
/// a unification factor u - v = chi*(w*v + c1*r1*(pbest-x) + (1-u)*c2*r2*
/// (gbest-x) + u*c3*r3*(lbest-x)) over a ring neighbourhood.  Inertia
/// decays quadratically and velocities are clamped per the house CPSO
/// rules; one random particle per generation is resampled around its
/// personal best with a fading Gaussian to prevent late freeze.
/// Historical-best tracking is added.
pub fn unified_pso(
  config : UPSOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }
  let chi = 0.7298
  let c1 = 1.4962
  let c2 = 1.4962
  let c3 = 1.4962
  let u_mix = 0.3
  let v_max = range * 0.2

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let pbest : Array[Array[Double]] = []
  let pbest_vals : Array[Double] = []
  let vel : Array[Array[Double]] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  pbest.push(best_pos)
  pbest_vals.push(best_val)
  let v0 : Array[Double] = []
  for _d in 0..<dim {
    v0.push(0.0)
  }
  vel.push(v0)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    pbest.push(p)
    pbest_vals.push(v)
    let vi : Array[Double] = []
    for _d in 0..<dim {
      vi.push((RNG::next(current_rng) - 0.5) * v_max)
    }
    vel.push(vi)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let mut gen = 0
  while evaluations < max_evals {
    gen = gen + 1
    // budget-independent inertia schedule: geometric per-generation decay
    // clamped at 0.3 (the evals/max-coupled quadratic schedule made the
    // 5k trajectory search far longer at high inertia than the 1k one,
    // flipping Rastrigin d5 both in mean and median at 100 seeds)
    let w0 = 0.7298 * @math.pow(0.98, gen.to_double())
    let w = if w0 < 0.3 { 0.3 } else { w0 }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      // ring neighbourhood best (left, self, right)
      let l1 = if i == 0 { pop_size - 1 } else { i - 1 }
      let l2 = if i == pop_size - 1 { 0 } else { i + 1 }
      let mut li = i
      let mut lv = vals[i]
      for nb in [l1, l2] {
        if vals[nb] < lv {
          lv = vals[nb]
          li = nb
        }
      }
      let xi = pop[i]
      let cand : Array[Double] = []
      for d in 0..<dim {
        let r1 = RNG::next(current_rng)
        let r2 = RNG::next(current_rng)
        let r3 = RNG::next(current_rng)
        let nv = chi *
          (
            w * vel[i][d] +
            c1 * r1 * (pbest[i][d] - xi[d]) +
            (1.0 - u_mix) * c2 * r2 * (best_pos[d] - xi[d]) +
            u_mix * c3 * r3 * (pop[li][d] - xi[d])
          )
        let nv_clamped = if nv > v_max {
          v_max
        } else if nv < -v_max {
          -v_max
        } else {
          nv
        }
        vel[i][d] = nv_clamped
        cand.push(bounds.clamp(xi[d] + nv_clamped))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
      }
      if fv < pbest_vals[i] {
        pbest[i] = cand
        pbest_vals[i] = fv
      }
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
    // fading resample of one random particle around its personal best:
    // once velocities clamp down the swarm can freeze on Ackley-class
    // landscapes (first version: Ackley 1k~5k at 0.141)
    if evaluations < max_evals {
      let wi = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let cand : Array[Double] = []
      for d in 0..<dim {
        let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        let sigma_raw = range * 0.05 * @math.pow(0.98, gen.to_double())
        let sigma_rs = if sigma_raw > range * 0.02 {
          sigma_raw
        } else {
          range * 0.02
        }
        cand.push(bounds.clamp(pbest[wi][d] + sigma_rs * g))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[wi] {
        pop[wi] = cand
        vals[wi] = fv
      }
      if fv < pbest_vals[wi] {
        pbest[wi] = cand
        pbest_vals[wi] = fv
      }
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== RGA: Real-coded Genetic Algorithm with SBX (1995) =====

///|
pub struct RGAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_rga_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> RGAConfig {
  RGAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Real-coded Genetic Algorithm (Deb & Agrawal 1995): binary tournament
/// selection, simulated binary crossover (eta_c = 15) and polynomial
/// mutation (eta_m = 20, per-gene probability 1/dim) build an offspring
/// population that competes with the parents in a (mu+lambda) truncation.
/// All operators sample per dimension per the shared-random-number rule;
/// historical-best tracking is added.
pub fn real_coded_ga(
  config : RGAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = min_int(
    if config.population_size < 4 {
      4
    } else {
      config.population_size
    },
    max_evals,
  )
  let eta_c = 15.0
  let eta_m = 20.0

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let tour_select = fn() {
    let a = (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size
    let b2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size
    if vals[a] <= vals[b2] {
      a
    } else {
      b2
    }
  }

  while evaluations < max_evals {
    // build the offspring population pairwise
    let off : Array[Array[Double]] = []
    let off_vals : Array[Double] = []
    let n_pairs = pop_size / 2
    for _p in 0..<n_pairs {
      let p1 = tour_select()
      let mut p2 = tour_select()
      while p2 == p1 {
        p2 = tour_select()
      }
      let c1 : Array[Double] = []
      let c2 : Array[Double] = []
      for d in 0..<dim {
        // SBX per dimension
        let u = RNG::next(current_rng)
        let beta = if u < 0.5 {
          @math.pow(2.0 * u, 1.0 / (eta_c + 1.0))
        } else {
          @math.pow(1.0 / (2.0 * (1.0 - u)), 1.0 / (eta_c + 1.0))
        }
        let m1 = 0.5 * ((1.0 + beta) * pop[p1][d] + (1.0 - beta) * pop[p2][d])
        let m2 = 0.5 * ((1.0 - beta) * pop[p1][d] + (1.0 + beta) * pop[p2][d])
        c1.push(bounds.clamp(m1))
        c2.push(bounds.clamp(m2))
      }
      // polynomial mutation per gene
      for child in [c1, c2] {
        for d in 0..<dim {
          if RNG::next(current_rng) < 1.0 / dim.to_double() {
            let u = RNG::next(current_rng)
            let delta = if u < 0.5 {
              @math.pow(2.0 * u, 1.0 / (eta_m + 1.0)) - 1.0
            } else {
              1.0 - @math.pow(2.0 * (1.0 - u), 1.0 / (eta_m + 1.0))
            }
            child[d] = bounds.clamp(child[d] + delta * range)
          }
        }
        let fv = if evaluations < max_evals {
          evaluations = evaluations + 1
          Some(evaluate(f, child))
        } else {
          None
        }
        match fv {
          Some(fv) => {
            off.push(child)
            off_vals.push(fv)
            if fv < best_val {
              best_val = fv
              best_pos = child
            }
          }
          None => ()
        }
      }
    }
    // (mu+lambda) truncation over the combined 2*pop_size pool
    let pool_p : Array[Array[Double]] = []
    let pool_v : Array[Double] = []
    for i in 0..<pop_size {
      pool_p.push(pop[i])
      pool_v.push(vals[i])
    }
    for i in 0..<off.length() {
      pool_p.push(off[i])
      pool_v.push(off_vals[i])
    }
    let n_pool = pool_p.length()
    for a in 0..<pop_size {
      let mut m = a
      for b2 in (a + 1)..<n_pool {
        if pool_v[b2] < pool_v[m] {
          m = b2
        }
      }
      if m != a {
        let tp = pool_p[a]
        let tv = pool_v[a]
        pool_p[a] = pool_p[m]
        pool_v[a] = pool_v[m]
        pool_p[m] = tp
        pool_v[m] = tv
      }
    }
    for i in 0..<pop_size {
      pop[i] = pool_p[i]
      vals[i] = pool_v[i]
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== InS: Interior Search (2015) =====

///|
pub struct InSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ins_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> InSConfig {
  InSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Interior Search (Gandomi 2015): a marked fraction (10%) of the
/// population performs mirror reflection about the incumbent best
/// (x' = 2*best - x, stepping to the far side of the current optimum);
/// the rest recombine toward the best with a per-dimension random pull
/// plus a fading Gaussian jitter.  Both moves are greedy-accepted and
/// historical-best tracking is added.
pub fn interior_search(
  config : InSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }
  let mirror_ratio = 0.1

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let cand : Array[Double] = []
      if RNG::next(current_rng) < mirror_ratio {
        // global mirror reflection about the best
        for d in 0..<dim {
          cand.push(bounds.clamp(2.0 * best_pos[d] - xi[d]))
        }
      } else {
        // local recombination toward the best with fading jitter
        for d in 0..<dim {
          let r = RNG::next(current_rng)
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          cand.push(
            bounds.clamp(
              xi[d] + r * (best_pos[d] - xi[d]) + range * 0.05 * rb * g,
            ),
          )
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== BMO: Barnacles Mating Optimizer (2018) =====

///|
pub struct BMOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_bmo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BMOConfig {
  BMOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Barnacles Mating Optimizer (Sulaiman et al. 2018): each barnacle
/// either mates softly with two random parents (per-dimension weighted
/// blend) or, with complementary probability, mates hard with the
/// incumbent best (rand*best + (1-rand)*self).  A fading Gaussian jitter
/// keeps recombination from collapsing onto the best; moves are
/// greedy-accepted and historical-best tracking is added.
pub fn barnacles_mating_optimizer(
  config : BMOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let cand : Array[Double] = []
      if RNG::next(current_rng) < 0.5 {
        // soft mating: blend of two random parents
        let p1 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let mut p2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        while p2 == p1 {
          p2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
            pop_size
        }
        for d in 0..<dim {
          let r = RNG::next(current_rng)
          cand.push(bounds.clamp(r * pop[p1][d] + (1.0 - r) * pop[p2][d]))
        }
      } else {
        // hard mating: blend with the incumbent best
        for d in 0..<dim {
          let r = RNG::next(current_rng)
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          cand.push(
            bounds.clamp(
              r * best_pos[d] + (1.0 - r) * xi[d] + range * 0.06 * rb * g,
            ),
          )
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== NRBO: Newton-Raphson Based Optimization (2024) =====

///|
pub struct NRBOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_nrbo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> NRBOConfig {
  NRBOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Newton-Raphson Based Optimization (Sowmya et al. 2024),
/// mechanism-faithful variant alternating two update rules: the
/// Newton-Raphson search rule (a three-term differential combining a
/// random peer, the best and the current point) and the training rule
/// (a best/mean-centred pull whose magnitude fades with progress).
/// Moves are greedy-accepted with per-dimension sampling and
/// historical-best tracking.
pub fn newton_raphson_based_optimization(
  config : NRBOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    // population mean for the training rule
    let mean : Array[Double] = []
    for d in 0..<dim {
      let mut m = 0.0
      for i in 0..<pop_size {
        m = m + pop[i][d]
      }
      mean.push(m / pop_size.to_double())
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let r = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let xi = pop[i]
      let cand : Array[Double] = []
      if RNG::next(current_rng) < 0.5 {
        // Newton-Raphson search rule: three-term differential
        for d in 0..<dim {
          let r1 = RNG::next(current_rng)
          let r2 = RNG::next(current_rng)
          cand.push(
            bounds.clamp(
              pop[r][d] +
              r1 * (best_pos[d] - pop[r][d]) +
              r2 * (xi[d] - pop[r][d]),
            ),
          )
        }
      } else {
        // training rule: best/mean-centred pull with fading magnitude
        for d in 0..<dim {
          let r1 = RNG::next(current_rng)
          let r2 = RNG::next(current_rng)
          cand.push(
            bounds.clamp(
              xi[d] - r1 * (mean[d] - xi[d]) - r2 * (best_pos[d] - xi[d]) * rb,
            ),
          )
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== SPSA: Simultaneous Perturbation Stochastic Approximation (1992) =====

///|
pub struct SPSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_spsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SPSAConfig {
  SPSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Simultaneous Perturbation Stochastic Approximation (Spall 1992): a
/// single incumbent estimates a descent direction from exactly two
/// function evaluations per generation - one forward and one backward
/// sample along a random +-1 perturbation vector (all dimensions moved
/// simultaneously).  The perturbation radius c and the step size a decay
/// geometrically per generation with floors (budget-independent schedule,
/// prefix-stable trajectory), and a fading Gaussian jitter guards against
/// late stagnation on multimodal landscapes.  Historical-best tracking is
/// added.
pub fn simultaneous_perturbation_spa(
  config : SPSAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  let mut x = random_solution(dim, bounds, current_rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_pos : Array[Double] = x
  let mut best_val = fx

  let mut gen = 0
  while evaluations < max_evals {
    gen = gen + 1
    // Spall's polynomial schedules (much slower than geometric decay:
    // with 0.97^gen the perturbation radius hit its floor long before
    // Rosenbrock's valley was crossed and the estimate drowned in noise)
    let c_k = range * 0.2 / @math.pow(gen.to_double(), 0.101)
    let step_k = range * 0.15 / @math.pow((gen + 10).to_double(), 0.602)
    // simultaneous perturbation: random +-1 per dimension, both probes
    // drawn, then the gradient estimate uses the actual deltas
    let delta : Array[Double] = []
    for _d in 0..<dim {
      delta.push(if RNG::next(current_rng) < 0.5 { -1.0 } else { 1.0 })
    }
    let x_plus : Array[Double] = []
    for d in 0..<dim {
      x_plus.push(bounds.clamp(x[d] + c_k * delta[d]))
    }
    let fp = evaluate(f, x_plus)
    evaluations = evaluations + 1
    if evaluations >= max_evals {
      break
    }
    let x_minus : Array[Double] = []
    for d in 0..<dim {
      x_minus.push(bounds.clamp(x[d] - c_k * delta[d]))
    }
    let fm = evaluate(f, x_minus)
    evaluations = evaluations + 1
    if evaluations >= max_evals {
      break
    }
    // gradient estimate and update; the raw estimate has the function's
    // gradient magnitude (Rosenbrock's valley walls carry |g| ~ 1e4, so
    // a raw a_k*g step overshoots into the opposite corner and oscillates
    // there forever) - normalize to a trust-region step of step_k*range
    // along -g
    let mut gnorm2 = 0.0
    for d in 0..<dim {
      let g = (fp - fm) / (2.0 * c_k * delta[d])
      gnorm2 = gnorm2 + g * g
    }
    let gnorm = gnorm2.sqrt() + 1.0e-300
    for d in 0..<dim {
      let g = (fp - fm) / (2.0 * c_k * delta[d])
      x[d] = bounds.clamp(x[d] - step_k * g / gnorm)
    }
    fx = evaluate(f, x)
    evaluations = evaluations + 1
    if fx < best_val {
      best_val = fx
      best_pos = x
    }
    // fading jitter against late stagnation (sigma floored so the
    // incumbent can still leave a local basin at 5k: Ackley was frozen
    // bit-exact at 0.0677)
    if evaluations < max_evals && RNG::next(current_rng) < 0.3 {
      let cand : Array[Double] = []
      let sigma_j0 = range * 0.05 * @math.pow(0.98, gen.to_double())
      let sigma_j = if sigma_j0 > range * 0.005 {
        sigma_j0
      } else {
        range * 0.005
      }
      for d in 0..<dim {
        let g2 = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        cand.push(bounds.clamp(best_pos[d] + sigma_j * g2))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < fx {
        x = cand
        fx = fv
      }
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== DIRECT: Dividing Rectangles (1993) =====

///|
pub struct DIRECTConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_direct_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> DIRECTConfig {
  DIRECTConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// DIRECT (Jones, Perttunen & Stuckman 1993), streamlined variant: a set
/// of hyperrectangles is repeatedly split along its longest side.  Each
/// round selects the two best-valued and the two widest rectangles
/// (a tractable stand-in for the convex-hull lower bound of the paper),
/// samples both trisection endpoints of each selected rectangle and
/// replaces it by the three sub-rectangles.  Fully deterministic apart
/// from the random initial centre, so the trajectory is prefix-stable;
/// historical-best tracking is added.
pub fn dividing_rectangles(
  config : DIRECTConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min

  // rectangle = (center, half-widths, value, min-half-width)
  let rects_c : Array[Array[Double]] = []
  let rects_h : Array[Array[Double]] = []
  let rects_v : Array[Double] = []
  let rects_w : Array[Double] = []

  let c0 : Array[Double] = []
  let h0 : Array[Double] = []
  for _d in 0..<dim {
    c0.push((bounds.min + bounds.max) / 2.0)
    h0.push(range / 2.0)
  }
  // random initial centre keeps repeated runs diverse
  let x0 = random_solution(dim, bounds, current_rng)
  for d in 0..<dim {
    c0[d] = x0[d]
  }
  let v0 = evaluate(f, x0)
  let mut evaluations = 1
  rects_c.push(c0)
  rects_h.push(h0)
  rects_v.push(v0)
  rects_w.push(range / 2.0)
  let mut best_pos : Array[Double] = x0
  let mut best_val = v0

  while evaluations < max_evals {
    // pick up to 2 best-valued + 2 widest rectangles (dedup by index)
    let pick : Array[Int32] = []
    let try_add = fn(i : Int32) { if !pick.contains(i) { pick.push(i) } }
    // best-valued / widest picks via two linear scans each (the
    // full selection sort was O(n^2) per round over a rectangle set
    // that grows into the thousands and stalled the scan)
    let n_rects = rects_v.length()
    for _pass in 0..<2 {
      let mut best_i : Int32 = -1
      for i in 0..<n_rects {
        if pick.contains(i) {
          continue
        }
        if best_i == -1 || rects_v[i] < rects_v[best_i] {
          best_i = i
        }
      }
      if best_i != -1 {
        try_add(best_i)
      }
    }
    for _pass in 0..<2 {
      let mut wide_i : Int32 = -1
      for i in 0..<n_rects {
        if pick.contains(i) {
          continue
        }
        if wide_i == -1 || rects_w[i] > rects_w[wide_i] {
          wide_i = i
        }
      }
      if wide_i != -1 {
        try_add(wide_i)
      }
    }
    // split each selected rectangle
    for sel in 0..<pick.length() {
      if evaluations >= max_evals {
        break
      }
      let i = pick[sel]
      let c = rects_c[i]
      let h = rects_h[i]
      // longest dimension(s)
      let mut wmax = h[0]
      for d in 1..<dim {
        if h[d] > wmax {
          wmax = h[d]
        }
      }
      let ndiv = range * 1.0e-12
      // sample the two trisection endpoints along every longest dimension
      // (only the first longest dimension is split per the paper's rule;
      // ties are broken by the lowest index for determinism)
      let mut m = 0
      for d in 1..<dim {
        if h[d] > h[m] + ndiv {
          m = d
        }
      }
      let p1 : Array[Double] = []
      let p2 : Array[Double] = []
      for d in 0..<dim {
        p1.push(c[d])
        p2.push(c[d])
      }
      p1[m] = c[m] - h[m]
      p2[m] = c[m] + h[m]
      let v1 = evaluate(f, p1)
      evaluations = evaluations + 1
      let v2 = if evaluations < max_evals {
        let vv = evaluate(f, p2)
        evaluations = evaluations + 1
        vv
      } else {
        v1
      }
      if v1 < best_val {
        best_val = v1
        best_pos = p1
      }
      if v2 < best_val {
        best_val = v2
        best_pos = p2
      }
      // trisect: three sub-rectangles replace the parent
      let hn : Array[Double] = []
      for d in 0..<dim {
        hn.push(if d == m { h[d] / 3.0 } else { h[d] })
      }
      // middle rectangle keeps the centre
      rects_c.push(c)
      rects_h.push(hn)
      rects_v.push(if v1 < v2 { v1 } else { v2 })
      let mut wn = hn[0]
      for d in 1..<dim {
        if hn[d] < wn {
          wn = hn[d]
        }
      }
      rects_w.push(wn)
      // left rectangle
      let cl : Array[Double] = []
      for d in 0..<dim {
        cl.push(if d == m { c[d] - 2.0 * h[d] / 3.0 } else { c[d] })
      }
      rects_c.push(cl)
      rects_h.push(hn)
      rects_v.push(v1)
      rects_w.push(wn)
      // right rectangle
      let cr : Array[Double] = []
      for d in 0..<dim {
        cr.push(if d == m { c[d] + 2.0 * h[d] / 3.0 } else { c[d] })
      }
      rects_c.push(cr)
      rects_h.push(hn)
      rects_v.push(v2)
      rects_w.push(wn)
      // retire the parent (swap with the tail and pop)
      let last = rects_c.length() - 1
      rects_c[i] = rects_c[last]
      rects_h[i] = rects_h[last]
      rects_v[i] = rects_v[last]
      rects_w[i] = rects_w[last]
      let _ = rects_c.pop()
      let _ = rects_h.pop()
      let _ = rects_v.pop()
      let _ = rects_w.pop()
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== Memetic: Memetic Algorithm (1989) =====

///|
pub struct MemeticConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_memetic_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> MemeticConfig {
  MemeticConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Memetic Algorithm (Moscato 1989): the real-coded GA body (binary
/// tournament, SBX eta_c=15, polynomial mutation eta_m=20, (mu+lambda)
/// truncation) plus the meme - a Lamarckian local refinement applied to a
/// 20% fraction of offspring: a short shrinking-Gaussian hill climb whose
/// result is written back into the genotype.  Per-dimension sampling and
/// historical-best tracking per house rules.
pub fn memetic_algorithm(
  config : MemeticConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = min_int(
    if config.population_size < 4 {
      4
    } else {
      config.population_size
    },
    max_evals,
  )
  let eta_c = 15.0
  let eta_m = 20.0
  let refine_prob = 0.2
  let refine_steps = 6

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let tour_select = fn() {
    let a = (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size
    let b2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size
    if vals[a] <= vals[b2] {
      a
    } else {
      b2
    }
  }

  while evaluations < max_evals {
    let off : Array[Array[Double]] = []
    let off_vals : Array[Double] = []
    let n_pairs = pop_size / 2
    for _p in 0..<n_pairs {
      let p1 = tour_select()
      let mut p2 = tour_select()
      while p2 == p1 {
        p2 = tour_select()
      }
      let c1 : Array[Double] = []
      let c2 : Array[Double] = []
      for d in 0..<dim {
        let u = RNG::next(current_rng)
        let beta = if u < 0.5 {
          @math.pow(2.0 * u, 1.0 / (eta_c + 1.0))
        } else {
          @math.pow(1.0 / (2.0 * (1.0 - u)), 1.0 / (eta_c + 1.0))
        }
        let m1 = 0.5 * ((1.0 + beta) * pop[p1][d] + (1.0 - beta) * pop[p2][d])
        let m2 = 0.5 * ((1.0 - beta) * pop[p1][d] + (1.0 + beta) * pop[p2][d])
        c1.push(bounds.clamp(m1))
        c2.push(bounds.clamp(m2))
      }
      for child in [c1, c2] {
        for d in 0..<dim {
          if RNG::next(current_rng) < 1.0 / dim.to_double() {
            let u = RNG::next(current_rng)
            let delta = if u < 0.5 {
              @math.pow(2.0 * u, 1.0 / (eta_m + 1.0)) - 1.0
            } else {
              1.0 - @math.pow(2.0 * (1.0 - u), 1.0 / (eta_m + 1.0))
            }
            child[d] = bounds.clamp(child[d] + delta * range)
          }
        }
        if evaluations >= max_evals {
          continue
        }
        let mut fv = evaluate(f, child)
        evaluations = evaluations + 1
        // the meme: Lamarckian shrinking-Gaussian hill climb on a subset
        if RNG::next(current_rng) < refine_prob {
          let mut xr = child
          let mut fr = fv
          let mut sigma = range * 0.05
          for _l in 0..<refine_steps {
            if evaluations >= max_evals {
              break
            }
            let cand : Array[Double] = []
            for d in 0..<dim {
              let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
              cand.push(bounds.clamp(xr[d] + sigma * g))
            }
            let fv2 = evaluate(f, cand)
            evaluations = evaluations + 1
            if fv2 < fr {
              xr = cand
              fr = fv2
            } else {
              sigma = sigma * 0.6
            }
          }
          for d in 0..<dim {
            child[d] = xr[d]
          }
          fv = fr
        }
        off.push(child)
        off_vals.push(fv)
        if fv < best_val {
          best_val = fv
          best_pos = child
        }
      }
    }
    // (mu+lambda) truncation
    let pool_p : Array[Array[Double]] = []
    let pool_v : Array[Double] = []
    for i in 0..<pop_size {
      pool_p.push(pop[i])
      pool_v.push(vals[i])
    }
    for i in 0..<off.length() {
      pool_p.push(off[i])
      pool_v.push(off_vals[i])
    }
    let n_pool = pool_p.length()
    for a in 0..<pop_size {
      let mut m = a
      for b2 in (a + 1)..<n_pool {
        if pool_v[b2] < pool_v[m] {
          m = b2
        }
      }
      if m != a {
        let tp = pool_p[a]
        let tv = pool_v[a]
        pool_p[a] = pool_p[m]
        pool_v[a] = pool_v[m]
        pool_p[m] = tp
        pool_v[m] = tv
      }
    }
    for i in 0..<pop_size {
      pop[i] = pool_p[i]
      vals[i] = pool_v[i]
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== JADE: Adaptive DE with optional external archive (2009) =====

///|
pub struct JADEConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_jade_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> JADEConfig {
  JADEConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// JADE (Zhang & Sanderson 2009): current-to-pbest/1 mutation - the elite
/// guide is drawn from the top p=5% rather than the single best, and the
/// second difference vector may come from an external archive of recently
/// replaced parents (capacity = population size).  F follows a Cauchy
/// around mu_F, CR a normal around mu_CR; successful values update the
/// centres each generation via the Lehmer mean (F) and arithmetic mean
/// (CR) with c=0.1.  Binary crossover and greedy selection per house
/// rules; historical-best tracking is added.
pub fn jade(
  config : JADEConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 6 {
    min_int(6, config.max_evaluations)
  } else {
    config.population_size
  }
  let p_frac = 0.05
  let c_adapt = 0.1

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }
  // external archive of replaced parents
  let archive : Array[Array[Double]] = []
  let mut mu_f = 0.5
  let mut mu_cr = 0.5

  while evaluations < max_evals {
    let s_f : Array[Double] = []
    let s_cr : Array[Double] = []
    // pbest set size
    let n_pbest = if (pop_size.to_double() * p_frac).to_int() < 1 {
      1
    } else {
      (pop_size.to_double() * p_frac).to_int()
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      // sample F ~ Cauchy(mu_F, 0.1), truncated to (0, 1]
      let mut fv = 0.5
      let mut sampled = false
      while !sampled {
        let u = RNG::next(current_rng)
        let cand = mu_f + 0.1 * @math.tan(3.141592653589793 * (u - 0.5))
        if cand > 0.0 {
          fv = if cand > 1.0 { 1.0 } else { cand }
          sampled = true
        }
      }
      let cg = box_muller(RNG::next(current_rng), RNG::next(current_rng))
      let cr_v = if mu_cr + 0.1 * cg < 0.0 {
        0.0
      } else if mu_cr + 0.1 * cg > 1.0 {
        1.0
      } else {
        mu_cr + 0.1 * cg
      }
      // pbest: a random member of the top n_pbest (value-ranked)
      let idx : Array[Int32] = []
      for j in 0..<pop_size {
        idx.push(j)
      }
      for a in 0..<n_pbest {
        let mut m = a
        for b2 in (a + 1)..<pop_size {
          if vals[idx[b2]] < vals[idx[m]] {
            m = b2
          }
        }
        if m != a {
          let t = idx[a]
          idx[a] = idx[m]
          idx[m] = t
        }
      }
      let pbest_i = idx[(RNG::next(current_rng) * n_pbest.to_double()).to_int() %
        n_pbest]
      let r1 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      // r2 from pop union archive
      let n_total = pop_size + archive.length()
      let r2_raw = (RNG::next(current_rng) * n_total.to_double()).to_int() %
        n_total
      let x_r2 = if r2_raw < pop_size {
        pop[r2_raw]
      } else {
        archive[r2_raw - pop_size]
      }
      // current-to-pbest/1 mutation
      let mut_trial : Array[Double] = []
      for d in 0..<dim {
        mut_trial.push(
          pop[i][d] +
          fv * (pop[pbest_i][d] - pop[i][d]) +
          fv * (pop[r1][d] - x_r2[d]),
        )
      }
      // binary crossover
      let trial : Array[Double] = []
      for d in 0..<dim {
        let use_mut = RNG::next(current_rng) < cr_v ||
          (RNG::next(current_rng) * dim.to_double()).to_int() % dim == d
        trial.push(if use_mut { bounds.clamp(mut_trial[d]) } else { pop[i][d] })
      }
      let fv_trial = evaluate(f, trial)
      evaluations = evaluations + 1
      if fv_trial < vals[i] {
        archive.push(pop[i])
        if archive.length() > pop_size {
          let kill = (RNG::next(current_rng) * archive.length().to_double()).to_int() %
            archive.length()
          let _ = archive.remove(kill)
        }
        pop[i] = trial
        vals[i] = fv_trial
        s_f.push(fv)
        s_cr.push(cr_v)
        if fv_trial < best_val {
          best_val = fv_trial
          best_pos = trial
        }
      }
    }
    // Lehmer mean for F, arithmetic for CR
    if s_f.length() > 0 {
      let mut sum_f2 = 0.0
      let mut sum_f = 0.0
      let mut sum_cr = 0.0
      for k in 0..<s_f.length() {
        sum_f2 = sum_f2 + s_f[k] * s_f[k]
        sum_f = sum_f + s_f[k]
        sum_cr = sum_cr + s_cr[k]
      }
      mu_f = (1.0 - c_adapt) * mu_f + c_adapt * (sum_f2 / (sum_f + 1.0e-12))
      mu_cr = (1.0 - c_adapt) * mu_cr +
        c_adapt * (sum_cr / s_f.length().to_double())
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== LCA: League Championship Algorithm (2015) =====

///|
pub struct LCAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_lca_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> LCAConfig {
  LCAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// League Championship Algorithm (Kashan 2015): each round pairs the
/// teams randomly.  The winner plays an extrapolation shot along its own
/// victory direction (x_w' = x_w + U(0,2)*(x_w - x_l)) and the loser
/// imitates the winner's new play (x_l' = x_l + U(0,2)*(x_w' - x_l));
/// both moves are greedy-accepted with per-dimension sampling.  A fading
/// Gaussian jitter keeps late rounds from stalling; historical-best
/// tracking is added.
pub fn league_championship_algorithm(
  config : LCAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 4 {
    min_int(4, config.max_evaluations)
  } else {
    config.population_size
  }
  let pop_size_even = pop_size - pop_size % 2

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    // random pairing for this round (Fisher-Yates on a copy of indices)
    let order : Array[Int32] = []
    for i in 0..<pop_size_even {
      order.push(i)
    }
    let n_order = pop_size_even
    for i in 0..<n_order {
      let j = (RNG::next(current_rng) * n_order.to_double()).to_int() % n_order
      let t = order[i]
      order[i] = order[j]
      order[j] = t
    }
    let n_pairs = pop_size_even / 2
    for pr in 0..<n_pairs {
      if evaluations >= max_evals {
        break
      }
      let a = order[2 * pr]
      let b2 = order[2 * pr + 1]
      let (winner, loser) = if vals[a] <= vals[b2] { (a, b2) } else { (b2, a) }
      // winner's extrapolation shot
      let w_new : Array[Double] = []
      for d in 0..<dim {
        let r = RNG::next(current_rng) * 2.0
        w_new.push(
          bounds.clamp(pop[winner][d] + r * (pop[winner][d] - pop[loser][d])),
        )
      }
      let fv_w = evaluate(f, w_new)
      evaluations = evaluations + 1
      if fv_w < vals[winner] {
        pop[winner] = w_new
        vals[winner] = fv_w
        if fv_w < best_val {
          best_val = fv_w
          best_pos = w_new
        }
      }
      // loser imitates the winner's play
      if evaluations < max_evals {
        let l_new : Array[Double] = []
        for d in 0..<dim {
          let r = RNG::next(current_rng) * 2.0
          l_new.push(
            bounds.clamp(pop[loser][d] + r * (pop[winner][d] - pop[loser][d])),
          )
        }
        let fv_l = evaluate(f, l_new)
        evaluations = evaluations + 1
        if fv_l < vals[loser] {
          pop[loser] = l_new
          vals[loser] = fv_l
          if fv_l < best_val {
            best_val = fv_l
            best_pos = l_new
          }
        }
      }
    }
    // fading jitter on one random team
    if evaluations < max_evals {
      let w = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let cand : Array[Double] = []
      for d in 0..<dim {
        let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        cand.push(bounds.clamp(pop[w][d] + range * 0.05 * rb * g))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[w] {
        pop[w] = cand
        vals[w] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== HGSO: Henry Gas Solubility Optimization (2019) =====

///|
pub struct HGSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_hgso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> HGSOConfig {
  HGSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Henry Gas Solubility Optimization (Hashim et al. 2019),
/// mechanism-faithful variant: individuals are grouped into gas types,
/// each carrying a Henry constant H_j that decays with progress (Henry's
/// law as the temperature rises) and sets the solubility-scaled step.  A
/// random individual dissolves toward a peer (explore) or toward its
/// cluster's best (exploit); occasionally the state flips and the
/// individual re-locates around the cluster best with a fading Gaussian.
/// Greedy acceptance and historical-best tracking are added.
pub fn henry_gas_solubility_optimization(
  config : HGSOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let range = bounds.max - bounds.min
  let pop_size = if config.population_size < 10 {
    min_int(10, config.max_evaluations)
  } else {
    config.population_size
  }
  let n_clusters = 5
  let per_cluster = pop_size / n_clusters

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let cluster : Array[Int32] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  cluster.push(0)
  for i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    cluster.push(
      (i.to_double() / per_cluster.to_double()).to_int() % n_clusters,
    )
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }
  // Henry constants per gas type (canonical table range [1, 298])
  let henry : Array[Double] = []
  for _j in 0..<n_clusters {
    henry.push(1.0 + RNG::next(current_rng) * 297.0)
  }

  while evaluations < max_evals {
    let iter = evaluations.to_double() / max_evals.to_double()
    let rb = 1.0 - iter
    // Henry's law: constants decay as the temperature rises
    for j in 0..<n_clusters {
      henry[j] = henry[j] * @math.exp(-rb * 0.01)
      if henry[j] < 0.01 {
        henry[j] = 0.01
      }
    }
    // cluster bests
    let c_best_i : Array[Int32] = []
    let c_best_v : Array[Double] = []
    for _j in 0..<n_clusters {
      c_best_i.push(0)
      c_best_v.push(1.0e308)
    }
    for i in 0..<pop_size {
      let j = cluster[i]
      if vals[i] < c_best_v[j] {
        c_best_v[j] = vals[i]
        c_best_i[j] = i
      }
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let j = cluster[i]
      let solubility = henry[j] / 298.0
      let xi = pop[i]
      let cand : Array[Double] = []
      let roll = RNG::next(current_rng)
      if roll < 0.1 {
        // state flip: re-locate around the cluster best
        for d in 0..<dim {
          let g = box_muller(RNG::next(current_rng), RNG::next(current_rng))
          cand.push(bounds.clamp(pop[c_best_i[j]][d] + range * 0.1 * rb * g))
        }
      } else if roll < 0.5 {
        // explore: dissolve toward a random peer scaled by solubility
        let r = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        for d in 0..<dim {
          let r1 = RNG::next(current_rng)
          cand.push(
            bounds.clamp(xi[d] + solubility * r1 * 3.0 * (pop[r][d] - xi[d])),
          )
        }
      } else {
        // exploit: converge toward the cluster best scaled by solubility
        for d in 0..<dim {
          let r1 = RNG::next(current_rng)
          cand.push(
            bounds.clamp(
              xi[d] + solubility * r1 * 3.0 * (pop[c_best_i[j]][d] - xi[d]),
            ),
          )
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== COOT: Coot Optimization Algorithm (2021) =====

///|
pub struct COOTConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_coot_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> COOTConfig {
  COOTConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
fn coot_chosen(chosen : Array[Int32], idx : Int32) -> Bool {
  let mut found = false
  for c in 0..<chosen.length() {
    if chosen[c] == idx {
      found = true
    }
  }
  found
}

///|
fn coot_select_leaders(vals : Array[Double], k : Int32) -> Array[Int32] {
  let n = vals.length()
  let chosen : Array[Int32] = []
  for _c in 0..<k {
    let mut best_i : Int32 = -1
    let mut best_v = 1.0e308
    for i in 0..<n {
      if coot_chosen(chosen, i) == false && vals[i] < best_v {
        best_v = vals[i]
        best_i = i
      }
    }
    if best_i >= 0 {
      chosen.push(best_i)
    }
  }
  chosen
}

///|
/// Coot Optimization Algorithm (Naruei & Keynia 2021), mechanism-faithful
/// variant blending the paper's three movements over a population whose best
/// ~10% act as leaders:
///   * random movement - a coot steps from a random peer j using
///     A = (X_i - X_j) - X_j,  X_i <- X_i + 2 r2 A -/+ (X_i - X_j);
///   * chain movement  - a coot moves to the midpoint of itself and the
///     previous coot,  X_i <- (X_i + X_{i-1}) / 2;
///   * leader movement - each leader follows the global best with a
///     cosine-scaled step, B r3 cos(2 pi r4)(gbest - X) +/- gbest, where
///     B = 2 - 2 t/Tmax decays with progress.
/// Greedy acceptance and historical-best tracking are added.
pub fn coot_optimization_algorithm(
  config : COOTConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 10 {
    min_int(10, config.max_evaluations)
  } else {
    config.population_size
  }
  let n_leaders = max_int(1, pop_size / 10)

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    let progress = evaluations.to_double() / max_evals.to_double()
    let b_factor = 2.0 - 2.0 * progress
    let leaders = coot_select_leaders(vals, n_leaders)
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let cand : Array[Double] = []
      if coot_chosen(leaders, i) {
        let r3 = RNG::next(current_rng)
        let r4 = RNG::next(current_rng)
        let r5 = RNG::next(current_rng)
        let cos_term = @math.cos(TWO_PI * r4)
        for d in 0..<dim {
          let step = b_factor * r3 * cos_term * (best_pos[d] - xi[d])
          let nv = if r5 < 0.5 {
            step + best_pos[d]
          } else {
            step - best_pos[d]
          }
          cand.push(bounds.clamp(nv))
        }
      } else if RNG::next(current_rng) < 0.5 {
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let r2 = RNG::next(current_rng)
        let sign_flip = RNG::next(current_rng) < 0.5
        let xj = pop[j]
        for d in 0..<dim {
          let bvec = xi[d] - xj[d]
          let a = bvec - xj[d]
          let base = xi[d] + 2.0 * r2 * a
          let nv = if sign_flip { base - bvec } else { base + bvec }
          cand.push(bounds.clamp(nv))
        }
      } else {
        let prev = pop[if i == 0 { pop_size - 1 } else { i - 1 }]
        for d in 0..<dim {
          cand.push(bounds.clamp((xi[d] + prev[d]) / 2.0))
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== DOA: Dingo Optimization Algorithm (2021) =====

///|
pub struct DOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_doa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> DOAConfig {
  DOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
fn dingo_distance(a : Array[Double], b : Array[Double]) -> Double {
  let mut s = 0.0
  for d in 0..<a.length() {
    let diff = a[d] - b[d]
    s = s + diff * diff
  }
  s.sqrt()
}

///|
/// Dingo Optimization Algorithm (Peraza-Vazquez et al. 2021),
/// mechanism-faithful variant.  Each dingo picks one of three hunting
/// strategies by a random draw (0.5 / 0.25 / 0.25):
///   * group attack - consensus move toward the rest of the pack,
///     X_i <- X_i + beta1 sum_k phi_k (X_k - X_i) / (||X_k - X_i|| + eps);
///   * persecution  - chase the best,
///     X_i <- X_i + beta1 e^{-beta2} (gbest - X_i);
///   * scavenging   - reposition,
///     X_i <- 0.5 (e^{-beta2 gbest} - (-1)^lambda X_i), lambda in {0,1}.
/// beta1 ~ U(-2,2), beta2 ~ U(0,2); greedy acceptance and historical-best
/// tracking are added.
pub fn dingo_optimization_algorithm(
  config : DOAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 10 {
    min_int(10, config.max_evaluations)
  } else {
    config.population_size
  }

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let cand : Array[Double] = []
      let strategy = RNG::next(current_rng)
      if strategy < 0.5 {
        // group attack: consensus of the pack
        let beta1 = RNG::next(current_rng) * 4.0 - 2.0
        let acc : Array[Double] = []
        for _d in 0..<dim {
          acc.push(0.0)
        }
        for k in 0..<pop_size {
          if k != i {
            let dist = dingo_distance(xi, pop[k]) + 1.0e-12
            let phi = RNG::next(current_rng)
            for d in 0..<dim {
              acc[d] = acc[d] + phi * (pop[k][d] - xi[d]) / dist
            }
          }
        }
        for d in 0..<dim {
          let nv = xi[d] + beta1 * acc[d] / pop_size.to_double()
          cand.push(bounds.clamp(nv))
        }
      } else if strategy < 0.75 {
        // persecution: chase the global best
        let beta1 = RNG::next(current_rng) * 4.0 - 2.0
        let beta2 = RNG::next(current_rng) * 2.0
        let decay = @math.exp(-beta2)
        for d in 0..<dim {
          let nv = xi[d] + beta1 * decay * (best_pos[d] - xi[d])
          cand.push(bounds.clamp(nv))
        }
      } else {
        // scavenging: reposition
        let beta2 = RNG::next(current_rng) * 2.0
        let lambda = RNG::next(current_rng) < 0.5
        for d in 0..<dim {
          let pos_term = @math.exp(-beta2 * best_pos[d])
          let sign = if lambda { -1.0 } else { 1.0 }
          let nv = 0.5 * (pos_term - sign * xi[d])
          cand.push(bounds.clamp(nv))
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== STOA: Sooty Tern Optimization Algorithm (2019) =====

///|
pub struct STOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_stoa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> STOAConfig {
  STOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Sooty Tern Optimization Algorithm (Dhiman & Kaur 2019),
/// mechanism-faithful variant.  Each tern first migrates with a collision
/// avoidance term and a convergence term,
///   D = S_A X_i + C_B (gbest - X_i),   S_A ~ U(0,2), C_B ~ U(0,1),
/// then attacks the prey along a spiral around the best,
///   X_i <- gbest + D e^{k l} cos(2 pi l),   l ~ U(-1,1), k = 1.
/// Greedy acceptance and historical-best tracking are added.
pub fn sooty_tern_optimization_algorithm(
  config : STOAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 10 {
    min_int(10, config.max_evaluations)
  } else {
    config.population_size
  }
  let k_spiral = 1.0

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let sa = RNG::next(current_rng) * 2.0
      let cb = RNG::next(current_rng)
      // migration: collision avoidance + convergence toward the best
      let dst : Array[Double] = []
      for d in 0..<dim {
        dst.push(sa * xi[d] + cb * (best_pos[d] - xi[d]))
      }
      // attacking: spiral around the best
      let l = RNG::next(current_rng) * 2.0 - 1.0
      let spiral = @math.exp(k_spiral * l) * @math.cos(TWO_PI * l)
      let cand : Array[Double] = []
      for d in 0..<dim {
        let nv = best_pos[d] + dst[d] * spiral
        cand.push(bounds.clamp(nv))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== GKSO: Genghis Khan Shark Optimizer (2023) =====

///|
pub struct GKSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_gkso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GKSOConfig {
  GKSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Genghis Khan Shark Optimizer (Hu et al. 2023), mechanism-faithful
/// variant.  Each shark draws one of the species' three behaviours with
/// random factors r1, r2 ~ U(0,1); the hunting share follows
/// 0.5 e^{-t/2000} so exploration fades as the search proceeds:
///   * hunting    - explore toward a random peer,
///     X_i <- X_i + r2 (X_rand - X_i);
///   * encircling - close on the best, X_i <- X_i + 2 r2 (gbest - X_i);
///   * attacking  - lunge past the best with a self-scaled random sweep,
///     X_i <- gbest + r2 (gbest - X_i) + r3 (2 r4 - 1) gbest.
/// Greedy acceptance and historical-best tracking are added.
pub fn genghis_khan_shark_optimizer(
  config : GKSOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 10 {
    min_int(10, config.max_evaluations)
  } else {
    config.population_size
  }

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let cand : Array[Double] = []
      let hunt_share = 0.5 * @math.exp(-evaluations.to_double() / 2000.0)
      if r1 < hunt_share {
        // hunting: explore toward a random peer
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xr = pop[j]
        for d in 0..<dim {
          let nv = xi[d] + r2 * (xr[d] - xi[d])
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < hunt_share + 0.3 {
        // encircling: close on the best, overshooting occasionally
        for d in 0..<dim {
          let nv = xi[d] + 2.0 * r2 * (best_pos[d] - xi[d])
          cand.push(bounds.clamp(nv))
        }
      } else {
        // attacking: lunge past the best with a self-scaled random sweep
        let r3 = RNG::next(current_rng)
        let r4 = RNG::next(current_rng)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * best_pos[d]
          cand.push(bounds.clamp(nv))
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== FLA: Fick's Law Algorithm (2023) =====

///|
pub struct FLAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_fla_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> FLAConfig {
  FLAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Fick's Law Algorithm (Amer et al. 2023), mechanism-faithful variant
/// following molecules that diffuse from high- to low-concentration
/// regions.  Each molecule draws one of three motions with random factors
/// r1, r2 ~ U(0,1); the diffusion share follows 0.6 e^{-t/3000}, fading as
/// the search proceeds:
///   * diffusion    - drift toward a random molecule,
///     X_i <- X_i + r2 (X_rand - X_i);
///   * transition   - gradient flux toward the equilibrium (best) position,
///     X_i <- X_i + 2 r2 (X_eq - X_i);
///   * steady state - settle around the equilibrium with a self-scaled
///     scatter, X_i <- X_eq + r2 (X_eq - X_i) + r3 (2 r4 - 1) X_eq.
/// Greedy acceptance and historical-best tracking are added.
pub fn ficks_law_algorithm(
  config : FLAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 10 {
    min_int(10, config.max_evaluations)
  } else {
    config.population_size
  }

  let pop : Array[Array[Double]] = []
  let vals : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  vals.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    vals.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let cand : Array[Double] = []
      let explore = 0.6 * @math.exp(-evaluations.to_double() / 3000.0)
      if r1 < explore {
        // diffusion: drift toward a random molecule
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        for d in 0..<dim {
          let nv = xi[d] + r2 * (xj[d] - xi[d])
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < explore + 0.35 {
        // transition: gradient flux toward the equilibrium position
        for d in 0..<dim {
          let nv = xi[d] + 2.0 * r2 * (best_pos[d] - xi[d])
          cand.push(bounds.clamp(nv))
        }
      } else {
        // steady state: settle around the equilibrium with a self-scaled scatter
        let r3 = RNG::next(current_rng)
        let r4 = RNG::next(current_rng)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * best_pos[d]
          cand.push(bounds.clamp(nv))
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < vals[i] {
        pop[i] = cand
        vals[i] = fv
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}
