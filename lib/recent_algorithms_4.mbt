// ===== APO: Artificial Physics Optimization =====

///|
pub struct APOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_apo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> APOConfig {
  APOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Artificial Physics Optimization, mechanism-faithful variant of particle
/// motion under mutual gravitation.  A physics factor apf = e^{-t/2500} decays
/// as evaluations are spent:
///   * attraction (r1 < 0.22 apf) - gravitational attraction, differential move,
///     X_i <- X_i + r2 (X_p1 - X_p2) + r3 (2 r4 - 1) range apf 0.11;
///   * inertia    (r1 < 0.22 apf + 0.47) - inertial motion, apf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range apf^2;
///   * centre     (rest) - move toward the centre of mass (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range apf 0.05.
/// Particles move unconditionally while the centre of mass (global best) is
/// tracked separately (this keeps the swarm from collapsing prematurely).
pub fn artificial_physics_optimization(
  config : APOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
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
      // physics factor apf decays 1 -> 0 as evaluations are spent
      let apf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < apf * 0.22 {
        // attraction: gravitational attraction, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * apf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < apf * 0.22 + 0.47 {
        // inertia: inertial motion
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * apf * apf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // centre: move toward the centre of mass (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * apf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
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

// ===== HBO: Heap-Based Optimizer (2022) =====

///|
pub struct HBOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_hbo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> HBOConfig {
  HBOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Heap-Based Optimizer (2022), mechanism-faithful variant inspired by the
/// corporate rank hierarchy.  The population is kept heap-ordered so that
/// index 0 is the best member; the supervisor of i is (i-1)/2 and the
/// grand-supervisor is (i-3)/4.  A hierarchy factor hbf = e^{-t/2500} decays as
/// evaluations are spent:
///   * hierarchy (r1 < 0.41 hbf) - differential move toward both the supervisor
///     and the grand-supervisor,
///     X_i <- X_i + r2 (X_sup - X_i) + r3 (X_gsup - X_i) + r4 (2 r5 - 1) range hbf 0.13;
///   * refine (r1 < 0.41 hbf + 0.38) - fine local step,
///     X_i <- X_i + r2 (2 r5 - 1) range hbf^2;
///   * root (rest) - contract toward the heap root (global best),
///     X_i <- X_root + r2 (X_i - X_root) + r3 (2 r5 - 1) range hbf 0.06.
/// After every sweep the population is re-heaped by fitness.
pub fn heap_based_optimizer(
  config : HBOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // re-heap: index order by fitness so index 0 is best
    let order = sort_indices(fits)
    let tmp_pop : Array[Array[Double]] = []
    let tmp_fit : Array[Double] = []
    for i in 0..<pop_size {
      tmp_pop.push(pop[order[i]])
      tmp_fit.push(fits[order[i]])
    }
    for i in 0..<pop_size {
      pop[i] = tmp_pop[i]
      fits[i] = tmp_fit[i]
    }
    best_pos = pop[0]
    best_val = fits[0]

    for i in 1..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let sup = pop[(i - 1) / 2]
      let gsup = if i >= 3 { pop[(i - 3) / 4] } else { pop[0] }
      // hierarchy factor hbf decays 1 -> 0 as evaluations are spent
      let hbf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let r5 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < hbf * 0.41 {
        // hierarchy: move toward supervisor and grand-supervisor
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (sup[d] - xi[d]) +
            r3 * (gsup[d] - xi[d]) +
            r4 * (2.0 * r5 - 1.0) * span * hbf * 0.13
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < hbf * 0.41 + 0.38 {
        // refine: fine local step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r5 - 1.0) * span * hbf * hbf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // root: contract toward the heap root (global best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r5 - 1.0) * span * hbf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== SAO: Snow Ablation Optimizer (2023) =====

///|
pub struct SAOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sao_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SAOConfig {
  SAOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Snow Ablation Optimizer (2023), mechanism-faithful variant of the snow
/// ablation process.  An ablation factor saf = e^{-t/2500} decays as evaluations
/// are spent:
///   * sublimation (r1 < 0.33 saf) - differential drift exploration,
///     X_i <- X_i + r2 (X_p1 - X_p2) + r3 (2 r4 - 1) range saf 0.11;
///   * melting (r1 < 0.33 saf + 0.37) - fine move toward the population mean,
///     X_i <- X_i + r2 saf (X_mean - X_i) + r3 (2 r4 - 1) range saf^2;
///   * avalanche (rest) - pack and settle toward the global best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range saf 0.07.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn snow_ablation_optimizer(
  config : SAOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // population mean (target of the melting behaviour)
    let avg : Array[Double] = []
    for d in 0..<dim {
      let mut s = 0.0
      for i in 0..<pop_size {
        s = s + pop[i][d]
      }
      avg.push(s / pop_size.to_double())
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // ablation factor saf decays 1 -> 0 as evaluations are spent
      let saf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < saf * 0.33 {
        // sublimation: differential drift exploration
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * saf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < saf * 0.33 + 0.37 {
        // melting: fine move toward the population mean
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * saf * (avg[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * saf * saf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // avalanche: pack and settle toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * saf * 0.07
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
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

// ===== BRO: Battle Royale Optimization (2021) =====

///|
pub struct BROConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_bro_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BROConfig {
  BROConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Battle Royale Optimization (2021), mechanism-faithful variant of the
/// battle-royale game metaphor.  Each individual accumulates damage whenever it
/// fails to beat its own previous fitness:
///   * shoot (damage[i] < max_damage) - differential move toward the global
///     best, X_i <- X_i + r1 (X_best - X_i) + r2 (2 r3 - 1) range brf 0.10;
///   * respawn (damage[i] reaches max_damage) - a badly hurt individual is
///     randomly relocated in the search space and its damage is reset.
/// Whenever a candidate improves a member's own fitness its damage counter
/// resets; the global best is tracked separately.  brf = e^{-t/2500} slows the
/// shot step as evaluations are spent.
pub fn battle_royale_optimization(
  config : BROConfig,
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
  let span = bounds.max - bounds.min
  let max_damage : Int32 = 3

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let damage : Array[Int32] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  damage.push(0)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    damage.push(0)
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
      let brf = @math.exp(-evaluations.to_double() / 2500.0)
      let cand : Array[Double] = []
      if damage[i] >= max_damage {
        // respawn: badly hurt individual relocates randomly
        for _d in 0..<dim {
          cand.push(bounds.min + RNG::next(current_rng) * span)
        }
        damage[i] = 0
      } else {
        // shoot: differential move toward the region best
        let xi = pop[i]
        let r1 = RNG::next(current_rng)
        let r2 = RNG::next(current_rng)
        for d in 0..<dim {
          let nv = xi[d] +
            r1 * (best_pos[d] - xi[d]) +
            r2 * (2.0 * RNG::next(current_rng) - 1.0) * span * brf * 0.10
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < fits[i] {
        fits[i] = fv
        damage[i] = 0
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      } else {
        damage[i] = damage[i] + 1
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== EFO: Electromagnetic Field Optimization (2016) =====

///|
pub struct EFOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_efo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> EFOConfig {
  EFOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Electromagnetic Field Optimization (2016), mechanism-faithful variant of
/// charged particles moving under an electromagnetic field.  Members are ranked
/// each sweep: the best 10% form the positive pole and the worst 10% the
/// negative pole.  An electromagnetic factor emf = e^{-t/2500} decays as
/// evaluations are spent:
///   * field (r1 < 0.36 emf) - a particle is attracted to a positive pole and
///     repelled from a negative pole simultaneously,
///     X_i <- X_i + r2 (X_pos - X_i) + r3 (X_i - X_neg) + r4 (2 r5 - 1) range emf 0.12;
///   * refine (r1 < 0.36 emf + 0.40) - fine local step,
///     X_i <- X_i + r2 (2 r3 - 1) range emf^2;
///   * balance (rest) - settle toward the global best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range emf 0.07.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn electromagnetic_field_optimization(
  config : EFOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // rank members: best 10% -> positive pole, worst 10% -> negative pole
    let order = sort_indices(fits)
    let n_pole = if pop_size / 10 < 1 { 1 } else { pop_size / 10 }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // electromagnetic field factor emf decays 1 -> 0 as evaluations are spent
      let emf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < emf * 0.36 {
        // field: attraction to a positive pole, repulsion from a negative pole
        let p_idx = order[(RNG::next(current_rng) * n_pole.to_double()).to_int() %
          n_pole]
        let n_idx = order[pop_size -
          1 -
          (RNG::next(current_rng) * n_pole.to_double()).to_int() % n_pole]
        let xp = pop[p_idx]
        let xn = pop[n_idx]
        let r2 = RNG::next(current_rng)
        let r3 = RNG::next(current_rng)
        let r4 = RNG::next(current_rng)
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xp[d] - xi[d]) +
            r3 * (xi[d] - xn[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * emf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < emf * 0.36 + 0.40 {
        // refine: fine local step
        let r2 = RNG::next(current_rng)
        let r3 = RNG::next(current_rng)
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * emf * emf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // balance: settle toward the global best
        let r2 = RNG::next(current_rng)
        let r3 = RNG::next(current_rng)
        let r4 = RNG::next(current_rng)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * emf * 0.07
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== GBMO: Gases Brownian Motion Optimization (2013) =====

///|
pub struct GBMOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_gbmo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GBMOConfig {
  GBMOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Gases Brownian Motion Optimization (2013), mechanism-faithful variant of
/// molecular motion in a gas.  A gas factor gbf = e^{-t/2500} decays as
/// evaluations are spent:
///   * Brownian motion (r1 < 0.34 gbf) - random molecular displacement,
///     X_i <- X_i + r2 (X_p1 - X_p2) + r3 (2 r4 - 1) range gbf 0.11;
///   * turbulent rotation (r1 < 0.34 gbf + 0.38) - the molecule swirls around a
///     randomly chosen reference molecule,
///     X_i <- X_i + r2 gbf (X_ref - X_i) + r3 (2 r4 - 1) range gbf^2;
///   * eddy collapse (rest) - settle toward the global best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range gbf 0.09.
/// Molecules move unconditionally while the global best is tracked separately.
pub fn gases_brownian_motion_optimization(
  config : GBMOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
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
      // gas factor gbf decays 1 -> 0 as evaluations are spent
      let gbf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < gbf * 0.34 {
        // Brownian motion: random molecular displacement (exploration)
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gbf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < gbf * 0.34 + 0.38 {
        // turbulent rotation: swirl around a random reference molecule
        let p = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xr = pop[p]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * gbf * (xr[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gbf * gbf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // eddy collapse: settle toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gbf * 0.09
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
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

// ===== DSA: Differential Search Algorithm (2012) =====

///|
pub struct DSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_dsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> DSAConfig {
  DSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Differential Search Algorithm (2012), mechanism-faithful variant of the
/// "super organism" migration model.  A search factor dsf = e^{-t/2500} decays
/// as evaluations are spent.  Members are the super organism leads the herd;
/// three migration types are chosen at random:
///   * Brownian migration (r1 < 0.30 dsf) - random step toward the super
///     organism (global best),
///     X_i <- X_i + r2 (X_best - X_i) + r3 (2 r4 - 1) range dsf 0.10;
///   * adaptive migration (r1 < 0.30 dsf + 0.42) - fine local step,
///     X_i <- X_i + r2 (2 r3 - 1) range dsf^2;
///   * extreme migration (rest) - extrapolate PAST the super organism,
///     X_i <- X_best + r2 (X_best - X_i) + r3 (2 r4 - 1) range dsf 0.08,
///     i.e. overshoot beyond the best instead of settling onto it.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn differential_search_algorithm(
  config : DSAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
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
      // search factor dsf decays 1 -> 0 as evaluations are spent
      let dsf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < dsf * 0.30 {
        // Brownian migration: random step toward the super organism (best)
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * dsf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < dsf * 0.30 + 0.42 {
        // adaptive migration: fine local step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * dsf * dsf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // extreme migration: extrapolate beyond the super organism
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * dsf * 0.08
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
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

// ===== GSK: Gaining-Sharing Knowledge (2019) =====

///|
pub struct GSKConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_gsk_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GSKConfig {
  GSKConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Gaining-Sharing Knowledge based algorithm (2019), mechanism-faithful
/// variant.  A knowledge factor ksf = e^{-t/2500} decays as evaluations are
/// spent.  Each member either gains knowledge from a better peer (chosen by a
/// tournament) while sharing it with a worse one, refines locally, or settles
/// toward the global best:
///   * junior gaining-sharing (r1 < 0.32 ksf) - learn from a tournament-best
///     peer and share knowledge with a random worse peer,
///     X_i <- X_i + r2 (X_peer - X_i) + r3 (X_i - X_worse) + r4 (2 r5 - 1) range ksf 0.10;
///   * refine (r1 < 0.32 ksf + 0.42) - fine local step,
///     X_i <- X_i + r2 (2 r3 - 1) range ksf^2;
///   * settle (rest) - contract toward the global best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range ksf 0.07.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn gaining_sharing_knowledge(
  config : GSKConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // knowledge factor ksf decays 1 -> 0 as evaluations are spent
      let ksf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < ksf * 0.32 {
        // junior gaining-sharing: learn from a better peer, teach a worse one
        let a = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let b = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let c = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let ab = if fits[a] <= fits[b] { a } else { b }
        let peer = if fits[ab] <= fits[c] { ab } else { c }
        let w = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[peer]
        let xw = pop[w]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xp[d] - xi[d]) +
            r3 * (xi[d] - xw[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * ksf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < ksf * 0.32 + 0.42 {
        // refine: fine local step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * ksf * ksf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ksf * 0.07
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== ALNS: Adaptive Large Neighborhood Search (2010) =====

///|
pub struct ALNSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_alns_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ALNSConfig {
  ALNSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Adaptive Large Neighborhood Search (2010), mechanism-faithful variant for
/// continuous domains.  Four destroy-repair operators compete; each member
/// picks one by roulette selection on adaptive weights w = [w0, w1, w2, w3]:
///   * 0 random relocation  - a large destroy that resamples the whole vector;
///   * 1 local perturbation - a small destroy,
///     X_i <- X_i + r (2 r - 1) range alnsF 0.10;
///   * 2 greedy repair      - move toward the global best;
///   * 3 peer repair        - move toward a random peer.
/// An operator that improves a member's own fitness earns a score; after each
/// sweep the weights are smoothed toward the observed success rate,
/// w_k <- 0.7 w_k + 0.3 (score_k / count_k), clipped to [0.1, 2.0].
/// alnsF = e^{-t/2500}; the global best is tracked separately.
pub fn adaptive_large_neighborhood_search(
  config : ALNSConfig,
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
  let span = bounds.max - bounds.min
  let n_ops = 4

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let weights : Array[Double] = [1.0, 1.0, 1.0, 1.0]
  let scores : Array[Double] = [0.0, 0.0, 0.0, 0.0]
  let counts : Array[Double] = [0.0, 0.0, 0.0, 0.0]

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let old_fit = fits[i]
      // alnsF decays 1 -> 0 as evaluations are spent
      let alnsF = @math.exp(-evaluations.to_double() / 2500.0)
      // roulette selection of a destroy-repair operator
      let total = weights[0] + weights[1] + weights[2] + weights[3]
      let r = RNG::next(current_rng) * total
      let mut op = 0
      let mut acc = weights[0]
      while op < n_ops - 1 && r > acc {
        op = op + 1
        acc = acc + weights[op]
      }
      let cand : Array[Double] = []
      if op == 0 {
        // large destroy: random relocation
        for _d in 0..<dim {
          cand.push(bounds.min + RNG::next(current_rng) * span)
        }
      } else if op == 1 {
        // small destroy: local perturbation
        let r1 = RNG::next(current_rng)
        let r2 = RNG::next(current_rng)
        for d in 0..<dim {
          let nv = xi[d] + r1 * (2.0 * r2 - 1.0) * span * alnsF * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if op == 2 {
        // greedy repair: move toward the global best
        let r1 = RNG::next(current_rng)
        let r2 = RNG::next(current_rng)
        for d in 0..<dim {
          let nv = xi[d] +
            r1 * (best_pos[d] - xi[d]) +
            r2 * (2.0 * RNG::next(current_rng) - 1.0) * span * alnsF * 0.07
          cand.push(bounds.clamp(nv))
        }
      } else {
        // peer repair: move toward a random peer
        let p = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[p]
        let r1 = RNG::next(current_rng)
        let r2 = RNG::next(current_rng)
        for d in 0..<dim {
          let nv = xi[d] +
            r1 * (xp[d] - xi[d]) +
            r2 * (2.0 * RNG::next(current_rng) - 1.0) * span * alnsF * 0.08
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
      counts[op] = counts[op] + 1.0
      evaluations = evaluations + 1
      if fv < old_fit {
        scores[op] = scores[op] + 1.0
      }
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
    // adapt operator weights toward the observed success rate
    for k in 0..<n_ops {
      let rate = if counts[k] > 0.0 {
        scores[k] / counts[k]
      } else {
        weights[k]
      }
      weights[k] = max(0.1, min(2.0, 0.7 * weights[k] + 0.3 * rate))
      scores[k] = 0.0
      counts[k] = 0.0
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== SGO: Social Group Optimization (2016) =====

///|
pub struct SGOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sgo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SGOConfig {
  SGOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Social Group Optimization (2016), mechanism-faithful variant.  A social
/// factor sgf = e^{-t/2500} decays as evaluations are spent.  Members improve
/// through self-introspection and by learning from the group best / worst:
///   * improving phase (r1 < 0.30 sgf) - keep 20% of self (self-introspection)
///     and learn from the group best,
///     X_i <- 0.2 X_i + r2 (X_best - X_i) + r3 (2 r4 - 1) range sgf 0.10;
///   * acquiring phase (r1 < 0.30 sgf + 0.42) - learn from the best and retreat
///     from the worst,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_i - X_worst) + r4 (2 r5 - 1) range sgf^2;
///   * refine (rest) - settle toward the group best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range sgf 0.07.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn social_group_optimization(
  config : SGOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // worst member of the current group
    let order = sort_indices(fits)
    let worst_pos = pop[order[pop_size - 1]]
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // social factor sgf decays 1 -> 0 as evaluations are spent
      let sgf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < sgf * 0.30 {
        // improving phase: self-introspection (keep 20% of self) + learn from best
        for d in 0..<dim {
          let nv = 0.2 * xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sgf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < sgf * 0.30 + 0.42 {
        // acquiring phase: learn from the best, retreat from the worst
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (xi[d] - worst_pos[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * sgf * sgf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // refine: settle toward the group best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sgf * 0.07
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== ASO: Atom Search Optimization (2019) =====

///|
pub struct ASOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_aso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ASOConfig {
  ASOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Atom Search Optimization (2019), mechanism-faithful variant of the atomic
/// interaction model.  An atom factor asf = e^{-t/2500} decays as evaluations
/// are spent:
///   * attraction (r1 < 0.34 asf) - a Lennard-Jones-like pull toward a random
///     better atom (chosen by a pairwise tournament),
///     X_i <- X_i + r2 (X_better - X_i) + r3 (2 r4 - 1) range asf 0.10;
///   * repulsion (r1 < 0.34 asf + 0.40) - retreat from a random worse atom,
///     X_i <- X_i + r2 asf (X_i - X_worse) + r3 (2 r4 - 1) range asf^2;
///   * settle (rest) - drift toward the heaviest atom (global best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range asf 0.07.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn atom_search_optimization(
  config : ASOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // atom factor asf decays 1 -> 0 as evaluations are spent
      let asf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < asf * 0.34 {
        // attraction: pull toward a random better atom (pairwise tournament)
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let better = if fits[j] <= fits[k] { j } else { k }
        let xb = pop[better]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xb[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * asf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < asf * 0.34 + 0.40 {
        // repulsion: retreat from a random worse atom
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let worse = if fits[j] >= fits[k] { j } else { k }
        let xw = pop[worse]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * asf * (xi[d] - xw[d]) +
            r3 * (2.0 * r4 - 1.0) * span * asf * asf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle: drift toward the heaviest atom (global best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * asf * 0.07
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== BCMO: Balancing Composite Motion Optimization (2020) =====

///|
pub struct BCMOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_bcmo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BCMOConfig {
  BCMOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Balancing Composite Motion Optimization (2020), mechanism-faithful variant
/// built on a per-member momentum (its previous displacement) blended with a
/// motion term.  A balance factor bcf = e^{-t/2500} decays as evaluations are
/// spent; the momentum coefficient is 0.35.
///   * individual composite motion (r1 < 0.33 bcf) - momentum + a differential
///     exploration term,
///     X_i <- X_i + 0.35 D_i + r2 (X_p - X_q) + r3 (2 r4 - 1) range bcf 0.10;
///   * social composite motion (r1 < 0.33 bcf + 0.40) - momentum toward the
///     global best,
///     X_i <- X_i + 0.35 D_i + r2 (X_best - X_i) + r3 (2 r4 - 1) range bcf^2;
///   * balance refine (rest) - fine local step.
/// After each move the member's momentum D_i is set to the realised
/// displacement; the global best is tracked separately.
pub fn balancing_composite_motion_optimization(
  config : BCMOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let disp : Array[Array[Double]] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  let zero : Array[Double] = []
  for _d in 0..<dim {
    zero.push(0.0)
  }
  disp.push(zero)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    let z : Array[Double] = []
    for _d in 0..<dim {
      z.push(0.0)
    }
    disp.push(z)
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
      let di = disp[i]
      // balance factor bcf decays 1 -> 0 as evaluations are spent
      let bcf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < bcf * 0.33 {
        // individual composite motion: momentum + differential exploration
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            0.35 * di[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * bcf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < bcf * 0.33 + 0.40 {
        // social composite motion: momentum toward the global best
        for d in 0..<dim {
          let nv = xi[d] +
            0.35 * di[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * bcf * bcf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // balance refine: fine local step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * bcf * bcf
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      for d in 0..<dim {
        disp[i][d] = cand[d] - xi[d]
      }
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== MKE: Monkey King Evolution (2016) =====

///|
pub struct MKEConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_mke_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> MKEConfig {
  MKEConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Monkey King Evolution (2016), mechanism-faithful variant of the "kingdom
/// search" metaphor.  A king factor mkf = e^{-t/2500} decays as evaluations are
/// spent; the monkey king is the global best:
///   * territory exploration (r1 < 0.31 mkf) - differential move between two
///     monkeys,
///     X_i <- X_i + r2 (X_p - X_q) + r3 (2 r4 - 1) range mkf 0.10;
///   * restless wandering (r1 < 0.31 mkf + 0.41) - fine local jitter that keeps
///     the troop spread out, X_i <- X_i + r2 (2 r3 - 1) range mkf^2;
///   * submit (rest) - contract toward the monkey king,
///     X_i <- X_king + r2 (X_i - X_king) + r3 (2 r4 - 1) range mkf 0.07.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn monkey_king_evolution(
  config : MKEConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // king factor mkf decays 1 -> 0 as evaluations are spent
      let mkf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < mkf * 0.31 {
        // territory exploration: differential move between two monkeys
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * mkf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < mkf * 0.31 + 0.41 {
        // restless wandering: fine local jitter that preserves diversity
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * mkf * mkf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // submit: contract toward the monkey king
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * mkf * 0.07
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== RFO: Red Fox Optimization (2021) =====

///|
pub struct RFOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_rfo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> RFOConfig {
  RFOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Red Fox Optimization (2021), mechanism-faithful variant.  A fox factor
/// rff = e^{-t/2500} decays as evaluations are spent:
///   * hunting (r1 < 0.32 rff) - leap toward the best prey plus a differential
///     kick,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_p - X_q) + r4 (2 r5 - 1) range rff 0.08;
///   * territory patrol (r1 < 0.32 rff + 0.40) - fine jitter that keeps the
///     pack spread out, X_i <- X_i + r2 (2 r3 - 1) range rff^2;
///   * settle in the den (rest) - contract toward the best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range rff 0.07.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn red_fox_optimization(
  config : RFOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // fox factor rff decays 1 -> 0 as evaluations are spent
      let rff = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < rff * 0.32 {
        // hunting: leap toward the best prey plus a differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        let r5 = RNG::next(current_rng)
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (xj[d] - xk[d]) +
            r4 * (2.0 * r5 - 1.0) * span * rff * 0.08
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < rff * 0.32 + 0.40 {
        // territory patrol: fine jitter keeps the pack spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * rff * rff
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle in the den: contract toward the best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rff * 0.07
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== SAR: Search and Rescue Optimization (2019) =====

///|
pub struct SARConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sar_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SARConfig {
  SARConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Search and Rescue Optimization (2019), mechanism-faithful variant of a
/// rescue team's search.  Each rescuer keeps a personal "search memory" mem_i
/// (its own best visited position) which is refreshed whenever the rescuer
/// improves on it.  A rescue factor sarf = e^{-t/2500} decays as evaluations are
/// spent:
///   * individual search (r1 < 0.34 sarf) - move toward the personal search
///     memory,
///     X_i <- X_i + r2 (mem_i - X_i) + r3 (2 r4 - 1) range sarf 0.10;
///   * team patrol (r1 < 0.34 sarf + 0.40) - fine jitter that keeps the rescue
///     team spread out, X_i <- X_i + r2 (2 r3 - 1) range sarf^2;
///   * converge (rest) - contract toward the global best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range sarf 0.07.
/// The global best is tracked separately.
pub fn search_and_rescue_optimization(
  config : SARConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mem : Array[Array[Double]] = []
  let mem_val : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  mem.push(best_pos)
  mem_val.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    mem.push(p)
    mem_val.push(v)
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
      // rescue factor sarf decays 1 -> 0 as evaluations are spent
      let sarf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < sarf * 0.34 {
        // individual search: move toward the personal search memory plus a
        // differential kick for diversity
        let mi = mem[i]
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (mi[d] - xi[d]) +
            r3 * (xj[d] - xk[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * sarf * 0.08
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < sarf * 0.34 + 0.40 {
        // team patrol: fine jitter keeps the rescue team spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * sarf * sarf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // converge: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sarf * 0.07
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
      evaluations = evaluations + 1
      if fv < mem_val[i] {
        mem[i] = cand
        mem_val[i] = fv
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

// ===== ChSA: Chameleon Swarm Algorithm (2022) =====

///|
pub struct ChSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_chsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ChSAConfig {
  ChSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Chameleon Swarm Algorithm (2022), mechanism-faithful variant of a
/// chameleon's foraging.  A chameleon factor chf = e^{-t/2500} decays as
/// evaluations are spent:
///   * search prey (r1 < 0.32 chf) - accelerate toward a randomly chosen prey,
///     X_i <- X_i + r2 chf (X_prey - X_i) + r3 (2 r4 - 1) range chf 0.10;
///   * eye rotation (r1 < 0.32 chf + 0.40) - fine jitter that keeps the swarm
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range chf^2;
///   * tongue attack (rest) - snap toward the global best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range chf 0.07.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn chameleon_swarm_algorithm(
  config : ChSAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // chameleon factor chf decays 1 -> 0 as evaluations are spent
      let chf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < chf * 0.32 {
        // search prey: accelerate toward a randomly chosen prey
        let p = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[p]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * chf * (xp[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * chf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < chf * 0.32 + 0.40 {
        // eye rotation: fine jitter that keeps the swarm spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * chf * chf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // tongue attack: snap toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * chf * 0.07
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== RDA: Red Deer Algorithm (2020) =====

///|
pub struct RDAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_rda_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> RDAConfig {
  RDAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Red Deer Algorithm (2020), mechanism-faithful variant of red-deer rutting
/// behaviour.  A rut factor rdf = e^{-t/2500} decays as evaluations are spent:
///   * roaring (r1 < 0.33 rdf) - approach the better of two randomly chosen
///     stags (a pairwise contest),
///     X_i <- X_i + r2 (X_winner - X_i) + r3 (2 r4 - 1) range rdf 0.11;
///   * harem patrol (r1 < 0.33 rdf + 0.39) - fine jitter that keeps the herd
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range rdf^2;
///   * mating gather (rest) - contract toward the strongest stag (global best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range rdf 0.07.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn red_deer_algorithm(
  config : RDAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // rut factor rdf decays 1 -> 0 as evaluations are spent
      let rdf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < rdf * 0.33 {
        // roaring: approach the better of two stags, plus a differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let winner = if fits[j] <= fits[k] { j } else { k }
        let loser = if winner == j { k } else { j }
        let xw = pop[winner]
        let xl = pop[loser]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xw[d] - xi[d]) +
            r3 * (xw[d] - xl[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * rdf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < rdf * 0.33 + 0.39 {
        // harem patrol: fine jitter that keeps the herd spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * rdf * rdf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // mating gather: contract toward the strongest stag (global best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rdf * 0.07
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== SqSA: Squirrel Search Algorithm (2019) =====

///|
pub struct SqSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sqsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SqSAConfig {
  SqSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Squirrel Search Algorithm (2019), mechanism-faithful variant of squirrels
/// gliding among trees.  A squirrel factor sqf = e^{-t/2500} decays as
/// evaluations are spent:
///   * glide to the oak (r1 < 0.26 sqf) - approach the hickory/oak (global
///     best) with a differential kick taken from two random peers,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range sqf 0.15;
///   * foraging jitter (r1 < 0.26 sqf + 0.47) - fine step that keeps squirrels
///     spread across the trees, X_i <- X_i + r2 (2 r3 - 1) range sqf^2;
///   * predator encounter (rest) - with a fixed predator presence probability
///     (0.20) a squirrel is randomly repositioned to escape, otherwise it
///     gathers toward the oak (global best) with an exploratory jitter.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn squirrel_search_algorithm(
  config : SqSAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // squirrel factor sqf decays 1 -> 0 as evaluations are spent
      let sqf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < sqf * 0.26 {
        // glide to the oak: approach the global best, plus a differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * sqf * 0.15
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < sqf * 0.26 + 0.47 {
        // foraging jitter: fine step that keeps squirrels spread across trees
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * sqf * sqf
          cand.push(bounds.clamp(nv))
        }
      } else if RNG::next(current_rng) < 0.20 {
        // predator encounter: escape by random repositioning in the forest
        let escaped = random_solution(dim, bounds, current_rng)
        for d in 0..<dim {
          cand.push(escaped[d])
        }
      } else {
        // gather: contract toward the oak (global best) with a jitter
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sqf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Puma: Puma Optimizer (2024) =====

///|
pub struct PumaConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_puma_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> PumaConfig {
  PumaConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Puma Optimizer (2024), mechanism-faithful variant of puma hunting.
/// A puma factor pumf = e^{-t/2500} decays as evaluations are spent, and each
/// individual carries a fitness-adaptive step scale
/// w_i = 0.5 + (fit_i - fit_min) / (fit_max - fit_min) in [0.5, 1.5], so weaker
/// pumas roam further while stronger pumas converge gently:
///   * roam (r1 < 0.28 pumf) - drift toward a random peer with a differential
///     kick taken from two random peers,
///     X_i <- X_i + r2 (X_j - X_i) + r3 (X_j - X_k)
///            + r4 (2 r5 - 1) range pumf 0.12 w_i;
///   * stalk (r1 < 0.28 pumf + 0.45) - fine jitter that keeps the pride spread
///     out, X_i <- X_i + r2 (2 r3 - 1) range pumf^2;
///   * pounce (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range pumf 0.06 w_i.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn puma_optimizer(
  config : PumaConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // fitness range drives the adaptive step scale w_i
    let mut fit_min = fits[0]
    let mut fit_max = fits[0]
    for k in 1..<pop_size {
      if fits[k] < fit_min {
        fit_min = fits[k]
      }
      if fits[k] > fit_max {
        fit_max = fits[k]
      }
    }
    let fit_span = if fit_max - fit_min < 1.0e-12 {
      1.0e-12
    } else {
      fit_max - fit_min
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // puma factor pumf decays 1 -> 0 as evaluations are spent
      let pumf = @math.exp(-evaluations.to_double() / 2500.0)
      let wi = 0.5 + (fits[i] - fit_min) / fit_span
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < pumf * 0.28 {
        // roam: drift toward a random peer, plus a differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xi[d]) +
            r3 * (xj[d] - xk[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * pumf * 0.12 * wi
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < pumf * 0.28 + 0.45 {
        // stalk: fine jitter that keeps the pride spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * pumf * pumf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // pounce: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * pumf * 0.06 * wi
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== StMO: Starling Murmuration Optimizer (2022) =====

///|
pub struct StMOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_stmo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> StMOConfig {
  StMOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Starling Murmuration Optimizer (2022), mechanism-faithful variant of
/// starling flocking.  A starling factor stmf = e^{-t/2500} decays as
/// evaluations are spent, and the flock aligns to a *fitness-weighted
/// centroid* X_wc = sum_i w_i X_i / sum_i w_i with w_i = 1/(1+rel_fit_i) in
/// [0.5, 1] (better starlings pull the centroid harder):
///   * flock alignment (r1 < 0.30 stmf) - drift toward the weighted centroid
///     with a differential kick taken from two random peers,
///     X_i <- X_i + r2 (X_wc - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range stmf 0.11;
///   * wing jitter (r1 < 0.30 stmf + 0.44) - fine step that keeps the flock
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range stmf^2;
///   * settle (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range stmf 0.06.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn starling_murmuration_optimizer(
  config : StMOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // fitness-weighted centroid of the flock
    let mut fit_min = fits[0]
    let mut fit_max = fits[0]
    for k in 1..<pop_size {
      if fits[k] < fit_min {
        fit_min = fits[k]
      }
      if fits[k] > fit_max {
        fit_max = fits[k]
      }
    }
    let fit_span = if fit_max - fit_min < 1.0e-12 {
      1.0e-12
    } else {
      fit_max - fit_min
    }
    let weights : Array[Double] = []
    let mut wsum = 0.0
    for i in 0..<pop_size {
      let w = 1.0 / (1.0 + (fits[i] - fit_min) / fit_span)
      weights.push(w)
      wsum = wsum + w
    }
    let wc : Array[Double] = []
    for d in 0..<dim {
      let mut acc = 0.0
      for i in 0..<pop_size {
        acc = acc + weights[i] * pop[i][d]
      }
      wc.push(acc / wsum)
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // starling factor stmf decays 1 -> 0 as evaluations are spent
      let stmf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < stmf * 0.30 {
        // flock alignment: drift toward the weighted centroid + differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (wc[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * stmf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < stmf * 0.30 + 0.44 {
        // wing jitter: fine step that keeps the flock spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * stmf * stmf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * stmf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== SFOA: Swordfish Optimization Algorithm (2021) =====

///|
pub struct SFOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sfoa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SFOAConfig {
  SFOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Swordfish Optimization Algorithm (2021), mechanism-faithful variant of
/// swordfish predation.  A swordfish factor swf = e^{-t/2500} decays as
/// evaluations are spent, and the previous generation's champion position is
/// kept as `prev_best` so that the champion's one-generation displacement
/// (X_best - X_prev_best) can be ridden as a velocity direction:
///   * forward thrust (r1 < 0.35 swf) - chase the prey (global best) while
///     riding the champion's velocity, plus a jitter,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_best - X_prev_best)
///            + r4 (2 r5 - 1) range swf 0.12;
///   * surface patrol (r1 < 0.35 swf + 0.41) - fine step that keeps the school
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range swf^2;
///   * deep dive (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range swf 0.05.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn swordfish_optimization(
  config : SFOAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // previous generation's champion gives the velocity direction
    let prev_best = best_pos
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // swordfish factor swf decays 1 -> 0 as evaluations are spent
      let swf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < swf * 0.35 {
        // forward thrust: chase the prey (best) and ride the champion's velocity
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (best_pos[d] - prev_best[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * swf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < swf * 0.35 + 0.41 {
        // surface patrol: fine step that keeps the school spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * swf * swf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // deep dive: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * swf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== ABO: African Buffalo Optimization (2016) =====

///|
pub struct ABOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_abo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ABOConfig {
  ABOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// African Buffalo Optimization (2016), mechanism-faithful variant of buffalo
/// herd movement.  A buffalo factor abf = e^{-t/2500} decays as evaluations are
/// spent, and each buffalo combines two independent learning probabilities
/// toward the "waaa" signal (global best) and toward a random herd mate:
///   * herd migration (r1 < 0.32 abf) - move toward the global best and a
///     random mate, each weighted by its own learning probability,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_mate - X_i)
///            + r4 (2 r5 - 1) range abf 0.14;
///   * grazing jitter (r1 < 0.32 abf + 0.44) - fine step that keeps the herd
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range abf^2;
///   * settle (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range abf 0.06.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn african_buffalo_optimization(
  config : ABOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // buffalo factor abf decays 1 -> 0 as evaluations are spent
      let abf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < abf * 0.32 {
        // herd migration: weighted pull toward the best and a random mate
        let m = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xm = pop[m]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (xm[d] - xi[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * abf * 0.14
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < abf * 0.32 + 0.44 {
        // grazing jitter: fine step that keeps the herd spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * abf * abf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * abf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Gannet: Gannet Optimization Algorithm (2022) =====

///|
pub struct GannetConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_gannet_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GannetConfig {
  GannetConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Gannet Optimization Algorithm (2022), mechanism-faithful variant of gannet
/// diving.  A gannet factor gnf = e^{-t/2500} decays as evaluations are spent:
///   * V-shaped dive (r1 < 0.34 gnf) - plunge toward the prey (global best)
///     with a differential kick taken from two random peers,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range gnf 0.13;
///   * wing jitter (r1 < 0.34 gnf + 0.41) - fine step that keeps the flock
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range gnf^2;
///   * underwater catch (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range gnf 0.06.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn gannet_optimization(
  config : GannetConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // gannet factor gnf decays 1 -> 0 as evaluations are spent
      let gnf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < gnf * 0.34 {
        // V-shaped dive: plunge toward the prey (best) + differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * gnf * 0.13
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < gnf * 0.34 + 0.41 {
        // wing jitter: fine step that keeps the flock spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * gnf * gnf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // underwater catch: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gnf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Narwhal: Narwhal Optimizer (2024) =====

///|
pub struct NarwhalConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_narwhal_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> NarwhalConfig {
  NarwhalConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Narwhal Optimizer (2024), mechanism-faithful variant of a narwhal pod split
/// into two pods that periodically exchange their best tusk-bearer.  A narwhal
/// factor narf = e^{-t/2500} decays as evaluations are spent; each pod contracts
/// toward *its own* best rather than the global best, and every 20 generations
/// the two pods swap their best individuals (migration):
///   * tusk thrust (r1 < 0.33 narf) - dive toward the pod best with a
///     differential kick taken from two random pod mates,
///     X_i <- X_i + r2 (X_pod - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range narf 0.12;
///   * deep jitter (r1 < 0.33 narf + 0.41) - fine step that keeps the pod
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range narf^2;
///   * pod gather (rest) - contract toward the pod best,
///     X_pod + r2 (X_i - X_pod) + r3 (2 r4 - 1) range narf 0.06.
pub fn narwhal_optimizer(
  config : NarwhalConfig,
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
  let span = bounds.max - bounds.min
  let half = pop_size / 2

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let mut generations = 0
  while evaluations < max_evals {
    // pod (island) bests for this generation
    let mut b0 = 0
    for k in 0..<half {
      if fits[k] < fits[b0] {
        b0 = k
      }
    }
    let mut b1 = half
    for k in half..<pop_size {
      if fits[k] < fits[b1] {
        b1 = k
      }
    }
    let pod0 = pop[b0]
    let pod1 = pop[b1]
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let pod = if i < half { pod0 } else { pod1 }
      // narwhal factor narf decays 1 -> 0 as evaluations are spent
      let narf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < narf * 0.33 {
        // tusk thrust: dive toward the pod best + differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (pod[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * narf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < narf * 0.33 + 0.41 {
        // deep jitter: fine step that keeps the pod spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * narf * narf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // pod gather: contract toward the pod best
        for d in 0..<dim {
          let nv = pod[d] +
            r2 * (xi[d] - pod[d]) +
            r3 * (2.0 * r4 - 1.0) * span * narf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
      evaluations = evaluations + 1
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
    generations = generations + 1
    if generations % 20 == 0 {
      // migration: swap the best tusk-bearers of the two pods
      let mut m0 = 0
      for k in 0..<half {
        if fits[k] < fits[m0] {
          m0 = k
        }
      }
      let mut m1 = half
      for k in half..<pop_size {
        if fits[k] < fits[m1] {
          m1 = k
        }
      }
      let tmp_pos = pop[m0]
      let tmp_fit = fits[m0]
      pop[m0] = pop[m1]
      fits[m0] = fits[m1]
      pop[m1] = tmp_pos
      fits[m1] = tmp_fit
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== Serval: Serval Optimization Algorithm (2022) =====

///|
pub struct ServalConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_serval_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ServalConfig {
  ServalConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Serval Optimization Algorithm (2022), mechanism-faithful variant of serval
/// ambush hunting.  A serval factor svf = e^{-t/2500} decays as evaluations are
/// spent, and a shared archive of the most recent champions (up to 5) is kept
/// so a hunting serval may pounce toward a *past* champion and not only the
/// current one:
///   * pounce (r1 < 0.32 svf) - leap toward a random archived champion with a
///     differential kick taken from two random peers,
///     X_i <- X_i + r2 (X_champ - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range svf 0.12;
///   * stalk (r1 < 0.32 svf + 0.42) - fine jitter that keeps the pride spread
///     out, X_i <- X_i + r2 (2 r3 - 1) range svf^2;
///   * ambush (rest) - contract toward the current global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range svf 0.06.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn serval_optimization(
  config : ServalConfig,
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
  let span = bounds.max - bounds.min
  let elite_cap = 5

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let elite : Array[Array[Double]] = []
  let mut elite_n = 0
  let mut elite_slot = 0
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // serval factor svf decays 1 -> 0 as evaluations are spent
      let svf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < svf * 0.32 {
        // pounce toward a past champion from the archive + differential kick
        let tgt = if elite_n > 0 {
          elite[(RNG::next(current_rng) * elite_n.to_double()).to_int() %
          elite_n]
        } else {
          best_pos
        }
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (tgt[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * svf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < svf * 0.32 + 0.42 {
        // stalk: fine jitter that keeps the pride spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * svf * svf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // ambush: contract toward the current global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * svf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
      evaluations = evaluations + 1
      if fv < best_val {
        // archive the displaced champion before adopting the new one
        if elite_n < elite_cap {
          elite.push(best_pos)
          elite_n = elite_n + 1
        } else {
          elite[elite_slot] = best_pos
          elite_slot = (elite_slot + 1) % elite_cap
        }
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

// ===== ChSO: Chicken Swarm Optimization (2014) =====

///|
pub struct ChSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_chso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ChSOConfig {
  ChSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Chicken Swarm Optimization (2014), mechanism-faithful variant of a chicken
/// flock with three roles and a mother-child bond.  Every 10 generations the
/// flock is sorted by fitness and roles are reassigned: the best `rooster_cnt`
/// become roosters, the worst `chick_cnt` become chicks, the rest are hens;
/// hens are grouped round-robin under roosters and chicks under hens.  A
/// chicken factor csf = e^{-t/2500} decays as evaluations are spent:
///   * rooster - drift toward a random other rooster with a shrinking jitter;
///   * hen - follow her group rooster plus a random flock mate;
///   * chick - follow her mother hen with a random stretch factor in [0, 2].
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn chicken_swarm_optimization(
  config : ChSOConfig,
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
  let span = bounds.max - bounds.min
  let rooster_cnt = 3
  let chick_cnt = pop_size / 4
  let hen_cnt = pop_size - rooster_cnt - chick_cnt

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let mut role_order : Array[Int32] = []
  let mut generations = 0
  while evaluations < max_evals {
    if generations % 10 == 0 {
      // reassign roles: best -> roosters, worst -> chicks, rest -> hens
      role_order = sort_indices(fits)
    }
    // roosters drift toward a random other rooster with a shrinking jitter
    for rr in 0..<rooster_cnt {
      if evaluations >= max_evals {
        break
      }
      let p = role_order[rr]
      let xi = pop[p]
      let csf = @math.exp(-evaluations.to_double() / 2500.0)
      let oi = (RNG::next(current_rng) * rooster_cnt.to_double()).to_int() %
        rooster_cnt
      let other = if oi == rr { (rr + 1) % rooster_cnt } else { oi }
      let xo = pop[role_order[other]]
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      for d in 0..<dim {
        let nv = xi[d] +
          r1 * (best_pos[d] - xi[d]) +
          r2 * (xo[d] - xi[d]) +
          r3 * (2.0 * RNG::next(current_rng) - 1.0) * span * csf * 0.12
        cand.push(bounds.clamp(nv))
      }
      pop[p] = cand
      let fv = evaluate(f, cand)
      fits[p] = fv
      evaluations = evaluations + 1
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
    // hens follow their group rooster and a random flock mate
    for hs in 0..<hen_cnt {
      if evaluations >= max_evals {
        break
      }
      let p = role_order[rooster_cnt + hs]
      let xi = pop[p]
      let csf = @math.exp(-evaluations.to_double() / 2500.0)
      let ro_slot = hs % rooster_cnt
      let xro = pop[role_order[ro_slot]]
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      for d in 0..<dim {
        let nv = xi[d] +
          r1 * (xro[d] - xi[d]) +
          r2 * (best_pos[d] - xi[d]) +
          r3 * (2.0 * RNG::next(current_rng) - 1.0) * span * csf * 0.06
        cand.push(bounds.clamp(nv))
      }
      pop[p] = cand
      let fv = evaluate(f, cand)
      fits[p] = fv
      evaluations = evaluations + 1
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
    // chicks follow their mother hen with a random stretch factor in [0, 2]
    for cs in 0..<chick_cnt {
      if evaluations >= max_evals {
        break
      }
      let p = role_order[rooster_cnt + hen_cnt + cs]
      let xi = pop[p]
      let csf = @math.exp(-evaluations.to_double() / 2500.0)
      let mother_slot = cs % hen_cnt
      let xm = pop[role_order[rooster_cnt + mother_slot]]
      let stretch = 2.0 * RNG::next(current_rng)
      let r1 = RNG::next(current_rng)
      let cand : Array[Double] = []
      for d in 0..<dim {
        let nv = xi[d] +
          stretch * (xm[d] - xi[d]) +
          r1 * (2.0 * RNG::next(current_rng) - 1.0) * span * csf * 0.05
        cand.push(bounds.clamp(nv))
      }
      pop[p] = cand
      let fv = evaluate(f, cand)
      fits[p] = fv
      evaluations = evaluations + 1
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
    generations = generations + 1
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== PR: Path Relinking (1997) =====

///|
pub struct PRConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_pr_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> PRConfig {
  PRConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Path Relinking (1997), mechanism-faithful standalone variant.  A relinking
/// factor prf = e^{-t/2500} decays as evaluations are spent, and an archive of
/// the most recent champions (up to 5, round-robin) provides the elite
/// endpoints of the relinking paths:
///   * relink (r1 < 0.29 prf) - move toward a random point on the path between
///     two distinct archived champions, X_target = X_e1 + r2 (X_e2 - X_e1),
///     X_i <- X_i + r3 (X_target - X_i)
///            + r4 (2 r5 - 1) range prf 0.13;
///   * jitter (r1 < 0.29 prf + 0.45) - fine step that keeps the swarm spread
///     out, X_i <- X_i + r2 (2 r3 - 1) range prf^2;
///   * converge (rest) - contract toward the current global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range prf 0.05.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn path_relinking(
  config : PRConfig,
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
  let span = bounds.max - bounds.min
  let elite_cap = 5

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let elite : Array[Array[Double]] = []
  let mut elite_n = 0
  let mut elite_slot = 0
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // relinking factor prf decays 1 -> 0 as evaluations are spent
      let prf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < prf * 0.29 {
        // relink toward a random point on the path between two champions
        if elite_n >= 2 {
          let ea = (RNG::next(current_rng) * elite_n.to_double()).to_int() %
            elite_n
          let mut eb = (RNG::next(current_rng) * elite_n.to_double()).to_int() %
            elite_n
          if eb == ea {
            eb = (ea + 1) % elite_n
          }
          let e1 = elite[ea]
          let e2 = elite[eb]
          for d in 0..<dim {
            let tgt = e1[d] + r2 * (e2[d] - e1[d])
            let nv = xi[d] +
              r3 * (tgt - xi[d]) +
              r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * prf * 0.13
            cand.push(bounds.clamp(nv))
          }
        } else {
          for d in 0..<dim {
            let nv = xi[d] +
              r2 * (best_pos[d] - xi[d]) +
              r3 * (2.0 * r4 - 1.0) * span * prf * 0.13
            cand.push(bounds.clamp(nv))
          }
        }
      } else if r1 < prf * 0.29 + 0.45 {
        // jitter: fine step that keeps the swarm spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * prf * prf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // converge: contract toward the current global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * prf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
      evaluations = evaluations + 1
      if fv < best_val {
        if elite_n < elite_cap {
          elite.push(best_pos)
          elite_n = elite_n + 1
        } else {
          elite[elite_slot] = best_pos
          elite_slot = (elite_slot + 1) % elite_cap
        }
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

// ===== CrSO: Cockroach Swarm Optimization (2008) =====

///|
pub struct CrSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_crso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CrSOConfig {
  CrSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Cockroach Swarm Optimization (2008), mechanism-faithful variant of roach
/// swarming.  A roach factor crf = e^{-t/2500} decays as evaluations are spent,
/// and each roach senses the best mate only within a local visibility radius
/// (0.30 range), so reference points are *local* rather than global:
///   * chase-swarming (r1 < 0.31 crf) - move toward the best roach inside the
///     visibility radius, with a differential kick taken from two random mates,
///     X_i <- X_i + r2 (X_nb - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range crf 0.10;
///   * dispersion (r1 < 0.31 crf + 0.41) - fine jitter that keeps the swarm
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range crf^2;
///   * settle (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range crf 0.05.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn cockroach_swarm_optimization(
  config : CrSOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // roach factor crf decays 1 -> 0 as evaluations are spent
      let crf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < crf * 0.31 {
        // chase-swarming: move toward the best mate within the visibility radius
        let vis2 = span * 0.30 * span * 0.30
        let mut nb = i
        let mut nb_fit = fits[i]
        for jj in 0..<pop_size {
          let xj = pop[jj]
          let mut dsq = 0.0
          for dd in 0..<dim {
            let diff = xj[dd] - xi[dd]
            dsq = dsq + diff * diff
          }
          if dsq < vis2 && fits[jj] < nb_fit {
            nb_fit = fits[jj]
            nb = jj
          }
        }
        let xnb = pop[nb]
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xnb[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * crf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < crf * 0.31 + 0.41 {
        // dispersion: fine jitter that keeps the swarm spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * crf * crf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * crf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== JS: Jellyfish Search Optimizer (2020) =====

///|
pub struct JSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_js_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> JSConfig {
  JSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Jellyfish Search Optimizer (2020), mechanism-faithful variant of jellyfish
/// drifting/following.  A jellyfish factor jf = e^{-t/2500} shrinks the steps,
/// and a *time control* criterion tc = |(1 - t/T)(2 r - 1)| (re-sampled every
/// move, hence non-monotonic) switches between two modes:
///   * ocean current (tc >= 0.35) - drift toward the global best with a
///     differential kick taken from two random peers,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range jf 0.11;
///   * swarm (tc < 0.35) - passive motion (r1 < 0.5) jitters around itself to
///     keep the bloom spread out, X_i <- X_i + r2 (2 r3 - 1) range jf 0.06,
///     otherwise active motion contracts toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range jf 0.05.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn jellyfish_search_optimizer(
  config : JSConfig,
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
  let span = bounds.max - bounds.min
  let max_evals_d = max_evals.to_double()

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // jellyfish factor jf shrinks 1 -> 0 as evaluations are spent
      let jf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      // time control criterion |(1 - t/T)(2r-1)|, re-sampled for every move
      let tc_raw = (1.0 - evaluations.to_double() / max_evals_d) *
        (2.0 * RNG::next(current_rng) - 1.0)
      let tc = if tc_raw < 0.0 { -tc_raw } else { tc_raw }
      let cand : Array[Double] = []
      if tc >= 0.35 {
        // ocean current: drift toward the global best + differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * jf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < 0.5 {
        // passive motion: fine jitter around itself, keeps the bloom spread
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * jf * 0.06
          cand.push(bounds.clamp(nv))
        }
      } else {
        // active motion: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * jf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== WSA: Water Strider Algorithm (2020) =====

///|
pub struct WSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_wsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> WSAConfig {
  WSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Water Strider Algorithm (2020), mechanism-faithful variant of water strider
/// territory movement.  A strider factor wsf = e^{-t/2500} decays as
/// evaluations are spent, and the population is ranked by fitness every
/// generation so each strider is pulled toward its *rank-adjacent* better
/// neighbour (forming a chain from the best down the ranks) rather than the
/// global best:
///   * territory migration (r1 < 0.33 wsf) - drift toward the immediately
///     better-ranked strider with a differential kick from two random mates,
///     X_i <- X_i + r2 (X_better - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range wsf 0.11;
///   * ripple jitter (r1 < 0.33 wsf + 0.42) - fine step that keeps the pond
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range wsf^2;
///   * settle (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range wsf 0.06.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn water_strider_algorithm(
  config : WSAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // rank the pond by fitness for rank-adjacency attraction
    let order = sort_indices(fits)
    let rank : Array[Int32] = []
    for _k in 0..<pop_size {
      rank.push(0)
    }
    for k in 0..<pop_size {
      rank[order[k]] = k
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // strider factor wsf decays 1 -> 0 as evaluations are spent
      let wsf = @math.exp(-evaluations.to_double() / 2500.0)
      let rrk = rank[i]
      let xbetter = if rrk > 0 { pop[order[rrk - 1]] } else { best_pos }
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < wsf * 0.33 {
        // territory migration: toward the immediately better-ranked strider
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xbetter[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * wsf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < wsf * 0.33 + 0.42 {
        // ripple jitter: fine step that keeps the pond spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * wsf * wsf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * wsf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== SeHO: Sea Horse Optimizer (2022) =====

///|
pub struct SeHOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_seho_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SeHOConfig {
  SeHOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Sea Horse Optimizer (2022), mechanism-faithful variant of seahorse motion.
/// A seahorse factor shf = e^{-t/2500} decays as evaluations are spent:
///   * spiral predation (r1 < 0.31 shf) - contract toward the prey (global
///     best) with a jitter,
///     X_i <- X_i + r2 shf (X_best - X_i) + r3 (2 r4 - 1) range shf 0.12;
///   * heavy-tailed drift (r1 < 0.31 shf + 0.45) - drift with an inverse-power
///     step 1/(u+0.1) (capped at 8) so rare long jumps keep the shoal
///     exploring, X_i <- X_i + step (2 r5 - 1) range shf 0.03;
///   * homing (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range shf 0.05.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn sea_horse_optimizer(
  config : SeHOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // seahorse factor shf decays 1 -> 0 as evaluations are spent
      let shf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < shf * 0.31 {
        // spiral predation: contract toward the prey (global best)
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * shf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < shf * 0.31 + 0.45 {
        // heavy-tailed drift: rare long jumps keep the shoal exploring
        let u = RNG::next(current_rng)
        let mut step = 1.0 / (u + 0.1)
        if step > 8.0 {
          step = 8.0
        }
        for d in 0..<dim {
          let nv = xi[d] +
            step * (2.0 * RNG::next(current_rng) - 1.0) * span * shf * 0.03
          cand.push(bounds.clamp(nv))
        }
      } else {
        // homing: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * shf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== WBO: Wildebeest Herd Optimization =====

///|
pub struct WBOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_wbo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> WBOConfig {
  WBOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Wildebeest Herd Optimization, mechanism-faithful variant of wildebeest herd
/// migration.  A herd factor whf = e^{-t/2500} decays as evaluations are spent,
/// and each generation the champion's one-generation displacement
/// (X_best - X_prev_best) is linearly extrapolated into a predicted trend point
/// X_pred = 2 X_best - X_prev_best:
///   * herd migration (r1 < 0.35 whf) - move toward the extrapolated trend
///     point with a differential kick taken from two random mates,
///     X_i <- X_i + r2 (X_pred - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range whf 0.13;
///   * graze jitter (r1 < 0.35 whf + 0.40) - fine step that keeps the herd
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range whf^2;
///   * rejoin herd (rest) - contract toward the champion,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range whf 0.06.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn wildebeest_herd_optimization(
  config : WBOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // previous champion gives the trend direction of the herd
    let prev_best = best_pos
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // herd factor whf decays 1 -> 0 as evaluations are spent
      let whf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < whf * 0.35 {
        // herd migration: move toward the extrapolated champion trend point
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let pred = best_pos[d] + (best_pos[d] - prev_best[d])
          let nv = xi[d] +
            r2 * (pred - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * whf * 0.13
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < whf * 0.35 + 0.40 {
        // graze jitter: fine step that keeps the herd spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * whf * whf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // rejoin herd: contract toward the champion
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * whf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== OWL: Owl Optimization Algorithm =====

///|
pub struct OWLConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_owl_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> OWLConfig {
  OWLConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Owl Optimization Algorithm, mechanism-faithful variant of owl hunting.  An
/// owl factor owf = e^{-t/2500} decays as evaluations are spent, and each owl
/// remembers the direction of its last *successful* move (a pattern-move
/// memory, unlike BCMO's raw momentum or SAR's best-position memory):
///   * silent glide (r1 < 0.37 owf) - continue along the remembered success
///     direction while closing in on the prey (global best), with a
///     differential kick and a jitter,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_p - X_q) + 0.25 D_i
///            + r4 (2 r5 - 1) range owf 0.11;
///   * auditory jitter (r1 < 0.37 owf + 0.39) - fine step that keeps the roost
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range owf^2;
///   * swoop (rest) - contract toward the prey (global best),
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range owf 0.05.
/// The direction memory D_i is refreshed on improvement and forgotten after a
/// non-improving move.  The global best is tracked separately.
pub fn owl_optimization(
  config : OWLConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  // per-owl remembered success direction
  let dir : Array[Array[Double]] = []
  for _i in 0..<pop_size {
    let z : Array[Double] = []
    for _d in 0..<dim {
      z.push(0.0)
    }
    dir.push(z)
  }

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let di = dir[i]
      // owl factor owf decays 1 -> 0 as evaluations are spent
      let owf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      let mut glided = false
      if r1 < owf * 0.37 {
        // silent glide: continue the remembered success direction + pull to prey
        glided = true
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * owf * 0.11 +
            0.25 * di[d]
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < owf * 0.37 + 0.39 {
        // auditory jitter: fine step that keeps the roost spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * owf * owf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // swoop: contract toward the prey (global best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * owf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      let fv = evaluate(f, cand)
      // keep the remembered direction only when a glide improved, else forget
      let nd : Array[Double] = []
      if glided && fv < fits[i] {
        for d in 0..<dim {
          nd.push(0.5 * (cand[d] - xi[d]))
        }
      } else {
        for _d in 0..<dim {
          nd.push(0.0)
        }
      }
      dir[i] = nd
      fits[i] = fv
      pop[i] = cand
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

// ===== RRO: Raven Roosting Optimization =====

///|
pub struct RROConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_rro_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> RROConfig {
  RROConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Raven Roosting Optimization, mechanism-faithful variant of ravens choosing
/// a roost by quality.  A roost factor rrf = e^{-t/2500} decays as evaluations
/// are spent, and every generation the flock is ranked so a *rank-weighted
/// roulette* can pick the roost a raven flies to (any rank can be chosen, but
/// better ranks are likelier):
///   * change roost (r1 < 0.36 rrf) - fly toward a roulette-selected roost,
///     adding a differential kick from two random ravens,
///     X_i <- X_i + r2 (X_roost - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range rrf 0.13;
///   * roost jitter (r1 < 0.36 rrf + 0.40) - fine step that keeps the flock
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range rrf^2;
///   * settle (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range rrf 0.06.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn raven_roosting_optimization(
  config : RROConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // rank the flock and build a rank-weighted cumulative roulette
    let order = sort_indices(fits)
    let cum : Array[Double] = []
    let mut acc = 0.0
    for k in 0..<pop_size {
      acc = acc + (pop_size - k).to_double()
      cum.push(acc)
    }
    let total = acc
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // roost factor rrf decays 1 -> 0 as evaluations are spent
      let rrf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < rrf * 0.36 {
        // change roost: fly toward a roulette-selected roost + differential kick
        let u = RNG::next(current_rng) * total
        let mut pick_k = 0
        for k in 0..<pop_size {
          if cum[k] < u {
            pick_k = k + 1
          }
        }
        let xref = pop[order[pick_k]]
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let kk = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[kk]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xref[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * rrf * 0.13
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < rrf * 0.36 + 0.40 {
        // roost jitter: fine step that keeps the flock spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * rrf * rrf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rrf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== SaFO: Sailfish Optimizer (2019) =====

///|
pub struct SaFOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_safo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SaFOConfig {
  SaFOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Sailfish Optimizer (2019), mechanism-faithful variant of sailfish hunting.
/// A sailfish factor saf = e^{-t/2500} decays as evaluations are spent, and an
/// *adaptive fitness-distance balance* (FDB) picks the prey among a few random
/// candidates - trading a good fitness against being far enough away to stay
/// exploratory:
///   * attack (r1 < 0.31 saf) - strike toward the FDB-selected prey with a
///     differential kick from two random mates,
///     X_i <- X_i + r2 (X_prey - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range saf 0.12;
///   * patrol jitter (r1 < 0.31 saf + 0.43) - fine step that keeps the school
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range saf^2;
///   * strike home (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range saf 0.05.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn sailfish_optimizer(
  config : SaFOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // fitness range for FDB normalization
    let mut fit_min = fits[0]
    let mut fit_max = fits[0]
    for k in 1..<pop_size {
      if fits[k] < fit_min {
        fit_min = fits[k]
      }
      if fits[k] > fit_max {
        fit_max = fits[k]
      }
    }
    let fit_span = if fit_max - fit_min < 1.0e-12 {
      1.0e-12
    } else {
      fit_max - fit_min
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // sailfish factor saf decays 1 -> 0 as evaluations are spent
      let saf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < saf * 0.31 {
        // FDB: pick a prey balancing a good fitness against being far away
        let mut pick = i
        let mut best_score = 1.0e30
        for _c in 0..<3 {
          let cj = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
            pop_size
          let xc = pop[cj]
          let nf = (fits[cj] - fit_min) / fit_span
          let mut dsq = 0.0
          for d in 0..<dim {
            let diff = xc[d] - xi[d]
            dsq = dsq + diff * diff
          }
          let mut nd = dsq / (span * span)
          if nd > 1.0 {
            nd = 1.0
          }
          let score = 0.5 * nf + 0.5 * (1.0 - nd)
          if score < best_score {
            best_score = score
            pick = cj
          }
        }
        let xref = pop[pick]
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let kk = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[kk]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xref[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * saf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < saf * 0.31 + 0.43 {
        // patrol jitter: fine step that keeps the school spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * saf * saf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // strike home: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * saf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== GPC: Giza Pyramids Construction (2021) =====

///|
pub struct GPCConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_gpc_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GPCConfig {
  GPCConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Giza Pyramids Construction (2021), mechanism-faithful variant of workers
/// hauling stone blocks up a pyramid.  A construction factor gpf = e^{-t/2500}
/// decays as evaluations are spent:
///   * hauling (r1 < 0.34 gpf) - carry a block toward a point midway between
///     the crew mate and the apex (global best), plus a differential kick,
///     X_i <- X_i + r2 (0.5 (X_best + X_p) - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range gpf 0.10;
///   * worker wander (r1 < 0.34 gpf + 0.43) - fine jitter that keeps the crew
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range gpf^2;
///   * ascent (rest) - contract toward the apex,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range gpf 0.06.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn giza_pyramids_construction(
  config : GPCConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // construction factor gpf decays 1 -> 0 as evaluations are spent
      let gpf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < gpf * 0.34 {
        // hauling: carry the block toward the crew/apex midpoint + kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let mid = 0.5 * (best_pos[d] + xp[d])
          let nv = xi[d] +
            r2 * (mid - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * gpf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < gpf * 0.34 + 0.43 {
        // worker wander: fine step that keeps the crew spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * gpf * gpf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // ascent: contract toward the apex (global best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gpf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== SSD: Social Ski-Driver (2019) =====

///|
pub struct SSDConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ssd_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SSDConfig {
  SSDConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Social Ski-Driver (2019), mechanism-faithful variant of the ski-driver
/// social motion.  Each skier keeps a personal best and is driven by two
/// references at once: its personal best and the midpoint between the personal
/// best and the global best.  A driver factor ssf = e^{-t/2500} decays as
/// evaluations are spent:
///   * ski-drive (r1 < 0.36 ssf) - move under both references with a jitter,
///     X_i <- X_i + r2 (P_i - X_i) + r3 (0.5 (X_best + P_i) - X_i)
///            + r4 (2 r5 - 1) range ssf 0.11;
///   * drift (r1 < 0.36 ssf + 0.41) - fine jitter that keeps the track spread
///     out, X_i <- X_i + r2 (2 r3 - 1) range ssf^2;
///   * finish (rest) - contract toward the global best,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range ssf 0.05.
/// The personal best P_i is refreshed on improvement; the global best is
/// tracked separately.
pub fn social_ski_driver(
  config : SSDConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  // personal best position / value for every skier
  let pbest : Array[Array[Double]] = []
  let pbest_fit : Array[Double] = []
  for i in 0..<pop_size {
    pbest.push(pop[i])
    pbest_fit.push(fits[i])
  }

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let pb = pbest[i]
      // driver factor ssf decays 1 -> 0 as evaluations are spent
      let ssf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < ssf * 0.36 {
        // ski-drive: pulled by the personal best and the pbest/gbest midpoint
        for d in 0..<dim {
          let mid = 0.5 * (best_pos[d] + pb[d])
          let nv = xi[d] +
            r2 * (pb[d] - xi[d]) +
            r3 * (mid - xi[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * ssf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < ssf * 0.36 + 0.41 {
        // drift: fine step that keeps the track spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * ssf * ssf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // finish: contract toward the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ssf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      let fv = evaluate(f, cand)
      pop[i] = cand
      fits[i] = fv
      evaluations = evaluations + 1
      if fv < pbest_fit[i] {
        pbest[i] = cand
        pbest_fit[i] = fv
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

// ===== FDO: Fitness Dependent Optimizer (2020) =====

///|
pub struct FDOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_fdo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> FDOConfig {
  FDOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Fitness Dependent Optimizer (2020), mechanism-faithful variant of the
/// fitness-dependent bee swarm.  Each agent owns a relative fitness gap to
/// the champion, which scales its stride, and picks one of three roles:
///   * fitness-dependent advance (r1 < 0.33) - a stride weighted pull toward
///     the champion plus a differential kick from two random mates,
///     X_i <- X_i + stride fdf r2 (X_best - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range fdf 0.08;
///   * roost jitter (r1 < 0.75) - fine step that keeps the swarm spread out,
///     X_i <- X_i + r2 (2 r3 - 1) range fdf^2;
///   * settle (rest) - contract toward the champion,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range fdf 0.05.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn fitness_dependent_optimizer(
  config : FDOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // update factor fdf decays 1 -> 0 as evaluations are spent
      let fdf = @math.exp(-evaluations.to_double() / 2500.0)
      // relative fitness gap to the champion, capped for stability
      let mut stride = 0.1 +
        abs_val(fits[i] - best_val) / (abs_val(best_val) + 1.0)
      if stride > 1.2 {
        stride = 1.2
      }
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < 0.33 {
        // fitness-dependent advance toward the champion + differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            stride * fdf * r2 * (best_pos[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * fdf * 0.08
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < 0.75 {
        // roost jitter: fine step that keeps the swarm spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * fdf * fdf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle: contract toward the champion
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * fdf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== CFA: Cuttlefish Optimization Algorithm (2013) =====

///|
pub struct CFAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_cfa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CFAConfig {
  CFAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Cuttlefish Optimization Algorithm (2013), mechanism-faithful variant of
/// cuttlefish color-cell reflection and visibility.  A cell factor ctf =
/// e^{-t/2500} decays as evaluations are spent; every generation the reef
/// centroid is recomputed so a cell can mirror itself about the centroid
/// before matching its pattern with the champion:
///   * reflection (r1 < 0.30 ctf) - mirror the cell about the centroid, then
///     apply a visibility-weighted pull toward the champion plus a
///     differential kick, M_i = 2 X_mean - X_i,
///     X_i <- M_i + r2 (X_best - M_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range ctf 0.12;
///   * visibility jitter (r1 < 0.30 ctf + 0.44) - fine step that keeps the
///     reef spread out, X_i <- X_i + r2 (2 r3 - 1) range ctf^2;
///   * settle (rest) - contract toward the champion,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range ctf 0.06.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn cuttlefish_optimization(
  config : CFAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // reef centroid, used as the mirror plane for every cell
    let mean : Array[Double] = []
    for d in 0..<dim {
      let mut s = 0.0
      for j in 0..<pop_size {
        s = s + pop[j][d]
      }
      mean.push(s / pop_size.to_double())
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // cell factor ctf decays 1 -> 0 as evaluations are spent
      let ctf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < ctf * 0.30 {
        // reflection: mirror about the centroid, then match toward the champion
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let mirror = 2.0 * mean[d] - xi[d]
          let nv = mirror +
            r2 * (best_pos[d] - mirror) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * ctf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < ctf * 0.30 + 0.44 {
        // visibility jitter: fine step that keeps the reef spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * ctf * ctf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle: contract toward the champion
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ctf * 0.06
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== OPA: Orca Predation Algorithm (2024) =====

///|
pub struct OPAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_opa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> OPAConfig {
  OPAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Orca Predation Algorithm (2024), mechanism-faithful variant of an orca pod
/// herding prey.  Each orca remembers whether its previous move succeeded;
/// success biases it toward exploitation (press the attack on the champion)
/// while failure biases it toward exploration (break off and search):
///   * press the attack (orcas that improved, r1 < 0.78) - contract toward the
///     champion with a small jitter,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (2 r4 - 1) range opf 0.06;
///   * herding sweep (orcas that improved, rest) - explore with a differential
///     kick from two random mates,
///     X_i <- X_i + r2 (X_p - X_q) + r3 (2 r4 - 1) range opf 0.10;
///   * search dive (orcas that failed, r1 < 0.90) - strike toward the champion
///     with a differential kick and a wider jitter,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range opf 0.08;
///   * break away (orcas that failed, rest) - a random repositioning blended toward the champion,
///     X_i <- X_i + r2 (X_best - X_i) + (2 r3 - 1) range opf 0.20.
/// The success flag is refreshed every move; the global best is tracked
/// separately.
pub fn orca_predation_algorithm(
  config : OPAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  // per-orca success flag from its previous move
  let improved : Array[Bool] = []
  for _i in 0..<pop_size {
    improved.push(true)
  }

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // pod factor opf decays 1 -> 0 as evaluations are spent
      let opf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if improved[i] {
        if r1 < 0.78 {
          // press the attack: contract toward the champion with a small jitter
          for d in 0..<dim {
            let nv = xi[d] +
              r2 * (best_pos[d] - xi[d]) +
              r3 * (2.0 * r4 - 1.0) * span * opf * 0.06
            cand.push(bounds.clamp(nv))
          }
        } else {
          // herding sweep: explore with a differential kick
          let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
            pop_size
          let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
            pop_size
          let xp = pop[j]
          let xq = pop[k]
          for d in 0..<dim {
            let nv = xi[d] +
              r2 * (xp[d] - xq[d]) +
              r3 * (2.0 * r4 - 1.0) * span * opf * 0.10
            cand.push(bounds.clamp(nv))
          }
        }
      } else if r1 < 0.90 {
        // search dive: strike toward the champion with a wider jitter
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * opf * 0.08
          cand.push(bounds.clamp(nv))
        }
      } else {
        // break away: large random repositioning keeps the pod exploring
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            (2.0 * r3 - 1.0) * span * opf * 0.20
          cand.push(bounds.clamp(nv))
        }
      }
      let fv = evaluate(f, cand)
      improved[i] = fv < fits[i]
      pop[i] = cand
      fits[i] = fv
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

// ===== APuf: Arctic Puffin Optimization (2023) =====

///|
pub struct APufConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_apuf_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> APufConfig {
  APufConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Arctic Puffin Optimization (2023), mechanism-faithful variant of puffin
/// foraging.  A puffin factor puf = e^{-t/2500} decays as evaluations are
/// spent, and each *dimension* keeps an adaptive step scale s_d in [0.2, 2]
/// that expands for the coordinates that moved on a successful move and
/// shrinks otherwise - a dimension-wise (not per-individual scalar) step
/// adaptation:
///   * aerial cruise (r1 < 0.33 puf) - differential exploration between two
///     random mates with a dimension-scaled jitter,
///     X_i <- X_i + r2 (X_p - X_q) + r3 (2 r4 - 1) range puf 0.12 s_d;
///   * dive (r1 < 0.33 puf + 0.40) - fold toward the champion with a
///     dimension-scaled jitter,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range puf 0.06 s_d;
///   * surface jitter (rest) - fine step that keeps the colony spread out,
///     X_i <- X_i + r2 (2 r3 - 1) range puf^2 s_d.
/// After each move every coordinate that contributed at least 2% of the range
/// to a successful displacement gets s_d <- min(2, 1.08 s_d); all other
/// coordinates get s_d <- max(0.2, 0.96 s_d), and a failed move multiplies
/// every s_d by 0.98.  The global best is tracked separately.
pub fn arctic_puffin_optimization(
  config : APufConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  // per-dimension adaptive step scale
  let dscale : Array[Double] = []
  for _d in 0..<dim {
    dscale.push(1.0)
  }

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // puffin factor puf decays 1 -> 0 as evaluations are spent
      let puf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < puf * 0.33 {
        // aerial cruise: differential exploration with dimension-scaled jitter
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xp[d] - xq[d]) +
            r3 * (2.0 * r4 - 1.0) * span * puf * 0.12 * dscale[d]
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < puf * 0.33 + 0.40 {
        // dive: fold toward the champion with dimension-scaled jitter
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * puf * 0.06 * dscale[d]
          cand.push(bounds.clamp(nv))
        }
      } else {
        // surface jitter: fine step that keeps the colony spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * puf * puf * dscale[d]
          cand.push(bounds.clamp(nv))
        }
      }
      let fv = evaluate(f, cand)
      let improved = fv < fits[i]
      // dimension-wise step adaptation
      for d in 0..<dim {
        if improved {
          if abs_val(cand[d] - xi[d]) >= 0.02 * span {
            dscale[d] = min(2.0, dscale[d] * 1.08)
          } else {
            dscale[d] = max(0.2, dscale[d] * 0.96)
          }
        } else {
          dscale[d] = max(0.2, dscale[d] * 0.98)
        }
      }
      pop[i] = cand
      fits[i] = fv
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

// ===== WPA: Wolf Pack Algorithm (2011) =====

///|
pub struct WPAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_wpa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> WPAConfig {
  WPAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Wolf Pack Algorithm (2011), mechanism-faithful variant of wolf-pack hunting.
/// A pack factor wpf = e^{-t/2500} decays as evaluations are spent, and the
/// pack separates the *scouting* role from the *calling* and *besieging* roles:
///   * scouting (r1 < 0.33 wpf) - every coordinate takes an independent random
///     step so scouts sweep the terrain instead of collapsing on the champion,
///     X_i[d] <- X_i[d] + (2 r2 - 1) range wpf 0.12;
///   * calling (r1 < 0.33 wpf + 0.40) - the lead wolf summons the pack: pull
///     toward the champion with a differential kick from two random mates,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range wpf 0.10;
///   * besieging (rest) - close in on the champion in small steps,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range wpf 0.05.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn wolf_pack_algorithm(
  config : WPAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // pack factor wpf decays 1 -> 0 as evaluations are spent
      let wpf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < wpf * 0.33 {
        // scouting: independent random step on every coordinate
        for d in 0..<dim {
          let nv = xi[d] + (2.0 * r2 - 1.0) * span * wpf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < wpf * 0.33 + 0.40 {
        // calling: the lead wolf summons the pack, plus a differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * wpf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else {
        // besieging: close in on the champion with small steps
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * wpf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Racc: Raccoon Optimization Algorithm (2022) =====

///|
pub struct RaccConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_racc_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> RaccConfig {
  RaccConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Raccoon Optimization Algorithm (2022), mechanism-faithful variant of
/// raccoon foraging.  A band factor raf = e^{-t/2500} decays as evaluations
/// are spent:
///   * mirror forage (r1 < 0.34 raf) - reflect the raccoon through the
///     midpoint between the champion and a random mate,
///     M_i = X_best + X_r - X_i, then add a jitter,
///     X_i <- M_i + r2 (2 r3 - 1) range raf 0.10;
///   * paw jitter (r1 < 0.34 raf + 0.42) - fine step that keeps the band
///     spread out, X_i <- X_i + r2 (2 r3 - 1) range raf^2;
///   * settle (rest) - contract toward the champion,
///     X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range raf 0.05.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn raccoon_optimization(
  config : RaccConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // band factor raf decays 1 -> 0 as evaluations are spent
      let raf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < raf * 0.34 {
        // mirror forage: reflect about the champion/mate midpoint + jitter
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xr = pop[j]
        for d in 0..<dim {
          let mirror = best_pos[d] + xr[d] - xi[d]
          let nv = mirror + r2 * (2.0 * r3 - 1.0) * span * raf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < raf * 0.34 + 0.42 {
        // paw jitter: fine step that keeps the band spread out
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r3 - 1.0) * span * raf * raf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settle: contract toward the champion
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * raf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Monkey Search Algorithm (2007) =====

///|
pub struct MonkeySearchConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_monkey_search_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> MonkeySearchConfig {
  MonkeySearchConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Monkey Search (2007), mechanism-faithful variant of monkeys moving through
/// a forest.  A monkey factor msf = e^{-t/2500} decays as evaluations are
/// spent, and each monkey picks one of three moves:
///   * climb (r1 < 0.36 msf) - fine local refinement around the champion,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range msf^2;
///   * watch-jump (r1 < 0.36 msf + 0.38) - leap toward the champion with a
///     differential kick from two random mates,
///     X_i <- X_i + r2 (X_best - X_i) + r3 (X_p - X_q)
///            + r4 (2 r5 - 1) range msf 0.10;
///   * somersault (rest) - a large leap blended toward the champion,
///     X_i <- X_i + r2 (X_best - X_i) + (2 r3 - 1) range msf 0.25.
/// Individuals move unconditionally while the global best is tracked
/// separately.
pub fn monkey_search_algorithm(
  config : MonkeySearchConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      // monkey factor msf decays 1 -> 0 as evaluations are spent
      let msf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < msf * 0.36 {
        // climb: fine local refinement around the champion
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * msf * msf
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < msf * 0.36 + 0.38 {
        // watch-jump: leap toward the champion with a differential kick
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xp = pop[j]
        let xq = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (xp[d] - xq[d]) +
            r4 * (2.0 * RNG::next(current_rng) - 1.0) * span * msf * 0.10
          cand.push(bounds.clamp(nv))
        }
      } else {
        // somersault: large leap blended toward the champion
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            (2.0 * r3 - 1.0) * span * msf * 0.25
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Bird Swarm Algorithm (2016) =====

///|
pub struct BswaConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_bswa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BswaConfig {
  BswaConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Bird Swarm Algorithm (2016).  Each bird keeps a personal best and the
/// swarm tracks a global best; every round the swarm centroid and the mean
/// fitness are recomputed, then each bird acts with one of three rules:
///   * foraging (r1 < 0.88) - either a pull toward its personal best
///     (30% of the time, coefficient 1.5) or toward the global best
///     (coefficient 2.0), the two references being mutually exclusive;
///   * vigilance (r1 < 0.92) - the sign of (fit_i - mean_fit) decides the
///     direction: birds better than the average drift gently toward the
///     centroid with amplitude A1 = exp(-mean_fit/fit_i) 0.5, while worse
///     birds are pushed away from it with amplitude A2 = exp(-gap/mean_fit)
///     plus a small jitter, which keeps sub-populations from collapsing;
///   * flight (r1 >= 0.92) - a large leap toward the champion plus a random
///     excursion, mimicking the sudden relocation of a flock.
/// A swarm factor bsf = e^{-t/2500} decays every amplitude as evaluations
/// are spent, so the rules tighten into local refinement.
pub fn bird_swarm_algorithm(
  config : BswaConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 20 {
    min_int(20, config.max_evaluations)
  } else {
    config.population_size
  }
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let pbest : Array[Array[Double]] = []
  let pbest_fit : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  pbest.push(best_pos)
  pbest_fit.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    pbest.push(p)
    pbest_fit.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // Swarm centroid and mean fitness drive the vigilance rule.
    let mean_pos : Array[Double] = []
    for _d in 0..<dim {
      mean_pos.push(0.0)
    }
    let mut fit_sum = 0.0
    for i in 0..<pop_size {
      fit_sum = fit_sum + fits[i]
      for d in 0..<dim {
        mean_pos[d] = mean_pos[d] + pop[i][d]
      }
    }
    let inv_pop = 1.0 / pop_size.to_double()
    let mean_fit = fit_sum * inv_pop
    for d in 0..<dim {
      mean_pos[d] = mean_pos[d] * inv_pop
    }

    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let bsf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < 0.92 {
        if r1 < 0.88 {
          // foraging: personal best or global best, mutually exclusive
          if r2 < 0.30 {
            for d in 0..<dim {
              let nv = xi[d] + 1.5 * r3 * (pbest[i][d] - xi[d]) * bsf
              cand.push(bounds.clamp(nv))
            }
          } else {
            for d in 0..<dim {
              let nv = xi[d] + 2.0 * r3 * (best_pos[d] - xi[d]) * bsf
              cand.push(bounds.clamp(nv))
            }
          }
        } else {
          // vigilance: sign of the fitness gap picks approach or retreat
          let gap = fits[i] - mean_fit
          if gap < 0.0 {
            let a1 = @math.exp(-mean_fit / (fits[i] + 1.0e-9)) * 0.5
            for d in 0..<dim {
              let nv = xi[d] + a1 * r2 * (mean_pos[d] - xi[d]) * bsf
              cand.push(bounds.clamp(nv))
            }
          } else {
            let a2 = @math.exp(-gap / (mean_fit + 1.0e-9)) * 0.5
            for d in 0..<dim {
              let nv = xi[d] -
                a2 * r2 * (mean_pos[d] - xi[d]) * bsf +
                r3 * (2.0 * RNG::next(current_rng) - 1.0) * span * 0.02 * bsf
              cand.push(bounds.clamp(nv))
            }
          }
        }
      } else {
        // flight: sudden relocation toward the champion plus a random draw
        for d in 0..<dim {
          let nv = xi[d] +
            (best_pos[d] - xi[d]) * (0.5 + r2) * bsf +
            r3 * (2.0 * RNG::next(current_rng) - 1.0) * span * 0.15 * bsf
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
      evaluations = evaluations + 1
      if fv < pbest_fit[i] {
        pbest_fit[i] = fv
        pbest[i] = cand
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

// ===== Tree Growth Algorithm (2018) =====

///|
pub struct TGAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_tga_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> TGAConfig {
  TGAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Tree Growth Algorithm (2018).  Every round the forest is ranked by fitness
/// and split into roles, with the growth factor tgf = e^{-t/2500} shrinking
/// all strides as evaluations are spent:
///   * the best third (well-lit trees) grows toward the light, i.e. toward
///     the global best, with a differential kick from two random trees;
///   * the middle trees absorb water from the soil around the better of two
///     neighbouring trees plus a weak pull toward the best, a local
///     differential exploration at tgf^2 scale;
///   * the worst tenth (crowded-out trees) are replaced by a random seedling
///     grafted halfway onto the best-lit tree, so competition keeps the
///     forest diverse instead of letting it collapse.
pub fn tree_growth_algorithm(
  config : TGAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let current_rng = rng
  let pop_size = if config.population_size < 20 {
    min_int(20, config.max_evaluations)
  } else {
    config.population_size
  }
  let span = bounds.max - bounds.min
  let n_lit = if pop_size / 3 < 3 { 3 } else { pop_size / 3 }
  let n_crowded = if pop_size / 10 < 2 { 2 } else { pop_size / 10 }

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // rank the forest by fitness: order[0] is the best-lit tree
    let order = sort_indices(fits)
    let rank : Array[Int32] = []
    for _k in 0..<pop_size {
      rank.push(0)
    }
    for k in 0..<pop_size {
      rank[order[k]] = k
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let tgf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if rank[i] < n_lit {
        // growth toward the light (global best) with a differential kick
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let k = (r3 * pop_size.to_double()).to_int() % pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            2.0 * r1 * tgf * (best_pos[d] - xi[d]) +
            0.5 * r3 * (xj[d] - xk[d]) * tgf +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.04 * tgf
          cand.push(bounds.clamp(nv))
        }
      } else if rank[i] < pop_size - n_crowded {
        // water absorption: local exploration around the better of two trees
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let k = (r3 * pop_size.to_double()).to_int() % pop_size
        let xj = if fits[j] <= fits[k] { pop[j] } else { pop[k] }
        for d in 0..<dim {
          let nv = xi[d] +
            0.9 * r1 * tgf * (xj[d] - xi[d]) +
            0.3 * tgf * (best_pos[d] - xi[d]) +
            (2.0 * r3 - 1.0) * span * 0.08 * tgf * tgf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // competition: a crowded-out tree is replaced by a seedling that is a
        // random draw grafted halfway onto the best-lit tree
        let seedling = random_solution(dim, bounds, current_rng)
        for d in 0..<dim {
          let nv = 0.5 * seedling[d] +
            0.5 * best_pos[d] +
            (2.0 * r2 - 1.0) * span * 0.03 * tgf
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Plant Propagation Algorithm (2014) =====

///|
pub struct PPAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ppa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> PPAConfig {
  PPAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Plant Propagation Algorithm (2014).  Each round the plants are ranked by
/// fitness and reproduce through runners, with the propagation factor
/// ppf = e^{-t/2500} shrinking all distances as evaluations are spent:
///   * a well-adapted plant (low rank ratio rn) sends out many runners over a
///     short distance, so it refines its own neighbourhood;
///   * a poorly adapted plant sends out fewer runners that travel far, which
///     spreads the species into unexplored ground;
///   * 35% of the runners head toward the best plant instead of a random
///     direction, giving the population a pull toward the global optimum, and
///     a runner replaces its parent only when it is better (competition).
pub fn plant_propagation_algorithm(
  config : PPAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let denom = if pop_size > 1 { (pop_size - 1).to_double() } else { 1.0 }

  while evaluations < max_evals {
    // rank the plants: order[0] is the best adapted
    let order = sort_indices(fits)
    let rank : Array[Int32] = []
    for _k in 0..<pop_size {
      rank.push(0)
    }
    for k in 0..<pop_size {
      rank[order[k]] = k
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let ppf = @math.exp(-evaluations.to_double() / 2500.0)
      let rn = rank[i].to_double() / denom
      // well-adapted plants send many short runners, poor ones few long ones
      let runner_count = 1 + ((1.0 - rn) * 2.0).to_int()
      let reach = span * (0.02 + 0.30 * rn) * ppf
      let mut child_pos : Array[Double] = xi
      let mut child_fit = fits[i]
      for _c in 0..<runner_count {
        if evaluations >= max_evals {
          break
        }
        let cand : Array[Double] = []
        if RNG::next(current_rng) < 0.35 {
          // runner growing toward the best plant
          let w = RNG::next(current_rng) * 0.5 + 0.3
          for d in 0..<dim {
            let nv = xi[d] +
              w * (best_pos[d] - xi[d]) +
              (2.0 * RNG::next(current_rng) - 1.0) * reach * 0.25
            cand.push(bounds.clamp(nv))
          }
        } else {
          // runner in a random direction
          for d in 0..<dim {
            let nv = xi[d] + (2.0 * RNG::next(current_rng) - 1.0) * reach
            cand.push(bounds.clamp(nv))
          }
        }
        let fv = evaluate(f, cand)
        evaluations = evaluations + 1
        if fv < child_fit {
          child_fit = fv
          child_pos = cand
        }
        if fv < best_val {
          best_val = fv
          best_pos = cand
        }
      }
      pop[i] = child_pos
      fits[i] = child_fit
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== Honey Bee Mating Optimization (2001) =====

///|
pub struct HBMOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_hbmo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> HBMOConfig {
  HBMOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Honey Bee Mating Optimization (2001).  The best individual is the queen
/// and every other bee is a drone that may mate with her.  The annealing
/// speed speed = e^{-t/2500} controls both the mating acceptance and the
/// brood care:
///   * a drone with normalized fitness gap g = |fit_i - fit_best| /
///     (|fit_i| + |fit_best| + eps) is accepted with probability
///     p = e^{-g / speed}, so early (fast) rounds accept diverse drones while
///     late (slow) rounds only accept drones almost as good as the queen;
///   * an accepted drone crosses with the queen,
///     brood = queen + w (drone - queen) + jitter, inheriting part of the
///     drone genome;
///   * a rejected drone stays as a worker and patrols its neighbourhood with
///     a weak pull toward the queen plus a fine jitter, so the hive keeps
///     converging even when mating is rare.
/// The brood replaces its drone only when it is better, and the queen is
/// replaced whenever a brood beats her.
pub fn honey_bee_mating_optimization(
  config : HBMOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // annealing mating speed, floored so late rounds still allow mating
    let speed = 0.2 + 0.8 * @math.exp(-evaluations.to_double() / 2500.0)
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let gap = abs_val(fits[i] - best_val) /
        (abs_val(fits[i]) + abs_val(best_val) + 1.0e-9)
      let p_mate = @math.exp(-gap / (speed + 1.0e-9))
      let cand : Array[Double] = []
      if r1 < p_mate {
        // mating: cross the drone genome into the queen
        let w = 0.3 + 0.6 * r2
        for d in 0..<dim {
          let nv = best_pos[d] +
            w * (xi[d] - best_pos[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.03 * speed
          cand.push(bounds.clamp(nv))
        }
      } else {
        // worker patrol: weak pull toward the queen plus a fine jitter
        for d in 0..<dim {
          let nv = xi[d] +
            0.35 * r2 * (best_pos[d] - xi[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.02 * speed
          cand.push(bounds.clamp(nv))
        }
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < fits[i] {
        pop[i] = cand
        fits[i] = fv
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

// ===== Crayfish Optimization Algorithm (2023) =====

///|
pub struct CrayfishConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_crayfish_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CrayfishConfig {
  CrayfishConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Crayfish Optimization Algorithm (2023).  The pond temperature rises from
/// 20 to 30 degrees as evaluations are spent, which raises the chance of a
/// summer resort, while the crayfish factor cof = e^{-t/2500} shrinks all
/// strides:
///   * foraging - move toward the better of two randomly picked crayfish,
///     plus a differential kick and a jitter;
///   * summer resort - contract toward the cave, i.e. the global best, with a
///     fine jitter that tightens the search;
///   * competition - the winner keeps refining near the cave while the loser
///     is pushed away from its rival to stay diverse.
pub fn crayfish_optimization(
  config : CrayfishConfig,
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
  let span = bounds.max - bounds.min
  let max_evals_d = max_evals.to_double()

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // pond temperature rises 20 -> 30 degrees
    let temp = 20.0 + 10.0 * evaluations.to_double() / max_evals_d
    let p_resort = 0.3 + 0.2 * (temp - 20.0) / 10.0
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let cof = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < 0.45 {
        // foraging: follow the better of two random crayfish
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let k = (r3 * pop_size.to_double()).to_int() % pop_size
        let xj = pop[j]
        let xk = pop[k]
        let xfood = if fits[j] <= fits[k] { xj } else { xk }
        for d in 0..<dim {
          let nv = xi[d] +
            1.8 * cof * (xfood[d] - xi[d]) +
            0.4 * r3 * cof * (xj[d] - xk[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.012 * cof
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < 0.45 + p_resort {
        // summer resort: contract toward the cave (global best)
        for d in 0..<dim {
          let nv = xi[d] +
            1.8 * cof * (best_pos[d] - xi[d]) +
            (2.0 * r2 - 1.0) * span * 0.010 * cof
          cand.push(bounds.clamp(nv))
        }
      } else {
        // competition: winner refines, loser retreats from its rival
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let xj = pop[j]
        if fits[i] <= fits[j] {
          for d in 0..<dim {
            let nv = xi[d] +
              0.8 * cof * (best_pos[d] - xi[d]) +
              (2.0 * r3 - 1.0) * span * 0.010 * cof
            cand.push(bounds.clamp(nv))
          }
        } else {
          for d in 0..<dim {
            let nv = xi[d] +
              0.4 * cof * (best_pos[d] - xi[d]) -
              0.3 * r2 * cof * (xj[d] - xi[d]) +
              (2.0 * r3 - 1.0) * span * 0.010 * cof
            cand.push(bounds.clamp(nv))
          }
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Queuing Search Algorithm (2019) =====

///|
pub struct QSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_qsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> QSAConfig {
  QSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Queuing Search Algorithm (2019).  The queue factor qsf = e^{-t/2500}
/// shrinks all strides as evaluations are spent.  Each round the population
/// is ranked and the best few become service windows (leaders):
///   * a leader improves its service efficiency by contracting toward the
///     global best with a fine jitter;
///   * the other individuals join the window chosen by their index, moving
///     toward that window's leader with a differential kick and a jitter;
///   * some customers spend the round waiting and only perform a fine jitter,
///     which keeps the queue diverse.
/// Leaders are re-elected from the ranked population every round.
pub fn queuing_search_algorithm(
  config : QSAConfig,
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
  let span = bounds.max - bounds.min
  let n_windows = if pop_size / 8 < 2 { 2 } else { pop_size / 8 }

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  while evaluations < max_evals {
    // rank the queue: order[0] is the best served individual
    let order = sort_indices(fits)
    let rank : Array[Int32] = []
    for _k in 0..<pop_size {
      rank.push(0)
    }
    for k in 0..<pop_size {
      rank[order[k]] = k
    }
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let qsf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if rank[i] < n_windows {
        // service window: contract toward the global best
        for d in 0..<dim {
          let nv = xi[d] +
            1.4 * qsf * (best_pos[d] - xi[d]) +
            (2.0 * r2 - 1.0) * span * 0.03 * qsf
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < 0.55 {
        // join the queue: move toward the assigned window leader
        let leader = pop[order[i % n_windows]]
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let k = (r3 * pop_size.to_double()).to_int() % pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            1.5 * qsf * (leader[d] - xi[d]) +
            0.7 * r2 * qsf * (xj[d] - xk[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.03 * qsf
          cand.push(bounds.clamp(nv))
        }
        // waiting: usually a fine jitter, occasionally a queue jump into a
        // fresh region so the search can escape multi-modal traps
      } else if r2 < 0.15 {
        for d in 0..<dim {
          let nv = xi[d] +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.35 * qsf
          cand.push(bounds.clamp(nv))
        }
      } else {
        for d in 0..<dim {
          let nv = xi[d] + (2.0 * r3 - 1.0) * span * 0.12 * qsf * qsf
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Starfish Optimization Algorithm (2024) =====

///|
pub struct StarfishConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_starfish_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> StarfishConfig {
  StarfishConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Starfish Optimization Algorithm (2024).  The regeneration factor
/// sff = e^{-t/2500} shrinks all strides as evaluations are spent:
///   * foraging - follow a randomly chosen arm, i.e. a random swarm member,
///     with a differential kick and a jitter;
///   * regeneration - only a random subset of the dimensions (the damaged
///     arm) contracts toward the global best, so the remaining coordinates
///     retain their diversity and the search keeps exploring;
///   * autotomy - a fine jitter, occasionally replaced by a wide arm twitch
///     that relocates part of the body.
pub fn starfish_optimization(
  config : StarfishConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      let sff = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < 0.30 {
        // foraging: follow the better of two random arms, with a weak pull
        // toward the best and a differential kick
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let k = (r3 * pop_size.to_double()).to_int() % pop_size
        let xj = pop[j]
        let xk = pop[k]
        let xfood = if fits[j] <= fits[k] { xj } else { xk }
        for d in 0..<dim {
          let nv = xi[d] +
            1.0 * sff * (xfood[d] - xi[d]) +
            0.45 * sff * (best_pos[d] - xi[d]) +
            0.35 * r2 * sff * (xj[d] - xk[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.08 * sff
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < 0.85 {
        // regeneration: only a random subset of the dimensions regrows
        // toward the global best
        for d in 0..<dim {
          if RNG::next(current_rng) < 0.72 {
            let nv = xi[d] +
              2.0 * sff * (best_pos[d] - xi[d]) +
              (2.0 * RNG::next(current_rng) - 1.0) * span * 0.015 * sff
            cand.push(bounds.clamp(nv))
          } else {
            cand.push(xi[d])
          }
        }
        // autotomy: fine jitter, occasionally a wide arm twitch
      } else if r3 < 0.12 {
        for d in 0..<dim {
          let nv = xi[d] +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.30 * sff
          cand.push(bounds.clamp(nv))
        }
      } else {
        for d in 0..<dim {
          let nv = xi[d] +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.05 * sff * sff
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Tiger Beetle Optimization (2023) =====

///|
pub struct TBOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_tbo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> TBOConfig {
  TBOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Tiger Beetle Optimization (2023).  Each beetle keeps a persistent prey
/// target instead of drawing a fresh reference every round, with the chase
/// factor tbf = e^{-t/2500} shrinking all strides:
///   * chase - keep pursuing the same prey target while it stays better than
///     the beetle, with a differential kick, a weak pull toward the global
///     best and a jitter;
///   * ambush - stay near the burrow and refine with a fine jitter, which
///     keeps the swarm diverse;
///   * relocate - pick a new prey and lunge toward it with a wide excursion.
/// Whenever a chase fails to improve the beetle, its prey target is replaced
/// by a fresh random one (failure-triggered retargeting), so a beetle does
/// not stay locked on a stale target.
pub fn tiger_beetle_optimization(
  config : TBOConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  // every beetle starts with its own persistent prey target
  let prey : Array[Int32] = []
  for _i in 0..<pop_size {
    prey.push(
      (RNG::next(current_rng) * pop_size.to_double()).to_int() % pop_size,
    )
  }

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let old_fit = fits[i]
      let tbf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      let mut chased = false
      if r1 < 0.55 {
        // chase: keep the same prey while it is still worth pursuing; if the
        // target has become worse than the beetle, chase the global best
        let promising = fits[prey[i]] <= old_fit
        let xp = if promising { pop[prey[i]] } else { best_pos }
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let k = (r3 * pop_size.to_double()).to_int() % pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            1.4 * tbf * (xp[d] - xi[d]) +
            0.3 * tbf * (best_pos[d] - xi[d]) +
            0.4 * r2 * tbf * (xj[d] - xk[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.06 * tbf
          cand.push(bounds.clamp(nv))
        }
        chased = true
      } else if r1 < 0.85 {
        // ambush: stay near the burrow, a fine jitter keeps diversity
        for d in 0..<dim {
          let nv = xi[d] +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.08 * tbf * tbf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // relocate: pick a fresh prey and lunge toward it
        let p = (r2 * pop_size.to_double()).to_int() % pop_size
        prey[i] = p
        let xp = pop[p]
        for d in 0..<dim {
          let nv = xi[d] +
            (xp[d] - xi[d]) * (0.3 + 0.6 * r3) * tbf +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.10 * tbf
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
      evaluations = evaluations + 1
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
      // failure-triggered retargeting: a failed chase means the prey is stale
      if chased && fv >= old_fit {
        prey[i] = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== Lyrebird Optimization Algorithm (2023) =====

///|
pub struct LyrebirdConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_lyrebird_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> LyrebirdConfig {
  LyrebirdConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Lyrebird Optimization Algorithm (2023).  The mimicry factor
/// lbf = e^{-t/2500} shrinks all strides as evaluations are spent:
///   * mimicry - a contiguous block of the song (a random half of the
///     dimensions) is imitated from the better of two random tutors, while
///     the remaining dimensions keep a pull toward the global best, so the
///     song is assembled from a borrowed phrase plus its own best phrase;
///   * escape - flee a randomly chosen threat, which keeps the flock diverse;
///   * refine - a fine jitter around the global best tightens the search.
pub fn lyrebird_optimization(
  config : LyrebirdConfig,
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
  let span = bounds.max - bounds.min
  let block_len = if dim / 2 < 1 { 1 } else { dim / 2 }

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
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
      let lbf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < 0.55 {
        // mimicry: borrow a contiguous phrase from a random tutor
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let k = (r3 * pop_size.to_double()).to_int() % pop_size
        let tutor = if fits[j] <= fits[k] { pop[j] } else { pop[k] }
        let start = (r2 * dim.to_double()).to_int() % dim
        for d in 0..<dim {
          let in_block = if start + block_len <= dim {
            d >= start && d < start + block_len
          } else {
            d >= start || d < start + block_len - dim
          }
          if in_block {
            let nv = xi[d] +
              1.1 * lbf * (tutor[d] - xi[d]) +
              (2.0 * RNG::next(current_rng) - 1.0) * span * 0.08 * lbf
            cand.push(bounds.clamp(nv))
          } else {
            let nv = xi[d] +
              0.9 * lbf * (best_pos[d] - xi[d]) +
              (2.0 * RNG::next(current_rng) - 1.0) * span * 0.04 * lbf
            cand.push(bounds.clamp(nv))
          }
        }
      } else if r1 < 0.80 {
        // escape: flee a random threat
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let xt = pop[j]
        for d in 0..<dim {
          let nv = xi[d] +
            0.5 * r2 * lbf * (xi[d] - xt[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.06 * lbf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // refine: a fine jitter around the global best
        for d in 0..<dim {
          let nv = xi[d] +
            1.3 * lbf * (best_pos[d] - xi[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.02 * lbf
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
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

// ===== Social Emotional Optimization Algorithm (2010) =====

///|
pub struct SEOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_seoa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SEOAConfig {
  SEOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Social Emotional Optimization Algorithm (2010).  Every individual keeps an
/// emotional state emotion_i in [0.05, 1] that rises after a successful move
/// and falls after a failed one, while the social factor esf = e^{-t/2500}
/// shrinks all strides:
///   * aggressive - with probability emotion_i the individual attacks toward
///     the global best, with a differential kick and a jitter;
///   * defensive - otherwise it retreats from a random peer and jitters, which
///     keeps the population diverse and lets anxious individuals explore.
/// Confident (successful) individuals thus exploit more, while anxious ones
/// keep exploring.
pub fn social_emotional_optimization(
  config : SEOAConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  // initial emotional states are spread in [0.3, 0.7)
  let emotion : Array[Double] = []
  for _i in 0..<pop_size {
    emotion.push(0.3 + 0.4 * RNG::next(current_rng))
  }

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let old_fit = fits[i]
      let esf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < emotion[i] {
        // aggressive behavior: attack toward the global best
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let k = (r3 * pop_size.to_double()).to_int() % pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            1.6 * esf * (best_pos[d] - xi[d]) +
            0.45 * r2 * esf * (xj[d] - xk[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.05 * esf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // defensive behavior: retreat from a random peer
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let xj = pop[j]
        for d in 0..<dim {
          let nv = xi[d] +
            0.6 * r2 * esf * (xi[d] - xj[d]) +
            0.2 * esf * (best_pos[d] - xi[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.06 * esf
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
      evaluations = evaluations + 1
      // emotional update from the success or failure of the move
      if fv < old_fit {
        emotion[i] = min(1.0, emotion[i] + 0.3)
      } else {
        emotion[i] = max(0.05, emotion[i] - 0.2)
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

// ===== Guineafowl Optimizer (2022) =====

///|
pub struct GuineafowlConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_guineafowl_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GuineafowlConfig {
  GuineafowlConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Guineafowl Optimizer (2022).  The flock carries a shared alarm counter that
/// rises on every round without improvement and resets whenever the best
/// feeding spot improves, while the foraging factor gff = e^{-t/2500} shrinks
/// all strides:
///   * forage - head for the best feeding spot with a differential kick and a
///     jitter;
///   * patrol - a fine jitter that keeps the flock diverse;
///   * regroup - drift back toward the flock centroid;
///   * startle - once the alarm reaches the threshold, the whole flock
///     scatters away from the centroid for one round, then the alarm resets.
/// The population-level alarm counter (rather than a per-individual memory or
/// a per-step probability) is what synchronises the collective escape.
pub fn guineafowl_optimization(
  config : GuineafowlConfig,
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
  let span = bounds.max - bounds.min

  let pop : Array[Array[Double]] = []
  let fits : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  fits.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    fits.push(v)
    if v < best_val {
      best_val = v
      best_pos = p
    }
  }

  let inv_pop = 1.0 / pop_size.to_double()
  let mut alarm = 0

  while evaluations < max_evals {
    // flock centroid for regrouping and startle directions
    let centroid : Array[Double] = []
    for _d in 0..<dim {
      centroid.push(0.0)
    }
    for i in 0..<pop_size {
      for d in 0..<dim {
        centroid[d] = centroid[d] + pop[i][d]
      }
    }
    for d in 0..<dim {
      centroid[d] = centroid[d] * inv_pop
    }

    let start_best = best_val
    let scattered = alarm >= 5
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      let gff = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if scattered {
        // flock startle: scatter away from the flock centre
        for d in 0..<dim {
          let nv = xi[d] +
            1.0 * gff * (xi[d] - centroid[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.20 * gff
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < 0.65 {
        // forage: head for the best feeding spot
        let j = (r2 * pop_size.to_double()).to_int() % pop_size
        let k = (r3 * pop_size.to_double()).to_int() % pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            1.5 * gff * (best_pos[d] - xi[d]) +
            0.45 * r2 * gff * (xj[d] - xk[d]) +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.06 * gff
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < 0.85 {
        // patrol: a fine jitter keeps the flock diverse
        for d in 0..<dim {
          let nv = xi[d] +
            (2.0 * RNG::next(current_rng) - 1.0) * span * 0.05 * gff * gff
          cand.push(bounds.clamp(nv))
        }
      } else {
        // regroup: drift back toward the flock centre
        for d in 0..<dim {
          let nv = xi[d] +
            0.8 * gff * (centroid[d] - xi[d]) +
            (2.0 * r2 - 1.0) * span * 0.03 * gff
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      fits[i] = fv
      evaluations = evaluations + 1
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }

    // shared alarm: reset on improvement, rise on stagnation
    if best_val < start_best {
      alarm = 0
    } else {
      alarm = alarm + 1
    }
    if scattered {
      alarm = 0
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}
