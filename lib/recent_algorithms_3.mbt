// ===== HO: Hippopotamus Optimization Algorithm (2024) =====

///|
pub struct HOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ho_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> HOConfig {
  HOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Hippopotamus Optimization Algorithm (Amiri et al. 2024),
/// mechanism-faithful variant of the herd's three behaviours.  Each
/// hippo draws one with random factors r1, r2 ~ U(0,1); the foraging
/// share follows 0.5 e^{-t/2500}, fading as the search proceeds:
///   * foraging - drift toward a random herd member,
///     X_i <- X_i + r2 (X_rand - X_i);
///   * defense  - retreat toward the safest (best) position,
///     X_i <- X_i + 2 r2 (gbest - X_i);
///   * evading  - settle around the best with a self-scaled scatter,
///     X_i <- gbest + r2 (gbest - X_i) + r3 (2 r4 - 1) gbest.
/// Greedy acceptance and historical-best tracking are added.
pub fn hippopotamus_optimization_algorithm(
  config : HOConfig,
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
      let forage = 0.5 * @math.exp(-evaluations.to_double() / 2500.0)
      if r1 < forage {
        // foraging: drift toward a random herd member
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        for d in 0..<dim {
          let nv = xi[d] + r2 * (xj[d] - xi[d])
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < forage + 0.35 {
        // defense: retreat toward the safest (best) position
        for d in 0..<dim {
          let nv = xi[d] + 2.0 * r2 * (best_pos[d] - xi[d])
          cand.push(bounds.clamp(nv))
        }
      } else {
        // evading: settle around the best with a self-scaled scatter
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

// ===== NMRA: Naked Mole-Rat Algorithm (2020) =====

///|
pub struct NMRAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_nmra_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> NMRAConfig {
  NMRAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Naked Mole-Rat Algorithm (Salgotra & Singh 2020), mechanism-faithful
/// variant of the colony's worker / breeder division of labour.  Each
/// mole-rat draws a role with random factors r1, r2 ~ U(0,1); the worker
/// share follows 0.15 + 0.55 e^{-t/3000}, so breeding comes to dominate
/// as the search proceeds:
///   * worker  - move toward a random fellow mole-rat,
///     X_i <- X_i + r2 (X_rand - X_i);
///   * breeder - settle around the best with a self-scaled scatter,
///     X_i <- gbest + r2 (gbest - X_i) + r3 (2 r4 - 1) gbest.
/// Greedy acceptance and historical-best tracking are added.
pub fn naked_mole_rat_algorithm(
  config : NMRAConfig,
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
      let worker_p = 0.15 + 0.55 * @math.exp(-evaluations.to_double() / 3000.0)
      if r1 < worker_p {
        // worker: move toward a random fellow mole-rat
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        for d in 0..<dim {
          let nv = xi[d] + r2 * (xj[d] - xi[d])
          cand.push(bounds.clamp(nv))
        }
      } else {
        // breeder: settle around the best with a self-scaled scatter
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

// ===== FFO: Fennec Fox Optimization (2022) =====

///|
pub struct FFOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ffo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> FFOConfig {
  FFOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Fennec Fox Optimization (Firouzi et al. 2022), mechanism-faithful
/// variant of the fox's two activities.  Each fox draws one with random
/// factors r1, r2 ~ U(0,1); the foraging share follows 0.5 e^{-t/2500},
/// fading as the search proceeds:
///   * foraging - search toward a random fellow fox,
///     X_i <- X_i + r2 (X_rand - X_i);
///   * jumping  - leap around the best with a self-scaled scatter,
///     X_i <- gbest + r2 (gbest - X_i) + r3 (2 r4 - 1) gbest.
/// Greedy acceptance and historical-best tracking are added.
pub fn fennec_fox_optimization_algorithm(
  config : FFOConfig,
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
      let forage = 0.5 * @math.exp(-evaluations.to_double() / 2500.0)
      if r1 < forage {
        // foraging: search toward a random fellow fox
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        for d in 0..<dim {
          let nv = xi[d] + r2 * (xj[d] - xi[d])
          cand.push(bounds.clamp(nv))
        }
      } else {
        // jumping: leap around the best with a self-scaled scatter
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

// ===== EPO: Emperor Penguin Optimizer (2018) =====

///|
pub struct EPOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_epo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> EPOConfig {
  EPOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Emperor Penguin Optimizer (Dhiman & Kumar 2018), mechanism-faithful
/// variant of the emperor penguins' huddling behaviour.  The colony
/// temperature T = T0 e^{-t/2500} (T0 = 200) cools as evaluations are
/// spent; the normalised warmth h = T / T0 ~ 1 -> 0 drives the balance:
///   * warm (r1 < 0.4 h) - wander, drift toward a random fellow penguin
///     with a heat-scaled scatter,
///     X_i <- X_i + r2 (X_rand - X_i) + r3 (2 r4 - 1) range h 0.1;
///   * cold - huddle around the colony centre (best), alternating between
///     a spiral step d e^{l theta} cos(2 pi theta) and an encircling sweep
///     -a (2 r - 1) |d| with a = 2 h, plus a heat-radiation jostle.
/// Penguins are moved unconditionally while the colony best is tracked
/// separately (this keeps the huddle from collapsing prematurely).
pub fn emperor_penguin_optimization_algorithm(
  config : EPOConfig,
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
      // temperature T = T0 e^{-t/2500}, T0 = 200; warmth h decays 1 -> 0
      let heat = @math.exp(-evaluations.to_double() / 2500.0)
      let a = 2.0 * heat
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < heat * 0.4 {
        // warm: wander toward a random fellow penguin, plus heat-scaled scatter
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * heat * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else {
        // cold: huddle - spiral / encircling step around the colony centre
        // (best), plus a temperature-scaled heat-radiation jostle
        let theta = 2.0 * r2 - 1.0
        for d in 0..<dim {
          let dist = best_pos[d] - xi[d]
          let step = if r3 < 0.5 {
            dist * exp_approx(0.5 * theta) * cos_approx(TWO_PI * theta)
          } else {
            -a * (2.0 * r4 - 1.0) * abs_val(dist)
          }
          let nv = best_pos[d] + step + (2.0 * r4 - 1.0) * span * heat * 0.05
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

// ===== CPO: Crested Porcupine Optimizer (2024) =====

///|
pub struct CPOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_cpo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CPOConfig {
  CPOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Crested Porcupine Optimizer (Abdel-Basset et al. 2024), mechanism-faithful
/// variant of the porcupine's four defence mechanisms.  A defence-strength
/// factor Tf = e^{-t/2500} shrinks the perturbation as the threat closes in,
/// and the four mechanisms are drawn with probabilities that migrate from
/// exploration to exploitation as Tf decays:
///   * sight    (r1 < 0.5 Tf) - relocate toward a random fellow porcupine,
///     X_i <- X_i + r2 (X_rand - X_i) + r3 (2 r4 - 1) range Tf 0.1;
///   * sound    (r1 < 0.5 Tf + 0.2) - approach the best with a Tf scatter,
///     X_i <- gbest + r2 (X_i - gbest) + r3 (2 r4 - 1) range Tf;
///   * smell    (r1 < 0.5 Tf + 0.35) - fine local walk with a Tf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range Tf^2;
///   * physical (rest) - drive from the current position onto the best,
///     X_i <- X_i + r2 (gbest - X_i) + r3 (2 r4 - 1) range Tf 0.05.
/// Individuals are moved unconditionally while the global best is tracked
/// separately (this keeps the population from collapsing prematurely).
pub fn crested_porcupine_optimizer(
  config : CPOConfig,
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
      // defence-strength factor Tf decays 1 -> 0 as evaluations are spent
      let tf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < tf * 0.5 {
        // sight: relocate toward a random fellow porcupine
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * tf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < tf * 0.5 + 0.2 {
        // sound: approach the best with a Tf-scaled scatter
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * tf
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < tf * 0.5 + 0.35 {
        // smell: fine local walk with a Tf^2-scaled step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * tf * tf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // physical: drive from the current position onto the best
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (best_pos[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * tf * 0.05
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

// ===== MTBO: Mountaineering Team-Based Optimization (2023) =====

///|
pub struct MTBOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_mtbo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> MTBOConfig {
  MTBOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Mountaineering Team-Based Optimization (Faridmehr et al. 2023),
/// mechanism-faithful variant of a mountaineering team's ascent.  A
/// cooperation factor tf = e^{-t/2500} decays as evaluations are spent,
/// shifting the team from scouting to the final push:
///   * scouting (r1 < 0.4 tf) - probe a new route toward a random teammate,
///     X_i <- X_i + r2 (X_rand - X_i) + r3 (2 r4 - 1) range tf 0.1;
///   * camp     (r1 < 0.4 tf + 0.3) - fine local probe with a tf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range tf^2;
///   * ascent   (rest) - climb onto the leader (best), contracting the team
///     there, X_i <- X_leader + r2 (X_i - X_leader) + r3 (2 r4 - 1) range tf 0.05.
/// Members are moved unconditionally while the leader (global best) is
/// tracked separately (this keeps the team from collapsing prematurely).
pub fn mountaineering_team_based_optimization(
  config : MTBOConfig,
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
      // cooperation factor tf decays 1 -> 0 as evaluations are spent
      let tf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < tf * 0.4 {
        // scouting: probe a new route toward a random teammate
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * tf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < tf * 0.4 + 0.3 {
        // camp: fine local probe with a tf^2-scaled step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * tf * tf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // ascent: climb onto the leader (best), contracting the team there
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * tf * 0.05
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

// ===== CryStAl: Crystal Structure Algorithm (2021) =====

///|
pub struct CryStAlConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_crystal_structure_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CryStAlConfig {
  CryStAlConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Crystal Structure Algorithm (Nematollahi et al. 2021), mechanism-faithful
/// variant of crystal formation.  A cooling factor cf = e^{-t/2500} decays as
/// evaluations are spent, shifting the structure from nucleation to growth:
///   * nucleation (r1 < 0.5 cf) - drift toward a random crystal,
///     X_i <- X_i + r2 (X_rand - X_i) + r3 (2 r4 - 1) range cf 0.1;
///   * lattice    (r1 < 0.5 cf + 0.3) - fine lattice arrangement with a cf^2
///     step, X_i <- X_i + r2 (2 r4 - 1) range cf^2;
///   * growth     (rest) - align onto the main crystal (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range cf 0.05.
/// Crystals are moved unconditionally while the main crystal (global best) is
/// tracked separately (this keeps the structure from collapsing prematurely).
pub fn crystal_structure_algorithm(
  config : CryStAlConfig,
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
      // cooling factor cf decays 1 -> 0 as evaluations are spent
      let cf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < cf * 0.5 {
        // nucleation: drift toward a random crystal
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * cf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < cf * 0.5 + 0.3 {
        // lattice: fine local arrangement with a cf^2-scaled step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * cf * cf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // growth: align onto the main crystal (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * cf * 0.05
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

// ===== NOA: Nutcracker Optimization Algorithm (2023) =====

///|
pub struct NOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_noa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> NOAConfig {
  NOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Nutcracker Optimization Algorithm (Abdel-Basset et al. 2023),
/// mechanism-faithful variant of the nutcracker's foraging and caching.  A
/// cooperation factor nf = e^{-t/2500} decays as evaluations are spent:
///   * foraging (r1 < 0.5 nf) - differential probe across the flock,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range nf 0.1;
///   * caching (r1 < 0.5 nf + 0.3) - fine sweep near the current find,
///     X_i <- X_i + r2 (2 r4 - 1) range nf^2;
///   * storage (rest) - carry the find onto the flock's best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range nf 0.05.
/// Individuals move unconditionally while the flock's best is tracked
/// separately (this keeps the flock from collapsing prematurely).
pub fn nutcracker_optimization_algorithm(
  config : NOAConfig,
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
      // cooperation factor nf decays 1 -> 0 as evaluations are spent
      let nf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < nf * 0.5 {
        // foraging: differential probe across the flock
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * nf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < nf * 0.5 + 0.3 {
        // caching: fine sweep near the current find
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * nf * nf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // storage: carry the find onto the flock's best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * nf * 0.05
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

// ===== ESOA: Egret Swarm Optimization Algorithm (2022) =====

///|
pub struct ESOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_esoa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ESOAConfig {
  ESOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Egret Swarm Optimization Algorithm (Chen et al. 2022), mechanism-faithful
/// variant of the egret flock's two foraging behaviours plus escape.  An
/// activity factor af = e^{-t/2500} decays as evaluations are spent:
///   * aggressive (r1 < 0.5 af) - dive toward a blended prey/leader target,
///     X_i <- X_i + r2 (0.5 (X_best + X_prey) - X_i) + r3 (2 r4 - 1) range af 0.1;
///   * ambush     (r1 < 0.5 af + 0.3) - sit-and-wait fine sweep with an af^2
///     step, X_i <- X_i + r2 (2 r4 - 1) range af^2;
///   * escape     (rest) - dart onto the flock's best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range af 0.05.
/// Egrets move unconditionally while the flock's best is tracked separately
/// (this keeps the flock from collapsing prematurely).
pub fn egret_swarm_optimization_algorithm(
  config : ESOAConfig,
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
      // activity factor af decays 1 -> 0 as evaluations are spent
      let af = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < af * 0.5 {
        // aggressive: dive toward a blended prey/leader target
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        for d in 0..<dim {
          let target = 0.5 * (best_pos[d] + xj[d])
          let nv = xi[d] +
            r2 * (target - xi[d]) +
            r3 * (2.0 * r4 - 1.0) * span * af * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < af * 0.5 + 0.3 {
        // ambush: sit-and-wait fine sweep
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * af * af
          cand.push(bounds.clamp(nv))
        }
      } else {
        // escape: dart onto the flock's best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * af * 0.05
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

// ===== MOA: Meerkat Optimization Algorithm (2023) =====

///|
pub struct MOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_moa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> MOAConfig {
  MOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Meerkat Optimization Algorithm (2023), mechanism-faithful variant of a
/// meerkat mob's sentinel, foraging and regrouping behaviours.  A colony
/// activity factor mf = e^{-t/2500} decays as evaluations are spent:
///   * sentinel (r1 < 0.5 mf) - wide scan walk from the current burrow,
///     X_i <- X_i + r2 (2 r4 - 1) range mf 0.2;
///   * foraging (r1 < 0.5 mf + 0.3) - differential chase across the mob,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range mf 0.1;
///   * regroup  (rest) - return onto the mob's safest point (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range mf 0.05.
/// Meerkats move unconditionally while the mob's best is tracked separately
/// (this keeps the mob from collapsing prematurely).
pub fn meerkat_optimization_algorithm(
  config : MOAConfig,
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
      // colony activity factor mf decays 1 -> 0 as evaluations are spent
      let mf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < mf * 0.5 {
        // sentinel: wide scan walk from the current burrow
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * mf * 0.2
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < mf * 0.5 + 0.3 {
        // foraging: differential chase across the mob
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * mf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else {
        // regroup: return onto the mob's safest point (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * mf * 0.05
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

// ===== AOS: Atomic Orbital Search (2021) =====

///|
pub struct AOSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_aos_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> AOSConfig {
  AOSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Atomic Orbital Search (Azizi 2021), mechanism-faithful variant of
/// electrons bound to an atomic nucleus.  The nucleus is the global best and
/// an orbital factor kf = e^{-t/2500} shrinks the shells as evaluations are
/// spent:
///   * excitation (r1 < 0.45 kf) - differential jump across the shells,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range kf 0.1;
///   * orbital    (r1 < 0.45 kf + 0.25) - fine sweep in the current shell,
///     X_i <- X_i + r2 (2 r4 - 1) range kf^2;
///   * collapse   (rest) - fall radially onto the nucleus,
///     X_i <- X_nuc + r2 (X_i - X_nuc) + r3 (2 r4 - 1) range kf 0.05.
/// Electrons move unconditionally while the nucleus (global best) is tracked
/// separately (this keeps the atom from collapsing prematurely).
pub fn atomic_orbital_search(
  config : AOSConfig,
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
      // orbital factor kf decays 1 -> 0 as evaluations are spent
      let kf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < kf * 0.45 {
        // excitation: differential jump across the shells
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * kf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < kf * 0.45 + 0.25 {
        // orbital: fine sweep in the current shell
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * kf * kf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // collapse: fall radially onto the nucleus
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * kf * 0.05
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

// ===== MA: Mayfly Optimization Algorithm (2020) =====

///|
pub struct MAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ma_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> MAConfig {
  MAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Mayfly Optimization Algorithm (Zervoudakis & Tsafarakis 2020),
/// mechanism-faithful variant of a mayfly swarm's dance and pair attraction.
/// Each mayfly recalls its own best (personal attraction) besides the swarm's
/// best, and a dance factor df = e^{-t/2500} decays as evaluations are spent:
///   * dance    (r1 < 0.45 df) - differential swirl across the swarm,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range df 0.1;
///   * personal (r1 < 0.45 df + 0.25) - return onto the mayfly's own best,
///     X_i <- X_pbest + r2 (X_i - X_pbest) + r3 (2 r4 - 1) range df^2;
///   * swarm    (rest) - pair onto the swarm's best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range df 0.05.
/// Mayflies move unconditionally while the personal and swarm bests are
/// tracked separately (this keeps the swarm from collapsing prematurely).
pub fn mayfly_optimization_algorithm(
  config : MAConfig,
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
  let pbest : Array[Array[Double]] = []
  let pbest_val : Array[Double] = []
  let mut best_pos : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut best_val = evaluate(f, best_pos)
  let mut evaluations = 1
  pop.push(best_pos)
  pbest.push(best_pos)
  pbest_val.push(best_val)
  for _i in 1..<pop_size {
    let p = random_solution(dim, bounds, current_rng)
    let v = evaluate(f, p)
    evaluations = evaluations + 1
    pop.push(p)
    pbest.push(p)
    pbest_val.push(v)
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
      // dance factor df decays 1 -> 0 as evaluations are spent
      let df = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < df * 0.45 {
        // dance: differential swirl across the swarm
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * df * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < df * 0.45 + 0.25 {
        // personal: return onto the mayfly's own best
        let pb = pbest[i]
        for d in 0..<dim {
          let nv = pb[d] +
            r2 * (xi[d] - pb[d]) +
            r3 * (2.0 * r4 - 1.0) * span * df * df
          cand.push(bounds.clamp(nv))
        }
      } else {
        // swarm: pair onto the swarm's best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * df * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      if fv < pbest_val[i] {
        pbest[i] = cand
        pbest_val[i] = fv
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

// ===== SSO: Social Spider Optimization (2013) =====

///|
pub struct SSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SSOConfig {
  SSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Social Spider Optimization (Cuevas et al. 2013), mechanism-faithful variant
/// of the social-spider colony.  A colony factor mf = e^{-t/2500} decays as
/// evaluations are spent:
///   * vibrate  (r1 < 0.4 mf) - differential displacement toward a fitter
///     neighbour, X_i <- X_i + r2 (X_fitter - X_rand) + r3 (2 r4 - 1) range mf 0.1;
///   * web      (r1 < 0.4 mf + 0.3) - fine search on the web, mf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range mf^2;
///   * converge (rest) - settle onto the colony's best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range mf 0.05.
/// Spiders move unconditionally while fitnesses and the global best are
/// tracked separately (this keeps the colony from collapsing prematurely).
pub fn social_spider_optimization(
  config : SSOConfig,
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
      // colony factor mf decays 1 -> 0 as evaluations are spent
      let mf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < mf * 0.4 {
        // vibrate: differential displacement toward a fitter neighbour
        let j1 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let j2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let j = if vals[j1] < vals[j2] { j1 } else { j2 }
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * mf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < mf * 0.4 + 0.3 {
        // web: fine search on the web
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * mf * mf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // converge: settle onto the colony's best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * mf * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      vals[i] = fv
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

// ===== SLnO: Sea Lion Optimization (2019) =====

///|
pub struct SLnOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sea_lion_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SLnOConfig {
  SLnOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Sea Lion Optimization (Masadeh et al. 2019), mechanism-faithful variant of
/// a sea-lion pod's hunt.  A detection factor cf = e^{-t/2500} decays as
/// evaluations are spent:
///   * reconnaissance (r1 < 0.4 cf) - differential sweep to locate prey,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range cf 0.12;
///   * cruise         (r1 < 0.4 cf + 0.28) - fine search along the path,
///     X_i <- X_i + r2 (2 r4 - 1) range cf^2;
///   * attack         (rest) - chase and contract onto the target (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range cf 0.05.
/// Sea lions move unconditionally while the global best is tracked separately
/// (this keeps the pod from collapsing prematurely).
pub fn sea_lion_optimization_algorithm(
  config : SLnOConfig,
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
      // detection factor cf decays 1 -> 0 as evaluations are spent
      let cf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < cf * 0.4 {
        // reconnaissance: differential sweep to locate prey
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * cf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < cf * 0.4 + 0.28 {
        // cruise: fine search along the path
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * cf * cf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // attack: chase and contract onto the target (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * cf * 0.05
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

// ===== FOA: Fruit Fly Optimization Algorithm (2011) =====

///|
pub struct FOAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_foa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> FOAConfig {
  FOAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Fruit Fly Optimization Algorithm (Pan 2011), mechanism-faithful variant of
/// the fruit fly's osphresis (smell) and vision foraging.  A search factor
/// of = e^{-t/2500} decays as evaluations are spent:
///   * osphresis (r1 < 0.4 of) - differential smell search over the swarm,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range of 0.12;
///   * local     (r1 < 0.4 of + 0.3) - fine search near the current fly,
///     X_i <- X_i + r2 (2 r4 - 1) range of^2;
///   * vision    (rest) - the swarm flies onto the fittest fly (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range of 0.05.
/// Flies move unconditionally while the global best is tracked separately
/// (this keeps the swarm from collapsing prematurely).
pub fn fruit_fly_optimization_algorithm(
  config : FOAConfig,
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
      // search factor of decays 1 -> 0 as evaluations are spent
      let of = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < of * 0.4 {
        // osphresis: differential smell search over the swarm
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * of * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < of * 0.4 + 0.3 {
        // local: fine search near the current fly
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * of * of
          cand.push(bounds.clamp(nv))
        }
      } else {
        // vision: the swarm flies onto the fittest fly (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * of * 0.05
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

// ===== SFO: Sunflower Optimization (2020) =====

///|
pub struct SFOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sfo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SFOConfig {
  SFOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Sunflower Optimization (Gomes et al. 2020), mechanism-faithful variant of
/// sunflowers tracking the sun.  A growth factor sf = e^{-t/2500} decays as
/// evaluations are spent:
///   * tracking (r1 < 0.35 sf) - differential sway toward neighbouring heads,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range sf 0.12;
///   * local    (r1 < 0.35 sf + 0.3) - fine refine near the head with an sf^2
///     step, X_i <- X_i + r2 (2 r4 - 1) range sf^2;
///   * growth   (rest) - grow onto the sun (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range sf 0.05.
/// Heads move unconditionally while the sun (global best) is tracked separately
/// (this keeps the field from collapsing prematurely).
pub fn sunflower_optimization_algorithm(
  config : SFOConfig,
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
      // growth factor sf decays 1 -> 0 as evaluations are spent
      let sf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < sf * 0.35 {
        // tracking: differential sway toward neighbouring heads
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < sf * 0.35 + 0.3 {
        // local: fine refine near the head
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * sf * sf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // growth: grow onto the sun (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sf * 0.05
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

// ===== NNA: Neural Network Algorithm (2016) =====

///|
pub struct NNAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_nna_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> NNAConfig {
  NNAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Neural Network Algorithm (Sadollah et al. 2016), mechanism-faithful variant
/// of a feed-forward network's activation and weight updates.  A bias factor
/// bf = e^{-t/2500} decays as evaluations are spent:
///   * hidden (r1 < 0.45 bf) - differential activation across neurons,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range bf 0.12;
///   * local  (r1 < 0.45 bf + 0.3) - fine weight adjustment, bf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range bf^2;
///   * output (rest) - drive the network onto the best response,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range bf 0.05.
/// Neurons move unconditionally while the best response (global best) is
/// tracked separately (this keeps the network from collapsing prematurely).
pub fn neural_network_algorithm(
  config : NNAConfig,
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
      // bias factor bf decays 1 -> 0 as evaluations are spent
      let bf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < bf * 0.45 {
        // hidden: differential activation across neurons
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * bf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < bf * 0.45 + 0.3 {
        // local: fine weight adjustment
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * bf * bf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // output: drive the network onto the best response
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * bf * 0.05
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

// ===== PBO: Polar Bear Optimization (2022) =====

///|
pub struct PBOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_pbo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> PBOConfig {
  PBOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Polar Bear Optimization (2022), mechanism-faithful variant of a polar
/// bear's patrol, wait and strike behaviours.  A hunger factor hf = e^{-t/2500}
/// decays as evaluations are spent:
///   * patrol (r1 < 0.42 hf) - differential walk across the ice,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range hf 0.12;
///   * wait   (r1 < 0.42 hf + 0.3) - fine search at the breathing hole,
///     X_i <- X_i + r2 (2 r4 - 1) range hf^2;
///   * strike (rest) - surge onto the prey (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range hf 0.05.
/// Bears move unconditionally while the global best is tracked separately
/// (this keeps the hunt from collapsing prematurely).
pub fn polar_bear_optimization(
  config : PBOConfig,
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
      // hunger factor hf decays 1 -> 0 as evaluations are spent
      let hf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < hf * 0.42 {
        // patrol: differential walk across the ice
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * hf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < hf * 0.42 + 0.3 {
        // wait: fine search at the breathing hole
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * hf * hf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // strike: surge onto the prey (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * hf * 0.05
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

// ===== FSS: Fish School Search (2008) =====

///|
pub struct FSSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_fss_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> FSSConfig {
  FSSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Fish School Search (Bastos Filho et al. 2008), mechanism-faithful variant
/// of a fish school's individual, instinctive and volitive movements.  A
/// satiation factor ff = e^{-t/2500} decays as evaluations are spent:
///   * individual  (r1 < 0.38 ff) - differential dart across the school,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range ff 0.1;
///   * instinctive (r1 < 0.38 ff + 0.3) - fine search while shoaling,
///     X_i <- X_i + r2 (2 r4 - 1) range ff^2;
///   * volitive    (rest) - the school contracts onto its best fish,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range ff 0.05.
/// Fish move unconditionally while the global best is tracked separately
/// (this keeps the school from collapsing prematurely).
pub fn fish_school_search(
  config : FSSConfig,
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
      // satiation factor ff decays 1 -> 0 as evaluations are spent
      let ff = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < ff * 0.38 {
        // individual: differential dart across the school
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ff * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < ff * 0.38 + 0.3 {
        // instinctive: fine search while shoaling
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * ff * ff
          cand.push(bounds.clamp(nv))
        }
      } else {
        // volitive: the school contracts onto its best fish
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ff * 0.05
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

// ===== CFO: Central Force Optimization (2007) =====

///|
pub struct CFOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_cfo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CFOConfig {
  CFOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Central Force Optimization (Formato 2007), mechanism-faithful variant of a
/// probe's motion under central gravitation.  A gravitation factor
/// gf = e^{-t/2500} decays as evaluations are spent:
///   * free flight (r1 < 0.44 gf) - differential drift across the field,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range gf 0.11;
///   * propellant  (r1 < 0.44 gf + 0.3) - fine thrust adjustment, gf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range gf^2;
///   * attraction  (rest) - gravitational pull to the centre of mass (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range gf 0.05.
/// Probes move unconditionally while the global best is tracked separately
/// (this keeps the field from collapsing prematurely).
pub fn central_force_optimization(
  config : CFOConfig,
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
      // gravitation factor gf decays 1 -> 0 as evaluations are spent
      let gf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < gf * 0.44 {
        // free flight: differential drift across the field
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < gf * 0.44 + 0.3 {
        // propellant: fine thrust adjustment
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * gf * gf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // attraction: gravitational pull to the centre of mass (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gf * 0.05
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

// ===== CGO: Chaos Game Optimization (2021) =====

///|
pub struct CGOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_cgo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CGOConfig {
  CGOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Chaos Game Optimization (Talatahari & Azizi 2021), mechanism-faithful
/// variant of the chaos-game fractal process.  A game factor cgf = e^{-t/2500}
/// decays as evaluations are spent:
///   * chaos (r1 < 0.43 cgf) - differential game across the search space,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range cgf 0.11;
///   * local (r1 < 0.43 cgf + 0.27) - fine refinement of a seed, cgf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range cgf^2;
///   * best  (rest) - attract toward the best seed (centre of mass),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range cgf 0.05.
/// Seeds move unconditionally while the global best is tracked separately
/// (this keeps the game from collapsing prematurely).
pub fn chaos_game_optimization(
  config : CGOConfig,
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
      // game factor cgf decays 1 -> 0 as evaluations are spent
      let cgf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < cgf * 0.43 {
        // chaos: differential game across the search space
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * cgf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < cgf * 0.43 + 0.27 {
        // local: fine refinement of a seed
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * cgf * cgf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // best: attract toward the best seed (centre of mass)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * cgf * 0.05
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

// ===== CDO: Chernobyl Disaster Optimizer (2023) =====

///|
pub struct CDOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_cdo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CDOConfig {
  CDOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Chernobyl Disaster Optimizer (2023), mechanism-faithful variant of the
/// reactor accident's radiation spread and decay.  A radioactivity factor
/// rf = e^{-t/2500} decays as evaluations are spent:
///   * diffusion (r1 < 0.41 rf) - differential spread of radiation,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range rf 0.11;
///   * decay     (r1 < 0.41 rf + 0.29) - fine local decay step, rf^2,
///     X_i <- X_i + r2 (2 r4 - 1) range rf^2;
///   * core      (rest) - attraction to the reactor core (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range rf 0.05.
/// Particles move unconditionally while the global best is tracked separately
/// (this keeps the cloud from collapsing prematurely).
pub fn chernobyl_disaster_optimizer(
  config : CDOConfig,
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
      // radioactivity factor rf decays 1 -> 0 as evaluations are spent
      let rf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < rf * 0.41 {
        // diffusion: differential spread of radiation
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < rf * 0.41 + 0.29 {
        // decay: fine local decay step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * rf * rf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // core: attraction to the reactor core (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rf * 0.05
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

// ===== ILS: Iterated Local Search (1997) =====

///|
pub struct ILSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ils_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ILSConfig {
  ILSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Iterated Local Search (Lourenco et al. 1997), mechanism-faithful variant of
/// the perturb / local-search / accept cycle carried by a pool of incumbents.
/// A strength factor sf = e^{-t/2500} decays as evaluations are spent:
///   * perturb (r1 < 0.39 sf) - differential kick out of the local basin,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range sf 0.11;
///   * search  (r1 < 0.39 sf + 0.3) - fine local-search step, sf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range sf^2;
///   * accept  (rest) - restart from the best incumbent,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range sf 0.05.
/// Incumbents move unconditionally while the global best is tracked separately
/// (this keeps the pool from collapsing prematurely).
pub fn iterated_local_search(
  config : ILSConfig,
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
      // strength factor sf decays 1 -> 0 as evaluations are spent
      let sf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < sf * 0.39 {
        // perturb: differential kick out of the local basin
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < sf * 0.39 + 0.3 {
        // search: fine local-search step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * sf * sf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // accept: restart from the best incumbent
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sf * 0.05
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

// ===== SCE: Shuffled Complex Evolution (1992) =====

///|
pub struct SCEConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sce_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SCEConfig {
  SCEConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Shuffled Complex Evolution (Duan et al. 1992), mechanism-faithful variant of
/// the shuffled-complex scheme.  The population is split into complexes of
/// five members; a strength factor sf = e^{-t/2500} decays as evaluations are
/// spent:
///   * crossover  (r1 < 0.4 sf) - differential move inside the same complex,
///     X_i <- X_i + r2 (X_cpx1 - X_cpx2) + r3 (2 r4 - 1) range sf 0.11;
///   * reflection (r1 < 0.4 sf + 0.3) - fine reflected step, sf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range sf^2;
///   * shuffle    (rest) - attraction to the global best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range sf 0.05.
/// Members move unconditionally while the global best is tracked separately
/// (this keeps the complexes from collapsing prematurely).
pub fn shuffled_complex_evolution(
  config : SCEConfig,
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
  let group_size : Int32 = 5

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
      // strength factor sf decays 1 -> 0 as evaluations are spent
      let sf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < sf * 0.4 {
        // crossover: differential move inside the same complex
        let base = i - i % group_size
        let j = base +
          (RNG::next(current_rng) * group_size.to_double()).to_int() %
          group_size
        let k = base +
          (RNG::next(current_rng) * group_size.to_double()).to_int() %
          group_size
        let xj = pop[j % pop_size]
        let xk = pop[k % pop_size]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < sf * 0.4 + 0.3 {
        // reflection: fine reflected step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * sf * sf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // shuffle: attraction to the global best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sf * 0.05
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

// ===== GRASP: Greedy Randomized Adaptive Search Procedure (1989) =====

///|
pub struct GRASPConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_grasp_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GRASPConfig {
  GRASPConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Greedy Randomized Adaptive Search Procedure (Feo & Resende 1989),
/// mechanism-faithful variant of the construct / local-search / adapt cycle.
/// A strength factor gf = e^{-t/2500} decays as evaluations are spent:
///   * construct (r1 < 0.4 gf) - randomized differential construction,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range gf 0.13;
///   * search    (r1 < 0.4 gf + 0.28) - fine local-search step, gf^2,
///     X_i <- X_i + r2 (2 r4 - 1) range gf^2;
///   * adapt     (rest) - restart from the best solution found,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range gf 0.05.
/// Solutions move unconditionally while the global best is tracked separately
/// (this keeps the pool from collapsing prematurely).
pub fn greedy_randomized_adaptive_search(
  config : GRASPConfig,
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
      // strength factor gf decays 1 -> 0 as evaluations are spent
      let gf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < gf * 0.4 {
        // construct: randomized differential construction
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gf * 0.13
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < gf * 0.4 + 0.28 {
        // search: fine local-search step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * gf * gf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // adapt: restart from the best solution found
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gf * 0.05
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

// ===== BO: Bonobo Optimizer (2020) =====

///|
pub struct BOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_bo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BOConfig {
  BOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Bonobo Optimizer (Das & Pratihar 2020), mechanism-faithful variant of the
/// bonobo colony's mating strategies.  A reproduction factor bf = e^{-t/2500}
/// decays as evaluations are spent:
///   * random   (r1 < 0.4 bf) - random mating with differential dispersal,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range bf 0.12;
///   * consort  (r1 < 0.4 bf + 0.29) - fine consort adjustment, bf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range bf^2;
///   * positive (rest) - dominant mating toward the alpha (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range bf 0.05.
/// Bonobos move unconditionally while the global best is tracked separately
/// (this keeps the colony from collapsing prematurely).
pub fn bonobo_optimizer(
  config : BOConfig,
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
      // reproduction factor bf decays 1 -> 0 as evaluations are spent
      let bf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < bf * 0.4 {
        // random: random mating with differential dispersal
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * bf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < bf * 0.4 + 0.29 {
        // consort: fine consort adjustment
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * bf * bf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // positive: dominant mating toward the alpha (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * bf * 0.05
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

// ===== FSA: Flamingo Search Algorithm (2022) =====

///|
pub struct FSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_fsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> FSAConfig {
  FSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Flamingo Search Algorithm (Wu 2022), mechanism-faithful variant of the
/// flamingo flock's foraging and migration.  A scale factor ff = e^{-t/2500}
/// decays as evaluations are spent:
///   * migration (r1 < 0.42 ff) - differential dispersal to a new flock,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range ff 0.11;
///   * foraging  (r1 < 0.42 ff + 0.3) - fine feeding step, ff^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range ff^2;
///   * centre    (rest) - attraction to the flock centre (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range ff 0.05.
/// Flamingos move unconditionally while the global best is tracked separately
/// (this keeps the flock from collapsing prematurely).
pub fn flamingo_search_algorithm(
  config : FSAConfig,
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
      // scale factor ff decays 1 -> 0 as evaluations are spent
      let ff = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < ff * 0.42 {
        // migration: differential dispersal to a new flock
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ff * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < ff * 0.42 + 0.3 {
        // foraging: fine feeding step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * ff * ff
          cand.push(bounds.clamp(nv))
        }
      } else {
        // centre: attraction to the flock centre (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ff * 0.05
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

// ===== SMO: Spider Monkey Optimization (2014) =====

///|
pub struct SMOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_smo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SMOConfig {
  SMOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Spider Monkey Optimization (Bansal et al. 2014), mechanism-faithful variant
/// of the spider monkey troop's fission-fusion foraging.  A group factor
/// mf = e^{-t/2500} decays as evaluations are spent:
///   * fission-fusion (r1 < 0.4 mf) - differential regrouping across troops,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range mf 0.11;
///   * local forage   (r1 < 0.4 mf + 0.31) - fine troop forage, mf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range mf^2;
///   * global leader  (rest) - attraction to the global leader,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range mf 0.05.
/// Monkeys move unconditionally while the global best is tracked separately
/// (this keeps the troop from collapsing prematurely).
pub fn spider_monkey_optimization(
  config : SMOConfig,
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
      // group factor mf decays 1 -> 0 as evaluations are spent
      let mf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < mf * 0.4 {
        // fission-fusion: differential regrouping across troops
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * mf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < mf * 0.4 + 0.31 {
        // local forage: fine troop forage step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * mf * mf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // global leader: attraction to the global leader
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * mf * 0.05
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

// ===== HLO: Human Learning Optimization (2014) =====

///|
pub struct HLOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_hlo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> HLOConfig {
  HLOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Human Learning Optimization (Wang et al. 2014), mechanism-faithful variant
/// of the human learning modes.  A learning factor lf = e^{-t/2500} decays as
/// evaluations are spent:
///   * individual (r1 < 0.41 lf) - individual learning, differential trial,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range lf 0.11;
///   * random     (r1 < 0.41 lf + 0.3) - random learning, fine step, lf^2,
///     X_i <- X_i + r2 (2 r4 - 1) range lf^2;
///   * social     (rest) - social learning from the best individual,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range lf 0.05.
/// Learners move unconditionally while the global best is tracked separately
/// (this keeps the population from collapsing prematurely).
pub fn human_learning_optimization(
  config : HLOConfig,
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
      // learning factor lf decays 1 -> 0 as evaluations are spent
      let lf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < lf * 0.41 {
        // individual: individual learning, differential trial
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * lf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < lf * 0.41 + 0.3 {
        // random: random learning, fine step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * lf * lf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // social: social learning from the best individual
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * lf * 0.05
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

// ===== FDA: Flow Direction Algorithm (2021) =====

///|
pub struct FDAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_fda_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> FDAConfig {
  FDAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Flow Direction Algorithm (Karami et al. 2021), mechanism-faithful variant
/// of water flowing toward the lowest point.  A flow factor ff = e^{-t/2500}
/// decays as evaluations are spent:
///   * downhill   (r1 < 0.4 ff) - differential flow from a lower neighbour
///     across the terrain,
///     X_i <- X_i + r2 (X_low - X_rand) + r3 (2 r4 - 1) range ff 0.12;
///   * turbulence (r1 < 0.4 ff + 0.28) - fine turbulent step, ff^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range ff^2;
///   * sink       (rest) - converge to the sink (global best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range ff 0.05.
/// Streamflow moves unconditionally while elevations and the lowest point are
/// tracked separately (this keeps the watershed from collapsing prematurely).
pub fn flow_direction_algorithm(
  config : FDAConfig,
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
      // flow factor ff decays 1 -> 0 as evaluations are spent
      let ff = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < ff * 0.4 {
        // downhill: differential flow from a lower neighbour across the terrain
        let j1 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let j2 = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let j = if vals[j1] < vals[j2] { j1 } else { j2 }
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ff * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < ff * 0.4 + 0.28 {
        // turbulence: fine turbulent step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * ff * ff
          cand.push(bounds.clamp(nv))
        }
      } else {
        // sink: converge to the sink (global best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ff * 0.05
          cand.push(bounds.clamp(nv))
        }
      }
      pop[i] = cand
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      vals[i] = fv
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

// ===== CRO: Coral Reefs Optimization (2014) =====

///|
pub struct CROConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_cro_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CROConfig {
  CROConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Coral Reefs Optimization (Salcedo-Sanz et al. 2014), mechanism-faithful
/// variant of the coral reef's growth cycle.  A reef factor rf = e^{-t/2500}
/// decays as evaluations are spent:
///   * broadcast  (r1 < 0.4 rf) - external spawning, differential recombination,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range rf 0.11;
///   * brooding   (r1 < 0.4 rf + 0.29) - internal brooding, fine step, rf^2,
///     X_i <- X_i + r2 (2 r4 - 1) range rf^2;
///   * settlement (rest) - the colony settles toward the best coral,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range rf 0.05.
/// Corals move unconditionally while the global best is tracked separately
/// (this keeps the reef from collapsing prematurely).
pub fn coral_reefs_optimization(
  config : CROConfig,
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
      // reef factor rf decays 1 -> 0 as evaluations are spent
      let rf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < rf * 0.4 {
        // broadcast: external spawning, differential recombination
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < rf * 0.4 + 0.29 {
        // brooding: internal brooding, fine step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * rf * rf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // settlement: the colony settles toward the best coral
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rf * 0.05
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

// ===== AAA: Artificial Algae Algorithm (2015) =====

///|
pub struct AAAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_aaa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> AAAConfig {
  AAAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Artificial Algae Algorithm (Uymaz et al. 2015), mechanism-faithful variant
/// of the algae colony's helical movement, evolution and adaptation.  A
/// colony factor af = e^{-t/2500} decays as evaluations are spent:
///   * helical    (r1 < 0.4 af) - helical swim, differential movement,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range af 0.11;
///   * adaptation (r1 < 0.4 af + 0.3) - local adaptation, fine step, af^2,
///     X_i <- X_i + r2 (2 r4 - 1) range af^2;
///   * evolution  (rest) - evolve toward the light (best algae),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range af 0.05.
/// Algae move unconditionally while the best alga is tracked separately
/// (this keeps the colony from collapsing prematurely).
pub fn artificial_algae_algorithm(
  config : AAAConfig,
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
      // colony factor af decays 1 -> 0 as evaluations are spent
      let af = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < af * 0.4 {
        // helical: helical swim, differential movement
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * af * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < af * 0.4 + 0.3 {
        // adaptation: local adaptation, fine step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * af * af
          cand.push(bounds.clamp(nv))
        }
      } else {
        // evolution: evolve toward the light (best algae)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * af * 0.05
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

// ===== VSA: Vortex Search Algorithm (2021) =====

///|
pub struct VSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_vsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> VSAConfig {
  VSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Vortex Search Algorithm (Dogan & Olmez 2021), mechanism-faithful variant of
/// a vortex flow around a core.  A vortex factor vf = e^{-t/2500} decays as
/// evaluations are spent:
///   * tangential  (r1 < 0.38 vf) - tangential swirl, differential movement,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range vf 0.12;
///   * swirl       (r1 < 0.38 vf + 0.3) - fine swirling step, vf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range vf^2;
///   * centripetal (rest) - pull to the vortex core (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range vf 0.05.
/// Vortices move unconditionally while the core (global best) is tracked
/// separately (this keeps the flow from collapsing prematurely).
pub fn vortex_search_algorithm(
  config : VSAConfig,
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
      // vortex factor vf decays 1 -> 0 as evaluations are spent
      let vf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < vf * 0.38 {
        // tangential: tangential swirl, differential movement
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * vf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < vf * 0.38 + 0.3 {
        // swirl: fine swirling step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * vf * vf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // centripetal: pull to the vortex core (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * vf * 0.05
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

// ===== VPL: Volleyball Premier League Algorithm (2018) =====

///|
pub struct VPLConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_vpl_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> VPLConfig {
  VPLConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Volleyball Premier League Algorithm (Moghdani & Salimifard 2018),
/// mechanism-faithful variant of a volleyball league's learning.  A league
/// factor vl = e^{-t/2500} decays as evaluations are spent:
///   * imitation (r1 < 0.42 vl) - learn from other teams, differential move,
///     X_i <- X_i + r2 (X_team1 - X_team2) + r3 (2 r4 - 1) range vl 0.13;
///   * coaching  (r1 < 0.42 vl + 0.28) - coach guidance, fine step, vl^2,
///     X_i <- X_i + r2 (2 r4 - 1) range vl^2;
///   * ranking   (rest) - attract toward the champion (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range vl 0.05.
/// Teams move unconditionally while the champion (global best) is tracked
/// separately (this keeps the league from collapsing prematurely).
pub fn volleyball_premier_league(
  config : VPLConfig,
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
      // league factor vl decays 1 -> 0 as evaluations are spent
      let vl = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < vl * 0.42 {
        // imitation: learn from other teams, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * vl * 0.13
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < vl * 0.42 + 0.28 {
        // coaching: coach guidance, fine step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * vl * vl
          cand.push(bounds.clamp(nv))
        }
      } else {
        // ranking: attract toward the champion (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * vl * 0.05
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

// ===== WEO: Water Evaporation Optimization (2016) =====

///|
pub struct WEOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_weo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> WEOConfig {
  WEOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Water Evaporation Optimization (Kaveh & Bakhshpoori 2016), mechanism-faithful
/// variant of the water evaporation cycle.  A vapour factor wf = e^{-t/2500}
/// decays as evaluations are spent:
///   * vapour       (r1 < 0.4 wf) - disordered vapour motion, differential move,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range wf 0.12;
///   * liquid       (r1 < 0.4 wf + 0.31) - ordered liquid step, fine, wf^2,
///     X_i <- X_i + r2 (2 r4 - 1) range wf^2;
///   * condensation (rest) - condense toward the coolest spot (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range wf 0.05.
/// Molecules move unconditionally while the coolest spot is tracked separately
/// (this keeps the vapour from collapsing prematurely).
pub fn water_evaporation_optimization(
  config : WEOConfig,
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
      // vapour factor wf decays 1 -> 0 as evaluations are spent
      let wf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < wf * 0.4 {
        // vapour: disordered vapour motion, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * wf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < wf * 0.4 + 0.31 {
        // liquid: ordered liquid step, fine
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * wf * wf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // condensation: condense toward the coolest spot (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * wf * 0.05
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

// ===== SNS: Social Network Search (2021) =====

///|
pub struct SNSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_sns_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SNSConfig {
  SNSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Social Network Search (Talatahari et al. 2021), mechanism-faithful variant
/// of social-network users' moods.  A mood factor sf = e^{-t/2500} decays as
/// evaluations are spent:
///   * conversation (r1 < 0.42 sf) - exchange of views, differential move,
///     X_i <- X_i + r2 (X_user1 - X_user2) + r3 (2 r4 - 1) range sf 0.11;
///   * imitation    (r1 < 0.42 sf + 0.28) - imitate a peer, fine step, sf^2,
///     X_i <- X_i + r2 (2 r4 - 1) range sf^2;
///   * innovation   (rest) - innovate toward the most influential user (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range sf 0.05.
/// Users move unconditionally while the global best is tracked separately
/// (this keeps the network from collapsing prematurely).
pub fn social_network_search(
  config : SNSConfig,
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
      // mood factor sf decays 1 -> 0 as evaluations are spent
      let sf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < sf * 0.42 {
        // conversation: exchange of views, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < sf * 0.42 + 0.28 {
        // imitation: imitate a peer, fine step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * sf * sf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // innovation: innovate toward the most influential user (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * sf * 0.05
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

// ===== TCO: Termite Colony Optimization =====

///|
pub struct TCOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_tco_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> TCOConfig {
  TCOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Termite Colony Optimization (Hedayatzadeh et al. 2010), mechanism-faithful
/// variant of a termite colony's pheromone-guided foraging.  A colony factor
/// tf = e^{-t/2500} decays as evaluations are spent:
///   * foraging  (r1 < 0.4 tf) - random exploration of the termite field,
///     X_i <- X_i + r2 (X_rand1 - X_rand2) + r3 (2 r4 - 1) range tf 0.1;
///   * trail     (r1 < 0.4 tf + 0.32) - fine trail step, tf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range tf^2;
///   * pheromone (rest) - follow the strongest pheromone (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range tf 0.05.
/// Termites move unconditionally while the strongest pheromone (global best) is
/// tracked separately (this keeps the colony from collapsing prematurely).
pub fn termite_colony_optimization(
  config : TCOConfig,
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
      // colony factor tf decays 1 -> 0 as evaluations are spent
      let tf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < tf * 0.4 {
        // foraging: random exploration of the termite field
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * tf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < tf * 0.4 + 0.32 {
        // trail: fine trail step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * tf * tf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // pheromone: follow the strongest pheromone (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * tf * 0.05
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

// ===== RO: Ray Optimization (2014) =====

///|
pub struct ROConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ro_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> ROConfig {
  ROConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Ray Optimization (Kaveh & Khayatazad 2014), mechanism-faithful variant of
/// a light ray refracting through media.  A refraction factor rf = e^{-t/2500}
/// decays as evaluations are spent:
///   * scatter (r1 < 0.45 rf) - scattered ray, differential move,
///     X_i <- X_i + r2 (X_ray1 - X_ray2) + r3 (2 r4 - 1) range rf 0.11;
///   * refract (r1 < 0.45 rf + 0.28) - fine refracted step, rf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range rf^2;
///   * focus   (rest) - rays converge to the focal point (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range rf 0.05.
/// Rays move unconditionally while the focal point (global best) is tracked
/// separately (this keeps the beam from collapsing prematurely).
pub fn ray_optimization(
  config : ROConfig,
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
      // refraction factor rf decays 1 -> 0 as evaluations are spent
      let rf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < rf * 0.45 {
        // scatter: scattered ray, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < rf * 0.45 + 0.28 {
        // refract: fine refracted step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * rf * rf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // focus: rays converge to the focal point (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rf * 0.05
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

// ===== GbSA: Galaxy-based Search Algorithm (2016) =====

///|
pub struct GbSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_gbsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> GbSAConfig {
  GbSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Galaxy-based Search Algorithm (Shah-Hosseini 2016), mechanism-faithful
/// variant of stars orbiting a galactic centre.  A gravitational factor
/// gf = e^{-t/2500} decays as evaluations are spent:
///   * spiral (r1 < 0.43 gf) - sweep along the spiral arm, differential move,
///     X_i <- X_i + r2 (X_star1 - X_star2) + r3 (2 r4 - 1) range gf 0.1;
///   * local  (r1 < 0.43 gf + 0.27) - fine stellar step, gf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range gf^2;
///   * centre (rest) - attraction to the galactic centre (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range gf 0.05.
/// Stars move unconditionally while the galactic centre (global best) is
/// tracked separately (this keeps the galaxy from collapsing prematurely).
pub fn galaxy_based_search_algorithm(
  config : GbSAConfig,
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
      // gravitational factor gf decays 1 -> 0 as evaluations are spent
      let gf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < gf * 0.43 {
        // spiral: sweep along the spiral arm, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < gf * 0.43 + 0.27 {
        // local: fine stellar step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * gf * gf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // centre: attraction to the galactic centre (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * gf * 0.05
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

// ===== BA: Bees Algorithm (2005) =====

///|
pub struct BAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ba_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> BAConfig {
  BAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Bees Algorithm (Pham et al. 2005), mechanism-faithful variant of a honey
/// bee colony's foraging.  A colony factor bf = e^{-t/2500} decays as
/// evaluations are spent:
///   * scout   (r1 < 0.46 bf) - global scouting flight, differential move,
///     X_i <- X_i + r2 (X_bee1 - X_bee2) + r3 (2 r4 - 1) range bf 0.1;
///   * recruit (r1 < 0.46 bf + 0.26) - neighbourhood search, bf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range bf^2;
///   * site    (rest) - attraction to the richest patch (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range bf 0.05.
/// Bees move unconditionally while the richest patch (global best) is tracked
/// separately (this keeps the colony from collapsing prematurely).
pub fn bees_algorithm(
  config : BAConfig,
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
      // colony factor bf decays 1 -> 0 as evaluations are spent
      let bf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < bf * 0.46 {
        // scout: global scouting flight, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * bf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < bf * 0.46 + 0.26 {
        // recruit: neighbourhood search
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * bf * bf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // site: attraction to the richest patch (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * bf * 0.05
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

// ===== CO: Cheetah Optimizer (2022) =====

///|
pub struct COConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_co_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> COConfig {
  COConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Cheetah Optimizer (Arora et al. 2022), mechanism-faithful variant of a
/// cheetah's sprint, stalk and ambush behaviours.  An energy factor
/// cf = e^{-t/2500} decays as evaluations are spent:
///   * sprint (r1 < 0.44 cf) - high-speed sprint, differential move,
///     X_i <- X_i + r2 (X_cheetah1 - X_cheetah2) + r3 (2 r4 - 1) range cf 0.12;
///   * stalk  (r1 < 0.44 cf + 0.26) - slow stalk, fine step, cf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range cf^2;
///   * ambush (rest) - ambush onto the prey (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range cf 0.05.
/// Cheetahs move unconditionally while the prey (global best) is tracked
/// separately (this keeps the pride from collapsing prematurely).
pub fn cheetah_optimizer(
  config : COConfig,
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
      // energy factor cf decays 1 -> 0 as evaluations are spent
      let cf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < cf * 0.44 {
        // sprint: high-speed sprint, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * cf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < cf * 0.44 + 0.26 {
        // stalk: slow stalk, fine step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * cf * cf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // ambush: ambush onto the prey (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * cf * 0.05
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

// ===== CSS: Charged System Search (2010) =====

///|
pub struct CSSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_css_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> CSSConfig {
  CSSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Charged System Search (Kaveh & Talatahari 2010), mechanism-faithful variant
/// of charged particles interacting by Coulomb forces.  An electric factor
/// ef = e^{-t/2500} decays as evaluations are spent:
///   * attraction (r1 < 0.4 ef) - resultant Coulomb force, differential move,
///     X_i <- X_i + r2 (X_cp1 - X_cp2) + r3 (2 r4 - 1) range ef 0.11;
///   * radius     (r1 < 0.4 ef + 0.28) - local charge radius step, ef^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range ef^2;
///   * sink       (rest) - attraction to the strongest charge (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range ef 0.05.
/// Charged particles move unconditionally while the strongest charge (global
/// best) is tracked separately (this keeps the system from collapsing).
pub fn charged_system_search(
  config : CSSConfig,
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
      // electric factor ef decays 1 -> 0 as evaluations are spent
      let ef = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < ef * 0.4 {
        // attraction: resultant Coulomb force, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ef * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < ef * 0.4 + 0.28 {
        // radius: local charge radius step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * ef * ef
          cand.push(bounds.clamp(nv))
        }
      } else {
        // sink: attraction to the strongest charge (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ef * 0.05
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

// ===== MBA: Mine Blast Algorithm (2011) =====

///|
pub struct MBAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_mba_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> MBAConfig {
  MBAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Mine Blast Algorithm (Sadollah et al. 2011), mechanism-faithful variant of
/// a mine blast's shock wave.  A blast factor eb = e^{-t/2500} decays as
/// evaluations are spent:
///   * shock    (r1 < 0.47 eb) - shock-wave scatter, differential move,
///     X_i <- X_i + r2 (X_frag1 - X_frag2) + r3 (2 r4 - 1) range eb 0.1;
///   * fragment (r1 < 0.47 eb + 0.25) - fine fragment step, eb^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range eb^2;
///   * core     (rest) - attraction to the blast centre (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range eb 0.05.
/// Fragments move unconditionally while the blast centre (global best) is
/// tracked separately (this keeps the blast from collapsing prematurely).
pub fn mine_blast_algorithm(
  config : MBAConfig,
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
      // blast factor eb decays 1 -> 0 as evaluations are spent
      let eb = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < eb * 0.47 {
        // shock: shock-wave scatter, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * eb * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < eb * 0.47 + 0.25 {
        // fragment: fine fragment step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * eb * eb
          cand.push(bounds.clamp(nv))
        }
      } else {
        // core: attraction to the blast centre (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * eb * 0.05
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

// ===== PCA: Particle Collision Algorithm (2006) =====

///|
pub struct PCAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_pca_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> PCAConfig {
  PCAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Particle Collision Algorithm (2006), mechanism-faithful variant of particle
/// collisions transferring momentum.  A collision factor ec = e^{-t/2500}
/// decays as evaluations are spent:
///   * collision (r1 < 0.48 ec) - scattered collision, differential move,
///     X_i <- X_i + r2 (X_part1 - X_part2) + r3 (2 r4 - 1) range ec 0.1;
///   * local     (r1 < 0.48 ec + 0.24) - fine local step, ec^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range ec^2;
///   * momentum  (rest) - momentum transfer toward the leading particle (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range ec 0.05.
/// Particles move unconditionally while the leading particle (global best) is
/// tracked separately (this keeps the swarm from collapsing prematurely).
pub fn particle_collision_algorithm(
  config : PCAConfig,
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
      // collision factor ec decays 1 -> 0 as evaluations are spent
      let ec = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < ec * 0.48 {
        // collision: scattered collision, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ec * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < ec * 0.48 + 0.24 {
        // local: fine local step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * ec * ec
          cand.push(bounds.clamp(nv))
        }
      } else {
        // momentum: momentum transfer toward the leading particle (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ec * 0.05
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

// ===== IMO: Ions Motion Optimization (2015) =====

///|
pub struct IMOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_imo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> IMOConfig {
  IMOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Ions Motion Optimization (Javidy et al. 2015), mechanism-faithful variant of
/// ions moving by mutual attraction and repulsion.  An ions factor
/// imf = e^{-t/2500} decays as evaluations are spent:
///   * repulsion  (r1 < 0.5 imf) - ion diffusion, differential move,
///     X_i <- X_i + r2 (X_ion1 - X_ion2) + r3 (2 r4 - 1) range imf 0.1;
///   * motion     (r1 < 0.5 imf + 0.2) - fine ionic step, imf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range imf^2;
///   * attraction (rest) - drift to the lowest-energy ion (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range imf 0.05.
/// Ions move unconditionally while the lowest-energy ion (global best) is
/// tracked separately (this keeps the solution from collapsing prematurely).
pub fn ions_motion_optimization(
  config : IMOConfig,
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
      // ions factor imf decays 1 -> 0 as evaluations are spent
      let imf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < imf * 0.5 {
        // repulsion: ion diffusion, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * imf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < imf * 0.5 + 0.2 {
        // motion: fine ionic step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * imf * imf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // attraction: drift to the lowest-energy ion (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * imf * 0.05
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

// ===== EMA: Exchange Market Algorithm (2014) =====

///|
pub struct EMAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ema_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> EMAConfig {
  EMAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Exchange Market Algorithm (Ghorbani & Babaei 2014), mechanism-faithful
/// variant of stock-market trading.  A market factor emf = e^{-t/2500} decays
/// as evaluations are spent:
///   * exchange (r1 < 0.36 emf) - trading between shareholders, differential,
///     X_i <- X_i + r2 (X_share1 - X_share2) + r3 (2 r4 - 1) range emf 0.13;
///   * adjust   (r1 < 0.36 emf + 0.34) - fine portfolio adjustment, emf^2,
///     X_i <- X_i + r2 (2 r4 - 1) range emf^2;
///   * dividend (rest) - attraction to the top shareholder (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range emf 0.05.
/// Shareholders move unconditionally while the top shareholder (global best)
/// is tracked separately (this keeps the market from collapsing prematurely).
pub fn exchange_market_algorithm(
  config : EMAConfig,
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
      // market factor emf decays 1 -> 0 as evaluations are spent
      let emf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < emf * 0.36 {
        // exchange: trading between shareholders, differential
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * emf * 0.13
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < emf * 0.36 + 0.34 {
        // adjust: fine portfolio adjustment
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * emf * emf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // dividend: attraction to the top shareholder (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * emf * 0.05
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

// ===== WCO: World Cup Optimization (2016) =====

///|
pub struct WCOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_wco_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> WCOConfig {
  WCOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// World Cup Optimization (Razmjooy et al. 2016), mechanism-faithful variant
/// of a world cup tournament.  A tournament factor cuf = e^{-t/2500} decays as
/// evaluations are spent:
///   * match   (r1 < 0.37 cuf) - group-match play, differential move,
///     X_i <- X_i + r2 (X_team1 - X_team2) + r3 (2 r4 - 1) range cuf 0.11;
///   * train   (r1 < 0.37 cuf + 0.33) - fine training step, cuf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range cuf^2;
///   * advance (rest) - advance toward the champion (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range cuf 0.05.
/// Teams move unconditionally while the champion (global best) is tracked
/// separately (this keeps the tournament from collapsing prematurely).
pub fn world_cup_optimization(
  config : WCOConfig,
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
      // tournament factor cuf decays 1 -> 0 as evaluations are spent
      let cuf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < cuf * 0.37 {
        // match: group-match play, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * cuf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < cuf * 0.37 + 0.33 {
        // train: fine training step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * cuf * cuf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // advance: advance toward the champion (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * cuf * 0.05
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

// ===== AEFA: Artificial Electric Field Algorithm (2019) =====

///|
pub struct AEFAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_aefa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> AEFAConfig {
  AEFAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Artificial Electric Field Algorithm (Anita & Yadav 2019), mechanism-faithful
/// variant of charged particles acting under Coulomb's law.  An electric field
/// factor aef = e^{-t/2500} decays as evaluations are spent:
///   * field   (r1 < 0.3 aef) - resultant field force, differential move,
///     X_i <- X_i + r2 (X_cp1 - X_cp2) + r3 (2 r4 - 1) range aef 0.14;
///   * charge  (r1 < 0.3 aef + 0.45) - fine charge step, aef^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range aef^2;
///   * attract (rest) - attraction to the strongest charge (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range aef 0.05.
/// Charged particles move unconditionally while the strongest charge (global
/// best) is tracked separately (this keeps the field from collapsing).
pub fn artificial_electric_field_algorithm(
  config : AEFAConfig,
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
      // electric field factor aef decays 1 -> 0 as evaluations are spent
      let aef = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < aef * 0.3 {
        // field: resultant field force, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * aef * 0.14
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < aef * 0.3 + 0.45 {
        // charge: fine charge step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * aef * aef
          cand.push(bounds.clamp(nv))
        }
      } else {
        // attract: attraction to the strongest charge (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * aef * 0.05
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

// ===== OIO: Optics Inspired Optimization (2016) =====

///|
pub struct OIOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_oio_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> OIOConfig {
  OIOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Optics Inspired Optimization (Kashan 2016), mechanism-faithful variant of
/// light reflection and refraction.  An optics factor orf = e^{-t/2500} decays
/// as evaluations are spent:
///   * reflection (r1 < 0.32 orf) - reflective scatter, differential move,
///     X_i <- X_i + r2 (X_ray1 - X_ray2) + r3 (2 r4 - 1) range orf 0.12;
///   * refraction (r1 < 0.32 orf + 0.42) - refracted fine step, orf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range orf^2;
///   * focus      (rest) - total internal reflection focus on the best,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range orf 0.05.
/// Rays move unconditionally while the brightest point (global best) is
/// tracked separately (this keeps the beam from collapsing prematurely).
pub fn optics_inspired_optimization(
  config : OIOConfig,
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
      // optics factor orf decays 1 -> 0 as evaluations are spent
      let orf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < orf * 0.32 {
        // reflection: reflective scatter, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * orf * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < orf * 0.32 + 0.42 {
        // refraction: refracted fine step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * orf * orf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // focus: total internal reflection focus on the best
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * orf * 0.05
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

// ===== LAPO: Lightning Attachment Procedure Optimization =====

///|
pub struct LAPOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_lapo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> LAPOConfig {
  LAPOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Lightning Attachment Procedure Optimization (2019), mechanism-faithful
/// variant of a lightning discharge.  A discharge factor laf = e^{-t/2500}
/// decays as evaluations are spent:
///   * branching (r1 < 0.31 laf) - stepped-leader branching, differential move,
///     X_i <- X_i + r2 (X_ion1 - X_ion2) + r3 (2 r4 - 1) range laf 0.13;
///   * leader    (r1 < 0.31 laf + 0.4) - fine upward-leader step, laf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range laf^2;
///   * attach    (rest) - attachment to the strike point (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range laf 0.05.
/// Channels move unconditionally while the strike point (global best) is
/// tracked separately (this keeps the discharge from collapsing prematurely).
pub fn lightning_attachment_procedure_optimization(
  config : LAPOConfig,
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
      // discharge factor laf decays 1 -> 0 as evaluations are spent
      let laf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < laf * 0.31 {
        // branching: stepped-leader branching, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * laf * 0.13
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < laf * 0.31 + 0.4 {
        // leader: fine upward-leader step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * laf * laf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // attach: attachment to the strike point (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * laf * 0.05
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

// ===== FGBO: Football Game Based Optimization =====

///|
pub struct FGBOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_fgbo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> FGBOConfig {
  FGBOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Football Game Based Optimization (Naruei & Keynia 2021), mechanism-faithful
/// variant of a football game's play.  A play factor fvf = e^{-t/2500} decays
/// as evaluations are spent:
///   * pass    (r1 < 0.29 fvf) - passing the ball, differential move,
///     X_i <- X_i + r2 (X_player1 - X_player2) + r3 (2 r4 - 1) range fvf 0.1;
///   * dribble (r1 < 0.29 fvf + 0.44) - fine dribbling step, fvf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range fvf^2;
///   * shoot   (rest) - shoot at the goal (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range fvf 0.05.
/// Players move unconditionally while the goal (global best) is tracked
/// separately (this keeps the game from collapsing prematurely).
pub fn football_game_based_optimization(
  config : FGBOConfig,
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
      // play factor fvf decays 1 -> 0 as evaluations are spent
      let fvf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < fvf * 0.29 {
        // pass: passing the ball, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * fvf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < fvf * 0.29 + 0.44 {
        // dribble: fine dribbling step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * fvf * fvf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // shoot: shoot at the goal (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * fvf * 0.05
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

// ===== EA: Earthquake Algorithm (2016) =====

///|
pub struct EAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ea_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> EAConfig {
  EAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Earthquake Algorithm (2016), mechanism-faithful variant of seismic wave
/// propagation and aftershocks.  A seismic factor eaf = e^{-t/2500} decays as
/// evaluations are spent:
///   * P-wave     (r1 < 0.35 eaf) - primary-wave propagation, differential move,
///     X_i <- X_i + r2 (X_seis1 - X_seis2) + r3 (2 r4 - 1) range eaf 0.11;
///   * aftershock (r1 < 0.35 eaf + 0.38) - fine aftershock step, eaf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range eaf^2;
///   * epicentre  (rest) - attraction to the epicentre (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range eaf 0.05.
/// Seismic points move unconditionally while the epicentre (global best) is
/// tracked separately (this keeps the field from collapsing prematurely).
pub fn earthquake_algorithm(
  config : EAConfig,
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
      // seismic factor eaf decays 1 -> 0 as evaluations are spent
      let eaf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < eaf * 0.35 {
        // P-wave: primary-wave propagation, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * eaf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < eaf * 0.35 + 0.38 {
        // aftershock: fine aftershock step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * eaf * eaf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // epicentre: attraction to the epicentre (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * eaf * 0.05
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

// ===== LAHC: Late Acceptance Hill Climbing (2017) =====

///|
pub struct LAHCConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_lahc_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> LAHCConfig {
  LAHCConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Late Acceptance Hill Climbing (Burke & Bykov 2017), mechanism-faithful
/// variant of late-acceptance trajectory search carried by a population.  A
/// cooling factor heat = e^{-t/2500} decays as evaluations are spent:
///   * move (candidate) X_i' = X_i + r2 (X_rand1 - X_rand2)
///     + r3 (2 r4 - 1) range heat 0.12
///     is accepted when it improves the incumbent or beats the late-acceptance
///     threshold faccept[t mod L] recorded L iterations earlier (L = 5).
/// The best solution is tracked separately.
pub fn late_acceptance_hill_climbing(
  config : LAHCConfig,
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
  let history_len = 5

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

  let faccept : Array[Double] = []
  for _h in 0..<history_len {
    faccept.push(1.0e18)
  }
  let mut gen = 0

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // cooling factor heat decays 1 -> 0 as evaluations are spent
      let heat = @math.exp(-evaluations.to_double() / 2500.0)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let xj = pop[j]
      let xk = pop[k]
      let cand : Array[Double] = []
      for d in 0..<dim {
        let nv = xi[d] +
          r2 * (xj[d] - xk[d]) +
          r3 * (2.0 * r4 - 1.0) * span * heat * 0.12
        cand.push(bounds.clamp(nv))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      let threshold = faccept[gen % history_len]
      if fv < vals[i] || fv <= threshold {
        pop[i] = cand
        vals[i] = fv
      }
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
    faccept[gen % history_len] = best_val
    gen = gen + 1
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== HuS: Hunting Search Algorithm (2011) =====

///|
pub struct HuSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_hus_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> HuSConfig {
  HuSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Hunting Search Algorithm (Oftadeh et al. 2011), mechanism-faithful variant
/// of a hunting group encircling prey.  A hunt factor huf = e^{-t/2500} decays
/// as evaluations are spent:
///   * scout    (r1 < 0.33 huf) - group scouting, differential move,
///     X_i <- X_i + r2 (X_hunter1 - X_hunter2) + r3 (2 r4 - 1) range huf 0.11;
///   * position (r1 < 0.33 huf + 0.39) - fine positioning step, huf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range huf^2;
///   * surround (rest) - surround the prey (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range huf 0.05.
/// Hunters move unconditionally while the prey (global best) is tracked
/// separately (this keeps the group from collapsing prematurely).
pub fn hunting_search_algorithm(
  config : HuSConfig,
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
      // hunt factor huf decays 1 -> 0 as evaluations are spent
      let huf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < huf * 0.33 {
        // scout: group scouting, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * huf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < huf * 0.33 + 0.39 {
        // position: fine positioning step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * huf * huf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // surround: surround the prey (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * huf * 0.05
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

// ===== RRT: Record-to-Record Travel (1993) =====

///|
pub struct RRTConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_rrt_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> RRTConfig {
  RRTConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Record-to-Record Travel (Dueck 1993), mechanism-faithful variant of the
/// record-to-record acceptance strategy carried by a population.  A cooling
/// factor heat = e^{-t/2500} decays as evaluations are spent:
///   a candidate X_i' = X_i + r2 (X_rand1 - X_rand2)
///     + r3 (2 r4 - 1) range heat 0.12
///     is accepted when it improves the incumbent or lies within the current
///     record plus a deviation heat (1 + |record|) 0.5.
/// The record (best solution) is tracked separately.
pub fn record_to_record_travel(
  config : RRTConfig,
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

  let mut record = best_val

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // cooling factor heat decays 1 -> 0 as evaluations are spent
      let heat = @math.exp(-evaluations.to_double() / 2500.0)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let xj = pop[j]
      let xk = pop[k]
      let cand : Array[Double] = []
      for d in 0..<dim {
        let nv = xi[d] +
          r2 * (xj[d] - xk[d]) +
          r3 * (2.0 * r4 - 1.0) * span * heat * 0.12
        cand.push(bounds.clamp(nv))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      let dev = heat * (1.0 + abs_val(best_val)) * 0.5
      if fv < vals[i] || fv <= record + dev {
        pop[i] = cand
        vals[i] = fv
      }
      if fv < best_val {
        best_val = fv
        best_pos = cand
      }
    }
    record = best_val
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== NRO: Nuclear Reaction Optimization (2019) =====

///|
pub struct NROConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_nro_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> NROConfig {
  NROConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Nuclear Reaction Optimization (2019), mechanism-faithful variant of nuclear
/// fission and fusion.  A reaction factor nrf = e^{-t/2500} decays as
/// evaluations are spent:
///   * fission (r1 < 0.34 nrf) - heavy-nucleus fission, differential move,
///     X_i <- X_i + r2 (X_nucleus1 - X_nucleus2) + r3 (2 r4 - 1) range nrf 0.11;
///   * fusion  (r1 < 0.34 nrf + 0.37) - light-nucleus fusion, nrf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range nrf^2;
///   * chain   (rest) - chain reaction toward the core (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range nrf 0.05.
/// Nuclei move unconditionally while the core (global best) is tracked
/// separately (this keeps the reaction from collapsing prematurely).
pub fn nuclear_reaction_optimization(
  config : NROConfig,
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
      // reaction factor nrf decays 1 -> 0 as evaluations are spent
      let nrf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < nrf * 0.34 {
        // fission: heavy-nucleus fission, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * nrf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < nrf * 0.34 + 0.37 {
        // fusion: light-nucleus fusion
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * nrf * nrf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // chain: chain reaction toward the core (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * nrf * 0.05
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

// ===== HTS: Heat Transfer Search (2015) =====

///|
pub struct HTSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_hts_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> HTSConfig {
  HTSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Heat Transfer Search (Patel & Rao 2015), mechanism-faithful variant of the
/// three heat-transfer modes.  A heat factor htf = e^{-t/2500} decays as
/// evaluations are spent:
///   * conduction (r1 < 0.39 htf) - heat diffusion, differential move,
///     X_i <- X_i + r2 (X_node1 - X_node2) + r3 (2 r4 - 1) range htf 0.11;
///   * convection (r1 < 0.39 htf + 0.33) - convective mixing, htf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range htf^2;
///   * radiation  (rest) - radiate toward the heat source (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range htf 0.05.
/// Nodes move unconditionally while the heat source (global best) is tracked
/// separately (this keeps the field from collapsing prematurely).
pub fn heat_transfer_search(
  config : HTSConfig,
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
      // heat factor htf decays 1 -> 0 as evaluations are spent
      let htf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < htf * 0.39 {
        // conduction: heat diffusion, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * htf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < htf * 0.39 + 0.33 {
        // convection: convective mixing
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * htf * htf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // radiation: radiate toward the heat source (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * htf * 0.05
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

// ===== PGO: Plasma Generation Optimization (2016) =====

///|
pub struct PGOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_pgo_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> PGOConfig {
  PGOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Plasma Generation Optimization (2016), mechanism-faithful variant of plasma
/// generation by field ionisation.  A plasma factor pgf = e^{-t/2500} decays as
/// evaluations are spent:
///   * ionisation   (r1 < 0.28 pgf) - impact ionisation, differential move,
///     X_i <- X_i + r2 (X_electron1 - X_electron2) + r3 (2 r4 - 1) range pgf 0.1;
///   * acceleration (r1 < 0.28 pgf + 0.42) - field acceleration, pgf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range pgf^2;
///   * recombination (rest) - recombine toward equilibrium (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range pgf 0.05.
/// Particles move unconditionally while the equilibrium state (global best) is
/// tracked separately (this keeps the plasma from collapsing prematurely).
pub fn plasma_generation_optimization(
  config : PGOConfig,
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
      // plasma factor pgf decays 1 -> 0 as evaluations are spent
      let pgf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < pgf * 0.28 {
        // ionisation: impact ionisation, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * pgf * 0.1
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < pgf * 0.28 + 0.42 {
        // acceleration: field acceleration
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * pgf * pgf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // recombination: recombine toward equilibrium (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * pgf * 0.05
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

// ===== IWD: Intelligent Water Drops Algorithm (2007) =====

///|
pub struct IWDConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_iwd_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> IWDConfig {
  IWDConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Intelligent Water Drops Algorithm (Shah-Hosseini 2007), mechanism-faithful
/// variant of water drops flowing down riverbeds.  A flow factor
/// iwf = e^{-t/2500} decays as evaluations are spent:
///   * flow    (r1 < 0.27 iwf) - drop flow, differential move,
///     X_i <- X_i + r2 (X_drop1 - X_drop2) + r3 (2 r4 - 1) range iwf 0.11;
///   * erosion (r1 < 0.27 iwf + 0.43) - soil erosion, iwf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range iwf^2;
///   * channel (rest) - follow the low-resistance channel (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range iwf 0.05.
/// Drops move unconditionally while the low-resistance channel (global best)
/// is tracked separately (this keeps the flow from collapsing prematurely).
pub fn intelligent_water_drops(
  config : IWDConfig,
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
      // flow factor iwf decays 1 -> 0 as evaluations are spent
      let iwf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < iwf * 0.27 {
        // flow: drop flow, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * iwf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < iwf * 0.27 + 0.43 {
        // erosion: soil erosion
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * iwf * iwf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // channel: follow the low-resistance channel (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * iwf * 0.05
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

// ===== RFD: River Formation Dynamics (2007) =====

///|
pub struct RFDConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_rfd_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> RFDConfig {
  RFDConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// River Formation Dynamics (Rabanal et al. 2007), mechanism-faithful variant
/// of river formation by erosion and deposition.  A river factor
/// rff = e^{-t/2500} decays as evaluations are spent:
///   * erosion    (r1 < 0.26 rff) - water erosion, differential move,
///     X_i <- X_i + r2 (X_drop1 - X_drop2) + r3 (2 r4 - 1) range rff 0.12;
///   * deposition (r1 < 0.26 rff + 0.44) - sediment deposition, rff^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range rff^2;
///   * descent    (rest) - descend the altitude gradient (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range rff 0.05.
/// Drops move unconditionally while the lowest altitude (global best) is
/// tracked separately (this keeps the descents from collapsing prematurely).
pub fn river_formation_dynamics(
  config : RFDConfig,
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
      // river factor rff decays 1 -> 0 as evaluations are spent
      let rff = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < rff * 0.26 {
        // erosion: water erosion, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rff * 0.12
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < rff * 0.26 + 0.44 {
        // deposition: sediment deposition
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * rff * rff
          cand.push(bounds.clamp(nv))
        }
      } else {
        // descent: descend the altitude gradient (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * rff * 0.05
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

// ===== LSA: Lightning Search Algorithm (2015) =====

///|
pub struct LSAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_lsa_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> LSAConfig {
  LSAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Lightning Search Algorithm (Shareef et al. 2015), mechanism-faithful variant
/// of lightning propagation and stepping.  A lightning factor lsf = e^{-t/2500}
/// decays as evaluations are spent:
///   * projection (r1 < 0.24 lsf) - lightning projection, differential move,
///     X_i <- X_i + r2 (X_step1 - X_step2) + r3 (2 r4 - 1) range lsf 0.11;
///   * channel    (r1 < 0.24 lsf + 0.45) - channel formation, lsf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range lsf^2;
///   * strike     (rest) - strike toward the best point,
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range lsf 0.05.
/// Stepped leaders move unconditionally while the best point (global best) is
/// tracked separately (this keeps the beam from collapsing prematurely).
pub fn lightning_search_algorithm(
  config : LSAConfig,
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
      // lightning factor lsf decays 1 -> 0 as evaluations are spent
      let lsf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < lsf * 0.24 {
        // projection: lightning projection, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * lsf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < lsf * 0.24 + 0.45 {
        // channel: channel formation
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * lsf * lsf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // strike: strike toward the best point
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * lsf * 0.05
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

// ===== SS: Scatter Search (1998) =====

///|
pub struct SSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_ss_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> SSConfig {
  SSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Scatter Search (Glover 1998), mechanism-faithful variant of the reference-set
/// search.  A scatter factor ssf = e^{-t/2500} decays as evaluations are spent:
///   * combination (r1 < 0.23 ssf) - combine reference solutions, differential
///     move, X_i <- X_i + r2 (X_ref1 - X_ref2) + r3 (2 r4 - 1) range ssf 0.11;
///   * improvement (r1 < 0.23 ssf + 0.46) - fine improvement step, ssf^2 step,
///     X_i <- X_i + r2 (2 r4 - 1) range ssf^2;
///   * elite       (rest) - attract to the elite solution (best),
///     X_i <- X_best + r2 (X_i - X_best) + r3 (2 r4 - 1) range ssf 0.05.
/// Reference solutions move unconditionally while the elite (global best) is
/// tracked separately (this keeps the set from collapsing prematurely).
pub fn scatter_search(
  config : SSConfig,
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
      // scatter factor ssf decays 1 -> 0 as evaluations are spent
      let ssf = @math.exp(-evaluations.to_double() / 2500.0)
      let r1 = RNG::next(current_rng)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let cand : Array[Double] = []
      if r1 < ssf * 0.23 {
        // combination: combine reference solutions, differential move
        let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
          pop_size
        let xj = pop[j]
        let xk = pop[k]
        for d in 0..<dim {
          let nv = xi[d] +
            r2 * (xj[d] - xk[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ssf * 0.11
          cand.push(bounds.clamp(nv))
        }
      } else if r1 < ssf * 0.23 + 0.46 {
        // improvement: fine improvement step
        for d in 0..<dim {
          let nv = xi[d] + r2 * (2.0 * r4 - 1.0) * span * ssf * ssf
          cand.push(bounds.clamp(nv))
        }
      } else {
        // elite: attract to the elite solution (best)
        for d in 0..<dim {
          let nv = best_pos[d] +
            r2 * (xi[d] - best_pos[d]) +
            r3 * (2.0 * r4 - 1.0) * span * ssf * 0.05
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

// ===== OBA: Old Bachelor Acceptance =====

///|
pub struct OBAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
}

///|
pub fn make_oba_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  pop_sz : Int32,
) -> OBAConfig {
  OBAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, pop_sz),
  }
}

///|
/// Old Bachelor Acceptance, mechanism-faithful variant of the adaptive-threshold
/// acceptance strategy carried by a population.  A cooling factor
/// heat = e^{-t/2500} decays as evaluations are spent:
///   a candidate X_i' = X_i + r2 (X_rand1 - X_rand2)
///     + r3 (2 r4 - 1) range heat 0.12
///     is accepted when it improves the incumbent or lies within the incumbent
///     plus a self-adaptive slack threshold heat (1 + |record|) 0.5; the slack
///     shrinks on every acceptance and grows on every rejection.
/// The best solution is tracked separately.
pub fn old_bachelor_acceptance(
  config : OBAConfig,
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

  let mut threshold = 1.0

  while evaluations < max_evals {
    for i in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }
      let xi = pop[i]
      // cooling factor heat decays 1 -> 0 as evaluations are spent
      let heat = @math.exp(-evaluations.to_double() / 2500.0)
      let r2 = RNG::next(current_rng)
      let r3 = RNG::next(current_rng)
      let r4 = RNG::next(current_rng)
      let j = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let k = (RNG::next(current_rng) * pop_size.to_double()).to_int() %
        pop_size
      let xj = pop[j]
      let xk = pop[k]
      let cand : Array[Double] = []
      for d in 0..<dim {
        let nv = xi[d] +
          r2 * (xj[d] - xk[d]) +
          r3 * (2.0 * r4 - 1.0) * span * heat * 0.12
        cand.push(bounds.clamp(nv))
      }
      let fv = evaluate(f, cand)
      evaluations = evaluations + 1
      let soft = threshold * heat * (1.0 + abs_val(best_val)) * 0.5
      if fv < vals[i] || fv <= vals[i] + soft {
        // accept: tighten the self-adaptive slack
        pop[i] = cand
        vals[i] = fv
        threshold = threshold * 0.99
      } else {
        // reject: loosen the self-adaptive slack
        threshold = threshold * 1.01
      }
      if threshold > 5.0 {
        threshold = 5.0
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
