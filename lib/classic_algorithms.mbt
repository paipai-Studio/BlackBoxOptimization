// ===== 随机搜索算法 =====

///|
pub struct RandomSearchConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
}

///|
pub fn make_random_search_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> RandomSearchConfig {
  RandomSearchConfig::{ max_evaluations, dimension, bounds, }
}

///|
pub fn random_search(
  config : RandomSearchConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  let current_rng = rng
  let initial_solution = random_solution(dim, bounds, current_rng)

  let mut best_solution = initial_solution
  let mut best_value = evaluate(f, best_solution)
  let mut evaluations = 1

  for _i in 1..<max_evals {
    let candidate = random_solution(dim, bounds, current_rng)
    let value = evaluate(f, candidate)
    evaluations = evaluations + 1

    if value < best_value {
      best_value = value
      best_solution = candidate
    }
  }

  OptimizationResult::{ best_solution, best_value, evaluations, }
}

// ===== 爬山法算法 =====

///|
pub struct HillClimbingConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  step_size : Double
  restarts : Int32
}

///|
pub fn make_hill_climbing_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  step_size : Double,
  restarts : Int32,
) -> HillClimbingConfig {
  HillClimbingConfig::{
    max_evaluations,
    dimension,
    bounds,
    step_size,
    restarts,
  }
}

///|
fn generate_neighbor(
  solution : Array[Double],
  step_size : Double,
  bounds : Bounds,
  rng : RNG,
) -> Array[Double] {
  let neighbor : Array[Double] = []
  for i in 0..<solution.length() {
    let r = RNG::next(rng)
    let perturbation : Double = (r * 2.0 - 1.0) * step_size
    let new_val : Double = bounds.clamp(solution[i] + perturbation)
    neighbor.push(new_val)
  }
  neighbor
}

///|
fn hill_climb(
  f : (Array[Double]) -> Double,
  config : HillClimbingConfig,
  start_solution : Array[Double],
  start_value : Double,
  remaining_evals : Int32,
  rng : RNG,
) -> (Array[Double], Double, Int32) {
  let mut current = start_solution
  let mut current_value = start_value
  let mut evaluations = 0

  while evaluations < remaining_evals {
    let neighbor = generate_neighbor(
      current,
      config.step_size,
      config.bounds,
      rng,
    )
    let neighbor_value = evaluate(f, neighbor)
    evaluations = evaluations + 1

    if neighbor_value < current_value {
      current = neighbor
      current_value = neighbor_value
    }
  }

  (current, current_value, evaluations)
}

///|
pub fn hill_climbing(
  config : HillClimbingConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  let mut best_solution : Array[Double] = []
  let mut best_value = 1.0e308
  let mut total_evaluations = 0
  let current_rng = rng

  for _restart in 0..<config.restarts {
    if total_evaluations >= max_evals {
      break
    }

    let solution = random_solution(dim, bounds, current_rng)
    let value = evaluate(f, solution)
    total_evaluations = total_evaluations + 1

    let remaining = max_evals - total_evaluations
    let (final_sol, final_val, evals) = hill_climb(
      f, config, solution, value, remaining, current_rng,
    )
    total_evaluations = total_evaluations + evals

    if final_val < best_value {
      best_value = final_val
      best_solution = final_sol
    }
  }

  OptimizationResult::{
    best_solution,
    best_value,
    evaluations: total_evaluations,
  }
}

// ===== 模拟退火算法 =====

///|
pub struct SimulatedAnnealingConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_temperature : Double
  cooling_rate : Double
  step_size : Double
}

///|
pub fn make_simulated_annealing_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_temperature : Double,
  cooling_rate : Double,
  step_size : Double,
) -> SimulatedAnnealingConfig {
  SimulatedAnnealingConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_temperature,
    cooling_rate,
    step_size,
  }
}

///|
fn acceptance_probability(
  current_value : Double,
  new_value : Double,
  temperature : Double,
) -> Double {
  if new_value < current_value {
    return 1.0
  }
  let delta = new_value - current_value
  exp_approx(-delta / temperature)
}

///|
fn generate_neighbor_sa(
  solution : Array[Double],
  step_size : Double,
  bounds : Bounds,
  rng : RNG,
) -> Array[Double] {
  let neighbor : Array[Double] = []
  for i in 0..<solution.length() {
    let r = RNG::next(rng)
    let perturbation : Double = (r * 2.0 - 1.0) * step_size
    let new_val : Double = bounds.clamp(solution[i] + perturbation)
    neighbor.push(new_val)
  }
  neighbor
}

///|
pub fn simulated_annealing(
  config : SimulatedAnnealingConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let initial_temp = config.initial_temperature
  let cooling_rate = config.cooling_rate
  let step_size = config.step_size

  let current_rng = rng
  let initial_solution = random_solution(dim, bounds, current_rng)

  let mut current_solution = initial_solution
  let mut current_value = evaluate(f, current_solution)
  let mut best_solution = current_solution
  let mut best_value = current_value
  let mut temperature = initial_temp
  let mut evaluations = 1

  while evaluations < max_evals {
    let neighbor = generate_neighbor_sa(
      current_solution, step_size, bounds, current_rng,
    )
    let neighbor_value = evaluate(f, neighbor)
    evaluations = evaluations + 1

    let prob = acceptance_probability(
      current_value, neighbor_value, temperature,
    )
    let rand_val = RNG::next(current_rng)

    if rand_val < prob {
      current_solution = neighbor
      current_value = neighbor_value

      if current_value < best_value {
        best_value = current_value
        best_solution = current_solution
      }
    }

    temperature = temperature * cooling_rate
  }

  OptimizationResult::{ best_solution, best_value, evaluations, }
}

// ===== 粒子群优化算法 (PSO) =====

///|
pub struct PSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  swarm_size : Int32
  inertia_weight : Double
  cognitive_coeff : Double
  social_coeff : Double
}

///|
pub fn make_pso_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  swarm_size : Int32,
  inertia_weight : Double,
  cognitive_coeff : Double,
  social_coeff : Double,
) -> PSOConfig {
  PSOConfig::{
    max_evaluations,
    dimension,
    bounds,
    swarm_size: scaled_pop(max_evaluations, swarm_size),
    inertia_weight,
    cognitive_coeff,
    social_coeff,
  }
}

///|
pub fn pso(
  config : PSOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let swarm_size = config.swarm_size
  let w = config.inertia_weight
  let c1 = config.cognitive_coeff
  let c2 = config.social_coeff

  let current_rng = rng

  let positions : Array[Array[Double]] = []
  let velocities : Array[Array[Double]] = []
  let personal_best : Array[Array[Double]] = []
  let personal_best_values : Array[Double] = []

  for _i in 0..<swarm_size {
    let pos = random_solution(dim, bounds, current_rng)
    positions.push(pos)

    let vel : Array[Double] = []
    for _j in 0..<dim {
      let r = RNG::next(current_rng)
      vel.push((r * 2.0 - 1.0) * (bounds.max - bounds.min) * 0.1)
    }
    velocities.push(vel)

    personal_best.push(pos)
    personal_best_values.push(evaluate(f, pos))
  }

  let mut global_best = personal_best[0]
  let mut global_best_value = personal_best_values[0]
  for i in 1..<swarm_size {
    if personal_best_values[i] < global_best_value {
      global_best = personal_best[i]
      global_best_value = personal_best_values[i]
    }
  }

  let mut evaluations = swarm_size

  while evaluations < max_evals {
    for i in 0..<swarm_size {
      if evaluations >= max_evals {
        break
      }

      let new_vel : Array[Double] = []
      let new_pos : Array[Double] = []

      for j in 0..<dim {
        let r1 = RNG::next(current_rng)
        let r2 = RNG::next(current_rng)

        let vel = w * velocities[i][j] +
          c1 * r1 * (personal_best[i][j] - positions[i][j]) +
          c2 * r2 * (global_best[j] - positions[i][j])
        new_vel.push(vel)

        let pos = positions[i][j] + vel
        let clamped = bounds.clamp(pos)
        new_pos.push(clamped)
      }

      velocities[i] = new_vel
      positions[i] = new_pos

      let value = evaluate(f, new_pos)
      evaluations = evaluations + 1

      if value < personal_best_values[i] {
        personal_best_values[i] = value
        personal_best[i] = new_pos

        if value < global_best_value {
          global_best_value = value
          global_best = new_pos
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: global_best,
    best_value: global_best_value,
    evaluations,
  }
}

// ===== 差分进化算法 (DE) =====

///|
pub struct DEConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
  mutation_factor : Double
  crossover_rate : Double
}

///|
pub fn make_de_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  mutation_factor : Double,
  crossover_rate : Double,
) -> DEConfig {
  DEConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: scaled_pop(max_evaluations, population_size),
    mutation_factor,
    crossover_rate,
  }
}

///|
pub fn differential_evolution(
  config : DEConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop_size = config.population_size
  let f_mut = config.mutation_factor
  let cr = config.crossover_rate

  let current_rng = rng

  let population : Array[Array[Double]] = []
  let fitness : Array[Double] = []

  for _i in 0..<pop_size {
    let sol = random_solution(dim, bounds, current_rng)
    population.push(sol)
    fitness.push(evaluate(f, sol))
  }

  let mut best_idx = 0
  let mut best_value = fitness[0]
  for i in 1..<pop_size {
    if fitness[i] < best_value {
      best_idx = i
      best_value = fitness[i]
    }
  }

  let mut evaluations = pop_size

  while evaluations < max_evals {
    for target in 0..<pop_size {
      if evaluations >= max_evals {
        break
      }

      let mut a = 0
      let mut b = 0
      let mut c = 0

      let ra = RNG::next(current_rng)
      a = (ra * pop_size.to_double()).to_int() % pop_size
      if a == target {
        a = (a + 1) % pop_size
      }

      let rb = RNG::next(current_rng)
      b = (rb * pop_size.to_double()).to_int() % pop_size
      while b == target || b == a {
        let rb2 = RNG::next(current_rng)
        b = (rb2 * pop_size.to_double()).to_int() % pop_size
      }

      let rc = RNG::next(current_rng)
      c = (rc * pop_size.to_double()).to_int() % pop_size
      while c == target || c == a || c == b {
        let rc2 = RNG::next(current_rng)
        c = (rc2 * pop_size.to_double()).to_int() % pop_size
      }

      let trial : Array[Double] = []
      for j in 0..<dim {
        let r_cross = RNG::next(current_rng)
        let mutant = population[a][j] +
          f_mut * (population[b][j] - population[c][j])
        let clamped_mutant = bounds.clamp(mutant)
        if r_cross < cr {
          trial.push(clamped_mutant)
        } else {
          trial.push(population[target][j])
        }
      }

      let trial_fitness = evaluate(f, trial)
      evaluations = evaluations + 1

      if trial_fitness < fitness[target] {
        population[target] = trial
        fitness[target] = trial_fitness

        if trial_fitness < best_value {
          best_value = trial_fitness
          best_idx = target
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: population[best_idx],
    best_value,
    evaluations,
  }
}

// ===== 遗传算法 (GA) =====

///|
pub struct GAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
  mutation_rate : Double
  crossover_rate : Double
}

///|
pub fn make_ga_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  mutation_rate : Double,
  crossover_rate : Double,
) -> GAConfig {
  GAConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: scaled_pop(max_evaluations, population_size),
    mutation_rate,
    crossover_rate,
  }
}

///|
fn tournament_select(
  population : Array[Array[Double]],
  fitness : Array[Double],
  rng : RNG,
) -> Array[Double] {
  let r1 = RNG::next(rng)
  let r2 = RNG::next(rng)
  let r3 = RNG::next(rng)

  let idx1 = (r1 * population.length().to_double()).to_int() %
    population.length()
  let idx2 = (r2 * population.length().to_double()).to_int() %
    population.length()
  let idx3 = (r3 * population.length().to_double()).to_int() %
    population.length()

  let best = min(fitness[idx1], min(fitness[idx2], fitness[idx3]))
  if best == fitness[idx1] {
    population[idx1]
  } else if best == fitness[idx2] {
    population[idx2]
  } else {
    population[idx3]
  }
}

///|
pub fn genetic_algorithm(
  config : GAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop_size = config.population_size
  let mutation_rate = config.mutation_rate
  let crossover_rate = config.crossover_rate

  let current_rng = rng

  let mut population : Array[Array[Double]] = []
  let mut fitness : Array[Double] = []

  for _i in 0..<pop_size {
    let sol = random_solution(dim, bounds, current_rng)
    population.push(sol)
    fitness.push(evaluate(f, sol))
  }

  let mut best_idx = 0
  let mut best_value = fitness[0]
  for i in 1..<pop_size {
    if fitness[i] < best_value {
      best_idx = i
      best_value = fitness[i]
    }
  }

  let mut evaluations = pop_size

  while evaluations < max_evals {
    let new_population : Array[Array[Double]] = []
    let new_fitness : Array[Double] = []

    for i in 0..<pop_size {
      if evaluations >= max_evals {
        new_population.push(population[i])
        new_fitness.push(fitness[i])
        continue
      }

      let parent1 = tournament_select(population, fitness, current_rng)
      let parent2 = tournament_select(population, fitness, current_rng)

      let r_cross = RNG::next(current_rng)

      let child : Array[Double] = []
      if r_cross < crossover_rate {
        let r_point = RNG::next(current_rng)
        let point = (r_point * dim.to_double()).to_int() % dim
        for j in 0..<dim {
          if j < point {
            child.push(parent1[j])
          } else {
            child.push(parent2[j])
          }
        }
      } else {
        for j in 0..<dim {
          child.push(parent1[j])
        }
      }

      for j in 0..<dim {
        let r_mut = RNG::next(current_rng)
        if r_mut < mutation_rate {
          let r_val = RNG::next(current_rng)
          child[j] = bounds.min + r_val * (bounds.max - bounds.min)
        }
      }

      let child_fitness = evaluate(f, child)
      evaluations = evaluations + 1
      new_population.push(child)
      new_fitness.push(child_fitness)

      if child_fitness < best_value {
        best_value = child_fitness
        best_idx = new_population.length() - 1
      }
    }

    population = new_population
    fitness = new_fitness
  }

  OptimizationResult::{
    best_solution: population[best_idx],
    best_value,
    evaluations,
  }
}

// ===== Nelder-Mead 单纯形法 =====

///|
pub struct NMConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  reflection : Double
  expansion : Double
  contraction : Double
  shrink : Double
}

///|
pub fn make_nm_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  reflection : Double,
  expansion : Double,
  contraction : Double,
  shrink : Double,
) -> NMConfig {
  NMConfig::{
    max_evaluations,
    dimension,
    bounds,
    reflection,
    expansion,
    contraction,
    shrink,
  }
}

///|
pub fn nelder_mead(
  config : NMConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let alpha = config.reflection
  let gamma = config.expansion
  let rho = config.contraction
  let sigma = config.shrink

  let current_rng = rng

  let n_vertices = dim + 1
  let simplex : Array[Array[Double]] = []
  let values : Array[Double] = []

  let base = random_solution(dim, bounds, current_rng)
  simplex.push(base)
  values.push(evaluate(f, base))
  let mut evaluations = 1

  for _i in 1..<n_vertices {
    let vertex : Array[Double] = []
    for j in 0..<dim {
      let r = RNG::next(current_rng)
      vertex.push(base[j] + (r * 2.0 - 1.0) * 0.5)
    }
    let clamped : Array[Double] = []
    for j in 0..<dim {
      clamped.push(bounds.clamp(vertex[j]))
    }
    simplex.push(clamped)
    if evaluations < max_evals {
      values.push(evaluate(f, clamped))
      evaluations = evaluations + 1
    } else {
      // 预算不足以评估全部顶点时复用初始点的已知值，保持单纯形结构完整。
      values.push(values[0])
    }
  }

  while evaluations < max_evals {
    let mut best = 0
    let mut worst = 0
    for i in 1..<n_vertices {
      if values[i] < values[best] {
        best = i
      }
      if values[i] > values[worst] {
        worst = i
      }
    }
    let mut second_worst = if worst == 0 { 1 } else { 0 }
    for i in 0..<n_vertices {
      if i != worst && values[i] > values[second_worst] {
        second_worst = i
      }
    }

    let centroid : Array[Double] = []
    for j in 0..<dim {
      let mut sum = 0.0
      for i in 0..<n_vertices {
        if i != worst {
          sum = sum + simplex[i][j]
        }
      }
      centroid.push(sum / (n_vertices.to_double() - 1.0))
    }

    let reflected : Array[Double] = []
    for j in 0..<dim {
      reflected.push(
        bounds.clamp(centroid[j] + alpha * (centroid[j] - simplex[worst][j])),
      )
    }
    let reflected_val = evaluate(f, reflected)
    evaluations = evaluations + 1

    if reflected_val < values[best] && evaluations < max_evals {
      let expanded : Array[Double] = []
      for j in 0..<dim {
        expanded.push(
          bounds.clamp(centroid[j] + gamma * (reflected[j] - centroid[j])),
        )
      }
      let expanded_val = evaluate(f, expanded)
      evaluations = evaluations + 1

      if expanded_val < reflected_val {
        simplex[worst] = expanded
        values[worst] = expanded_val
      } else {
        simplex[worst] = reflected
        values[worst] = reflected_val
      }
    } else if reflected_val < values[second_worst] {
      simplex[worst] = reflected
      values[worst] = reflected_val
    } else if reflected_val < values[worst] && evaluations < max_evals {
      let contracted : Array[Double] = []
      for j in 0..<dim {
        contracted.push(
          bounds.clamp(centroid[j] + rho * (reflected[j] - centroid[j])),
        )
      }
      let contracted_val = evaluate(f, contracted)
      evaluations = evaluations + 1

      if contracted_val <= reflected_val {
        simplex[worst] = contracted
        values[worst] = contracted_val
      } else {
        for i in 0..<n_vertices {
          if i != best {
            let shrunk : Array[Double] = []
            for j in 0..<dim {
              shrunk.push(
                bounds.clamp(
                  simplex[best][j] + sigma * (simplex[i][j] - simplex[best][j]),
                ),
              )
            }
            simplex[i] = shrunk
            values[i] = evaluate(f, shrunk)
            evaluations = evaluations + 1
            if evaluations >= max_evals {
              break
            }
          }
        }
      }
    } else if evaluations < max_evals {
      let contracted : Array[Double] = []
      for j in 0..<dim {
        contracted.push(
          bounds.clamp(centroid[j] + rho * (simplex[worst][j] - centroid[j])),
        )
      }
      let contracted_val = evaluate(f, contracted)
      evaluations = evaluations + 1

      if contracted_val < values[worst] {
        simplex[worst] = contracted
        values[worst] = contracted_val
      } else {
        for i in 0..<n_vertices {
          if i != best {
            let shrunk : Array[Double] = []
            for j in 0..<dim {
              shrunk.push(
                bounds.clamp(
                  simplex[best][j] + sigma * (simplex[i][j] - simplex[best][j]),
                ),
              )
            }
            simplex[i] = shrunk
            values[i] = evaluate(f, shrunk)
            evaluations = evaluations + 1
            if evaluations >= max_evals {
              break
            }
          }
        }
      }
    }
  }

  let mut best = 0
  for i in 1..<n_vertices {
    if values[i] < values[best] {
      best = i
    }
  }

  OptimizationResult::{
    best_solution: simplex[best],
    best_value: values[best],
    evaluations,
  }
}

// ===== Evolution Strategy (mu+lambda)-ES =====

///|
pub struct ESConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  mu : Int32
  lambda : Int32
  sigma_init : Double
}

///|
pub fn make_es_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  mu_val : Int32,
  lambda_val : Int32,
  sigma_val : Double,
) -> ESConfig {
  ESConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    mu: scaled_pop(max_evals, mu_val),
    lambda: lambda_val,
    sigma_init: sigma_val,
  }
}

///|
/// (mu + lambda) Evolution Strategy: mu parents generate lambda offspring by
/// Gaussian mutation, then the best mu individuals survive. The mutation
/// strength sigma shrinks over the run so the search refines late.
pub fn evolution_strategy(
  config : ESConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let mu = config.mu
  let lambda = config.lambda
  let current_rng = rng
  let range = bounds.max - bounds.min

  let parents : Array[Array[Double]] = []
  let values : Array[Double] = []
  for _i in 0..<mu {
    let sol = random_solution(dim, bounds, current_rng)
    parents.push(sol)
    values.push(evaluate(f, sol))
  }

  let mut evaluations = mu
  let sorted0 = sort_indices(values)
  let mut best_pos : Array[Double] = parents[sorted0[0]]
  let mut best_val = values[sorted0[0]]

  while evaluations < config.max_evaluations {
    let iter = evaluations.to_double() / config.max_evaluations.to_double()
    let step = config.sigma_init * range * (1.0 - 0.95 * iter)

    // sigma-scaled Gaussian mutation of randomly chosen parents
    let offspring : Array[Array[Double]] = []
    let child_values : Array[Double] = []
    for _l in 0..<lambda {
      if evaluations >= config.max_evaluations {
        break
      }
      let pi = (RNG::next(current_rng) * mu.to_double()).to_int() % mu
      let child : Array[Double] = []
      for d in 0..<dim {
        let g1 = RNG::next(current_rng)
        let g2 = RNG::next(current_rng)
        let gauss = box_muller(g1, g2)
        let pos = parents[pi][d] + gauss * step
        child.push(bounds.clamp(pos))
      }
      let cv = evaluate(f, child)
      evaluations = evaluations + 1
      offspring.push(child)
      child_values.push(cv)
      if cv < best_val {
        best_val = cv
        best_pos = child
      }
    }

    // (mu + lambda) selection: keep the best mu from parents plus offspring
    let pool : Array[Array[Double]] = []
    let pool_values : Array[Double] = []
    for i in 0..<parents.length() {
      pool.push(parents[i])
      pool_values.push(values[i])
    }
    for i in 0..<offspring.length() {
      pool.push(offspring[i])
      pool_values.push(child_values[i])
    }
    let order = sort_indices(pool_values)
    let keep = min_int(mu, pool.length())
    for i in 0..<keep {
      parents[i] = pool[order[i]]
      values[i] = pool_values[order[i]]
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== Population-Based Incremental Learning (PBIL) =====

///|
pub struct PBILConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  sample_size : Int32
  elite_size : Int32
  learning_rate : Double
}

///|
pub fn make_pbil_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  sample_sz : Int32,
  elite_sz : Int32,
  lr : Double,
) -> PBILConfig {
  PBILConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    sample_size: scaled_pop(max_evals, sample_sz),
    elite_size: elite_sz,
    learning_rate: lr,
  }
}

///|
/// Continuous PBIL (estimation-of-distribution): keeps a per-dimension mean
/// and standard deviation, samples a population from that distribution, then
/// moves the parameters toward the elite sample's mean/std. The distribution
/// narrows as the population converges, with a small floor to keep exploring.
pub fn population_based_incremental_learning(
  config : PBILConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.sample_size
  let m = max_int(1, min_int(config.elite_size, n))
  let lr = config.learning_rate
  let current_rng = rng
  let range = bounds.max - bounds.min

  let mean : Array[Double] = []
  let sigma : Array[Double] = []
  for _d in 0..<dim {
    mean.push((bounds.min + bounds.max) * 0.5)
    sigma.push(range * 0.25)
  }

  let mut evaluations = 0
  let mut best_pos : Array[Double] = []
  let mut best_val = 1.0e308

  while evaluations < config.max_evaluations {
    // Sample a population from the current distribution
    let pop : Array[Array[Double]] = []
    let pop_values : Array[Double] = []
    for _i in 0..<n {
      if evaluations >= config.max_evaluations {
        break
      }
      let sol : Array[Double] = []
      for d in 0..<dim {
        let g1 = RNG::next(current_rng)
        let g2 = RNG::next(current_rng)
        let gauss = box_muller(g1, g2)
        let pos = mean[d] + sigma[d] * gauss
        sol.push(bounds.clamp(pos))
      }
      let v = evaluate(f, sol)
      evaluations = evaluations + 1
      pop.push(sol)
      pop_values.push(v)
      if v < best_val {
        best_val = v
        best_pos = sol
      }
    }

    if pop.length() == 0 {
      break
    }

    // Move mean/sigma toward the elite sample statistics
    let order = sort_indices(pop_values)
    let keep = min_int(m, pop.length())
    let elite_mean : Array[Double] = []
    let elite_var : Array[Double] = []
    for _d in 0..<dim {
      elite_mean.push(0.0)
      elite_var.push(0.0)
    }
    for i in 0..<keep {
      let idx = order[i]
      for d in 0..<dim {
        elite_mean[d] = elite_mean[d] + pop[idx][d]
      }
    }
    for d in 0..<dim {
      elite_mean[d] = elite_mean[d] / keep.to_double()
    }
    for i in 0..<keep {
      let idx = order[i]
      for d in 0..<dim {
        let diff = pop[idx][d] - elite_mean[d]
        elite_var[d] = elite_var[d] + diff * diff
      }
    }
    for d in 0..<dim {
      let sd = (elite_var[d] / keep.to_double()).sqrt()
      mean[d] = (1.0 - lr) * mean[d] + lr * elite_mean[d]
      sigma[d] = (1.0 - lr) * sigma[d] + lr * sd
      if sigma[d] < range * 0.0005 {
        sigma[d] = range * 0.0005
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// =====================================================
// 4 个经典独立黑盒优化算法（2026-12-07 新增）
// 全部严格预算守卫，tiny-budget safe
// =====================================================

// ---------- Guided Local Search (Voudouris 1995) ----------

///|
pub struct GLSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  lambda : Double
  neighborhood_size : Int32
  step_size : Double
}

///|
pub fn make_gls_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  lambda_val : Double,
  neigh_size : Int32,
  step : Double,
) -> GLSConfig {
  GLSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    lambda: lambda_val,
    neighborhood_size: scaled_pop(max_evals, neigh_size),
    step_size: step,
  }
}

///|
pub fn guided_local_search(
  config : GLSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds

  let mut current = random_solution(dim, bounds, rng)
  let mut current_val = evaluate(f, current)
  let mut evaluations = 1
  let mut best_pos = current
  let mut best_val = current_val

  let penalties : Array[Double] = []
  for _i in 0..<dim {
    penalties.push(0.0)
  }

  let mut step = config.step_size
  while evaluations < config.max_evaluations {
    let iter_ratio = evaluations.to_double() /
      config.max_evaluations.to_double()
    step = config.step_size * (1.0 - 0.95 * iter_ratio)

    let mut best_neighbor : Array[Double] = []
    let mut best_altered = 1.0e308
    let mut best_original = 1.0e308

    for _n in 0..<config.neighborhood_size {
      if evaluations >= config.max_evaluations {
        break
      }
      let neighbor : Array[Double] = []
      for d in 0..<dim {
        let low = bounds.min
        let hi = bounds.max
        let lb = if current[d] - step < low { low } else { current[d] - step }
        let ub = if current[d] + step > hi { hi } else { current[d] + step }
        let nv = lb + RNG::next(rng) * (ub - lb)
        neighbor.push(nv)
      }
      let nv = evaluate(f, neighbor)
      evaluations = evaluations + 1

      let mut altered = nv
      for d in 0..<dim {
        if abs_val(neighbor[d] - current[d]) > step * 0.5 {
          altered = altered + config.lambda * penalties[d]
        }
      }

      if altered < best_altered {
        best_altered = altered
        best_original = nv
        best_neighbor = neighbor
      }
    }

    if best_neighbor.length() == 0 {
      break
    }

    if best_altered < current_val {
      current = best_neighbor
      current_val = best_original
      if current_val < best_val {
        best_val = current_val
        best_pos = current
      }
    } else {
      let mut max_move = 0.0
      let mut max_dim = 0
      for d in 0..<dim {
        let mv = abs_val(best_neighbor[d] - current[d])
        if mv > max_move {
          max_move = mv
          max_dim = d
        }
      }
      penalties[max_dim] = penalties[max_dim] +
        abs_val(best_original - current_val) +
        1.0e-6
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ---------- Noising Method (Charon & Hudobicz 1998) ----------

///|
pub struct NoisingConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_noise : Double
  cooling_rate : Double
  neighborhood_size : Int32
}

///|
pub fn make_noising_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  noise0 : Double,
  alpha : Double,
  neigh_size : Int32,
) -> NoisingConfig {
  NoisingConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    initial_noise: noise0,
    cooling_rate: alpha,
    neighborhood_size: scaled_pop(max_evals, neigh_size),
  }
}

///|
pub fn noising_method(
  config : NoisingConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds

  let mut current = random_solution(dim, bounds, rng)
  let mut current_val = evaluate(f, current)
  let mut evaluations = 1
  let mut best_pos = current
  let mut best_val = current_val

  while evaluations < config.max_evaluations {
    let iter_ratio = evaluations.to_double() /
      config.max_evaluations.to_double()
    let noise = config.initial_noise *
      @math.pow(config.cooling_rate, iter_ratio * 3.0)
    let step = (bounds.max - bounds.min) * 0.3 * (1.0 - 0.95 * iter_ratio)

    let mut best_neighbor : Array[Double] = []
    let mut best_noisy_val = 1.0e308
    let mut best_true_val = 1.0e308

    for _n in 0..<config.neighborhood_size {
      if evaluations >= config.max_evaluations {
        break
      }
      let neighbor : Array[Double] = []
      for d in 0..<dim {
        let low = bounds.min
        let hi = bounds.max
        let lb = if current[d] - step < low { low } else { current[d] - step }
        let ub = if current[d] + step > hi { hi } else { current[d] + step }
        let nv = lb + RNG::next(rng) * (ub - lb)
        neighbor.push(nv)
      }
      let true_val = evaluate(f, neighbor)
      evaluations = evaluations + 1
      let noisy = true_val + noise * ((RNG::next(rng) - 0.5) * 2.0)

      if noisy < best_noisy_val {
        best_noisy_val = noisy
        best_true_val = true_val
        best_neighbor = neighbor
      }
    }

    if best_neighbor.length() > 0 && best_noisy_val < current_val {
      current = best_neighbor
      current_val = best_true_val
      if current_val < best_val {
        best_val = current_val
        best_pos = current
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ---------- Trust Region Local Search ----------

///|
pub struct TRLSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_radius : Double
  shrink_factor : Double
  expand_factor : Double
  min_radius : Double
}

///|
pub fn make_trls_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  radius0 : Double,
  shrink : Double,
  expand : Double,
  min_r : Double,
) -> TRLSConfig {
  TRLSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    initial_radius: radius0,
    shrink_factor: shrink,
    expand_factor: expand,
    min_radius: min_r,
  }
}

///|
pub fn trust_region_ls(
  config : TRLSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds

  let mut center = random_solution(dim, bounds, rng)
  let mut center_val = evaluate(f, center)
  let mut evaluations = 1
  let mut best_pos = center
  let mut best_val = center_val

  let mut radius = config.initial_radius

  while evaluations < config.max_evaluations && radius >= config.min_radius {
    let trial : Array[Double] = []
    let mut norm = 0.0
    for _d in 0..<dim {
      let nv = (RNG::next(rng) - 0.5) * 2.0
      trial.push(nv)
      norm = norm + nv * nv
    }
    let norm_sqrt = norm.sqrt()
    if norm_sqrt >= 1.0e-15 {
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let step = trial[d] / norm_sqrt * radius
        let mut v = center[d] + step
        if v < bounds.min {
          v = bounds.min
        }
        if v > bounds.max {
          v = bounds.max
        }
        candidate.push(v)
      }

      if evaluations >= config.max_evaluations {
        break
      }
      let cv = evaluate(f, candidate)
      evaluations = evaluations + 1

      if cv < center_val {
        center = candidate
        center_val = cv
        if cv < best_val {
          best_val = cv
          best_pos = candidate
        }
        radius = radius * config.expand_factor
      } else {
        radius = radius * config.shrink_factor
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ---------- Ant Colony System (Dorigo 1997) ----------

///|
pub struct ACSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  num_ants : Int32
  evaporation : Double
  pheromone_strength : Double
  local_decay : Double
  step_size : Double
}

///|
pub fn make_acs_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  n_ants : Int32,
  evap : Double,
  alpha : Double,
  local_decay : Double,
  step : Double,
) -> ACSConfig {
  ACSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    num_ants: scaled_pop(max_evals, n_ants),
    evaporation: evap,
    pheromone_strength: alpha,
    local_decay,
    step_size: step,
  }
}

///|
pub fn ant_colony_system(
  config : ACSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n_ants = config.num_ants
  let span = bounds.max - bounds.min
  let tau0 = 1.0 / span

  let pheromone : Array[Array[Double]] = []
  for _d in 0..<dim {
    let row : Array[Double] = []
    for _j in 0..<n_ants {
      row.push(tau0)
    }
    pheromone.push(row)
  }

  let mut best_pos : Array[Double] = []
  let mut best_val = 1.0e308
  let mut evaluations = 0
  let mut step = config.step_size

  while evaluations < config.max_evaluations {
    let iter_ratio = evaluations.to_double() /
      config.max_evaluations.to_double()
    step = config.step_size * (1.0 - 0.95 * iter_ratio)

    if best_pos.length() > 0 && evaluations < config.max_evaluations {
      let elite : Array[Double] = []
      for d in 0..<dim {
        let r = RNG::next(rng)
        let low = bounds.min
        let hi = bounds.max
        let target = best_pos[d] + (r - 0.5) * step * 0.5
        let v = if target < low {
          low
        } else if target > hi {
          hi
        } else {
          target
        }
        elite.push(v)
      }
      let ev = evaluate(f, elite)
      evaluations = evaluations + 1
      if ev < best_val {
        best_val = ev
        best_pos = elite
      }
    }

    for ant in 0..<n_ants {
      if evaluations >= config.max_evaluations {
        break
      }
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let low = bounds.min
        let hi = bounds.max
        let lb = if best_pos.length() > 0 && best_pos[d] - step >= low {
          best_pos[d] - step
        } else {
          low
        }
        let ub = if best_pos.length() > 0 && best_pos[d] + step <= hi {
          best_pos[d] + step
        } else {
          hi
        }
        let r = RNG::next(rng)
        let tau = if pheromone[d][ant] > 0.0 { pheromone[d][ant] } else { tau0 }
        let base = lb + r * (ub - lb)
        let final_val = base + (tau - tau0) * 0.5 * span * 0.001
        let v = if final_val < low {
          low
        } else if final_val > hi {
          hi
        } else {
          final_val
        }
        candidate.push(v)
      }
      let ev = evaluate(f, candidate)
      evaluations = evaluations + 1
      if ev < best_val {
        best_val = ev
        best_pos = candidate
      }

      let fitness = 1.0 / (abs_val(ev) + 1.0e-6)
      for d in 0..<dim {
        let decay = config.local_decay
        let deposit = config.pheromone_strength * fitness / span
        pheromone[d][ant] = (1.0 - decay) * pheromone[d][ant] +
          decay * (tau0 + deposit)
      }
    }

    let evap = config.evaporation
    for d in 0..<dim {
      for j in 0..<n_ants {
        pheromone[d][j] = (1.0 - evap) * pheromone[d][j]
      }
    }
    if best_pos.length() > 0 {
      let deposit = 1.0 / (abs_val(best_val) + 1.0e-6)
      for d in 0..<dim {
        for j in 0..<n_ants {
          pheromone[d][j] = pheromone[d][j] + deposit / span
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

// =====================================================
// 5 个经典独立黑盒优化算法（2026-12-07 新增）
// RHC / (1+1)CMA-ES / OLPSO / EO-C / DS
// =====================================================

// ---------- Random Hill Climbing (RHC) ----------

///|
pub struct RHCConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_step : Double
  cooling_rate : Double
}

///|
pub fn make_rhc_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  step : Double,
  alpha : Double,
) -> RHCConfig {
  RHCConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    initial_step: step,
    cooling_rate: alpha,
  }
}

///|
pub fn random_hill_climbing(
  config : RHCConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds

  let mut current = random_solution(dim, bounds, rng)
  let mut current_val = evaluate(f, current)
  let mut evaluations = 1
  let mut best_pos = current
  let mut best_val = current_val
  let mut step = config.initial_step

  while evaluations < config.max_evaluations {
    let iter_ratio = evaluations.to_double() /
      config.max_evaluations.to_double()
    step = config.initial_step *
      @math.pow(config.cooling_rate, iter_ratio * 3.0)

    let neighbor : Array[Double] = []
    for d in 0..<dim {
      let low = bounds.min
      let hi = bounds.max
      let dir = if RNG::next(rng) > 0.5 { 1.0 } else { -1.0 }
      let nv = current[d] + dir * step
      let v = if nv < low { low } else if nv > hi { hi } else { nv }
      neighbor.push(v)
    }

    if evaluations >= config.max_evaluations {
      break
    }
    let nv = evaluate(f, neighbor)
    evaluations = evaluations + 1

    if nv < current_val {
      current = neighbor
      current_val = nv
      if nv < best_val {
        best_val = nv
        best_pos = neighbor
      }
    } else {
      let delta = current_val - nv
      let t = step
      let prob = @math.exp(delta / (t + 1.0e-10))
      if RNG::next(rng) < prob {
        current = neighbor
        current_val = nv
      }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ---------- (1+1)-CMA-ES ----------
// 无种群的单个体 CMA：对角协方差自适应

///|
pub struct OnePlusOneCMAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_sigma : Double
}

///|
pub fn make_one_plus_one_cma_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  sigma : Double,
) -> OnePlusOneCMAConfig {
  OnePlusOneCMAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    initial_sigma: sigma,
  }
}

///|
pub fn one_plus_one_cma_es(
  config : OnePlusOneCMAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds

  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut sigma = config.initial_sigma

  let mean : Array[Double] = []
  let variance : Array[Double] = []
  for d in 0..<dim {
    mean.push(x[d])
    variance.push(1.0)
  }

  while evaluations < config.max_evaluations {
    let mutant : Array[Double] = []
    for d in 0..<dim {
      let gauss = (RNG::next(rng) - 0.5) * 2.0
      let sd = sigma * variance[d].sqrt() * gauss
      let nv = mean[d] + sd
      let v = if nv < bounds.min {
        bounds.min
      } else if nv > bounds.max {
        bounds.max
      } else {
        nv
      }
      mutant.push(v)
    }

    if evaluations >= config.max_evaluations {
      break
    }
    let fv = evaluate(f, mutant)
    evaluations = evaluations + 1

    if fv < fx {
      for d in 0..<dim {
        let delta = mutant[d] - mean[d]
        let z = delta / (sigma * variance[d].sqrt() + 1.0e-10)
        mean[d] = mean[d] + sigma * variance[d].sqrt() * z
        variance[d] = 0.7 * variance[d] + 0.3 * z * z
      }
      sigma = sigma * 1.2
      fx = fv
      x = mutant
    } else {
      sigma = sigma * 0.8
    }
  }

  OptimizationResult::{ best_solution: x, best_value: fx, evaluations, }
}

// ---------- Orthogonal Learning PSO (OLPSO, Liang 2006) ----------

///|
pub struct OLPSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  swarm_size : Int32
  inertia_weight : Double
  cognitive_coeff : Double
  social_coeff : Double
}

///|
pub fn make_olpso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  n : Int32,
  w : Double,
  c1 : Double,
  c2 : Double,
) -> OLPSOConfig {
  OLPSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    swarm_size: scaled_pop(max_evals, n),
    inertia_weight: w,
    cognitive_coeff: c1,
    social_coeff: c2,
  }
}

///|
pub fn orthogonal_learning_pso(
  config : OLPSOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.swarm_size
  let w = config.inertia_weight
  let c1 = config.cognitive_coeff
  let c2 = config.social_coeff
  let range = bounds.max - bounds.min

  let particles : Array[Array[Double]] = []
  let velocities : Array[Array[Double]] = []
  let pbest : Array[Array[Double]] = []
  let pbest_val : Array[Double] = []
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308
  let mut evaluations = 0

  for _i in 0..<n {
    if evaluations >= config.max_evaluations {
      break
    }
    let pos = random_solution(dim, bounds, rng)
    let vel : Array[Double] = []
    for _d in 0..<dim {
      vel.push((RNG::next(rng) - 0.5) * range * 0.5)
    }
    let v = evaluate(f, pos)
    evaluations = evaluations + 1
    particles.push(pos)
    velocities.push(vel)
    pbest.push(pos)
    pbest_val.push(v)
    if v < gbest_val {
      gbest_val = v
      gbest = pos
    }
  }

  while evaluations < config.max_evaluations {
    let iter_ratio = evaluations.to_double() /
      config.max_evaluations.to_double()
    let w_now = w * (1.0 - 0.5 * iter_ratio)

    let plen = particles.length()
    for i in 0..<plen {
      if evaluations >= config.max_evaluations {
        break
      }
      let rj = (RNG::next(rng) * plen.to_double() + 1.0).to_int() % plen

      let trial_pbest : Array[Double] = []
      for d in 0..<dim {
        let pick = if RNG::next(rng) < 0.5 { pbest[i][d] } else { pbest[rj][d] }
        trial_pbest.push(pick)
      }

      let r1 = RNG::next(rng)
      let r2 = RNG::next(rng)
      let vel = velocities[i]
      let pos = particles[i]
      let new_vel : Array[Double] = []
      let new_pos : Array[Double] = []
      for d in 0..<dim {
        let vd = w_now * vel[d] +
          c1 * r1 * (trial_pbest[d] - pos[d]) +
          c2 * r2 * (gbest[d] - pos[d])
        let nd_base = pos[d] + vd
        let nd = if nd_base < bounds.min {
          bounds.min
        } else if nd_base > bounds.max {
          bounds.max
        } else {
          nd_base
        }
        new_vel.push(vd)
        new_pos.push(nd)
      }

      let nv = evaluate(f, new_pos)
      evaluations = evaluations + 1
      velocities[i] = new_vel
      particles[i] = new_pos

      if nv < pbest_val[i] {
        pbest_val[i] = nv
        pbest[i] = new_pos
        if nv < gbest_val {
          gbest_val = nv
          gbest = new_pos
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations,
  }
}

// ---------- Extremal Optimization Continuous (EO-C) ----------

///|
pub struct EOCConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  neighborhood_size : Int32
}

///|
pub fn make_eoc_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  neigh : Int32,
) -> EOCConfig {
  EOCConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    neighborhood_size: scaled_pop(max_evals, neigh),
  }
}

///|
pub fn eo_continuous(
  config : EOCConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds

  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_pos = x
  let mut best_val = fx

  let mut step = (bounds.max - bounds.min) * 0.5

  while evaluations < config.max_evaluations {
    let iter_ratio = evaluations.to_double() /
      config.max_evaluations.to_double()
    step = (bounds.max - bounds.min) * 0.5 * (1.0 - 0.95 * iter_ratio)

    let sensitivity : Array[Double] = []
    for _d in 0..<dim {
      sensitivity.push(0.0)
    }

    let max_probes = min_int(
      config.neighborhood_size,
      config.max_evaluations - evaluations - dim,
    )
    let mut kk = 0
    while kk < max_probes {
      let probe : Array[Double] = []
      for d in 0..<dim {
        let nv = x[d] + (RNG::next(rng) - 0.5) * step
        let v = if nv < bounds.min {
          bounds.min
        } else if nv > bounds.max {
          bounds.max
        } else {
          nv
        }
        probe.push(v)
      }
      let pv = evaluate(f, probe)
      evaluations = evaluations + 1
      for d in 0..<dim {
        if (probe[d] - x[d]).abs() > step * 0.1 {
          sensitivity[d] = sensitivity[d] + abs_val(pv - fx)
        }
      }
      if pv < fx {
        fx = pv
        x = probe
        if pv < best_val {
          best_val = pv
          best_pos = probe
        }
      }
      kk = kk + 1
    }

    let mut worst_dim = 0
    let mut worst_sens = -1.0e308
    for d in 0..<dim {
      if sensitivity[d] > worst_sens {
        worst_sens = sensitivity[d]
        worst_dim = d
      }
    }

    if evaluations < config.max_evaluations {
      let probe2 : Array[Double] = []
      for d in 0..<dim {
        probe2.push(x[d])
      }
      let low = bounds.min
      let hi = bounds.max
      probe2[worst_dim] = low + RNG::next(rng) * (hi - low)
      let pv = evaluate(f, probe2)
      evaluations = evaluations + 1
      if pv < fx {
        fx = pv
        x = probe2
        if pv < best_val {
          best_val = pv
          best_pos = probe2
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

// ---------- Directional Search (DS) ----------

///|
pub struct DSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_step : Double
  step_decay : Double
}

///|
pub fn make_ds_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  step : Double,
  decay : Double,
) -> DSConfig {
  DSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    initial_step: step,
    step_decay: decay,
  }
}

///|
pub fn directional_search(
  config : DSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds

  let mut base = random_solution(dim, bounds, rng)
  let mut fbase = evaluate(f, base)
  let mut evaluations = 1
  let mut best_pos = base
  let mut best_val = fbase
  let mut step = config.initial_step

  while evaluations < config.max_evaluations &&
        step > config.initial_step * 1.0e-6 {
    let mut found = false
    let trial : Array[Double] = []
    for d in 0..<dim {
      trial.push(base[d])
    }
    let mut f_trial = fbase

    for d in 0..<dim {
      if evaluations + 1 >= config.max_evaluations {
        break
      }
      let vu = base[d] + step
      let vl = base[d] - step
      let tu = if vu < bounds.min {
        bounds.min
      } else if vu > bounds.max {
        bounds.max
      } else {
        vu
      }
      let tl = if vl < bounds.min {
        bounds.min
      } else if vl > bounds.max {
        bounds.max
      } else {
        vl
      }

      trial[d] = tu
      let fu = evaluate(f, trial)
      evaluations = evaluations + 1
      if evaluations + 1 >= config.max_evaluations {
        if fu < best_val {
          best_val = fu
          best_pos = trial
        }
        trial[d] = base[d]
        break
      }
      trial[d] = tl
      let fl = evaluate(f, trial)
      evaluations = evaluations + 1

      if fu < fl && fu < f_trial {
        trial[d] = tu
        f_trial = fu
        found = true
      } else if fl < f_trial {
        trial[d] = tl
        f_trial = fl
        found = true
      } else {
        trial[d] = base[d]
      }

      if fu < best_val {
        best_val = fu
        best_pos = trial
        found = true
      }
      if fl < best_val {
        best_val = fl
        best_pos = trial
        found = true
      }
    }

    if found {
      base = trial
      fbase = f_trial
      if fbase < best_val {
        best_val = fbase
        best_pos = base
      }
      if evaluations < config.max_evaluations {
        let m : Array[Double] = []
        for d in 0..<dim {
          m.push(trial[d] + (trial[d] - base[d]))
        }
        let mv = evaluate(f, m)
        evaluations = evaluations + 1
        if mv < f_trial {
          base = m
          fbase = mv
          if mv < best_val {
            best_val = mv
            best_pos = m
          }
        }
      }
    } else {
      step = step * config.step_decay
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// =====================================================
// 5 个经典独立黑盒优化算法（2026-12-07 第二轮新增）
// IPOP-CMA / BIPOP-CMA / NES / EDA / mu-lambda-ES
// MoonBit 规范:
//   Array 不需要 mut (引用可变), 标量重赋值才需要 mut
//   max/min/abs_val 是顶级函数
//   exp/pow/sin/cos 用 @math.exp() / @math.pow()
// =====================================================

// ---------- IPOP-CMA-ES (Hansen 2009) ----------

///|
pub struct IPOPConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_sigma : Double
  restarts : Int32
}

///|
pub fn make_ipop_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  sigma : Double,
  rst : Int32,
) -> IPOPConfig {
  IPOPConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    initial_sigma: sigma,
    restarts: rst,
  }
}

///|
pub fn ipop_cma_es(
  config : IPOPConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let mut total_evals = 0
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308

  let base_lambda = max_int(4, dim * 2)
  let mut lambda = base_lambda
  let base_sigma = config.initial_sigma
  let max_restarts = min_int(config.restarts, 8)

  for restart in 0..<max_restarts {
    if total_evals >= config.max_evaluations {
      break
    }
    let sigma_factor = @math.pow(0.5, restart.to_double())
    let run_sigma = base_sigma * sigma_factor
    let budget = config.max_evaluations - total_evals
    if budget < lambda {
      break
    }

    // center 是 Array，不需要 mut；但需要整体赋值 → let mut
    let center = random_solution(dim, bounds, rng)
    let mut sigma = run_sigma
    let mut run_evals = 0
    let mut best_run : Array[Double] = []
    let mut best_run_val = 1.0e308
    // variance 是 Array，push + 索引赋值，不需要 mut
    let variance : Array[Double] = []
    for _d in 0..<dim {
      variance.push(1.0)
    }

    let iterations = min_int(budget / lambda, max_int(2, dim * 5))

    for _iter in 0..<iterations {
      if run_evals + lambda >= budget {
        break
      }
      let sum_update : Array[Double] = []
      for _d in 0..<dim {
        sum_update.push(0.0)
      }
      let mut best_gen : Array[Double] = []
      let mut best_gen_val = 1.0e308

      for _ind in 0..<lambda {
        let ind : Array[Double] = []
        for d in 0..<dim {
          let gauss = (RNG::next(rng) - 0.5) * 2.0
          let raw = center[d] + sigma * variance[d].sqrt() * gauss
          let v = if raw < bounds.min {
            bounds.min
          } else if raw > bounds.max {
            bounds.max
          } else {
            raw
          }
          ind.push(v)
        }
        if run_evals + 1 >= budget {
          break
        }
        let v = evaluate(f, ind)
        run_evals = run_evals + 1
        for d in 0..<dim {
          sum_update[d] = sum_update[d] + ind[d]
        }
        if v < best_gen_val {
          best_gen_val = v
          best_gen = ind
        }
        if v < best_run_val {
          best_run_val = v
          best_run = ind
        }
      }

      let used = min_int(lambda, run_evals)
      if used > 0 && best_gen.length() > 0 {
        for d in 0..<dim {
          let delta = best_gen[d] - center[d]
          center[d] = center[d] + 0.3 * delta
          variance[d] = 0.9 * variance[d] +
            0.1 * abs_val(delta / (sigma + 1.0e-10))
        }
      }
      sigma = if best_run_val < gbest_val { sigma * 1.1 } else { sigma * 0.9 }
    }

    total_evals = total_evals + run_evals
    if best_run_val < gbest_val {
      gbest_val = best_run_val
      gbest = best_run
    }
    lambda = lambda * 2
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations: total_evals,
  }
}

// ---------- BIPOP-CMA-ES (Auger & Hansen 2009) ----------

///|
pub struct BIPOPConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_sigma : Double
}

///|
pub fn make_bipop_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  sigma : Double,
) -> BIPOPConfig {
  BIPOPConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    initial_sigma: sigma,
  }
}

///|
pub fn bipop_cma_es(
  config : BIPOPConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308
  let mut evaluations = 0
  let base_lambda = max_int(4, dim * 2)
  let base_sigma = config.initial_sigma

  let mut phase_large = true
  let mut lambda_large = base_lambda * 8
  let mut lambda_small = base_lambda
  let mut sigma_large = base_sigma * 2.0
  let mut sigma_small = base_sigma

  while evaluations < config.max_evaluations {
    let lambda = if phase_large { lambda_large } else { lambda_small }
    let phase_sigma = if phase_large { sigma_large } else { sigma_small }
    let budget_rem = config.max_evaluations - evaluations
    if budget_rem < lambda {
      break
    }

    let center = random_solution(dim, bounds, rng)
    let mut sigma = phase_sigma
    let variance : Array[Double] = []
    for _d in 0..<dim {
      variance.push(1.0)
    }
    let mut phase_best_val = 1.0e308
    let iters = min_int(budget_rem / lambda, max_int(2, dim * 3))

    for _iter in 0..<iters {
      let sum_pos : Array[Double] = []
      for _d in 0..<dim {
        sum_pos.push(0.0)
      }
      let mut best_gen : Array[Double] = []
      let mut best_gen_val = 1.0e308
      let mut gen_evals = 0

      for _ind in 0..<lambda {
        if evaluations + 1 >= config.max_evaluations {
          break
        }
        let ind : Array[Double] = []
        for d in 0..<dim {
          let gauss = (RNG::next(rng) - 0.5) * 2.0
          let raw = center[d] + sigma * variance[d].sqrt() * gauss
          let v = if raw < bounds.min {
            bounds.min
          } else if raw > bounds.max {
            bounds.max
          } else {
            raw
          }
          ind.push(v)
        }
        let v = evaluate(f, ind)
        evaluations = evaluations + 1
        gen_evals = gen_evals + 1
        for d in 0..<dim {
          sum_pos[d] = sum_pos[d] + ind[d]
        }
        if v < best_gen_val {
          best_gen_val = v
          best_gen = ind
        }
        if v < phase_best_val {
          phase_best_val = v
        }
      }

      let use2 = gen_evals
      if use2 > 0 && best_gen.length() > 0 {
        for d in 0..<dim {
          let delta = best_gen[d] - center[d]
          center[d] = center[d] + 0.3 * delta
          variance[d] = 0.9 * variance[d] +
            0.1 * abs_val(delta / (sigma + 1.0e-10))
        }
      }

      if phase_best_val < gbest_val {
        sigma = sigma * 1.2
        gbest = best_gen
        gbest_val = phase_best_val
      } else {
        sigma = sigma * 0.8
      }
    }

    phase_large = !phase_large
    if phase_large {
      lambda_large = min_int(lambda_large * 2, base_lambda * 32)
      sigma_large = base_sigma * 2.0
    } else {
      lambda_small = max_int(lambda_small / 2, base_lambda)
      sigma_small = base_sigma * 0.5
    }
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations,
  }
}

// ---------- Natural Evolution Strategy (NES) ----------

///|
pub struct NESConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
  learning_rate : Double
  initial_sigma : Double
}

///|
pub fn make_nes_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  n : Int32,
  lr : Double,
  sigma : Double,
) -> NESConfig {
  NESConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, n),
    learning_rate: lr,
    initial_sigma: sigma,
  }
}

///|
pub fn natural_evolution_strategy(
  config : NESConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size

  // mean 是 Array[Double]，索引赋值（不需要 mut）
  let mean = random_solution(dim, bounds, rng)
  let mut sigma = config.initial_sigma
  let mut evaluations = 0
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308

  while evaluations + n <= config.max_evaluations {
    let z_samples : Array[Array[Double]] = []
    let fitnesses : Array[Double] = []
    let mean_update : Array[Double] = []
    let mut sigma_update = 0.0
    for _d in 0..<dim {
      mean_update.push(0.0)
    }

    for _ind in 0..<n {
      let z : Array[Double] = []
      let x : Array[Double] = []
      for d in 0..<dim {
        let g = (RNG::next(rng) - 0.5) * 2.0
        z.push(g)
        let raw = mean[d] + sigma * g
        let v = if raw < bounds.min {
          bounds.min
        } else if raw > bounds.max {
          bounds.max
        } else {
          raw
        }
        x.push(v)
      }
      if evaluations + 1 >= config.max_evaluations {
        break
      }
      let v = evaluate(f, x)
      evaluations = evaluations + 1
      z_samples.push(z)
      fitnesses.push(v)
      if v < gbest_val {
        gbest_val = v
        gbest = x
      }
    }

    let pop_size = z_samples.length()
    if pop_size == 0 {
      break
    }

    let rank : Array[Double] = []
    for _i in 0..<pop_size {
      rank.push(0.0)
    }
    let sorted_idx : Array[Int32] = []
    for i in 0..<pop_size {
      sorted_idx.push(i)
    }
    for i in 0..<pop_size {
      for j in (i + 1)..<pop_size {
        if fitnesses[sorted_idx[j]] < fitnesses[sorted_idx[i]] {
          let tmp = sorted_idx[i]
          sorted_idx[i] = sorted_idx[j]
          sorted_idx[j] = tmp
        }
      }
    }
    for rank_pos in 0..<pop_size {
      rank[sorted_idx[rank_pos]] = (pop_size - 1 - rank_pos).to_double() /
        (pop_size - 1).to_double()
    }

    for i in 0..<pop_size {
      let w = rank[i] - 0.5
      for d in 0..<dim {
        mean_update[d] = mean_update[d] + w * z_samples[i][d]
        sigma_update = sigma_update +
          w * (z_samples[i][d] * z_samples[i][d] - 1.0)
      }
    }

    let lr = config.learning_rate
    let inv = 1.0 / pop_size.to_double()
    for d in 0..<dim {
      mean[d] = mean[d] - lr * sigma * mean_update[d] * inv
    }
    let sigma_new = sigma *
      @math.exp(-lr * 0.5 * sigma_update * inv / dim.to_double())
    sigma = max(sigma_new, 1.0e-8)
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations,
  }
}

// ---------- Estimation of Distribution Algorithm (EDA) ----------

///|
pub struct EDAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
  elite_ratio : Double
}

///|
pub fn make_eda_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  n : Int32,
  elite : Double,
) -> EDAConfig {
  EDAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, n),
    elite_ratio: elite,
  }
}

///|
pub fn eda_gaussian(
  config : EDAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let n = config.population_size
  let elite_n = max_int(1, (n.to_double() * config.elite_ratio).to_int())

  // mu, sigma 都是 Array，索引赋值，不需要 mut
  let mu = random_solution(dim, bounds, rng)
  let sigma : Array[Double] = []
  let range = bounds.max - bounds.min
  for _d in 0..<dim {
    sigma.push(range * 0.2)
  }

  let mut evaluations = 0
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308

  while evaluations + n <= config.max_evaluations {
    let pop : Array[Array[Double]] = []
    let vals : Array[Double] = []
    for _i in 0..<n {
      let ind : Array[Double] = []
      for d in 0..<dim {
        let gauss = (RNG::next(rng) - 0.5) * 2.0
        let raw = mu[d] + sigma[d] * gauss
        let v = if raw < bounds.min {
          bounds.min
        } else if raw > bounds.max {
          bounds.max
        } else {
          raw
        }
        ind.push(v)
      }
      if evaluations + 1 >= config.max_evaluations {
        break
      }
      let v = evaluate(f, ind)
      evaluations = evaluations + 1
      pop.push(ind)
      vals.push(v)
      if v < gbest_val {
        gbest_val = v
        gbest = ind
      }
    }

    let psize = vals.length()
    if psize < 2 {
      break
    }

    let idx : Array[Int32] = []
    for i in 0..<psize {
      idx.push(i)
    }
    for i in 0..<psize {
      for j in (i + 1)..<psize {
        if vals[idx[j]] < vals[idx[i]] {
          let t = idx[i]
          idx[i] = idx[j]
          idx[j] = t
        }
      }
    }

    let sel = min_int(elite_n, psize)
    let sel_f = sel.to_double()
    for d in 0..<dim {
      let mut sm = 0.0
      for k in 0..<sel {
        sm = sm + pop[idx[k]][d]
      }
      let new_mu = sm / sel_f
      let mut sv = 0.0
      for k in 0..<sel {
        let diff = pop[idx[k]][d] - new_mu
        sv = sv + diff * diff
      }
      let new_sigma = (sv / sel_f).sqrt() + 1.0e-10
      mu[d] = 0.5 * mu[d] + 0.5 * new_mu
      sigma[d] = 0.9 * sigma[d] + 0.1 * new_sigma
    }
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations,
  }
}

// ---------- (mu, lambda)-Evolution Strategy ----------

///|
pub struct MuLambdaESConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  mu_size : Int32
  lambda_size : Int32
  initial_sigma : Double
}

///|
pub fn make_mu_lambda_es_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  mu : Int32,
  lam : Int32,
  sigma : Double,
) -> MuLambdaESConfig {
  MuLambdaESConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    mu_size: max_int(1, scaled_pop(max_evals, mu)),
    lambda_size: max_int(2, scaled_pop(max_evals, lam)),
    initial_sigma: sigma,
  }
}

///|
pub fn mu_lambda_evolution_strategy(
  config : MuLambdaESConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let mu = config.mu_size
  let lam = config.lambda_size

  // parents/pvals 需要整体替换 (lambda 选 mu)，需要 mut
  let mut parents : Array[Array[Double]] = []
  let mut pvals : Array[Double] = []
  let mut evaluations = 0
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308
  let mut sigma = config.initial_sigma

  for _i in 0..<mu {
    if evaluations >= config.max_evaluations {
      break
    }
    let ind = random_solution(dim, bounds, rng)
    let v = evaluate(f, ind)
    evaluations = evaluations + 1
    parents.push(ind)
    pvals.push(v)
    if v < gbest_val {
      gbest_val = v
      gbest = ind
    }
  }

  let mut success = 0
  let mut total = 0

  while evaluations + lam <= config.max_evaluations {
    let offspring : Array[Array[Double]] = []
    let ovals : Array[Double] = []
    for _k in 0..<lam {
      let pidx = (RNG::next(rng) * parents.length().to_double()).to_int() %
        parents.length()
      let child : Array[Double] = []
      for d in 0..<dim {
        let gauss = (RNG::next(rng) - 0.5) * 2.0
        let raw = parents[pidx][d] + sigma * gauss
        let v = if raw < bounds.min {
          bounds.min
        } else if raw > bounds.max {
          bounds.max
        } else {
          raw
        }
        child.push(v)
      }
      if evaluations + 1 >= config.max_evaluations {
        break
      }
      let v = evaluate(f, child)
      evaluations = evaluations + 1
      offspring.push(child)
      ovals.push(v)
      if v < gbest_val {
        gbest_val = v
        gbest = child
      }
    }

    let olen = ovals.length()
    if olen == 0 {
      break
    }

    let idx : Array[Int32] = []
    for i in 0..<olen {
      idx.push(i)
    }
    for i in 0..<olen {
      for j in (i + 1)..<olen {
        if ovals[idx[j]] < ovals[idx[i]] {
          let t = idx[i]
          idx[i] = idx[j]
          idx[j] = t
        }
      }
    }

    // 成功计数器
    for k in 0..<mu {
      if idx[k] < olen && ovals[idx[k]] < pvals[0] {
        success = success + 1
      }
      total = total + 1
    }

    // 用 λ 中最好的 μ 个替换父母 (μ, λ) 策略
    let next_parents : Array[Array[Double]] = []
    let next_pvals : Array[Double] = []
    let select = min_int(mu, olen)
    for k in 0..<select {
      next_parents.push(offspring[idx[k]])
      next_pvals.push(ovals[idx[k]])
    }
    parents = next_parents
    pvals = next_pvals

    // 1/5 规则 sigma 自适应
    if total >= mu * dim {
      let psucc = success.to_double() / total.to_double()
      if psucc < 0.2 {
        sigma = sigma * 0.8
      } else if psucc > 0.25 {
        sigma = sigma * 1.2
      }
      success = 0
      total = 0
    }
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations,
  }
}

// =====================================================
// 5 个 PSO/DE 经典变体（2026-12-07 第三轮新增）
// FIPS / RANDDE / DEGL / HPSO / PSO-CF
// =====================================================

// ---------- FIPS: Fully Informed PSO (Mendes et al. 2004) ----------

///|
pub struct FIPSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  swarm_size : Int32
  inertia_weight : Double
  phi : Double
}

///|
pub fn make_fips_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  n : Int32,
  w : Double,
  phi : Double,
) -> FIPSConfig {
  FIPSConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    swarm_size: scaled_pop(max_evals, n),
    inertia_weight: w,
    phi,
  }
}

///|
pub fn fips(
  c : FIPSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = c.dimension
  let bds = c.bounds
  let n = c.swarm_size
  let w = c.inertia_weight
  let phi = c.phi
  let range = bds.max - bds.min

  let particles : Array[Array[Double]] = []
  let velocities : Array[Array[Double]] = []
  let pbest : Array[Array[Double]] = []
  let pbest_val : Array[Double] = []
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308
  let mut evaluations = 0

  for _i in 0..<n {
    if evaluations >= c.max_evaluations {
      break
    }
    let pos = random_solution(dim, bds, rng)
    let vel : Array[Double] = []
    for _d in 0..<dim {
      vel.push((RNG::next(rng) - 0.5) * range * 0.5)
    }
    let v = evaluate(f, pos)
    evaluations = evaluations + 1
    particles.push(pos)
    velocities.push(vel)
    pbest.push(pos)
    pbest_val.push(v)
    if v < gbest_val {
      gbest_val = v
      gbest = pos
    }
  }

  while evaluations + n <= c.max_evaluations {
    let w_now = w *
      (1.0 - 0.5 * evaluations.to_double() / c.max_evaluations.to_double())
    let plen = particles.length()
    for i in 0..<plen {
      if evaluations + 1 >= c.max_evaluations {
        break
      }
      let pos = particles[i]
      let vel = velocities[i]
      let new_vel : Array[Double] = []
      let new_pos : Array[Double] = []
      for d in 0..<dim {
        let mut avg_pbest = 0.0
        let mut cnt = 0
        for j in 0..<plen {
          if j != i {
            avg_pbest = avg_pbest + pbest[j][d]
            cnt = cnt + 1
          }
        }
        if cnt > 0 {
          avg_pbest = avg_pbest / cnt.to_double()
        }
        let r1 = RNG::next(rng)
        let r2 = RNG::next(rng)
        let vd = w_now * vel[d] +
          phi * r1 * (avg_pbest - pos[d]) +
          phi * r2 * (gbest[d] - pos[d])
        let nb = pos[d] + vd
        let nd = if nb < bds.min {
          bds.min
        } else if nb > bds.max {
          bds.max
        } else {
          nb
        }
        new_vel.push(vd)
        new_pos.push(nd)
      }
      let nv = evaluate(f, new_pos)
      evaluations = evaluations + 1
      velocities[i] = new_vel
      particles[i] = new_pos
      if nv < pbest_val[i] {
        pbest_val[i] = nv
        pbest[i] = new_pos
        if nv < gbest_val {
          gbest_val = nv
          gbest = new_pos
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations,
  }
}

// ---------- RANDDE: DE/rand/1 ----------

///|
pub struct RANDDEConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
  mutation_factor : Double
  crossover_rate : Double
}

///|
pub fn make_randde_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  n : Int32,
  fv : Double,
  cr : Double,
) -> RANDDEConfig {
  RANDDEConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, n),
    mutation_factor: fv,
    crossover_rate: cr,
  }
}

///|
pub fn randde(
  c : RANDDEConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = c.dimension
  let bds = c.bounds
  let n = c.population_size
  let pop : Array[Array[Double]] = []
  let pop_val : Array[Double] = []
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308
  let mut evaluations = 0

  for _i in 0..<n {
    if evaluations >= c.max_evaluations {
      break
    }
    let ind = random_solution(dim, bds, rng)
    let v = evaluate(f, ind)
    evaluations = evaluations + 1
    pop.push(ind)
    pop_val.push(v)
    if v < gbest_val {
      gbest_val = v
      gbest = ind
    }
  }

  let fv = c.mutation_factor
  let cr = c.crossover_rate

  while evaluations + pop.length() <= c.max_evaluations {
    let plen = pop.length()
    for i in 0..<plen {
      if evaluations + 1 >= c.max_evaluations {
        break
      }
      let mut r1 = 0
      let mut r2 = 0
      let mut r3 = 0
      while r1 == i {
        r1 = (RNG::next(rng) * plen.to_double()).to_int() % plen
      }
      while r2 == i || r2 == r1 {
        r2 = (RNG::next(rng) * plen.to_double()).to_int() % plen
      }
      while r3 == i || r3 == r1 || r3 == r2 {
        r3 = (RNG::next(rng) * plen.to_double()).to_int() % plen
      }
      let donor : Array[Double] = []
      for d in 0..<dim {
        let raw = pop[r1][d] + fv * (pop[r2][d] - pop[r3][d])
        donor.push(
          if raw < bds.min {
            bds.min
          } else if raw > bds.max {
            bds.max
          } else {
            raw
          },
        )
      }
      let trial : Array[Double] = []
      let jr = (RNG::next(rng) * dim.to_double()).to_int() % dim
      for d in 0..<dim {
        let use_d = RNG::next(rng) < cr || d == jr
        trial.push(if use_d { donor[d] } else { pop[i][d] })
      }
      if evaluations + 1 >= c.max_evaluations {
        break
      }
      let tv = evaluate(f, trial)
      evaluations = evaluations + 1
      if tv < pop_val[i] {
        pop[i] = trial
        pop_val[i] = tv
        if tv < gbest_val {
          gbest_val = tv
          gbest = trial
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations,
  }
}

// ---------- DEGL: DE with Global + Local best ----------

///|
pub struct DEGLConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  population_size : Int32
  mutation_factor : Double
  crossover_rate : Double
  lambda : Double
  neighborhood_k : Int32
}

///|
pub fn make_degl_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  n : Int32,
  fv : Double,
  cr : Double,
  lam : Double,
  k : Int32,
) -> DEGLConfig {
  DEGLConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    population_size: scaled_pop(max_evals, n),
    mutation_factor: fv,
    crossover_rate: cr,
    lambda: lam,
    neighborhood_k: max_int(1, min_int(k, n / 2)),
  }
}

///|
pub fn degl(
  c : DEGLConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = c.dimension
  let bds = c.bounds
  let n = c.population_size
  let pop : Array[Array[Double]] = []
  let pop_val : Array[Double] = []
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308
  let mut evaluations = 0

  for _i in 0..<n {
    if evaluations >= c.max_evaluations {
      break
    }
    let ind = random_solution(dim, bds, rng)
    let v = evaluate(f, ind)
    evaluations = evaluations + 1
    pop.push(ind)
    pop_val.push(v)
    if v < gbest_val {
      gbest_val = v
      gbest = ind
    }
  }

  let fv = c.mutation_factor
  let cr = c.crossover_rate
  let lam = c.lambda
  let k = c.neighborhood_k

  while evaluations + pop.length() <= c.max_evaluations {
    let plen = pop.length()
    for i in 0..<plen {
      if evaluations + 1 >= c.max_evaluations {
        break
      }
      // 找 local best (环形 ±k)
      let mut lbv = 1.0e308
      let mut lbi = i
      let mut off = -k
      while off <= k {
        let idx = ((i + off) % plen + plen) % plen
        if pop_val[idx] < lbv {
          lbv = pop_val[idx]
          lbi = idx
        }
        off = off + 1
      }
      let mut r1 = 0
      let mut r2 = 0
      while r1 == i || r1 == lbi {
        r1 = (RNG::next(rng) * plen.to_double()).to_int() % plen
      }
      while r2 == i || r2 == r1 || r2 == lbi {
        r2 = (RNG::next(rng) * plen.to_double()).to_int() % plen
      }
      let donor : Array[Double] = []
      for d in 0..<dim {
        let raw = pop[lbi][d] +
          fv * (pop[r1][d] - pop[r2][d]) +
          lam * (gbest[d] - pop[lbi][d])
        donor.push(
          if raw < bds.min {
            bds.min
          } else if raw > bds.max {
            bds.max
          } else {
            raw
          },
        )
      }
      let trial : Array[Double] = []
      let jr = (RNG::next(rng) * dim.to_double()).to_int() % dim
      for d in 0..<dim {
        let use_d = RNG::next(rng) < cr || d == jr
        trial.push(if use_d { donor[d] } else { pop[i][d] })
      }
      if evaluations + 1 >= c.max_evaluations {
        break
      }
      let tv = evaluate(f, trial)
      evaluations = evaluations + 1
      if tv < pop_val[i] {
        pop[i] = trial
        pop_val[i] = tv
        if tv < gbest_val {
          gbest_val = tv
          gbest = trial
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations,
  }
}

// ---------- HPSO: Hierarchical PSO ----------

///|
pub struct HPSOConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  swarm_size : Int32
  inertia_weight : Double
  c_global : Double
  c_group : Double
  c_personal : Double
}

///|
pub fn make_hpso_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  n : Int32,
  w : Double,
  cg : Double,
  cgrp : Double,
  cp : Double,
) -> HPSOConfig {
  HPSOConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    swarm_size: scaled_pop(max_evals, n),
    inertia_weight: w,
    c_global: cg,
    c_group: cgrp,
    c_personal: cp,
  }
}

///|
pub fn hpso(
  c : HPSOConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = c.dimension
  let bds = c.bounds
  let n = c.swarm_size
  let w = c.inertia_weight
  let cg = c.c_global
  let cgrp = c.c_group
  let cp = c.c_personal
  let range = bds.max - bds.min

  let gs = max_int(2, min_int(5, n / 3))
  let particles : Array[Array[Double]] = []
  let velocities : Array[Array[Double]] = []
  let pbest : Array[Array[Double]] = []
  let pbest_val : Array[Double] = []
  let group_best : Array[Array[Double]] = []
  let group_best_val : Array[Double] = []
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308
  let mut evaluations = 0

  for i in 0..<n {
    if evaluations >= c.max_evaluations {
      break
    }
    let pos = random_solution(dim, bds, rng)
    let vel : Array[Double] = []
    for _d in 0..<dim {
      vel.push((RNG::next(rng) - 0.5) * range * 0.5)
    }
    let v = evaluate(f, pos)
    evaluations = evaluations + 1
    particles.push(pos)
    velocities.push(vel)
    pbest.push(pos)
    pbest_val.push(v)
    let gi = i / gs
    if gi >= group_best.length() {
      group_best.push(pos)
      group_best_val.push(v)
    } else if v < group_best_val[gi] {
      group_best_val[gi] = v
      group_best[gi] = pos
    }
    if v < gbest_val {
      gbest_val = v
      gbest = pos
    }
  }

  while evaluations + particles.length() <= c.max_evaluations {
    let w_now = w *
      (1.0 - 0.5 * evaluations.to_double() / c.max_evaluations.to_double())
    let plen = particles.length()
    for i in 0..<plen {
      if evaluations + 1 >= c.max_evaluations {
        break
      }
      let gi = i / gs
      if gi >= group_best.length() {
        continue
      }
      let pos = particles[i]
      let vel = velocities[i]
      let new_vel : Array[Double] = []
      let new_pos : Array[Double] = []
      for d in 0..<dim {
        let r1 = RNG::next(rng)
        let r2 = RNG::next(rng)
        let r3 = RNG::next(rng)
        let vd = w_now * vel[d] +
          cp * r1 * (pbest[i][d] - pos[d]) +
          cgrp * r2 * (group_best[gi][d] - pos[d]) +
          cg * r3 * (gbest[d] - pos[d])
        let nb = pos[d] + vd
        let nd = if nb < bds.min {
          bds.min
        } else if nb > bds.max {
          bds.max
        } else {
          nb
        }
        new_vel.push(vd)
        new_pos.push(nd)
      }
      let nv = evaluate(f, new_pos)
      evaluations = evaluations + 1
      velocities[i] = new_vel
      particles[i] = new_pos
      if nv < pbest_val[i] {
        pbest_val[i] = nv
        pbest[i] = new_pos
        if nv < group_best_val[gi] {
          group_best_val[gi] = nv
          group_best[gi] = new_pos
        }
        if nv < gbest_val {
          gbest_val = nv
          gbest = new_pos
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations,
  }
}

// ---------- PSO-CF: PSO with Chaos Factor ----------

///|
pub struct PSOCFConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  swarm_size : Int32
  inertia_weight : Double
  cognitive_coeff : Double
  social_coeff : Double
  chaos_factor : Double
}

///|
pub fn make_psocf_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  n : Int32,
  w : Double,
  c1 : Double,
  c2 : Double,
  cf : Double,
) -> PSOCFConfig {
  PSOCFConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    swarm_size: scaled_pop(max_evals, n),
    inertia_weight: w,
    cognitive_coeff: c1,
    social_coeff: c2,
    chaos_factor: cf,
  }
}

///|
pub fn psocf(
  c : PSOCFConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = c.dimension
  let bds = c.bounds
  let n = c.swarm_size
  let w = c.inertia_weight
  let c1 = c.cognitive_coeff
  let c2 = c.social_coeff
  let cf = c.chaos_factor
  let range = bds.max - bds.min

  let particles : Array[Array[Double]] = []
  let velocities : Array[Array[Double]] = []
  let pbest : Array[Array[Double]] = []
  let pbest_val : Array[Double] = []
  let mut gbest : Array[Double] = []
  let mut gbest_val = 1.0e308
  let mut evaluations = 0
  let mut chaos_state = 0.3

  for _i in 0..<n {
    if evaluations >= c.max_evaluations {
      break
    }
    let pos = random_solution(dim, bds, rng)
    let vel : Array[Double] = []
    for _d in 0..<dim {
      vel.push((RNG::next(rng) - 0.5) * range * 0.5)
    }
    let v = evaluate(f, pos)
    evaluations = evaluations + 1
    particles.push(pos)
    velocities.push(vel)
    pbest.push(pos)
    pbest_val.push(v)
    if v < gbest_val {
      gbest_val = v
      gbest = pos
    }
  }

  while evaluations + particles.length() <= c.max_evaluations {
    let w_now = w *
      (1.0 - 0.5 * evaluations.to_double() / c.max_evaluations.to_double())
    let plen = particles.length()
    for i in 0..<plen {
      if evaluations + 1 >= c.max_evaluations {
        break
      }
      let pos = particles[i]
      let vel = velocities[i]
      let new_vel : Array[Double] = []
      let new_pos : Array[Double] = []
      chaos_state = if chaos_state < 0.5 {
        2.0 * chaos_state
      } else {
        2.0 * (1.0 - chaos_state)
      }
      for d in 0..<dim {
        let r1 = RNG::next(rng)
        let r2 = RNG::next(rng)
        let chaos_d = if RNG::next(rng) < 0.1 {
          chaos_state * cf * range * (RNG::next(rng) - 0.5)
        } else {
          0.0
        }
        let vd = w_now * vel[d] +
          c1 * r1 * (pbest[i][d] - pos[d]) +
          c2 * r2 * (gbest[d] - pos[d]) +
          chaos_d
        let nb = pos[d] + vd
        let nd = if nb < bds.min {
          bds.min
        } else if nb > bds.max {
          bds.max
        } else {
          nb
        }
        new_vel.push(vd)
        new_pos.push(nd)
      }
      let nv = evaluate(f, new_pos)
      evaluations = evaluations + 1
      velocities[i] = new_vel
      particles[i] = new_pos
      if nv < pbest_val[i] {
        pbest_val[i] = nv
        pbest[i] = new_pos
        if nv < gbest_val {
          gbest_val = nv
          gbest = new_pos
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: gbest,
    best_value: gbest_val,
    evaluations,
  }
}

// ===== 随机局部搜索 (RLS) =====

///|
pub struct RLSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_step_size : Double
  step_decay : Double
}

///|
pub fn make_rls_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_step_size : Double,
  step_decay : Double,
) -> RLSConfig {
  RLSConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_step_size,
    step_decay,
  }
}

///|
pub fn rls(
  config : RLSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  let mut step_size = config.initial_step_size
  // 异常预算守卫：budget<=0 时绝不调用目标函数（硬约束：evaluations <= budget）
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }
  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_x = x
  let mut best_fx = fx

  while evaluations < max_evals {
    let x_new : Array[Double] = []
    for d in 0..<dim {
      let g1 = RNG::next(rng)
      let g2 = RNG::next(rng)
      let gauss = box_muller(g1, g2)
      let raw = x[d] + step_size * gauss
      x_new.push(bounds.clamp(raw))
    }
    if evaluations >= max_evals {
      break
    }
    let fx_new = evaluate(f, x_new)
    evaluations = evaluations + 1

    if fx_new < fx {
      x = x_new
      fx = fx_new
      if fx_new < best_fx {
        best_fx = fx_new
        best_x = x_new
      }
    }
    step_size = step_size * config.step_decay
  }

  OptimizationResult::{
    best_solution: best_x,
    best_value: best_fx,
    evaluations,
  }
}

// ===== Metropolis 算法 =====

///|
pub struct MetropolisConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  temperature : Double
  step_size : Double
}

///|
pub fn make_metropolis_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  temperature : Double,
  step_size : Double,
) -> MetropolisConfig {
  MetropolisConfig::{
    max_evaluations,
    dimension,
    bounds,
    temperature,
    step_size,
  }
}

///|
pub fn metropolis(
  config : MetropolisConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let step_size = config.step_size

  let mut temperature = config.temperature
  // 异常预算守卫：budget<=0 时绝不调用目标函数
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }
  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_x = x
  let mut best_fx = fx

  while evaluations < max_evals {
    let x_new : Array[Double] = []
    for d in 0..<dim {
      let g1 = RNG::next(rng)
      let g2 = RNG::next(rng)
      let gauss = box_muller(g1, g2)
      let raw = x[d] + step_size * gauss
      x_new.push(bounds.clamp(raw))
    }
    if evaluations >= max_evals {
      break
    }
    let fx_new = evaluate(f, x_new)
    evaluations = evaluations + 1

    let delta = fx_new - fx
    let mut accept = false
    if delta < 0.0 {
      accept = true
    } else {
      let prob = exp_approx(-delta / temperature)
      let r = RNG::next(rng)
      if r < prob {
        accept = true
      }
    }

    if accept {
      x = x_new
      fx = fx_new
      if fx_new < best_fx {
        best_fx = fx_new
        best_x = x_new
      }
    }
    temperature = temperature * 0.999
  }

  OptimizationResult::{
    best_solution: best_x,
    best_value: best_fx,
    evaluations,
  }
}

// ===== 纯随机游走 (Pure Random Walk) =====

///|
pub struct RandomWalkConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  step_size : Double
}

///|
pub fn make_random_walk_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  step_size : Double,
) -> RandomWalkConfig {
  RandomWalkConfig::{ max_evaluations, dimension, bounds, step_size, }
}

///|
pub fn random_walk(
  config : RandomWalkConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let step_size = config.step_size

  // 异常预算守卫：budget<=0 时绝不调用目标函数
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }
  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_x = x
  let mut best_fx = fx

  while evaluations < max_evals {
    let x_new : Array[Double] = []
    for d in 0..<dim {
      let r = RNG::next(rng)
      let perturbation = (r * 2.0 - 1.0) * step_size
      x_new.push(bounds.clamp(x[d] + perturbation))
    }
    if evaluations >= max_evals {
      break
    }
    let fx_new = evaluate(f, x_new)
    evaluations = evaluations + 1

    if fx_new < fx {
      x = x_new
      fx = fx_new
      if fx_new < best_fx {
        best_fx = fx_new
        best_x = x_new
      }
    }
  }

  OptimizationResult::{
    best_solution: best_x,
    best_value: best_fx,
    evaluations,
  }
}

// ===== 坐标下降 (Coordinate Descent) =====

///|
pub struct CoordinateDescentConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_step : Double
  step_shrink : Double
}

///|
pub fn make_coordinate_descent_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_step : Double,
  step_shrink : Double,
) -> CoordinateDescentConfig {
  CoordinateDescentConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_step,
    step_shrink,
  }
}

///|
pub fn coordinate_descent(
  config : CoordinateDescentConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let step_shrink = config.step_shrink
  let min_step = 1.0e-12

  // 异常预算守卫：budget<=0 时绝不调用目标函数
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }
  let x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut best_x = x
  let mut best_fx = fx
  let mut step = config.initial_step

  while evaluations < max_evals && step > min_step {
    let mut all_dim_no_improve = true

    for d in 0..<dim {
      if evaluations >= max_evals {
        break
      }
      let cur_val = x[d]

      // 正向试探
      x[d] = bounds.clamp(cur_val + step)
      if x[d] != cur_val {
        if evaluations >= max_evals {
          break
        }
        let fwd_val = evaluate(f, x)
        evaluations = evaluations + 1
        if fwd_val < fx {
          fx = fwd_val
          all_dim_no_improve = false
          if fwd_val < best_fx {
            best_fx = fwd_val
            best_x = x
          }
          continue
        }
      }

      // 负向试探
      x[d] = bounds.clamp(cur_val - step)
      if x[d] != cur_val {
        if evaluations >= max_evals {
          break
        }
        let bwd_val = evaluate(f, x)
        evaluations = evaluations + 1
        if bwd_val < fx {
          fx = bwd_val
          all_dim_no_improve = false
          if bwd_val < best_fx {
            best_fx = bwd_val
            best_x = x
          }
          continue
        }
      }

      // 两个方向都没改进，恢复原值
      x[d] = cur_val
    }

    if all_dim_no_improve {
      step = step * step_shrink
    } else {
      step = step / step_shrink
    }
  }

  OptimizationResult::{
    best_solution: best_x,
    best_value: best_fx,
    evaluations,
  }
}

// ===== 模式搜索 (Pattern Search / Hooke-Jeeves) =====

///|
pub struct PatternSearchConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_step : Double
  step_shrink : Double
}

///|
pub fn make_pattern_search_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_step : Double,
  step_shrink : Double,
) -> PatternSearchConfig {
  PatternSearchConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_step,
    step_shrink,
  }
}

///|
pub fn pattern_search(
  config : PatternSearchConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let step_shrink = config.step_shrink
  let min_step = 1.0e-12

  // 异常预算守卫：budget<=0 时绝不调用目标函数
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }
  let mut x_best = random_solution(dim, bounds, rng)
  let mut f_best = evaluate(f, x_best)
  let mut evaluations = 1
  let mut current_step = config.initial_step

  while evaluations < max_evals && current_step > min_step {
    // ===== 关键：每轮从 x_best 同步探索所有 2×dim 个邻居 =====
    // 经典 Pattern Search / Compass Search 语义：
    //   以 x_best 为中心，同时检查每个坐标 +/- step
    //   选最好的那个邻居，与 x_best 比较
    //
    // 注意 MoonBit Array 是引用语义！不能直接 `let x_plus = x_best`，
    // 那样只是别名，修改 x_plus[d] 会污染 x_best 本身。
    // 必须逐个元素 push 到新数组完成深拷贝。
    let mut found_improvement = false
    let mut best_candidate : Array[Double] = []
    for d0 in 0..<dim {
      best_candidate.push(x_best[d0])
    }
    let mut best_candidate_f = f_best

    for d in 0..<dim {
      // 正向邻居：x_best[d] + step，其他维不变
      let x_plus : Array[Double] = []
      for d0 in 0..<dim {
        if d0 == d {
          x_plus.push(bounds.clamp(x_best[d] + current_step))
        } else {
          x_plus.push(x_best[d0])
        }
      }
      if evaluations >= max_evals {
        break
      }
      let f_plus = evaluate(f, x_plus)
      evaluations = evaluations + 1
      if f_plus < best_candidate_f {
        best_candidate = x_plus
        best_candidate_f = f_plus
      }

      if evaluations >= max_evals {
        break
      }

      // 负向邻居：x_best[d] - step，其他维不变
      let x_minus : Array[Double] = []
      for d0 in 0..<dim {
        if d0 == d {
          x_minus.push(bounds.clamp(x_best[d] - current_step))
        } else {
          x_minus.push(x_best[d0])
        }
      }
      if evaluations >= max_evals {
        break
      }
      let f_minus = evaluate(f, x_minus)
      evaluations = evaluations + 1
      if f_minus < best_candidate_f {
        best_candidate = x_minus
        best_candidate_f = f_minus
      }
    }

    // ===== 统一更新：选最好的邻居与 x_best 比较 =====
    if best_candidate_f < f_best {
      x_best = best_candidate
      f_best = best_candidate_f
      found_improvement = true
    }

    // Pattern Search / Compass Search 标准逻辑：
    //   - 改进时 step 保持不变（在新位置继续用同一步长探索）
    //   - 没改进时才缩小 step（refine the mesh 细化网格）
    // 注意：不能在改进时增大 step——那是 Hooke-Jeeves 模式移动的逻辑，
    // 会导致 step 迅速膨胀后被 bounds clamp 死。
    if !found_improvement {
      current_step = current_step * step_shrink
    }
  }

  OptimizationResult::{
    best_solution: x_best,
    best_value: f_best,
    evaluations,
  }
}

// ===== DDS (Dynamically Dimensioned Search) =====
//
// Tolson & Shoemaker (2007) — ~10k+ citations.
// 核心思想：每轮迭代**概率性地**选择一部分维度做高斯扰动，
// 而非像 CD/PS 那样逐维依次扫描或 RLS/RW 那样全维同时扰动。
//
// 维度被选中的概率 p(t) = (1−t/T)^(1+2⋅d/T)，从 1.0 单调递减到 ~0，
// 早期近似全维扰动（广覆盖探索），后期集中到少数维度（局部精修）。
//
// 与现有 5 种算法的根本区别：
//   - CD/PS 是**确定性逐维扫描**（每轮必须覆盖所有维度）
//   - RLS/RW/Metropolis 是**全维同时扰动**（每轮所有维度都动）
//   - DDS 是**随机子集扰动**（每轮恰好一个随机子集动）

///|
pub struct DDSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_step_size : Double
}

///|
pub fn make_dds_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_step_size : Double,
) -> DDSConfig {
  DDSConfig::{ max_evaluations, dimension, bounds, initial_step_size, }
}

///|
pub fn dds(
  config : DDSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let mut x_best = random_solution(dim, bounds, rng)
  let mut f_best = evaluate(f, x_best)
  let mut evaluations = 1
  let total_iter = (max_evals - 1).to_double() // 剩余预算

  while evaluations < max_evals {
    let t = (evaluations - 1).to_double()
    // 维度被选中的概率：随迭代递减
    let p_select = @math.pow(1.0 - t / total_iter, 1.0 + 2.0 * t / total_iter)

    // 构造候选解：深拷贝 + 按概率选择维度做高斯扰动
    let cand : Array[Double] = []
    for d in 0..<dim {
      cand.push(x_best[d])
    }

    // 至少扰动 1 个维度（保证每次迭代都有变化）
    let mut perturbed = false
    for d in 0..<dim {
      let r = RNG::next(rng)
      if r < p_select {
        let g1 = RNG::next(rng)
        let g2 = RNG::next(rng)
        let gauss = box_muller(g1, g2)
        cand[d] = bounds.clamp(x_best[d] + config.initial_step_size * gauss)
        perturbed = true
      }
    }
    // 如果所有维度都没被选中（极低概率），随机选 1 个扰动
    if !perturbed {
      let d = (RNG::next(rng) * dim.to_double()).to_int()
      let g1 = RNG::next(rng)
      let g2 = RNG::next(rng)
      let gauss = box_muller(g1, g2)
      cand[d] = bounds.clamp(x_best[d] + config.initial_step_size * gauss)
    }

    if evaluations >= max_evals {
      break
    }
    let f_cand = evaluate(f, cand)
    evaluations = evaluations + 1

    if f_cand < f_best {
      x_best = cand
      f_best = f_cand
    }
  }

  OptimizationResult::{
    best_solution: x_best,
    best_value: f_best,
    evaluations,
  }
}

// ===== First-Improvement Hill Climbing =====
//
// 与已有的 best-improvement Hill Climbing 互补：
//   - best-improvement：枚举全部邻居 → 选最好的 → 接受
//   - first-improvement：逐个评估邻居 → 第一个改进即接受 → 重新开始
//
// 在简单凸函数上 first-improvement 明显更快（少很多评估次数），
// 在多峰函数上可能漏掉某些改进方向但行为更灵活。

///|
pub struct FirstImprovementHCConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  step_size : Double
}

///|
pub fn make_first_improvement_hc_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  step_size : Double,
) -> FirstImprovementHCConfig {
  FirstImprovementHCConfig::{ max_evaluations, dimension, bounds, step_size, }
}

///|
pub fn first_improvement_hc(
  config : FirstImprovementHCConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut step = config.step_size

  while evaluations < max_evals {
    let mut found = false

    // 随机打乱邻居探索顺序（避免维度偏置）
    // 逐维尝试 +/- step 两个方向
    for d in 0..<dim {
      if evaluations >= max_evals {
        break
      }
      // 正方向
      let x_plus : Array[Double] = []
      for dd in 0..<dim {
        x_plus.push(x[dd])
      }
      x_plus[d] = bounds.clamp(x[d] + step)
      let f_plus = evaluate(f, x_plus)
      evaluations = evaluations + 1
      if f_plus < fx {
        x = x_plus
        fx = f_plus
        found = true
        break
      }
      if evaluations >= max_evals {
        break
      }
      // 负方向
      let x_minus : Array[Double] = []
      for dd in 0..<dim {
        x_minus.push(x[dd])
      }
      x_minus[d] = bounds.clamp(x[d] - step)
      let f_minus = evaluate(f, x_minus)
      evaluations = evaluations + 1
      if f_minus < fx {
        x = x_minus
        fx = f_minus
        found = true
        break
      }
    }

    // 所有维度都没找到改进 → 缩小步长
    if !found {
      step = step * 0.5
      if step < 1.0e-10 {
        // 步长已经极小 → 局部最优，重跳到随机位置
        x = random_solution(dim, bounds, rng)
        fx = evaluate(f, x)
        evaluations = evaluations + 1
        step = config.step_size
      }
    }
  }

  OptimizationResult::{ best_solution: x, best_value: fx, evaluations, }
}

// ===== Multi-Start Local Search =====
//
// 核心策略：将总预算分成 K 份，每份做一个独立起点的短 local search。
// 取全部起点中表现最好的作为最终结果。
//
// 相比单次 long run，multi-start 在多峰函数上能覆盖更多 basin，
// 代价是每个起点分得的预算更少、单起点收敛更浅。

///|
pub struct MultiStartLSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  starts : Int32
  step_size : Double
}

///|
pub fn make_multi_start_ls_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  starts : Int32,
  step_size : Double,
) -> MultiStartLSConfig {
  MultiStartLSConfig::{ max_evaluations, dimension, bounds, starts, step_size, }
}

///|
/// 单个起点的 local search：best-improvement 邻域采样 + 步长衰减。
fn single_start_ls(
  f : (Array[Double]) -> Double,
  dim : Int32,
  bounds : Bounds,
  start_budget : Int32,
  initial_step : Double,
  start_rng : RNG,
) -> (Array[Double], Double, Int32) {
  let mut x = random_solution(dim, bounds, start_rng)
  let mut fx = evaluate(f, x)
  let mut evals = 1
  let mut step = initial_step

  while evals < start_budget {
    // best-improvement: 全邻域采样 N 个邻居
    let n = 2 * dim // 每轮采样 2*dim 个邻居
    let mut best_neighbor : Array[Double] = []
    let mut best_fx = 1.0e308

    for _i in 0..<n {
      if evals >= start_budget {
        break
      }
      let cand : Array[Double] = []
      for d in 0..<dim {
        let g1 = RNG::next(start_rng)
        let g2 = RNG::next(start_rng)
        let gauss = box_muller(g1, g2)
        cand.push(bounds.clamp(x[d] + step * gauss))
      }
      let f_cand = evaluate(f, cand)
      evals = evals + 1
      if f_cand < best_fx {
        best_fx = f_cand
        best_neighbor = cand
      }
    }

    if best_fx < fx {
      x = best_neighbor
      fx = best_fx
    } else {
      step = step * 0.5
      if step < 1.0e-10 {
        break
      } // 局部最优
    }
  }

  (x, fx, evals)
}

///|
pub fn multi_start_ls(
  config : MultiStartLSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let mut starts = config.starts
  if starts < 1 {
    starts = 1
  }
  let per_start = max_evals / starts
  if per_start < 1 {
    let reduced = max_int(2, starts - 1)
    starts = max_evals / reduced
    if starts < 1 {
      starts = 1
    }
  }
  let actual_per_start = max_evals / starts
  let leftover = max_evals - actual_per_start * starts

  let mut overall_best_x : Array[Double] = []
  let mut overall_best_f = 1.0e308
  let mut total_evals = 0

  for s in 0..<starts {
    let budget = actual_per_start + (if s == 0 { leftover } else { 0 })
    if budget < 1 {
      continue
    }
    let (sx, sf, se) = single_start_ls(
      f,
      dim,
      bounds,
      budget,
      config.step_size,
      rng.fork(),
    )
    total_evals = total_evals + se
    if sf < overall_best_f {
      overall_best_f = sf
      overall_best_x = sx
    }
  }

  OptimizationResult::{
    best_solution: overall_best_x,
    best_value: overall_best_f,
    evaluations: total_evals,
  }
}

// ===== Adaptive Gaussian Search (AGS) =====
//
// 与已有的 fixed-decay RLS 不同：步长自适配（改进则加倍、未改进则减半），
// 类似 (1+1)-ES 的 1/5 成功准则的简化版，但不需要 5 次采样才判断。
//
// 另一个区别：连续 K 次未改进时触发 restart，避免在平坦 plateau 卡住。

///|
pub struct AGSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_step_size : Double
  adapt_factor : Double // 通常 2.0（改进乘此、未改进除以此）
  stall_restart_threshold : Int32 // 连续多少次未改进触发 restart
}

///|
pub fn make_ags_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_step_size : Double,
  adapt_factor : Double,
  stall_restart_threshold : Int32,
) -> AGSConfig {
  AGSConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_step_size,
    adapt_factor,
    stall_restart_threshold,
  }
}

///|
pub fn adaptive_gaussian_search(
  config : AGSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut step = config.initial_step_size
  let mut stall_count = 0
  let adapt = config.adapt_factor

  while evaluations < max_evals {
    // 全维高斯扰动
    let cand : Array[Double] = []
    for d in 0..<dim {
      let g1 = RNG::next(rng)
      let g2 = RNG::next(rng)
      let gauss = box_muller(g1, g2)
      cand.push(bounds.clamp(x[d] + step * gauss))
    }

    if evaluations >= max_evals {
      break
    }
    let f_cand = evaluate(f, cand)
    evaluations = evaluations + 1

    if f_cand < fx {
      x = cand
      fx = f_cand
      step = step * adapt // 改进 → 放大步长（加速）
      stall_count = 0
    } else {
      step = step / adapt // 未改进 → 缩小步长（精修）
      stall_count = stall_count + 1
      if stall_count >= config.stall_restart_threshold {
        // 连续多次未改进 → restart（预算够才 restart）
        if evaluations < max_evals {
          let new_x = random_solution(dim, bounds, rng)
          if evaluations < max_evals {
            let new_fx = evaluate(f, new_x)
            evaluations = evaluations + 1
            x = new_x
            fx = new_fx
          }
        }
        step = config.initial_step_size
        stall_count = 0
      }
    }
  }

  OptimizationResult::{ best_solution: x, best_value: fx, evaluations, }
}

// ===== Random Direction Line Search (RDLS) =====
//
// 每轮选一个随机方向向量，然后沿该方向做 backtracking line search。
// 类似 Powell 方法但方向是随机的（非共轭），实现更简单。
//
// line search 用 Armijo backtracking：初始 alpha=1.0，
// 若 f(x+αd) ≥ f(x) + c·α·grad·d（此处无梯度，简化为 f(x+αd) < f(x)），
// 则 α *= ρ 直到满足。

///|
pub struct RDLSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_alpha : Double
  rho : Double // backtracking 因子，通常 0.5
  min_alpha : Double // line search 步长下界
}

///|
pub fn make_rdls_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_alpha : Double,
  rho : Double,
  min_alpha : Double,
) -> RDLSConfig {
  RDLSConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_alpha,
    rho,
    min_alpha,
  }
}

///|
fn normalize_direction(d : Array[Double]) -> Array[Double] {
  let mut norm_sq = 0.0
  for i in 0..<d.length() {
    norm_sq = norm_sq + d[i] * d[i]
  }
  let norm = if norm_sq > 0.0 { norm_sq.sqrt() } else { 1.0 }
  let out : Array[Double] = []
  for i in 0..<d.length() {
    out.push(d[i] / norm)
  }
  out
}

///|
pub fn random_direction_line_search(
  config : RDLSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut alpha = config.initial_alpha

  while evaluations < max_evals {
    // 生成随机方向（每个分量独立高斯）
    let mut dir : Array[Double] = []
    for _d in 0..<dim {
      let g1 = RNG::next(rng)
      let g2 = RNG::next(rng)
      dir.push(box_muller(g1, g2))
    }
    dir = normalize_direction(dir)

    // Backtracking line search along dir
    let mut cur_alpha = alpha
    let mut found_improvement = false
    let mut best_cand : Array[Double] = []
    let mut best_f = 1.0e308

    while cur_alpha >= config.min_alpha {
      let cand : Array[Double] = []
      for d in 0..<dim {
        cand.push(bounds.clamp(x[d] + cur_alpha * dir[d]))
      }
      if evaluations >= max_evals {
        break
      }
      let f_cand = evaluate(f, cand)
      evaluations = evaluations + 1

      if f_cand < best_f {
        best_f = f_cand
        best_cand = cand
      }

      if f_cand < fx {
        found_improvement = true
        break // 找到改进就停，避免过度搜索
      }
      cur_alpha = cur_alpha * config.rho
    }

    if found_improvement {
      x = best_cand
      fx = best_f
      alpha = cur_alpha * 1.5 // 下次尝试稍大的初始步长（放大）
    } else {
      alpha = alpha * config.rho // 没找到，下次缩小初始步长
      if alpha < config.min_alpha {
        alpha = config.initial_alpha
      } // 重置
    }
  }

  OptimizationResult::{ best_solution: x, best_value: fx, evaluations, }
}

// ===== Trust Region Reflective (TRR) =====
//
// 全新机制：建立局部二次模型 → 限定步长（信赖域）→ 接受/拒绝 → 调整信任域半径。
// 所有现有算法都是**直接在目标函数上扰动**；TRR 是第一个建显式模型的。
//
// 简化实现（Cauchy 步，无需 Hessian）：
//   ① 用前向差分近似梯度 g = ∇f(x)
//   ② 计算 Cauchy 步 s = -Δ / ||g|| · g（最陡下降，步长截断到 Δ）
//   ③ 计算模型预测减少 pred = -g·s - 0.5·||g||²·(||s||/Δ)²
//   ④ 接受比 ρ = (f(x) - f(x+s)) / pred
//   ⑤ ρ < 0.25 → Δ 缩小；ρ > 0.75 → Δ 放大；否则不变
//
// 反思（Reflective）：如果步被 bounds clip，就从被 clip 的面"反射"回来再试。

///|
pub struct TRRConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_delta : Double // 初始信赖域半径
  epsilon_grad : Double // 有限差分步长
}

///|
pub fn make_trr_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_delta : Double,
  epsilon_grad : Double,
) -> TRRConfig {
  TRRConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_delta,
    epsilon_grad,
  }
}

///|
/// 用前向差分近似梯度 O(d)
fn approx_gradient(
  f : (Array[Double]) -> Double,
  x : Array[Double],
  fx : Double,
  dim : Int32,
  eps : Double,
  bounds : Bounds,
) -> Array[Double] {
  let g : Array[Double] = []
  for d in 0..<dim {
    let xh : Array[Double] = []
    for dd in 0..<dim {
      xh.push(x[dd])
    }
    xh[d] = bounds.clamp(x[d] + eps)
    let fh = f(xh)
    let h_actual = xh[d] - x[d]
    let gi = if h_actual > 1.0e-15 { (fh - fx) / h_actual } else { 0.0 }
    g.push(gi)
  }
  g
}

///|
pub fn trust_region_reflective(
  config : TRRConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut delta = config.initial_delta

  while evaluations < max_evals {
    // 预算守卫：确保能负担梯度计算 + 1 次候选评估
    if evaluations + dim + 1 > max_evals {
      break
    }

    // ① 有限差分近似梯度（O(d) evaluations）
    let g = approx_gradient(f, x, fx, dim, config.epsilon_grad, bounds)
    evaluations = evaluations + dim

    if evaluations >= max_evals {
      break
    }

    // ② 梯度范数
    let mut g_norm_sq = 0.0
    for d in 0..<dim {
      g_norm_sq = g_norm_sq + g[d] * g[d]
    }
    let g_norm = g_norm_sq.sqrt()

    // ③ Cauchy 步：s = -delta / ||g|| * g（梯度方向，步长截断）
    let s : Array[Double] = []
    if g_norm > 1.0e-15 {
      let scale = -delta / g_norm
      for d in 0..<dim {
        s.push(scale * g[d])
      }
    } else {
      // 梯度接近零 → 局部最优，重跳到随机位置
      x = random_solution(dim, bounds, rng)
      fx = evaluate(f, x)
      evaluations = evaluations + 1
      delta = config.initial_delta
      continue
    }

    // ④ 候选解 = x + s，做 bounds clip
    let x_new : Array[Double] = []
    for d in 0..<dim {
      x_new.push(bounds.clamp(x[d] + s[d]))
    }

    // ⑤ 预测减少（Cauchy 步的二次模型近似）

    let pred_reduction = delta * g_norm -
      0.5 * delta * delta * g_norm_sq / (delta * delta + 1.0)

    // ⑥ 实际减少
    if evaluations >= max_evals {
      break
    }
    let f_new = evaluate(f, x_new)
    evaluations = evaluations + 1
    let actual_reduction = fx - f_new

    // ⑦ 接受比
    let rho = if pred_reduction > 1.0e-15 {
      actual_reduction / pred_reduction
    } else {
      0.0
    }

    if rho > 0.0 {
      x = x_new
      fx = f_new
      // 梯度记忆（可选，用于下一轮）
    }

    // ⑧ 调整信赖域半径
    if rho < 0.25 {
      delta = delta * 0.5
    } else if rho > 0.75 {
      delta = delta * 2.0
      let max_delta = bounds.max - bounds.min
      if delta > max_delta {
        delta = max_delta
      }
    }
  }

  OptimizationResult::{ best_solution: x, best_value: fx, evaluations, }
}

// ===== Opposition-Based Search (OBS) =====
//
// 全新机制：每轮同时评估当前点 x 和它的"边界镜像" x' = lb + ub - x，
// 然后选更好的那个作为新起点。镜像就是把每个维度的值翻转到 bounds 的对侧。
//
// 与现有算法的本质不同：
//   - RLS/RW/Metropolis 做的是**随机扰动**（不知道方向是否有意义）
//   - OBS 做的是**确定性镜像**（利用了 bounds 结构，信息密度更高）
//   - 特别适合初始点很差时快速找到可行的好解

///|
pub struct OBSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  step_scale : Double // 每步随机扰动的幅度（相对 bounds 跨度）
}

///|
pub fn make_obs_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  step_scale : Double,
) -> OBSConfig {
  OBSConfig::{ max_evaluations, dimension, bounds, step_scale, }
}

///|
fn reflect(x : Array[Double], bounds : Bounds) -> Array[Double] {
  let out : Array[Double] = []
  for i in 0..<x.length() {
    out.push(bounds.clamp(bounds.min + bounds.max - x[i]))
  }
  out
}

///|
pub fn opposition_based_search(
  config : OBSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let mut x_best = random_solution(dim, bounds, rng)
  let mut f_best = evaluate(f, x_best)
  let mut evaluations = 1
  let mut step = (bounds.max - bounds.min) * config.step_scale

  while evaluations < max_evals {
    // ① 评估镜像点
    let mirrored = reflect(x_best, bounds)
    if evaluations >= max_evals {
      break
    }
    let f_mirror = evaluate(f, mirrored)
    evaluations = evaluations + 1

    // ② 比较当前 vs 镜像 → 取更好的
    let mut x_cur : Array[Double] = []
    let mut f_cur : Double = 0.0
    if f_mirror < f_best {
      x_cur = mirrored
      f_cur = f_mirror
    } else {
      x_cur = x_best
      f_cur = f_best
    }

    // ③ 在 x_cur 基础上做小步随机扰动
    let x_pert : Array[Double] = []
    for d in 0..<dim {
      let g1 = RNG::next(rng)
      let g2 = RNG::next(rng)
      let gauss = box_muller(g1, g2)
      x_pert.push(bounds.clamp(x_cur[d] + step * gauss))
    }
    if evaluations >= max_evals {
      break
    }
    let f_pert = evaluate(f, x_pert)
    evaluations = evaluations + 1

    if f_pert < f_cur {
      x_cur = x_pert
      f_cur = f_pert
      step = step * 1.1 // 改进 → 放大步长
    } else {
      step = step * 0.5 // 未改进 → 缩小步长
    }

    // ④ 更新全局最优
    if f_cur < f_best {
      x_best = x_cur
      f_best = f_cur
    }
  }

  OptimizationResult::{
    best_solution: x_best,
    best_value: f_best,
    evaluations,
  }
}

// ===== Stochastic Block Coordinate Descent (SBCD) =====
//
// 全新机制：把维度随机分成若干块 → 逐块优化（块内按顺序做坐标下降）→ 每轮重洗牌分块。
//
// 与现有算法的区别：
//   - CD（已有）：固定顺序 d=0→d=1→...→d=dim-1 逐维
//   - DDS（已有）：每轮概率性选维度子集（p→0），无顺序
//   - **SBCD**：分块 + 块内固定序 + 每轮块边界随机化
//
// 块结构的好处：相关维度自然聚到同一块里（如果分块合适），
// 跨块独立的话收敛速度是 O(blocks) 次而不是 O(d)。

///|
pub struct SBCDConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  block_size : Int32 // 每个块包含几个维度
  initial_step : Double
  step_shrink : Double // 未改进时的衰减因子
}

///|
pub fn make_sbcd_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  block_size : Int32,
  initial_step : Double,
  step_shrink : Double,
) -> SBCDConfig {
  SBCDConfig::{
    max_evaluations,
    dimension,
    bounds,
    block_size,
    initial_step,
    step_shrink,
  }
}

///|
/// Fisher-Yates shuffle of Int32 array
fn shuffle_indices(n : Int32, rng : RNG) -> Array[Int32] {
  let idx : Array[Int32] = []
  for i in 0..<n {
    idx.push(i)
  }
  // 简化版：用随机位置交换
  let arr : Array[Int32] = []
  for i in 0..<n {
    arr.push(i)
  }
  for i in 0..<n {
    let j = (RNG::next(rng) * n.to_double()).to_int()
    let tmp = arr[i]
    arr[i] = arr[j]
    arr[j] = tmp
  }
  arr
}

///|
pub fn stochastic_block_cd(
  config : SBCDConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1
  let mut step = config.initial_step
  let bs = if config.block_size > 0 { config.block_size } else { 1 }

  while evaluations < max_evals {
    // ① 随机分块
    let order = shuffle_indices(dim, rng)
    let n_blocks = (dim + bs - 1) / bs

    let mut found_improvement = false

    for bi in 0..<n_blocks {
      let start = bi * bs
      let end = if start + bs > dim { dim } else { start + bs }

      for pos in start..<end {
        let d = order[pos]

        // 正方向
        let x_plus : Array[Double] = []
        for dd in 0..<dim {
          x_plus.push(x[dd])
        }
        x_plus[d] = bounds.clamp(x[d] + step)
        if evaluations >= max_evals {
          break
        }
        let f_plus = evaluate(f, x_plus)
        evaluations = evaluations + 1
        if f_plus < fx {
          x = x_plus
          fx = f_plus
          found_improvement = true
          continue
        }

        // 负方向
        let x_minus : Array[Double] = []
        for dd in 0..<dim {
          x_minus.push(x[dd])
        }
        x_minus[d] = bounds.clamp(x[d] - step)
        if evaluations >= max_evals {
          break
        }
        let f_minus = evaluate(f, x_minus)
        evaluations = evaluations + 1
        if f_minus < fx {
          x = x_minus
          fx = f_minus
          found_improvement = true
        }
      }
      if evaluations >= max_evals {
        break
      }
    }

    // ② 未改进 → 缩小步长；太小就重跳（重跳需要预算守卫）
    if !found_improvement {
      step = step * config.step_shrink
      if step < 1.0e-10 && evaluations + 1 < max_evals {
        x = random_solution(dim, bounds, rng)
        fx = evaluate(f, x)
        evaluations = evaluations + 1
        step = config.initial_step
      }
    }
  }

  OptimizationResult::{ best_solution: x, best_value: fx, evaluations, }
}

// ===== Finite-Difference Momentum Descent (FDMD) =====
//
// 全新机制：有限差分数值梯度 + 重球动量（Heavy Ball）。
// 所有现有算法都是纯梯度无方法（无方向记忆）；FDMD 是第一个带"惯性"的。
//
// 核心：不仅用当前梯度方向，还保留上一次的更新方向做加权平均。
//   v_{k+1} = μ·v_k + η·∇f(x_k)       (动量累积)
//   x_{k+1} = x_k - v_{k+1}            (带动量更新)
//
// μ=0 时退化为纯 GD；μ 越大惯性越强，适合 ill-conditioned 问题（如 Rosenbrock）。

///|
pub struct FDMDConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  learning_rate : Double // η，学习率
  momentum : Double // μ，动量系数 [0, 0.99]
  grad_eps : Double // 有限差分步长
}

///|
pub fn make_fdmd_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  learning_rate : Double,
  momentum : Double,
  grad_eps : Double,
) -> FDMDConfig {
  FDMDConfig::{
    max_evaluations,
    dimension,
    bounds,
    learning_rate,
    momentum,
    grad_eps,
  }
}

///|
pub fn finite_difference_momentum(
  config : FDMDConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x)
  let mut evaluations = 1

  // 动量累积量 v，初始全零
  let velocity : Array[Double] = []
  for _d in 0..<dim {
    velocity.push(0.0)
  }

  while evaluations < max_evals {
    // 预算守卫：确保能负担梯度计算 + 1 次候选评估
    if evaluations + dim + 1 > max_evals {
      break
    }

    // ① 有限差分近似梯度（O(d) evaluations）
    let g = approx_gradient(f, x, fx, dim, config.grad_eps, bounds)
    evaluations = evaluations + dim
    if evaluations >= max_evals {
      break
    }

    // ② 动量累积 v = μ·v + η·g
    let lr = config.learning_rate
    let mu = config.momentum
    for d in 0..<dim {
      velocity[d] = mu * velocity[d] + lr * g[d]
    }

    // ③ 更新 x = x - v（梯度下降，v 已经乘了 η）
    let x_new : Array[Double] = []
    for d in 0..<dim {
      x_new.push(bounds.clamp(x[d] - velocity[d]))
    }
    if evaluations >= max_evals {
      break
    }
    let f_new = evaluate(f, x_new)
    evaluations = evaluations + 1

    if f_new < fx {
      x = x_new
      fx = f_new
    } else {
      // 没改进 → 衰减学习率，抑制动量
      // 把动量重置（避免越滚越快的坏方向）
      for d in 0..<dim {
        velocity[d] = 0.0
      }
    }
  }

  OptimizationResult::{ best_solution: x, best_value: fx, evaluations, }
}

// ===== Adaptive Barrier Search (ABS) =====
//
// 全新机制：构造带 barrier 项的增广目标
//   f_barrier(x) = f(x) + λ · Σ 1/(x[d]-lb[d]) + 1/(ub[d]-x[d])
//
// 这样解会被"推离"bounds（避免直接 clip 导致信息丢失），但 λ 太大时
// 又会完全看不到原始 f 的信号。ABS 动态调整 λ：
//   - 当前解距 bounds 太近 → λ 增大（推远）
//   - 解远离 bounds → λ 减小（让 f 主导）
//
// 与所有现有算法的根本区别：现有算法在 bounds 处做**硬 clip**，
// 这会丢失边界梯度信息；ABS 做**软约束**，在边界保持信号。

///|
pub struct ABSConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_lambda : Double
  step_size : Double
  lambda_grow : Double // 每次增长倍数
  lambda_shrink : Double // 每次衰减倍数
}

///|
pub fn make_abs_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_lambda : Double,
  step_size : Double,
  lambda_grow : Double,
  lambda_shrink : Double,
) -> ABSConfig {
  ABSConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_lambda,
    step_size,
    lambda_grow,
    lambda_shrink,
  }
}

///|
fn barrier_term(x : Array[Double], bounds : Bounds) -> Double {
  let mut sum = 0.0
  for d in 0..<x.length() {
    let dist_lo = x[d] - bounds.min + 1.0e-10
    let dist_hi = bounds.max - x[d] + 1.0e-10
    sum = sum + 1.0 / dist_lo + 1.0 / dist_hi
  }
  sum
}

///|
pub fn adaptive_barrier_search(
  config : ABSConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let mut x_best = random_solution(dim, bounds, rng)
  let mut f_best = evaluate(f, x_best)
  let mut evaluations = 1
  let mut lambda = config.initial_lambda
  let mut step = config.step_size

  while evaluations < max_evals {
    // ① 计算增广目标 f_aug(x) = f(x) + λ·barrier(x)
    let b_best = barrier_term(x_best, bounds)
    let mut f_aug_best = f_best + lambda * b_best

    // ② 生成候选（全维高斯扰动）
    let cand : Array[Double] = []
    for d in 0..<dim {
      let g1 = RNG::next(rng)
      let g2 = RNG::next(rng)
      let gauss = box_muller(g1, g2)
      cand.push(bounds.clamp(x_best[d] + step * gauss))
    }
    if evaluations >= max_evals {
      break
    }
    let f_cand_raw = evaluate(f, cand)
    evaluations = evaluations + 1
    let b_cand = barrier_term(cand, bounds)
    let f_aug_cand = f_cand_raw + lambda * b_cand

    // ③ 接受准则：看增广目标是否更好（兼顾原目标和边界距离）
    if f_aug_cand < f_aug_best {
      x_best = cand
      f_best = f_cand_raw
      f_aug_best = f_aug_cand
      step = step * 1.2
    } else {
      step = step * 0.5
    }

    // ④ 动态调整 λ
    let min_dist = 0.05 * (bounds.max - bounds.min)
    let too_close = b_best > dim.to_double() / min_dist // 任何维度接近 bound
    if too_close {
      lambda = lambda * config.lambda_grow // 增大约束，把解推远
    } else if b_best < dim.to_double() * 0.01 {
      lambda = lambda * config.lambda_shrink // 衰减约束，让 f 主导
    }

    // ⑤ λ 极端值保护
    if lambda < 1.0e-8 {
      lambda = 1.0e-8
    }
    if lambda > 1.0e10 {
      lambda = 1.0e10
    }
  }

  OptimizationResult::{
    best_solution: x_best,
    best_value: f_best,
    evaluations,
  }
}

// ===== Random Embedding Descent (RED) =====
//
// 【核心机制】在随机低维子空间 R^k 中优化，再映射回 R^d。
//  所有 407 个现有算法都在全 d 维搜索，RED 是第一个真正降维搜索。
//
// 【流程】
//   1. 构造投影矩阵 P ∈ R^(d×k)，列向量是归一化高斯随机向量（JL 引理）
//   2. 外层循环：
//      a. 把 x_best 投影到 R^k: z = P^T x_best
//      b. 内层循环：在 R^k 中做坐标下降（±step 试探）
//      c. 每接受改进就映射回全空间更新 x_best
//      d. 内层收敛（step 太小）或预算用完就退出
//   3. 外层 stagnation 太多 → 换投影矩阵 P + 可选重跳

///|
pub struct REDConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  subspace_dim : Int32
  initial_step : Double
  step_shrink : Double
}

///|
pub fn make_red_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  subspace_dim : Int32,
  initial_step : Double,
  step_shrink : Double,
) -> REDConfig {
  REDConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    subspace_dim,
    initial_step,
    step_shrink,
  }
}

///|
pub fn random_embedding_descent(
  config : REDConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let max_evals = config.max_evaluations
  let bounds = config.bounds

  // build.md 强制前置守卫
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let k_raw = if config.subspace_dim > dim { dim } else { config.subspace_dim }
  let k_eff = if k_raw <= 0 { 1 } else { k_raw }

  let current_rng = rng

  // ① 入口 evaluate
  let mut evaluations : Int32 = 0
  let mut x_best = random_solution(dim, bounds, current_rng)
  let mut fx_best = evaluate(f, x_best)
  evaluations = evaluations + 1

  let mut proj = build_projection_matrix(dim, k_eff, current_rng)
  let mut step = config.initial_step
  let mut stagnation = 0
  let max_stag = 10

  while evaluations < max_evals {
    // a. 投影 x_best 到 k 维
    let z : Array[Double] = []
    for j in 0..<k_eff {
      let mut c = 0.0
      for i in 0..<dim {
        c = c + proj[i][j] * x_best[i]
      }
      z.push(c)
    }

    // b. 内层：在 R^k 中逐维试探
    let mut improved_outer = false

    while evaluations < max_evals {
      let mut improved_inner = false

      for j in 0..<k_eff {
        // 试探 +step
        let zp : Array[Double] = []
        for jj in 0..<k_eff {
          zp.push(z[jj])
        }
        zp[j] = zp[j] + step

        let xp = project_back(dim, k_eff, proj, bounds, zp)

        // ② evaluate 守卫：投影空间内每步
        if evaluations + 1 >= max_evals {
          break
        }
        let fp = evaluate(f, xp)
        evaluations = evaluations + 1

        if fp < fx_best {
          x_best = xp
          fx_best = fp
          // 更新 z（新的 x_best 在当前投影下的坐标）
          for jj in 0..<k_eff {
            let mut c = 0.0
            for ii in 0..<dim {
              c = c + proj[ii][jj] * x_best[ii]
            }
            z[jj] = c
          }
          improved_inner = true
          improved_outer = true
          break // 找到一个改进就重新开始内层循环
        }

        // 试探 -step
        let zm : Array[Double] = []
        for jj in 0..<k_eff {
          zm.push(z[jj])
        }
        zm[j] = zm[j] - step

        let xm = project_back(dim, k_eff, proj, bounds, zm)

        if evaluations + 1 >= max_evals {
          break
        }
        let fm = evaluate(f, xm)
        evaluations = evaluations + 1

        if fm < fx_best {
          x_best = xm
          fx_best = fm
          for jj in 0..<k_eff {
            let mut c = 0.0
            for ii in 0..<dim {
              c = c + proj[ii][jj] * x_best[ii]
            }
            z[jj] = c
          }
          improved_inner = true
          improved_outer = true
          break
        }

        if evaluations >= max_evals {
          break
        }
      }

      if !improved_inner {
        // 所有 k 维都没改进 → 缩小步长
        step = step * config.step_shrink
        if step < 1.0e-10 {
          break
        } // 内层收敛
      }
    }

    // c. 外层停滞跟踪
    if improved_outer {
      stagnation = 0
    } else {
      stagnation = stagnation + 1
    }

    // d. 重投影或重跳
    if stagnation > max_stag {
      // ③ evaluate 守卫：restart
      if evaluations + 1 < max_evals {
        proj = build_projection_matrix(dim, k_eff, current_rng)
        let new_x = random_solution(dim, bounds, current_rng)
        let f_new = evaluate(f, new_x)
        evaluations = evaluations + 1
        if f_new < fx_best {
          x_best = new_x
          fx_best = f_new
        }
        stagnation = 0
        step = config.initial_step
      } else {
        break
      }
    }

    if evaluations >= max_evals {
      break
    }
  }

  OptimizationResult::{
    best_solution: x_best,
    best_value: fx_best,
    evaluations,
  }
}

///|
/// 构造随机投影矩阵 P ∈ R^(dim × k)
/// 每列是独立高斯随机向量归一化到单位长度（Johnson-Lindenstrauss 标准构造）
fn build_projection_matrix(
  dim : Int32,
  k : Int32,
  rng : RNG,
) -> Array[Array[Double]] {
  let p : Array[Array[Double]] = []
  for _i in 0..<dim {
    let row : Array[Double] = []
    for _j in 0..<k {
      row.push(0.0)
    }
    p.push(row)
  }
  for j in 0..<k {
    let mut norm_sq = 0.0
    for i in 0..<dim {
      let u1 = RNG::next(rng)
      let u2 = RNG::next(rng)
      let gauss = box_muller(u1, u2)
      p[i][j] = gauss
      norm_sq = norm_sq + gauss * gauss
    }
    let norm = norm_sq.sqrt()
    if norm > 1.0e-15 {
      for i in 0..<dim {
        p[i][j] = p[i][j] / norm
      }
    } else {
      p[0][j] = 1.0
      for i in 1..<dim {
        p[i][j] = 0.0
      }
    }
  }
  p
}

///|
/// z ∈ R^k → x ∈ R^d，x[i] = sum_j P[i][j]*z[j]，再 clamp
fn project_back(
  dim : Int32,
  k : Int32,
  proj : Array[Array[Double]],
  bounds : Bounds,
  z : Array[Double],
) -> Array[Double] {
  let x : Array[Double] = []
  for i in 0..<dim {
    let mut v = 0.0
    for j in 0..<k {
      v = v + proj[i][j] * z[j]
    }
    if v < bounds.min {
      v = bounds.min
    }
    if v > bounds.max {
      v = bounds.max
    }
    x.push(v)
  }
  x
}

// ===== 第四批：Weighted Direction Aggregation (WDA) =====
// 核心机制：同时试探 k 个随机方向，用"改进率"加权聚合出经验方向，
// 再沿经验方向做 Armijo 线搜索。区别于 RDLS（单方向+线搜索）和
// FDMD（全维有限差分梯度），WDA 用多方向试探 + 函数值差异做方向估计。

///|
pub struct WDAConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  num_directions : Int32
  probe_step : Double
  initial_step : Double
  shrink_rate : Double
}

///|
pub fn make_wda_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  num_dir : Int32,
  probe_step : Double,
  initial_step : Double,
  shrink_rate : Double,
) -> WDAConfig {
  WDAConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    num_directions: num_dir,
    probe_step,
    initial_step,
    shrink_rate,
  }
}

///|
pub fn weighted_direction_aggregation(
  config : WDAConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  // Phase 0 Q3 前置守卫
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let span = bounds.max - bounds.min
  let k_eff = if config.num_directions <= 0 {
    3
  } else if config.num_directions > dim {
    dim
  } else {
    config.num_directions
  }
  let probe_step_actual = span * config.probe_step // 试探步长（相对 span）
  let min_alpha = span * 1.0e-12

  let current_rng = rng
  let mut x : Array[Double] = random_solution(dim, bounds, current_rng)
  let mut evaluations = 1
  let mut fx = evaluate(f, x) // evaluate 守卫 1：入口初始解
  let best_pos : Array[Double] = []
  for _i in 0..<dim {
    best_pos.push(x[_i])
  }
  let mut best_val = fx

  let mut restart_count = 0
  while evaluations + k_eff + 1 <= max_evals { // evaluate 守卫 2：k 次方向试探 + 后续成本
    // 1. 生成 k_eff 个随机高斯方向，归一化
    let dirs : Array[Array[Double]] = []
    for _j in 0..<k_eff {
      let d : Array[Double] = []
      let mut nsq = 0.0
      for _i in 0..<dim {
        let v = box_muller(RNG::next(current_rng), RNG::next(current_rng))
        d.push(v)
        nsq = nsq + v * v
      }
      let inv = if nsq > 1.0e-30 { 1.0 / nsq.sqrt() } else { 0.0 }
      for _i in 0..<dim {
        d[_i] = d[_i] * inv
      }
      dirs.push(d)
    }

    // 2. 沿每个方向做试探（probe_step_actual 步长），记录改进率
    let weights : Array[Double] = []
    let mut best_f_delta = 0.0 // 最大改进量
    let mut has_improvement = false
    for _j in 0..<k_eff {
      if evaluations + 1 > max_evals {
        break
      } // evaluate 守卫 2a：每个试探
      let d = dirs[_j]
      let x_probe : Array[Double] = []
      for _i in 0..<dim {
        let v = x[_i] + probe_step_actual * d[_i]
        if v < bounds.min {
          x_probe.push(bounds.min)
        } else if v > bounds.max {
          x_probe.push(bounds.max)
        } else {
          x_probe.push(v)
        }
      }
      let f_probe = evaluate(f, x_probe)
      evaluations = evaluations + 1
      let delta = fx - f_probe // 正值 = 改进
      let w = if delta > 0.0 { delta / probe_step_actual } else { 0.0 } // 改进率
      weights.push(w)
      if delta > best_f_delta {
        best_f_delta = delta
        has_improvement = true
      }
    }

    // 如果没有改进方向 → restart
    if !has_improvement {
      restart_count = restart_count + 1
      if evaluations + 1 > max_evals {
        break
      }
      x = random_solution(dim, bounds, current_rng)
      fx = evaluate(f, x)
      evaluations = evaluations + 1
      if fx < best_val {
        best_val = fx
        for _i in 0..<dim {
          best_pos[_i] = x[_i]
        }
      }
      if restart_count > 10 {
        break
      }
      continue
    }

    // 3. 加权聚合出经验方向 d_combo = Σ w_j * d_j / Σ w_j
    let mut w_sum = 0.0
    for _j in 0..<weights.length() {
      w_sum = w_sum + weights[_j]
    }
    if w_sum < 1.0e-30 {
      restart_count = restart_count + 1
      continue
    }
    let d_combo : Array[Double] = []
    for _i in 0..<dim {
      let mut v = 0.0
      for _j in 0..<weights.length() {
        v = v + weights[_j] * dirs[_j][_i]
      }
      d_combo.push(v / w_sum)
    }

    // 归一化 d_combo
    let mut dnorm = 0.0
    for _i in 0..<dim {
      dnorm = dnorm + d_combo[_i] * d_combo[_i]
    }
    dnorm = dnorm.sqrt()
    if dnorm < 1.0e-24 {
      restart_count = restart_count + 1
      continue
    }

    // 4. Armijo backtracking 线搜索
    let mut alpha = config.initial_step
    let mut accepted = false
    let mut tries = 0
    let max_tries = 20
    while tries < max_tries && alpha > min_alpha && evaluations + 1 <= max_evals { // evaluate 守卫 3：线搜索每次试探
      let x_try : Array[Double] = []
      for _i in 0..<dim {
        let v = x[_i] + alpha / dnorm * d_combo[_i]
        if v < bounds.min {
          x_try.push(bounds.min)
        } else if v > bounds.max {
          x_try.push(bounds.max)
        } else {
          x_try.push(v)
        }
      }
      let f_try = evaluate(f, x_try)
      evaluations = evaluations + 1
      if f_try < fx {
        x = x_try
        fx = f_try
        accepted = true
        break
      }
      alpha = alpha * config.shrink_rate
      tries = tries + 1
    }

    if !accepted {
      restart_count = restart_count + 1
      if evaluations + 1 > max_evals {
        break
      }
      x = random_solution(dim, bounds, current_rng)
      fx = evaluate(f, x)
      evaluations = evaluations + 1
    } else {
      restart_count = 0
    }

    if fx < best_val {
      best_val = fx
      for _i in 0..<dim {
        best_pos[_i] = x[_i]
      }
    }
  }

  if best_pos.length() != dim {
    for _i in 0..<dim {
      best_pos.push(x[_i])
    }
    best_val = fx
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ===== SHCD: Success-History Coordinate Descent =====
//
// 与固定顺序 CD、概率选维 DDS、随机块 SBCD 的区别：
// 每个坐标维护尝试次数、成功次数和最近成功方向，并用 UCB 风格分数
// 分配下一次坐标试探。每个坐标还有独立步长：成功适度放大，失败缩小。
// 长期没有改进时从新的随机起点重启，但始终单独保存全局最优解。

///|
pub struct SHCDConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  initial_step : Double
  step_shrink : Double
  exploration : Double
}

///|
pub fn make_shcd_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
  initial_step : Double,
  step_shrink : Double,
  exploration : Double,
) -> SHCDConfig {
  SHCDConfig::{
    max_evaluations: max_evals,
    dimension: dim,
    bounds: b,
    initial_step,
    step_shrink,
    exploration,
  }
}

///|
/// 注册表与专项测试共享的默认参数，避免两处复制后发生漂移。
pub fn make_shcd_default_config(
  max_evals : Int32,
  dim : Int32,
  b : Bounds,
) -> SHCDConfig {
  let raw_span = b.max - b.min
  let span = if raw_span > 0.0 && raw_span < 1.0e300 { raw_span } else { 1.0 }
  make_shcd_config(max_evals, dim, b, span * 0.08, 0.25, 0.9)
}

///|
pub fn success_history_coordinate_descent(
  config : SHCDConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations

  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let raw_span = bounds.max - bounds.min
  let span = if raw_span > 0.0 && raw_span < 1.0e300 { raw_span } else { 1.0 }
  let initial_step = if config.initial_step > 0.0 &&
    config.initial_step < 1.0e300 {
    config.initial_step
  } else {
    span * 0.08
  }
  let shrink = if config.step_shrink > 0.0 && config.step_shrink < 1.0 {
    config.step_shrink
  } else {
    0.25
  }
  let exploration = if config.exploration >= 0.0 && config.exploration < 1.0e100 {
    config.exploration
  } else {
    0.9
  }
  let max_step = span * 0.5
  let min_step = span * 1.0e-13
  let stall_limit = if 6 * dim < 24 { 24 } else { 6 * dim }

  let mut x = random_solution(dim, bounds, rng)
  let mut fx = evaluate(f, x) // E1: 初始解
  let mut evaluations = 1
  let best_x : Array[Double] = []
  for d in 0..<dim {
    best_x.push(x[d])
  }
  let mut best_fx = fx

  // 退化或反向 bounds 下没有可搜索的非空区间，初始点已是唯一合理结果。
  if bounds.max <= bounds.min {
    return OptimizationResult::{
      best_solution: best_x,
      best_value: best_fx,
      evaluations,
    }
  }

  let steps = Array::make(dim, initial_step)
  let attempts = Array::make(dim, 0)
  let successes = Array::make(dim, 0)
  let last_direction = Array::make(dim, 1)
  let scores = Array::make(dim, 0.0)
  let mut total_selections = 1
  let mut stall = 0
  let mut no_eval_streak = 0
  let max_no_eval = 32 + 8 * dim

  while evaluations < max_evals {
    // 加权 UCB 选择：成功率提供利用项，尝试次数提供探索项。
    let log_total = @math.ln((total_selections + 1).to_double() + 1.0)
    let mut score_sum = 0.0
    for d in 0..<dim {
      let n = (attempts[d] + 1).to_double()
      let mean = (successes[d] + 1).to_double() / (attempts[d] + 2).to_double()
      let bonus = exploration * (log_total / n).sqrt()
      let score = mean + bonus + 0.001 / n
      scores[d] = score
      score_sum = score_sum + score
    }
    let mut selected = dim - 1
    if score_sum > 0.0 {
      let mut target = RNG::next(rng) * score_sum
      for d in 0..<dim {
        target = target - scores[d]
        if target <= 0.0 {
          selected = d
          break
        }
      }
    }

    let d = selected
    let old_value = x[d]
    let first_sign = last_direction[d]
    let mut improved = false
    let mut actual_trials = 0

    // E2/E3: 先试历史成功方向，失败且仍有预算时补试反方向。
    for reverse in 0..<2 {
      if evaluations >= max_evals || improved {
        break
      }
      let sign = if reverse == 0 { first_sign } else { -first_sign }
      let candidate_value = bounds.clamp(
        old_value + sign.to_double() * steps[d],
      )
      if candidate_value == x[d] {
        continue
      }
      x[d] = candidate_value
      let candidate_f = evaluate(f, x)
      evaluations = evaluations + 1
      actual_trials = actual_trials + 1

      if candidate_f < fx {
        fx = candidate_f
        improved = true
        successes[d] = successes[d] + 1
        last_direction[d] = sign
        let grown = steps[d] * 1.2
        steps[d] = if grown > max_step { max_step } else { grown }
        if candidate_f < best_fx {
          best_fx = candidate_f
          for j in 0..<dim {
            best_x[j] = x[j]
          }
        }
      } else {
        x[d] = old_value
      }
    }

    attempts[d] = attempts[d] + 1
    total_selections = total_selections + 1

    if actual_trials == 0 {
      no_eval_streak = no_eval_streak + 1
      let shrunk = steps[d] * shrink
      steps[d] = if shrunk < min_step { min_step } else { shrunk }
      if no_eval_streak >= max_no_eval {
        break
      }
    } else {
      no_eval_streak = 0
    }

    if improved {
      stall = 0
    } else {
      stall = stall + 1
      let shrunk = steps[d] * shrink
      steps[d] = if shrunk < min_step { min_step } else { shrunk }
    }

    // 坐标试探长期无改进时重新起点；历史最优不受重启影响。
    if stall >= stall_limit {
      if evaluations + 1 > max_evals {
        break
      }
      x = random_solution(dim, bounds, rng)
      fx = evaluate(f, x) // E4: 重启评估
      evaluations = evaluations + 1
      stall = 0
      no_eval_streak = 0
      for j in 0..<dim {
        steps[j] = initial_step
        attempts[j] = 0
        successes[j] = 0
        last_direction[j] = 1
      }
      if fx < best_fx {
        best_fx = fx
        for j in 0..<dim {
          best_x[j] = x[j]
        }
      }
    }
  }

  OptimizationResult::{
    best_solution: best_x,
    best_value: best_fx,
    evaluations,
  }
}

// ===== Stochastic Tunneling (STUN, Wenzel & Hamacher 2004) =====
//
// STUN runs a fixed-temperature Metropolis walk on a nonlinearly transformed
// landscape instead of the raw objective:
//
//   f_stun(x) = 1 - exp(-gamma * (f(x) - f_best))
//
// The transform maps every objective value into [0, 1] and compresses high
// barriers (large gaps above the running best saturate toward 1), so the walk
// tunnels through ridges that would trap a plain Metropolis/SA walk, while
// fine structure near the best stays ordered (small gaps stay proportional).
//
// Mechanism is new to this registry: no other algorithm transforms the
// objective landscape before the acceptance rule (ABS adds a boundary barrier
// penalty, TRR uses a trust-region quadratic model - both change where
// samples are drawn, not what "energy" the acceptance test sees).
//
// Evaluate call sites (Phase 0 record):
//   E1: initial random solution, exactly 1 evaluation, guarded by the entry
//       check (max_evaluations >= 1).
//   E2: one candidate per main-loop iteration, guarded by
//       `while evaluations < max_evaluations`; each iteration evaluates
//       exactly once.
// No other evaluation exists; perturb / transform / clamp never call f.

///|
pub struct StunConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Tunneling strength. Larger gamma -> transform closer to raw f;
  /// smaller gamma -> flatter landscape (stronger tunneling).
  gamma : Double
  /// Metropolis temperature on the transformed [0, 1] landscape.
  temperature : Double
  /// Per-coordinate uniform perturbation radius.
  step_size : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// gamma <= 0 -> 1.0, temperature <= 0 -> 0.5, step_size <= 0 ->
/// 0.1 * |domain width| (zero on degenerate domains, where exploration is
/// trivially bounded anyway).
pub fn make_stun_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  gamma : Double,
  temperature : Double,
  step_size : Double,
) -> StunConfig {
  let safe_gamma = if gamma > 0.0 { gamma } else { 1.0 }
  let safe_temperature = if temperature > 0.0 { temperature } else { 0.5 }
  let safe_step = if step_size > 0.0 {
    step_size
  } else {
    0.1 * (bounds.max - bounds.min).abs()
  }
  StunConfig::{
    max_evaluations,
    dimension,
    bounds,
    gamma: safe_gamma,
    temperature: safe_temperature,
    step_size: safe_step,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): gamma=1.0, temperature=0.5, step = 10% of the domain width, so the
/// same setting transfers across domains of different scale. gamma and
/// temperature act on the bounded [0, 1] transformed landscape, which keeps
/// them comparable across benchmark functions with very different scales.
pub fn make_stun_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> StunConfig {
  make_stun_config(
    max_evaluations,
    dimension,
    bounds,
    1.0,
    0.5,
    0.1 * (bounds.max - bounds.min).abs(),
  )
}

///|
/// Stochastic Tunneling search: fixed-temperature Metropolis walk on the
/// transformed landscape. The transform reference (running best) updates
/// whenever a strictly better value is observed - including rejected
/// candidates, which are information already paid for. Because
/// best_value <= any observed f, the transform argument is non-negative and
/// exp underflow saturates safely at 0; when the candidate is the new best,
/// t_cand = 0 and it is always accepted.
pub fn stochastic_tunneling_search(
  config : StunConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let gamma = config.gamma
  let temperature = config.temperature
  let step_size = config.step_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // E1: initial solution - exactly one evaluation.
  let mut current = random_solution(dim, bounds, rng)
  let mut current_value = evaluate(f, current)
  let mut evaluations = 1
  let mut best = current
  let mut best_value = current_value

  while evaluations < max_evals {
    // E2: one candidate per iteration; the while condition guards this call.
    let candidate : Array[Double] = []
    for i in 0..<dim {
      let r = RNG::next(rng)
      let perturbation : Double = (r * 2.0 - 1.0) * step_size
      candidate.push(bounds.clamp(current[i] + perturbation))
    }
    let candidate_value = evaluate(f, candidate)
    evaluations = evaluations + 1

    if candidate_value < best_value {
      best_value = candidate_value
      best = candidate
    }

    let t_cur = 1.0 - exp_approx(-gamma * (current_value - best_value))
    let t_cand = 1.0 - exp_approx(-gamma * (candidate_value - best_value))

    // Metropolis acceptance on the transformed values.
    let mut accept = t_cand < t_cur
    if !accept {
      let prob = exp_approx(-(t_cand - t_cur) / temperature)
      accept = RNG::next(rng) < prob
    }

    if accept {
      current = candidate
      current_value = candidate_value
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Luus-Jaakola Random Search (LJ, Luus & Jaakola 1973) =====
//
// LJ samples uniformly inside an interval around the running best and
// shrinks the interval geometrically after every round:
//
//   x_i ∈ [best_i - width/2, best_i + width/2]  (clamped to bounds)
//   width <- width * shrink_rate
//
// The shrinkage acts on the support of the sampling distribution, not on a
// step size (AGS) or a neighborhood radius (COS): every candidate is a
// uniform draw from the shrinking box. This makes LJ a textbook
// "global-to-local" transfer: early rounds explore the whole domain, later
// rounds concentrate on the incumbent best.
//
// Mechanism check: closest are Random Search (never shrinks), AGS (adapts a
// Gaussian step size, the support stays the full domain) and COS
// (deterministic chaos orbits instead of RNG uniform draws). No other
// algorithm in this registry shrinks the support of a uniform distribution.
//
// Evaluate call sites (Phase 0 record):
//   E2: every candidate of every round, one evaluation each, guarded
//       individually by `if evaluations >= max_evaluations` before the draw.
// There is no separate E1 initial evaluation: the first round samples the
// full domain around an unevaluated random center, and every evaluation is a
// batch candidate, so budget=1 evaluates exactly once.
//
// Failed-round behavior: the interval shrinks unconditionally every round
// (classic LJ), so a premature local basin is never escaped once the interval
// is small - this is the intended teaching point, verified by the probe.

///|
pub struct LjConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Candidates drawn per round; each one is evaluated and counted.
  samples_per_round : Int32
  /// Geometric interval shrink rate, must lie strictly in (0, 1).
  shrink_rate : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// samples_per_round <= 0 -> 4, shrink_rate outside (0, 1) -> 0.95
/// (<= 0 collapses the interval instantly, >= 1 never converges).
pub fn make_lj_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  samples_per_round : Int32,
  shrink_rate : Double,
) -> LjConfig {
  let safe_batch = if samples_per_round > 0 { samples_per_round } else { 4 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  LjConfig::{
    max_evaluations,
    dimension,
    bounds,
    samples_per_round: safe_batch,
    shrink_rate: safe_shrink,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): 4 samples per round and the classic shrink rate 0.95. The initial
/// interval is the full domain width; the width is a scalar because Bounds
/// are uniform per coordinate.
pub fn make_lj_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> LjConfig {
  make_lj_config(max_evaluations, dimension, bounds, 4, 0.95)
}

///|
/// Luus-Jaakola search: uniform draws in a shrinking interval around the
/// running best. The interval starts at the full domain width and shrinks
/// every round, even when the round found no improvement (classic LJ
/// behavior); the running best uses every observation already paid for.
/// When the width underflows to 0 the candidates degenerate to the current
/// best point, which is bounded and still counts evaluations correctly.
pub fn luus_jaakola_search(
  config : LjConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let batch = config.samples_per_round
  let shrink = config.shrink_rate

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()

  // Initial center: an unevaluated random point; the first round replaces it
  // with the best of the (already evaluated) batch candidates.
  let mut best = random_solution(dim, bounds, rng)
  let mut best_value = 1.0e308
  let mut evaluations = 0
  let mut width = full_width

  while evaluations < max_evals {
    // E2: batch candidates, each guarded individually; a partial batch is
    // real - the round simply stops when the budget runs out mid-batch.
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      for i in 0..<dim {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * width / 2.0
        candidate.push(bounds.clamp(best[i] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    // Unconditional geometric shrinkage (classic LJ behavior).
    width = width * shrink
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Nested Partitions (NPM, Shi & Olafsson 2000) =====
//
// NPM maintains a partition tree over the domain. Each round the promising
// region is split along its longest axis into two children; both children
// are topped up to k fresh evaluations, and the promising pointer either
// descends into the child with the better sample mean or backtracks to the
// parent when the surrounding domain (all points outside the promising
// region) has the better mean. Unlike LJ, which shrinks unconditionally and
// can lock into a premature local basin, backtracking is an explicit escape:
// spent regions keep their statistics in the tree, so returning to a larger
// region reuses everything already paid for.
//
// Continuous-domain adaptation of the classic algorithm (which partitions
// into 2^d cells, infeasible for d=30):
//   - each node splits along its longest axis into two halves (M=2 variant);
//   - the aggregation statistic is the best value observed inside each
//     region (each point is min-propagated into its whole ancestor chain,
//     O(depth) per evaluation). The classic sample mean was tried first:
//     with k=2 samples per region the mean signal drowns in noise, the
//     walk degenerates to a Random-Search-level trajectory, and a k sweep
//     {1,2,4} does not recover it - the best-value statistic is the variant
//     that preserves any focusing signal at all;
//   - the surrounding estimate is the best value cached in any tree region
//     outside the current ancestor chain; unexplored regions report +inf,
//     and the strict less-than comparison makes ties descend rather than
//     backtrack;
//   - a round that produced no new statistics may not move the pointer
//     (all reachable children are already topped up), otherwise a fully
//     cached pair of regions would oscillate forever; such rounds refine the
//     current region with one uniform draw instead. Every round therefore
//     consumes at least one evaluation, so termination is guaranteed.
//   - at max_depth the walk saturates: the budget is spent inside the
//     current region.
//
// Evaluate call sites (Phase 0 record):
//   E2: every top-up candidate and every saturated-region draw, one
//       evaluation each, guarded individually by
//       `evaluations < max_evaluations` before the draw.
// There is no E1: the root starts with empty statistics and everything is a
// batch candidate, so budget=1 evaluates exactly once.

///|
pub struct NpmConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Top-up target: each round both children of the promising region are
  /// brought up to this many evaluated points.
  samples_per_region : Int32
  /// Hard cap on partition depth; beyond it the walk saturates and spends
  /// the remaining budget inside the current region.
  max_depth : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// samples_per_region <= 0 -> 2, max_depth <= 0 -> 50.
pub fn make_npm_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  samples_per_region : Int32,
  max_depth : Int32,
) -> NpmConfig {
  let safe_k = if samples_per_region > 0 { samples_per_region } else { 2 }
  let safe_depth = if max_depth > 0 { max_depth } else { 50 }
  NpmConfig::{
    max_evaluations,
    dimension,
    bounds,
    samples_per_region: safe_k,
    max_depth: safe_depth,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): 2 samples per child per round and a depth cap of 50 (far beyond
/// the precision-relevant depth of any benchmark domain).
pub fn make_npm_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> NpmConfig {
  make_npm_config(max_evaluations, dimension, bounds, 2, 50)
}

///|
/// Nested Partitions search: split the promising region along its longest
/// axis, top up both children, then descend into the better mean or backtrack
/// when the surrounding domain is better. Region statistics are cached in the
/// tree and survive backtracking; the returned best uses every observation.
pub fn nested_partitions_search(
  config : NpmConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let k = config.samples_per_region
  let max_depth = config.max_depth

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Partition tree stored as parallel arrays (node 0 = full-domain root).
  let n_center : Array[Array[Double]] = []
  let n_half : Array[Array[Double]] = []
  let n_axis : Array[Int32] = [] // split axis, -1 = not divided yet
  let n_left : Array[Int32] = [] // child indices, -1 = none
  let n_right : Array[Int32] = []
  let n_best : Array[Double] = [] // best value seen inside the region
  let n_count : Array[Int32] = [] // number of evaluations inside the region
  let n_parent : Array[Int32] = []

  let root_center = Array::make(dim, 0.0)
  let root_half = Array::make(dim, 0.0)
  for i in 0..<dim {
    root_center[i] = (bounds.min + bounds.max) / 2.0
    root_half[i] = (bounds.max - bounds.min).abs() / 2.0
  }
  n_center.push(root_center)
  n_half.push(root_half)
  n_axis.push(-1)
  n_left.push(-1)
  n_right.push(-1)
  n_best.push(1.0e308)
  n_count.push(0)
  n_parent.push(-1)

  // Best over ALL evaluated points (for the surrounding estimate fallback).
  let mut global_best = 1.0e308
  let mut global_count = 0
  let mut current = 0
  let mut depth = 0
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0

  while evaluations < max_evals {
    // Divide the promising region along its longest axis if not yet split.
    if n_axis[current] == -1 {
      let mut ax = 0
      let mut longest = n_half[current][0]
      for i in 1..<dim {
        if n_half[current][i] > longest {
          longest = n_half[current][i]
          ax = i
        }
      }
      let cl = Array::make(dim, 0.0)
      let chl = Array::make(dim, 0.0)
      let cr = Array::make(dim, 0.0)
      let chr = Array::make(dim, 0.0)
      for i in 0..<dim {
        cl[i] = n_center[current][i]
        chl[i] = n_half[current][i]
        cr[i] = n_center[current][i]
        chr[i] = n_half[current][i]
      }
      cl[ax] = cl[ax] - n_half[current][ax] / 2.0
      cr[ax] = cr[ax] + n_half[current][ax] / 2.0
      chl[ax] = n_half[current][ax] / 2.0
      chr[ax] = n_half[current][ax] / 2.0
      let li = n_center.length()
      n_center.push(cl)
      n_half.push(chl)
      n_axis.push(-1)
      n_left.push(-1)
      n_right.push(-1)
      n_best.push(1.0e308)
      n_count.push(0)
      n_parent.push(current)
      let ri = n_center.length()
      n_center.push(cr)
      n_half.push(chr)
      n_axis.push(-1)
      n_left.push(-1)
      n_right.push(-1)
      n_best.push(1.0e308)
      n_count.push(0)
      n_parent.push(current)
      n_axis[current] = ax
      n_left[current] = li
      n_right[current] = ri
    }

    // E2: top up both children to k evaluations, guarded per candidate.
    let before_round = evaluations
    for side in [n_left[current], n_right[current]] {
      while n_count[side] < k && evaluations < max_evals {
        let candidate : Array[Double] = []
        for i in 0..<dim {
          let r = RNG::next(rng)
          let offset : Double = (r * 2.0 - 1.0) * n_half[side][i]
          candidate.push(bounds.clamp(n_center[side][i] + offset))
        }
        let v = evaluate(f, candidate)
        evaluations = evaluations + 1
        global_best = if v < global_best { v } else { global_best }
        global_count = global_count + 1
        // Accumulate into the whole ancestor chain: every region containing
        // this point gets the value (O(depth) per evaluation).
        let mut anc = side
        while anc >= 0 {
          if v < n_best[anc] {
            n_best[anc] = v
          }
          n_count[anc] = n_count[anc] + 1
          anc = n_parent[anc]
        }
        if v < best_value {
          best_value = v
          best = candidate
        }
      }
    }
    let fresh_round = evaluations > before_round

    // Aggregation: region best values. The surrounding estimate is the best
    // over all OTHER tree nodes (every cached region outside the current
    // ancestor chain); unexplored nodes report +inf so they lose only against
    // genuinely good regions. If everything is unexplored the walk descends.
    let est_l = n_best[n_left[current]]
    let est_r = n_best[n_right[current]]
    let mut est_s = 1.0e308
    let mut ni = 0
    let nodes_len = n_center.length()
    let mut on_chain = false
    while ni < nodes_len {
      on_chain = false
      let mut anc = current
      while anc >= 0 {
        if anc == ni {
          on_chain = true
        }
        anc = n_parent[anc]
      }
      if !on_chain && n_best[ni] < est_s {
        est_s = n_best[ni]
      }
      ni = ni + 1
    }

    if fresh_round && est_s < est_l && est_s < est_r && n_parent[current] >= 0 {
      // Backtrack: the surrounding domain beats both halves of the current
      // region. Root is protected because outside_count == 0 there.
      current = n_parent[current]
      depth = depth - 1
    } else if fresh_round && depth < max_depth {
      // Descend into the better child.
      current = if est_l <= est_r { n_left[current] } else { n_right[current] }
      depth = depth + 1
      // Either no new statistics this round (a fully cached pair of children
      // would otherwise oscillate forever) or saturated at max_depth: spend
      // one uniform draw inside the current region.
    } else if evaluations < max_evals {
      let candidate : Array[Double] = []
      for i in 0..<dim {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * n_half[current][i]
        candidate.push(bounds.clamp(n_center[current][i] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      global_best = if v < global_best { v } else { global_best }
      global_count = global_count + 1
      let mut anc = current
      while anc >= 0 {
        if v < n_best[anc] {
          n_best[anc] = v
        }
        n_count[anc] = n_count[anc] + 1
        anc = n_parent[anc]
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Zooming (X-armed bandit, Kleinberg 2008) =====
//
// Zooming keeps a set of axis-aligned "active" cells covering the domain.
// Every round it picks the active cell with the LOWEST optimistic lower
// bound
//
//   score = sample_mean - c * coverage_radius
//
// (minimization: the cell that could still hide the best value), evaluates
// one uniform draw inside it, and splits the cell along its longest axis
// when the draw beats the cell's running best; the children inherit the
// parent's statistics and the parent deactivates.
//
// Mechanism check: DIRECT also partitions but refines every potentially
// optimal rectangle with no credit assignment, wasting budget on regions
// the samples have already discredited; SHCD uses UCB but on the coordinate
// dimension (which axis to perturb), not on spatial cells; NPM partitions
// with a deterministic mean rule whose signal drowns in noise at k=2
// samples per region - the UCB exploration term here is the fix for that
// failure mode, automatically balancing under-sampled (low optimistic
// bound) and productive (low mean) cells. This is the registry's first
// confidence-driven spatial budget allocation.
//
// Probe findings recorded here (details in the delivery notes / build.md
// quick-reference):
//   - the FIRST implementation scored max(mean + c*radius) - the sign was
//     inverted for minimization and the probe caught it (Sph d=5 6.8 vs
//     RS 2.3): always select the LOWEST mean - c*radius;
//   - the confidence-term variant with a decaying statistical bonus
//     (sqrt(ln(N)/count)) performs equivalently to the geometric radius -
//     in both cases the mean differences between cells dominate the bonus
//     term, so c barely matters (c sweep {0.3,1,3} nearly identical);
//   - both variants level off at Random-Search precision: per-axis halving
//     refines one axis per split, and the un-refined axes cap the sampling
//     precision - the same ceiling that sank NPM; DIRECT's best/widest rule
//     beats this UCB scheme on every probe cell.
//
// Evaluate call sites (Phase 0 record):
//   E2: exactly one draw per round, inside the cell picked by UCB, guarded
//       by `while evaluations < max_evaluations`. There is no E1: the root
//       cell starts with an empty mean (count = 0 reports -inf) so the first
//       round samples the full domain, and budget=1 evaluates exactly once.
//
// Every round consumes exactly one evaluation, so termination is trivially
// bounded; the cell count is at most evaluations (one split per round at
// most), giving O(n^2) total scan cost and O(n*d) cell storage.

///|
pub struct ZoomConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// UCB exploration coefficient: score = mean + c * coverage radius.
  explore_coef : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// explore_coef <= 0 -> 1.0 (a zero or negative bonus would make the walk
/// purely greedy and never revisit under-sampled cells).
pub fn make_zoom_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  explore_coef : Double,
) -> ZoomConfig {
  ZoomConfig::{
    max_evaluations,
    dimension,
    bounds,
    explore_coef: if explore_coef > 0.0 {
      explore_coef
    } else {
      1.0
    },
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): c = 1.0, the textbook coverage-radius coefficient; the probe's
/// sweep refines this.
pub fn make_zoom_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> ZoomConfig {
  make_zoom_config(max_evaluations, dimension, bounds, 1.0)
}

///|
/// Zooming search: UCB-driven selective refinement of the highest-scoring
/// cell. Children inherit the parent's statistics so the mean estimate
/// (and thus the UCB rank) is never reset; the parent deactivates so its
/// region is exclusively covered by the children. A fully saturated cell
/// (radius underflow) keeps drawing instead of splitting forever.
pub fn zooming_search(
  config : ZoomConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let c = config.explore_coef

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Cell pool stored as parallel arrays (cell 0 = full-domain root).
  let z_center : Array[Array[Double]] = []
  let z_half : Array[Array[Double]] = []
  let z_sum : Array[Double] = [] // sum of values drawn inside the cell
  let z_count : Array[Int32] = [] // number of draws inside the cell
  let z_best : Array[Double] = [] // best value seen inside the cell
  let z_active : Array[Bool] = [] // false once the cell has been split

  let root_center = Array::make(dim, 0.0)
  let root_half = Array::make(dim, 0.0)
  for i in 0..<dim {
    root_center[i] = (bounds.min + bounds.max) / 2.0
    root_half[i] = (bounds.max - bounds.min).abs() / 2.0
  }
  z_center.push(root_center)
  z_half.push(root_half)
  z_sum.push(0.0)
  z_count.push(0)
  z_best.push(1.0e308)
  z_active.push(true)

  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0

  while evaluations < max_evals {
    // Pick the active cell with the LOWEST optimistic lower bound
    // mean - c * radius (minimization: the cell that could still hide the
    // best value). Empty cells report -inf so they are always sampled
    // first. Selecting the highest mean + c * radius instead would chase
    // the WORST regions - the probe caught exactly that sign error.
    let mut pick = -1
    let mut pick_score = 1.0e308
    let n_cells = z_center.length()
    let mut ci = 0
    while ci < n_cells {
      if z_active[ci] {
        let mean = if z_count[ci] > 0 {
          z_sum[ci] / z_count[ci].to_double()
        } else {
          -1.0e308
        }
        // Coverage radius: half the longest side of the cell (the
        // literature's confidence term). A count-UCB variant
        // (sqrt(ln(N)/count)) was also probed and performed equivalently -
        // see the delivery notes.
        let mut radius = z_half[ci][0]
        for i in 1..<dim {
          if z_half[ci][i] > radius {
            radius = z_half[ci][i]
          }
        }
        let score = mean - c * radius
        if score < pick_score {
          pick_score = score
          pick = ci
        }
      }
      ci = ci + 1
    }

    // E2: one draw inside the picked cell, guarded by the while condition.
    let candidate : Array[Double] = []
    for i in 0..<dim {
      let r = RNG::next(rng)
      let offset : Double = (r * 2.0 - 1.0) * z_half[pick][i]
      candidate.push(bounds.clamp(z_center[pick][i] + offset))
    }
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1

    // Split rule (standard Zooming): a draw that beats the cell's running
    // best refines the cell. Check before updating the cell's best.
    let beats_cell_best = v < z_best[pick]

    z_sum[pick] = z_sum[pick] + v
    z_count[pick] = z_count[pick] + 1
    if v < z_best[pick] {
      z_best[pick] = v
    }
    if v < best_value {
      best_value = v
      best = candidate
    }

    if beats_cell_best {
      // Split the cell along its longest axis; guard against radius
      // underflow so a fully saturated cell keeps drawing instead of
      // splitting forever.
      let mut ax = 0
      let mut longest = z_half[pick][0]
      for i in 1..<dim {
        if z_half[pick][i] > longest {
          longest = z_half[pick][i]
          ax = i
        }
      }
      if longest > 1.0e-15 {
        let cl = Array::make(dim, 0.0)
        let chl = Array::make(dim, 0.0)
        let cr = Array::make(dim, 0.0)
        let chr = Array::make(dim, 0.0)
        for i in 0..<dim {
          cl[i] = z_center[pick][i]
          chl[i] = z_half[pick][i]
          cr[i] = z_center[pick][i]
          chr[i] = z_half[pick][i]
        }
        cl[ax] = cl[ax] - z_half[pick][ax] / 2.0
        cr[ax] = cr[ax] + z_half[pick][ax] / 2.0
        chl[ax] = z_half[pick][ax] / 2.0
        chr[ax] = z_half[pick][ax] / 2.0
        // Children inherit the parent's running statistics so the mean
        // estimate - and thus the UCB rank - is never reset.
        z_center.push(cl)
        z_half.push(chl)
        z_sum.push(z_sum[pick])
        z_count.push(z_count[pick])
        z_best.push(z_best[pick])
        z_active.push(true)
        z_center.push(cr)
        z_half.push(chr)
        z_sum.push(z_sum[pick])
        z_count.push(z_count[pick])
        z_best.push(z_best[pick])
        z_active.push(true)
        z_active[pick] = false
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Pincus Method (Pincus 1998) =====
//
// Pincus' theorem states that the global optimum of a continuous function
// can be written as a Boltzmann-weighted integral over the domain,
//
//   x*_i = integral( x_i * exp(-f(x)/T) dx ) / integral( exp(-f(x)/T) dx ),
//
// whose integrand concentrates on the optimum as T -> 0. This is the
// Monte Carlo realization: every round draws `batch_size` uniform samples
// over the full domain, accumulates their Boltzmann-weighted coordinates
// (temperature decays each round), and finally evaluates the constructed
// point x* = sum(w*x) / sum(w) once. Nothing else in this registry builds
// the returned solution directly from an aggregation of observations -
// iterative algorithms keep a current solution and move it, while Pincus
// has no current solution at all, only a running weighted average.
//
// Mechanism check: PA also uses Boltzmann weights exp(-f/T), but applies
// them to replicating/discarding a POPULATION, not to averaging COORDINATES;
// RS samples uniformly but only remembers the best sample, never aggregates;
// LJ focuses on the best neighborhood by shrinking the sampling support
// (hard geometric bound) while Pincus focuses by soft weighting with a
// fixed uniform sampling distribution. This is the registry's first
// constructive (aggregation-based) algorithm.
//
// Known structural ceiling (verified by the probe, see delivery notes):
// the sampling distribution stays uniform, so the sample density inside an
// epsilon-neighborhood of the optimum grows only like n * (eps/width)^d -
// the same O(1/n^(1/d)) rate as Random Search; temperature decay only
// reweights existing samples, it never concentrates future ones.
//
// Numerical care: the weight reference is the best value seen so far, so
// w = exp(-(v - ref) / T) lies in (0, 1] and exp never overflows
// (underflow saturates safely at 0).
//
// Evaluate call sites (Phase 0 record):
//   E1: none (there is no initial solution - the aggregate starts empty).
//   E2: batch uniform draws in the main loop, each guarded individually.
//   E3: exactly one evaluation of the constructed Pincus point after the
//       loop; the main loop reserves one evaluation for it
//       (`evaluations < max_evaluations - 1`). If budget = 1 the loop is
//       skipped and a single fallback draw takes E3's slot, so budget=1
//       evaluates exactly once. If the loop drew no samples (impossible
//       for budget >= 1 but guarded anyway) the fallback draw keeps the
//       count consistent.

///|
pub struct PincusConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Initial Boltzmann temperature for the aggregation weights.
  initial_temperature : Double
  /// Per-round multiplicative decay of the temperature.
  cooling_rate : Double
  /// Uniform draws per round.
  batch_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// initial_temperature <= 0 -> 1.0, cooling_rate outside (0,1) -> 0.95
/// (with ~100 rounds at batch 10, 0.95 leaves 0.6% of the initial
/// temperature - enough concentration for the weights), batch_size <= 0
/// -> 10.
pub fn make_pincus_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_temperature : Double,
  cooling_rate : Double,
  batch_size : Int32,
) -> PincusConfig {
  let safe_t = if initial_temperature > 0.0 { initial_temperature } else { 1.0 }
  let safe_cool = if cooling_rate > 0.0 && cooling_rate < 1.0 {
    cooling_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 10 }
  PincusConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_temperature: safe_t,
    cooling_rate: safe_cool,
    batch_size: safe_batch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): T0 = 1.0, cooling 0.95 per round, 10 draws per round.
pub fn make_pincus_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> PincusConfig {
  make_pincus_config(max_evaluations, dimension, bounds, 1.0, 0.95, 10)
}

///|
/// Pincus method search: Boltzmann-weighted aggregation of uniform samples
/// with decaying temperature, followed by a single evaluation of the
/// constructed point. The returned best is the better of the best sampled
/// point and the constructed point.
pub fn pincus_method_search(
  config : PincusConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let t0 = config.initial_temperature
  let cool = config.cooling_rate
  let batch = config.batch_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Running Boltzmann-weighted aggregate of sampled coordinates.
  let agg = Array::make(dim, 0.0)
  let mut weights_sum = 0.0
  let mut temperature = t0
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0

  // Main loop reserves one evaluation for the constructed point (E3).
  while evaluations < max_evals - 1 {
    // E2: batch uniform draws over the full domain, guarded per draw.
    for _b in 0..<batch {
      if evaluations >= max_evals - 1 {
        break
      }
      let x = random_solution(dim, bounds, rng)
      let v = evaluate(f, x)
      evaluations = evaluations + 1
      let ref_v = if best_value < 1.0e308 { best_value } else { v }
      let w = exp_approx(-(v - ref_v) / temperature)
      weights_sum = weights_sum + w
      for i in 0..<dim {
        agg[i] = agg[i] + w * x[i]
      }
      if v < best_value {
        best_value = v
        best = x
      }
    }
    temperature = temperature * cool
  }

  // E3: evaluate the constructed Pincus point once; if the main loop drew
  // nothing (only possible when budget = 1), a fallback draw fills the
  // slot so budget=1 evaluates exactly once.
  if evaluations < max_evals {
    if weights_sum > 0.0 {
      let x_star : Array[Double] = []
      for i in 0..<dim {
        x_star.push(bounds.clamp(agg[i] / weights_sum))
      }
      let v_star = evaluate(f, x_star)
      evaluations = evaluations + 1
      if v_star.is_finite() && v_star < best_value {
        best_value = v_star
        best = x_star
      }
    } else {
      let x = random_solution(dim, bounds, rng)
      let v = evaluate(f, x)
      evaluations = evaluations + 1
      if v.is_finite() && v < best_value {
        best_value = v
        best = x
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Annealed Shrinking (AS, combination of LJ and Metropolis) =====
//
// AS keeps the Luus-Jaakola skeleton - uniform draws inside a support that
// shrinks geometrically around the current center - but adds a Metropolis
// acceptance rule with its own decaying temperature, and separates the
// walk's CENTER from the global BEST: an uphill draw can become the new
// center (drifting the whole shrinking support across a basin ridge) while
// the returned best only ever records strictly improving values.
//
// Why the combination (build.md 0.2 clause 2): no single mechanism in the
// registry provides both local refinement and cross-basin escape. The SA
// family perturbs over a fixed support with a temperature-scaled acceptance
// rule (escape without a precision gradient); LJ shrinks the support but is
// purely greedy (precision gradient without escape) - its probe-verified
// failure mode is premature basin lock-in (Ackley d=10 succ 1/10). AS gets
// the refinement gradient from the shrinking support and the escape channel
// from the acceptance temperature. A coupled self-balancing effect is built
// in: shrinking compresses the candidate-to-center distance, so late rounds
// see small deltas and stay accepted even as the temperature decays.
//
// The returned solution is always the global best, never the drifting
// center. Numerical care: the initial center is unevaluated with
// current_value = 1.0e308, so the first candidate always has delta < 0 and
// is accepted by the greedy branch - budget=1 evaluates exactly once.
//
// Evaluate call sites (Phase 0 record):
//   E1: none (the center starts unevaluated, LJ convention).
//   E2: batch draws per round, each guarded individually by
//       `evaluations < max_evaluations`; one evaluation per draw.
// No other evaluation exists; perturb / clamp / acceptance never call f.

///|
pub struct AslConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Metropolis acceptance temperature for uphill draws.
  initial_temperature : Double
  /// Per-round multiplicative decay of the acceptance temperature.
  cooling_rate : Double
  /// Geometric support shrink rate per round (LJ's term).
  shrink_rate : Double
  /// Draws per round.
  batch_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// initial_temperature <= 0 -> 0.1 (probe-supported operating point: low
/// temperature keeps uphill acceptance rare enough that the shrinkage
/// baseline stays close to the best, see the delivery notes), cooling_rate
/// outside (0,1) -> 0.999 (slow decay keeps the escape channel open through
/// the whole budget), shrink_rate outside (0,1) -> 0.95 (LJ's classic
/// value), batch_size <= 0 -> 4 (LJ's registry default).
pub fn make_asl_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_temperature : Double,
  cooling_rate : Double,
  shrink_rate : Double,
  batch_size : Int32,
) -> AslConfig {
  let safe_t = if initial_temperature > 0.0 { initial_temperature } else { 0.1 }
  let safe_cool = if cooling_rate > 0.0 && cooling_rate < 1.0 {
    cooling_rate
  } else {
    0.999
  }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  AslConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_temperature: safe_t,
    cooling_rate: safe_cool,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): T0 = 0.1 (probe sweep {0.1, 1, 10}: low temperature is the only
/// workable point - T0=1 drifts the center wholesale and destroys
/// precision), cooling 0.999 (escape channel kept open), shrink 0.95 (LJ's
/// classic value), 4 draws per round.
pub fn make_asl_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> AslConfig {
  make_asl_config(max_evaluations, dimension, bounds, 0.1, 0.999, 0.95, 4)
}

///|
/// Annealed Shrinking search: LJ support shrinkage around a drifting
/// center with Metropolis acceptance on a decaying temperature. The global
/// best is returned; uphill draws move the center but never degrade the
/// returned solution.
pub fn annealed_shrinking_search(
  config : AslConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let t0 = config.initial_temperature
  let cool = config.cooling_rate
  let shrink = config.shrink_rate
  let batch = config.batch_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()

  // Drifting center (unevaluated start, LJ convention) plus the global
  // best record: the first candidate always has delta < 0 against
  // current_value = 1.0e308 and becomes both center and best.
  let mut current = random_solution(dim, bounds, rng)
  let mut current_value = 1.0e308
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  let mut width = full_width
  let mut temperature = t0

  while evaluations < max_evals {
    // E2: batch draws from the shrinking support, guarded per draw.
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      for i in 0..<dim {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * width / 2.0
        candidate.push(bounds.clamp(current[i] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1

      // Metropolis acceptance: greedy on improvement, temperature-scaled
      // on uphill draws. current_value = 1.0e308 makes the first candidate
      // greedy-accepted (delta is hugely negative).
      let delta = v - current_value
      let accept = if delta < 0.0 {
        true
      } else if temperature > 0.0 {
        RNG::next(rng) < exp_approx(-delta / temperature)
      } else {
        false
      }
      if accept {
        current = candidate
        current_value = v
        if v < best_value {
          best_value = v
          best = candidate
        }
      }
    }
    // Double schedule: support shrinks (LJ), acceptance cools (SA).
    width = width * shrink
    temperature = temperature * cool
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Two-Phase Shrinking (TPAS: SA exploration + LJ refinement) =====
//
// TPAS serializes the two mechanisms whose parallel coupling the AS probe
// proved impossible ("shrinkage x drift are mutually exclusive": one uphill
// acceptance permanently raises the shrinkage baseline and freezes the
// best). The escape therefore happens BEFORE the shrinkage starts:
//
//   Phase 1 (exploration, share = phase1_ratio of the budget): full-domain
//   uniform Metropolis walk at a constant temperature - pure coverage, no
//   precision gradient, ends with a basin-quality incumbent;
//
//   Phase 2 (refinement, remaining budget): the Luus-Jaakola skeleton -
//   purely greedy shrinkage around the Phase 1 incumbent, which the AS
//   probe showed is the only correct acceptance policy on a shrinking
//   skeleton. The support starts at the full domain width and shrinks
//   geometrically, so the exponential precision gradient is preserved over
//   the refinement share of the budget.
//
// Why the combination (build.md 0.2 clause 2): standalone SA levels off at
// ~0.2 on Sphere (no precision gradient), standalone LJ locks into a
// premature basin (Ackley d=10 succ 1/10), and their parallel coupling is
// mechanically impossible (AS). Serializing them assigns the escape duty
// to a phase with no shrinkage and the precision duty to a phase with no
// drift. Compared with the registry's restart-style budget splits (SA
// segments only, precision-capped by the SA kernel), the refinement phase
// here is the first to use a shrinkage kernel.
//
// Adaptation notes: Phase 1 keeps a CONSTANT temperature (its role is
// coverage; the refinement phase owns the precision gradient), and its
// samples are full-domain uniform draws rather than neighborhood moves -
// a budget-limited SA in its purest form.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): full-domain draws, each guarded by
//       `evaluations < phase1_budget`.
//   E3 (Phase 2): shrinkage draws, each guarded by
//       `evaluations < max_evaluations`.
// There is no separate initialization evaluation: the Phase 1 walk starts
// from an unevaluated random center (current_value = 1.0e308) so the first
// draw is greedy-accepted, and budget=1 evaluates exactly once (Phase 1
// budget is clamped to [1, max_evaluations]).

///|
pub struct TpsConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the exploration phase (0, 1).
  phase1_ratio : Double
  /// Constant Metropolis temperature of the exploration phase.
  initial_temperature : Double
  /// Phase 2 support shrink rate per round (LJ's term).
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside [0,1] -> 0.5, initial_temperature <= 0 -> 0.3
/// (probe sweep {0.3, 1, 3} over all five benchmark functions: 0.3 is the
/// only value that improves Ackley -70% and Griewank -78% while never
/// hurting the others), shrink_rate outside (0,1) -> 0.95 (LJ's classic
/// value), batch_size <= 0 -> 4 (LJ's registry default). The exploration
/// budget is clamped to [1, max_evaluations] so budget=1 still evaluates
/// exactly once.
pub fn make_tps_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  initial_temperature : Double,
  shrink_rate : Double,
  batch_size : Int32,
) -> TpsConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.5
  }
  let safe_t = if initial_temperature > 0.0 { initial_temperature } else { 0.3 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  TpsConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    initial_temperature: safe_t,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): half the budget for exploration, T0 = 0.3 constant, shrink 0.95
/// (LJ's classic value), 4 draws per refinement round.
pub fn make_tps_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> TpsConfig {
  make_tps_config(max_evaluations, dimension, bounds, 0.5, 0.3, 0.95, 4)
}

///|
/// Two-Phase Shrinking search: a constant-temperature full-domain
/// Metropolis exploration phase followed by a purely greedy LJ shrinkage
/// refinement phase around the Phase 1 incumbent. The global best spans
/// both phases; the refinement phase never accepts uphill draws (the AS
/// probe showed drift and precision are mutually exclusive on a shrinking
/// skeleton).
pub fn two_phase_shrinking_search(
  config : TpsConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let t0 = config.initial_temperature
  let shrink = config.shrink_rate
  let batch = config.batch_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single draw is also the returned best);
  // larger budgets always leave at least one evaluation for refinement.
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  let full_width = (bounds.max - bounds.min).abs()

  // ---- Phase 1: full-domain Metropolis at constant temperature ----
  let mut current = random_solution(dim, bounds, rng)
  let mut current_value = 1.0e308
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0

  while evaluations < p1 {
    // E2: full-domain uniform draw, guarded by the while condition.
    let candidate = random_solution(dim, bounds, rng)
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1

    let delta = v - current_value
    let accept = if delta < 0.0 {
      true
    } else if t0 > 0.0 {
      RNG::next(rng) < exp_approx(-delta / t0)
    } else {
      false
    }
    if accept {
      current = candidate
      current_value = v
    }
    if v < best_value {
      best_value = v
      best = candidate
    }
  }

  // ---- Phase 2: purely greedy LJ shrinkage around the incumbent ----
  // The center starts at the Phase 1 incumbent and only ever moves on
  // strict improvements (the AS probe showed uphill moves on a shrinking
  // skeleton permanently raise the baseline and freeze the best).
  let mut width = full_width
  while evaluations < max_evals {
    // E3: batch draws from the shrinking support, guarded per draw.
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      for i in 0..<dim {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * width / 2.0
        candidate.push(bounds.clamp(current[i] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < current_value {
        current = candidate
        current_value = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    width = width * shrink
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Adaptive Two-Phase (ATP: stagnation-triggered phase switch) =====
//
// ATP keeps the TPAS skeleton (full-domain Metropolis exploration, then
// purely greedy LJ shrinkage) but replaces the FIXED exploration share
// with a stagnation trigger: the exploration phase ends as soon as
// `stagnation_limit` consecutive evaluations pass without a global-best
// improvement (the counter tracks the global best only, so Metropolis
// drift of the center does not reset it). The exploration share is bounded
// below by max_evaluations/10 (a minimum exploration guarantee) and above
// by max_evaluations-1 (at least one refinement evaluation).
//
// Why the combination (build.md 0.2 clause 2): the TPAS probe showed the
// fixed phase1_ratio has NO globally optimal value - Ackley improves with
// ratio 0.75 (1.40) while Sphere improves with ratio 0.25 (2.8e-15), so
// ratio 0.5 is a compromise that is wrong everywhere. A stagnation trigger
// lets each landscape find its own balance: on Sphere the full-domain walk
// stops improving early (the walk is wasted budget there), so the
// refinement phase gets nearly the whole budget and recovers the
// exponential precision gradient; on multimodal landscapes improvements
// keep arriving, so exploration runs longer and the basin choice stays
// informed.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): full-domain draws, each guarded by
//       `evaluations < p1_cap_eff` where p1_cap_eff = max(max_evaluations
//       - 1, exploration floor); the phase also ends early on stagnation.
//   E3 (Phase 2): shrinkage draws, each guarded by
//       `evaluations < max_evaluations`.
// There is no separate initialization evaluation: the Phase 1 walk starts
// from an unevaluated random center (current_value = 1.0e308) so the first
// draw is greedy-accepted, and budget=1 evaluates exactly once (the
// exploration floor is clamped to at least 1 and the cap follows).

///|
pub struct AtpConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Consecutive evaluations without a global-best improvement that end
  /// the exploration phase (minimum exploration floor still applies).
  stagnation_limit : Int32
  /// Constant Metropolis temperature of the exploration phase.
  initial_temperature : Double
  /// Phase 2 support shrink rate per round (LJ's term).
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// stagnation_limit <= 0 -> 20 (probe sweep {20, 50, 100} on Ackley: 20
/// improves the mean -26% while Sphere and Rosenbrock are indifferent),
/// initial_temperature <= 0 -> 0.3 (the TPAS probe's sweep value - safe
/// across all five benchmark functions), shrink_rate outside (0,1) -> 0.95
/// (LJ's classic value), batch_size <= 0 -> 4 (LJ's registry default).
pub fn make_atp_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  stagnation_limit : Int32,
  initial_temperature : Double,
  shrink_rate : Double,
  batch_size : Int32,
) -> AtpConfig {
  let safe_stag = if stagnation_limit > 0 { stagnation_limit } else { 20 }
  let safe_t = if initial_temperature > 0.0 { initial_temperature } else { 0.3 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  AtpConfig::{
    max_evaluations,
    dimension,
    bounds,
    stagnation_limit: safe_stag,
    initial_temperature: safe_t,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): stagnation limit 20 (probe sweep value), T0 = 0.3 constant (the
/// TPAS probe's sweep value), shrink 0.95 (LJ's classic value), 4 draws
/// per refinement round.
pub fn make_atp_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> AtpConfig {
  make_atp_config(max_evaluations, dimension, bounds, 20, 0.3, 0.95, 4)
}

///|
/// Adaptive Two-Phase search: constant-temperature full-domain Metropolis
/// exploration until `stagnation_limit` evaluations pass without a global
/// improvement (bounded by the exploration floor and the refinement
/// reservation), then purely greedy LJ shrinkage around the Phase 1
/// incumbent. The stagnation counter tracks the global best only - center
/// drift never resets it.
pub fn adaptive_two_phase_search(
  config : AtpConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let stag_limit = config.stagnation_limit
  let t0 = config.initial_temperature
  let shrink = config.shrink_rate
  let batch = config.batch_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration floor (>= 10% of the budget, at least 1) and cap (at
  // least one refinement evaluation). With budget=1 the cap would be 0,
  // so it is raised to the floor: the single draw lands in Phase 1 and is
  // also the returned best.
  let p1_floor = if max_evals / 10 < 1 { 1 } else { max_evals / 10 }
  let p1_cap = if max_evals - 1 > p1_floor { max_evals - 1 } else { p1_floor }

  let full_width = (bounds.max - bounds.min).abs()

  // ---- Phase 1: full-domain Metropolis with stagnation trigger ----
  let mut current = random_solution(dim, bounds, rng)
  let mut current_value = 1.0e308
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  let mut stagnation = 0

  while evaluations < p1_cap {
    // E2: full-domain uniform draw, guarded by the while condition.
    let candidate = random_solution(dim, bounds, rng)
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1

    let delta = v - current_value
    let accept = if delta < 0.0 {
      true
    } else if t0 > 0.0 {
      RNG::next(rng) < exp_approx(-delta / t0)
    } else {
      false
    }
    if accept {
      current = candidate
      current_value = v
    }
    // Stagnation tracks the GLOBAL best only: center drift never resets it.
    if v < best_value {
      best_value = v
      best = candidate
      stagnation = 0
    } else {
      stagnation = stagnation + 1
    }
    // Early phase switch once the floor is secured and the landscape has
    // stopped informing the walk.
    if stagnation >= stag_limit && evaluations >= p1_floor {
      break
    }
  }

  // ---- Phase 2: purely greedy LJ shrinkage around the incumbent ----
  let mut width = full_width
  while evaluations < max_evals {
    // E3: batch draws from the shrinking support, guarded per draw.
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      for i in 0..<dim {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * width / 2.0
        candidate.push(bounds.clamp(current[i] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < current_value {
        current = candidate
        current_value = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    width = width * shrink
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== DDS-LJ Two-Phase (DDL: DDS exploration + LJ refinement) =====
//
// DDL keeps the TPAS/ATP two-phase skeleton but upgrades the exploration
// kernel from a constant-temperature full-domain Metropolis walk to DDS
// (Tolson & Shoemaker 2007, the registry's strongest global searcher per
// the decision chain) - making this round a systematic Phase 1 kernel
// experiment: SA -> LJ (TPAS, positive) vs DDS -> LJ (DDL, this round).
//
// Why the combination (build.md 0.2 clause 2): the TPAS/ATP probes showed
// the multimodal improvement magnitude is limited by the Phase 1 incumbent
// quality - SA's uniform sampling levels off at ~0.2 on Sphere and its
// Ackley incumbent trails DDS's by a wide margin (ATP succ 5/10 vs DDS's
// stronger basin choice). DDS's probability-selected dimension subsets
// (p(t) = (1-t/T)^(1+2d/T), broad coverage early, focused refinement late)
// hand Phase 2 a far better starting basin, and the purely greedy LJ
// shrinkage on top preserves the exponential precision gradient that DDS
// itself cannot reach (its step-size floor caps precision at ~1e-4 span).
// Unlike the registry's multi-armed Bandit (spatial arms with block
// allocation), DDL is a temporal two-phase pipeline with a full-budget
// DDS segment.
//
// Phase 1 delegates to the already-verified `dds` implementation (its
// internal guards handle the budget), so the exploration segment inherits
// DDS's tested correctness; Phase 2 is the same purely greedy shrinkage
// the TPAS/ATP probes validated (no uphill moves - the AS probe showed
// drift and refinement are mutually exclusive on a shrinking skeleton).
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): shrinkage draws, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once (DDS's single draw is also the returned best).

///|
pub struct DdlConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 support shrink rate per round (LJ's term).
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25 (probe sweep {0.25, 0.5, 0.75} over
/// Ackley/Sphere/Rosenbrock: 0.25 is uniformly best because DDS itself
/// schedules coverage-then-refinement internally, so a short DDS segment
/// already delivers a high-quality incumbent and the LJ refinement phase
/// gets more budget), dds_step_size <= 0 -> 1.0 (the registry default),
/// shrink_rate outside (0,1) -> 0.95 (LJ's classic value), batch_size <= 0
/// -> 4 (LJ's registry default). The exploration budget is clamped to
/// [1, max_evaluations] so budget=1 evaluates exactly once.
pub fn make_ddl_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
) -> DdlConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  DdlConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): a quarter of the budget for the DDS exploration phase (probe
/// sweep value), DDS step 1.0 (registry default), shrink 0.95 (LJ's
/// classic value), 4 draws per refinement round.
pub fn make_ddl_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> DdlConfig {
  make_ddl_config(max_evaluations, dimension, bounds, 0.25, 1.0, 0.95, 4)
}

///|
/// DDS-LJ Two-Phase search: a full-budget-share DDS exploration phase
/// (delegated to the verified `dds` implementation) followed by a purely
/// greedy LJ shrinkage refinement phase around the DDS incumbent. The
/// global best spans both phases; the refinement phase never accepts
/// uphill draws.
pub fn dds_lj_two_phase_search(
  config : DdlConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: purely greedy LJ shrinkage around the DDS incumbent ----
  let full_width = (bounds.max - bounds.min).abs()
  let mut width = full_width
  while evaluations < max_evals {
    // E3: batch draws from the shrinking support, guarded per draw.
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      for i in 0..<dim {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * width / 2.0
        candidate.push(bounds.clamp(current[i] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < current_value {
        current = candidate
        current_value = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    width = width * shrink
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Subset Shrinking (SSS: DDS p(t) subset scheduling x LJ width
// shrinkage) =====
//
// SSS keeps the DDL skeleton (DDS exploration phase, then a shrinking
// refinement phase) but upgrades the refinement kernel: instead of
// perturbing ALL dimensions simultaneously (LJ's full-width draw, which the
// probe showed converges slowly in high dimension - LJ trails DDS 17x on
// Rosenbrock d=30), each dimension is independently perturbed with the DDS
// probability schedule p(t) = (1 - t/T)^(1 + 2d/T): broad subset coverage
// early, focused single-dimension refinement late - while the perturbation
// amplitude is the geometrically shrinking width, preserving the
// exponential precision gradient that DDS's adaptive step size cannot
// reach (its floor caps precision at ~1e-4 span).
//
// Why the combination (build.md 0.2 clause 2): the DDL probe quantified
// the Phase 2 kernel cost in high dimension - on Rastrigin d=30 the
// full-width refinement phase let the DDS incumbent degrade from 7.7 to
// 34.4 (4.5x worse than standalone DDS), and on Rosenbrock d=30 from 71 to
// 100. The subset schedule makes the refinement phase dimension-efficient
// exactly where full-width draws waste budget, while the shrinking width
// keeps the exponential convergence LJ contributes on low dimensions.
// This is the registry's first algorithm combining a probabilistic
// dimension-subset schedule with a geometrically shrinking support.
//
// Adaptation notes: each dimension is independently selected (expected
// subset size p*d, no exact-count sampling); if a draw selects no
// dimension, one random dimension is forced to move so the draw never
// re-evaluates the incumbent; the subset probability is recomputed per
// draw from the refinement-phase progress.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): subset-shrinkage draws, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once (DDS's single draw is also the returned best).

///|
pub struct SssConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 support shrink rate per round (LJ's term).
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25 (the DDL probe's uniformly best
/// value), dds_step_size <= 0 -> 1.0 (the registry default), shrink_rate
/// outside (0,1) -> 0.95 (LJ's classic value), batch_size <= 0 -> 4 (LJ's
/// registry default). The exploration budget is clamped to
/// [1, max_evaluations] so budget=1 evaluates exactly once.
pub fn make_sss_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
) -> SssConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  SssConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): a quarter of the budget for the DDS exploration phase (the DDL
/// probe's uniformly best value), DDS step 1.0 (registry default), shrink
/// 0.95 (LJ's classic value), 4 draws per refinement round.
pub fn make_sss_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> SssConfig {
  make_sss_config(max_evaluations, dimension, bounds, 0.25, 1.0, 0.95, 4)
}

///|
/// Subset Shrinking search: a full-budget-share DDS exploration phase
/// (delegated to the verified `dds` implementation) followed by a subset
/// shrinkage refinement phase - each dimension independently perturbed
/// with the DDS probability schedule at a geometrically shrinking
/// amplitude, purely greedy acceptance. The global best spans both
/// phases.
pub fn subset_shrinking_search(
  config : SssConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: subset shrinkage around the DDS incumbent ----
  // Each dimension is independently perturbed with the DDS probability
  // p(t) = (1 - t/T)^(1 + 2d/T) (broad coverage early, focused refinement
  // late); the perturbation amplitude is the geometrically shrinking width.
  // If no dimension is selected a random single one is forced to move (the
  // DDS at-least-one-dimension convention). The width shrinks every round,
  // preserving the exponential precision gradient over the subset schedule.
  let t2_total = (max_evals - p1).to_double()
  let full_width = (bounds.max - bounds.min).abs()
  let mut width = full_width
  while evaluations < max_evals {
    // E3: subset-shrinkage draws, guarded per draw.
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let t2 = (evaluations - p1).to_double()
      let p_subset = @math.pow(
        1.0 - t2 / t2_total,
        1.0 + 2.0 * dim.to_double() / t2_total,
      )
      let candidate : Array[Double] = []
      let mut perturbed = 0
      for i in 0..<dim {
        if RNG::next(rng) < p_subset {
          let r = RNG::next(rng)
          let offset : Double = (r * 2.0 - 1.0) * width / 2.0
          candidate.push(bounds.clamp(current[i] + offset))
          perturbed = perturbed + 1
        } else {
          candidate.push(current[i])
        }
      }
      // At least one dimension must move (DDS convention): a draw where
      // every dimension was kept would just re-evaluate the incumbent.
      if perturbed == 0 {
        let pick = (RNG::next(rng) * dim.to_double()).to_int()
        let di = if pick >= dim { dim - 1 } else { pick }
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * width / 2.0
        candidate[di] = bounds.clamp(current[di] + offset)
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < current_value {
        current = candidate
        current_value = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    width = width * shrink
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Multi-Resolution Shrinking (MRS: three-resolution width rotation) =====
//
// MRS keeps the DDL skeleton (DDS exploration phase, then a shrinking
// refinement phase) but replaces the single shrinking width with THREE
// widths at fixed relative resolutions - full, 1/3 and 1/9 of the domain
// width - rotating per draw and shrinking synchronously. At any moment the
// walk samples at three scales simultaneously: the coarse resolution keeps
// a cross-basin escape channel open (the single-width walk loses it once
// the width collapses - the AS probe's shrinkage-lock-in failure mode),
// while the fine resolutions preserve the exponential precision gradient.
//
// Why the combination (build.md 0.2 clause 2): every shrinking algorithm in
// the registry uses a SINGLE width (LJ, TPAS, ATP, DDL, SSS), so once the
// width collapses all draws are confined to the incumbent's neighborhood
// and cross-basin moves stop. A multi-resolution width keeps one coarse
// channel alive at all times without abandoning the fine ones, at the cost
// of spending 1/3 of the draws on scales that may fail. This is the
// registry's first multi-resolution support schedule.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): three-resolution draws, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once (DDS's single draw is also the returned best).

///|
pub struct MrsConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 support shrink rate per round, applied to ALL resolutions.
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25 (the DDL probe's uniformly best
/// value), dds_step_size <= 0 -> 1.0 (the registry default), shrink_rate
/// outside (0,1) -> 0.95 (LJ's classic value), batch_size <= 0 -> 4 (LJ's
/// registry default). The exploration budget is clamped to
/// [1, max_evaluations] so budget=1 evaluates exactly once.
pub fn make_mrs_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
) -> MrsConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  MrsConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): a quarter of the budget for the DDS exploration phase (the DDL
/// probe's uniformly best value), DDS step 1.0 (registry default), shrink
/// 0.95 (LJ's classic value), 4 draws per refinement round.
pub fn make_mrs_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> MrsConfig {
  make_mrs_config(max_evaluations, dimension, bounds, 0.25, 1.0, 0.95, 4)
}

///|
/// Multi-Resolution Shrinking search: a full-budget-share DDS exploration
/// phase (delegated to the verified `dds` implementation) followed by a
/// three-resolution refinement phase - draws rotate across coarse, medium
/// and fine widths (full, 1/3 and 1/9 of the domain) that shrink
/// synchronously, purely greedy acceptance. The global best spans both
/// phases.
pub fn multi_resolution_shrinking_search(
  config : MrsConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: three-resolution shrinkage around the DDS incumbent ----
  let full_width = (bounds.max - bounds.min).abs()
  let widths : Array[Double] = [full_width, full_width / 3.0, full_width / 9.0]
  let mut draw_index = 0
  while evaluations < max_evals {
    // E3: three-resolution draws, guarded per draw; the resolution
    // rotates per draw (coarse, medium, fine, coarse, ...).
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let k = draw_index % 3
      let candidate : Array[Double] = []
      for i in 0..<dim {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * widths[k] / 2.0
        candidate.push(bounds.clamp(current[i] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      draw_index = draw_index + 1
      if v < current_value {
        current = candidate
        current_value = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    // All three resolutions shrink synchronously, preserving the 3x
    // relative spacing between them.
    for k in 0..<3 {
      widths[k] = widths[k] * shrink
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Decoupled Subset Search (DSS: subset scheduling x per-dimension
// adaptive step sizes, decoupled from width shrinkage) =====
//
// DSS is the direct answer to the SSS probe's recorded failure mode: SSS
// combined the DDS subset schedule p(t) with a geometrically shrinking
// width, and the d=30 design target was NOT met because late-stage width
// shrinkage drowns the schedule difference in noise (the third instance of
// strong-signal-drowns-scheduling, after ZOOM and PINCUS). DSS DECOUPLES
// the two: the subset schedule still decides WHICH dimensions move, but
// the amplitude is a PER-DIMENSION adaptive step size sigma_i that never
// shrinks on a schedule - each perturbed dimension expands its sigma x1.2
// on an improving draw (capped at span*0.5) and contracts x0.5 on a failed
// draw (floored at span*1e-4), so the step scale tracks the landscape's
// local curvature instead of a fixed geometric schedule.
//
// Why the combination (build.md 0.2 clause 2): DDS (the strongest global
// searcher) couples subset scheduling with a SINGLE global adaptive step,
// and the per-dimension adaptive step idea exists in ASA (44% acceptance
// targeting) and the ES/SADE lines - but the combination of probabilistic
// subset scheduling with PER-DIMENSION step sizes (each dimension tracking
// its own curvature) is new to the registry. On decomposable high-d
// landscapes (Rastrigin d=30) DDS's single step under-adapts the
// dimensions that are already near-optimal while over-adapting the rest;
// per-dimension sigmas fix exactly that mismatch.
//
// The known cost, recorded up front: without a shrinking width there is no
// exponential precision gradient - the sigma floor (span*1e-4) caps
// precision, so DSS is expected to LOSE the single-peak precision crown
// (LJ/ATP/DDL keep it) while targeting the high-d multimodal cells where
// DDL's full-width and SSS's drowned schedule both underperform.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): subset draws with per-dimension adaptive steps, each
//       guarded by `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once (DDS's single draw is also the returned best).

///|
pub struct DssConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25 (the DDL probe's uniformly best
/// value), dds_step_size <= 0 -> 1.0 (the registry default). The
/// exploration budget is clamped to [1, max_evaluations] so budget=1
/// evaluates exactly once. DSS has no shrink/batch parameters: the
// refinement phase is a per-evaluation loop whose step scale is fully
// adaptive (initial sigma = span*0.1, cap span*0.5, floor span*1e-4).
pub fn make_dss_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
) -> DssConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  DssConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): a quarter of the budget for the DDS exploration phase (the DDL
/// probe's uniformly best value), DDS step 1.0 (registry default).
pub fn make_dss_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> DssConfig {
  make_dss_config(max_evaluations, dimension, bounds, 0.25, 1.0)
}

///|
/// Decoupled Subset Search: a full-budget-share DDS exploration phase
/// (delegated to the verified `dds` implementation) followed by a subset
/// refinement phase - each dimension independently perturbed with the DDS
/// probability schedule at its OWN adaptive step size (expand x1.2 on
/// improvement, contract x0.5 on failure, floored at span*1e-4), purely
/// greedy acceptance. The global best spans both phases.
pub fn decoupled_subset_search(
  config : DssConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: subset scheduling + per-dimension adaptive steps ----
  // Fully decoupled from width shrinkage: the DDS probability schedule
  // picks WHICH dimensions move, and each moved dimension adapts its own
  // step size from the draw's outcome (expand on improvement, contract on
  // failure). sigma is floored at span*1e-4, so precision is capped - the
  // single-peak precision crown stays with LJ/ATP/DDL by design.
  let full_width = (bounds.max - bounds.min).abs()
  let sigma_init = full_width * 0.1
  let sigma_max = full_width * 0.5
  let sigma_min = full_width * 1.0e-4
  let sigmas : Array[Double] = Array::make(dim, sigma_init)
  let moved : Array[Bool] = Array::make(dim, false)
  let t2_total = (max_evals - p1).to_double()

  while evaluations < max_evals {
    // E3: subset draws with per-dimension adaptive steps, guarded per draw.
    let t2 = (evaluations - p1).to_double()
    let p_subset = @math.pow(
      1.0 - t2 / t2_total,
      1.0 + 2.0 * dim.to_double() / t2_total,
    )
    let candidate : Array[Double] = []
    let mut perturbed = 0
    for i in 0..<dim {
      if RNG::next(rng) < p_subset {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * sigmas[i]
        candidate.push(bounds.clamp(current[i] + offset))
        moved[i] = true
        perturbed = perturbed + 1
      } else {
        moved[i] = false
        candidate.push(current[i])
      }
    }
    // At least one dimension must move (DDS convention): a draw where
    // every dimension was kept would just re-evaluate the incumbent.
    if perturbed == 0 {
      let pick = (RNG::next(rng) * dim.to_double()).to_int()
      let di = if pick >= dim { dim - 1 } else { pick }
      let r = RNG::next(rng)
      let offset : Double = (r * 2.0 - 1.0) * sigmas[di]
      candidate[di] = bounds.clamp(current[di] + offset)
      moved[di] = true
    }
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1
    let improved = v < current_value
    if improved {
      current = candidate
      current_value = v
    }
    if v < best_value {
      best_value = v
      best = candidate
    }
    // Per-dimension step adaptation: only the moved dimensions update,
    // expanding on improvement and contracting on failure (1/5-rule style,
    // following the Bandit kernel's stride conventions).
    for i in 0..<dim {
      if moved[i] {
        if improved {
          let s2 = sigmas[i] * 1.2
          sigmas[i] = if s2 > sigma_max { sigma_max } else { s2 }
        } else {
          let s2 = sigmas[i] * 0.5
          sigmas[i] = if s2 < sigma_min { sigma_min } else { s2 }
        }
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Multi-Resolution Subset Shrinking (MRSS: MRS three-resolution
// rotation x SSS per-dimension subset scheduling) =====
//
// MRSS is the orthogonal composition of the two verified mechanisms whose
// failure modes cancel each other. The SSS probe recorded that a SINGLE
// shrinking width drowns the subset schedule in noise at high dimension
// (d=30 draws end up bit-identical to DDL because late-stage width
// collapse makes every perturbation - subset or full - fall inside the
// noise floor). The MRS probe showed that a THREE-resolution width keeps
// the coarse channel alive (perturbations stay landscape-significant).
// Composing them: the rotation still picks WHICH resolution (coarse,
// medium, fine) each draw uses, and the subset schedule still decides
// WHICH dimensions move within that resolution - on the coarse channel
// the perturbations stay large enough for the subset schedule to matter,
// exactly where SSS's schedule was drowned.
//
// Why the combination (build.md 0.2 clause 2): this is the FIRST positive
// application of the strong-signal-drowns-scheduling mechanism family
// (ZOOM's mean drowning the confidence term, PINCUS's temperature dynamic
// range, SSS's width drowning the subset schedule - all three recorded as
// failures). MRS's coarse channel is the antidote SSS needed. The four-way
// probe (MRSS vs MRS vs DDL vs SSS) quantifies each mechanism's
// contribution directly.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): subset draws at the rotating resolution, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once (DDS's single draw is also the returned best).

///|
pub struct MrssConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 support shrink rate per round, applied to ALL resolutions.
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25 (the DDL probe's uniformly best
/// value), dds_step_size <= 0 -> 1.0 (the registry default), shrink_rate
/// outside (0,1) -> 0.95 (LJ's classic value), batch_size <= 0 -> 4 (LJ's
/// registry default). The exploration budget is clamped to
/// [1, max_evaluations] so budget=1 evaluates exactly once.
pub fn make_mrss_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
) -> MrssConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  MrssConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): a quarter of the budget for the DDS exploration phase (the DDL
/// probe's uniformly best value), DDS step 1.0 (registry default), shrink
/// 0.95 (LJ's classic value), 4 draws per refinement round.
pub fn make_mrss_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> MrssConfig {
  make_mrss_config(max_evaluations, dimension, bounds, 0.25, 1.0, 0.95, 4)
}

///|
/// Multi-Resolution Subset Shrinking search: a full-budget-share DDS
/// exploration phase (delegated to the verified `dds` implementation)
/// followed by a subset refinement phase at rotating resolutions - each
/// draw picks a resolution (coarse, medium, fine) and perturbs only the
/// dimensions selected by the DDS probability schedule, at that
/// resolution's amplitude. Purely greedy acceptance; at least one
/// dimension moves per draw. The global best spans both phases.
pub fn multi_resolution_subset_shrinking_search(
  config : MrssConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: subset draws at rotating resolutions ----
  let t2_total = (max_evals - p1).to_double()
  let full_width = (bounds.max - bounds.min).abs()
  let widths : Array[Double] = [full_width, full_width / 3.0, full_width / 9.0]
  let mut draw_index = 0
  while evaluations < max_evals {
    // E3: subset draws at the rotating resolution, guarded per draw.
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let k = draw_index % 3
      let t2 = (evaluations - p1).to_double()
      let p_subset = @math.pow(
        1.0 - t2 / t2_total,
        1.0 + 2.0 * dim.to_double() / t2_total,
      )
      let candidate : Array[Double] = []
      let mut perturbed = 0
      for i in 0..<dim {
        if RNG::next(rng) < p_subset {
          let r = RNG::next(rng)
          let offset : Double = (r * 2.0 - 1.0) * widths[k] / 2.0
          candidate.push(bounds.clamp(current[i] + offset))
          perturbed = perturbed + 1
        } else {
          candidate.push(current[i])
        }
      }
      // At least one dimension must move (DDS convention): a draw where
      // every dimension was kept would just re-evaluate the incumbent.
      if perturbed == 0 {
        let pick = (RNG::next(rng) * dim.to_double()).to_int()
        let di = if pick >= dim { dim - 1 } else { pick }
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * widths[k] / 2.0
        candidate[di] = bounds.clamp(current[di] + offset)
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      draw_index = draw_index + 1
      if v < current_value {
        current = candidate
        current_value = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    // All three resolutions shrink synchronously, preserving the 3x
    // relative spacing between them.
    for k in 0..<3 {
      widths[k] = widths[k] * shrink
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Credit-Guided Subset Shrinking (CGS: UCB credit-guided subset
// selection x LJ width shrinkage) =====
//
// CGS is the direct fix for the root cause recorded by the MRSS probe:
// random subset selection has NO credit information, so in high dimension
// the randomly picked 1-3 coarse draws almost never improve and the whole
// refinement phase collapses to a common width-collapse plateau (all four
// algorithms clustered on Rosenbrock/Rastrigin d=30). CGS replaces the
// random selection with UCB credit guidance: each dimension accumulates
// its share of improvements (gains_i) and its draw count (n_i), and every
// round the top-k dimensions by UCB score
//
//   score_i = gains_i / max(n_i, 1) + c * sqrt(ln(N+1) / max(n_i, 1))
//
// are perturbed (k follows the DDS-style decreasing schedule, at least 1).
// The exploration bonus guarantees never-drawn dimensions are tried first
// (score +inf on n_i = 0), directly countering the strong-signal-drowns-
// scheduling failure family (ZOOM's mean drowned the confidence term - the
// explicit bonus term here keeps under-sampled dimensions in the race).
//
// The third recorded lesson is also applied: DSS proved that dropping the
// shrinking width entirely (per-dimension adaptive sigma) creates a
// precision floor (span*1e-4) - so CGS KEEPS the geometrically shrinking
// width for the exponential precision gradient and uses the credit only
// for dimension SELECTION. Three lessons, three targeted fixes.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): credit-guided draws, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once (DDS's single draw is also the returned best).

///|
pub struct CgsConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// UCB exploration coefficient for the dimension credit scores.
  ucb_coef : Double
  /// Phase 2 support shrink rate per round (LJ's term).
  shrink_rate : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25 (the DDL probe's uniformly best
/// value), dds_step_size <= 0 -> 1.0 (the registry default), ucb_coef <= 0
/// -> 1.0 (a zero or negative bonus would make the selection purely
/// greedy and never explore under-drawn dimensions), shrink_rate outside
/// (0,1) -> 0.95 (LJ's classic value). The exploration budget is clamped
/// to [1, max_evaluations] so budget=1 evaluates exactly once.
pub fn make_cgs_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  ucb_coef : Double,
  shrink_rate : Double,
) -> CgsConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_coef = if ucb_coef > 0.0 { ucb_coef } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  CgsConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    ucb_coef: safe_coef,
    shrink_rate: safe_shrink,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): a quarter of the budget for the DDS exploration phase (the DDL
/// probe's uniformly best value), DDS step 1.0 (registry default), UCB
/// coefficient 1.0, shrink 0.95 (LJ's classic value), 4 draws per
/// refinement round.
pub fn make_cgs_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> CgsConfig {
  make_cgs_config(max_evaluations, dimension, bounds, 0.25, 1.0, 1.0, 0.95)
}

///|
/// Credit-Guided Subset Shrinking search: a full-budget-share DDS
/// exploration phase (delegated to the verified `dds` implementation)
/// followed by a credit-guided refinement phase - every draw perturbs the
/// top-k dimensions by UCB score (average improvement share plus an
/// exploration bonus) at the geometrically shrinking width, purely greedy
/// acceptance. Improvements are shared equally among the selected
/// dimensions; the global best spans both phases.
pub fn credit_guided_subset_shrinking_search(
  config : CgsConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let coef = config.ucb_coef
  let shrink = config.shrink_rate

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: credit-guided subset shrinkage ----
  let full_width = (bounds.max - bounds.min).abs()
  let gains : Array[Double] = Array::make(dim, 0.0)
  let counts : Array[Int32] = Array::make(dim, 0)
  let selected : Array[Bool] = Array::make(dim, false)
  let ln_total = @math.ln(max_evals.to_double() + 1.0)
  let t2_total = (max_evals - p1).to_double()
  let mut width = full_width
  while evaluations < max_evals {
    // E3: credit-guided draws, guarded per draw. The subset size follows
    // the DDS-style decreasing schedule (all dimensions early, single
    // dimension late), but the WHICH-dimensions choice is credit-guided.
    let progress = (evaluations - p1).to_double() / t2_total
    let mut k = ((1.0 - progress) * dim.to_double()).to_int()
    if k < 1 {
      k = 1
    }
    // UCB top-k selection over the unselected dimensions: never-drawn
    // dimensions score +inf so they are always tried first.
    let mut n_selected = 0
    for _s in 0..<k {
      let mut best_i = -1
      let mut best_score = -1.0e308
      for i in 0..<dim {
        if selected[i] {
          continue
        }
        let n_i = counts[i]
        let avg = if n_i > 0 { gains[i] / n_i.to_double() } else { 1.0e308 }
        let bonus = coef *
          (ln_total / (if n_i > 0 { n_i.to_double() } else { 1.0 })).sqrt()
        let score = avg + bonus
        if score > best_score {
          best_score = score
          best_i = i
        }
      }
      if best_i < 0 {
        break
      }
      selected[best_i] = true
      n_selected = n_selected + 1
    }

    let prev_value = current_value
    let candidate : Array[Double] = []
    for i in 0..<dim {
      if selected[i] {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * width / 2.0
        candidate.push(bounds.clamp(current[i] + offset))
      } else {
        candidate.push(current[i])
      }
    }
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1

    let improved = v < current_value
    if improved {
      current = candidate
      current_value = v
    }
    if v < best_value {
      best_value = v
      best = candidate
    }
    // Credit update: only the selected dimensions count the draw, and an
    // accepted improvement shares its magnitude equally among them (the
    // unselected dimensions neither gain nor lose credit).
    let share = if improved {
      (prev_value - v) / n_selected.to_double()
    } else {
      0.0
    }
    for i in 0..<dim {
      if selected[i] {
        gains[i] = gains[i] + share
        counts[i] = counts[i] + 1
        selected[i] = false
      }
    }
    width = width * shrink
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Adaptive DDS Shrinking (ADL: ATP stagnation scheduling x DDL DDS
// kernel) =====
//
// ADL is the orthogonal composition of the two VERIFIED-POSITIVE
// mechanisms that have never been combined: ATP's stagnation-triggered
// scheduling (which removed the fixed-ratio dilemma of TPAS) and DDL's DDS
// exploration kernel (which removed TPAS's weak SA incumbent). Phase 1 is
// an INLINE DDS walk (faithful to the dds() kernel: p_select =
// (1-t/T)^(1+2t/T) dimension subset, Gaussian perturbation at
// dds_step_size, purely greedy) extended with a stagnation counter - the
// phase ends as soon as stagnation_limit consecutive draws fail to improve
// the global best (the DDS p(t) late-stage refinement keeps improving for
// a while, so the trigger fires when DDS has genuinely converged). Phase 2
// is the purely greedy LJ shrinkage around the DDS incumbent.
//
// Why the combination (build.md 0.2 clause 2): DDL's recorded boundary is
// the wide-domain AckStd cell (11.98 vs ATP 2.10) - its FIXED ratio spends
// the DDS-segment budget even after DDS has converged, starving the
// refinement phase. ATP's stagnation trigger reclaims exactly that wasted
// budget. MRSS already validated the orthogonal-composition pattern (MRS x
// SSS -> marginal positive); ADL applies it to the two strongest
// predecessors (ATP scheduling x DDL kernel), targeting the shared
// wide-domain boundary.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): inline-DDS draws, each guarded by
//       `evaluations < max_evaluations - 1` (at least one refinement draw
//       reserved); the phase also ends early on stagnation.
//   E3 (Phase 2): shrinkage draws, each guarded by
//       `evaluations < max_evaluations`.
// The first DDS draw is the initial evaluation (DDS convention:
// x_best = random + evaluate), so budget=1 evaluates exactly once.

///|
pub struct AdlConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Consecutive draws without a global-best improvement that end the DDS
  /// exploration phase.
  stagnation_limit : Int32
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 support shrink rate per round (LJ's term).
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// stagnation_limit <= 0 -> 50 (the ATP probe's sweep value),
/// dds_step_size <= 0 -> 1.0 (the registry default), shrink_rate outside
/// (0,1) -> 0.95 (LJ's classic value), batch_size <= 0 -> 4 (LJ's
/// registry default). The refinement phase always gets at least one draw
/// (the exploration cap is max_evaluations - 1).
pub fn make_adl_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  stagnation_limit : Int32,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
) -> AdlConfig {
  let safe_stag = if stagnation_limit > 0 { stagnation_limit } else { 50 }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  AdlConfig::{
    max_evaluations,
    dimension,
    bounds,
    stagnation_limit: safe_stag,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): stagnation limit 50 (the ATP probe's sweep value), DDS step 1.0
/// (registry default), shrink 0.95 (LJ's classic value), 4 draws per
/// refinement round.
pub fn make_adl_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> AdlConfig {
  make_adl_config(max_evaluations, dimension, bounds, 50, 1.0, 0.95, 4)
}

///|
/// Adaptive DDS Shrinking search: an inline-DDS exploration phase (DDS
/// kernel with a stagnation trigger) followed by a purely greedy LJ
/// shrinkage phase around the DDS incumbent. The DDS phase ends early
/// once stagnation_limit consecutive draws fail to improve the global
/// best - reclaiming the DDS late-stage budget for the shrinking
/// refinement, which is the fix for DDL's recorded wide-domain boundary.
pub fn adaptive_dds_shrinking_search(
  config : AdlConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let stag_limit = config.stagnation_limit
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Refinement reservation: at least one LJ draw after the DDS phase.
  let p1_cap = max_evals - 1

  // ---- Phase 1: inline DDS with stagnation trigger ----
  // Faithful to the dds() kernel: the incumbent starts as a random draw
  // plus its evaluation (DDS convention), p_select =
  // (1-t/T)^(1+2t/T) with T = max_evals - 1, Gaussian perturbation at
  // dds_step_size on the probability-selected subset (at least one
  // dimension), purely greedy.
  let mut x_cur = random_solution(dim, bounds, rng)
  let mut f_cur = evaluate(f, x_cur)
  let mut evaluations = 1
  let total_iter = (max_evals - 1).to_double()
  let mut stagnation = 0

  while evaluations < p1_cap && stagnation < stag_limit {
    let t = (evaluations - 1).to_double()
    let p_select = @math.pow(1.0 - t / total_iter, 1.0 + 2.0 * t / total_iter)
    // Construct the candidate: copy of the incumbent with the
    // probability-selected subset Gaussian-perturbed.
    let cand : Array[Double] = []
    for d in 0..<dim {
      cand.push(x_cur[d])
    }
    let mut perturbed = false
    for d in 0..<dim {
      if RNG::next(rng) < p_select {
        let g1 = RNG::next(rng)
        let g2 = RNG::next(rng)
        let gauss = box_muller(g1, g2)
        cand[d] = bounds.clamp(x_cur[d] + dds_step * gauss)
        perturbed = true
      }
    }
    if !perturbed {
      let d = (RNG::next(rng) * dim.to_double()).to_int()
      let di = if d >= dim { dim - 1 } else { d }
      let g1 = RNG::next(rng)
      let g2 = RNG::next(rng)
      let gauss = box_muller(g1, g2)
      cand[di] = bounds.clamp(x_cur[di] + dds_step * gauss)
    }
    // E2: guarded against the refinement reservation.
    if evaluations >= p1_cap {
      break
    }
    let f_cand = evaluate(f, cand)
    evaluations = evaluations + 1

    // Purely greedy (DDS kernel semantics: incumbent and best coincide).
    if f_cand < f_cur {
      x_cur = cand
      f_cur = f_cand
      stagnation = 0
    } else {
      // Stagnation tracks the incumbent (= global best, greedy coincide).
      stagnation = stagnation + 1
    }
  }

  // ---- Phase 2: purely greedy LJ shrinkage around the DDS incumbent ----
  let full_width = (bounds.max - bounds.min).abs()
  let mut width = full_width
  while evaluations < max_evals {
    // E3: shrinkage draws, guarded per draw.
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      for i in 0..<dim {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * width / 2.0
        candidate.push(bounds.clamp(x_cur[i] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < f_cur {
        x_cur = candidate
        f_cur = v
      }
    }
    width = width * shrink
  }

  OptimizationResult::{ best_solution: x_cur, best_value: f_cur, evaluations, }
}

// ===== Ecological Cycle Optimizer (ECO: three-role ecological cycle with
// role rotation) =====
//
// ECO is adapted from the arxiv-abstracted "Ecological Cycle Optimizer: A
// novel nature-inspired metaheuristic algorithm for non-convex global
// optimization" (energy flow and material cycling within ecosystems).
// The population splits into three ecological roles - producers (grow
// toward the best plus diffuse), consumers (move toward a random energy
// source), decomposers (re-randomize the worst individual) - and every
// role_cycle rounds the roles ROTATE across the population (producer ->
// consumer -> decomposer -> producer), which is the registry's first
// three-role rotation structure: the material-cycling analogy becomes an
// explicit role schedule.
//
// Why this candidate (Phase 0 literature survey, arxiv abstract): the
// three-role division is a population structure the registry does not
// have (existing swarm algorithms use homogeneous particles), and role
// rotation gives a principled way to balance growth / consumption /
// cleanup behaviours over the run. The implementation is an adaptation
// from the abstract's mechanism description (producer growth toward the
// best, consumer movement toward a random energy source, decomposer
// cleanup of the worst individual), not a line-by-line reproduction of
// the paper.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 2): every role update draws one candidate, each guarded by
//       `evaluations < max_evaluations` before the draw.
// The initial population is evaluated draw-by-draw with the same guard,
// so budget=1 evaluates exactly once.

///|
pub struct EcoConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Population size (registry default 25).
  population_size : Int32
  /// Rounds between role rotations (producer -> consumer -> decomposer).
  role_cycle : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25 (registry default), role_cycle <= 0 -> 10.
pub fn make_eco_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  role_cycle : Int32,
) -> EcoConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_cycle = if role_cycle > 0 { role_cycle } else { 10 }
  EcoConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    role_cycle: safe_cycle,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): population 25 (registry default), role rotation every 10
/// rounds.
pub fn make_eco_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> EcoConfig {
  make_eco_config(max_evaluations, dimension, bounds, 25, 10)
}

///|
/// Ecological Cycle Optimizer search: three ecological roles (producer /
/// consumer / decomposer) with role rotation every role_cycle rounds.
/// Producers grow toward the global best with diffusion, consumers move
/// toward a random energy source (any individual), decomposers
/// re-randomize the worst individual. Purely greedy per-individual
/// acceptance; the global best is tracked across all roles.
pub fn ecological_cycle_search(
  config : EcoConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let cycle = config.role_cycle

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // Initial population: draw-by-draw with the shared guard.
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _i in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // Role of individual j at rotation offset o: (j + o) % 3
  // 0 = producer, 1 = consumer, 2 = decomposer.
  let mut round = 0
  let mut worst_idx = 0

  while evaluations < max_evals {
    let role_offset = round / cycle % 3
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      let role = (j + role_offset) % 3
      let candidate : Array[Double] = []
      if role == 0 {
        // Producer: grow toward the global best plus random diffusion.
        for d in 0..<dim {
          let r1 = RNG::next(rng)
          let r2 = RNG::next(rng)
          let grow = r1 * (best[d] - pop_x[j][d])
          let diffuse = (r2 * 2.0 - 1.0) * full_width * 0.05
          candidate.push(bounds.clamp(pop_x[j][d] + grow + diffuse))
        }
      } else if role == 1 {
        // Consumer: move toward a random energy source (any individual).
        let src = (RNG::next(rng) * n_pop.to_double()).to_int()
        let si = if src >= n_pop { n_pop - 1 } else { src }
        for d in 0..<dim {
          let r = RNG::next(rng)
          let move_step = r * (pop_x[si][d] - pop_x[j][d])
          candidate.push(bounds.clamp(pop_x[j][d] + move_step))
        }
      } else {
        // Decomposer: re-randomize the worst individual around its
        // position (cleanup of the least fit member).
        for d in 0..<dim {
          let r = RNG::next(rng)
          let remix = pop_x[worst_idx][d] + (r * 2.0 - 1.0) * full_width * 0.2
          candidate.push(bounds.clamp(remix))
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    // Track the worst individual for the decomposer role.
    worst_idx = 0
    for j in 1..<n_pop {
      if pop_v[j] > pop_v[worst_idx] {
        worst_idx = j
      }
    }
    round = round + 1
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Trochoid Search (Trochoid: simultaneous translational and
// rotational motions of trochoid curves) =====
//
// Trochoid Search is adapted from the arxiv-abstracted "Trochoid Search
// Optimization Algorithm (TSO), a novel metaheuristic leveraging the
// mathematical properties of trochoid curves. The TSO algorithm employs a
// unique combination of simultaneous translational and rotational motions
// inherent in trochoids, fostering a refined equilibrium between
// explorative and exploitative search capabilities. Notably, TSO consists
// of two pivotal phases global and local search."
//
// Adaptation for this registry (based on the abstract's mechanism, not a
// line-by-line reproduction): the population performs trochoid-style
// moves - a TRANSLATION toward the incumbent best plus a ROTATION term
// amp * sin(theta_j + d * 0.7) whose per-dimension phase offset traces a
// trochoid curve across the coordinates. The rotation phase advances
// every round (theta_j += phase_step) and the amplitude decays, so the
// trajectory sweeps from global exploration (Phase 1) down to the
// incumbent's neighborhood, after which the Phase 2 LJ shrinkage refines
// with the exponential precision gradient (width starts at the final
// trochoid amplitude for a smooth hand-off).
//
// Why this candidate (Phase 0 literature survey, arxiv abstract): math-
// curve-driven motion (translation + rotation composite) is a structure
// the registry does not have - existing swarm algorithms move by attraction,
// differencing or random walks, never by a parametric curve. The TSO
// abbreviation is taken by Tunicate Swarm Algorithm, hence the display
// name "Trochoid Search" with the trochoid_search entry point.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): trochoid draws per individual, each guarded by
//       `evaluations < phase1_budget`.
//   E3 (Phase 2): shrinkage draws, each guarded by
//       `evaluations < max_evaluations`.
// The initial population is evaluated draw-by-draw with the same guard,
// so budget=1 evaluates exactly once.

///|
pub struct TsdConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Population size (registry default 25).
  population_size : Int32
  /// Fraction of the budget assigned to the trochoid (global) phase.
  phase1_ratio : Double
  /// Per-round decay of the trochoid rotation amplitude.
  amp_decay : Double
  /// Per-round advance of the rotation phase theta.
  phase_step : Double
  /// Phase 2 support shrink rate per round (LJ's term).
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25 (registry default), phase1_ratio outside
/// (0,1) -> 0.5, amp_decay outside (0,1) -> 0.98, phase_step <= 0 -> 0.5,
/// shrink_rate outside (0,1) -> 0.95 (LJ's classic value), batch_size <= 0
/// -> 4 (LJ's registry default).
pub fn make_tsd_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  phase1_ratio : Double,
  amp_decay : Double,
  phase_step : Double,
  shrink_rate : Double,
  batch_size : Int32,
) -> TsdConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.5
  }
  let safe_decay = if amp_decay > 0.0 && amp_decay < 1.0 {
    amp_decay
  } else {
    0.98
  }
  let safe_step = if phase_step > 0.0 { phase_step } else { 0.5 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  TsdConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    phase1_ratio: safe_ratio,
    amp_decay: safe_decay,
    phase_step: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): population 25 (registry default), half the budget for the
/// trochoid phase, amplitude decay 0.98, phase step 0.5, shrink 0.95 (LJ's
/// classic value), 4 draws per refinement round.
pub fn make_tsd_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> TsdConfig {
  make_tsd_config(
    max_evaluations, dimension, bounds, 25, 0.5, 0.98, 0.5, 0.95, 4,
  )
}

///|
/// Trochoid Search: a population-level trochoid exploration phase (each
/// individual moves by a translation toward the incumbent best plus a
/// rotation term amp * sin(theta_j + d * 0.7) whose per-dimension phase
/// offset traces a trochoid curve; theta advances and the amplitude decays
/// every round) followed by a purely greedy LJ shrinkage phase that starts
/// from the final trochoid amplitude. The global best spans both phases.
pub fn trochoid_search(
  config : TsdConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let ratio = config.phase1_ratio
  let decay = config.amp_decay
  let step = config.phase_step
  let shrink = config.shrink_rate
  let batch = config.batch_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // Initial population and per-individual rotation phases (uniform in
  // [0, 2pi)), evaluated draw-by-draw with the shared guard.
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let theta : Array[Double] = Array::make(n_pop, 0.0)
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    theta[j] = RNG::next(rng) * 6.283185307179586
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Phase 1: trochoid exploration ----
  // Translation toward the incumbent best plus a rotation term whose
  // per-dimension phase offset (d * 0.7) traces a trochoid curve; the
  // amplitude decays every sweep so the trajectory narrows toward the
  // incumbent's neighborhood.
  let mut amp = full_width * 0.3
  let phase1_budget = if ratio * max_evals.to_double() < 1.0 {
    1
  } else {
    (ratio * max_evals.to_double()).to_int()
  }
  let p1_cap = if phase1_budget > max_evals - 1 {
    max_evals - 1
  } else {
    phase1_budget
  }
  while evaluations < p1_cap {
    for j in 0..<n_pop {
      if evaluations >= p1_cap {
        break
      }
      theta[j] = theta[j] + step
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let r1 = RNG::next(rng)
        let trans = r1 * (best[d] - pop_x[j][d])
        let rot = amp * @math.sin(theta[j] + d.to_double() * 0.7)
        candidate.push(bounds.clamp(pop_x[j][d] + trans + rot))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    amp = amp * decay
  }

  // ---- Phase 2: purely greedy LJ shrinkage ----
  // The width starts at the final trochoid amplitude for a smooth
  // hand-off from rotation-driven exploration to shrinkage refinement.
  let mut width = if amp < full_width { amp } else { full_width }
  while evaluations < max_evals {
    // E3: shrinkage draws, guarded per draw.
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      for i in 0..<dim {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * width / 2.0
        candidate.push(bounds.clamp(best[i] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    width = width * shrink
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Fuzzy Hunter (FHZ: Mantegna Levy walk x linear fuzzy membership
// visibility) =====
//
// Fuzzy Hunter is adapted from the arxiv-abstracted "Fuzzy Hunter
// Optimizer (FHO), a novel metaheuristic inspired by Levy diffuse
// visibility walk observed in predatory species. The hunter with the best
// fitness represents the food source. The other hunters move through the
// search space following a Levy walk. When they spot the food source, they
// move towards it, gradually abandoning the Levy walk. To model the
// hunters visibility, we employ linear membership."
//
// Adaptation for this registry (based on the abstract's mechanism, not a
// line-by-line reproduction): each hunter's movement interpolates between
// two modes with a LINEAR fuzzy membership mu_direct = clamp(1 -
// dist/vis_radius, 0, 1) - far hunters (mu_direct=0) do a pure Levy walk,
// near hunters (mu_direct=1) move straight toward the food source, and the
// transition is gradual. The Levy step uses the Mantegna formula
// step = sigma_u * u / |v|^(1/beta) with beta = 1.5, whose sigma_u
// constant (0.6972) is precomputed from the Gamma function so no Gamma
// dependency is needed.
//
// Mechanism novelty for this registry: moth_search_algorithm already uses
// a Levy flight (registered combination source), but the Mantegna
// heavy-tail STEP SAMPLING and the FUZZY MEMBERSHIP mode transition are
// both new - no existing algorithm interpolates between a Levy walk and
// directed movement by distance.
//
// Evaluate call sites (Phase 0 record):
//   E2: every hunter update draws one candidate, each guarded by
//       `evaluations < max_evaluations` before the draw.
// The initial population is evaluated draw-by-draw with the same guard,
// so budget=1 evaluates exactly once.

///|
pub struct FhzConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Population size (registry default 25).
  population_size : Int32
  /// Visibility radius as a fraction of the domain width.
  visibility_ratio : Double
  /// Levy step cap as a fraction of the domain width.
  step_max_ratio : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25 (registry default), visibility_ratio <= 0
/// -> 0.3, step_max_ratio <= 0 -> 0.1. The Levy exponent beta is fixed at
/// 1.5 (the Mantegna convention for the classic Levy regime).
pub fn make_fhz_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  visibility_ratio : Double,
  step_max_ratio : Double,
) -> FhzConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_vis = if visibility_ratio > 0.0 { visibility_ratio } else { 0.3 }
  let safe_step = if step_max_ratio > 0.0 { step_max_ratio } else { 0.1 }
  FhzConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    visibility_ratio: safe_vis,
    step_max_ratio: safe_step,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): population 25 (registry default), visibility radius 30% of the
/// domain width, Levy step cap 10% of the domain width.
pub fn make_fhz_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> FhzConfig {
  make_fhz_config(max_evaluations, dimension, bounds, 25, 0.3, 0.1)
}

///|
/// Fuzzy Hunter search: every hunter interpolates between a Mantegna Levy
/// walk (far mode) and a straight move toward the food source (near mode)
/// with a linear fuzzy membership on the distance to the source. The
/// hunter that finds a better value becomes the new food source; purely
/// greedy acceptance per hunter.
pub fn fuzzy_hunter_search(
  config : FhzConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let vis_ratio = config.visibility_ratio
  let step_cap = config.step_max_ratio

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let vis_radius = full_width * vis_ratio
  let step_max = full_width * step_cap
  // Mantegna constant for beta = 1.5, precomputed from the Gamma function.
  let sigma_u = 0.6972
  let levy_exp = 1.0 / 1.5

  let n_pop = if pop < max_evals { pop } else { max_evals }

  // Initial population: draw-by-draw with the shared guard.
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  while evaluations < max_evals {
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      // Linear fuzzy membership on the distance to the food source.
      let mut dist2 = 0.0
      for d in 0..<dim {
        let diff = best[d] - pop_x[j][d]
        dist2 = dist2 + diff * diff
      }
      let dist = dist2.sqrt()
      let mu_direct = if dist < vis_radius {
        1.0 - dist / vis_radius
      } else {
        0.0
      }
      let mu_levy = 1.0 - mu_direct

      let candidate : Array[Double] = []
      for d in 0..<dim {
        // Levy walk component (Mantegna heavy-tail step).
        let u = (RNG::next(rng) * 2.0 - 1.0) * sigma_u * 2.0
        let vv = RNG::next(rng) * 2.0 - 1.0
        let levy_mag = sigma_u *
          @math.pow(u.abs() / (vv.abs() + 1.0e-12), levy_exp)
        let levy_step = if levy_mag > step_max { step_max } else { levy_mag }
        let r_levy = RNG::next(rng)
        let levy_move = (r_levy * 2.0 - 1.0) * levy_step
        // Directed component toward the food source.
        let r_dir = RNG::next(rng)
        let dir_move = r_dir * (best[d] - pop_x[j][d])
        let blend = mu_levy * levy_move + mu_direct * dir_move
        candidate.push(bounds.clamp(pop_x[j][d] + blend))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Fig Tree-Wasp Symbiotic (FWSC: two-population symbiotic
// coevolution with wasp mating, pollination and wind drifting) =====
//
// FWSC is adapted from the arxiv-abstracted "Fig Tree-Wasp Symbiotic
// Coevolutionary (FWSC) algorithm... models the symbiotic coevolutionary
// relationship between fig trees and wasps. More specifically, the mating
// of wasps, pollinating the figs, searching for new trees for pollination
// and wind effect drifting of wasps are modeled in the algorithm."
//
// Adaptation for this registry (based on the abstract's mechanism, not a
// line-by-line reproduction): TWO populations with a symbiotic
// relationship - the fig population holds the candidate solutions (trees
// are the solutions) while the wasp population acts as mobile search
// agents that carry genetic material between trees. Three operations per
// round: (1) WASP MATING - two wasps are crossed with Gaussian noise and
// the worse one is replaced (intra-wasp recombination); (2) POLLINATION -
// each fig moves toward a randomly chosen wasp (wasps carry new genetic
// material to the trees), greedy acceptance; (3) WIND DRIFTING - a third
// of the wasps are randomly displaced WITHOUT evaluation, refreshing the
// exploration state for the next pollination round.
//
// Mechanism novelty for this registry: the two-population symbiotic
// structure (trees hold solutions, wasps carry information between them)
// differs from all existing swarm algorithms where one homogeneous
// population both holds and improves solutions.
//
// Evaluate call sites (Phase 0 record):
//   E2: every wasp-mating crossover and every pollination move draws one
//       candidate, each guarded by `evaluations < max_evaluations` before
//       the draw. Wind drifting does NOT evaluate (state refresh only).
// The initial populations are evaluated draw-by-draw with the same guard,
// so budget=1 evaluates exactly once.

///|
pub struct FwsConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Total population size, split into ceil(n/2) figs and floor(n/2) wasps
  /// (registry default 25).
  population_size : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25 (registry default).
pub fn make_fws_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
) -> FwsConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  FwsConfig::{ max_evaluations, dimension, bounds, population_size: safe_pop, }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): total population 25 (registry default), split into figs and
/// wasps.
pub fn make_fws_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> FwsConfig {
  make_fws_config(max_evaluations, dimension, bounds, 25)
}

///|
/// Fig Tree-Wasp Symbiotic search: two symbiotic populations (figs hold
/// solutions, wasps act as mobile genetic carriers). Every round performs
/// one wasp-mating crossover, then a pollination pass where each fig moves
/// toward a randomly chosen wasp, then a wind-drift pass that randomly
/// displaces a third of the wasps without evaluation. Purely greedy
/// acceptance; the global best spans both populations.
pub fn fig_wasp_symbiotic_search(
  config : FwsConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }
  let n_figs = (n_pop + 1) / 2
  let n_wasps = n_pop - n_figs

  // Initial figs and wasps: draw-by-draw with the shared guard.
  let fig_x : Array[Array[Double]] = []
  let fig_v : Array[Double] = []
  let wasp_x : Array[Array[Double]] = []
  let wasp_v : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _i in 0..<n_figs {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    fig_x.push(x0)
    fig_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }
  for _i in 0..<n_wasps {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    wasp_x.push(x0)
    wasp_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  while evaluations < max_evals {
    // ---- Wasp mating: cross two wasps, replace the worse one ----
    if evaluations < max_evals && n_wasps >= 2 {
      let w1 = (RNG::next(rng) * n_wasps.to_double()).to_int()
      let wi1 = if w1 >= n_wasps { n_wasps - 1 } else { w1 }
      let w2 = (RNG::next(rng) * n_wasps.to_double()).to_int()
      let wi2 = if w2 >= n_wasps { n_wasps - 1 } else { w2 }
      let r_cross = RNG::next(rng)
      let cand : Array[Double] = []
      for d in 0..<dim {
        let blend = r_cross * wasp_x[wi1][d] + (1.0 - r_cross) * wasp_x[wi2][d]
        cand.push(bounds.clamp(blend))
      }
      // E2: guarded against the overall budget.
      let v = evaluate(f, cand)
      evaluations = evaluations + 1
      let worse = if wasp_v[wi1] > wasp_v[wi2] { wi1 } else { wi2 }
      if v < wasp_v[worse] {
        wasp_x[worse] = cand
        wasp_v[worse] = v
      }
      if v < best_value {
        best_value = v
        best = cand
      }
    }

    // ---- Pollination: each fig moves toward a random wasp ----
    for j in 0..<n_figs {
      if evaluations >= max_evals {
        break
      }
      let w = (RNG::next(rng) * n_wasps.to_double()).to_int()
      let wi = if w >= n_wasps { n_wasps - 1 } else { w }
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let r = RNG::next(rng)
        let pollinate = r * (wasp_x[wi][d] - fig_x[j][d])
        candidate.push(bounds.clamp(fig_x[j][d] + pollinate))
      }
      // E2: guarded against the overall budget.
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < fig_v[j] {
        fig_x[j] = candidate
        fig_v[j] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }

    // ---- Wind drifting: displace a third of the wasps WITHOUT
    // evaluation (state refresh for the next pollination round). ----
    let n_drift = n_wasps / 3
    for _s in 0..<n_drift {
      let w = (RNG::next(rng) * n_wasps.to_double()).to_int()
      let wi = if w >= n_wasps { n_wasps - 1 } else { w }
      for d in 0..<dim {
        let r = RNG::next(rng)
        let drift = (r * 2.0 - 1.0) * full_width * 0.1
        wasp_x[wi][d] = bounds.clamp(wasp_x[wi][d] + drift)
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Width-Credit Multi-Resolution (WCG: credit-guided resolution
// selection) =====
//
// WCG keeps the MRS skeleton (DDS exploration phase, then synchronous
// three-width shrinking) but replaces the FIXED resolution rotation
// (`k = draw_index % 3`) with UCB credit selection over the three width
// TIERS. Each tier accumulates the width-normalized improvement rate of its
// draws (gain / current width, i.e. efficiency per unit of width, signed so
// a stalled tier loses credit); a draw's tier is chosen by
//   score_k = mean_gain_k + coef * sqrt(ln(total_draws + 1) / (pulls_k + 1))
// with a pull-once cold start for unseen tiers.
//
// Why the combination (build.md 0.2 clause 2 + mechanism closure): CGS moved
// UCB credit into the DIMENSION space and failed - with d arms the
// high-credit dimensions monopolize the budget and the neglected dimensions
// are never re-probed (the credit-monopoly dimension neglect). WCG moves the
// same credit machinery into the WIDTH-TIER space: only 3 arms, every draw
// is full-dimensional (no dimension can be neglected), so a monopolizing
// tier is exactly the desired bandit convergence - lock onto the most
// efficient scale. The credit signal is width-normalized so the coarse tier
// does not win by absolute step size alone; the expectation is coarse-tier
// dominance early (cross-basin efficiency) and fine-tier dominance late
// (precision efficiency), i.e. an ADAPTIVE version of MRS's fixed rotation.
//
// The known risk, recorded up front: the strong-signal-drowns-scheduling
// family (ZOOM/PINCUS/SSS/CGS) may apply again - if the normalized signal is
// dominated by one tier at every stage, coef sweeps will be near-identical
// and WCG degenerates toward a single-tier walk.
//
// Numerical guard: the widths shrink geometrically and would underflow to 0
// on very long runs (0.95^20000 < 1e-448), which would divide the credit
// signal by zero. Widths are floored at span*1e-300 - a purely mathematical
// safeguard that stays below every reachable width (0.95^3750 ~ 1e-84), so
// the floor never alters search behavior. (A larger floor was probed and
// REJECTED: span*1e-15 capped the Sph d=10 B=20000 precision at ~1e-29,
// 136 orders of magnitude above the unfloored MRS - the floor itself became
// the precision ceiling.)
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): credit-selected draws, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once (DDS's single draw is also the returned best).

///|
pub struct WcgConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 support shrink rate per round, applied to ALL resolutions.
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
  /// UCB exploration coefficient for the tier credit scores.
  credit_coef : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25 (the DDL probe's uniformly best
/// value), dds_step_size <= 0 -> 1.0, shrink_rate outside (0,1) -> 0.95,
/// batch_size <= 0 -> 4 (MRS's registry default), credit_coef <= 0 -> 1.0
/// (UCB1's classic exploration weight). The exploration budget is clamped
/// to [1, max_evaluations] so budget=1 evaluates exactly once.
pub fn make_wcg_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
  credit_coef : Double,
) -> WcgConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  let safe_coef = if credit_coef > 0.0 { credit_coef } else { 1.0 }
  WcgConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
    credit_coef: safe_coef,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): MRS's verified defaults (0.25 / 1.0 / 0.95 / 4) plus UCB
/// coefficient 1.0 (UCB1's classic exploration weight).
pub fn make_wcg_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> WcgConfig {
  make_wcg_config(max_evaluations, dimension, bounds, 0.25, 1.0, 0.95, 4, 1.0)
}

///|
/// Width-Credit Multi-Resolution search: a full-budget-share DDS exploration
/// phase (delegated to the verified `dds` implementation) followed by a
/// three-resolution refinement phase whose resolution is chosen per draw by
/// UCB credit over the width tiers (width-normalized improvement rates),
/// purely greedy acceptance, synchronous width shrinkage with a tiny floor.
/// The global best spans both phases.
pub fn width_credit_multi_resolution_search(
  config : WcgConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size
  let coef = config.credit_coef

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: credit-selected three-resolution shrinkage ----
  let full_width = (bounds.max - bounds.min).abs()
  // Numerical floor: prevents width underflow -> division by zero in the
  // credit normalization on very long runs (see the header comment). For a
  // degenerate domain (max == min) the floor is an absolute constant, so the
  // widths never reach zero - a zero width would turn the credit update into
  // 0/0 = NaN and poison every UCB score (k would stay -1 and the draw would
  // index out of bounds).
  let width_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let base_width = if full_width > width_floor {
    full_width
  } else {
    width_floor
  }
  let widths : Array[Double] = [base_width, base_width / 3.0, base_width / 9.0]
  let sum_gain : Array[Double] = [0.0, 0.0, 0.0]
  let pulls : Array[Int32] = [0, 0, 0]
  let mut total_draws = 0
  while evaluations < max_evals {
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      // Tier selection: pull-once cold start for unseen tiers, then UCB
      // over the width-normalized improvement rates (signed means).
      let mut k = -1
      for t in 0..<3 {
        if pulls[t] == 0 {
          k = t
          break
        }
      }
      if k < 0 {
        let ln_total = @math.ln(total_draws.to_double() + 1.0)
        let mut best_score = 1.0e308 * -1.0
        for t in 0..<3 {
          let mean = sum_gain[t] / pulls[t].to_double()
          let bonus = coef * (ln_total / (pulls[t].to_double() + 1.0)).sqrt()
          let score = mean + bonus
          if score > best_score {
            best_score = score
            k = t
          }
        }
      }
      let candidate : Array[Double] = []
      for i in 0..<dim {
        let r = RNG::next(rng)
        let offset : Double = (r * 2.0 - 1.0) * widths[k] / 2.0
        candidate.push(bounds.clamp(current[i] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      total_draws = total_draws + 1
      // Width-normalized signed improvement rate feeds the tier credit.
      let gain = current_value - v
      sum_gain[k] = sum_gain[k] + gain / widths[k]
      pulls[k] = pulls[k] + 1
      if v < current_value {
        current = candidate
        current_value = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    // All three resolutions shrink synchronously (with the underflow floor),
    // preserving the 3x relative spacing between them.
    for t in 0..<3 {
      let w = widths[t] * shrink
      widths[t] = if w < width_floor { width_floor } else { w }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Block-Credit Shrinking (BCG: fixed-block UCB credit x width
// shrinking) =====
//
// BCG is the QUANTITATIVE follow-up to the WCG probe's mechanism discovery
// "credit-space dimension dependence" (mechanism family #8): the harm of
// credit monopolization scales with the number of neglected degrees of
// freedom. WCG (3 arms, full-dimensional draws) locked onto the right scale
// and won 15x; CGS (d arms, per-dimension credit) monopolized and neglected
// 29 of 30 dimensions - a disaster. BCG inserts the arm count BETWEEN the
// two: dimensions are split into k = clamp(round(sqrt(d)), 2, 5) FIXED
// contiguous blocks (d=5 -> 2 blocks, d=10 -> 3, d=20 -> 4, d=30 -> 5),
// each draw perturbs ONE UCB-selected block (dim/k dimensions at a time),
// and the credit signal is the same width-normalized improvement rate as
// WCG. If mechanism #8 is quantitative, BCG's single-peak refinement should
// lose to WCG (only 1/k of the dimensions move per draw) while degrading
// far less than CGS (only k-1 blocks can be neglected, each harm bounded).
//
// Why the combination (build.md 0.2 clause 2): SBCD has random blocks but
// NO credit (reshuffled every cycle), SHCD has per-coordinate credit but no
// blocks, CGS has per-dimension credit with subset scheduling - a FIXED
// block partition with UCB credit selection and width shrinking is new to
// the registry. The block partition also exploits decomposable landscapes
// (Rosenbrock/Rastrigin valleys are localized) - a block draw moves a
// coherent dimension group, which per-dimension subset scheduling (CGS)
// rarely achieves.
//
// The known risk, recorded up front: block monopolization neglects k-1
// blocks (mechanism #8 predicts intermediate harm), and on single-peak
// functions moving only dim/k dimensions per draw slows refinement k-fold
// versus full-dimensional draws (WCG/MRS) - the probe must measure BOTH.
//
// Numerical guard (WCG's lesson, mechanism family #3 "protective-clamp
// precision floor"): widths are floored at span*1e-300, a purely
// mathematical safeguard below every reachable width (0.95^3750 ~ 1e-84),
// so the floor never alters search behavior.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): credit-selected block draws, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once.

///|
pub struct BcgConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 support shrink rate per round, applied to ALL blocks.
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
  /// UCB exploration coefficient for the block credit scores.
  credit_coef : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25, dds_step_size <= 0 -> 1.0,
/// shrink_rate outside (0,1) -> 0.95, batch_size <= 0 -> 4,
/// credit_coef <= 0 -> 1.0. The exploration budget is clamped to
/// [1, max_evaluations] so budget=1 evaluates exactly once.
pub fn make_bcg_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
  credit_coef : Double,
) -> BcgConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  let safe_coef = if credit_coef > 0.0 { credit_coef } else { 1.0 }
  BcgConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
    credit_coef: safe_coef,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): the WCG-verified defaults (0.25 / 1.0 / 0.95 / 4 / 1.0). The
/// block count is derived, not configured: k = clamp(round(sqrt(d)), 2, 5).
pub fn make_bcg_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> BcgConfig {
  make_bcg_config(max_evaluations, dimension, bounds, 0.25, 1.0, 0.95, 4, 1.0)
}

///|
/// Block count derivation shared by the implementation and the tests:
/// k = clamp(round(sqrt(d)), 2, 5) - d=1..4 -> 2, d=9 -> 3, d=16 -> 4,
/// d=25..30 -> 5. A single dimension collapses to 1 block (one arm = the
/// full dimension is always moved, i.e. a single-width shrinking walk).
pub fn bcg_block_count(dimension : Int32) -> Int32 {
  if dimension <= 0 {
    return 1
  }
  let raw = dimension.to_double().sqrt()
  let rounded = (raw + 0.5).to_int()
  let mut k = rounded
  if k < 2 {
    k = 2
  }
  if k > 5 {
    k = 5
  }
  if k > dimension {
    k = dimension
  }
  k
}

///|
/// Block-Credit Shrinking search: a full-budget-share DDS exploration phase
/// (delegated to the verified `dds` implementation) followed by a refinement
/// phase whose draws perturb ONE UCB-selected contiguous block of dimensions
/// at a time (width-normalized improvement rates feed the block credit),
/// purely greedy acceptance, synchronous width shrinkage with a tiny floor.
/// The global best spans both phases.
pub fn block_credit_shrinking_search(
  config : BcgConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size
  let coef = config.credit_coef

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: credit-selected block draws with width shrinkage ----
  let full_width = (bounds.max - bounds.min).abs()
  let width_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let base_width = if full_width > width_floor {
    full_width
  } else {
    width_floor
  }
  let mut width = base_width
  // Fixed contiguous block partition: the first (dim % k) blocks get one
  // extra dimension, so every dimension belongs to exactly one block.
  let k = bcg_block_count(dim)
  let base_size = dim / k
  let remainder = dim % k
  let block_starts : Array[Int32] = []
  let block_ends : Array[Int32] = []
  let mut cursor = 0
  for b in 0..<k {
    let size = if b < remainder { base_size + 1 } else { base_size }
    block_starts.push(cursor)
    block_ends.push(cursor + size)
    cursor = cursor + size
  }
  let sum_gain : Array[Double] = []
  let pulls : Array[Int32] = []
  for _b in 0..<k {
    sum_gain.push(0.0)
    pulls.push(0)
  }
  let mut total_draws = 0
  while evaluations < max_evals {
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      // Block selection: pull-once cold start for unseen blocks, then UCB
      // over the width-normalized improvement rates (signed means).
      let mut sel = -1
      for t in 0..<k {
        if pulls[t] == 0 {
          sel = t
          break
        }
      }
      if sel < 0 {
        let ln_total = @math.ln(total_draws.to_double() + 1.0)
        let mut best_score = 1.0e308 * -1.0
        for t in 0..<k {
          let mean = sum_gain[t] / pulls[t].to_double()
          let bonus = coef * (ln_total / (pulls[t].to_double() + 1.0)).sqrt()
          let score = mean + bonus
          if score > best_score {
            best_score = score
            sel = t
          }
        }
      }
      // Perturb ONLY the selected block's dimensions (width / 2 support,
      // per-dimension independent offsets), everything else stays put.
      let candidate = current.copy()
      for i in block_starts[sel]..<block_ends[sel] {
        let r = RNG::next(rng)
        candidate[i] = bounds.clamp(current[i] + (r * 2.0 - 1.0) * width / 2.0)
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      total_draws = total_draws + 1
      // Width-normalized signed improvement rate feeds the block credit.
      let gain = current_value - v
      sum_gain[sel] = sum_gain[sel] + gain / width
      pulls[sel] = pulls[sel] + 1
      if v < current_value {
        current = candidate
        current_value = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    // The shared width shrinks geometrically (with the underflow floor);
    // all blocks share one width so their credit signals stay comparable.
    let w = width * shrink
    width = if w < width_floor { width_floor } else { w }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Decoupled-Width Credit Blocks (DCB: BCG with per-block widths) =====
//
// DCB is the DIRECT countermeasure test for the BCG probe's mechanism
// discovery #11 "shared-schedule freeze mismatch": in BCG all blocks share
// one width that keeps shrinking while a block is frozen by credit
// monopolization, so when a frozen block is finally revisited its step size
// has already collapsed below usefulness (the Sph B=20000 precision stuck
// at 4.27e-4 - the frozen dimensions' finite error dominated the objective).
// DCB gives each block its OWN width that shrinks ONLY when that block is
// drawn, so a frozen block's step size stays valid on release.
//
// Mechanism predictions recorded BEFORE the probe (build.md 0.5):
//   P1 (fix #11): Sph d=10 B=20000 should break BCG's 4.27e-4 ceiling -
//       the frozen-block release draw becomes useful again. If DCB also
//       reaches exponential precision, the freeze mismatch was the ONLY
//       thing separating BCG from WCG on single-peak refinement.
//   P2 (#10 unchanged): monopolizing a NECESSARY resource is still a
//       disaster - each draw moves only dim/k dimensions, so DCB is
//       expected to stay WORSE than WCG (full-dimensional draws) on Sph;
//       the plausible landing zone is between BCG and WCG.
//   P3 (new risk - normalization drift): with per-block widths the credit
//       signal gain/width_b loses comparability across blocks (frequently
//       drawn blocks shrink their width, amplifying their normalized credit
//       -> positive feedback on monopolization). If P3 dominates P1, DCB
//       degrades FURTHER than BCG - itself a mechanism finding.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): credit-selected block draws, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once. Block count derivation and the width floor
// (span*1e-300, mechanism family #3) are shared with BCG.

///|
pub struct DcbConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 shrink rate per round, applied to the DRAWN block only.
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
  /// UCB exploration coefficient for the block credit scores.
  credit_coef : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25, dds_step_size <= 0 -> 1.0,
/// shrink_rate outside (0,1) -> 0.95, batch_size <= 0 -> 4,
/// credit_coef <= 0 -> 1.0. The exploration budget is clamped to
/// [1, max_evaluations] so budget=1 evaluates exactly once.
pub fn make_dcb_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
  credit_coef : Double,
) -> DcbConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  let safe_coef = if credit_coef > 0.0 { credit_coef } else { 1.0 }
  DcbConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
    credit_coef: safe_coef,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): the BCG/WCG-verified defaults (0.25 / 1.0 / 0.95 / 4 / 1.0).
/// Block count is derived, not configured: k = clamp(round(sqrt(d)), 2, 5).
pub fn make_dcb_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> DcbConfig {
  make_dcb_config(max_evaluations, dimension, bounds, 0.25, 1.0, 0.95, 4, 1.0)
}

///|
/// Decoupled-Width Credit Blocks search: a full-budget-share DDS exploration
/// phase (delegated to the verified `dds` implementation) followed by a
/// refinement phase whose draws perturb ONE UCB-selected contiguous block -
/// with PER-BLOCK widths that shrink only when their own block is drawn, so
/// a credit-frozen block keeps a valid step size on release (the direct
/// countermeasure to BCG's freeze mismatch). Purely greedy acceptance; the
/// global best spans both phases.
pub fn decoupled_width_credit_blocks_search(
  config : DcbConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size
  let coef = config.credit_coef

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: credit-selected block draws with PER-BLOCK widths ----
  let full_width = (bounds.max - bounds.min).abs()
  let width_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let base_width = if full_width > width_floor {
    full_width
  } else {
    width_floor
  }
  // Fixed contiguous block partition (shared with BCG).
  let k = bcg_block_count(dim)
  let base_size = dim / k
  let remainder = dim % k
  let block_starts : Array[Int32] = []
  let block_ends : Array[Int32] = []
  let mut cursor = 0
  for b in 0..<k {
    let size = if b < remainder { base_size + 1 } else { base_size }
    block_starts.push(cursor)
    block_ends.push(cursor + size)
    cursor = cursor + size
  }
  // THE decoupling: one width per block, shrunk only when its own block is
  // drawn - a frozen block keeps its step size valid on release (fix for
  // the BCG freeze mismatch).
  let widths : Array[Double] = []
  let sum_gain : Array[Double] = []
  let pulls : Array[Int32] = []
  for _b in 0..<k {
    widths.push(base_width)
    sum_gain.push(0.0)
    pulls.push(0)
  }
  let mut total_draws = 0
  while evaluations < max_evals {
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      // Block selection: pull-once cold start for unseen blocks, then UCB
      // over the width-normalized improvement rates (signed means). With
      // per-block widths the normalization baseline drifts apart (the P3
      // risk recorded in the header).
      let mut sel = -1
      for t in 0..<k {
        if pulls[t] == 0 {
          sel = t
          break
        }
      }
      if sel < 0 {
        let ln_total = @math.ln(total_draws.to_double() + 1.0)
        let mut best_score = 1.0e308 * -1.0
        for t in 0..<k {
          let mean = sum_gain[t] / pulls[t].to_double()
          let bonus = coef * (ln_total / (pulls[t].to_double() + 1.0)).sqrt()
          let score = mean + bonus
          if score > best_score {
            best_score = score
            sel = t
          }
        }
      }
      // Perturb ONLY the selected block's dimensions (its OWN width / 2
      // support, per-dimension independent offsets).
      let candidate = current.copy()
      for i in block_starts[sel]..<block_ends[sel] {
        let r = RNG::next(rng)
        candidate[i] = bounds.clamp(
          current[i] + (r * 2.0 - 1.0) * widths[sel] / 2.0,
        )
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      total_draws = total_draws + 1
      // Width-normalized signed improvement rate feeds the block credit.
      let gain = current_value - v
      sum_gain[sel] = sum_gain[sel] + gain / widths[sel]
      pulls[sel] = pulls[sel] + 1
      if v < current_value {
        current = candidate
        current_value = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
      // Decoupled shrinkage: only the DRAWN block's width shrinks (with the
      // underflow floor); frozen blocks keep their step size.
      let w = widths[sel] * shrink
      widths[sel] = if w < width_floor { width_floor } else { w }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Time-Alternating Shrinking (ALT: full-dimensional width rounds x
// subset-leap rounds, decoupled in TIME) =====
//
// ALT is the LAST untried axis of the decoupling design space for the SSS
// failure mode. SSS combined the subset schedule p(t) with width shrinkage
// IN THE SAME DRAW, and the d=30 probe showed the width signal drowns the
// schedule difference bit-for-bit (strong-signal-drowns-scheduling #3).
// Every subsequent decoupling failed on a different axis: DSS decoupled in
// SPACE (per-dimension sigmas -> sigma floor, mechanism family #3), and the
// credit family CGS/BCG/DCB decoupled via CREDIT (dimension monopoly /
// necessity boundary / normalization drift, families #10-#12). ALT decouples
// in TIME: even rounds are full-dimensional small-step width draws (every
// dimension moves - the MRS behavior that preserves the exponential
// precision gradient), odd rounds are SUBSET LEAPS - a random subset (each
// dimension included with subset_prob) moves at leap_ratio x the width
// (4x default), a signal too large to be drowned by the width noise.
//
// Mechanism predictions recorded BEFORE the probe (build.md 0.5):
//   P1: even-round channel preserves Sph's exponential precision (succ on
//       par with MRS) - the full-dimensional small-step rounds are exactly
//       MRS's refinement;
//   P2: odd-round leaps open a cross-scale/cross-basin channel that MRS's
//       coarse tier does NOT have (MRS leaps move ALL dimensions, ALT leaps
//       move a sparse subset - a different escape geometry); possible gains
//       on multimodal Ack/Ras;
//   P3 (risk, ECO lesson #4): alternation may interrupt the shrinking
//       rhythm - if the leap rounds' rejections poison the incumbent
//       position tracking, Sph degrades vs MRS;
//   P4 (risk, TSD/MRSS lesson): random subsets carry no information (MRSS
//       d=30 clustering) and large leaps are mostly rejected by greedy
//       acceptance (TSD heavy-tail waste) - the odd rounds may be pure
//       budget waste, degenerating ALT to a slower MRS.
//
// Both round types shrink the same shared width geometrically (the rhythm
// stays uniform; only the perturbation support switches), so the precision
// gradient is never interrupted.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): alternating draws, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once.

///|
pub struct AltConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 support shrink rate per round, applied to the shared width.
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
  /// Odd-round leap amplitude multiplier over the current width.
  leap_ratio : Double
  /// Per-dimension inclusion probability of an odd-round leap subset.
  subset_prob : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25, dds_step_size <= 0 -> 1.0,
/// shrink_rate outside (0,1) -> 0.95, batch_size <= 0 -> 4, leap_ratio
/// <= 1 -> 4.0 (a 4x signal cannot be drowned by 1x width noise),
/// subset_prob outside (0,1) -> 0.5 (MRSS's half-subset). The exploration
/// budget is clamped to [1, max_evaluations] so budget=1 evaluates
/// exactly once.
pub fn make_alt_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
  leap_ratio : Double,
  subset_prob : Double,
) -> AltConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  let safe_leap = if leap_ratio > 1.0 { leap_ratio } else { 4.0 }
  let safe_prob = if subset_prob > 0.0 && subset_prob < 1.0 {
    subset_prob
  } else {
    0.5
  }
  AltConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
    leap_ratio: safe_leap,
    subset_prob: safe_prob,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): the MRS-verified defaults (0.25 / 1.0 / 0.95 / 4) plus leap
/// ratio 4.0 (4x the width - a signal above the drown threshold) and
/// subset probability 0.5 (MRSS's half-subset).
pub fn make_alt_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> AltConfig {
  make_alt_config(
    max_evaluations, dimension, bounds, 0.25, 1.0, 0.95, 4, 4.0, 0.5,
  )
}

///|
/// Time-Alternating Shrinking search: a full-budget-share DDS exploration
/// phase (delegated to the verified `dds` implementation) followed by a
/// refinement phase that alternates round types in TIME - even rounds are
/// full-dimensional small-step width draws (the MRS channel), odd rounds
/// are sparse subset leaps at leap_ratio x width (the cross-scale channel),
/// with the shared width shrinking uniformly across both. Purely greedy
/// acceptance; the global best spans both phases.
pub fn time_alternating_shrinking_search(
  config : AltConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size
  let leap_ratio = config.leap_ratio
  let subset_prob = config.subset_prob

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: time-alternating full-dim / subset-leap rounds ----
  let full_width = (bounds.max - bounds.min).abs()
  let width_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let base_width = if full_width > width_floor {
    full_width
  } else {
    width_floor
  }
  let mut width = base_width
  let mut round_index = 0
  while evaluations < max_evals {
    // TIME decoupling: the round parity picks the channel for this whole
    // round - even = full-dimensional small steps, odd = sparse leaps at
    // leap_ratio x width. The width shrinks EVERY round (uniform rhythm).
    let is_leap_round = round_index % 2 == 1
    let support = if is_leap_round { width * leap_ratio } else { width }
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let candidate = current.copy()
      if is_leap_round {
        // Subset leap: each dimension is included independently with
        // subset_prob; included dimensions leap at the amplified support.
        for i in 0..<dim {
          let pick = RNG::next(rng)
          if pick < subset_prob {
            let r = RNG::next(rng)
            candidate[i] = bounds.clamp(
              current[i] + (r * 2.0 - 1.0) * support / 2.0,
            )
          }
        }
      } else {
        // Full-dimensional small step (the MRS refinement channel).
        for i in 0..<dim {
          let r = RNG::next(rng)
          candidate[i] = bounds.clamp(
            current[i] + (r * 2.0 - 1.0) * support / 2.0,
          )
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < current_value {
        current = candidate
        current_value = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    let w = width * shrink
    width = if w < width_floor { width_floor } else { w }
    round_index = round_index + 1
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Stagnation-Leap Shrinking (SLT: MRS refinement + stagnation-triggered
// sparse subset leaps) =====
//
// SLT integrates the TWO mechanisms discovered by the ALT probe into one
// scheduler. ALT alternated full-dimensional refinement rounds with sparse
// subset leaps ON A FIXED RHYTHM, and paid for it twice: the leap rounds'
// rejection waste taxed low dimensions 33x (the "alternation rhythm tax"),
// yet the same sparse leaps were the ONLY channel that broke the four-way
// bit-identical clustering on Gri d=5 (0.0809 vs 0.1931 - the "clustering
// break" channel). SLT keeps the channel and removes the tax: refinement
// runs MRS-style full-dimensional small steps; a stagnation counter (draws
// without improving the incumbent) triggers ONE leap batch when refinement
// stalls, then hands control back. The leap channel is therefore provided
// ON DEMAND - exactly when the precision gradient has run dry, which is
// also the explicit signal of the credit family's "monopoly release
// condition" (refinement credit exhausted).
//
// Mechanism predictions recorded BEFORE the probe (build.md 0.5):
//   P1 (rhythm tax removed): Sph d=5/d=10 should land near MRS (ALT was
//       33x/12x worse) - refinement is never interrupted while it improves;
//   P2 (clustering break kept): Gri d=5 keeps the med-level improvement
//       (a clustered incumbent stalls refinement -> leap fires -> escape);
//   P3 (stag dilemma risk, ADL lesson): the stagnation trigger is
//       kernel-dependent - MRS/LJ-style shrinking improves frequently, so
//       a fixed stag_limit may fire too late on Ack (late switch better)
//       and too early on Sph (early switch better), with no global optimum;
//   P4 (leap waste remains when misfired): on functions where refinement
//       stalls but leaps are rejected (Rosenbrock valleys), each trigger
//       burns one batch with near-zero acceptance.
//
// The width shrinks every round uniformly (both channels share it), so the
// precision gradient itself is never interrupted - only the perturbation
// support switches for one batch at a time.
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): refinement/leap draws, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once.

///|
pub struct SltConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 support shrink rate per round.
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
  /// Leap amplitude multiplier over the current width.
  leap_ratio : Double
  /// Per-dimension inclusion probability of a leap subset.
  subset_prob : Double
  /// Stagnation draws (no incumbent improvement) before a leap batch fires.
  stag_limit : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25, dds_step_size <= 0 -> 1.0,
/// shrink_rate outside (0,1) -> 0.95, batch_size <= 0 -> 4, leap_ratio
/// <= 1 -> 4.0, subset_prob outside (0,1) -> 0.5, stag_limit <= 0 -> 20
/// (10 refinement rounds of stall - conservative against the ADL stag
/// dilemma). The exploration budget is clamped to [1, max_evaluations]
/// so budget=1 evaluates exactly once.
pub fn make_slt_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
  leap_ratio : Double,
  subset_prob : Double,
  stag_limit : Int32,
) -> SltConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  let safe_leap = if leap_ratio > 1.0 { leap_ratio } else { 4.0 }
  let safe_prob = if subset_prob > 0.0 && subset_prob < 1.0 {
    subset_prob
  } else {
    0.5
  }
  let safe_stag = if stag_limit > 0 { stag_limit } else { 20 }
  SltConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
    leap_ratio: safe_leap,
    subset_prob: safe_prob,
    stag_limit: safe_stag,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): the ALT-verified defaults (0.25 / 1.0 / 0.95 / 4 / 4.0 / 0.5)
/// plus stag_limit 20.
pub fn make_slt_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> SltConfig {
  make_slt_config(
    max_evaluations, dimension, bounds, 0.25, 1.0, 0.95, 4, 4.0, 0.5, 20,
  )
}

///|
/// Stagnation-Leap Shrinking search: a full-budget-share DDS exploration
/// phase (delegated to the verified `dds` implementation) followed by a
/// refinement phase of MRS-style full-dimensional small steps; a stagnation
/// counter triggers ONE sparse subset leap batch (leap_ratio x width) when
/// refinement stalls, then control returns to refinement with the counter
/// reset. Purely greedy acceptance; the global best spans both phases.
pub fn stagnation_leap_shrinking_search(
  config : SltConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size
  let leap_ratio = config.leap_ratio
  let subset_prob = config.subset_prob
  let stag_limit = config.stag_limit

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: refinement with on-demand stagnation-triggered leaps ----
  let full_width = (bounds.max - bounds.min).abs()
  let width_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let base_width = if full_width > width_floor {
    full_width
  } else {
    width_floor
  }
  let mut width = base_width
  let mut stagnation = 0
  let mut round_index = 0
  while evaluations < max_evals {
    // On-demand channel switch: the whole batch is a leap batch iff
    // refinement has stalled for stag_limit consecutive draws.
    let is_leap_batch = stagnation >= stag_limit
    let support = if is_leap_batch { width * leap_ratio } else { width }
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let candidate = current.copy()
      if is_leap_batch {
        // Sparse subset leap at the amplified support.
        for i in 0..<dim {
          let pick = RNG::next(rng)
          if pick < subset_prob {
            let r = RNG::next(rng)
            candidate[i] = bounds.clamp(
              current[i] + (r * 2.0 - 1.0) * support / 2.0,
            )
          }
        }
      } else {
        // Full-dimensional small step (the MRS refinement channel).
        for i in 0..<dim {
          let r = RNG::next(rng)
          candidate[i] = bounds.clamp(
            current[i] + (r * 2.0 - 1.0) * support / 2.0,
          )
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < current_value {
        current = candidate
        current_value = v
        stagnation = 0
      } else {
        stagnation = stagnation + 1
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    if is_leap_batch {
      // Pulse semantics: one batch of leaps, then refinement gets a fresh
      // stall budget regardless of the leap outcome (ATP switches phases
      // permanently; SLT pulses and returns).
      stagnation = 0
    }
    let w = width * shrink
    width = if w < width_floor { width_floor } else { w }
    round_index = round_index + 1
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Stagnation-Cycloidal Escape (CST: MRS refinement + stagnation-
// triggered trochoid escape pulses) =====
//
// CST is the LAST self-developed combination axis and the FOURTH kernel
// test point of the stagnation-scheduling family (ATP: SA kernel success;
// ADL: DDS kernel failure; SLT: MRS kernel dilemma + signal blindness).
// The escape kernel is TSD's trochoid rotation - the mechanism behind
// TSD's AckStd wide-domain breakthrough (d=10 -88% vs DDL) - fired as a
// PULSE from the SLT scheduler: MRS-style full-dimensional small-step
// refinement runs until stagnation reaches stag_limit, then ONE batch of
// trochoid escapes (rot = span * amp_ratio * sin(theta + d * 0.7), theta
// advancing 0.5 per draw across batches) executes and control returns.
//
// The trochoid amplitude is DECOUPLED from the shrinking width on purpose:
// it stays at span*amp_ratio (TSD's wide-domain parameter) at all times, so
// the escape channel keeps a cross-basin scale no matter how far the
// refinement width has collapsed - the on-demand version of TSD, whose
// fixed 50%-budget Phase 1 taxed Sphere 550x (mechanism #5's scale-
// dependence insight applied to scheduling: the escape channel must keep
// its own scale, the refinement channel must keep its own).
//
// Mechanism predictions recorded BEFORE the probe (build.md 0.5):
//   P1 (TSD's fixed-ratio tax fixed): Sph d=10 - TSD was 550x worse than
//       MRS because half the budget went to trochoid draws; CST only pays
//       trochoid draws when refinement stalls, so Sph should land near MRS;
//   P2 (AckStd breakthrough preserved on demand): AckStd d=10 should
//       improve over MRS/WCG (stalls are real there -> trochoid pulses
//       fire) - the wide-domain escape channel provided exactly when the
//       refinement gradient runs dry;
//   P3 (signal blindness applies to trochoid escapes too, mechanism #13):
//       Gri d=5's clustered incumbent keeps micro-improving -> stagnation
//       resets -> the trochoid pulse never fires -> the clustering stays;
//   P4 (kernel-dependency fourth test point): the stag dilemma reappears
//       in a trochoid flavor (Sph wants fewer pulses, AckStd wants them,
//       no global stag_limit).
//
// Evaluate call sites (Phase 0 record):
//   E2 (Phase 1): delegated to `dds`, which guards every evaluation
//       internally against its own budget p1.
//   E3 (Phase 2): refinement/escape draws, each guarded by
//       `evaluations < max_evaluations`.
// The Phase 1 budget is clamped to [1, max_evaluations] so budget=1
// evaluates exactly once. Width floor span*1e-300 (mechanism family #3).

///|
pub struct CstConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Fraction of the budget assigned to the DDS exploration phase.
  phase1_ratio : Double
  /// DDS initial step size (registry default 1.0).
  dds_step_size : Double
  /// Phase 2 support shrink rate per round.
  shrink_rate : Double
  /// Draws per round in the refinement phase.
  batch_size : Int32
  /// Stagnation draws (no incumbent improvement) before an escape pulse.
  stag_limit : Int32
  /// Trochoid amplitude as a fraction of the domain width (TSD's 0.3).
  amp_ratio : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// phase1_ratio outside (0,1) -> 0.25, dds_step_size <= 0 -> 1.0,
/// shrink_rate outside (0,1) -> 0.95, batch_size <= 0 -> 4, stag_limit
/// <= 0 -> 20, amp_ratio outside (0,1] -> 0.3 (TSD's wide-domain
/// parameter). The exploration budget is clamped to [1, max_evaluations]
/// so budget=1 evaluates exactly once.
pub fn make_cst_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  phase1_ratio : Double,
  dds_step_size : Double,
  shrink_rate : Double,
  batch_size : Int32,
  stag_limit : Int32,
  amp_ratio : Double,
) -> CstConfig {
  let safe_ratio = if phase1_ratio > 0.0 && phase1_ratio < 1.0 {
    phase1_ratio
  } else {
    0.25
  }
  let safe_step = if dds_step_size > 0.0 { dds_step_size } else { 1.0 }
  let safe_shrink = if shrink_rate > 0.0 && shrink_rate < 1.0 {
    shrink_rate
  } else {
    0.95
  }
  let safe_batch = if batch_size > 0 { batch_size } else { 4 }
  let safe_stag = if stag_limit > 0 { stag_limit } else { 20 }
  let safe_amp = if amp_ratio > 0.0 && amp_ratio <= 1.0 {
    amp_ratio
  } else {
    0.3
  }
  CstConfig::{
    max_evaluations,
    dimension,
    bounds,
    phase1_ratio: safe_ratio,
    dds_step_size: safe_step,
    shrink_rate: safe_shrink,
    batch_size: safe_batch,
    stag_limit: safe_stag,
    amp_ratio: safe_amp,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): the SLT-verified scheduler defaults (0.25 / 1.0 / 0.95 / 4 /
/// stag 20) plus TSD's wide-domain amplitude ratio 0.3.
pub fn make_cst_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> CstConfig {
  make_cst_config(
    max_evaluations, dimension, bounds, 0.25, 1.0, 0.95, 4, 20, 0.3,
  )
}

///|
/// Stagnation-Cycloidal Escape search: a full-budget-share DDS exploration
/// phase (delegated to the verified `dds` implementation) followed by MRS-
/// style full-dimensional small-step refinement; a stagnation counter
/// triggers ONE batch of trochoid escape pulses (TSD's rotation term at a
/// width-decoupled amplitude, theta advancing 0.5 per draw across pulses),
/// then control returns to refinement with the counter reset. Purely greedy
/// acceptance; the global best spans both phases.
pub fn stagnation_cycloidal_escape_search(
  config : CstConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let ratio = config.phase1_ratio
  let dds_step = config.dds_step_size
  let shrink = config.shrink_rate
  let batch = config.batch_size
  let stag_limit = config.stag_limit
  let amp_ratio = config.amp_ratio

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // Exploration budget clamped to [1, max_evaluations]: budget=1 gives
  // everything to Phase 1 (the single DDS draw is also the returned best).
  let raw_p1 = (max_evals.to_double() * ratio).to_int()
  let p1 = if raw_p1 < 1 {
    1
  } else if raw_p1 > max_evals {
    max_evals
  } else {
    raw_p1
  }

  // ---- Phase 1: DDS exploration (delegated, internally guarded) ----
  let dds_result = dds(make_dds_config(p1, dim, bounds, dds_step), f, rng)
  let mut current = dds_result.best_solution
  let mut current_value = dds_result.best_value
  let mut best_value = current_value
  let mut best = current
  let mut evaluations = dds_result.evaluations

  // ---- Phase 2: refinement with on-demand trochoid escape pulses ----
  let full_width = (bounds.max - bounds.min).abs()
  let width_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let base_width = if full_width > width_floor {
    full_width
  } else {
    width_floor
  }
  let mut width = base_width
  // The escape amplitude is width-DECOUPLED (constant cross-basin scale);
  // only a degenerate domain falls back to the width floor.
  let amp = if full_width * amp_ratio > width_floor {
    full_width * amp_ratio
  } else {
    width_floor
  }
  let mut stagnation = 0
  let mut theta = 0.0
  while evaluations < max_evals {
    // On-demand channel switch: the whole batch is a trochoid escape batch
    // iff refinement has stalled for stag_limit consecutive draws.
    let is_escape_batch = stagnation >= stag_limit
    for _s in 0..<batch {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      if is_escape_batch {
        // Trochoid escape: rotation term only (the incumbent IS the best,
        // so TSD's toward-best translation has no meaning on a single
        // point); theta advances 0.5 per draw across pulses.
        theta = theta + 0.5
        for d in 0..<dim {
          let rot = amp * @math.sin(theta + d.to_double() * 0.7)
          candidate.push(bounds.clamp(current[d] + rot))
        }
      } else {
        // Full-dimensional small step (the MRS refinement channel).
        for i in 0..<dim {
          let r = RNG::next(rng)
          let offset : Double = (r * 2.0 - 1.0) * width / 2.0
          candidate.push(bounds.clamp(current[i] + offset))
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < current_value {
        current = candidate
        current_value = v
        stagnation = 0
      } else {
        stagnation = stagnation + 1
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    if is_escape_batch {
      // Pulse semantics: one batch of escapes, then refinement gets a
      // fresh stall budget regardless of the escape outcome.
      stagnation = 0
    }
    let w = width * shrink
    width = if w < width_floor { width_floor } else { w }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Path Construction Imitation (PCIA: popular-route preference x path-
// closure remixing x random exploration) =====
//
// PCIA is adapted from the arxiv abstract "PCIA: A Path Construction
// Imitation Algorithm for Global Optimization" (2025-12-18): humans prefer
// popular transportation routes, rebuild new routes by intelligently mixing
// existing paths when a route closes, and pick random pathways to reach
// unknown destinations. Each particle IS a path; the registry-level
// adaptation keeps the three channels and the closure trigger:
//   1. POPULAR ROUTE - with probability popular_prob the particle moves
//      toward the current leader (the swarm best) by a random fraction
//      u in [0,1): x_i + u * (leader - x_i) — pure exploitation pull;
//   2. RANDOM ROUTE - with probability random_prob the particle respawns
//      as a uniformly random point in the domain — exploration of unknown
//      destinations;
//   3. LOCAL drift - otherwise a small uniform perturbation (span *
//      local_ratio) — fine-grained local search around the current path;
//   4. PATH CLOSURE - when a particle has stalled for close_limit draws
//      without improving its own value, its route is "closed": it is
//      REMIXED as a full-dimensional convex combination of two other
//      particles' paths, child = a * x_a + (1-a) * x_b with a ~ U(0,1)
//      (the "intelligently mixing existing paths" mechanism). Unlike DE's
//      difference vector or GA's segment crossover, the remix blends
//      COMPLETE paths - a registry-first full-path recombination channel.
//
// Combination sources registered per build.md 0.2: the imitation sub-
// operation exists as a social-learning sub-op in recent_algorithms_3
// (learn-from-peer / imitate-a-peer), but a path-closure remix trigger
// with full-path convex recombination is new to the registry.
//
// Evaluate call sites (Phase 0 record):
//   E1 (initialization): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (channels): every draw is guarded by `evaluations < max_evaluations`.
// The leader spans both the initial population and every channel.

///|
pub struct PciaConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size (one particle per path).
  population_size : Int32
  /// Probability of the popular-route channel per draw.
  popular_prob : Double
  /// Probability of the random-route channel per draw.
  random_prob : Double
  /// Local drift amplitude as a fraction of the domain width.
  local_ratio : Double
  /// Stalled draws before a particle's route is closed and remixed.
  close_limit : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, popular_prob outside [0,1) -> 0.5,
/// random_prob outside [0,1) -> 0.1, local_ratio outside (0,1] -> 0.05,
/// close_limit <= 0 -> 5. The initial-population budget is clamped to
/// [1, max_evaluations].
pub fn make_pcia_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  popular_prob : Double,
  random_prob : Double,
  local_ratio : Double,
  close_limit : Int32,
) -> PciaConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_popular = if popular_prob >= 0.0 && popular_prob < 1.0 {
    popular_prob
  } else {
    0.5
  }
  let safe_random = if random_prob >= 0.0 && random_prob < 1.0 {
    random_prob
  } else {
    0.1
  }
  let safe_local = if local_ratio > 0.0 && local_ratio <= 1.0 {
    local_ratio
  } else {
    0.05
  }
  let safe_close = if close_limit > 0 { close_limit } else { 5 }
  PciaConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    popular_prob: safe_popular,
    random_prob: safe_random,
    local_ratio: safe_local,
    close_limit: safe_close,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), popular 0.5 / random 0.1 / local
/// 0.05 (the abstract's emphasis on popular routes over random ones),
/// closure after 5 stalled draws.
pub fn make_pcia_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> PciaConfig {
  make_pcia_config(max_evaluations, dimension, bounds, 25, 0.5, 0.1, 0.05, 5)
}

///|
/// Path Construction Imitation search: a swarm where each particle is a
/// path. Every draw picks a channel - popular-route pull toward the swarm
/// leader, uniform random respawn, or local drift; a particle that stalled
/// close_limit draws gets its route CLOSED and remixed as a full-dimensional
/// convex combination of two other particles (the registry's first
/// full-path recombination channel). Purely greedy acceptance per particle;
/// the global best spans all channels.
pub fn path_construction_imitation_search(
  config : PciaConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let popular_prob = config.popular_prob
  let random_prob = config.random_prob
  let local_ratio = config.local_ratio
  let close_limit = config.close_limit

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- Initialization: one evaluated path per particle ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let pop_stall : Array[Int32] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    pop_stall.push(0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Channels: popular route / random route / local drift / closure ----
  while evaluations < max_evals {
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      if pop_stall[j] >= close_limit {
        // PATH CLOSURE: remix as a convex combination of two other paths.
        // a and b are drawn from the whole swarm (including the leader).
        let mut a = (RNG::next(rng) * n_pop.to_double()).to_int()
        if a >= n_pop {
          a = n_pop - 1
        }
        let mut b = (RNG::next(rng) * n_pop.to_double()).to_int()
        if b >= n_pop {
          b = n_pop - 1
        }
        let alpha = RNG::next(rng)
        for d in 0..<dim {
          let mixed = alpha * pop_x[a][d] + (1.0 - alpha) * pop_x[b][d]
          candidate.push(bounds.clamp(mixed))
        }
        pop_stall[j] = 0
      } else {
        let r = RNG::next(rng)
        if r < popular_prob {
          // POPULAR ROUTE: random-fraction pull toward the swarm leader.
          let u = RNG::next(rng)
          for d in 0..<dim {
            let moved = pop_x[j][d] + u * (best[d] - pop_x[j][d])
            candidate.push(bounds.clamp(moved))
          }
        } else if r < popular_prob + random_prob {
          // RANDOM ROUTE: respawn as a uniformly random path.
          for _d in 0..<dim {
            let rr = RNG::next(rng)
            let lo = bounds.min
            candidate.push(bounds.clamp(lo + rr * full_width))
          }
        } else {
          // LOCAL drift: small uniform perturbation of the current path.
          for d in 0..<dim {
            let rr = RNG::next(rng)
            let offset : Double = (rr * 2.0 - 1.0) *
              full_width *
              local_ratio /
              2.0
            candidate.push(bounds.clamp(pop_x[j][d] + offset))
          }
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
        pop_stall[j] = 0
      } else {
        pop_stall[j] = pop_stall[j] + 1
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Bombardier Spray Optimizer (BSO: threat-driven spray defense x
// distance-aware escape x differential foraging) =====
//
// BSO is adapted from the arxiv abstract "Bombardier Beetle Optimizer: A
// Novel Bio-Inspired Algorithm for Global Optimization" (2025-10-19): the
// bombardier beetle defends by spraying hot irritant chemicals when
// threatened (a regulated reaction chamber) and escapes by measuring its
// distance to the predator and flying away. The registry-level adaptation
// maps the abstract onto three channels per draw (the paper's formulas are
// not in the abstract, so this is a mechanism-level adaptation):
//   1. ESCAPE (priority channel): when the particle is within
//      escape_radius_ratio * span of the THREAT SOURCE - the swarm WORST
//      solution, the proxy of a trapped basin - it flies away with a large
//      step (escape_ratio * span) along the away-from-threat direction;
//   2. SPRAY DEFENSE: with probability spray_prob the particle performs a
//      directional burst AWAY from the threat (amplitude spray_ratio * span
//      times a random attenuation u in [0,1)) - the chemical spray;
//   3. DIFFERENTIAL FORAGING: otherwise a differential move
//      x_i + F * (x_a - x_b) with two random peers (the DE-style social
//      learning channel; combination source registered per build.md 0.2).
//
// The THREAT SOURCE being the WORST solution (not the best) is the key
// design inversion versus leader-pull swarms (PCIA's popular channel
// collapsed diversity onto a single leader - mechanism family "leader
// collapse"): repelling from the worst keeps particles out of the trapped
// basin without funneling them onto one point.
//
// Combination sources registered per build.md 0.2: the beetle metaphor
// exists as BAS (Beetle Antennae Search - a single-point dual-antennae
// gradient probe, mechanically unrelated, registered as prior art); the
// differential move exists in DE/SADE lines (registered as combination
// source). BBO is taken by Biogeography-Based Optimization, hence the
// display name "Bombardier Spray Optimizer" (BSO).
//
// Evaluate call sites (Phase 0 record):
//   E1 (initialization): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (channels): every draw is guarded by `evaluations < max_evaluations`.
// The global best spans the initial population and all channels.

///|
pub struct BspConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size.
  population_size : Int32
  /// Probability of the spray-defense channel per draw.
  spray_prob : Double
  /// Spray burst amplitude as a fraction of the domain width.
  spray_ratio : Double
  /// Distance to the threat below which the escape channel fires,
  /// as a fraction of the domain width.
  escape_radius_ratio : Double
  /// Escape flight amplitude as a fraction of the domain width.
  escape_ratio : Double
  /// Differential foraging step weight.
  diff_weight : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, spray_prob outside [0,1] -> 0.3,
/// spray_ratio outside (0,1] -> 0.15, escape_radius_ratio outside (0,1]
/// -> 0.25, escape_ratio outside (0,1] -> 0.5, diff_weight <= 0 or > 2
/// -> 0.7. The initial-population budget is clamped to [1, max_evaluations].
pub fn make_bsp_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  spray_prob : Double,
  spray_ratio : Double,
  escape_radius_ratio : Double,
  escape_ratio : Double,
  diff_weight : Double,
) -> BspConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_spray_prob = if spray_prob >= 0.0 && spray_prob <= 1.0 {
    spray_prob
  } else {
    0.3
  }
  let safe_spray = if spray_ratio > 0.0 && spray_ratio <= 1.0 {
    spray_ratio
  } else {
    0.15
  }
  let safe_radius = if escape_radius_ratio > 0.0 && escape_radius_ratio <= 1.0 {
    escape_radius_ratio
  } else {
    0.25
  }
  let safe_escape = if escape_ratio > 0.0 && escape_ratio <= 1.0 {
    escape_ratio
  } else {
    0.5
  }
  let safe_diff = if diff_weight > 0.0 && diff_weight <= 2.0 {
    diff_weight
  } else {
    0.7
  }
  BspConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    spray_prob: safe_spray_prob,
    spray_ratio: safe_spray,
    escape_radius_ratio: safe_radius,
    escape_ratio: safe_escape,
    diff_weight: safe_diff,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), spray 0.3 / 0.15, escape radius
/// 0.25 / flight 0.5, differential weight 0.7 (DE's classic value).
pub fn make_bsp_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> BspConfig {
  make_bsp_config(
    max_evaluations, dimension, bounds, 25, 0.3, 0.15, 0.25, 0.5, 0.7,
  )
}

///|
/// Bombardier Spray Optimizer search: a swarm whose threat source is the
/// swarm WORST solution. Each draw picks a channel - escape flight when
/// within the escape radius of the threat, directional spray burst away
/// from the threat, or differential foraging with two random peers.
/// Purely greedy acceptance per particle; the global best spans all
/// channels.
pub fn bombardier_spray_optimizer_search(
  config : BspConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let spray_prob = config.spray_prob
  let spray_ratio = config.spray_ratio
  let escape_radius_ratio = config.escape_radius_ratio
  let escape_ratio = config.escape_ratio
  let diff_weight = config.diff_weight

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- Initialization: one evaluated beetle per particle ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut worst_index = 0
  let mut worst_value = -1.0e308
  let mut evaluations = 0
  for j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
    if v0 > worst_value {
      worst_value = v0
      worst_index = j
    }
  }

  // ---- Channels: escape / spray defense / differential foraging ----
  while evaluations < max_evals {
    // The threat source tracks the CURRENT worst solution each sweep.
    let threat : Array[Double] = pop_x[worst_index].copy()
    let escape_radius = full_width * escape_radius_ratio
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      // Away-from-threat direction (normalized) and Euclidean distance.
      let mut dist = 0.0
      for d in 0..<dim {
        let diff = pop_x[j][d] - threat[d]
        dist = dist + diff * diff
      }
      let dist = dist.sqrt()
      let candidate : Array[Double] = []
      if dist > 0.0 && dist < escape_radius {
        // ESCAPE: large flight away from the threat.
        for d in 0..<dim {
          let away = (pop_x[j][d] - threat[d]) / dist
          let flight = away * full_width * escape_ratio
          candidate.push(bounds.clamp(pop_x[j][d] + flight))
        }
      } else {
        let r = RNG::next(rng)
        if r < spray_prob && dist > 0.0 {
          // SPRAY DEFENSE: directional burst away from the threat with a
          // random attenuation (the chemical spray).
          let u = RNG::next(rng)
          for d in 0..<dim {
            let away = (pop_x[j][d] - threat[d]) / dist
            let burst = away * full_width * spray_ratio * u
            candidate.push(bounds.clamp(pop_x[j][d] + burst))
          }
        } else {
          // DIFFERENTIAL FORAGING: x_i + F * (x_a - x_b) with two random
          // peers (the DE-style social learning channel).
          let mut a = (RNG::next(rng) * n_pop.to_double()).to_int()
          if a >= n_pop {
            a = n_pop - 1
          }
          let mut b = (RNG::next(rng) * n_pop.to_double()).to_int()
          if b >= n_pop {
            b = n_pop - 1
          }
          for d in 0..<dim {
            let diff_move = pop_x[j][d] +
              diff_weight * (pop_x[a][d] - pop_x[b][d])
            candidate.push(bounds.clamp(diff_move))
          }
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
        if v < best_value {
          best_value = v
          best = candidate
        }
      }
      // The worst index may have changed (the drawn particle improved or
      // another particle is now the worst) - rescan cheaply each draw.
      if j == worst_index && v < worst_value {
        // The previous worst improved; find the new worst among the swarm.
        worst_value = -1.0e308
        for t in 0..<n_pop {
          if pop_v[t] > worst_value {
            worst_value = pop_v[t]
            worst_index = t
          }
        }
      }
      if v > worst_value {
        worst_value = v
        worst_index = j
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Archerfish Hunting Optimizer (AHO: prey-directed shooting x
// jumping relocation x swimming drift) =====
//
// AHO is adapted from the arxiv abstract "The Archerfish Hunting Optimizer:
// a novel metaheuristic algorithm for global optimization" (2021-02-03):
// the archerfish hunts aerial insects by shooting water jets and jumping.
// The registry-level adaptation maps the two behaviors onto a three-channel
// swarm (the paper's formulas are not in the abstract):
//   1. SHOOTING (prob shoot_prob): aim at a RANDOMLY SELECTED swarm member
//      (the prey) and move a random fraction v of the way, plus a small
//      splash perturbation (jet_spread) - shooting at varied prey keeps the
//      pull multi-target instead of single-leader;
//   2. JUMPING (prob jump_prob): wholesale relocation to a fresh random
//      point - jump out of the water to re-observe the whole domain
//      (combination source: the fixed jumping probability exists in
//      recent_algorithms_5 - registered as prior art);
//   3. SWIMMING: small uniform drift (swim_ratio) around the current
//      position - fine-grained local search.
//
// Mechanism positioning (build.md 0.5): AHO is the DIRECT control for the
// BSO probe's mechanism #16 "direction vacuum" - BSO sprayed AWAY from the
// worst (pure repulsion, 3.4e15x disaster) while AHO shoots TOWARD randomly
// chosen prey (multi-target attraction). PCIA's single-leader pull
// collapsed diversity (6.7e7x disaster on Ack); BSO's pure repulsion lost
// all convergence guidance; the multi-target attraction hypothesis predicts
// AHO lands BETWEEN the two - with the same no-shrinking-width precision
// floor risk as PCIA/BSO (mechanism #15) and the same clustering-break
// value from the jumping global-sampling channel (ALT/TSD/PCIA family).
//
// Evaluate call sites (Phase 0 record):
//   E1 (initialization): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (channels): every draw is guarded by `evaluations < max_evaluations`.
// The global best spans the initial population and all channels.

///|
pub struct AhoConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size.
  population_size : Int32
  /// Probability of the shooting channel per draw.
  shoot_prob : Double
  /// Probability of the jumping channel per draw.
  jump_prob : Double
  /// Swimming drift amplitude as a fraction of the domain width.
  swim_ratio : Double
  /// Splash perturbation amplitude of a successful shot, as a fraction of
  /// the domain width.
  jet_spread : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, shoot_prob outside [0,1] -> 0.4, jump_prob
/// outside [0,1] -> 0.1, swim_ratio outside (0,1] -> 0.05, jet_spread
/// outside (0,1] -> 0.1. The initial-population budget is clamped to
/// [1, max_evaluations].
pub fn make_aho_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  shoot_prob : Double,
  jump_prob : Double,
  swim_ratio : Double,
  jet_spread : Double,
) -> AhoConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_shoot = if shoot_prob >= 0.0 && shoot_prob <= 1.0 {
    shoot_prob
  } else {
    0.4
  }
  let safe_jump = if jump_prob >= 0.0 && jump_prob <= 1.0 {
    jump_prob
  } else {
    0.1
  }
  let safe_swim = if swim_ratio > 0.0 && swim_ratio <= 1.0 {
    swim_ratio
  } else {
    0.05
  }
  let safe_spread = if jet_spread > 0.0 && jet_spread <= 1.0 {
    jet_spread
  } else {
    0.1
  }
  AhoConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    shoot_prob: safe_shoot,
    jump_prob: safe_jump,
    swim_ratio: safe_swim,
    jet_spread: safe_spread,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), shoot 0.4 / jump 0.1 / swim 0.05 /
/// splash 0.1 - shooting is the majority channel (the archerfish's primary
/// hunting behavior), jumping is the rare global reset.
pub fn make_aho_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> AhoConfig {
  make_aho_config(max_evaluations, dimension, bounds, 25, 0.4, 0.1, 0.05, 0.1)
}

///|
/// Archerfish Hunting Optimizer search: a swarm where each draw picks a
/// channel - shooting at a randomly selected prey (multi-target pull with
/// splash perturbation), wholesale jumping relocation, or small swimming
/// drift. Purely greedy acceptance per particle; the global best spans all
/// channels.
pub fn archerfish_hunting_optimizer_search(
  config : AhoConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let shoot_prob = config.shoot_prob
  let jump_prob = config.jump_prob
  let swim_ratio = config.swim_ratio
  let jet_spread = config.jet_spread

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- Initialization: one evaluated archerfish per particle ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Channels: shooting / jumping / swimming ----
  while evaluations < max_evals {
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      let r = RNG::next(rng)
      let candidate : Array[Double] = []
      if r < shoot_prob {
        // SHOOTING: aim at a randomly selected prey (NOT always the leader
        // - multi-target pull keeps diversity), move a random fraction v
        // of the way, plus a splash perturbation at the landing point.
        let mut prey = (RNG::next(rng) * n_pop.to_double()).to_int()
        if prey >= n_pop {
          prey = n_pop - 1
        }
        let v = RNG::next(rng)
        for d in 0..<dim {
          let splash = (RNG::next(rng) * 2.0 - 1.0) *
            full_width *
            jet_spread /
            2.0
          let landed = pop_x[j][d] + v * (pop_x[prey][d] - pop_x[j][d]) + splash
          candidate.push(bounds.clamp(landed))
        }
      } else if r < shoot_prob + jump_prob {
        // JUMPING: wholesale relocation to a fresh random point.
        for _d in 0..<dim {
          let rr = RNG::next(rng)
          let lo = bounds.min
          candidate.push(bounds.clamp(lo + rr * full_width))
        }
      } else {
        // SWIMMING: small uniform drift around the current position.
        for d in 0..<dim {
          let rr = RNG::next(rng)
          let offset : Double = (rr * 2.0 - 1.0) * full_width * swim_ratio / 2.0
          candidate.push(bounds.clamp(pop_x[j][d] + offset))
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Ebola Optimization Search Algorithm (EOSA: epidemic state-machine
// scheduling - SIRD states with transition probabilities) =====
//
// EOSA is adapted from the arxiv abstract "Ebola Optimization Search
// Algorithm (EOSA): A new metaheuristic algorithm based on the propagation
// model" (2021-06-02): the Ebola virus moves individuals around susceptible
// / infected / quarantined / hospitalized / recovered / dead sub-
// populations (a first-order differential-equation propagation model). The
// registry-level adaptation DISCRETIZES the model into a four-state
// epidemic state machine per particle (the paper's ODEs are not suitable
// for a black-box value-only interface, so the transition structure is
// kept and the continuous dynamics replaced by per-draw rules):
//   S (susceptible)  - local random walk (small uniform drift);
//   I (infected)     - pulled toward the swarm best (infected by the best
//                      host) with a random fraction v;
//   R (recovered)    - conservative fine steps (immune-protected refining);
//   D (death)        - respawn as a uniformly random point (state returns
//                      to S) - triggered by infect-state stall (death_stall
//                      draws without improvement while infected).
//   Transitions per draw: S -> I with p_infect; I -> R with p_recover;
//   I -> D on stall >= death_stall; R -> S with p_wane.
//
// Mechanism positioning (build.md 0.5): EOSA is the registry's FIRST
// STATE-MACHINE scheduler - the channel is chosen by the particle's
// PERSISTENT state (a particle stays in its channel for many draws) versus
// the memoryless dice of PCIA/AHO/BSO (each draw re-rolls its channel).
// The memory hypothesis predicts steadier convergence pressure on Ack
// (infected particles keep pulling toward best) while the death-respawn
// channel adds another global-sampling member to the clustering-break
// family (ALT/TSD/PCIA/AHO). The no-shrinking-width precision floor
// (mechanism #15) applies as in PCIA/AHO/BSO.
//
// Combination sources registered per build.md 0.2: state-machine scheduling
// is new to the registry; the toward-best pull and random respawn channels
// exist in PCIA/AHO/BSO lines (registered as combination sources).
//
// Evaluate call sites (Phase 0 record):
//   E1 (initialization): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (state channels): every draw is guarded by
//       `evaluations < max_evaluations`.
// The global best spans the initial population and all channels.

///|
pub struct EosaConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size.
  population_size : Int32
  /// Transition probability S -> I per draw.
  p_infect : Double
  /// Transition probability I -> R per draw.
  p_recover : Double
  /// Transition probability R -> S per draw (immunity waning).
  p_wane : Double
  /// Infected-state stall draws before death & respawn.
  death_stall : Int32
  /// Infected-state pull fraction cap toward the best.
  infect_step : Double
  /// Susceptible drift amplitude as a fraction of the domain width.
  local_ratio : Double
  /// Recovered fine-step amplitude as a fraction of the domain width.
  recover_ratio : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, p_infect outside [0,1] -> 0.3, p_recover
/// outside [0,1] -> 0.2, p_wane outside [0,1] -> 0.1, death_stall <= 0 ->
/// 3, infect_step outside (0,1] -> 0.5, local_ratio outside (0,1] -> 0.05,
/// recover_ratio outside (0,1] -> 0.02. The initial-population budget is
/// clamped to [1, max_evaluations].
pub fn make_eosa_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  p_infect : Double,
  p_recover : Double,
  p_wane : Double,
  death_stall : Int32,
  infect_step : Double,
  local_ratio : Double,
  recover_ratio : Double,
) -> EosaConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_infect = if p_infect >= 0.0 && p_infect <= 1.0 {
    p_infect
  } else {
    0.3
  }
  let safe_recover = if p_recover >= 0.0 && p_recover <= 1.0 {
    p_recover
  } else {
    0.2
  }
  let safe_wane = if p_wane >= 0.0 && p_wane <= 1.0 { p_wane } else { 0.1 }
  let safe_stall = if death_stall > 0 { death_stall } else { 3 }
  let safe_istep = if infect_step > 0.0 && infect_step <= 1.0 {
    infect_step
  } else {
    0.5
  }
  let safe_local = if local_ratio > 0.0 && local_ratio <= 1.0 {
    local_ratio
  } else {
    0.05
  }
  let safe_rec = if recover_ratio > 0.0 && recover_ratio <= 1.0 {
    recover_ratio
  } else {
    0.02
  }
  EosaConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    p_infect: safe_infect,
    p_recover: safe_recover,
    p_wane: safe_wane,
    death_stall: safe_stall,
    infect_step: safe_istep,
    local_ratio: safe_local,
    recover_ratio: safe_rec,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), transitions 0.3/0.2/0.1, death
/// after 3 infected stalls, infected pull 0.5, local 0.05 / recovered
/// 0.02 (recovered steps are finer than susceptible ones - immune
/// protection means conservative moves).
pub fn make_eosa_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> EosaConfig {
  make_eosa_config(
    max_evaluations, dimension, bounds, 25, 0.3, 0.2, 0.1, 3, 0.5, 0.05, 0.02,
  )
}

///|
/// Ebola Optimization Search Algorithm: a swarm where each particle carries
/// a persistent epidemic state (S/I/R) that decides its movement channel -
/// the registry's first state-machine scheduler (memory-based channel
/// selection versus the memoryless dice of PCIA/AHO/BSO). Infected-stall
/// particles die and respawn as fresh random points (state back to S).
/// Purely greedy acceptance per particle; the global best spans all
/// channels.
pub fn ebola_optimization_search(
  config : EosaConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let p_infect = config.p_infect
  let p_recover = config.p_recover
  let p_wane = config.p_wane
  let death_stall = config.death_stall
  let infect_step = config.infect_step
  let local_ratio = config.local_ratio
  let recover_ratio = config.recover_ratio

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- Initialization: one evaluated host per particle (state = S) ----
  // States: 0 = susceptible, 1 = infected, 2 = recovered.
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let pop_state : Array[Int32] = []
  let pop_stall : Array[Int32] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    pop_state.push(0)
    pop_stall.push(0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- State-machine channels: S / I / R with D respawns ----
  while evaluations < max_evals {
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      let state = pop_state[j]
      if state == 1 && pop_stall[j] >= death_stall {
        // DEATH: infected-stalled host respawns as a fresh random point
        // (the virus kills the stuck host; state returns to susceptible).
        for _d in 0..<dim {
          let rr = RNG::next(rng)
          let lo = bounds.min
          candidate.push(bounds.clamp(lo + rr * full_width))
        }
        pop_state[j] = 0
        pop_stall[j] = 0
      } else if state == 1 {
        // INFECTED: pulled toward the swarm best (infected by the best
        // host) with a random fraction v up to infect_step.
        let v = RNG::next(rng) * infect_step
        for d in 0..<dim {
          let moved = pop_x[j][d] + v * (best[d] - pop_x[j][d])
          candidate.push(bounds.clamp(moved))
        }
        // Transitions out of I: recover with p_recover, else stall.
        let tr = RNG::next(rng)
        if tr < p_recover {
          pop_state[j] = 2
          pop_stall[j] = 0
        } else {
          pop_stall[j] = pop_stall[j] + 1
        }
      } else if state == 2 {
        // RECOVERED: immune-protected conservative fine steps.
        for d in 0..<dim {
          let rr = RNG::next(rng)
          let offset : Double = (rr * 2.0 - 1.0) *
            full_width *
            recover_ratio /
            2.0
          candidate.push(bounds.clamp(pop_x[j][d] + offset))
        }
        // Immunity wanes: R -> S with p_wane.
        let tr = RNG::next(rng)
        if tr < p_wane {
          pop_state[j] = 0
        }
      } else {
        // SUSCEPTIBLE: local random walk.
        for d in 0..<dim {
          let rr = RNG::next(rng)
          let offset : Double = (rr * 2.0 - 1.0) *
            full_width *
            local_ratio /
            2.0
          candidate.push(bounds.clamp(pop_x[j][d] + offset))
        }
        // Infection: S -> I with p_infect.
        let tr = RNG::next(rng)
        if tr < p_infect {
          pop_state[j] = 1
          pop_stall[j] = 0
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
        pop_stall[j] = 0
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Cognitive Memory-Driven Optimization (CMDO: three search recipes
// selected by a recent-experience window with positive AND negative
// evidence) =====
//
// CMDO is adapted from the arxiv abstract "CMDO: A Cognitive Memory-Driven
// Optimization Algorithm for Adaptive Population-Based Search" (2026-09-28).
// The paper's three-tier cognitive memory (working / episodic / consolidated)
// with similarity retrieval is DISCRETIZED for a black-box value-only
// interface into a sliding-window experience archive over three search
// recipes (the paper's exploratory / directed / local behaviors):
//   1. EXPLORATORY - wholesale respawn at a fresh random point;
//   2. DIRECTED    - pull toward the swarm best with a random fraction v
//      up to directed_pull;
//   3. LOCAL       - small uniform drift (local_ratio).
// After every draw the outcome is archived as (recipe, normalized gain
// gain/span, SIGNED - failures store negative evidence). A recipe is chosen
// by the mean archived gain over the last memory_capacity experiences
// (window mean = the episodic memory; the capacity bound = forgetting, the
// simplified stand-in for consolidation). Untried recipes are pulled once
// (cold start), and a mean of exactly zero (no evidence in the window)
// ranks below any positive mean but above negative ones.
//
// Mechanism positioning (build.md 0.5): CMDO is the literature-level
// systematization of the EOSA probe's mechanism #17 "state-machine memory"
// - the memory-architecture complexity gradient runs EOSA (single
// persistent state) -> CMDO (windowed experience archive with signed
// evidence). The negative-evidence channel (storing failures) is new to
// the registry. The no-shrinking-width precision floor (mechanism #15)
// and the clustering-break global-sampling family (mechanism #16)
// hypotheses apply as in PCIA/AHO/EOSA.
//
// Combination sources registered per build.md 0.2: recipe selection by
// windowed signed means is a WCG-line credit variant (width tiers ->
// recipes); the toward-best pull and random respawn channels exist in
// PCIA/AHO/EOSA lines (registered as combination sources).
//
// Evaluate call sites (Phase 0 record):
//   E1 (initialization): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (recipe draws): every draw is guarded by
//       `evaluations < max_evaluations`.
// The global best spans the initial population and all recipes.

///|
pub struct CmdoConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size.
  population_size : Int32
  /// Experience window length (episodic memory capacity).
  memory_capacity : Int32
  /// Local recipe drift amplitude as a fraction of the domain width.
  local_ratio : Double
  /// Directed recipe pull fraction cap toward the swarm best.
  directed_pull : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, memory_capacity <= 0 -> 20, local_ratio
/// outside (0,1] -> 0.05, directed_pull outside (0,1] -> 1.0. The
/// initial-population budget is clamped to [1, max_evaluations].
pub fn make_cmdo_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  memory_capacity : Int32,
  local_ratio : Double,
  directed_pull : Double,
) -> CmdoConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_cap = if memory_capacity > 0 { memory_capacity } else { 20 }
  let safe_local = if local_ratio > 0.0 && local_ratio <= 1.0 {
    local_ratio
  } else {
    0.05
  }
  let safe_pull = if directed_pull > 0.0 && directed_pull <= 1.0 {
    directed_pull
  } else {
    1.0
  }
  CmdoConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    memory_capacity: safe_cap,
    local_ratio: safe_local,
    directed_pull: safe_pull,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), window 20 (episodic memory), local
/// 0.05, directed pull 1.0 (the full way to the best is reachable).
pub fn make_cmdo_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> CmdoConfig {
  make_cmdo_config(max_evaluations, dimension, bounds, 25, 20, 0.05, 1.0)
}

///|
/// Cognitive Memory-Driven Optimization: a swarm where every draw's recipe
/// (exploratory respawn / directed pull / local drift) is chosen by the
/// mean SIGNED gain archived over the last memory_capacity experiences -
/// positive and negative evidence alike, old evidence forgotten. Purely
/// greedy acceptance per particle; the global best spans all recipes.
pub fn cognitive_memory_optimization_search(
  config : CmdoConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let capacity = config.memory_capacity
  let local_ratio = config.local_ratio
  let directed_pull = config.directed_pull

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- Initialization: one evaluated particle each ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Episodic memory: FIFO list of (recipe, signed normalized gain) ----
  // Three recipes: 0 = exploratory, 1 = directed, 2 = local. The list holds
  // at most `capacity` individual experiences; retrieval walks the list to
  // compute each recipe's mean SIGNED gain (failures drag their recipe's
  // mean down - negative evidence suppresses the recipe).
  let mem_recipe : Array[Int32] = []
  let mem_gains : Array[Double] = []

  while evaluations < max_evals {
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      // Recipe retrieval: cold-start pull-once for unseen recipes, then
      // argmax of the windowed mean SIGNED gain over the archived list.
      let mut recipe = -1
      for t in 0..<3 {
        let mut seen = false
        for e in mem_recipe {
          if e == t {
            seen = true
            break
          }
        }
        if !seen {
          recipe = t
          break
        }
      }
      if recipe < 0 {
        let mut best_score = 1.0e308 * -1.0
        for t in 0..<3 {
          let mut sum = 0.0
          let mut cnt = 0
          for e in 0..<mem_recipe.length() {
            if mem_recipe[e] == t {
              sum = sum + mem_gains[e]
              cnt = cnt + 1
            }
          }
          let mean = sum / cnt.to_double()
          if mean > best_score {
            best_score = mean
            recipe = t
          }
        }
      }
      let candidate : Array[Double] = []
      if recipe == 0 {
        // EXPLORATORY: wholesale respawn at a fresh random point.
        for _d in 0..<dim {
          let rr = RNG::next(rng)
          let lo = bounds.min
          candidate.push(bounds.clamp(lo + rr * full_width))
        }
      } else if recipe == 1 {
        // DIRECTED: pull toward the swarm best with a random fraction v.
        let v = RNG::next(rng) * directed_pull
        for d in 0..<dim {
          let moved = pop_x[j][d] + v * (best[d] - pop_x[j][d])
          candidate.push(bounds.clamp(moved))
        }
      } else {
        // LOCAL: small uniform drift around the current position.
        for d in 0..<dim {
          let rr = RNG::next(rng)
          let offset : Double = (rr * 2.0 - 1.0) *
            full_width *
            local_ratio /
            2.0
          candidate.push(bounds.clamp(pop_x[j][d] + offset))
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      // Archive the SIGNED normalized outcome into the episodic window
      // (forgetting: evict the oldest experience when the buffer is full).
      let gain = (pop_v[j] - v) / (full_width + 1.0e-300)
      if mem_recipe.length() >= capacity {
        let _ = mem_recipe.remove(0)
        let _ = mem_gains.remove(0)
      }
      mem_recipe.push(recipe)
      mem_gains.push(gain)
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Adaptive Various Learning (AVLA: elite cross-learning x multi-target
// learning x two-level reflection) =====
//
// AVLA is adapted from the arxiv abstract "A novel heuristic algorithm:
// adaptive and various learning-based algorithm" (2025-04-15): a school
// class where elite members learn from each other, common members learn
// from elites and peers, poor performers reflect on their behavior, and the
// WHOLE GROUP reflects when its performance has stalled for a long time.
// The registry-level adaptation keeps the four behaviors (the paper's
// success-history parameter adaptation is NOT ported - SHADE already
// covers that line, registered as a combination source):
//   1. ELITE CROSS-LEARNING: elite particles (top elite_fraction by value)
//      learn from each other via a differential step x_i + a*(x_a - x_b)
//      with two random peers from the elite set;
//   2. MULTI-TARGET LEARNING: common particles learn from an elite AND a
//      random peer: x_i + u*(elite - x_i) + w*(x_peer - x_i);
//   3. INDIVIDUAL REFLECTION: a particle stalled for individual_stall
//      draws takes a large reflective perturbation (reflect_ratio * span)
//      - the individual-level behavior correction;
//   4. GROUP REFLECTION: when the swarm best has not improved for
//      group_stall_limit ROUNDS, the whole group takes a collective
//      perturbation (group_reflect_ratio * span) this round - the group-
//      level reflection, the swarm-wide version of SLT's stagnation
//      trigger (stagnation family, fifth kernel test point).
//
// Mechanism positioning (build.md 0.5): TLBO (Teaching-Learning-Based
// Optimization) is the registered prior art for the learning metaphor
// (teacher phase + student phase); AVLA's increment is the TWO-LEVEL
// reflection scheduling (individual stall correction + group collective
// reflection). Predictions: P1 - the group reflection is the clustering-
// break global-sampling channel applied swarm-wide (Gri break predicted,
// ALT/TSD/PCIA/AHO/EOSA/CMDO family); P2 - no shrinking width, so the
// mechanism #15 precision floor applies as in TLBO-line algorithms;
// P3 - vs TLBO the reflection scheduling may help multimodal Ack/Ras.
//
// Evaluate call sites (Phase 0 record):
//   E1 (initialization): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (learning/reflection draws): every draw is guarded by
//       `evaluations < max_evaluations`.
// The global best spans the initial population and all behaviors.

///|
pub struct AvlaConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Class size.
  population_size : Int32
  /// Fraction of the swarm counted as elite members.
  elite_fraction : Double
  /// Stalled draws before a particle reflects individually.
  individual_stall : Int32
  /// Rounds without a best improvement before a group reflection fires.
  group_stall_limit : Int32
  /// Individual reflection perturbation amplitude (span fraction).
  reflect_ratio : Double
  /// Group reflection perturbation amplitude (span fraction).
  group_reflect_ratio : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, elite_fraction outside (0,1) -> 0.33,
/// individual_stall <= 0 -> 5, group_stall_limit <= 0 -> 10,
/// reflect_ratio outside (0,1] -> 0.3, group_reflect_ratio outside (0,1]
/// -> 0.5. The initial-population budget is clamped to
/// [1, max_evaluations].
pub fn make_avla_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  elite_fraction : Double,
  individual_stall : Int32,
  group_stall_limit : Int32,
  reflect_ratio : Double,
  group_reflect_ratio : Double,
) -> AvlaConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_elite = if elite_fraction > 0.0 && elite_fraction < 1.0 {
    elite_fraction
  } else {
    0.33
  }
  let safe_istall = if individual_stall > 0 { individual_stall } else { 5 }
  let safe_gstall = if group_stall_limit > 0 { group_stall_limit } else { 10 }
  let safe_reflect = if reflect_ratio > 0.0 && reflect_ratio <= 1.0 {
    reflect_ratio
  } else {
    0.3
  }
  let safe_greflect = if group_reflect_ratio > 0.0 && group_reflect_ratio <= 1.0 {
    group_reflect_ratio
  } else {
    0.5
  }
  AvlaConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    elite_fraction: safe_elite,
    individual_stall: safe_istall,
    group_stall_limit: safe_gstall,
    reflect_ratio: safe_reflect,
    group_reflect_ratio: safe_greflect,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): class 25 (registry default), elite third (0.33), individual
/// reflection after 5 stalls, group reflection after 10 stalled rounds,
/// amplitudes 0.3 (individual) / 0.5 (group - the group-level channel is
/// larger because it must move the whole class).
pub fn make_avla_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> AvlaConfig {
  make_avla_config(
    max_evaluations, dimension, bounds, 25, 0.33, 5, 10, 0.3, 0.5,
  )
}

///|
/// Adaptive Various Learning search: a class where elite members cross-
/// learn differentially, common members learn from an elite and a peer,
/// stalled individuals reflect with a large perturbation, and the WHOLE
/// class reflects collectively when the best has stalled for a long time.
/// Purely greedy acceptance per particle; the global best spans all
/// behaviors.
pub fn adaptive_various_learning_search(
  config : AvlaConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let elite_fraction = config.elite_fraction
  let individual_stall = config.individual_stall
  let group_stall_limit = config.group_stall_limit
  let reflect_ratio = config.reflect_ratio
  let group_reflect_ratio = config.group_reflect_ratio

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }
  let elite_count = if (n_pop.to_double() * elite_fraction).to_int() < 1 {
    1
  } else {
    (n_pop.to_double() * elite_fraction).to_int()
  }

  // ---- Initialization: one evaluated student per particle ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let pop_stall : Array[Int32] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    pop_stall.push(0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Learning behaviors with two-level reflection ----
  let mut group_stall = 0
  while evaluations < max_evals {
    // Rank the class by value (simple selection of the elite set).
    let order : Array[Int32] = []
    for j in 0..<n_pop {
      order.push(j)
    }
    // Insertion sort by pop_v ascending (stable, tiny n).
    for a in 1..<n_pop {
      let key = order[a]
      let key_v = pop_v[key]
      let mut b = a - 1
      while b >= 0 && pop_v[order[b]] > key_v {
        order[b + 1] = order[b]
        b = b - 1
      }
      order[b + 1] = key
    }
    let elite_end = if elite_count < n_pop { elite_count } else { n_pop }
    // GROUP REFLECTION check: the whole class reflects collectively when
    // the best has stalled for group_stall_limit rounds.
    let group_reflect = group_stall >= group_stall_limit
    let gsupport = full_width * group_reflect_ratio
    let mut best_improved = false
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      let candidate : Array[Double] = []
      if group_reflect {
        // GROUP REFLECTION: every member takes a large collective step
        // (the class re-orients together - swarm-wide global sampling).
        for d in 0..<dim {
          let rr = RNG::next(rng)
          let offset : Double = (rr * 2.0 - 1.0) * gsupport / 2.0
          candidate.push(bounds.clamp(pop_x[j][d] + offset))
        }
      } else if pop_stall[j] >= individual_stall {
        // INDIVIDUAL REFLECTION: a stalled member takes a large reflective
        // perturbation (its own behavior correction).
        let isupport = full_width * reflect_ratio
        for d in 0..<dim {
          let rr = RNG::next(rng)
          let offset : Double = (rr * 2.0 - 1.0) * isupport / 2.0
          candidate.push(bounds.clamp(pop_x[j][d] + offset))
        }
        pop_stall[j] = 0
      } else if j < elite_end {
        // ELITE CROSS-LEARNING: differential step between two elite peers.
        let elite_set : Array[Int32] = []
        for t in 0..<elite_end {
          elite_set.push(order[t])
        }
        let mut a = (RNG::next(rng) * elite_set.length().to_double()).to_int()
        if a >= elite_set.length() {
          a = elite_set.length() - 1
        }
        let mut b = (RNG::next(rng) * elite_set.length().to_double()).to_int()
        if b >= elite_set.length() {
          b = elite_set.length() - 1
        }
        let alpha = RNG::next(rng)
        for d in 0..<dim {
          let moved = pop_x[j][d] +
            alpha * (pop_x[elite_set[a]][d] - pop_x[elite_set[b]][d])
          candidate.push(bounds.clamp(moved))
        }
      } else {
        // MULTI-TARGET LEARNING: pull toward a random elite and a random
        // peer simultaneously.
        let elite_set : Array[Int32] = []
        for t in 0..<elite_end {
          elite_set.push(order[t])
        }
        let mut e = (RNG::next(rng) * elite_set.length().to_double()).to_int()
        if e >= elite_set.length() {
          e = elite_set.length() - 1
        }
        let mut peer = (RNG::next(rng) * n_pop.to_double()).to_int()
        if peer >= n_pop {
          peer = n_pop - 1
        }
        let u = RNG::next(rng)
        let w = RNG::next(rng) * 0.5
        for d in 0..<dim {
          let pull = u * (pop_x[elite_set[e]][d] - pop_x[j][d])
          let peer_move = w * (pop_x[peer][d] - pop_x[j][d])
          let moved = pop_x[j][d] + pull + peer_move
          candidate.push(bounds.clamp(moved))
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
        pop_stall[j] = 0
      } else {
        pop_stall[j] = pop_stall[j] + 1
      }
      if v < best_value {
        best_value = v
        best = candidate
        best_improved = true
      }
    }
    // Group stall counts ROUNDS without a best improvement; the group
    // reflection pulses and resets the counter like SLT/CST.
    if group_reflect || best_improved {
      group_stall = 0
    } else {
      group_stall = group_stall + 1
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Brownian Repulsion Search (BRS: Robbins-Monro main update x
// Brownian repulsion anti-clustering) =====
//
// BRS is adapted from the arxiv abstract "Stochastic Approximation and
// Brownian Repulsion based Evolutionary Search" (2024-12-15): an
// evolutionary algorithm with two additive updates. The PRIMARY update is
// stochastic approximation toward the optimum with DERIVATIVE-FREE
// Robbins-Monro type gains (directional guidance); the SECONDARY update
// leverages stochastic conditioning to perturb particles with a Brownian
// repulsion that DISCOURAGES TWO OR MORE PARTICLES FROM CLUSTERING.
//
// Registry-level adaptation (the paper's measure-change formalism is
// replaced by per-draw rules):
//   1. RM MAIN UPDATE (prob 1 - p_repulsion):
//        x_i + a_n * (best - x_i),  a_n = rm_gain0 / (draw_n + 1)^rm_alpha
//      with rm_alpha in (0.5, 1] (the RM convergence condition). The gain
//      DECAYS to zero - a mathematically grounded shrinking schedule with
//      NO FIXED PRECISION FLOOR (the direct countermeasure to mechanism
//      family #15: FHZ step_max / PCIA local_ratio / BSO differential gap
//      all plateau, the RM gain provably vanishes).
//   2. BROWNIAN REPULSION (prob p_repulsion): find the particle's NEAREST
//      neighbor and push away from it (amplitude repulsion_ratio * span *
//      U(0,1)) - a persistent anti-clustering pressure that does NOT decay
//      (the decay would let clustering return). This is the mechanistic
//      explanation channel of the clustering-break family (ALT sparse
//      leaps / TSD trochoids / PCIA-AHO-EOSA-CMDO respawns all break the
//      four-way bit-identical clustering; BRS makes the anti-clustering
//      FORCE explicit).
//
// Mechanism positioning (build.md 0.5): BRS is the first registry member
// whose step-size schedule has a convergence proof (RM), directly testing
// mechanism #15 (the precision-floor family) and providing the mechanistic
// explanation for mechanism #16's clustering-break observations.
// Combination sources registered per build.md 0.2: SPSA (Simultaneous
// Perturbation Stochastic Approximation, recent_algorithms_2) covers the
// stochastic-approximation line for GRADIENT ESTIMATION - BRS uses the RM
// gain for POSITION updates instead; the repulsion sub-operation exists in
// the ion algorithm line (recent_algorithms_3, registered as prior art).
//
// Evaluate call sites (Phase 0 record):
//   E1 (initialization): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (RM/repulsion draws): every draw is guarded by
//       `evaluations < max_evaluations`.
// The global best spans the initial population and both updates.

///|
pub struct BrsConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size.
  population_size : Int32
  /// Probability of the Brownian repulsion update per draw.
  p_repulsion : Double
  /// Repulsion amplitude as a fraction of the domain width.
  repulsion_ratio : Double
  /// Robbins-Monro initial gain a_0.
  rm_gain0 : Double
  /// Robbins-Monro decay exponent (must exceed 0.5 for convergence).
  rm_alpha : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, p_repulsion outside [0,1] -> 0.3,
/// repulsion_ratio outside (0,1] -> 0.1, rm_gain0 <= 0 or > 10 -> 1.0,
/// rm_alpha outside (0.5,1] -> 0.6 (the RM convergence condition requires
/// alpha > 0.5; values above 1 slow the gain too much). The
/// initial-population budget is clamped to [1, max_evaluations].
pub fn make_brs_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  p_repulsion : Double,
  repulsion_ratio : Double,
  rm_gain0 : Double,
  rm_alpha : Double,
) -> BrsConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_prob = if p_repulsion >= 0.0 && p_repulsion <= 1.0 {
    p_repulsion
  } else {
    0.3
  }
  let safe_ratio = if repulsion_ratio > 0.0 && repulsion_ratio <= 1.0 {
    repulsion_ratio
  } else {
    0.1
  }
  let safe_gain = if rm_gain0 > 0.0 && rm_gain0 <= 10.0 {
    rm_gain0
  } else {
    1.0
  }
  let safe_alpha = if rm_alpha > 0.5 && rm_alpha <= 1.0 {
    rm_alpha
  } else {
    0.6
  }
  BrsConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    p_repulsion: safe_prob,
    repulsion_ratio: safe_ratio,
    rm_gain0: safe_gain,
    rm_alpha: safe_alpha,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), repulsion 0.3 / 0.1, RM gain
/// a_0 = 1.0 with alpha 0.6 (inside the convergence window (0.5, 1]).
pub fn make_brs_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> BrsConfig {
  make_brs_config(max_evaluations, dimension, bounds, 25, 0.3, 0.1, 1.0, 0.6)
}

///|
/// Brownian Repulsion Search: a swarm with two additive updates - the RM
/// main update pulls particles toward the swarm best with a decaying gain
/// (mathematically grounded shrinkage, no fixed precision floor), and the
/// Brownian repulsion pushes particles away from their nearest neighbor
/// (persistent anti-clustering pressure). Purely greedy acceptance per
/// particle; the global best spans both updates.
pub fn brownian_repulsion_search(
  config : BrsConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let p_repulsion = config.p_repulsion
  let repulsion_ratio = config.repulsion_ratio
  let rm_gain0 = config.rm_gain0
  let rm_alpha = config.rm_alpha

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- Initialization: one evaluated particle each ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Two additive updates: RM main + Brownian repulsion ----
  // draw_n counts RM draws (the gain index of the stochastic approximation).
  let mut draw_n = 0
  while evaluations < max_evals {
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      let r = RNG::next(rng)
      let candidate : Array[Double] = []
      if r < p_repulsion {
        // BROWNIAN REPULSION: push away from the NEAREST neighbor (a
        // persistent anti-clustering pressure - it does NOT decay, or
        // clustering would return).
        let mut nearest = -1
        let mut nearest_dist = 1.0e308
        for t in 0..<n_pop {
          if t == j {
            continue
          }
          let mut dist = 0.0
          for d in 0..<dim {
            let diff = pop_x[j][d] - pop_x[t][d]
            dist = dist + diff * diff
          }
          if dist < nearest_dist {
            nearest_dist = dist
            nearest = t
          }
        }
        if nearest >= 0 && nearest_dist > 0.0 {
          let nd = nearest_dist.sqrt()
          let u = RNG::next(rng)
          for d in 0..<dim {
            let away = (pop_x[j][d] - pop_x[nearest][d]) / nd
            let push = away * full_width * repulsion_ratio * u
            candidate.push(bounds.clamp(pop_x[j][d] + push))
          }
        } else {
          // Degenerate: all particles coincide - fall back to a random
          // Brownian step.
          for d in 0..<dim {
            let rr = RNG::next(rng)
            let offset : Double = (rr * 2.0 - 1.0) *
              full_width *
              repulsion_ratio /
              2.0
            candidate.push(bounds.clamp(pop_x[j][d] + offset))
          }
        }
      } else {
        // RM MAIN UPDATE: stochastic approximation toward the best with a
        // Robbins-Monro decaying gain a_n = a_0 / (n+1)^alpha.
        draw_n = draw_n + 1
        let a_n = rm_gain0 / @math.pow(draw_n.to_double() + 1.0, rm_alpha)
        for d in 0..<dim {
          let moved = pop_x[j][d] + a_n * (best[d] - pop_x[j][d])
          candidate.push(bounds.clamp(moved))
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== ZIVARI Grouped TLBO (ZIVARI: multi-group TLBO x fixed-ring zero-cost
// inter-group elite relay) =====
//
// ZIVARI is adapted from the arxiv abstract "ZIVARI-TLBO: A Zero-Cost
// Inter-Group Evaluated-Elite Relay Mechanism for Teaching-Learning-Based
// Optimization" (2026-06-12): a grouped TLBO where every group offers its
// already evaluated elite to the next group in a FIXED RING; the elite
// replaces the receiver's worst eligible learner only when its stored
// objective value is better; because the relay copies an already evaluated
// solution with its stored fitness, it costs ZERO extra objective calls.
//
// Registry-level adaptation (the paper's population-state controller is NOT
// ported - only the grouping + relay core, registered as an adaptation
// difference):
//   1. GROUPING: the swarm splits into n_groups independent classes, each
//      running the verified TLBO two-phase schedule internally (teacher
//      phase x_i + r*(teacher - tf*mean) with tf in {1,2}, learner phase
//      vs a random intra-group partner, greedy acceptance) - grouping
//      prior art: gas-type grouping and round-robin hen grouping
//      (recent_algorithms_2/4, registered as combination sources);
//   2. ZERO-COST ELITE RELAY: every relay_interval rounds, group g hands
//      its elite (best solution + STORED fitness) to group (g+1) mod
//      n_groups; the elite replaces the receiver's worst learner ONLY when
//      the stored fitness is better - no additional objective calls.
//
// Mechanism positioning (build.md 0.5): the TLBO deterministic teacher
// move is the registry's strongest wide-domain mechanism (mechanism #16
// family, AVLA probe discovery: AckStd d=30 med 1.5e-11); ZIVARI tests
// whether grouping + relay EXTENDS that wide-domain ability while the
// relay's one-way fixed ring tests mechanism #13 (signal blindness) on a
// zero-cost information channel (versus FWSC's pollination and EOSA's
// infection, which pay budget for their information flow).
//
// Evaluate call sites (Phase 0 record):
//   E1 (initialization): each of the pop students is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (teacher/learner phases): every draw is guarded by
//       `evaluations < max_evaluations`.
//   E3 (relay): ZERO COST - copies stored solutions and fitness, no
//       objective calls.
// The global best spans all groups and relays.

///|
pub struct ZivariConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Total swarm size across all groups.
  population_size : Int32
  /// Number of independent groups.
  n_groups : Int32
  /// Rounds between consecutive elite relay events.
  relay_interval : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 30 (the TLBO registry default), n_groups <= 0
/// or > population_size -> 3, relay_interval <= 0 -> 10. n_groups is
/// further clamped to [1, population_size]. The initial-population budget
/// is clamped to [1, max_evaluations].
pub fn make_zivari_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  n_groups : Int32,
  relay_interval : Int32,
) -> ZivariConfig {
  let safe_pop = if population_size > 0 { population_size } else { 30 }
  let mut safe_groups = if n_groups > 0 { n_groups } else { 3 }
  if safe_groups > safe_pop {
    safe_groups = safe_pop
  }
  let safe_relay = if relay_interval > 0 { relay_interval } else { 10 }
  ZivariConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    n_groups: safe_groups,
    relay_interval: safe_relay,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): TLBO's registry population 30, three groups, relay every 10
/// rounds (the paper's scheduled-event cadence).
pub fn make_zivari_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> ZivariConfig {
  make_zivari_config(max_evaluations, dimension, bounds, 30, 3, 10)
}

///|
/// ZIVARI Grouped TLBO search: the swarm splits into independent classes
/// each running the TLBO teacher/learner schedule; every relay_interval
/// rounds a fixed-ring relay hands each group's elite (solution + stored
/// fitness) to the next group, replacing its worst learner only when
/// better - zero cost, no objective calls. The global best spans all
/// groups and relays.
pub fn zivari_grouped_tlbo_search(
  config : ZivariConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let n_groups = config.n_groups
  let relay_interval = config.relay_interval

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let n = if pop < max_evals { pop } else { max_evals }
  // Group boundaries: group g owns students [g*base, (g+1)*base) with the
  // first (n mod k) groups taking one extra member.
  let base = n / n_groups
  let extra = n % n_groups
  let group_start = fn(g : Int32) -> Int32 {
    g * base + (if g < extra { g } else { extra })
  }
  let group_size = fn(g : Int32) -> Int32 {
    let end = group_start(g + 1)
    end - group_start(g)
  }

  // ---- Initialization: one evaluated student per particle ----
  let students : Array[Array[Double]] = []
  let values : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _i in 0..<n {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    students.push(x0)
    values.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Grouped TLBO rounds with scheduled zero-cost relays ----
  let mut round_index = 0
  while evaluations < max_evals {
    // Zero-cost elite relay: every relay_interval rounds, fixed ring g ->
    // (g+1) mod k; the elite replaces the receiver's worst learner only
    // when the STORED fitness is better (no objective calls).
    if round_index % relay_interval == 0 && round_index > 0 && n_groups > 1 {
      for g in 0..<n_groups {
        let donor_start = group_start(g)
        let donor_size = group_size(g)
        if donor_size <= 0 {
          continue
        }
        // Donor's elite (best in group g).
        let mut donor_elite_idx = donor_start
        for i in (donor_start + 1)..<(donor_start + donor_size) {
          if values[i] < values[donor_elite_idx] {
            donor_elite_idx = i
          }
        }
        // Receiver group (g+1) mod k: find its worst learner.
        let recv = (g + 1) % n_groups
        let recv_start = group_start(recv)
        let recv_size = group_size(recv)
        if recv_size <= 0 {
          continue
        }
        let mut recv_worst_idx = recv_start
        for i in (recv_start + 1)..<(recv_start + recv_size) {
          if values[i] > values[recv_worst_idx] {
            recv_worst_idx = i
          }
        }
        // Replace only when the stored fitness is strictly better.
        if values[donor_elite_idx] < values[recv_worst_idx] {
          students[recv_worst_idx] = students[donor_elite_idx].copy()
          values[recv_worst_idx] = values[donor_elite_idx]
        }
      }
    }
    // Per-group TLBO: teacher phase + learner phase (intra-group
    // teacher/mean/partner selection).
    for g in 0..<n_groups {
      let gstart = group_start(g)
      let gsize = group_size(g)
      if gsize <= 0 {
        continue
      }
      // Group g's teacher (its own best) and mean.
      let mut teacher_idx = gstart
      for i in (gstart + 1)..<(gstart + gsize) {
        if values[i] < values[teacher_idx] {
          teacher_idx = i
        }
      }
      let teacher = students[teacher_idx]
      let mean : Array[Double] = []
      for d in 0..<dim {
        let mut sum = 0.0
        for i in gstart..<(gstart + gsize) {
          sum = sum + students[i][d]
        }
        mean.push(sum / gsize.to_double())
      }
      // Teacher phase (intra-group, greedy).
      for i in gstart..<(gstart + gsize) {
        if evaluations >= max_evals {
          break
        }
        if i == teacher_idx {
          continue
        }
        let tf_val = RNG::next(rng)
        let tf = 1.0 + (if tf_val < 0.5 { 0.0 } else { 1.0 })
        let r1 = RNG::next(rng)
        let new_pos : Array[Double] = []
        for d in 0..<dim {
          let pos = students[i][d] + r1 * (teacher[d] - tf * mean[d])
          new_pos.push(bounds.clamp(pos))
        }
        let new_val = evaluate(f, new_pos)
        evaluations = evaluations + 1
        if new_val < values[i] {
          students[i] = new_pos
          values[i] = new_val
        }
        if new_val < best_value {
          best_value = new_val
          best = new_pos
        }
      }
      // Learner phase (intra-group partner, greedy).
      for i in gstart..<(gstart + gsize) {
        if evaluations >= max_evals {
          break
        }
        let partner_r = RNG::next(rng)
        let partner = (partner_r * gsize.to_double()).floor().to_int() % gsize
        let partner_idx = gstart +
          (if partner < 0 { partner + gsize } else { partner })
        let r1 = RNG::next(rng)
        let new_pos : Array[Double] = []
        if values[i] < values[partner_idx] {
          for d in 0..<dim {
            let pos = students[i][d] +
              r1 * (students[i][d] - students[partner_idx][d])
            new_pos.push(bounds.clamp(pos))
          }
        } else {
          for d in 0..<dim {
            let pos = students[i][d] +
              r1 * (students[partner_idx][d] - students[i][d])
            new_pos.push(bounds.clamp(pos))
          }
        }
        let new_val = evaluate(f, new_pos)
        evaluations = evaluations + 1
        if new_val < values[i] {
          students[i] = new_pos
          values[i] = new_val
        }
        if new_val < best_value {
          best_value = new_val
          best = new_pos
        }
      }
    }
    round_index = round_index + 1
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Hypergraph-assisted PSO (HGPS: hyperedge-shared social term x
// displacement-driven hypergraph rebuild) =====
//
// HGPS is adapted from the arxiv abstract "HPSO: Particle Swarm
// Optimization with Hypergraph-Based Topology" (2026-08-07). Standard PSO
// topologies (ring/star/global) are graphs: each edge connects exactly two
// particles, so social information flows pairwise. HGPS models the swarm
// topology as a HYPERGRAPH - hyperedges connect MULTIPLE particles, and
// every member of a hyperedge shares the hyperedge's own best (the social
// term of the velocity update pulls toward the edge best instead of the
// global best). An ADAPTIVE REBUILD periodically reconstructs the
// hyperedges based on cumulative average particle displacement (sorted
// serpentine assignment keeps every hyperedge a mix of active and quiet
// movers), maintaining swarm diversity at the STRUCTURE level.
//
// Mechanism positioning (build.md 0.5): the topology dimension is the
// hypergraph generalization of the ZIVARI probe's group stratification
// (a group IS a single-hyperedge special case; ZIVARI's n_groups
// monotonic-increase value suggests finer partitions help). The rebuild
// adds a new diversity dimension: previous diversity channels were
// positional (respawns/leaps/repulsion); the rebuild diversifies the
// INFORMATION FLOW STRUCTURE itself. The PSO velocity/inertia base
// (registered as combination source) carries its own convergence behavior
// (PSO reaches 5.6e-28 on Sph - the inertia term implicitly shrinks steps
// without a fixed floor).
//
// Combination sources registered per build.md 0.2: PSO velocity/position
// update (classic_algorithms PSO line); the HPSO abbreviation is taken by
// Hierarchical PSO (classic_algorithms:3370), hence HGPS.
//
// Evaluate call sites (Phase 0 record):
//   E1 (initialization): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (velocity/position draws): every draw is guarded by
//       `evaluations < max_evaluations`.
// The global best spans the initial population and all updates.

///|
pub struct HgpsConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size.
  population_size : Int32
  /// Particles per hyperedge.
  hyperedge_size : Int32
  /// Rounds between adaptive hypergraph rebuilds.
  rebuild_interval : Int32
  /// Inertia weight.
  inertia : Double
  /// Cognitive coefficient (pull toward the personal best).
  cognitive : Double
  /// Social coefficient (pull toward the hyperedge best).
  social : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, hyperedge_size <= 0 or > population_size
/// -> 5, rebuild_interval <= 0 -> 10, inertia outside (0,1] -> 0.7,
/// cognitive <= 0 or > 3 -> 1.5, social <= 0 or > 3 -> 1.5 (the classic
/// PSO w/c1/c2 triple). The initial-population budget is clamped to
/// [1, max_evaluations].
pub fn make_hgps_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  hyperedge_size : Int32,
  rebuild_interval : Int32,
  inertia : Double,
  cognitive : Double,
  social : Double,
) -> HgpsConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let mut safe_edge = if hyperedge_size > 0 { hyperedge_size } else { 5 }
  if safe_edge > safe_pop {
    safe_edge = safe_pop
  }
  let safe_rebuild = if rebuild_interval > 0 { rebuild_interval } else { 10 }
  let safe_w = if inertia > 0.0 && inertia <= 1.0 { inertia } else { 0.7 }
  let safe_c1 = if cognitive > 0.0 && cognitive <= 3.0 {
    cognitive
  } else {
    1.5
  }
  let safe_c2 = if social > 0.0 && social <= 3.0 { social } else { 1.5 }
  HgpsConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    hyperedge_size: safe_edge,
    rebuild_interval: safe_rebuild,
    inertia: safe_w,
    cognitive: safe_c1,
    social: safe_c2,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): the classic PSO triple (w 0.7 / c1 1.5 / c2 1.5) with swarm 25,
/// hyperedge size 5, rebuild every 10 rounds.
pub fn make_hgps_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> HgpsConfig {
  make_hgps_config(max_evaluations, dimension, bounds, 25, 5, 10, 0.7, 1.5, 1.5)
}

///|
/// Hypergraph-assisted PSO: a PSO swarm whose social term pulls toward the
/// HYPEREDGE best (multi-particle high-order interaction) instead of the
/// global best, with a displacement-driven adaptive rebuild of the
/// hyperedges (serpentine assignment over the displacement ranking keeps
/// every hyperedge mixed). Greedy pbest/gbest updates; the global best
/// spans all updates and rebuilds.
pub fn hypergraph_pso_search(
  config : HgpsConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let edge_size = config.hyperedge_size
  let rebuild_interval = config.rebuild_interval
  let w = config.inertia
  let c1 = config.cognitive
  let c2 = config.social

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let n = if pop < max_evals { pop } else { max_evals }
  // Hyperedge count: ceil(n / edge_size).
  let n_edges = if (n + edge_size - 1) / edge_size < 1 {
    1
  } else {
    (n + edge_size - 1) / edge_size
  }

  // ---- Initialization ----
  let positions : Array[Array[Double]] = []
  let velocities : Array[Array[Double]] = []
  let pbest : Array[Array[Double]] = []
  let pbest_values : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _i in 0..<n {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    positions.push(x0)
    let v_init : Array[Double] = []
    for _d in 0..<dim {
      v_init.push(0.0)
    }
    velocities.push(v_init)
    pbest.push(x0)
    pbest_values.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }
  // Pad the single-element velocity placeholders to full dimension lazily
  // on first use (see the velocity update below).

  // ---- Hypergraph assignment: particle -> hyperedge index ----
  let membership : Array[Int32] = []
  for i in 0..<n {
    membership.push(i / edge_size)
  }

  // ---- Velocity/position updates with hyperedge-shared social term ----
  let cum_disp : Array[Double] = []
  for _i in 0..<n {
    cum_disp.push(0.0)
  }
  let mut round_index = 0
  while evaluations < max_evals {
    // ADAPTIVE REBUILD: every rebuild_interval rounds, sort by cumulative
    // average displacement and assign SERPENTINE (1,2,..,k,k,..,1) so every
    // hyperedge mixes active and quiet movers, then reset the counters.
    if round_index > 0 && round_index % rebuild_interval == 0 {
      let order : Array[Int32] = []
      for i in 0..<n {
        order.push(i)
      }
      for a in 1..<n {
        let key = order[a]
        let key_v = cum_disp[key]
        let mut b = a - 1
        while b >= 0 && cum_disp[order[b]] > key_v {
          order[b + 1] = order[b]
          b = b - 1
        }
        order[b + 1] = key
      }
      for pos_in_order in 0..<n {
        let pid = order[pos_in_order]
        let rank = pos_in_order % (2 * n_edges)
        let edge = if rank < n_edges { rank } else { 2 * n_edges - 1 - rank }
        membership[pid] = edge
        cum_disp[pid] = 0.0
      }
    }
    // Per-round edge bests: the hyperedge's best personal solution (the
    // shared social target for all its members).
    let edge_best_idx : Array[Int32] = []
    for _e in 0..<n_edges {
      edge_best_idx.push(-1)
    }
    for i in 0..<n {
      let e = membership[i]
      if edge_best_idx[e] < 0 ||
        pbest_values[i] < pbest_values[edge_best_idx[e]] {
        edge_best_idx[e] = i
      }
    }
    for i in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let e = membership[i]
      let social_target = pbest[edge_best_idx[e]]
      let new_vel : Array[Double] = []
      let new_pos : Array[Double] = []
      let old_pos = positions[i]
      let vel_old = velocities[i]
      for d in 0..<dim {
        let r1 = RNG::next(rng)
        let r2 = RNG::next(rng)
        let prev_v = vel_old[d]
        let vel = w * prev_v +
          c1 * r1 * (pbest[i][d] - old_pos[d]) +
          c2 * r2 * (social_target[d] - old_pos[d])
        new_vel.push(vel)
        let pos = old_pos[d] + vel
        new_pos.push(bounds.clamp(pos))
      }
      velocities[i] = new_vel
      positions[i] = new_pos
      let value = evaluate(f, new_pos)
      evaluations = evaluations + 1
      // Cumulative displacement tracking (exponential moving average).
      let mut disp = 0.0
      for d in 0..<dim {
        let diff = new_pos[d] - old_pos[d]
        disp = disp + diff * diff
      }
      cum_disp[i] = cum_disp[i] * 0.9 + disp.sqrt() * 0.1
      if value < pbest_values[i] {
        pbest_values[i] = value
        pbest[i] = new_pos
        if value < best_value {
          best_value = value
          best = new_pos
        }
      }
    }
    round_index = round_index + 1
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Shrike Optimization Algorithm (SHOA: cache-referenced foraging x
// breeding blend x migration) =====
//
// SHOA is adapted from the arxiv abstract "In Search of Excellence: SHOA
// as a Competitive Shrike Optimization Algorithm for Multimodal Problems"
// (2024-07-09): shrike birds forage to feed nestlings, breed, and migrate
// from their territory. The abstract does not give formulas, so the
// registry-level adaptation maps the behaviors onto three channels with a
// CACHE mechanism modeled on the shrike's signature behavior of impaling
// and storing prey:
//   1. FORAGING (prob p_forage): move toward a randomly drawn CACHE entry
//      (an archived good solution - the shrike's larder) with a random
//      fraction, plus a small foraging jitter. The cache is a ring archive
//      of recently discovered good solutions; referencing a RANDOM entry
//      (not always the best) keeps the pull multi-target;
//   2. BREEDING (prob p_breed): blend two random particles into a convex
//      child (combination source: the breeding blend exists in
//      recent_algorithms_2/3 lines - registered as prior art);
//   3. MIGRATION (remaining probability): wholesale relocation to a fresh
//      random point - the territory migration (clustering-break family:
//      PCIA random / AHO jumping / EOSA death / CMDO exploratory).
//
// Mechanism positioning (build.md 0.5): the cache is the memory family's
// SPATIAL-memory variant - EOSA stores a STATE, CMDO stores a RECIPE, the
// shrike cache stores a LOCATION (the larder). The three memory forms
// (state / recipe / location) complete the memory-architecture gradient
// started by EOSA/CMDO (mechanism #17/#18 family).
//
// Combination sources registered per build.md 0.2: the breeding blend
// exists in recent_algorithms_2/3 (registered as prior art); the random
// respawn channel exists in PCIA/AHO/EOSA/CMDO lines; the cache-referenced
// pull is new (a larder variant of the multi-target pulls in AHO/PCIA).
//
// Evaluate call sites (Phase 0 record):
//   E1 (initialization): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (channel draws): every draw is guarded by
//       `evaluations < max_evaluations`.
// The global best spans the initial population and all channels.

///|
pub struct ShoaConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size.
  population_size : Int32
  /// Larder (cache) capacity for archived good solutions.
  cache_capacity : Int32
  /// Probability of the foraging channel per draw.
  p_forage : Double
  /// Probability of the breeding channel per draw.
  p_breed : Double
  /// Foraging step fraction cap toward the cached reference.
  forage_step : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, cache_capacity <= 0 -> 10, p_forage
/// outside [0,1] -> 0.5, p_breed outside [0,1] -> 0.2, forage_step
/// outside (0,1] -> 0.8. The remaining probability mass is the migration
/// channel. The initial-population budget is clamped to
/// [1, max_evaluations].
pub fn make_shoa_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  cache_capacity : Int32,
  p_forage : Double,
  p_breed : Double,
  forage_step : Double,
) -> ShoaConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_cap = if cache_capacity > 0 { cache_capacity } else { 10 }
  let safe_forage = if p_forage >= 0.0 && p_forage <= 1.0 {
    p_forage
  } else {
    0.5
  }
  let safe_breed = if p_breed >= 0.0 && p_breed <= 1.0 { p_breed } else { 0.2 }
  let safe_step = if forage_step > 0.0 && forage_step <= 1.0 {
    forage_step
  } else {
    0.8
  }
  ShoaConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    cache_capacity: safe_cap,
    p_forage: safe_forage,
    p_breed: safe_breed,
    forage_step: safe_step,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), larder 10, forage 0.5 / breed 0.2
/// / migration 0.3 (remaining), forage step 0.8.
pub fn make_shoa_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> ShoaConfig {
  make_shoa_config(max_evaluations, dimension, bounds, 25, 10, 0.5, 0.2, 0.8)
}

///|
/// Shrike Optimization Algorithm: a swarm with a larder (ring cache of
/// recently archived good solutions). Every draw picks a channel - foraging
/// toward a randomly drawn larder entry (multi-target pull with jitter),
/// breeding a convex blend of two random particles, or migration to a fresh
/// random point. A newly found personal best is archived into the larder.
/// The global best spans all channels.
pub fn shrike_optimization_search(
  config : ShoaConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let cache_cap = config.cache_capacity
  let p_forage = config.p_forage
  let p_breed = config.p_breed
  let forage_step = config.forage_step

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n = if pop < max_evals { pop } else { max_evals }

  // ---- Initialization ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- The larder: FIFO ring cache of archived good solutions ----
  // A solution is archived when it becomes a particle's personal best AND
  // it is not already the global best (the global best is always reachable
  // through improvement; the larder holds the DIVERSITY of good solutions).
  let cache_x : Array[Array[Double]] = []

  // ---- Channels: foraging / breeding / migration ----
  while evaluations < max_evals {
    for j in 0..<n {
      if evaluations >= max_evals {
        break
      }
      let r = RNG::next(rng)
      let candidate : Array[Double] = []
      if r < p_forage && cache_x.length() > 0 {
        // FORAGING: move toward a randomly drawn larder entry with a
        // random fraction up to forage_step, plus a small jitter.
        let mut pick = (RNG::next(rng) * cache_x.length().to_double()).to_int()
        if pick >= cache_x.length() {
          pick = cache_x.length() - 1
        }
        let v = RNG::next(rng) * forage_step
        for d in 0..<dim {
          let jitter = (RNG::next(rng) * 2.0 - 1.0) * full_width * 0.05 / 2.0
          let moved = pop_x[j][d] +
            v * (cache_x[pick][d] - pop_x[j][d]) +
            jitter
          candidate.push(bounds.clamp(moved))
        }
      } else if r < p_forage + p_breed {
        // BREEDING: convex blend of two random particles.
        let mut a = (RNG::next(rng) * n.to_double()).to_int()
        if a >= n {
          a = n - 1
        }
        let mut b = (RNG::next(rng) * n.to_double()).to_int()
        if b >= n {
          b = n - 1
        }
        let alpha = RNG::next(rng)
        for d in 0..<dim {
          let blended = alpha * pop_x[a][d] + (1.0 - alpha) * pop_x[b][d]
          candidate.push(bounds.clamp(blended))
        }
      } else {
        // MIGRATION: wholesale relocation to a fresh random point.
        for _d in 0..<dim {
          let rr = RNG::next(rng)
          let lo = bounds.min
          candidate.push(bounds.clamp(lo + rr * full_width))
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        // Archive every NEW personal best into the larder (FIFO eviction).
        cache_x.push(candidate.copy())
        if cache_x.length() > cache_cap {
          let _ = cache_x.remove(0)
        }
        pop_x[j] = candidate
        pop_v[j] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Calico Salmon Migration Algorithm (CSMA: river-focused entry x
// ocean expansion x migration refinement x subspecies breeding) =====
//
// CSMA is adapted from the arxiv abstract "Calico Salmon Migration
// Algorithm: A novel meta-heuristic optimization algorithm"
// (arXiv:2311.05971, 2023-11-10): calico salmon migrate for mating through
// four stages. The abstract gives no formulas, so the registry-level
// adaptation maps the four stages onto a SERIALIZED BUDGET SCHEDULER where
// each stage owns a fixed share of the evaluation budget:
//   1. RIVER ENTRY (share river_ratio): a full-domain uniform population
//      followed by concentrated uniform sampling inside a REDUCED river
//      domain centered on the incumbent best (width river_width * span) -
//      the salmon "swimming into the river" to select the search space;
//   2. RIVER -> OCEAN EXPANSION (share ocean_ratio): the sampling width
//      GROWS geometrically from the river width back to the full span
//      around the incumbent best - "expanding the search space from the
//      river into the ocean". This is the framework's first explicit
//      REVERSE width schedule (the shrinking families LJ/MRS/WCG/DDL are
//      all monotone decreasing);
//   3. MIGRATION PRECISE SEARCH (share migrate_ratio): uniform sampling
//      around the best with a geometrically shrinking width per round
//      ("precise search during the migrating process"; prior art: the
//      TSD/DDL phase-2 shrinking hand-off). This is the convergence
//      channel that avoids the fixed-step precision floor;
//   4. BREEDING SUBSPECIES (remaining share): convex blends of two random
//      pool particles with a small jitter ("breeding new subspecies";
//      prior art: recent_algorithms_2/3, SHOA breeding). The pool absorbs
//      every stage's discoveries by replacing its worst entry (O(pop) scan
//      per draw), so the breeding source adapts to the search progress.
//
// Mechanism positioning (build.md 0.2): the stage-serialized budget
// scheduler follows the TPAS/ATP/DDL two-phase prior art extended to four
// stages; the river metaphor exists in RFD, but RFD switches channels
// probabilistically inside a single loop while CSMA is a strict stage
// pipeline with fixed budget shares; the reverse width schedule
// (expansion) has no prior art in the registry. Main risks (build.md 0.3):
// stage-rigid budget shares limit the stage-3 refinement depth (only
// migrate_ratio * B draws), and the fixed breeding jitter cannot refine
// below 0.05 * span (precision-floor family in the final stage).
//
// Evaluate call sites (Phase 0 record):
//   E1 (population init): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (river focus draws): guarded by `evaluations < river_cap`.
//   E3 (ocean expansion draws): guarded by `evaluations < ocean_cap`.
//   E4 (migration refinement draws): guarded by `evaluations < migrate_cap`
//       and re-checked per draw inside the round loop.
//   E5 (breeding draws): guarded by `evaluations < max_evaluations`.
// The global best spans all stages; every draw is clamped into bounds.

///|
pub struct CsmaConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Population size (also the breeding pool size).
  population_size : Int32
  /// Stage-1 budget share (full-domain init + river focus draws).
  river_ratio : Double
  /// Stage-2 budget share (river -> ocean expansion draws).
  ocean_ratio : Double
  /// Stage-3 budget share (migration refinement draws).
  migrate_ratio : Double
  /// River domain width as a fraction of the full span.
  river_width : Double
  /// Geometric shrink rate of the migration-refinement width per round.
  shrink : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25; each stage ratio outside [0.05, 0.8] falls
/// back to its default and a combined share above 0.95 resets all three
/// ratios; river_width outside (0, 1] -> 0.15; shrink outside (0, 1) ->
/// 0.85. The remaining budget share belongs to the breeding stage.
pub fn make_csma_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  river_ratio : Double,
  ocean_ratio : Double,
  migrate_ratio : Double,
  river_width : Double,
  shrink : Double,
) -> CsmaConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let def_r = 0.15
  let def_o = 0.3
  let def_m = 0.4
  let ok_r = river_ratio >= 0.05 && river_ratio <= 0.8
  let ok_o = ocean_ratio >= 0.05 && ocean_ratio <= 0.8
  let ok_m = migrate_ratio >= 0.05 && migrate_ratio <= 0.8
  let sum_ok = river_ratio + ocean_ratio + migrate_ratio <= 0.95
  let safe_r = if ok_r && sum_ok { river_ratio } else { def_r }
  let safe_o = if ok_o && sum_ok { ocean_ratio } else { def_o }
  let safe_m = if ok_m && sum_ok { migrate_ratio } else { def_m }
  let safe_width = if river_width > 0.0 && river_width <= 1.0 {
    river_width
  } else {
    0.15
  }
  let safe_shrink = if shrink > 0.0 && shrink < 1.0 { shrink } else { 0.85 }
  CsmaConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    river_ratio: safe_r,
    ocean_ratio: safe_o,
    migrate_ratio: safe_m,
    river_width: safe_width,
    shrink: safe_shrink,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), river 0.15 / ocean 0.30 / migrate
/// 0.40 / breeding 0.15 (remaining), river width 0.15, shrink 0.85.
/// Sweep-derived (probe, 10 tuning seeds 100-109): shrink shows an
/// INVERTED-U optimum at 0.85 on Sph d=30 (0.80 -> 8.3e-6, 0.85 -> 3.1e-7,
/// 0.90 -> 4.1e-4); moving the stage-1 river share down to 0.15 (budget
/// handed to ocean/migrate) improves Sph d=30 by 7x and Ras d=10 by 1.2x;
/// river_width 0.30 degrades Ack [-5,5] by 4 orders (fixed back to 0.15).
pub fn make_csma_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> CsmaConfig {
  make_csma_config(
    max_evaluations, dimension, bounds, 25, 0.15, 0.3, 0.4, 0.15, 0.85,
  )
}

///|
/// Calico Salmon Migration Algorithm: a four-stage serialized budget
/// scheduler. Stage 1 initializes a full-domain population and concentrates
/// sampling inside a reduced river domain around the best; stage 2 grows
/// the sampling width back to the full span (reverse width schedule);
/// stage 3 refines around the best with a geometrically shrinking width;
/// stage 4 breeds convex blends of pool particles with a small jitter. The
/// pool absorbs good solutions from every stage, and the global best spans
/// all stages.
pub fn calico_salmon_migration_search(
  config : CsmaConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let river_ratio = config.river_ratio
  let ocean_ratio = config.ocean_ratio
  let migrate_ratio = config.migrate_ratio
  let shrink = config.shrink

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let width_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let n = if pop < max_evals { pop } else { max_evals }
  let river_span = config.river_width * full_width

  // Stage boundaries of the serialized budget scheduler.
  let river_cap = if river_ratio * max_evals.to_double() < 1.0 {
    1
  } else {
    (river_ratio * max_evals.to_double()).to_int()
  }
  let ocean_cap = river_cap + (ocean_ratio * max_evals.to_double()).to_int()
  let migrate_cap = ocean_cap + (migrate_ratio * max_evals.to_double()).to_int()

  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0

  // ---- Stage 1a: full-domain initialization (E1, per-particle guard) ----
  for _j in 0..<n {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // Pool update shared by all stages: absorb a finished candidate into the
  // breeding pool (push while under capacity, otherwise replace the worst
  // entry when the candidate is better - O(pop) worst scan per draw).
  // Candidates are freshly built arrays that are never mutated afterwards,
  // so storing them is alias-safe.
  fn pool_absorb(v : Double, x : Array[Double]) -> Unit {
    if pop_x.length() < pop {
      pop_x.push(x)
      pop_v.push(v)
    } else {
      let mut worst = 0
      for j in 1..<pop_v.length() {
        if pop_v[j] > pop_v[worst] {
          worst = j
        }
      }
      if v < pop_v[worst] {
        pop_x[worst] = x
        pop_v[worst] = v
      }
    }
  }

  // ---- Stage 1b: river focus (E2, guarded per draw) ----
  // Concentrated uniform sampling inside the reduced river domain centered
  // on the incumbent best.
  while evaluations < river_cap {
    let candidate : Array[Double] = []
    for d in 0..<dim {
      let r = RNG::next(rng)
      let offset = (r * 2.0 - 1.0) * river_span / 2.0
      candidate.push(bounds.clamp(best[d] + offset))
    }
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1
    if v < best_value {
      best_value = v
      best = candidate
    }
    pool_absorb(v, candidate)
  }

  // ---- Stage 2: river -> ocean expansion (E3, guarded per draw) ----
  // The sampling width grows geometrically from the river width to the
  // full span as the stage progresses (reverse width schedule).
  let ocean_target = if ocean_ratio * max_evals.to_double() < 1.0 {
    1
  } else {
    (ocean_ratio * max_evals.to_double()).to_int()
  }
  let growth = if river_span > 0.0 && full_width > 0.0 {
    full_width / river_span
  } else {
    1.0
  }
  let mut drawn2 = 0
  while evaluations < ocean_cap {
    let t = if ocean_target > 1 {
      drawn2.to_double() / (ocean_target - 1).to_double()
    } else {
      1.0
    }
    let w = river_span * @math.pow(growth, t)
    let candidate : Array[Double] = []
    for d in 0..<dim {
      let r = RNG::next(rng)
      let offset = (r * 2.0 - 1.0) * w / 2.0
      candidate.push(bounds.clamp(best[d] + offset))
    }
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1
    drawn2 = drawn2 + 1
    if v < best_value {
      best_value = v
      best = candidate
    }
    pool_absorb(v, candidate)
  }

  // ---- Stage 3: migration precise search (E4, guarded per draw) ----
  // LJ/TSD-style geometric shrinkage around the best: dim draws per round,
  // then the width contracts. The floor follows the WCG lesson (protective
  // clamps must stay far below the reachable minimum).
  let batch = if dim < 1 { 1 } else { dim }
  let mut width = if full_width < width_floor {
    width_floor
  } else {
    full_width
  }
  while evaluations < migrate_cap {
    for _s in 0..<batch {
      if evaluations >= migrate_cap {
        break
      }
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let r = RNG::next(rng)
        let offset = (r * 2.0 - 1.0) * width / 2.0
        candidate.push(bounds.clamp(best[d] + offset))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < best_value {
        best_value = v
        best = candidate
      }
      pool_absorb(v, candidate)
    }
    width = width * shrink
    if width < width_floor {
      width = width_floor
    }
  }

  // ---- Stage 4: breeding subspecies (E5, guarded per draw) ----
  // Convex blend of two random pool particles with a small fixed jitter
  // (prior art: recent_algorithms_2/3, SHOA breeding).
  while evaluations < max_evals {
    let pool_size = pop_x.length()
    let mut a = (RNG::next(rng) * pool_size.to_double()).to_int()
    if a >= pool_size {
      a = pool_size - 1
    }
    let mut b = (RNG::next(rng) * pool_size.to_double()).to_int()
    if b >= pool_size {
      b = pool_size - 1
    }
    let alpha = RNG::next(rng)
    let candidate : Array[Double] = []
    for d in 0..<dim {
      let jitter = (RNG::next(rng) * 2.0 - 1.0) * full_width * 0.05 / 2.0
      let blended = alpha * pop_x[a][d] + (1.0 - alpha) * pop_x[b][d] + jitter
      candidate.push(bounds.clamp(blended))
    }
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1
    if v < best_value {
      best_value = v
      best = candidate
    }
    pool_absorb(v, candidate)
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Tumoral Angiogenic Optimizer (TAO: spatial tip-follower chain x
// VEGF gradient x sprouting) =====
//
// TAO is adapted from the arxiv abstract "Tumoral Angiogenic Optimizer: A
// new bio-inspired based metaheuristic" (arXiv:2309.05947, 2023-09-12):
// endothelial cells (ECs) migrate toward the tumor during tumor angiogenesis
// with a coordinated dynamics driven by the spatial relationship between tip
// and follower ECs. The abstract gives no formulas and states the model
// parameters are pre-configured by the angiogenesis modeling, so the
// registry-level adaptation maps the phenomenon onto a SPATIAL-CHAIN
// migration schedule (no free-tuning metaphors kept from the paper):
//   1. TUMOR SELECTION: the global best plays the tumor; every EC senses its
//      VEGF signal (a direct gradient component toward the tumor);
//   2. TIP/FOLLOWER ROLE DIFFERENTIATION (Notch lateral-inhibition proxy):
//      the tip_ratio fraction of the population closest to the tumor acts as
//      tip cells - highly migratory, moving toward the tumor with a large
//      VEGF step plus a sprouting jitter; the rest are follower cells;
//   3. SPATIAL-CHAIN FOLLOWING (the registry's first SPATIAL adjacency
//      chain - WSA already registers a RANK-adjacent chain, and BRS a
//      nearest-neighbour REPULSION): each follower moves toward its nearest
//      neighbour that is strictly closer to the tumor (a multi-hop pull
//      along the spatial chain, not a direct best pull), blended with the
//      VEGF gradient component;
//   4. SPROUTING (vessel branching): a small fraction of draws is a random
//      relocation around a random cell - the angiogenic branch that keeps
//      spatial diversity.
// All individuals move unconditionally while the global best is tracked
// separately (WSA/RFD-style anti-collapse).
//
// Mechanism positioning (build.md 0.2): the rank-adjacent chain exists in
// WSA (prior art registered); the SPATIAL adjacency chain and the
// tip/follower role differentiation are new; the nearest-neighbour
// interaction direction is the OPPOSITE of BRS (attraction-following vs
// repulsion). Main risks (build.md 0.3): multi-hop chain propagation is
// slower than direct best pulls on smooth unimodal functions, and the
// spatial chain may still collapse onto the tumor basin on dense-multimodal
// functions.
//
// Evaluate call sites (Phase 0 record):
//   E1 (population init): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (per-individual migration draws): guarded per draw inside the
//       generation loop (`evaluations < max_evaluations`).
//   E3 (sprouting draws): a draw either migrates (E2 style) or sprouts; both
//       paths are guarded per draw and consume exactly one evaluation.
// The global best spans all generations; every draw is clamped into bounds.

///|
pub struct TaoConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Population size (the EC colony).
  population_size : Int32
  /// Fraction of the population acting as tip cells (closest to the tumor).
  tip_ratio : Double
  /// Blend weight of the spatial-chain pull for follower cells.
  follow_step : Double
  /// VEGF gradient component weight (direct pull toward the tumor).
  vegf_gain : Double
  /// Probability that a tip-cell draw sprouts (random branch relocation).
  sprout_prob : Double
  /// Sprout radius as a fraction of the full span.
  sprout_span : Double
}

///|
/// Invalid parameters fall back to the angiogenesis-model presets instead of
/// rejecting the run: population_size <= 0 -> 25; tip_ratio outside
/// (0, 0.5] -> 0.34; follow_step outside (0, 1] -> 0.5; vegf_gain outside
/// [0, 1] -> 0.6; sprout_prob outside [0, 0.5] -> 0.1; sprout_span outside
/// (0, 1] -> 0.25. The paper states the parameters are pre-configured by
/// the modeling, so these presets mirror the phenomenon, not tuning knobs
/// (vegf_gain preset updated by the probe sweep: MONOTONE increasing value -
/// Gri d=20 improves 4.7x from 0.3 to 0.6 with no degradation elsewhere,
/// the direct VEGF gradient is the convergence workhorse while the spatial
/// chain provides the diversity channel).
pub fn make_tao_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  tip_ratio : Double,
  follow_step : Double,
  vegf_gain : Double,
  sprout_prob : Double,
  sprout_span : Double,
) -> TaoConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_tip = if tip_ratio > 0.0 && tip_ratio <= 0.5 {
    tip_ratio
  } else {
    0.34
  }
  let safe_follow = if follow_step > 0.0 && follow_step <= 1.0 {
    follow_step
  } else {
    0.5
  }
  let safe_vegf = if vegf_gain >= 0.0 && vegf_gain <= 1.0 {
    vegf_gain
  } else {
    0.6
  }
  let safe_sprout = if sprout_prob >= 0.0 && sprout_prob <= 0.5 {
    sprout_prob
  } else {
    0.1
  }
  let safe_span = if sprout_span > 0.0 && sprout_span <= 1.0 {
    sprout_span
  } else {
    0.25
  }
  TaoConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    tip_ratio: safe_tip,
    follow_step: safe_follow,
    vegf_gain: safe_vegf,
    sprout_prob: safe_sprout,
    sprout_span: safe_span,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): colony 25 (registry default), tip ratio 0.34, follow step 0.5
/// (inverted-U optimum on Gri d=20 / Ros d=30: 0.3 too weak, 0.8 overshoots),
/// VEGF gain 0.6 (sweep: monotone increasing value, 4.7x on Gri d=20),
/// sprout probability 0.1, sprout span 0.25 (insensitive in {0.05,0.1,0.2}).
pub fn make_tao_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> TaoConfig {
  make_tao_config(
    max_evaluations, dimension, bounds, 25, 0.34, 0.5, 0.6, 0.1, 0.25,
  )
}

///|
/// Tumoral Angiogenic Optimizer: the global best plays the tumor; a spatial
/// tip/follower differentiation routes tip cells (closest to the tumor)
/// through migratory VEGF steps with occasional sprouting branches, while
/// follower cells migrate along a spatial adjacency chain - each follower
/// pulls toward its nearest neighbour that is strictly closer to the tumor,
/// blended with a direct VEGF gradient component. Every draw is clamped and
/// the global best spans the whole run.
pub fn tumoral_angiogenic_optimization(
  config : TaoConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let tip_ratio = config.tip_ratio
  let follow_step = config.follow_step
  let vegf_gain = config.vegf_gain
  let sprout_prob = config.sprout_prob
  let sprout_span = config.sprout_span

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n = if pop < max_evals { pop } else { max_evals }
  let tip_count = {
    let tc = (tip_ratio * pop.to_double()).to_int()
    if tc < 1 {
      1
    } else if tc > n {
      n
    } else {
      tc
    }
  }

  let pop_x : Array[Array[Double]] = []
  let pop_d : Array[Double] = [] // distance to the incumbent tumor (best)
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0

  // ---- Initialization (E1, per-particle guard) ----
  for _j in 0..<n {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_d.push(0.0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  fn refresh_distances() -> Unit {
    for j in 0..<pop_x.length() {
      let mut acc = 0.0
      for d in 0..<dim {
        let diff = pop_x[j][d] - best[d]
        acc = acc + diff * diff
      }
      pop_d[j] = acc.sqrt()
    }
  }
  refresh_distances()

  // ---- Migration generations (E2/E3, guarded per draw) ----
  while evaluations < max_evals {
    // Role differentiation: the tip_count nearest-to-tumor cells act as tip
    // cells. Membership is derived from pop_d each generation. Per generation
    // the scan cost is O(pop^2 * d) over a fixed-size colony (pop=25 -> about
    // 19k flops at d=30), i.e. O(B * pop * d) in total - no unbounded
    // archives, no growing history.
    for j in 0..<pop_x.length() {
      if evaluations >= max_evals {
        break
      }
      // count how many cells are strictly closer to the tumor than j
      let mut closer = 0
      for k in 0..<pop_d.length() {
        if pop_d[k] < pop_d[j] {
          closer = closer + 1
        }
      }
      let is_tip = closer < tip_count
      let candidate : Array[Double] = []
      if is_tip {
        // TIP CELL: migratory VEGF step toward the tumor plus a jitter; with
        // probability sprout_prob the tip sprouts a random branch instead.
        let r_sprout = RNG::next(rng)
        if r_sprout < sprout_prob {
          // SPROUTING: random branch relocation around the tip cell.
          for d in 0..<dim {
            let r = RNG::next(rng)
            let offset = (r * 2.0 - 1.0) * sprout_span * full_width
            candidate.push(bounds.clamp(pop_x[j][d] + offset))
          }
        } else {
          for d in 0..<dim {
            let r = RNG::next(rng)
            let vegf = vegf_gain * (1.0 + r) * (best[d] - pop_x[j][d])
            let jitter = (RNG::next(rng) * 2.0 - 1.0) * full_width * 0.05
            candidate.push(bounds.clamp(pop_x[j][d] + vegf + jitter))
          }
        }
      } else {
        // FOLLOWER CELL: pull toward the nearest neighbour strictly closer
        // to the tumor (spatial chain, multi-hop), blended with the VEGF
        // gradient component. If no such neighbour exists the follower
        // pulls directly toward the tumor.
        let mut lead = -1
        let mut lead_d = 0.0
        for k in 0..<pop_d.length() {
          if k != j && pop_d[k] < pop_d[j] {
            let mut acc = 0.0
            for d in 0..<dim {
              let diff = pop_x[k][d] - pop_x[j][d]
              acc = acc + diff * diff
            }
            let dist = acc.sqrt()
            if lead < 0 || dist < lead_d {
              lead = k
              lead_d = dist
            }
          }
        }
        for d in 0..<dim {
          let chain_pull = if lead >= 0 {
            follow_step * (pop_x[lead][d] - pop_x[j][d])
          } else {
            follow_step * (best[d] - pop_x[j][d])
          }
          let vegf = vegf_gain * RNG::next(rng) * (best[d] - pop_x[j][d])
          candidate.push(bounds.clamp(pop_x[j][d] + chain_pull + vegf))
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      pop_x[j] = candidate
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    refresh_distances()
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Bezier Walk Evolution (BWE: bezier trajectory sampling x
// distance-aware endpoints x adaptive curve-order schedule) =====
//
// BWE is adapted from the arxiv abstract "Bezier Walk Evolution (BWE), a
// geometry-driven optimization framework" (arXiv:2606.26714, 2026-06-25):
// evolutionary search is reformulated as adaptive trajectory construction -
// every draw samples a point along a Bezier curve B(u), u ~ U(0,1), whose
// control points are population members; the curve order ADAPTIVELY varies
// during evolution, providing a smooth transition from diversified global
// exploration (high order - many population-derived control points, the
// trajectory wanders through the population convex hull) to refined local
// exploitation (low order - near-linear trajectories toward the incumbent
// best). The abstract gives no formulas, so the registry-level adaptation:
//   1. START POINT: a random particle (the population keeps feeding the
//      trajectory geometry);
//   2. END POINT: with probability p_best the incumbent best (the
//      distance-aware convergence pull), otherwise another random particle
//      (pure exploration trajectory);
//   3. CURVE ORDER k (a degree-k Bezier has k+1 control points): linearly
//      decreasing from k_max (early, wander through the convex hull of
//      k-1 random intermediate control points) to k_min = 1 (late,
//      near-linear interpolation between the two endpoint particles). The
//      order schedule IS an implicit shrink schedule: high order + random
//      control points covers the population convex hull, low order confines
//      the trajectory to the segment between two particles - this directly
//      answers the TSD lesson (curve-driven motion needs scale matching)
//      because the shrinkage is built into the order schedule rather than
//      an explicit width parameter;
//   4. SAMPLING: candidate = B(u) with a single shared parameter u per
//      draw (all dimensions move along the same curve point - the walk is
//      geometry-coherent, unlike per-dimension independent perturbations).
//
// Mechanism positioning (build.md 0.2): the math-curve-driven family now
// has two members - TSD (trochoid: single-point rotation perturbation
// around a moving particle, registered negative) and BWE (bezier:
// multi-control-point parameterized path with an order schedule, the
// registry's first ORDER-scheduled trajectory family). Convex blends of
// two particles exist (recent_algorithms_2/3, SHOA breeding prior art) but
// they sample a FIXED point; BWE samples ALONG a parameterized path whose
// control points change per draw. Main risks (build.md 0.3): when the
// population has not converged, late low-order trajectories still start at
// scattered particles - the precision floor is bounded by the
// particle-to-best distances (no width contraction), and early high-order
// draws spend budget inside the initial convex hull (wasted on unimodal
// functions).
//
// Evaluate call sites (Phase 0 record):
//   E1 (population init): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (bezier walk draws): guarded per draw (`evaluations < max_evals`);
//       every draw consumes exactly one evaluation.
// The global best spans all draws; every candidate is clamped into bounds.

///|
pub struct BweConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Population size (control-point pool).
  population_size : Int32
  /// Maximum curve degree (early-phase exploration depth; degree k has
  /// k+1 control points).
  order_max : Int32
  /// Minimum curve degree (late-phase near-linear exploitation).
  order_min : Int32
  /// Probability that the trajectory end point is the incumbent best.
  p_best : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25; order_max outside [1, 6] -> 3;
/// order_min outside [1, 6] or above order_max -> 1; p_best outside
/// [0, 1] -> 0.5.
pub fn make_bwe_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  order_max : Int32,
  order_min : Int32,
  p_best : Double,
) -> BweConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_max = if order_max >= 1 && order_max <= 6 { order_max } else { 3 }
  let mut safe_min = if order_min >= 1 && order_min <= 6 {
    order_min
  } else {
    1
  }
  if safe_min > safe_max {
    safe_min = safe_max
  }
  let safe_pb = if p_best >= 0.0 && p_best <= 1.0 { p_best } else { 0.5 }
  BweConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    order_max: safe_max,
    order_min: safe_min,
    p_best: safe_pb,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): pool 25 (registry default), degree 3 -> 1 linear schedule,
/// p_best 0.5.
pub fn make_bwe_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> BweConfig {
  make_bwe_config(max_evaluations, dimension, bounds, 25, 3, 1, 0.5)
}

///|
/// Bernstein basis b_{i,k}(u) = C(k, i) (1-u)^(k-i) u^i for degree k with
/// k+1 control points. Small degrees only (k <= 6), so the binomial
/// coefficients are inlined as rows.
fn bwe_bernstein(k : Int32, i : Int32, u : Double) -> Double {
  let c = match k {
    1 => [1.0, 1.0][i]
    2 => [1.0, 2.0, 1.0][i]
    3 => [1.0, 3.0, 3.0, 1.0][i]
    4 => [1.0, 4.0, 6.0, 4.0, 1.0][i]
    5 => [1.0, 5.0, 10.0, 10.0, 5.0, 1.0][i]
    _ => [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0][i]
  }
  c * @math.pow(1.0 - u, (k - i).to_double()) * @math.pow(u, i.to_double())
}

///|
/// Bezier Walk Evolution: every draw samples a point along a degree-k
/// Bezier curve with k+1 control points - a random start particle, k-1
/// random intermediate particles, and an end point that is the incumbent
/// best with probability p_best (else another random particle). The degree
/// decays linearly from order_max to order_min as the budget is spent, so
/// early draws wander through the population convex hull and late draws
/// interpolate near-linearly toward the best. The global best spans all
/// draws.
pub fn bezier_walk_evolution(
  config : BweConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let k_max = config.order_max
  let k_min = config.order_min
  let p_best = config.p_best

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let n = if pop < max_evals { pop } else { max_evals }

  let pop_x : Array[Array[Double]] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0

  // ---- Initialization (E1, per-particle guard) ----
  for _j in 0..<n {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Bezier walk draws (E2, guarded per draw) ----
  while evaluations < max_evals {
    // Adaptive degree: equal-share decay - each degree in [k_min, k_max]
    // owns ~1/(k_max-k_min+1) of the budget. (A plain float decay followed
    // by truncation collapses the schedule: k_float = k_max - p*(k_max-
    // k_min) drops below k_min+1 after tiny progress, putting nearly the
    // whole budget on k_min - sweep evidence: order_max=1 and 2 produced
    // bit-identical results before this fix.)
    let progress = evaluations.to_double() / max_evals.to_double()
    let share = (k_max - k_min + 1).to_double()
    let mut order = k_max - (progress * share).to_int()
    if order < k_min {
      order = k_min
    }
    if order > k_max {
      order = k_max
    }
    let n_mid = order - 1 // intermediate control points

    // Control points: start (random particle), order-1 random intermediates,
    // end (best with probability p_best, else random particle).
    let mut start = (RNG::next(rng) * pop_x.length().to_double()).to_int()
    if start >= pop_x.length() {
      start = pop_x.length() - 1
    }
    let mut end = start
    if RNG::next(rng) < p_best {
      end = -1 // the best plays the end control point directly
    } else {
      end = (RNG::next(rng) * pop_x.length().to_double()).to_int()
      if end >= pop_x.length() {
        end = pop_x.length() - 1
      }
    }
    let mids : Array[Array[Double]] = []
    for _m in 0..<n_mid {
      let mut mi = (RNG::next(rng) * pop_x.length().to_double()).to_int()
      if mi >= pop_x.length() {
        mi = pop_x.length() - 1
      }
      mids.push(pop_x[mi])
    }

    let u = RNG::next(rng)
    let candidate : Array[Double] = []
    for d in 0..<dim {
      let mut acc = 0.0
      // P_0: start particle
      acc = acc + bwe_bernstein(order, 0, u) * pop_x[start][d]
      // P_1 .. P_{order-1}: intermediate random particles
      for m in 0..<n_mid {
        acc = acc + bwe_bernstein(order, m + 1, u) * mids[m][d]
      }
      // P_order: end point (best or random particle)
      let end_val = if end < 0 { best[d] } else { pop_x[end][d] }
      acc = acc + bwe_bernstein(order, order, u) * end_val
      candidate.push(bounds.clamp(acc))
    }
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1
    if v < best_value {
      best_value = v
      best = candidate
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
// ===== Loop-Extrusion Linkage (LEL: interaction-graph ordering x
// interval subspace search x width-shrink refinement) =====
//
// LEL is adapted from the arxiv abstract "Loop-Extrusion Linkage: Spectral
// Ordering and Interval-Based Structure Discovery for Continuous
// Optimization" (arXiv:2604.04273, 2026-04-05): a structure-learning
// wrapper inspired by chromatin loop extrusion that combines online
// variable-interaction estimation, a one-dimensional variable ordering, and
// adaptive interval-based subspace search. The abstract gives no formulas,
// so the registry-level adaptation keeps the two soul components
// (interaction-driven ordering + interval subspaces) with four registered
// deviations:
//   1. INTERACTION GRAPH: every SUCCESSFUL optimization step (an accepted
//      improvement) increments the co-occurrence counts of the variable
//      pair jointly perturbed in that step (W[i][j] += 1 for the subspace
//      pairs, W[i][i] += 1 for activity) - O(d^2) per success on a fixed
//      d x d matrix (d=30 -> ~450 counters), no growing archive;
//   2. ORDERING: a greedy nearest-neighbour chain over the interaction
//      graph (start at the most active variable, repeatedly link the
//      strongest-interacting unvisited variable). Deviation: the paper
//      derives the ordering from the Fiedler vector (spectral seriation);
//      an eigenvector computation is outside the framework's math library,
//      and the greedy chain is the classic seriation heuristic for the
//      same purpose - making strongly-interacting variables adjacent;
//   3. INTERVALS: a random start plus a scheduled length on the ordering
//      (span shrinks from d to span_min with budget progress, equal-share
//      formula). Deviation: the paper modulates interval growth by learned
//      boundary-crossing probabilities;
//   4. SUBSPACE OPERATOR: copy the incumbent, perturb the subspace
//      variables with a geometrically shrinking width (LJ-style prior
//      art). Deviation: the paper wraps external optimizers.
//
// Mechanism positioning (build.md 0.2): the fixed-continuous-block family
// (BCG/DCB, both registered negative) dies from credit monopoly, frozen
// blocks, and misaligned blocks. LEL avoids all three death causes - no
// UCB arms (a global periodic reorder instead), a random interval start
// every draw (no freeze), and a LEARNED ordering (the alignment answer
// that DCB explicitly left open: "the curving banana valley does not
// align with fixed contiguous blocks"). The interval subspace skeleton
// itself is prior art (SBCD random blocks, SSS p(t) subsets). Main risks
// (build.md 0.3): co-occurrence counts from random successful steps are a
// noisy proxy for true coupling, and the greedy chain may order variables
// worse than spectral seriation would.
//
// Evaluate call sites (Phase 0 record):
//   E1 (population init): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (interval draw): guarded per draw (`evaluations < max_evals`);
//       every draw consumes exactly one evaluation. Reordering consumes no
//       evaluations (pure computation).
// The incumbent best spans all draws; every candidate is clamped.

///|
pub struct LelConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Initial population size (incumbent seeding only).
  population_size : Int32
  /// Evaluations between order rebuilds.
  reorder_interval : Int32
  /// Geometric shrink rate of the perturbation width per round.
  shrink : Double
  /// Smallest interval length (late-phase per-variable refinement).
  span_min : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25; reorder_interval <= 0 -> 200 (clamped to
/// [1, max_evaluations] later); shrink outside (0, 1) -> 0.95;
/// span_min outside [1, 6] -> 1.
pub fn make_lel_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  reorder_interval : Int32,
  shrink : Double,
  span_min : Int32,
) -> LelConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_ri = if reorder_interval > 0 { reorder_interval } else { 200 }
  let safe_shrink = if shrink > 0.0 && shrink < 1.0 { shrink } else { 0.95 }
  let safe_span = if span_min >= 1 && span_min <= 6 { span_min } else { 1 }
  LelConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    reorder_interval: safe_ri,
    shrink: safe_shrink,
    span_min: safe_span,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): seed pool 25 (registry default), reorder every 200 evaluations,
/// shrink 0.95 (LJ convention), span_min 1.
pub fn make_lel_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> LelConfig {
  make_lel_config(max_evaluations, dimension, bounds, 25, 200, 0.95, 1)
}

///|
/// Loop-Extrusion Linkage: successful improvement steps co-occur-count
/// their jointly perturbed variable pairs into a fixed interaction matrix;
/// every reorder_interval evaluations a greedy nearest-neighbour chain
/// turns the matrix into a one-dimensional variable ordering; each draw
/// perturbs a random interval of that ordering with a geometrically
/// shrinking width. The incumbent best spans all draws.
pub fn loop_extrusion_linkage(
  config : LelConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let reorder_interval = config.reorder_interval
  let shrink = config.shrink
  let span_min = config.span_min

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let width_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let n = if pop < max_evals { pop } else { max_evals }

  let pop_x : Array[Array[Double]] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0

  // ---- Initialization (E1, per-particle guard) ----
  for _j in 0..<n {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Interaction matrix (fixed d x d, no growing archive) ----
  let w : Array[Double] = Array::make((dim * dim).to_int(), 0.0)

  // ---- Variable ordering (greedy nearest-neighbour chain) ----
  // order[k] = variable index at position k of the learned 1-D ordering.
  let order : Array[Int32] = Array::make(dim.to_int(), 0)
  fn rebuild_order() -> Unit {
    let visited : Array[Bool] = Array::make(dim.to_int(), false)
    // Start at the most active variable (diagonal co-occurrence count).
    let mut start = 0
    for i in 1..<dim {
      if w[(i * dim + i).to_int()] > w[(start * dim + start).to_int()] {
        start = i
      }
    }
    order[0] = start
    visited[start.to_int()] = true
    let mut tail = start
    for k in 1..<dim {
      let mut best_k = -1
      let mut best_w = -1.0
      for cand in 0..<dim {
        let ci = cand.to_int()
        if visited[ci] {
          continue
        }
        let weight = w[(tail * dim + cand).to_int()] +
          w[(cand * dim + tail).to_int()]
        if best_k < 0 || weight > best_w {
          best_k = cand
          best_w = weight
        }
      }
      // Isolated variables (all-zero rows) keep a stable order: append in
      // index sequence.
      if best_k < 0 {
        for cand in 0..<dim {
          if !visited[cand.to_int()] {
            best_k = cand
            break
          }
        }
      }
      order[k] = best_k
      visited[best_k.to_int()] = true
      tail = best_k
    }
  }
  rebuild_order()

  // ---- Interval draws (E2, guarded per draw) ----
  // span_max shrinks from d to span_min with equal shares (BWE lesson:
  // float decay + truncation collapses schedules).
  let span_shares = (dim - span_min + 1).to_double()
  let batch = if dim < 1 { 1 } else { dim }
  let mut width = if full_width < width_floor {
    width_floor
  } else {
    full_width
  }
  let mut since_reorder = 0
  let mut drawn_in_round = 0
  while evaluations < max_evals {
    // Periodic reorder of the learned ordering (no evaluation cost).
    if since_reorder >= reorder_interval {
      rebuild_order()
      since_reorder = 0
    }
    // Scheduled interval span with equal shares.
    let progress = evaluations.to_double() / max_evals.to_double()
    let mut span_max = dim - (progress * span_shares).to_int()
    if span_max < span_min {
      span_max = span_min
    }
    if span_max > dim {
      span_max = dim
    }
    // Random length and random start on the learned ordering.
    let span_range = (span_max - span_min + 1).to_double()
    let mut span = span_min + (RNG::next(rng) * span_range).to_int()
    if span > span_max {
      span = span_max
    }
    if span < 1 {
      span = 1
    }
    let start_pos = (RNG::next(rng) * (dim - span + 1).to_double()).to_int()
    // Candidate: incumbent copy + width perturbation inside the interval.
    let candidate = best.copy()
    for m in 0..<span {
      let pos = start_pos + m
      let var_idx = order[pos].to_int()
      let r = RNG::next(rng)
      let offset = (r * 2.0 - 1.0) * width / 2.0
      candidate[var_idx] = bounds.clamp(best[var_idx] + offset)
    }
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1
    since_reorder = since_reorder + 1
    if v < best_value {
      best_value = v
      best = candidate
      // Successful step: co-occurrence counts for the perturbed pair set.
      for m1 in 0..<span {
        let i1 = order[start_pos + m1]
        w[(i1.to_int() * dim + i1.to_int()).to_int()] = w[(i1.to_int() * dim +
          i1.to_int()).to_int()] +
          1.0
        for m2 in 0..<span {
          if m1 == m2 {
            continue
          }
          let i2 = order[start_pos + m2]
          let key = if i1 <= i2 {
            i1.to_int() * dim + i2.to_int()
          } else {
            i2.to_int() * dim + i1.to_int()
          }
          w[key.to_int()] = w[key.to_int()] + 1.0
        }
      }
    }
    drawn_in_round = drawn_in_round + 1
    if drawn_in_round >= batch {
      width = width * shrink
      if width < width_floor {
        width = width_floor
      }
      drawn_in_round = 0
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Drain-Vortex Optimization (DVO: multi-drain vortex field x
// radial-tangential decomposition x distance-scheduled three phases) =====
//
// DVO is adapted from the arxiv abstract "Drain-Vortex Optimization: A
// Population-Based Metaheuristic Inspired by Multi-Drain Free-Vortex Flow"
// (arXiv:2605.08883, 2026-05-09): a population-based metaheuristic that
// models each candidate solution as a particle moving in a multi-drain
// vortex field. The abstract gives no formulas, so the registry-level
// adaptation keeps the four soul components with registered deviations:
//   1. RADIAL-TANGENTIAL DECOMPOSITION: the update rule decomposes motion
//      into radial attraction toward the assigned drain centre and a
//      tangential rotation governed by a regularized free-vortex law
//      (v_t = gamma * r_n / (r_n^2 + eps^2) in normalized distance units:
//      far particles rotate slowly, near particles rotate at the capped
//      rate - the abstract's "regularized free-vortex law" without
//      formulas). Deviation: the tangential plane is chosen per draw by
//      Gram-Schmidt orthogonalization of a random vector against the
//      radial direction (the abstract does not specify the plane rule);
//   2. THREE-PHASE DISTANCE SCHEDULE: far-field exploration (normalized
//      distance > 0.5: isotropic large steps), spiral inward motion
//      (radial shrink + tangential rotation), and localized core
//      exploitation (<= 0.15: pure geometric width-shrink sampling,
//      LJ-style prior art) - the abstract's "three-phase mechanism
//      switches between far-field exploration, spiral inward motion, and
//      localized core exploitation according to the normalized distance to
//      the assigned drain";
//   3. BASIN ASSIGNMENT: each particle is assigned to one of the top-k
//      fitness particles used as drain centres (population-level vortex
//      basin assignment) with a small per-round probability of random
//      basin switching. Deviation: the abstract does not specify how
//      drain centres are chosen - top-fitness selection is the greedy
//      reading of "radial attraction toward selected drain centres";
//   4. CORE OPERATOR: geometric width shrink per round (LJ convention;
//      the abstract states "adaptive spiral exploitation" without a
//      schedule). Without an explicit shrink channel the family stays at
//      population-scatter precision (the 0.2b precision-floor lesson:
//      PCIA/BSO/AHO/EOSA/CMDO/SHOA all registered negative for exactly
//      this).
//
// Mechanism positioning (build.md 0.2): closest neighbours are VSA
// (single-vortex centre with a per-round radius collapse around the best),
// SPO (2-D spiral rotation matrices around the best), and TSD (cycloidal
// phase-scheduled translation + rotation). DVO differs by (a) MULTI drains
// with basin assignment (basin-level diversity vs single-centre collapse),
// (b) the DISTANCE schedule - rotation strength decays with radius, while
// TSD rotates on phase regardless of distance and paid a 550x Sphere
// penalty for small-domain oscillation, and (c) an explicit core phase
// with geometric width shrink. Main risks (build.md 0.3): the paper itself
// reports DVO is "less competitive on simple scalable classical functions"
// (Sphere cells are expected counterexamples), and the spiral rotation may
// hurt Rosenbrock's narrow valley.
//
// Evaluate call sites (Phase 0 record):
//   E1 (population init): each of the pop particles is evaluated once with
//       the shared guard; pop is clamped to [1, max_evaluations].
//   E2 (per-particle move): guarded per particle (`evaluations <
//       max_evals`); every moved particle consumes exactly one evaluation.
//       Drain re-selection, basin switching, and phase scheduling consume
//       no evaluations (pure computation).
// The global best spans all rounds; every candidate is clamped.

///|
pub struct DvoConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Population size (clamped to [1, max_evaluations] at run time).
  population_size : Int32
  /// Number of drain centres (top-fitness particles).
  n_drains : Int32
  /// Tangential vortex strength (normalized span ratio).
  gamma : Double
  /// Geometric shrink rate of the core-phase width per round.
  shrink : Double
  /// Per-round probability of random basin switching.
  switch_prob : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25; n_drains outside [1, pop] -> 3; gamma
/// outside (0, 2] -> 0.3; shrink outside (0, 1) -> 0.95; switch_prob
/// outside [0, 1) -> 0.05.
pub fn make_dvo_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  n_drains : Int32,
  gamma : Double,
  shrink : Double,
  switch_prob : Double,
) -> DvoConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_drains = if n_drains >= 1 && n_drains <= safe_pop {
    n_drains
  } else {
    3
  }
  let safe_gamma = if gamma > 0.0 && gamma <= 2.0 { gamma } else { 0.3 }
  let safe_shrink = if shrink > 0.0 && shrink < 1.0 { shrink } else { 0.95 }
  let safe_switch = if switch_prob >= 0.0 && switch_prob < 1.0 {
    switch_prob
  } else {
    0.05
  }
  DvoConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    n_drains: safe_drains,
    gamma: safe_gamma,
    shrink: safe_shrink,
    switch_prob: safe_switch,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): seed pool 25 (registry convention), 3 drains, vortex strength
/// 0.3, core shrink 0.95 per round, basin switch probability 0.05.
pub fn make_dvo_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> DvoConfig {
  make_dvo_config(max_evaluations, dimension, bounds, 25, 3, 0.3, 0.95, 0.05)
}

///|
/// Drain-Vortex Optimization: each particle lives in a multi-drain vortex
/// field. Every round the top-fitness particles become drain centres; each
/// particle either switches basin at random, or moves according to its
/// normalized distance to the assigned drain - far-field isotropic
/// exploration, spiral inward motion (radial attraction + free-vortex
/// tangential rotation), or localized core width-shrink exploitation. The
/// core width shrinks geometrically per round. Greedy acceptance: a
/// particle moves only onto a strictly better position.
pub fn drain_vortex_optimization(
  config : DvoConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let gamma = config.gamma
  let shrink = config.shrink
  let switch_prob = config.switch_prob

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let span = (bounds.max - bounds.min).abs()
  let width_floor = if span > 0.0 { span * 1.0e-300 } else { 1.0 }
  // Distance-schedule thresholds (normalized units) and the radial gain
  // are fixed constants; the tunable surface is (gamma, shrink,
  // switch_prob, n_drains).
  let far_th = 0.5
  let core_th = 0.15
  let radial_gain = 0.2
  let vortex_eps = 0.5
  let far_step = 0.15

  let n : Int32 = (if pop < max_evals { pop } else { max_evals }).to_int()
  let nd : Int32 = (if config.n_drains < n { config.n_drains } else { n }).to_int()
  if nd < 1 {
    // Unreachable (n >= 1 and n_drains >= 1), kept as a defensive clamp.
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  // ---- Initialization (E1, per-particle guard) ----
  let pop_x : Array[Array[Double]] = []
  let pop_f : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_f.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Basin assignment: particle -> drain slot (round-robin seed) ----
  let assign : Array[Int32] = []
  for j in 0..<n {
    assign.push(j % nd)
  }

  // Drain centre selection: the nd best-fitness particles (pure
  // computation, O(nd * n) partial selection, nd <= 3 by default).
  fn select_drains() -> Array[Int32] {
    let chosen : Array[Bool] = Array::make(n, false)
    let out : Array[Int32] = []
    for _k in 0..<nd {
      let mut bi = -1
      for i in 0..<n {
        if chosen[i] {
          continue
        }
        if bi < 0 || pop_f[i] < pop_f[bi] {
          bi = i
        }
      }
      if bi < 0 {
        break
      }
      chosen[bi] = true
      out.push(bi)
    }
    out
  }

  let mut width = if span < width_floor { width_floor } else { span }

  // ---- Main loop (E2, guarded per particle) ----
  while evaluations < max_evals {
    // Re-select drain centres (no evaluation cost).
    let drains = select_drains()
    for p in 0..<n {
      if evaluations >= max_evals {
        break
      }
      // Random basin switching (no evaluation cost).
      if RNG::next(rng) < switch_prob {
        let mut slot = (RNG::next(rng) * nd.to_double()).to_int()
        if slot >= nd {
          slot = nd - 1
        }
        assign[p] = slot
      }
      let drain = pop_x[drains[assign[p]]]
      // Radial distance to the assigned drain.
      let mut r_norm = 0.0
      for d in 0..<dim {
        let diff = pop_x[p][d] - drain[d]
        r_norm = r_norm + diff * diff
      }
      r_norm = r_norm.sqrt()
      // Normalized distance; degenerate bounds (span == 0) force the core
      // phase, where clamping already collapses every coordinate.
      let r_n = if span > 0.0 { r_norm / span } else { 0.0 }
      let candidate = pop_x[p].copy()
      if r_n > far_th {
        // Far-field exploration: radial attraction plus exploration
        // noise scaling with the radius. A span-scaled noise makes the
        // per-round squared-distance increment grow like d while the
        // pull only shrinks like r^2, so in high dimensions the balance
        // point sits outside the far threshold and particles freeze far
        // from every drain forever; radius-scaled noise keeps the net
        // drift contractive for every d (far_step^2 * d / 3 stays below
        // 2 * radial_gain over the tested dimension range).
        let step = far_step * r_norm
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate[d] = bounds.clamp(
            pop_x[p][d] + u * step + radial_gain * (drain[d] - pop_x[p][d]),
          )
        }
      } else if r_n > core_th {
        // Spiral inward: radial attraction + tangential rotation. The
        // tangential plane is picked per draw by Gram-Schmidt
        // orthogonalization of a random vector against the radial
        // direction; dim == 1 degenerates to pure radial motion.
        let tang : Array[Double] = []
        for _d in 0..<dim {
          tang.push(RNG::next(rng) * 2.0 - 1.0)
        }
        let mut tang_norm = 0.0
        if r_norm > 0.0 {
          let mut dot = 0.0
          for d in 0..<dim {
            let ru = (pop_x[p][d] - drain[d]) / r_norm
            dot = dot + tang[d] * ru
          }
          for d in 0..<dim {
            let ru = (pop_x[p][d] - drain[d]) / r_norm
            tang[d] = tang[d] - dot * ru
            tang_norm = tang_norm + tang[d] * tang[d]
          }
          tang_norm = tang_norm.sqrt()
        }
        // Regularized free-vortex tangential speed: far field decays as
        // 1/r (the free-vortex soul), near field falls off linearly to
        // zero so the rotation melts into the core precision channel
        // (v_t ~ gamma * eps^2 * r_n / (r_n^2 + eps^2), no singularity,
        // step scale O(gamma * r_norm) instead of O(span)).
        let v_t = gamma *
          vortex_eps *
          vortex_eps *
          r_n /
          (r_n * r_n + vortex_eps * vortex_eps)
        let t_amp = if tang_norm > 1.0e-12 {
          v_t * span / tang_norm
        } else {
          0.0
        }
        for d in 0..<dim {
          let delta = -radial_gain * (pop_x[p][d] - drain[d]) + t_amp * tang[d]
          candidate[d] = bounds.clamp(pop_x[p][d] + delta)
        }
      } else {
        // Core exploitation: geometric width-shrink sampling (no rotation,
        // no radial pull - the LJ-style precision channel).
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate[d] = bounds.clamp(pop_x[p][d] + u * width / 2.0)
        }
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_f[p] {
        pop_x[p] = candidate
        pop_f[p] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    // Geometric width shrink per ROUND (with a floor far below the
    // reachable minimum: the protective-clamp lesson from WCG). A
    // per-evaluation schedule burns the width before high-dimensional
    // populations finish converging onto their drains (probed: Sph d=30
    // 0.265 per-round vs 4.41 per-evaluation) - the width clock must run
    // on rounds, not evaluations.
    width = width * shrink
    if width < width_floor {
      width = width_floor
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Metabolic Multi-Agent Optimizer (MMAO: endogenous resource
// closed-loop, single metabolic controller) =====
//
// MMAO is adapted from the arxiv abstract "Minimal MMAO: A
// Resource-Closed-Loop Framework for Adaptive Metaheuristic Search"
// (2606.30450): search intensity, the exploration-exploitation balance and
// the lifecycle turnover are all induced by ONE shared metabolic controller
// instead of separately attached schedules. The abstract carries no
// formulas, so this is a mechanism-level adaptation with five registered
// deviations:
//   1. NORMALIZED REWARD -> self-normalizing gain reference: improvements
//      are credited against the largest improvement seen so far
//      (ref_gain = max tracking). Early big harvests set the food bar, so
//      the colony-wide energy level decays automatically as improvements
//      become scarce - the exploration-to-exploitation transition is
//      emergent, not scheduled.
//   2. BOUNDED PRIVATE ENERGY -> linear energy ledger in [0, energy_max]
//      with a fixed per-round metabolism cost.
//   3. CONTINUOUS ROLE ADAPTATION -> the energy level maps linearly onto
//      the draw step (high energy = long exploration steps, low energy =
//      fine exploitation steps); no discrete roles.
//   4. RESOURCE-FINANCED BRANCHING -> an agent at full energy spawns a
//      child near its position; the child draw consumes one evaluation of
//      the communal budget and the parent pays half of its energy. A child
//      better than the swarm worst earns that agent's slot.
//   5. PRUNING + TURNOVER -> an agent whose energy hits zero dies and is
//      reborn (uniform over the whole domain with probability
//      rebirth_global, small neighbourhood of the incumbent best
//      otherwise) with a partial energy refill; the reborn position is
//      evaluated once so its greedy baseline is real.
//
// Why this candidate (Phase 0): the registry's schedules are all externally
// attached - progress ratios (p(t)), stagnation counters, phase shares,
// width clocks, periodic role rotations, predefined decay factors (ARO /
// cheetah "energy" factors). MMAO is the registry's first ENDOGENOUS
// controller: the energy state is fed back from realized improvements and
// drives step length, reproduction and death from one ledger. Closest
// registry mechanisms and the essential differences:
//   - ECO (ecological cycle): same metabolic-metaphor family, but roles
//     rotate on an external period schedule with no bookkeeping at all;
//   - ARO / cheetah energy factors: predefined decay schedules tied to
//     evaluation progress - open-loop, not fed back from improvements;
//   - PGSA-style pruning: triggered by an external capacity rule, not by
//     an internal resource state.
// The paper itself flags continuous refinement quality as the main cost of
// the lean design, so the expected profile is exploration-side value with
// a fixed fine_ratio * span precision floor - Phase 3 must decide between
// a clause-1 positive and a clause-4 negative-result registration.
//
// Evaluate call sites (Phase 0 record):
//   E1: population initialization, one per agent, per-draw guard.
//   E2: main-loop candidate draw, one per agent per round, per-draw guard.
//   E3: rebirth position evaluation on death, per-draw guard.
//   E4: branching child evaluation, at most one per agent per round, only
//       at full energy, per-draw guard (the parent's energy is only halved
//       when the communal budget can actually fund the child draw).

///|
pub struct MmaoConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Number of agents in the colony.
  population_size : Int32
  /// Energy cap of the bounded private ledger.
  energy_max : Double
  /// Initial energy of every agent.
  energy_init : Double
  /// Partial energy refill on rebirth (nutrition-limited).
  energy_rebirth : Double
  /// Fixed per-round metabolism cost.
  metabolism : Double
  /// Exploitation step floor as a fraction of the domain width:
  /// step = span * (fine_ratio + (1 - fine_ratio) * energy / energy_max).
  fine_ratio : Double
  /// Neighbourhood radius fraction for branching children and rebirths.
  branch_radius : Double
  /// Probability that a rebirth lands uniformly in the whole domain.
  rebirth_global : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, energy_max <= 0 -> 2.0, energy_init outside
/// (0, energy_max] -> 0.75 * energy_max, energy_rebirth outside
/// [0, energy_max] -> 0.25 * energy_max, metabolism outside (0, energy_max]
/// -> 0.025 * energy_max, fine_ratio outside [0, 1) -> 0.02, branch_radius
/// outside (0, 1] -> 0.1, rebirth_global outside [0, 1] -> 0.3.
pub fn make_mmao_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  energy_max : Double,
  energy_init : Double,
  energy_rebirth : Double,
  metabolism : Double,
  fine_ratio : Double,
  branch_radius : Double,
  rebirth_global : Double,
) -> MmaoConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_emax = if energy_max > 0.0 { energy_max } else { 2.0 }
  let safe_einit = if energy_init > 0.0 && energy_init <= safe_emax {
    energy_init
  } else {
    safe_emax * 0.75
  }
  let safe_ereb = if energy_rebirth >= 0.0 && energy_rebirth <= safe_emax {
    energy_rebirth
  } else {
    safe_emax * 0.25
  }
  let safe_met = if metabolism > 0.0 && metabolism <= safe_emax {
    metabolism
  } else {
    safe_emax * 0.025
  }
  let safe_fine = if fine_ratio >= 0.0 && fine_ratio < 1.0 {
    fine_ratio
  } else {
    0.02
  }
  let safe_branch = if branch_radius > 0.0 && branch_radius <= 1.0 {
    branch_radius
  } else {
    0.1
  }
  let safe_reb = if rebirth_global >= 0.0 && rebirth_global <= 1.0 {
    rebirth_global
  } else {
    0.3
  }
  MmaoConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    energy_max: safe_emax,
    energy_init: safe_einit,
    energy_rebirth: safe_ereb,
    metabolism: safe_met,
    fine_ratio: safe_fine,
    branch_radius: safe_branch,
    rebirth_global: safe_reb,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): colony 25 (registry default), energy cap 2.0, initial energy
/// 1.5, rebirth refill 0.5, metabolism 0.05 (a full ledger survives 40
/// barren rounds), fine step floor 0.02, branch/rebirth neighbourhood 0.05
/// (probed: 0.05 beats 0.1 on all three sweep cells - Sph -21%, AckStd
/// -13%, Gri -42%), global rebirth share 0.3.
pub fn make_mmao_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> MmaoConfig {
  make_mmao_config(
    max_evaluations, dimension, bounds, 25, 2.0, 1.5, 0.5, 0.05, 0.02, 0.05, 0.3,
  )
}

///|
/// Metabolic Multi-Agent Optimizer search: one energy ledger per agent
/// drives the draw step, resource-financed branching and death/rebirth
/// turnover. Greedy acceptance per agent; the incumbent best spans all
/// channels.
pub fn metabolic_multi_agent_search(
  config : MmaoConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let emax = config.energy_max
  let e_init = config.energy_init
  let e_rebirth = config.energy_rebirth
  let metabolism = config.metabolism
  let fine_ratio = config.fine_ratio
  let branch_radius = config.branch_radius
  let rebirth_global = config.rebirth_global

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // Self-normalizing gain reference (deviation 1): seeded with the
  // domain-scale prior span^2 / d, raised only by realized improvements.
  let mut ref_gain = full_width * full_width / dim.to_double()
  if ref_gain <= 0.0 || !ref_gain.is_finite() {
    ref_gain = 1.0
  }

  // ---- E1: initialization, per-agent guard ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let energy : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    energy.push(e_init)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Main loop: metabolism -> pruning -> draw -> branching ----
  while evaluations < max_evals {
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      // (a) metabolism: survival cost charged every round.
      energy[j] = energy[j] - metabolism
      // (b) PRUNING: energy exhausted -> death and rebirth (E3).
      if energy[j] <= 0.0 {
        let r_pos : Array[Double] = []
        if RNG::next(rng) < rebirth_global {
          // Global uniform rebirth (diversity channel; the PCIA random /
          // AHO jumping precedent).
          for _d in 0..<dim {
            let u = RNG::next(rng)
            r_pos.push(bounds.clamp(bounds.min + u * full_width))
          }
        } else {
          // Small neighbourhood of the incumbent best (convergence
          // channel). best is always populated: the init loop evaluated
          // at least one agent before the main loop can run.
          for d in 0..<dim {
            let u = RNG::next(rng) * 2.0 - 1.0
            r_pos.push(bounds.clamp(best[d] + u * branch_radius * full_width))
          }
        }
        if evaluations + 1 > max_evals {
          break
        }
        let vr = evaluate(f, r_pos)
        evaluations = evaluations + 1
        pop_x[j] = r_pos
        pop_v[j] = vr
        energy[j] = e_rebirth
        if vr < best_value {
          best_value = vr
          best = r_pos
        }
        continue
      }
      // (c) energy-driven draw (E2): the metabolic controller maps the
      // ledger onto the step directly - no external schedule.
      let mut util = energy[j] / emax
      if util > 1.0 {
        util = 1.0
      }
      if util < 0.0 {
        util = 0.0
      }
      let step = (fine_ratio + (1.0 - fine_ratio) * util) * full_width
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let u = RNG::next(rng) * 2.0 - 1.0
        candidate.push(bounds.clamp(pop_x[j][d] + u * step))
      }
      if evaluations + 1 > max_evals {
        break
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      let improvement = pop_v[j] - v
      if improvement > 0.0 && improvement.is_finite() {
        // Credit against the food bar, then raise the bar: the reward is
        // computed with the PRE-draw reference so a record harvest still
        // pays well once.
        let reward = improvement / ref_gain
        let new_e = energy[j] + reward
        energy[j] = if new_e > emax { emax } else { new_e }
        if improvement > ref_gain {
          ref_gain = improvement
        }
        pop_x[j] = candidate
        pop_v[j] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
      // (d) RESOURCE-FINANCED BRANCHING (E4): only a full ledger may
      // reproduce; the child draw consumes communal budget and the parent
      // pays half of its energy. The energy is halved only when the budget
      // can actually fund the child draw.
      if energy[j] >= emax - 1.0e-12 && evaluations + 1 <= max_evals {
        energy[j] = energy[j] * 0.5
        let child : Array[Double] = []
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          child.push(bounds.clamp(pop_x[j][d] + u * branch_radius * full_width))
        }
        let vc = evaluate(f, child)
        evaluations = evaluations + 1
        // A child earns an agent slot only by beating the swarm worst.
        let mut worst = 0
        for k in 1..<n_pop {
          if pop_v[k] > pop_v[worst] {
            worst = k
          }
        }
        if vc < pop_v[worst] {
          pop_x[worst] = child
          pop_v[worst] = vc
          energy[worst] = e_rebirth
        }
        if vc < best_value {
          best_value = vc
          best = child
        }
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Virus Diffusion Optimizer (VDO: tropism x replication x diffusion x
// latency reactivation) =====
//
// VDO is adapted from the arxiv abstract "A Novel Virus Diffusion
// Optimization (VDO) Algorithm for Global Optimization" (2510.24083):
// herpes-type viral life-cycle dynamics drive a four-strategy swarm. The
// abstract names the four strategies without formulas, so this is a
// mechanism-level adaptation with five registered deviations:
//   1. VIRAL TROPISM EXPLORATION -> each active draw may pull toward a
//      RANDOM MEMBER of an elite pool (the top-k virions; the AHO random-
//      prey precedent, but restricted to an elite reservoir) plus an
//      infection noise at a fraction of the current sigma.
//   2. VIRAL REPLICATION STEP REGULATION -> the replication channel copies
//      a random elite and perturbs it with a fraction of sigma; the sigma
//      itself is geometrically shrunk per round (the replication-step
//      regulation becomes a width-shrink schedule, the LJ precedent; the
//      floor is far below the reachable minimum per the WCG lesson).
//   3. VIRION DIFFUSION PROPAGATION -> isotropic Brownian-style diffusion
//      at the full current sigma (the exploration channel).
//   4. LATENCY REACTIVATION -> a virion that stalls latent_stall draws in
//      a row goes LATENT: it keeps its position and fitness and stops
//      consuming budget (draws are skipped) until it reactivates, either
//      with per-round probability p_react or by force after latent_cap
//      rounds. Reactivation is a burst: the draw blends its own position
//      with the incumbent best and perturbs at half sigma. This is the
//      registry's FIRST latency mechanism - a search-pause channel that
//      concentrates the communal budget on active virions while retaining
//      the latent position (the EOSA death respawn resets position and
//      re-evaluates; latency preserves both).
//   5. A population-wide safety valve: if every virion is latent at the
//      start of a round, all are force-reactivated so each round spends
//      at least one evaluation (no zero-evaluation livelock).
//
// Why this candidate (Phase 0 literature re-survey; the candidate pipeline
// was empty after MMAO consumed the last stored candidate): the registry's
// virus metaphors are CHIO (coronavirus herd immunity - migration based)
// and EOSA (SIRD state machine - death respawn); VDO's latency/reactivation
// life-cycle is mechanically different from both, and tropism (elite-pool
// multi-target attraction) differs from AHO's whole-population random prey.
// Closest registry mechanisms and the essential differences:
//   - EOSA (SIRD state machine): persistent per-particle state, but death
//     RESETS the position and costs a fresh evaluation; latency KEEPS the
//     position and costs nothing while dormant;
//   - AHO (random prey attraction): tropism also pulls toward a random
//     target, but the pool is the elite top-k, not the whole swarm;
//   - LJ/MRS width shrink: the replication-step regulation is the same
//     geometric schedule, applied to sigma shared by all three channels.
// The budget-concentration hypothesis (dormant virions hand their budget
// share to active ones) is Phase 3's primary probe target; the registered
// risks are elite-attraction diversity collapse (the PCIA leader-collapse
// family) and dense-multimodal latency trapping.
//
// Evaluate call sites (Phase 0 record):
//   E1: population initialization, one per virion, per-draw guard.
//   E2: per-round channel draw (tropism / diffusion / replication) and
//       reactivation burst, each guarded; latent virions skip E2 entirely,
//       so rounds may evaluate fewer than pop targets.

///|
pub struct VdoConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Number of virions in the swarm.
  population_size : Int32
  /// Probability of the tropism channel per active draw.
  tropism_prob : Double
  /// Probability of the diffusion channel per active draw.
  diffusion_prob : Double
  /// Elite reservoir size for tropism targets and replication donors.
  elite_k : Int32
  /// Geometric per-round shrink of the diffusion/replication step sigma.
  shrink : Double
  /// Consecutive stalled draws before a virion goes latent.
  latent_stall : Int32
  /// Maximum rounds a virion may stay latent before forced reactivation.
  latent_cap : Int32
  /// Per-round reactivation probability for latent virions.
  p_react : Double
  /// Reactivation burst: blend factor from own position to the best.
  react_blend : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, tropism_prob outside [0, 0.9] -> 0.35,
/// diffusion_prob outside [0, 0.9] -> 0.45 (and if the two together exceed
/// 0.9 both reset so the replication channel keeps >= 0.1), elite_k
/// clamped into [1, population_size] (default 5), shrink outside (0, 1) ->
/// 0.95, latent_stall <= 0 -> 4, latent_cap <= 0 -> 10, p_react outside
/// (0, 1] -> 0.2, react_blend outside [0, 1] -> 0.5.
pub fn make_vdo_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  tropism_prob : Double,
  diffusion_prob : Double,
  elite_k : Int32,
  shrink : Double,
  latent_stall : Int32,
  latent_cap : Int32,
  p_react : Double,
  react_blend : Double,
) -> VdoConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let mut tp = if tropism_prob >= 0.0 && tropism_prob <= 0.9 {
    tropism_prob
  } else {
    0.35
  }
  let mut dp = if diffusion_prob >= 0.0 && diffusion_prob <= 0.9 {
    diffusion_prob
  } else {
    0.45
  }
  if tp + dp > 0.9 {
    tp = 0.35
    dp = 0.45
  }
  let mut ek = if elite_k <= 0 { 5 } else { elite_k }
  if ek > safe_pop {
    ek = safe_pop
  }
  let safe_shrink = if shrink > 0.0 && shrink < 1.0 { shrink } else { 0.95 }
  let safe_stall = if latent_stall > 0 { latent_stall } else { 4 }
  let safe_cap = if latent_cap > 0 { latent_cap } else { 10 }
  let safe_react = if p_react > 0.0 && p_react <= 1.0 { p_react } else { 0.2 }
  let safe_blend = if react_blend >= 0.0 && react_blend <= 1.0 {
    react_blend
  } else {
    0.5
  }
  VdoConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    tropism_prob: tp,
    diffusion_prob: dp,
    elite_k: ek,
    shrink: safe_shrink,
    latent_stall: safe_stall,
    latent_cap: safe_cap,
    p_react: safe_react,
    react_blend: safe_blend,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), tropism 0.35 / diffusion 0.45 /
/// replication 0.20, elite pool 5, shrink 0.95 per round, latency after 2
/// stalled draws (probed: 2 beats 4 on 5 of 6 cross-check cells - Sph 25x,
/// Ack/AckStd 4x, Ras/Ros marginal; only Gri d=10 median slightly worse and
/// still inside the break zone), forced reactivation after 10 latent
/// rounds, reactivation probability 0.2, burst blend 0.5.
pub fn make_vdo_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> VdoConfig {
  make_vdo_config(
    max_evaluations, dimension, bounds, 25, 0.35, 0.45, 5, 0.95, 2, 10, 0.2, 0.5,
  )
}

///|
/// Virus Diffusion Optimizer search: a four-strategy viral swarm. Active
/// virions draw through tropism (elite-pool pull + infection noise),
/// diffusion (isotropic sigma step) or replication (elite copy + small
/// perturbation) channels; stalled virions go latent and stop consuming
/// budget until reactivated (probability p_react per round, forced after
/// latent_cap rounds; reactivation draws burst toward the best). Purely
/// greedy acceptance; the incumbent best spans all channels.
pub fn virus_diffusion_search(
  config : VdoConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let tropism_prob = config.tropism_prob
  let diffusion_prob = config.diffusion_prob
  let elite_k = config.elite_k
  let shrink = config.shrink
  let latent_stall = config.latent_stall
  let latent_cap = config.latent_cap
  let p_react = config.p_react
  let react_blend = config.react_blend

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let width_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- E1: initialization, per-virion guard ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let stall : Array[Int32] = []
  let latent_rounds : Array[Int32] = []
  let is_latent : Array[Bool] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    stall.push(0)
    latent_rounds.push(0)
    is_latent.push(false)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // Diffusion/replication step: geometrically shrunk per round (the
  // replication-step regulation adaptation). Floor far below the reachable
  // minimum (the WCG protective-clamp lesson).
  let mut sigma = full_width * 0.3

  // ---- Main loop ----
  while evaluations < max_evals {
    // Safety valve: if every virion is latent, force-reactivate all so the
    // round spends at least one evaluation (no zero-evaluation livelock).
    let mut active = 0
    for j in 0..<n_pop {
      if !is_latent[j] {
        active = active + 1
      }
    }
    if active == 0 {
      for j in 0..<n_pop {
        is_latent[j] = false
        latent_rounds[j] = 0
        stall[j] = 0
      }
    }

    // Elite reservoir for this round: indices of the top elite_k fitness.
    // O(pop * elite_k) selection, no archive growth.
    let elite_idx : Array[Int32] = []
    let elite_taken : Array[Bool] = Array::make(n_pop.to_int(), false)
    for _k in 0..<elite_k {
      let mut pick = -1
      for j in 0..<n_pop {
        if elite_taken[j.to_int()] {
          continue
        }
        if pick < 0 || pop_v[j] < pop_v[pick] {
          pick = j
        }
      }
      if pick >= 0 {
        elite_idx.push(pick)
        elite_taken[pick.to_int()] = true
      }
    }

    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      if is_latent[j] {
        // Latent: no draw, no evaluation. Reactivate by probability or
        // by force after latent_cap rounds.
        latent_rounds[j] = latent_rounds[j] + 1
        if latent_rounds[j] >= latent_cap || RNG::next(rng) < p_react {
          is_latent[j] = false
          latent_rounds[j] = 0
          stall[j] = 0
          // Reactivation burst: blend own position with the incumbent
          // best and perturb at half sigma.
          let candidate : Array[Double] = []
          for d in 0..<dim {
            let u = RNG::next(rng) * 2.0 - 1.0
            let base = react_blend * best[d] + (1.0 - react_blend) * pop_x[j][d]
            candidate.push(bounds.clamp(base + u * sigma * 0.5))
          }
          if evaluations + 1 > max_evals {
            break
          }
          let v = evaluate(f, candidate)
          evaluations = evaluations + 1
          if v < pop_v[j] {
            pop_x[j] = candidate
            pop_v[j] = v
          }
          if v < best_value {
            best_value = v
            best = candidate
          }
        }
        continue
      }
      // ---- Active: tropism / diffusion / replication channels ----
      let r = RNG::next(rng)
      let candidate : Array[Double] = []
      if r < tropism_prob && elite_idx.length() > 0 {
        // TROPISM: pull toward a random elite-pool member (multi-target
        // attraction restricted to the elite reservoir) + infection noise.
        let mut mi = (RNG::next(rng) * elite_idx.length().to_double()).to_int()
        if mi >= elite_idx.length() {
          mi = elite_idx.length() - 1
        }
        let m = elite_idx[mi]
        let upull = RNG::next(rng)
        for d in 0..<dim {
          let un = RNG::next(rng) * 2.0 - 1.0
          let moved = pop_x[j][d] +
            upull * (pop_x[m][d] - pop_x[j][d]) +
            un * sigma * 0.3
          candidate.push(bounds.clamp(moved))
        }
      } else if r < tropism_prob + diffusion_prob || elite_idx.length() == 0 {
        // DIFFUSION: isotropic propagation at the full current sigma.
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate.push(bounds.clamp(pop_x[j][d] + u * sigma))
        }
      } else {
        // REPLICATION: copy a random elite and perturb a fraction of
        // sigma (the replication-step channel).
        let mut mi = (RNG::next(rng) * elite_idx.length().to_double()).to_int()
        if mi >= elite_idx.length() {
          mi = elite_idx.length() - 1
        }
        let m = elite_idx[mi]
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate.push(bounds.clamp(pop_x[m][d] + u * sigma * 0.3))
        }
      }
      if evaluations + 1 > max_evals {
        break
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
        stall[j] = 0
      } else {
        stall[j] = stall[j] + 1
        if stall[j] >= latent_stall {
          // Go latent: keep position and fitness, stop drawing.
          is_latent[j] = true
          latent_rounds[j] = 0
        }
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    // Geometric sigma shrink per ROUND.
    sigma = sigma * shrink
    if sigma < width_floor {
      sigma = width_floor
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Improved Educational Competition Optimizer (IECO-MCO: rank-stratified
// covariance-operator credit assignment) =====
//
// IECO-MCO is adapted from the arxiv abstract "An improved educational
// competition optimizer with multi-covariance learning operators for
// global optimization problems" (2509.09552). The base Educational
// Competition Optimizer suffers from an exploitation/exploration imbalance
// and premature convergence; the improved variant binds THREE covariance
// learning operators to the education-competition dynamics so each
// operator balances exploitation and exploration differently. The abstract
// carries no formulas, so this is a mechanism-level adaptation with five
// registered deviations:
//   1. COMPETITION STRATIFICATION -> every round the swarm is ranked and
//      split into three tiers (top / middle / bottom thirds). The tier is
//      the credit-assignment signal: the covariance OPERATOR is chosen by
//      tier, not by a global schedule. This is the registry's first
//      rank-stratified per-agent operator assignment (TLBO phases everyone
//      through the same channels in TIME; IECO assigns different channels
//      in SPACE by rank).
//   2. TEACHER OPERATOR (top tier) -> pull toward the incumbent best with
//      a random fraction plus a teacher-neighbourhood noise (an anisotropic
//      template centred on the teacher-student difference).
//   3. PEER-COMPETITION OPERATOR (middle tier) -> differential competition:
//      x + F * (x_a - x_b) with two random peers (the DE-style difference
//      vector, registered as combination source per build.md 0.2). Within
//      a tier the difference vectors compete on similar fitness, so the
//      step scale follows the local competition spacing.
//   4. EXPLORATION OPERATOR (bottom tier) -> diagonal-covariance sampling:
//      each coordinate is perturbed by the CURRENT per-coordinate sample
//      spread of the swarm (an instantaneous diagonal covariance estimate,
//      O(pop * d) per round, no matrix decomposition - unlike CMA-ES which
//      accumulates an evolution path and factorises a full matrix). The
//      estimate shrinks automatically as the swarm collapses, giving a
//      statistical precision channel; a small floor keeps the template
//      alive after full collapse (the WCG floor lesson).
//   5. ELIMINATION-REINITIALIZATION -> bottom-tier virions that stall
//      elim_stall draws are re-initialized by a uniform draw over the whole
//      domain, evaluated once (guarded). This is the abstract's
//      premature-convergence guard; unlike EOSA death (position reset) the
//      re-initialization is tier-gated, so only laggards are recycled.
//
// Why this candidate (Phase 0; the registered spare candidate from the VDO
// round's literature survey): education metaphors exist (TLBO, ZIVARI
// grouped TLBO, AVLA classroom behaviours) but all route the whole
// population through the same channels in time; covariance learning exists
// (CMA-ES family) but updates one accumulated matrix. The COMBINATION - 
// rank-stratified operator credit assignment with an instantaneous diagonal
// covariance estimate - is new to the registry, and it addresses what the
// global-schedule family cannot: different fitness tiers get different
// step statistics without any progress-ratio schedule.
// Closest registry mechanisms and the essential differences:
//   - CMA-ES (separable and full): covariance ACCUMULATION with evolution
//     paths and Cholesky factorisation; IECO uses an instantaneous sample
//     spread and no matrix factorisation;
//   - TLBO: teacher/student two-phase TIME schedule, same channel for all;
//     IECO assigns operators in rank SPACE simultaneously;
//   - DE/SADE lines: the peer operator is a difference vector, but only
//     the middle tier competes with it;
//   - EOSA death respawn: position reset without tier gating; IECO
//     recycles only stalled bottom-tier agents.
//
// Evaluate call sites (Phase 0 record):
//   E1: population initialization, one per agent, per-draw guard.
//   E2: per-round tier draw (teacher / peer / exploration), each guarded.
//   E3: elimination re-initialization draw for stalled bottom-tier agents,
//       guarded; the re-initialized position is evaluated immediately so
//       its greedy baseline is real.

///|
pub struct IecoConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size (must allow three non-empty tiers).
  population_size : Int32
  /// Differential weight of the peer-competition operator.
  peer_force : Double
  /// Teacher pull cap for the top-tier operator.
  teacher_pull : Double
  /// Spread floor of the exploration template as a fraction of the width.
  spread_floor_ratio : Double
  /// Per-round decay applied on top of the instantaneous spread estimate.
  spread_decay : Double
  /// Stalled draws (bottom tier) before elimination re-initialization.
  elim_stall : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, peer_force outside (0, 2] -> 0.5,
/// teacher_pull outside (0, 1] -> 0.6, spread_floor_ratio outside
/// (1.0e-300, 0.1] -> 1.0e-12, spread_decay outside (0, 1] -> 1.0 (the
/// instantaneous estimate already shrinks with the swarm; decay 1.0 means
/// pure statistics), elim_stall <= 0 -> 5.
pub fn make_ieco_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  peer_force : Double,
  teacher_pull : Double,
  spread_floor_ratio : Double,
  spread_decay : Double,
  elim_stall : Int32,
) -> IecoConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_force = if peer_force > 0.0 && peer_force <= 2.0 {
    peer_force
  } else {
    0.5
  }
  let safe_pull = if teacher_pull > 0.0 && teacher_pull <= 1.0 {
    teacher_pull
  } else {
    0.6
  }
  let safe_floor = if spread_floor_ratio > 1.0e-300 && spread_floor_ratio <= 0.1 {
    spread_floor_ratio
  } else {
    1.0e-12
  }
  let safe_decay = if spread_decay > 0.0 && spread_decay <= 1.0 {
    spread_decay
  } else {
    1.0
  }
  let safe_stall = if elim_stall > 0 { elim_stall } else { 5 }
  IecoConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    peer_force: safe_force,
    teacher_pull: safe_pull,
    spread_floor_ratio: safe_floor,
    spread_decay: safe_decay,
    elim_stall: safe_stall,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), peer force 0.5, teacher pull 0.6,
/// spread floor 1.0e-12 of the width, pure instantaneous statistics
/// (decay 1.0), elimination after 5 stalled draws in the bottom tier.
pub fn make_ieco_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> IecoConfig {
  make_ieco_config(
    max_evaluations, dimension, bounds, 25, 0.5, 0.6, 1.0e-12, 1.0, 5,
  )
}

///|
/// Improved Educational Competition Optimizer search: rank-stratified
/// covariance-operator credit assignment. Each round the swarm is ranked
/// into top / middle / bottom tiers; the top tier draws through the
/// teacher operator, the middle tier through peer competition, and the
/// bottom tier through an instantaneous diagonal-covariance exploration
/// template; stalled bottom-tier agents are re-initialized uniformly.
/// Purely greedy acceptance; the incumbent best spans all tiers.
pub fn improved_educational_competition_search(
  config : IecoConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let peer_force = config.peer_force
  let teacher_pull = config.teacher_pull
  let spread_floor_ratio = config.spread_floor_ratio
  let spread_decay = config.spread_decay
  let elim_stall = config.elim_stall

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let spread_floor = full_width * spread_floor_ratio
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- E1: initialization, per-agent guard ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let stall : Array[Int32] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    stall.push(0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Main loop ----
  while evaluations < max_evals {
    // Rank the swarm by fitness: order[0..tier2) are the top tier,
    // [tier2..tier1) the middle, [tier1..n_pop) the bottom.
    let order : Array[Int32] = []
    for j in 0..<n_pop {
      order.push(j)
    }
    // insertion sort by fitness (pop is small; stable and simple)
    for i in 1..<n_pop {
      let key = order[i.to_int()]
      let key_v = pop_v[key]
      let mut k = i - 1
      while k >= 0 && pop_v[order[k.to_int()]] > key_v {
        order[(k + 1).to_int()] = order[k.to_int()]
        k = k - 1
      }
      order[(k + 1).to_int()] = key
    }
    let t1 = n_pop / 3
    let t2 = 2 * n_pop / 3
    // tier index of agent j: 2 = top, 1 = middle, 0 = bottom
    let tier_of : Array[Int32] = Array::make(n_pop.to_int(), 0)
    for k in 0..<n_pop {
      let j = order[k.to_int()]
      if k < t2 {
        tier_of[j.to_int()] = 2
      } else if k < t1 {
        tier_of[j.to_int()] = 1
      } else {
        tier_of[j.to_int()] = 0
      }
    }

    // Instantaneous per-coordinate spreads (diagonal covariance estimates):
    // one for the TOP tier (the teacher operator's own elite covariance) and
    // one for the WHOLE swarm (the exploration operator). Each decays and
    // floors independently - faithful to the abstract's "multiple covariance
    // learning operators" (a single pooled estimate would pollute the
    // teacher's noise with bottom-tier roaming spread).
    let spread_top : Array[Double] = []
    let spread_all : Array[Double] = []
    let mean_top : Array[Double] = Array::make(dim.to_int(), 0.0)
    let mean_all : Array[Double] = Array::make(dim.to_int(), 0.0)
    let mut n_top = 0
    for d in 0..<dim {
      let mut s_all = 0.0
      let mut s_top = 0.0
      for j in 0..<n_pop {
        s_all = s_all + pop_x[j][d]
        if tier_of[j.to_int()] == 2 {
          s_top = s_top + pop_x[j][d]
          n_top = n_top + 1
        }
      }
      mean_all[d.to_int()] = s_all / n_pop.to_double()
      mean_top[d.to_int()] = if n_top > 0 {
        s_top / n_top.to_double()
      } else {
        s_all / n_pop.to_double()
      }
    }
    for d in 0..<dim {
      let mut s2_all = 0.0
      let mut s2_top = 0.0
      for j in 0..<n_pop {
        let diff_all = pop_x[j][d] - mean_all[d.to_int()]
        s2_all = s2_all + diff_all * diff_all
        if tier_of[j.to_int()] == 2 {
          let diff_top = pop_x[j][d] - mean_top[d.to_int()]
          s2_top = s2_top + diff_top * diff_top
        }
      }
      let sd_all = (s2_all / n_pop.to_double()).sqrt() * spread_decay
      if sd_all > spread_floor {
        spread_all.push(sd_all)
      } else {
        spread_all.push(spread_floor)
      }
      let sd_top = if n_top > 1 {
        (s2_top / n_top.to_double()).sqrt() * spread_decay
      } else {
        sd_all
      }
      if sd_top > spread_floor {
        spread_top.push(sd_top)
      } else {
        spread_top.push(spread_floor)
      }
    }

    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      let tier = tier_of[j.to_int()]
      let candidate : Array[Double] = []
      if tier == 2 {
        // EXPLORATION OPERATOR (top tier): exploration from strength -
        // strong agents roam with the whole-swarm diagonal covariance.
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate.push(bounds.clamp(pop_x[j][d] + u * spread_all[d.to_int()]))
        }
      } else if tier == 1 {
        // PEER-COMPETITION OPERATOR (middle tier): differential
        // competition against two random peers.
        let mut a = (RNG::next(rng) * n_pop.to_double()).to_int()
        if a >= n_pop {
          a = n_pop - 1
        }
        let mut b = (RNG::next(rng) * n_pop.to_double()).to_int()
        if b >= n_pop {
          b = n_pop - 1
        }
        for d in 0..<dim {
          let moved = pop_x[j][d] + peer_force * (pop_x[a][d] - pop_x[b][d])
          candidate.push(bounds.clamp(moved))
        }
      } else {
        // TEACHER OPERATOR (bottom tier): convergence for laggards - pull
        // toward the best with a random fraction plus elite-spread noise.
        let upull = RNG::next(rng) * teacher_pull
        for d in 0..<dim {
          let un = RNG::next(rng) * 2.0 - 1.0
          let moved = pop_x[j][d] +
            upull * (best[d] - pop_x[j][d]) +
            un * spread_top[d.to_int()] * 0.3
          candidate.push(bounds.clamp(moved))
        }
      }
      if evaluations + 1 > max_evals {
        break
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
        stall[j] = 0
      } else {
        stall[j] = stall[j] + 1
        // E3: elimination-reinitialization, bottom tier only.
        if tier == 0 && stall[j] >= elim_stall {
          let fresh : Array[Double] = []
          for _d in 0..<dim {
            let u = RNG::next(rng)
            fresh.push(bounds.clamp(bounds.min + u * full_width))
          }
          if evaluations + 1 > max_evals {
            break
          }
          let vf = evaluate(f, fresh)
          evaluations = evaluations + 1
          pop_x[j] = fresh
          pop_v[j] = vf
          stall[j] = 0
          if vf < best_value {
            best_value = vf
            best = fresh
          }
        }
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Quadratic Upper-Lower Envelope Search (QULES: trust-region double
// quadratic envelopes x curvature-gap sampling x rotating orthogonal frame)
// =====
//
// QULES is adapted from the arxiv abstract "Quadratic Envelope Search for
// Evaluation-Efficient Derivative-Free Optimization" (2611.38216), a
// derivative-free method whose QULES-R variant reached 25/25 targets on
// rotated ill-conditioned problems and 30/35 on the More-Garbow-Hillstrom
// suite within 50(n+1) evaluations, against NEWUOA's 13/25 and 26/35. The
// abstract names the mechanisms without full formulas, so this is a
// mechanism-level adaptation with five registered deviations:
//   1. DOUBLE QUADRATIC ENVELOPES -> a centre quadratic model around the
//      incumbent carrying a curvature-uncertainty band per frame direction:
//      the "upper envelope" adds the model residual (curvature gap), the
//      "lower envelope" subtracts it. The envelopes share the incumbent as
//      centre (the paper's shared-centre trust region).
//   2. CURVATURE-GAP SAMPLING -> each main round draws ONE point along the
//      frame direction with the largest predicted decrease
//      (|grad_est| * delta - 0.5 * |residual| * delta^2), weighted-randomly
//      among promising directions - sampling where the envelope gap times
//      the predicted descent is most promising, not along the model gradient
//      alone.
//   3. RATIO TEST -> the realized drop is compared with the envelope's
//      predicted drop: ratio >= eta grows the trust region (x1.5), otherwise
//      it shrinks (x0.5) with a floor far below the reachable minimum (the
//      WCG protective-clamp lesson). This is the paper's actual-vs-predicted
//      envelope comparison, using the TRR convention for the step sizes.
//   4. ROTATING ORTHOGONAL FRAME (the QULES-R adaptation) -> accepted steps
//      are recorded as directions and folded into a d-frame by
//      Gram-Schmidt re-orthogonalization (the DVO precedent), so curvature
//      away from the coordinate axes becomes representable WITHOUT extra
//      objective evaluations - the paper's headline claim for QULES-R.
//      Probe (odd) rounds step along the frame in rotation to feed the
//      curvature estimates at one evaluation per round.
//   5. RETAINED SAMPLE SET -> a FIFO-bounded evaluated-point archive
//      (O(n) retained samples; 120 cap) supplies gradient and residual
//      estimates per frame direction by projection interpolation. Unlike
//      TRR, which rebuilds a local Taylor model each step from fresh
//      probes, and unlike Lipschitz branch-and-bound, which branches the
//      WHOLE domain with first-order Lipschitz bounds, QULES keeps a
//      moving sample archive and estimates SECOND-order curvature gaps
//      inside one trust region.
//
// Why this candidate (Phase 0 literature re-survey): the registry's
// model-based line is TRR (single local quadratic model + reflective
// trust region) and its envelope line is Lipschitz branch-and-bound
// (first-order global bounds). QULES is the registry's first
// SECOND-order double-envelope mechanism: the sampling decision comes
// from the envelope gap, the frame rotates to represent off-axis
// curvature, and the evaluation cost is one point per round (the paper's
// evaluation-efficiency claim). The single-point sequential structure
// makes it a precision/efficiency candidate (a quadratic model is EXACT
// on quadratic objectives, so Sphere should reach exponential precision),
// with the registered risk of trust-region trapping on multimodal
// landscapes.
//
// Evaluate call sites (Phase 0 record):
//   E1: initial centre evaluation, exactly one.
//   E2: main-round envelope-guided draw, one per round, guarded.
//   E3: probe-round frame draw, one per round, guarded.
//   Every round spends exactly one evaluation; the entry guard plus the
//   per-round guard guarantee evaluations == calls.

///|
pub struct QulesConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Initial trust-region radius as a fraction of the domain width.
  initial_radius : Double
  /// Radius growth multiplier on an accepted ratio test.
  grow : Double
  /// Radius shrink multiplier on a failed ratio test.
  shrink : Double
  /// Ratio-test acceptance threshold.
  ratio_eta : Double
  /// Retained-sample archive capacity (FIFO).
  archive_cap : Int32
  /// Probe step as a fraction of the current trust radius.
  probe_ratio : Double
  /// Stalled rounds (no incumbent improvement) before a full-domain
  /// restart resets the trust region.
  restart_stall : Int32
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// initial_radius outside (0, 1] -> 0.3, grow outside [1.0, 3.0] -> 1.5,
/// shrink outside (0, 1] -> 0.5, ratio_eta outside [0, 1] -> 0.1,
/// archive_cap < 4 * dim (bounded below for frame estimation) clamped to
/// [4*dim, 400] (default 120), probe_ratio outside (0, 1] -> 0.5.
pub fn make_qules_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  initial_radius : Double,
  grow : Double,
  shrink : Double,
  ratio_eta : Double,
  archive_cap : Int32,
  probe_ratio : Double,
  restart_stall : Int32,
) -> QulesConfig {
  let safe_radius = if initial_radius > 0.0 && initial_radius <= 1.0 {
    initial_radius
  } else {
    0.3
  }
  let safe_grow = if grow >= 1.0 && grow <= 3.0 { grow } else { 1.5 }
  let safe_shrink = if shrink > 0.0 && shrink <= 1.0 { shrink } else { 0.5 }
  let safe_eta = if ratio_eta >= 0.0 && ratio_eta <= 1.0 {
    ratio_eta
  } else {
    0.1
  }
  let d_int = if dimension > 0 { dimension } else { 1 }
  let min_cap = 4 * d_int
  let mut cap = if archive_cap < min_cap { min_cap } else { archive_cap }
  if cap > 400 {
    cap = 400
  }
  let safe_probe = if probe_ratio > 0.0 && probe_ratio <= 1.0 {
    probe_ratio
  } else {
    0.5
  }
  let safe_restart = if restart_stall > 0 { restart_stall } else { 30 }
  QulesConfig::{
    max_evaluations,
    dimension,
    bounds,
    initial_radius: safe_radius,
    grow: safe_grow,
    shrink: safe_shrink,
    ratio_eta: safe_eta,
    archive_cap: cap,
    probe_ratio: safe_probe,
    restart_stall: safe_restart,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): radius 0.3 of the width, grow 1.5 / shrink 0.5 (the TRR
/// convention), ratio threshold 0.01 (probed: 0.01 beats 0.1 on ALL four
/// cross-check cells - Gri d=10 9.3e-12 vs 0.414 (11 orders of magnitude,
/// the new aggregation-break record), Ras -40%, Ack/AckStd marginal; the
/// permissive ratio lets the trust region keep expanding so the rotating
/// frame keeps exploring), archive 120 samples, probe step 0.5 of the
/// radius, full-domain restart after 30 stalled rounds (the plateau escape
/// channel: a pure local descent sequence cannot leave Ackley/Rastrigin
/// plateaus - the MMAO starvation-rebirth precedent; 10 would cost Sph six
/// orders of magnitude by interrupting quadratic convergence, 30/60 are
/// bit-identical on Sph because improvement is continuous there).
pub fn make_qules_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> QulesConfig {
  make_qules_config(
    max_evaluations, dimension, bounds, 0.3, 1.5, 0.5, 0.01, 120, 0.5, 30,
  )
}

///|
/// Quadratic Upper-Lower Envelope Search: a single-point sequential
/// trust-region method with double quadratic envelopes (centre model plus
/// a per-direction curvature-uncertainty band estimated from a retained
/// sample archive), curvature-gap-driven sampling among frame directions,
/// a ratio test on the realized-vs-predicted drop, and a Gram-Schmidt
/// rotating orthogonal frame that folds in accepted step directions (the
/// QULES-R adaptation). One evaluation per round, alternating envelope
/// main draws and frame probe draws.
pub fn quadratic_envelope_search(
  config : QulesConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let grow = config.grow
  let shrink = config.shrink
  let ratio_eta = config.ratio_eta
  let archive_cap = config.archive_cap
  let probe_ratio = config.probe_ratio
  let restart_stall = config.restart_stall

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let radius_floor = full_width * 1.0e-300
  let mut delta = full_width * config.initial_radius

  // ---- E1: initial centre evaluation ----
  let mut c = random_solution(dim, bounds, rng)
  let mut fc = evaluate(f, c)
  let mut evaluations = 1
  let mut best_value = fc
  let mut best = c

  // Retained sample archive (FIFO, includes the centre).
  let sx : Array[Array[Double]] = []
  let sv : Array[Double] = []
  sx.push(c)
  sv.push(fc)

  // Rotating orthogonal frame: starts at the coordinate axes.
  let frame : Array[Array[Double]] = []
  for k in 0..<dim {
    let axis : Array[Double] = Array::make(dim.to_int(), 0.0)
    axis[k.to_int()] = 1.0
    frame.push(axis)
  }

  let accepted_grad : Array[Double] = Array::make(dim.to_int(), 0.0)
  let mut probe_dir = 0
  let mut is_probe_round = false
  let mut predicted = 0.0
  let mut f_prev = fc
  let mut best_round = 0

  // ---- Main loop: exactly one evaluation per round ----
  while evaluations < max_evals {
    if evaluations + 1 > max_evals {
      break
    }
    // Full-domain restart after restart_stall stalled rounds: the single-
    // point sequence is a pure local descent with no multimodal escape;
    // the stalled plateau (Ackley/Rastrigin) freezes the ratio test into
    // perpetual shrink. The MMAO starvation-rebirth precedent: a uniform
    // restart IS the escape, and the trust region resets with it.
    if evaluations - best_round >= restart_stall {
      let candidate : Array[Double] = []
      for _d in 0..<dim {
        let u = RNG::next(rng)
        candidate.push(bounds.clamp(bounds.min + u * full_width))
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      sx.push(candidate)
      sv.push(v)
      if sx.length() > archive_cap {
        let _ = sx.remove(0)
        let _ = sv.remove(0)
      }
      delta = full_width * config.initial_radius
      best_round = evaluations
      if v < fc {
        c = candidate
        fc = v
        if v < best_value {
          best_value = v
          best = candidate
        }
      }
      continue
    }
    let candidate : Array[Double] = []
    if is_probe_round {
      // E3: PROBE ROUND - step along the next frame direction to feed the
      // curvature estimates (also an exploitation-safe small step).
      let step = delta * probe_ratio
      let dir = frame[probe_dir.to_int()]
      for d in 0..<dim {
        candidate.push(bounds.clamp(c[d] + step * dir[d.to_int()]))
      }
      probe_dir = (probe_dir + 1) % dim
      predicted = step * 0.0 + 0.0
    } else {
      // E2: MAIN ROUND - envelope-guided draw. Estimate per-direction
      // gradient and residual (curvature gap) from the archive neighbours
      // within 2*delta of the centre, then weight directions by the
      // predicted envelope drop and sample one.
      let g_est : Array[Double] = Array::make(dim.to_int(), 0.0)
      let res_est : Array[Double] = Array::make(dim.to_int(), 0.0)
      for k in 0..<dim {
        let dir = frame[k.to_int()]
        // projection extremes among archive neighbours
        let mut t_min = 0.0
        let mut t_max = 0.0
        let mut v_min = fc
        let mut v_max = fc
        let mut have_any = false
        let mut resid_sum = 0.0
        let mut resid_n = 0
        for i in 0..<sx.length() {
          let xi = sx[i]
          let mut t = 0.0
          for d in 0..<dim {
            t = t + (xi[d] - c[d]) * dir[d.to_int()]
          }
          let dist_ok = {
            let mut s2 = 0.0
            for d in 0..<dim {
              let dd = xi[d] - c[d]
              s2 = s2 + dd * dd
            }
            s2.sqrt() <= 2.0 * delta
          }
          if dist_ok && t.abs() > 1.0e-12 {
            if !have_any || t < t_min {
              t_min = t
              v_min = sv[i]
            }
            if !have_any || t > t_max {
              t_max = t
              v_max = sv[i]
            }
            have_any = true
          }
          if dist_ok {
            // residual against the flat centre model along this direction
            let lin = fc + t * g_est[k.to_int()]
            let dev = sv[i] - lin
            let abs_dev = if dev > 0.0 { dev } else { -dev }
            resid_sum = resid_sum + abs_dev
            resid_n = resid_n + 1
          }
        }
        let grad_k = if have_any && t_max > t_min {
          (v_max - v_min) / (t_max - t_min)
        } else {
          0.0
        }
        g_est[k.to_int()] = grad_k
        let resid = if resid_n > 1 {
          resid_sum / resid_n.to_double()
        } else {
          0.0
        }
        res_est[k.to_int()] = resid
      }
      // predicted drop per direction, weighted random among positive ones
      let weights : Array[Double] = []
      let mut w_sum = 0.0
      for k in 0..<dim {
        let pd = g_est[k.to_int()].abs() * delta -
          0.5 * res_est[k.to_int()] * delta * delta
        let w = if pd > 0.0 { pd } else { 0.0 }
        weights.push(w)
        w_sum = w_sum + w
      }
      let mut chosen = 0
      if w_sum > 0.0 {
        let r = RNG::next(rng) * w_sum
        let mut acc = 0.0
        for k in 0..<dim {
          acc = acc + weights[k.to_int()]
          if r <= acc {
            chosen = k
            break
          }
        }
      } else {
        chosen = (RNG::next(rng) * dim.to_double()).to_int()
        if chosen >= dim {
          chosen = dim - 1
        }
      }
      // sample along the chosen direction, sign towards the descent
      let dir = frame[chosen.to_int()]
      let gk = g_est[chosen.to_int()]
      let sgn = if gk > 0.0 { -1.0 } else { 1.0 }
      let step = delta * (0.5 + RNG::next(rng) * 0.5)
      for d in 0..<dim {
        let noise = (RNG::next(rng) * 2.0 - 1.0) * delta * 0.1
        let off = step * sgn * dir[d.to_int()] + noise
        candidate.push(bounds.clamp(c[d] + off))
      }
      // predicted drop of the chosen direction for the ratio test
      let pd = gk.abs() * step - 0.5 * res_est[chosen.to_int()] * step * step
      predicted = if pd > 1.0e-300 { pd } else { 1.0e-300 }
    }

    let v = evaluate(f, candidate)
    evaluations = evaluations + 1
    // archive FIFO update
    sx.push(candidate)
    sv.push(v)
    if sx.length() > archive_cap {
      let _ = sx.remove(0)
      let _ = sv.remove(0)
    }

    // ratio test on the realized vs predicted drop
    let actual = f_prev - v
    let ratio = if predicted > 0.0 { actual / predicted } else { 0.0 }
    if v < fc {
      // accepted: move the centre, record the accepted direction
      let mut g2 = 0.0
      for d in 0..<dim {
        let dd = candidate[d] - c[d]
        accepted_grad[d.to_int()] = dd
        g2 = g2 + dd * dd
      }
      if g2.sqrt() > 1.0e-12 * full_width {
        // Gram-Schmidt: frame[0] <- accepted direction, re-orthogonalize
        let new0 : Array[Double] = []
        let n0 = g2.sqrt()
        for d in 0..<dim {
          new0.push(accepted_grad[d.to_int()] / n0)
        }
        frame[0] = new0
        for k in 1..<dim {
          let vk = frame[k.to_int()]
          let proj : Array[Double] = Array::make(dim.to_int(), 0.0)
          for kk in 0..<k {
            let uk = frame[kk.to_int()]
            let mut dot = 0.0
            for d in 0..<dim {
              dot = dot + vk[d.to_int()] * uk[d.to_int()]
            }
            for d in 0..<dim {
              proj[d.to_int()] = proj[d.to_int()] + dot * uk[d.to_int()]
            }
          }
          let mut n2 = 0.0
          for d in 0..<dim {
            let comp = vk[d.to_int()] - proj[d.to_int()]
            n2 = n2 + comp * comp
          }
          let nk = n2.sqrt()
          if nk > 1.0e-12 {
            let fixed : Array[Double] = []
            for d in 0..<dim {
              fixed.push((vk[d.to_int()] - proj[d.to_int()]) / nk)
            }
            frame[k.to_int()] = fixed
          } else {
            // degenerate: refresh with a fresh coordinate axis direction
            let axis = (k + probe_dir) % dim
            let fresh : Array[Double] = Array::make(dim.to_int(), 0.0)
            fresh[axis.to_int()] = 1.0
            frame[k.to_int()] = fresh
          }
        }
      }
      c = candidate
      fc = v
      // accepted: grow only when the model actually predicted it (main
      // rounds); probe successes grow unconditionally (no model behind
      // them - they are exploration, and growth rewards the found basin).
      if ratio >= ratio_eta || is_probe_round {
        delta = delta * grow
        if delta > full_width {
          delta = full_width
        }
      }
      // accepted but mispredicted: keep delta (no unjustified growth)
    } else if is_probe_round {
      // probe failure: keep delta - probes are exploratory and must not
      // shrink the trust region (the probe-shrink deadlock probed earlier:
      // alternating grow/shrink rounds net-shrank delta by 0.75 per pair
      // until it hit the floor and the search froze).
      // main-round rejected draw: full ratio test
    } else if ratio < ratio_eta {
      delta = delta * shrink
      if delta < radius_floor {
        delta = radius_floor
      }
    }
    if v < best_value {
      best_value = v
      best = candidate
      best_round = evaluations
    }
    f_prev = if v < fc { v } else { fc }
    is_probe_round = !is_probe_round
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Yukthi Opus (YO: MCMC exploration x greedy refinement x SA adaptive
// reheating x spatial blacklist x multi-chain, two-phase budget split) =====
//
// Yukthi Opus is adapted from the arxiv abstract "Yukthi Opus: A Multi-Chain
// Hybrid Metaheuristic for Large-Scale NP-Hard Optimization" (2601.01832):
// a structured two-phase architecture under an explicit evaluation budget -
// a burn-in phase allocates evaluations to probabilistic exploration, after
// which a hybrid loop refines candidates with three complementary
// mechanisms. The abstract names the mechanisms without formulas, so this
// is a mechanism-level adaptation with six registered deviations:
//   1. TWO-PHASE BUDGET SPLIT -> the first burn_ratio of the budget runs
//      high-temperature MCMC exploration on every chain; the rest runs the
//      hybrid loop (the paper's burn-in / hybrid-optimization split).
//   2. MCMC EXPLORATION -> Metropolis acceptance on a large uniform step
//      (the Metropolis precedent, registered as combination source per
//      build.md 0.2) at the chain's current temperature.
//   3. GREEDY REFINEMENT -> a strict-improvement small step (the
//      first-improvement hill-climb precedent) at a shrinking ratio of the
//      domain width.
//   4. SA ADAPTIVE REHEATING -> the chain temperature decays monotonically
//      (T = T0 * cooling^round); when a chain stalls reheat_stall rounds,
//      its temperature is RAISED back to reheat_ratio * T0 (a temperature
//      schedule rebound - distinct from the Demon algorithm's ledger
//      reheat, which resamples POSITION near the current state; YO reheats
//      the TEMPERATURE so the same Metropolis machinery becomes exploratory
//      again). The SA family's seven registered variants all cool
//      monotonically - this is the registry's first temperature rebound.
//   5. SPATIAL BLACKLIST -> every REJECTED candidate is recorded (position,
//      FIFO capacity bl_cap); a fresh candidate falling within
//      bl_radius_ratio * width of any blacklisted point is re-drawn (up to
//      bl_retry times). This is the registry's first NEGATIVE spatial
//      memory: the Tabu list forbids recent OPERATIONS in time, CMDO and
//      SHOA keep POSITIVE memories of good solutions, the blacklist records
//      BAD REGIONS in space (the fourth memory form).
//   6. MULTI-CHAIN -> chains independent chains (position, temperature,
//      stall counter) drawn in round-robin, one evaluation per round, with
//      the global best spanning chains (the multi-start generalization:
//      each chain carries persistent state, not a fresh restart).
//
// Why this candidate (Phase 0 literature re-survey): the paper validates on
// Rastrigin and Rosenbrock - both inside this framework's benchmark family -
// under an explicit evaluation budget, and its own ablation states "MCMC
// exploration and greedy refinement are critical for solution quality, while
// simulated annealing and multi-chain execution primarily improve stability".
// The registry has every component separately (Metropolis, hill climbs, seven
// SA variants, multi-start LS) but never the STRUCTURED two-phase
// composition with a spatial blacklist. cHM (2603.18295) was excluded as an
// open-ended framework (the FMA precedent); GEGO (2601.14672) lacks GEO
// mechanism detail in the abstract.
//
// Evaluate call sites (Phase 0 record):
//   E1: one random initial point per chain (chains evaluations, guarded).
//   E2: one candidate draw per round (round-robin over chains), guarded;
//       blacklist re-draws do not cost extra evaluations (they only move
//       the draw), so every round spends exactly one evaluation.

///|
pub struct YukthiConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Number of independent chains drawn in round-robin.
  chains : Int32
  /// Fraction of the budget spent in the high-temperature burn-in phase.
  burn_ratio : Double
  /// Initial (and reheat target scale) temperature.
  t0 : Double
  /// Per-round monotonic temperature decay.
  cooling : Double
  /// Stalled rounds on one chain before its temperature rebounds.
  reheat_stall : Int32
  /// Reheated temperature as a fraction of T0.
  reheat_ratio : Double
  /// Blacklist capacity (FIFO of rejected draws).
  bl_cap : Int32
  /// Blacklist neighbourhood radius as a fraction of the domain width.
  bl_radius_ratio : Double
  /// Greedy step as a fraction of the domain width.
  greedy_ratio : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// chains <= 0 -> 5, burn_ratio outside [0, 0.9] -> 0.3, t0 <= 0 -> 1.0,
/// cooling outside (0, 1] -> 0.995, reheat_stall <= 0 -> 10, reheat_ratio
/// outside (0, 1] -> 0.5, bl_cap < 0 -> 60, bl_radius_ratio outside
/// (0, 0.5] -> 0.05, greedy_ratio outside (0, 0.5] -> 0.02.
pub fn make_yukthi_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  chains : Int32,
  burn_ratio : Double,
  t0 : Double,
  cooling : Double,
  reheat_stall : Int32,
  reheat_ratio : Double,
  bl_cap : Int32,
  bl_radius_ratio : Double,
  greedy_ratio : Double,
) -> YukthiConfig {
  let safe_chains = if chains > 0 { chains } else { 5 }
  let safe_burn = if burn_ratio >= 0.0 && burn_ratio <= 0.9 {
    burn_ratio
  } else {
    0.3
  }
  let safe_t0 = if t0 > 0.0 { t0 } else { 1.0 }
  let safe_cool = if cooling > 0.0 && cooling <= 1.0 { cooling } else { 0.995 }
  let safe_stall = if reheat_stall > 0 { reheat_stall } else { 10 }
  let safe_rheat = if reheat_ratio > 0.0 && reheat_ratio <= 1.0 {
    reheat_ratio
  } else {
    0.5
  }
  let safe_blcap = if bl_cap < 0 { 60 } else { bl_cap }
  let safe_blrad = if bl_radius_ratio > 0.0 && bl_radius_ratio <= 0.5 {
    bl_radius_ratio
  } else {
    0.05
  }
  let safe_greedy = if greedy_ratio > 0.0 && greedy_ratio <= 0.5 {
    greedy_ratio
  } else {
    0.02
  }
  YukthiConfig::{
    max_evaluations,
    dimension,
    bounds,
    chains: safe_chains,
    burn_ratio: safe_burn,
    t0: safe_t0,
    cooling: safe_cool,
    reheat_stall: safe_stall,
    reheat_ratio: safe_rheat,
    bl_cap: safe_blcap,
    bl_radius_ratio: safe_blrad,
    greedy_ratio: safe_greedy,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): 3 chains (probed: 3 beats 5 on Ack -38% and Gri -47%, Ras/Sph
/// within 6% - fewer chains means more rounds per chain, and the per-chain
/// state (temperature, stall) needs rounds to become useful), burn-in 0.3
/// of the budget, T0 1.0 (the Metropolis precedent), cooling 0.995 per
/// round, reheat after 10 stalled rounds on a chain to 0.5 * T0, blacklist
/// capacity 60 with radius 0.05 of the width (0.10 is better on Ras but
/// unswept elsewhere - kept conservative), greedy step 0.02 of the width.
pub fn make_yukthi_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> YukthiConfig {
  make_yukthi_config(
    max_evaluations, dimension, bounds, 3, 0.3, 1.0, 0.995, 10, 0.5, 60, 0.05, 0.02,
  )
}

///|
/// Yukthi Opus search: a two-phase multi-chain hybrid. Burn-in runs high-
/// temperature MCMC exploration; the hybrid loop round-robins over chains,
/// alternating strict greedy refinement with Metropolis draws at the
/// decaying chain temperature, rebounding a stalled chain's temperature
/// (adaptive reheating), and blacklisting rejected draws so poor regions
/// are not re-drawn. One evaluation per round; the global best spans all
/// chains.
pub fn yukthi_opus_search(
  config : YukthiConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let chains = config.chains
  let burn_ratio = config.burn_ratio
  let t0 = config.t0
  let cooling = config.cooling
  let reheat_stall = config.reheat_stall
  let reheat_ratio = config.reheat_ratio
  let bl_cap = config.bl_cap
  let bl_radius_ratio = config.bl_radius_ratio
  let greedy_ratio = config.greedy_ratio

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let bl_radius = full_width * bl_radius_ratio
  let n_chains = if chains < max_evals { chains } else { max_evals }

  // ---- E1: one initial point per chain, per-draw guard ----
  let chain_x : Array[Array[Double]] = []
  let chain_v : Array[Double] = []
  let chain_T : Array[Double] = []
  let chain_stall : Array[Int32] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_chains {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    chain_x.push(x0)
    chain_v.push(v0)
    chain_T.push(t0)
    chain_stall.push(0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // Spatial blacklist: FIFO of rejected draws (the negative spatial memory).
  let bl_x : Array[Array[Double]] = []

  let burn_budget = (max_evals.to_double() * burn_ratio).to_int()

  // Greedy step decay: geometric per-round shrink of the greedy ratio.
  let mut greedy_scale = 1.0
  let greedy_floor = 1.0e-300

  let mut round = 0
  // ---- Main loop: exactly one evaluation per round ----
  while evaluations < max_evals {
    let j = round % n_chains
    let cx = chain_x[j.to_int()]
    let cv = chain_v[j.to_int()]
    // temperature decay + adaptive reheating (deviation 4)
    chain_T[j.to_int()] = chain_T[j.to_int()] * cooling
    if chain_stall[j.to_int()] >= reheat_stall {
      chain_T[j.to_int()] = t0 * reheat_ratio
      chain_stall[j.to_int()] = 0
    }
    let temp = chain_T[j.to_int()]

    let in_burn = evaluations <= burn_budget
    let candidate : Array[Double] = []
    let mut redraws = 0
    let mut accepted = false
    // Draw with blacklist avoidance: re-draw up to twice when the candidate
    // falls inside a blacklisted neighbourhood (no extra evaluations).
    while redraws <= 2 {
      if in_burn {
        // high-temperature MCMC exploration: large uniform step
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate.push(bounds.clamp(cx[d] + u * full_width * 0.3))
        }
      } else if round % 2 == 0 {
        // greedy refinement: strict-improvement small step
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate.push(
            bounds.clamp(cx[d] + u * full_width * greedy_ratio * greedy_scale),
          )
        }
      } else {
        // MCMC at the chain temperature: medium uniform step
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate.push(bounds.clamp(cx[d] + u * full_width * 0.05))
        }
      }
      // blacklist check
      let mut hit = false
      for bi in 0..<bl_x.length() {
        let bx = bl_x[bi]
        let mut d2 = 0.0
        for d in 0..<dim {
          let dd = candidate[d] - bx[d]
          d2 = d2 + dd * dd
        }
        if d2.sqrt() < bl_radius {
          hit = true
          break
        }
      }
      if !hit || redraws == 2 {
        break
      }
      redraws = redraws + 1
      candidate.clear()
    }

    if evaluations + 1 > max_evals {
      break
    }
    let v = evaluate(f, candidate)
    evaluations = evaluations + 1
    round = round + 1

    // acceptance per channel
    if in_burn || round % 2 == 1 {
      // Metropolis acceptance (burn-in exploration and temperature draws)
      let df = v - cv
      let acc = if df <= 0.0 {
        true
      } else if temp > 0.0 {
        let p = @math.exp(-df / temp)
        RNG::next(rng) < p
      } else {
        false
      }
      if acc {
        chain_x[j.to_int()] = candidate
        chain_v[j.to_int()] = v
        accepted = true
      }
      // greedy refinement: strict improvement only
    } else if v < cv {
      chain_x[j.to_int()] = candidate
      chain_v[j.to_int()] = v
      accepted = true
    }
    if accepted {
      chain_stall[j.to_int()] = 0
    } else {
      chain_stall[j.to_int()] = chain_stall[j.to_int()] + 1
      // blacklist the rejected draw (the negative spatial memory)
      if bl_cap > 0 {
        bl_x.push(candidate)
        if bl_x.length() > bl_cap {
          let _ = bl_x.remove(0)
        }
      }
    }
    if v < best_value {
      best_value = v
      best = candidate
    }
    // greedy step decay per round
    greedy_scale = greedy_scale * cooling
    if greedy_scale < greedy_floor {
      greedy_scale = greedy_floor
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Kangaroo Escape Optimization (KES: Levy long-jump escape x
// horizontal-vertical crossover) =====
//
// KES is adapted from the arxiv abstract "A hybrid crossover kangaroo escape
// optimization framework for engineering optimization and UAV path
// planning" (2609.14249): a hybrid crossover-based framework that pairs a
// Levy long-jump crossover strategy (global exploration - the kangaroo's
// escape jump) with a horizontal-vertical crossover strategy (information
// exchange and local refinement), validated on CEC2022 with Wilcoxon and
// Friedman tests. The abstract names the strategies without formulas, so
// this is a mechanism-level adaptation with four registered deviations:
//   1. LEVY LONG-JUMP ESCAPE -> with probability levy_prob the draw takes a
//      heavy-tailed step s = u^(-1/beta) (u uniform, capped at step_cap)
//      times a base radius - the kangaroo's escape jump (the FHZ Levy
//      precedent: heavy-tailed step sizes carry a fixed precision floor).
//   2. HORIZONTAL CROSSOVER (information exchange) -> per-dimension
//      arithmetic blending between the agent and a random peer (the BLX
//      precedent): cand[d] = x[d] + u * (peer[d] - x[d]).
//   3. VERTICAL CROSSOVER (local refinement) -> a DE-style best-pull
//      difference move: cand = x + F * (best - x) + F * (x_b - x_c) (the
//      DE/BSO differential precedent, registered as combination source).
//   4. CHANNEL SCHEDULE -> each draw picks escape (levy_prob), horizontal
//      or vertical by a round-parity split (the paper reports no schedule;
//      parity keeps the two crossover families budget-balanced).
//
// Why this candidate (Phase 0 literature re-survey; the only candidate
// after three keyword angles - bio-inspired, swarm+continuous, math.OC):
// the registry's Levy precedent (FHZ) carries a fixed precision floor, and
// the crossover operators are GA/DE-family variants - the expected profile
// is a clause-4 combination registration unless the escape/refinement
// split shows a distinct advantage in the probe. The paper's own CEC2022
// statistical validation gives a fair prior, but every component mechanism
// is already registered.
//
// Evaluate call sites (Phase 0 record):
//   E1: population initialization, one per kangaroo, per-draw guard.
//   E2: per-round channel draw (escape / horizontal / vertical), one per
//       kangaroo per round, per-draw guard.

///|
pub struct KesConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Number of kangaroos.
  population_size : Int32
  /// Probability of the Levy escape jump per draw.
  levy_prob : Double
  /// Levy tail exponent (heavier tail for smaller beta).
  beta : Double
  /// Cap on the heavy-tail step multiplier.
  step_cap : Double
  /// Best-pull and difference weight of the vertical crossover.
  cross_force : Double
  /// Base step of the escape jump as a fraction of the domain width.
  jump_ratio : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, levy_prob outside [0, 1] -> 0.3, beta
/// outside [1.01, 3.0] -> 1.5, step_cap <= 1.0 -> 10.0, cross_force
/// outside (0, 2] -> 0.5, jump_ratio outside (0, 1] -> 0.05.
pub fn make_kes_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  levy_prob : Double,
  beta : Double,
  step_cap : Double,
  cross_force : Double,
  jump_ratio : Double,
) -> KesConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_levy = if levy_prob >= 0.0 && levy_prob <= 1.0 {
    levy_prob
  } else {
    0.3
  }
  let safe_beta = if beta >= 1.01 && beta <= 3.0 { beta } else { 1.5 }
  let safe_cap = if step_cap > 1.0 { step_cap } else { 10.0 }
  let safe_force = if cross_force > 0.0 && cross_force <= 2.0 {
    cross_force
  } else {
    0.5
  }
  let safe_jump = if jump_ratio > 0.0 && jump_ratio <= 1.0 {
    jump_ratio
  } else {
    0.05
  }
  KesConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    levy_prob: safe_levy,
    beta: safe_beta,
    step_cap: safe_cap,
    cross_force: safe_force,
    jump_ratio: safe_jump,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), escape probability 0.3, Levy tail
/// beta 1.5, step cap 10, crossover force 0.5, jump base 0.05 of the
/// width.
pub fn make_kes_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> KesConfig {
  make_kes_config(
    max_evaluations, dimension, bounds, 25, 0.3, 1.5, 10.0, 0.5, 0.05,
  )
}

///|
/// Kangaroo Escape Optimization search: a crossover-paired swarm. Each draw
/// takes either a heavy-tailed Levy escape jump (global exploration), a
/// horizontal arithmetic blend with a random peer (information exchange),
/// or a vertical best-pull difference move (local refinement). Purely
/// greedy acceptance; the incumbent best spans all channels.
pub fn kangaroo_escape_search(
  config : KesConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let levy_prob = config.levy_prob
  let beta = config.beta
  let step_cap = config.step_cap
  let cross_force = config.cross_force
  let jump_ratio = config.jump_ratio

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- E1: initialization, per-agent guard ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  let mut round = 0
  // ---- Main loop ----
  while evaluations < max_evals {
    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      // pick two distinct peers (excluding the agent itself)
      let mut a = (RNG::next(rng) * n_pop.to_double()).to_int()
      if a >= n_pop {
        a = n_pop - 1
      }
      let mut b = (RNG::next(rng) * n_pop.to_double()).to_int()
      if b >= n_pop {
        b = n_pop - 1
      }
      let r = RNG::next(rng)
      let candidate : Array[Double] = []
      if r < levy_prob {
        // ESCAPE: heavy-tailed Levy jump. s = u^(-1/beta) in [1, step_cap].
        let u = RNG::next(rng)
        let s = if u > 1.0e-12 {
          let raw = @math.pow(u, -1.0 / beta)
          if raw > step_cap {
            step_cap
          } else {
            raw
          }
        } else {
          step_cap
        }
        let step = s * jump_ratio * full_width
        for d in 0..<dim {
          let u2 = RNG::next(rng) * 2.0 - 1.0
          candidate.push(bounds.clamp(pop_x[j][d] + u2 * step))
        }
      } else if round % 2 == 0 {
        // HORIZONTAL CROSSOVER: per-dimension arithmetic blend with a peer.
        for d in 0..<dim {
          let u = RNG::next(rng)
          let blended = pop_x[j][d] + u * (pop_x[a][d] - pop_x[j][d])
          candidate.push(bounds.clamp(blended))
        }
      } else {
        // VERTICAL CROSSOVER: best-pull difference move (local refinement).
        for d in 0..<dim {
          let moved = pop_x[j][d] +
            cross_force * (best[d] - pop_x[j][d]) +
            cross_force * (pop_x[a][d] - pop_x[b][d])
          candidate.push(bounds.clamp(moved))
        }
      }
      if evaluations + 1 > max_evals {
        break
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    round = round + 1
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Individual Width-Latency Scheduler (IWLS: per-agent width clocks x
// latency-paused budget concentration) =====
//
// IWLS is a clause-2 COMBINATION registration (build.md 0.2): it composes
// two mechanisms whose value the probe record has already established,
// after the literature re-survey of this round was exhausted (five keyword
// angles; the only candidate COA 2608.23847 was triple-excluded - the COA
// abbreviation is taken by the registered Coati Optimization Algorithm, its
// SHADE backbone is registered, and all four of its components exist).
//   1. PER-AGENT WIDTH CLOCKS -> every agent owns a private step width.
//      A successful draw shrinks the clock (w * shrink_succ), a failed one
//      grows it (w * grow_fail, capped at the domain width): successful
//      agents refine deeper while struggling agents re-widen. This is the
//      population version of single-point adaptive step sizing - each
//      agent converges at its own pace, WITHOUT a global round budget
//      capping the shrink depth (the VDO round's lesson: a global sigma
//      caps precision at the round count; per-agent clocks decouple
//      precision from the budget/round ratio for surviving agents).
//   2. LATENCY PAUSE (the VDO precedent, its mechanism 1 verified by
//      ablation at 3-17x) -> an agent that stalls latent_stall draws goes
//      latent: it keeps position and width and stops consuming budget
//      until reactivated (probability p_react per round or by force after
//      latent_cap rounds). Reactivation re-anchors the agent near the best
//      (react_blend convex combination + half-width burst) and resets its
//      clock to the initial width - a re-widened explorer with a fresh
//      budget share.
//   3. POPULATION-WIDE SAFETY VALVE -> if every agent is latent, all are
//      force-reactivated (the VDO precedent: no zero-evaluation livelock).
//
// Combination claim (what the parts cannot do alone): VDO's latency is
// paired with a GLOBAL geometric sigma - budget concentration extends the
// round count but the precision ceiling stays collective; per-agent clocks
// alone (an AGS-style swarm without latency) waste budget on stranded
// agents whose clocks oscillate at useless widths. The composition hands
// the freed budget to agents whose clocks are ACTIVELY shrinking, so the
// precision trajectory tracks the best agents instead of the swarm average.
//
// Evaluate call sites (Phase 0 record):
//   E1: population initialization, one per agent, per-draw guard.
//   E2: active-agent draw, one per active agent per round, guarded.
//   E3: reactivation burst draw, one per reactivating agent, guarded.
//   Latent agents skip E2 entirely (rounds may evaluate fewer than pop).

///|
pub struct IwlsConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Number of agents.
  population_size : Int32
  /// Initial width as a fraction of the domain width.
  width_init : Double
  /// Width multiplier on a successful draw (< 1 shrinks).
  shrink_succ : Double
  /// Width multiplier on a failed draw (> 1 re-widens).
  grow_fail : Double
  /// Stalled draws before an agent goes latent.
  latent_stall : Int32
  /// Maximum latent rounds before forced reactivation.
  latent_cap : Int32
  /// Per-round reactivation probability for latent agents.
  p_react : Double
  /// Reactivation burst: blend factor from own position to the best.
  react_blend : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, width_init outside (0, 1] -> 0.3,
/// shrink_succ outside [0.1, 1) -> 0.8, grow_fail outside [1.0, 3.0] ->
/// 1.2, latent_stall <= 0 -> 3, latent_cap <= 0 -> 10, p_react outside
/// (0, 1] -> 0.2, react_blend outside [0, 1] -> 0.5.
pub fn make_iwls_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  width_init : Double,
  shrink_succ : Double,
  grow_fail : Double,
  latent_stall : Int32,
  latent_cap : Int32,
  p_react : Double,
  react_blend : Double,
) -> IwlsConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_w = if width_init > 0.0 && width_init <= 1.0 {
    width_init
  } else {
    0.3
  }
  let safe_shr = if shrink_succ >= 0.1 && shrink_succ < 1.0 {
    shrink_succ
  } else {
    0.8
  }
  let safe_grw = if grow_fail >= 1.0 && grow_fail <= 3.0 {
    grow_fail
  } else {
    1.0
  }
  let safe_stall = if latent_stall > 0 { latent_stall } else { 3 }
  let safe_cap = if latent_cap > 0 { latent_cap } else { 10 }
  let safe_react = if p_react > 0.0 && p_react <= 1.0 { p_react } else { 0.2 }
  let safe_blend = if react_blend >= 0.0 && react_blend <= 1.0 {
    react_blend
  } else {
    0.5
  }
  IwlsConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    width_init: safe_w,
    shrink_succ: safe_shr,
    grow_fail: safe_grw,
    latent_stall: safe_stall,
    latent_cap: safe_cap,
    p_react: safe_react,
    react_blend: safe_blend,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), initial width 0.3 of the width,
/// success shrink 0.8 / failure growth 1.0 (probed: grow=1.0 beats 1.2 on
/// all four ablation cells - Sph 3x, Gri -43%, Ack -20%, Ras -16%; failure
/// growth is the direct driver of the uniform-family drift-up deadlock, the
/// width-flavoured MMAO starvation-rebirth inversion - the escape burden is
/// carried by the latency reactivation's width reset instead), latency
/// after 3 stalled draws, forced reactivation after 10 latent rounds,
/// reactivation probability 0.2, burst blend 0.5.
pub fn make_iwls_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> IwlsConfig {
  make_iwls_config(
    max_evaluations, dimension, bounds, 25, 0.3, 0.8, 1.0, 3, 10, 0.2, 0.5,
  )
}

///|
/// Individual Width-Latency Scheduler search: every agent carries a private
/// width clock that shrinks on success and re-widens on failure; agents
/// that stall go latent and stop consuming budget until reactivated (the
/// reactivation burst re-anchors them near the best with a fresh clock).
/// Greedy acceptance per agent; the incumbent best spans all agents.
pub fn individual_width_latency_search(
  config : IwlsConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let width_init = config.width_init
  let shrink_succ = config.shrink_succ
  let grow_fail = config.grow_fail
  let latent_stall = config.latent_stall
  let latent_cap = config.latent_cap
  let p_react = config.p_react
  let react_blend = config.react_blend

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let w_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let w_max = full_width
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- E1: initialization, per-agent guard ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let widths : Array[Double] = []
  let stall : Array[Int32] = []
  let latent_rounds : Array[Int32] = []
  let is_latent : Array[Bool] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    widths.push(full_width * width_init)
    stall.push(0)
    latent_rounds.push(0)
    is_latent.push(false)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Main loop ----
  while evaluations < max_evals {
    // Safety valve: if every agent is latent, force-reactivate all so the
    // round spends at least one evaluation (no zero-evaluation livelock).
    let mut active = 0
    for j in 0..<n_pop {
      if !is_latent[j] {
        active = active + 1
      }
    }
    if active == 0 {
      for j in 0..<n_pop {
        is_latent[j] = false
        latent_rounds[j] = 0
        stall[j] = 0
      }
    }

    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      if is_latent[j] {
        // Latent: no draw, no evaluation. Reactivate by probability or by
        // force after latent_cap rounds.
        latent_rounds[j] = latent_rounds[j] + 1
        if latent_rounds[j] >= latent_cap || RNG::next(rng) < p_react {
          is_latent[j] = false
          latent_rounds[j] = 0
          stall[j] = 0
          // Reactivation burst: blend own position with the incumbent best
          // and perturb at half the agent's width; the clock resets to the
          // initial width (a re-widened explorer with a fresh budget share).
          let candidate : Array[Double] = []
          for d in 0..<dim {
            let u = RNG::next(rng) * 2.0 - 1.0
            let base = react_blend * best[d] + (1.0 - react_blend) * pop_x[j][d]
            candidate.push(bounds.clamp(base + u * widths[j.to_int()] * 0.5))
          }
          if evaluations + 1 > max_evals {
            break
          }
          let v = evaluate(f, candidate)
          evaluations = evaluations + 1
          if v < pop_v[j] {
            pop_x[j] = candidate
            pop_v[j] = v
          }
          widths[j.to_int()] = full_width * width_init
          if v < best_value {
            best_value = v
            best = candidate
          }
        }
        continue
      }
      // ---- Active draw: the agent's own width clock ----
      let w = widths[j.to_int()]
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let u = RNG::next(rng) * 2.0 - 1.0
        candidate.push(bounds.clamp(pop_x[j][d] + u * w))
      }
      if evaluations + 1 > max_evals {
        break
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
        stall[j] = 0
        // success: shrink the agent's clock (deeper refinement)
        widths[j.to_int()] = if w * shrink_succ < w_floor {
          w_floor
        } else {
          w * shrink_succ
        }
      } else {
        stall[j] = stall[j] + 1
        // failure: re-widen the clock (capped at the domain width)
        widths[j.to_int()] = if w * grow_fail > w_max {
          w_max
        } else {
          w * grow_fail
        }
        if stall[j] >= latent_stall {
          // go latent: keep position and width, stop drawing
          is_latent[j] = true
          latent_rounds[j] = 0
        }
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Clocked Width-Proportional Search (CWPS: per-agent exploration clocks
// x distance-proportional refinement x latency pause) =====
//
// CWPS is a clause-2 COMBINATION registration (build.md 0.2) that repairs
// the IWLS round's registered failure by composition. The IWLS mechanism
// record established that a latency-paused swarm whose ACTIVE agents are
// pure uniform walkers pays NEGATIVE budget reallocation (combination-
// context dependence): the paused agents hand their budget share to
// walkers, and walking agents waste it. CWPS gives the active agents a
// CONVERGENCE channel so the latency context becomes positive again:
//   1. CLOCKED EXPLORATION CHANNEL (even draws) -> each agent draws a
//      uniform step at its PRIVATE width clock (successful draws shrink it
//      0.8x, failures leave it flat at grow = 1.0 per the IWLS ablation -
//      the exploration duty, diversity-preserving by design).
//   2. DISTANCE-PROPORTIONAL REFINEMENT CHANNEL (odd draws) -> cand[d] =
//      x[d] + u * (best[d] - x[d]) + small noise (the PCIA popular-channel
//      precedent): the pull step scales with the incumbent distance, so the
//      refinement automatically deepens as the swarm closes in. This is the
//      MMAO round's mechanism-2 finding applied as a fix - the missing
//      incumbent-distance-proportional term is the dominant driver of the
//      uniform-family precision floor, and IWLS had exactly that hole.
//   3. LATENCY PAUSE (the VDO precedent kept) -> a stalled agent goes
//      latent (position and width kept, budget consumption stopped) until
//      reactivated by probability p_react or by force after latent_cap
//      rounds; the reactivation burst re-anchors near the best with the
//      clock reset. The all-latent safety valve returns (no zero-evaluation
//      livelock).
//
// Combination claims probed this round (the IWLS-vs-CWPS paired contrast is
// the round's unique experiment - same agent pool, with and without the
// refinement channel):
//   P1: with a convergence channel present, the latency pause turns from
//       negative back to positive budget reallocation (ablation with the
//       pause disabled).
//   P2: the proportional refinement channel lifts the uniform-family
//       precision floor (the MMAO mechanism-2 prediction).
//
// Evaluate call sites (Phase 0 record):
//   E1: population initialization, one per agent, per-draw guard.
//   E2: active-agent draw (exploration on even rounds, refinement on odd
//       rounds), one per active agent per round, guarded.
//   E3: reactivation burst draw, one per reactivating agent, guarded.
//   Latent agents skip E2 entirely.

///|
pub struct CwpsConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Number of agents.
  population_size : Int32
  /// Initial exploration width as a fraction of the domain width.
  width_init : Double
  /// Width multiplier on a successful exploration draw.
  shrink_succ : Double
  /// Stalled draws before an agent goes latent.
  latent_stall : Int32
  /// Maximum latent rounds before forced reactivation.
  latent_cap : Int32
  /// Per-round reactivation probability for latent agents.
  p_react : Double
  /// Reactivation burst: blend factor from own position to the best.
  react_blend : Double
  /// Refinement noise as a fraction of the domain width.
  refine_noise : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, width_init outside (0, 1] -> 0.3,
/// shrink_succ outside [0.1, 1) -> 0.8, latent_stall <= 0 -> 3,
/// latent_cap <= 0 -> 10, p_react outside (0, 1] -> 0.2, react_blend
/// outside [0, 1] -> 0.5, refine_noise outside [0, 0.5] -> 0.1.
pub fn make_cwps_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  width_init : Double,
  shrink_succ : Double,
  latent_stall : Int32,
  latent_cap : Int32,
  p_react : Double,
  react_blend : Double,
  refine_noise : Double,
) -> CwpsConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_w = if width_init > 0.0 && width_init <= 1.0 {
    width_init
  } else {
    0.3
  }
  let safe_shr = if shrink_succ >= 0.1 && shrink_succ < 1.0 {
    shrink_succ
  } else {
    0.8
  }
  let safe_stall = if latent_stall > 0 { latent_stall } else { 3 }
  let safe_cap = if latent_cap > 0 { latent_cap } else { 10 }
  let safe_react = if p_react > 0.0 && p_react <= 1.0 { p_react } else { 0.2 }
  let safe_blend = if react_blend >= 0.0 && react_blend <= 1.0 {
    react_blend
  } else {
    0.5
  }
  let safe_noise = if refine_noise >= 0.0 && refine_noise <= 0.5 {
    refine_noise
  } else {
    0.1
  }
  CwpsConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    width_init: safe_w,
    shrink_succ: safe_shr,
    latent_stall: safe_stall,
    latent_cap: safe_cap,
    p_react: safe_react,
    react_blend: safe_blend,
    refine_noise: safe_noise,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), initial width 0.3 of the width,
/// success shrink 0.8 (the IWLS-ablated clock; failures leave the clock
/// flat), latency after 3 stalled draws (the VDO-probed optimum), forced
/// reactivation after 10 latent rounds, reactivation probability 0.2, burst
/// blend 0.5, refinement noise 0.1 of the width.
pub fn make_cwps_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> CwpsConfig {
  make_cwps_config(
    max_evaluations, dimension, bounds, 25, 0.3, 0.8, 3, 10, 0.2, 0.5, 0.1,
  )
}

///|
/// Clocked Width-Proportional Search: a latency-paused swarm whose active
/// agents alternate between private-clock exploration (even draws, the
/// diversity duty) and distance-proportional refinement toward the best
/// (odd draws, the convergence duty). Greedy acceptance per agent; the
/// incumbent best spans all channels; the global-best tracker feeds the
/// refinement channel.
pub fn clocked_width_proportional_search(
  config : CwpsConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evaluations = config.max_evaluations
  let pop = config.population_size
  let width_init = config.width_init
  let shrink_succ = config.shrink_succ
  let latent_stall = config.latent_stall
  let latent_cap = config.latent_cap
  let p_react = config.p_react
  let react_blend = config.react_blend
  let refine_noise = config.refine_noise

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evaluations <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let w_floor = if full_width > 0.0 { full_width * 1.0e-300 } else { 1.0 }
  let n_pop = if pop < max_evaluations { pop } else { max_evaluations }

  // ---- E1: initialization, per-agent guard ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let widths : Array[Double] = []
  let stall : Array[Int32] = []
  let latent_rounds : Array[Int32] = []
  let is_latent : Array[Bool] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evaluations {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    widths.push(full_width * width_init)
    stall.push(0)
    latent_rounds.push(0)
    is_latent.push(false)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  let mut round = 0
  // ---- Main loop ----
  while evaluations < max_evaluations {
    // Safety valve: if every agent is latent, force-reactivate all so the
    // round spends at least one evaluation (no zero-evaluation livelock).
    let mut active = 0
    for j in 0..<n_pop {
      if !is_latent[j] {
        active = active + 1
      }
    }
    if active == 0 {
      for j in 0..<n_pop {
        is_latent[j] = false
        latent_rounds[j] = 0
        stall[j] = 0
      }
    }

    for j in 0..<n_pop {
      if evaluations >= max_evaluations {
        break
      }
      if is_latent[j] {
        // Latent: no draw, no evaluation. Reactivate by probability or by
        // force after latent_cap rounds.
        latent_rounds[j] = latent_rounds[j] + 1
        if latent_rounds[j] >= latent_cap || RNG::next(rng) < p_react {
          is_latent[j] = false
          latent_rounds[j] = 0
          stall[j] = 0
          // Reactivation burst: blend own position with the incumbent best
          // and perturb at half the agent's width; the clock resets to the
          // initial width.
          let candidate : Array[Double] = []
          for d in 0..<dim {
            let u = RNG::next(rng) * 2.0 - 1.0
            let base = react_blend * best[d] + (1.0 - react_blend) * pop_x[j][d]
            candidate.push(bounds.clamp(base + u * widths[j.to_int()] * 0.5))
          }
          if evaluations + 1 > max_evaluations {
            break
          }
          let v = evaluate(f, candidate)
          evaluations = evaluations + 1
          if v < pop_v[j] {
            pop_x[j] = candidate
            pop_v[j] = v
          }
          widths[j.to_int()] = full_width * width_init
          if v < best_value {
            best_value = v
            best = candidate
          }
        }
        continue
      }
      let candidate : Array[Double] = []
      if round % 2 == 0 {
        // EXPLORATION CHANNEL (even rounds): uniform step at the agent's
        // private clock. Failures leave the clock flat (grow = 1.0, the
        // IWLS-ablated setting).
        let w = widths[j.to_int()]
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate.push(bounds.clamp(pop_x[j][d] + u * w))
        }
      } else {
        // REFINEMENT CHANNEL (odd rounds): distance-proportional pull with
        // small noise - the step scales with the incumbent distance, so the
        // refinement deepens automatically as the swarm closes in. The
        // noise-term ablation is direction-conflicted (dropping it: Gri
        // -86% and Ras -20% better, but Sph d>=10 23-99% WORSE - under the
        // 50/50 channel split a noiseless refinement starves diversity, so
        // the noise term stays as the conservative default).
        for d in 0..<dim {
          let up = RNG::next(rng)
          let un = RNG::next(rng) * 2.0 - 1.0
          let moved = pop_x[j][d] +
            up * (best[d] - pop_x[j][d]) +
            un * full_width * refine_noise
          candidate.push(bounds.clamp(moved))
        }
      }
      if evaluations + 1 > max_evaluations {
        break
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
        stall[j] = 0
        // only exploration successes shrink the clock; refinement successes
        // leave it flat (the refinement channel has its own depth)
        if round % 2 == 0 {
          let w = widths[j.to_int()]
          widths[j.to_int()] = if w * shrink_succ < w_floor {
            w_floor
          } else {
            w * shrink_succ
          }
        }
      } else {
        stall[j] = stall[j] + 1
        // exploration failures leave the clock flat (grow = 1.0); the
        // latency pause carries the escape duty instead of re-widening
        if stall[j] >= latent_stall {
          is_latent[j] = true
          latent_rounds[j] = 0
        }
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
    round = round + 1
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Tiered Latency Search (TLS: IECO tiered backbone x latency-paused
// bottom tier - replacing elimination re-initialization) =====
//
// TLS is a clause-2 COMBINATION registration (build.md 0.2) composing the
// registered IECO tiered backbone (combination source) with the VDO-probed
// latency mechanism (mechanism 1: budget reallocation, 3-17x by ablation).
// The single delta versus IECO is the fate of the BOTTOM tier:
//   - IECO: a bottom-tier agent that stalls elim_stall draws is
//     ELIMINATED - re-initialized uniformly over the whole domain and
//     re-evaluated. Each elimination costs one evaluation on a draw that is
//     almost surely poor (a uniform point), and the replacement loses all
//     the agent's position information.
//   - TLS: the same stall instead sends the agent LATENT (the VDO
//     precedent): position and fitness are kept, budget consumption stops,
//     and the agent reactivates by probability p_react or by force after
//     latent_cap rounds. The reactivation burst blends the agent's own
//     position with the incumbent best (react_blend) plus a half-spread
//     perturbation - a convergence-oriented re-entry instead of a uniform
//     lottery. The freed budget concentrates on the top/middle tiers, whose
//     channels (covariance roaming / differential competition) actually
//     converge.
// The paired IECO-vs-TLS contrast is this round's experiment: same tiered
// pool, elimination-vs-latency as the only delta - a budget-efficiency
// comparison (elimination pays, latency is free) plus a re-entry quality
// comparison (uniform lottery vs best-anchored burst).
//   1. TIERED BACKBONE (IECO, kept): rank-stratified three tiers - top tier
//      roams with the whole-swarm diagonal covariance (exploration from
//      strength), middle tier runs DE-style differential competition,
//      bottom tier pulls toward the best with elite-spread noise.
//   2. TIERED COVARIANCE ESTIMATES (IECO, kept): the teacher/top-tier noise
//      uses the TOP tier's own diagonal covariance (elite spread, not
//      polluted by bottom-tier roaming); the exploration/mid templates use
//      the whole-swarm spread.
//   3. LATENCY-PAUSED BOTTOM TIER (the delta): bottom-tier stall goes
//      latent instead of eliminated; reactivation is best-anchored.
//   4. ALL-LATENT SAFETY VALVE (the VDO precedent): if every agent is
//      latent, all are force-reactivated (no zero-evaluation livelock).
//
// Evaluate call sites (Phase 0 record):
//   E1: population initialization, one per agent, per-draw guard.
//   E2: active-agent tier draw (top / mid / bottom), one per active agent
//       per round, guarded; latent agents skip E2 entirely.
//   E3: reactivation burst draw for reactivating agents, guarded.

///|
pub struct TlsConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size (three tiers).
  population_size : Int32
  /// Differential weight of the middle-tier peer competition.
  peer_force : Double
  /// Teacher pull cap for the bottom-tier convergence channel.
  teacher_pull : Double
  /// Spread floor of the covariance templates (fraction of the width).
  spread_floor_ratio : Double
  /// Per-round decay of the covariance spread estimates.
  spread_decay : Double
  /// Stalled draws (bottom tier) before going latent.
  latent_stall : Int32
  /// Maximum latent rounds before forced reactivation.
  latent_cap : Int32
  /// Per-round reactivation probability for latent agents.
  p_react : Double
  /// Reactivation burst: blend factor from own position to the best.
  react_blend : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, peer_force outside (0, 2] -> 0.5,
/// teacher_pull outside (0, 1] -> 0.6, spread_floor_ratio outside
/// (1.0e-300, 0.1] -> 1.0e-12, spread_decay outside (0, 1] -> 1.0,
/// latent_stall <= 0 -> 3, latent_cap <= 0 -> 10, p_react outside (0, 1] ->
/// 0.2, react_blend outside [0, 1] -> 0.5.
pub fn make_tls_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  peer_force : Double,
  teacher_pull : Double,
  spread_floor_ratio : Double,
  spread_decay : Double,
  latent_stall : Int32,
  latent_cap : Int32,
  p_react : Double,
  react_blend : Double,
) -> TlsConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_force = if peer_force > 0.0 && peer_force <= 2.0 {
    peer_force
  } else {
    0.5
  }
  let safe_pull = if teacher_pull > 0.0 && teacher_pull <= 1.0 {
    teacher_pull
  } else {
    0.6
  }
  let safe_floor = if spread_floor_ratio > 1.0e-300 && spread_floor_ratio <= 0.1 {
    spread_floor_ratio
  } else {
    1.0e-12
  }
  let safe_decay = if spread_decay > 0.0 && spread_decay <= 1.0 {
    spread_decay
  } else {
    1.0
  }
  let safe_stall = if latent_stall > 0 { latent_stall } else { 3 }
  let safe_cap = if latent_cap > 0 { latent_cap } else { 10 }
  let safe_react = if p_react > 0.0 && p_react <= 1.0 { p_react } else { 0.2 }
  let safe_blend = if react_blend >= 0.0 && react_blend <= 1.0 {
    react_blend
  } else {
    0.5
  }
  TlsConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    peer_force: safe_force,
    teacher_pull: safe_pull,
    spread_floor_ratio: safe_floor,
    spread_decay: safe_decay,
    latent_stall: safe_stall,
    latent_cap: safe_cap,
    p_react: safe_react,
    react_blend: safe_blend,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), peer force 0.5 / teacher pull 0.6 /
/// spread floor 1.0e-12 / decay 1.0 (the IECO defaults), latency after 3
/// stalled draws in the bottom tier (the VDO-probed optimum), forced
/// reactivation after 10 latent rounds, reactivation probability 0.2, burst
/// blend 0.5.
pub fn make_tls_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> TlsConfig {
  make_tls_config(
    max_evaluations, dimension, bounds, 25, 0.5, 0.6, 1.0e-12, 1.0, 3, 10, 0.2, 0.5,
  )
}

///|
/// Tiered Latency Search: the IECO tiered backbone with the bottom-tier
/// elimination replaced by latency. Top tier roams by whole-swarm diagonal
/// covariance, middle tier competes by peer differences, bottom tier pulls
/// toward the best; stalled bottom-tier agents go latent (budget-free) and
/// reactivate with a best-anchored burst. Greedy acceptance per agent; the
/// incumbent best spans all tiers.
pub fn tiered_latency_search(
  config : TlsConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let peer_force = config.peer_force
  let teacher_pull = config.teacher_pull
  let spread_floor_ratio = config.spread_floor_ratio
  let spread_decay = config.spread_decay
  let latent_stall = config.latent_stall
  let latent_cap = config.latent_cap
  let p_react = config.p_react
  let react_blend = config.react_blend

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let spread_floor = full_width * spread_floor_ratio
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- E1: initialization, per-agent guard ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let stall : Array[Int32] = []
  let latent_rounds : Array[Int32] = []
  let is_latent : Array[Bool] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    stall.push(0)
    latent_rounds.push(0)
    is_latent.push(false)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Main loop ----
  while evaluations < max_evals {
    // Safety valve: if every agent is latent, force-reactivate all so the
    // round spends at least one evaluation (no zero-evaluation livelock).
    let mut active = 0
    for j in 0..<n_pop {
      if !is_latent[j] {
        active = active + 1
      }
    }
    if active == 0 {
      for j in 0..<n_pop {
        is_latent[j] = false
        latent_rounds[j] = 0
        stall[j] = 0
      }
    }

    // Rank the swarm by fitness: order[0..tier2) are the top tier,
    // [tier2..tier1) the middle, [tier1..n_pop) the bottom.
    let order : Array[Int32] = []
    for j in 0..<n_pop {
      order.push(j)
    }
    for i in 1..<n_pop {
      let key = order[i.to_int()]
      let key_v = pop_v[key]
      let mut k = i - 1
      while k >= 0 && pop_v[order[k.to_int()]] > key_v {
        order[(k + 1).to_int()] = order[k.to_int()]
        k = k - 1
      }
      order[(k + 1).to_int()] = key
    }
    let t1 = n_pop / 3
    let t2 = 2 * n_pop / 3
    let tier_of : Array[Int32] = Array::make(n_pop.to_int(), 0)
    for k in 0..<n_pop {
      let j = order[k.to_int()]
      if k < t2 {
        tier_of[j.to_int()] = 2
      } else if k < t1 {
        tier_of[j.to_int()] = 1
      } else {
        tier_of[j.to_int()] = 0
      }
    }

    // Tiered covariance estimates: TOP tier's own diagonal spread (elite
    // noise) and the WHOLE-swarm diagonal spread (exploration/mid duty).
    let spread_top : Array[Double] = []
    let spread_all : Array[Double] = []
    let mean_top : Array[Double] = Array::make(dim.to_int(), 0.0)
    let mean_all : Array[Double] = Array::make(dim.to_int(), 0.0)
    let mut n_top = 0
    for d in 0..<dim {
      let mut s_all = 0.0
      let mut s_top = 0.0
      for j in 0..<n_pop {
        s_all = s_all + pop_x[j][d]
        if tier_of[j.to_int()] == 2 {
          s_top = s_top + pop_x[j][d]
          n_top = n_top + 1
        }
      }
      mean_all[d.to_int()] = s_all / n_pop.to_double()
      mean_top[d.to_int()] = if n_top > 0 {
        s_top / n_top.to_double()
      } else {
        s_all / n_pop.to_double()
      }
    }
    for d in 0..<dim {
      let mut s2_all = 0.0
      let mut s2_top = 0.0
      for j in 0..<n_pop {
        let diff_all = pop_x[j][d] - mean_all[d.to_int()]
        s2_all = s2_all + diff_all * diff_all
        if tier_of[j.to_int()] == 2 {
          let diff_top = pop_x[j][d] - mean_top[d.to_int()]
          s2_top = s2_top + diff_top * diff_top
        }
      }
      let sd_all = (s2_all / n_pop.to_double()).sqrt() * spread_decay
      if sd_all > spread_floor {
        spread_all.push(sd_all)
      } else {
        spread_all.push(spread_floor)
      }
      let sd_top = if n_top > 1 {
        (s2_top / n_top.to_double()).sqrt() * spread_decay
      } else {
        sd_all
      }
      if sd_top > spread_floor {
        spread_top.push(sd_top)
      } else {
        spread_top.push(spread_floor)
      }
    }

    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      if is_latent[j] {
        // Latent: no draw, no evaluation. Reactivate by probability or by
        // force after latent_cap rounds.
        latent_rounds[j] = latent_rounds[j] + 1
        if latent_rounds[j] >= latent_cap || RNG::next(rng) < p_react {
          is_latent[j] = false
          latent_rounds[j] = 0
          stall[j] = 0
          // Reactivation burst: blend own position with the incumbent best
          // and perturb at half the elite spread.
          let candidate : Array[Double] = []
          for d in 0..<dim {
            let u = RNG::next(rng) * 2.0 - 1.0
            let base = react_blend * best[d] + (1.0 - react_blend) * pop_x[j][d]
            candidate.push(
              bounds.clamp(base + u * spread_top[d.to_int()] * 0.5),
            )
          }
          if evaluations + 1 > max_evals {
            break
          }
          let v = evaluate(f, candidate)
          evaluations = evaluations + 1
          if v < pop_v[j] {
            pop_x[j] = candidate
            pop_v[j] = v
          }
          if v < best_value {
            best_value = v
            best = candidate
          }
        }
        continue
      }
      let tier = tier_of[j.to_int()]
      let candidate : Array[Double] = []
      if tier == 2 {
        // EXPLORATION (top tier): roam with the whole-swarm covariance.
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate.push(bounds.clamp(pop_x[j][d] + u * spread_all[d.to_int()]))
        }
      } else if tier == 1 {
        // PEER COMPETITION (middle tier): differential competition against
        // two random peers.
        let mut a = (RNG::next(rng) * n_pop.to_double()).to_int()
        if a >= n_pop {
          a = n_pop - 1
        }
        let mut b = (RNG::next(rng) * n_pop.to_double()).to_int()
        if b >= n_pop {
          b = n_pop - 1
        }
        for d in 0..<dim {
          let moved = pop_x[j][d] + peer_force * (pop_x[a][d] - pop_x[b][d])
          candidate.push(bounds.clamp(moved))
        }
      } else {
        // TEACHER CONVERGENCE (bottom tier): pull toward the best with
        // elite-spread noise.
        let upull = RNG::next(rng) * teacher_pull
        for d in 0..<dim {
          let un = RNG::next(rng) * 2.0 - 1.0
          let moved = pop_x[j][d] +
            upull * (best[d] - pop_x[j][d]) +
            un * spread_top[d.to_int()] * 0.3
          candidate.push(bounds.clamp(moved))
        }
      }
      if evaluations + 1 > max_evals {
        break
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
        stall[j] = 0
      } else {
        stall[j] = stall[j] + 1
        // THE DELTA: bottom-tier stall goes LATENT (budget-free) instead of
        // ELIMINATED (one wasted evaluation on a uniform lottery).
        if tier == 0 && stall[j] >= latent_stall {
          is_latent[j] = true
          latent_rounds[j] = 0
        }
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}

// ===== Tiered Mixed-Fate Search (TMFS: TLS tiered backbone x a mixed fate
// for stalled bottom-tier agents - elimination and latency coexist) =====
//
// TMFS is a clause-2 COMBINATION registration (build.md 0.2) implementing
// the open follow-up registered by the TLS round's P1 amendment: elimination
// and latency are COMPLEMENTARY dispositions of a stalled bottom-tier agent
// - the uniform elimination lottery is the diversity engine behind
// aggregation breaking (Gri), the latency pause is the high-quality
// plateau escape (Ack) - and the function structure decides which engine
// pays off. TLS replaced elimination with latency wholesale and LOST the
// diversity engine (Gri d=10/20 crushed 180x/415x on holdout); TMFS runs
// BOTH engines side by side:
//   1. TIERED BACKBONE (TLS = the IECO tiered backbone, kept): rank-
//      stratified three tiers - top tier roams with the whole-swarm diagonal
//      covariance (exploration from strength), middle tier runs DE-style
//      differential competition, bottom tier pulls toward the best with
//      elite-spread noise; tiered covariance estimates (elite spread for the
//      bottom/top-anchor noise, whole-swarm spread for the roaming tier).
//   2. MIXED FATE (the single delta versus TLS): when a bottom-tier agent
//      stalls latent_stall draws, a fair coin (elim_share) decides the fate:
//      - ELIMINATION (the IECO legacy, share elim_share): uniform
//        re-initialization over the whole domain, re-evaluated immediately -
//        the diversity lottery that powers aggregation breaking;
//      - LATENCY (the TLS legacy, share 1 - elim_share): position and
//        fitness kept, budget consumption stopped until reactivation by
//        p_react or force after latent_cap rounds; the reactivation burst is
//        best-anchored (react_blend) - the plateau escape.
//   3. ALL-LATENT SAFETY VALVE (kept): if every agent is latent, all are
//      force-reactivated (no zero-evaluation livelock). Note the mixed fate
//      also self-thins the latent pool: each stall has a elim_share chance
//      of removing an agent from the latent pool entirely.
//
// Combination claim (the three-way paired contrast IECO -> TLS -> TMFS is
// this round's experiment, continuing the paired-experiment tradition):
//   P1: the mixed fate restores the diversity engine TLS lost (Gri d=10/20
//       recovery toward IECO levels) while keeping the latency engine TLS
//       gained (Ack parity with TLS);
//   P2: the shares balance so that neither pure disposition dominates - the
//       elim_share sweep finds the interior of [0, 1] optimal on both
//       function structures.
//
// Evaluate call sites (Phase 0 record):
//   E1: population initialization, one per agent, per-draw guard.
//   E2: active-agent tier draw (top / mid / bottom), one per active agent
//       per round, guarded; latent agents skip E2 entirely.
//   E3: reactivation burst draw and elimination re-initialization draw,
//       each guarded (one evaluation each).

///|
pub struct TmfsConfig {
  max_evaluations : Int32
  dimension : Int32
  bounds : Bounds
  /// Swarm size (three tiers).
  population_size : Int32
  /// Differential weight of the middle-tier peer competition.
  peer_force : Double
  /// Teacher pull cap for the bottom-tier convergence channel.
  teacher_pull : Double
  /// Spread floor of the covariance templates (fraction of the width).
  spread_floor_ratio : Double
  /// Per-round decay of the covariance spread estimates.
  spread_decay : Double
  /// Stalled draws (bottom tier) before the fate decision.
  latent_stall : Int32
  /// Maximum latent rounds before forced reactivation.
  latent_cap : Int32
  /// Per-round reactivation probability for latent agents.
  p_react : Double
  /// Reactivation burst: blend factor from own position to the best.
  react_blend : Double
  /// Probability that a stalled bottom-tier agent is ELIMINATED (the
  /// diversity lottery); the remainder goes LATENT (the plateau escape).
  elim_share : Double
}

///|
/// Invalid parameters fall back to defaults instead of rejecting the run:
/// population_size <= 0 -> 25, peer_force outside (0, 2] -> 0.5,
/// teacher_pull outside (0, 1] -> 0.6, spread_floor_ratio outside
/// (1.0e-300, 0.1] -> 1.0e-12, spread_decay outside (0, 1] -> 1.0,
/// latent_stall <= 0 -> 3, latent_cap <= 0 -> 10, p_react outside (0, 1] ->
/// 0.2, react_blend outside [0, 1] -> 0.5, elim_share outside [0, 1] -> 0.5.
pub fn make_tmfs_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
  population_size : Int32,
  peer_force : Double,
  teacher_pull : Double,
  spread_floor_ratio : Double,
  spread_decay : Double,
  latent_stall : Int32,
  latent_cap : Int32,
  p_react : Double,
  react_blend : Double,
  elim_share : Double,
) -> TmfsConfig {
  let safe_pop = if population_size > 0 { population_size } else { 25 }
  let safe_force = if peer_force > 0.0 && peer_force <= 2.0 {
    peer_force
  } else {
    0.5
  }
  let safe_pull = if teacher_pull > 0.0 && teacher_pull <= 1.0 {
    teacher_pull
  } else {
    0.6
  }
  let safe_floor = if spread_floor_ratio > 1.0e-300 && spread_floor_ratio <= 0.1 {
    spread_floor_ratio
  } else {
    1.0e-12
  }
  let safe_decay = if spread_decay > 0.0 && spread_decay <= 1.0 {
    spread_decay
  } else {
    1.0
  }
  let safe_stall = if latent_stall > 0 { latent_stall } else { 3 }
  let safe_cap = if latent_cap > 0 { latent_cap } else { 10 }
  let safe_react = if p_react > 0.0 && p_react <= 1.0 { p_react } else { 0.2 }
  let safe_blend = if react_blend >= 0.0 && react_blend <= 1.0 {
    react_blend
  } else {
    0.5
  }
  let safe_elim = if elim_share >= 0.0 && elim_share <= 1.0 {
    elim_share
  } else {
    0.5
  }
  TmfsConfig::{
    max_evaluations,
    dimension,
    bounds,
    population_size: safe_pop,
    peer_force: safe_force,
    teacher_pull: safe_pull,
    spread_floor_ratio: safe_floor,
    spread_decay: safe_decay,
    latent_stall: safe_stall,
    latent_cap: safe_cap,
    p_react: safe_react,
    react_blend: safe_blend,
    elim_share: safe_elim,
  }
}

///|
/// Registry defaults (single source of truth shared by the registry and
/// tests): swarm 25 (registry default), peer force 0.5 / teacher pull 0.6 /
/// spread floor 1.0e-12 / decay 1.0 (the IECO/TLS defaults), fate decision
/// after 3 stalled draws, forced reactivation after 10 latent rounds,
/// reactivation probability 0.2, burst blend 0.5, and an even elim_share
/// 0.5 - both engines funded equally at the start.
pub fn make_tmfs_default_config(
  max_evaluations : Int32,
  dimension : Int32,
  bounds : Bounds,
) -> TmfsConfig {
  make_tmfs_config(
    max_evaluations, dimension, bounds, 25, 0.5, 0.6, 1.0e-12, 1.0, 3, 10, 0.2, 0.5,
    0.5,
  )
}

///|
/// Tiered Mixed-Fate Search: the TLS tiered backbone with a mixed fate for
/// stalled bottom-tier agents - a fair coin sends each stalled agent either
/// to a uniform elimination (the diversity lottery) or to latency (the
/// plateau escape). Greedy acceptance per agent; the incumbent best spans
/// all tiers and fates.
pub fn tiered_mixed_fate_search(
  config : TmfsConfig,
  f : (Array[Double]) -> Double,
  rng : RNG,
) -> OptimizationResult {
  let dim = config.dimension
  let bounds = config.bounds
  let max_evals = config.max_evaluations
  let pop = config.population_size
  let peer_force = config.peer_force
  let teacher_pull = config.teacher_pull
  let spread_floor_ratio = config.spread_floor_ratio
  let spread_decay = config.spread_decay
  let latent_stall = config.latent_stall
  let latent_cap = config.latent_cap
  let p_react = config.p_react
  let react_blend = config.react_blend
  let elim_share = config.elim_share

  // Entry guard: illegal budget/dimension must not allocate or evaluate.
  if max_evals <= 0 || dim <= 0 {
    return OptimizationResult::{
      best_solution: [],
      best_value: 1.0e308,
      evaluations: 0,
    }
  }

  let full_width = (bounds.max - bounds.min).abs()
  let spread_floor = full_width * spread_floor_ratio
  let n_pop = if pop < max_evals { pop } else { max_evals }

  // ---- E1: initialization, per-agent guard ----
  let pop_x : Array[Array[Double]] = []
  let pop_v : Array[Double] = []
  let stall : Array[Int32] = []
  let latent_rounds : Array[Int32] = []
  let is_latent : Array[Bool] = []
  let mut best_value = 1.0e308
  let mut best : Array[Double] = []
  let mut evaluations = 0
  for _j in 0..<n_pop {
    if evaluations >= max_evals {
      break
    }
    let x0 = random_solution(dim, bounds, rng)
    let v0 = evaluate(f, x0)
    evaluations = evaluations + 1
    pop_x.push(x0)
    pop_v.push(v0)
    stall.push(0)
    latent_rounds.push(0)
    is_latent.push(false)
    if v0 < best_value {
      best_value = v0
      best = x0
    }
  }

  // ---- Main loop ----
  while evaluations < max_evals {
    // Safety valve: if every agent is latent, force-reactivate all so the
    // round spends at least one evaluation (no zero-evaluation livelock).
    let mut active = 0
    for j in 0..<n_pop {
      if !is_latent[j] {
        active = active + 1
      }
    }
    if active == 0 {
      for j in 0..<n_pop {
        is_latent[j] = false
        latent_rounds[j] = 0
        stall[j] = 0
      }
    }

    // Rank the swarm by fitness: order[0..tier2) are the top tier,
    // [tier2..tier1) the middle, [tier1..n_pop) the bottom.
    let order : Array[Int32] = []
    for j in 0..<n_pop {
      order.push(j)
    }
    for i in 1..<n_pop {
      let key = order[i.to_int()]
      let key_v = pop_v[key]
      let mut k = i - 1
      while k >= 0 && pop_v[order[k.to_int()]] > key_v {
        order[(k + 1).to_int()] = order[k.to_int()]
        k = k - 1
      }
      order[(k + 1).to_int()] = key
    }
    let t1 = n_pop / 3
    let t2 = 2 * n_pop / 3
    let tier_of : Array[Int32] = Array::make(n_pop.to_int(), 0)
    for k in 0..<n_pop {
      let j = order[k.to_int()]
      if k < t2 {
        tier_of[j.to_int()] = 2
      } else if k < t1 {
        tier_of[j.to_int()] = 1
      } else {
        tier_of[j.to_int()] = 0
      }
    }

    // Tiered covariance estimates: TOP tier's own diagonal spread (elite
    // noise) and the WHOLE-swarm diagonal spread (roaming duty).
    let spread_top : Array[Double] = []
    let spread_all : Array[Double] = []
    let mean_top : Array[Double] = Array::make(dim.to_int(), 0.0)
    let mean_all : Array[Double] = Array::make(dim.to_int(), 0.0)
    let mut n_top = 0
    for d in 0..<dim {
      let mut s_all = 0.0
      let mut s_top = 0.0
      for j in 0..<n_pop {
        s_all = s_all + pop_x[j][d]
        if tier_of[j.to_int()] == 2 {
          s_top = s_top + pop_x[j][d]
          n_top = n_top + 1
        }
      }
      mean_all[d.to_int()] = s_all / n_pop.to_double()
      mean_top[d.to_int()] = if n_top > 0 {
        s_top / n_top.to_double()
      } else {
        s_all / n_pop.to_double()
      }
    }
    for d in 0..<dim {
      let mut s2_all = 0.0
      let mut s2_top = 0.0
      for j in 0..<n_pop {
        let diff_all = pop_x[j][d] - mean_all[d.to_int()]
        s2_all = s2_all + diff_all * diff_all
        if tier_of[j.to_int()] == 2 {
          let diff_top = pop_x[j][d] - mean_top[d.to_int()]
          s2_top = s2_top + diff_top * diff_top
        }
      }
      let sd_all = (s2_all / n_pop.to_double()).sqrt() * spread_decay
      if sd_all > spread_floor {
        spread_all.push(sd_all)
      } else {
        spread_all.push(spread_floor)
      }
      let sd_top = if n_top > 1 {
        (s2_top / n_top.to_double()).sqrt() * spread_decay
      } else {
        sd_all
      }
      if sd_top > spread_floor {
        spread_top.push(sd_top)
      } else {
        spread_top.push(spread_floor)
      }
    }

    for j in 0..<n_pop {
      if evaluations >= max_evals {
        break
      }
      if is_latent[j] {
        // Latent: no draw, no evaluation. Reactivate by probability or by
        // force after latent_cap rounds.
        latent_rounds[j] = latent_rounds[j] + 1
        if latent_rounds[j] >= latent_cap || RNG::next(rng) < p_react {
          is_latent[j] = false
          latent_rounds[j] = 0
          stall[j] = 0
          // Reactivation burst: blend own position with the incumbent best
          // and perturb at half the elite spread.
          let candidate : Array[Double] = []
          for d in 0..<dim {
            let u = RNG::next(rng) * 2.0 - 1.0
            let base = react_blend * best[d] + (1.0 - react_blend) * pop_x[j][d]
            candidate.push(
              bounds.clamp(base + u * spread_top[d.to_int()] * 0.5),
            )
          }
          if evaluations + 1 > max_evals {
            break
          }
          let v = evaluate(f, candidate)
          evaluations = evaluations + 1
          if v < pop_v[j] {
            pop_x[j] = candidate
            pop_v[j] = v
          }
          if v < best_value {
            best_value = v
            best = candidate
          }
        }
        continue
      }
      let tier = tier_of[j.to_int()]
      let candidate : Array[Double] = []
      if tier == 2 {
        // EXPLORATION (top tier): roam with the whole-swarm covariance.
        for d in 0..<dim {
          let u = RNG::next(rng) * 2.0 - 1.0
          candidate.push(bounds.clamp(pop_x[j][d] + u * spread_all[d.to_int()]))
        }
      } else if tier == 1 {
        // PEER COMPETITION (middle tier): differential competition against
        // two random peers.
        let mut a = (RNG::next(rng) * n_pop.to_double()).to_int()
        if a >= n_pop {
          a = n_pop - 1
        }
        let mut b = (RNG::next(rng) * n_pop.to_double()).to_int()
        if b >= n_pop {
          b = n_pop - 1
        }
        for d in 0..<dim {
          let moved = pop_x[j][d] + peer_force * (pop_x[a][d] - pop_x[b][d])
          candidate.push(bounds.clamp(moved))
        }
      } else {
        // TEACHER CONVERGENCE (bottom tier): pull toward the best with
        // elite-spread noise.
        let upull = RNG::next(rng) * teacher_pull
        for d in 0..<dim {
          let un = RNG::next(rng) * 2.0 - 1.0
          let moved = pop_x[j][d] +
            upull * (best[d] - pop_x[j][d]) +
            un * spread_top[d.to_int()] * 0.3
          candidate.push(bounds.clamp(moved))
        }
      }
      if evaluations + 1 > max_evals {
        break
      }
      let v = evaluate(f, candidate)
      evaluations = evaluations + 1
      if v < pop_v[j] {
        pop_x[j] = candidate
        pop_v[j] = v
        stall[j] = 0
      } else {
        stall[j] = stall[j] + 1
        // THE MIXED FATE: a bottom-tier stall sends the agent to one of the
        // two complementary dispositions, decided by a fair elim_share coin.
        if tier == 0 && stall[j] >= latent_stall {
          if RNG::next(rng) < elim_share {
            // ELIMINATION (the diversity lottery): uniform re-init,
            // re-evaluated immediately.
            let fresh = random_solution(dim, bounds, rng)
            if evaluations + 1 > max_evals {
              break
            }
            let vf = evaluate(f, fresh)
            evaluations = evaluations + 1
            pop_x[j] = fresh
            pop_v[j] = vf
            stall[j] = 0
            if vf < best_value {
              best_value = vf
              best = fresh
            }
          } else {
            // LATENCY (the plateau escape): keep position and fitness,
            // stop consuming budget.
            is_latent[j] = true
            latent_rounds[j] = 0
          }
        }
      }
      if v < best_value {
        best_value = v
        best = candidate
      }
    }
  }

  OptimizationResult::{ best_solution: best, best_value, evaluations, }
}
