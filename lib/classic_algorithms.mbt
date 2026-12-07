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
  for _i in 0..<dim { penalties.push(0.0) }

  let mut step = config.step_size
  while evaluations < config.max_evaluations {
    let iter_ratio = evaluations.to_double() / config.max_evaluations.to_double()
    step = config.step_size * (1.0 - 0.95 * iter_ratio)

    let mut best_neighbor : Array[Double] = []
    let mut best_altered = 1.0e308
    let mut best_original = 1.0e308

    for _n in 0..<config.neighborhood_size {
      if evaluations >= config.max_evaluations { break }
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

    if best_neighbor.length() == 0 { break }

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
        if mv > max_move { max_move = mv; max_dim = d }
      }
      penalties[max_dim] = penalties[max_dim] + abs_val(best_original - current_val) + 1.0e-6
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ---------- Noising Method (Charon & Hudobicz 1998) ----------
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
    let iter_ratio = evaluations.to_double() / config.max_evaluations.to_double()
    let noise = config.initial_noise * @math.pow(config.cooling_rate, iter_ratio * 3.0)
    let step = (bounds.max - bounds.min) * 0.3 * (1.0 - 0.95 * iter_ratio)

    let mut best_neighbor : Array[Double] = []
    let mut best_noisy_val = 1.0e308
    let mut best_true_val = 1.0e308

    for _n in 0..<config.neighborhood_size {
      if evaluations >= config.max_evaluations { break }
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
        if v < bounds.min { v = bounds.min }
        if v > bounds.max { v = bounds.max }
        candidate.push(v)
      }

      if evaluations >= config.max_evaluations { break }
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
    local_decay: local_decay,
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
    for _j in 0..<n_ants { row.push(tau0) }
    pheromone.push(row)
  }

  let mut best_pos : Array[Double] = []
  let mut best_val = 1.0e308
  let mut evaluations = 0
  let mut step = config.step_size

  while evaluations < config.max_evaluations {
    let iter_ratio = evaluations.to_double() / config.max_evaluations.to_double()
    step = config.step_size * (1.0 - 0.95 * iter_ratio)

    if best_pos.length() > 0 && evaluations < config.max_evaluations {
      let elite : Array[Double] = []
      for d in 0..<dim {
        let r = RNG::next(rng)
        let low = bounds.min
        let hi = bounds.max
        let target = best_pos[d] + (r - 0.5) * step * 0.5
        let v = if target < low { low } else if target > hi { hi } else { target }
        elite.push(v)
      }
      let ev = evaluate(f, elite)
      evaluations = evaluations + 1
      if ev < best_val { best_val = ev; best_pos = elite }
    }

    for ant in 0..<n_ants {
      if evaluations >= config.max_evaluations { break }
      let candidate : Array[Double] = []
      for d in 0..<dim {
        let low = bounds.min
        let hi = bounds.max
        let lb = if best_pos.length() > 0 && best_pos[d] - step >= low { best_pos[d] - step } else { low }
        let ub = if best_pos.length() > 0 && best_pos[d] + step <= hi { best_pos[d] + step } else { hi }
        let r = RNG::next(rng)
        let tau = if pheromone[d][ant] > 0.0 { pheromone[d][ant] } else { tau0 }
        let base = lb + r * (ub - lb)
        let final_val = base + (tau - tau0) * 0.5 * span * 0.001
        let v = if final_val < low { low } else if final_val > hi { hi } else { final_val }
        candidate.push(v)
      }
      let ev = evaluate(f, candidate)
      evaluations = evaluations + 1
      if ev < best_val { best_val = ev; best_pos = candidate }

      let fitness = 1.0 / (abs_val(ev) + 1.0e-6)
      for d in 0..<dim {
        let decay = config.local_decay
        let deposit = config.pheromone_strength * fitness / span
        pheromone[d][ant] = (1.0 - decay) * pheromone[d][ant] + decay * (tau0 + deposit)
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
    let iter_ratio = evaluations.to_double() / config.max_evaluations.to_double()
    step = config.initial_step * @math.pow(config.cooling_rate, iter_ratio * 3.0)

    let neighbor : Array[Double] = []
    for d in 0..<dim {
      let low = bounds.min
      let hi = bounds.max
      let dir = if RNG::next(rng) > 0.5 { 1.0 } else { -1.0 }
      let nv = current[d] + dir * step
      let v = if nv < low { low } else if nv > hi { hi } else { nv }
      neighbor.push(v)
    }

    if evaluations >= config.max_evaluations { break }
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
      let v = if nv < bounds.min { bounds.min } else if nv > bounds.max { bounds.max } else { nv }
      mutant.push(v)
    }

    if evaluations >= config.max_evaluations { break }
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

  OptimizationResult::{
    best_solution: x,
    best_value: fx,
    evaluations,
  }
}

// ---------- Orthogonal Learning PSO (OLPSO, Liang 2006) ----------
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
    if evaluations >= config.max_evaluations { break }
    let pos = random_solution(dim, bounds, rng)
    let vel : Array[Double] = []
    for _d in 0..<dim { vel.push((RNG::next(rng) - 0.5) * range * 0.5) }
    let v = evaluate(f, pos)
    evaluations = evaluations + 1
    particles.push(pos)
    velocities.push(vel)
    pbest.push(pos)
    pbest_val.push(v)
    if v < gbest_val { gbest_val = v; gbest = pos }
  }

  while evaluations < config.max_evaluations {
    let iter_ratio = evaluations.to_double() / config.max_evaluations.to_double()
    let w_now = w * (1.0 - 0.5 * iter_ratio)

    let plen = particles.length()
    for i in 0..<plen {
      if evaluations >= config.max_evaluations { break }
      let rj = ((RNG::next(rng) * plen.to_double() + 1.0).to_int()) % plen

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
        let vd = w_now * vel[d] + c1 * r1 * (trial_pbest[d] - pos[d]) + c2 * r2 * (gbest[d] - pos[d])
        let nd_base = pos[d] + vd
        let nd = if nd_base < bounds.min { bounds.min } else if nd_base > bounds.max { bounds.max } else { nd_base }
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
        if nv < gbest_val { gbest_val = nv; gbest = new_pos }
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
    let iter_ratio = evaluations.to_double() / config.max_evaluations.to_double()
    step = (bounds.max - bounds.min) * 0.5 * (1.0 - 0.95 * iter_ratio)

    let sensitivity : Array[Double] = []
    for _d in 0..<dim { sensitivity.push(0.0) }

    let max_probes = min_int(config.neighborhood_size, config.max_evaluations - evaluations - dim)
    let mut kk = 0
    while kk < max_probes {
      let probe : Array[Double] = []
      for d in 0..<dim {
        let nv = x[d] + (RNG::next(rng) - 0.5) * step
        let v = if nv < bounds.min { bounds.min } else if nv > bounds.max { bounds.max } else { nv }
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
        if pv < best_val { best_val = pv; best_pos = probe }
      }
      kk = kk + 1
    }

    let mut worst_dim = 0
    let mut worst_sens = -1.0e308
    for d in 0..<dim {
      if sensitivity[d] > worst_sens { worst_sens = sensitivity[d]; worst_dim = d }
    }

    if evaluations < config.max_evaluations {
      let probe2 : Array[Double] = []
      for d in 0..<dim { probe2.push(x[d]) }
      let low = bounds.min
      let hi = bounds.max
      probe2[worst_dim] = low + RNG::next(rng) * (hi - low)
      let pv = evaluate(f, probe2)
      evaluations = evaluations + 1
      if pv < fx { fx = pv; x = probe2; if pv < best_val { best_val = pv; best_pos = probe2 } }
    }
  }

  OptimizationResult::{
    best_solution: best_pos,
    best_value: best_val,
    evaluations,
  }
}

// ---------- Directional Search (DS) ----------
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

  while evaluations < config.max_evaluations && step > config.initial_step * 1.0e-6 {
    let mut found = false
    let trial : Array[Double] = []
    for d in 0..<dim { trial.push(base[d]) }
    let mut f_trial = fbase

    for d in 0..<dim {
      if evaluations + 1 >= config.max_evaluations { break }
      let vu = base[d] + step
      let vl = base[d] - step
      let tu = if vu < bounds.min { bounds.min } else if vu > bounds.max { bounds.max } else { vu }
      let tl = if vl < bounds.min { bounds.min } else if vl > bounds.max { bounds.max } else { vl }

      trial[d] = tu
      let fu = evaluate(f, trial)
      evaluations = evaluations + 1
      if evaluations + 1 >= config.max_evaluations {
        if fu < best_val { best_val = fu; best_pos = trial }
        trial[d] = base[d]
        break
      }
      trial[d] = tl
      let fl = evaluate(f, trial)
      evaluations = evaluations + 1

      if fu < fl && fu < f_trial { trial[d] = tu; f_trial = fu; found = true }
      else if fl < f_trial { trial[d] = tl; f_trial = fl; found = true }
      else { trial[d] = base[d] }

      if fu < best_val { best_val = fu; best_pos = trial; found = true }
      if fl < best_val { best_val = fl; best_pos = trial; found = true }
    }

    if found {
      base = trial
      fbase = f_trial
      if fbase < best_val { best_val = fbase; best_pos = base }
      if evaluations < config.max_evaluations {
        let m : Array[Double] = []
        for d in 0..<dim { m.push(trial[d] + (trial[d] - base[d])) }
        let mv = evaluate(f, m)
        evaluations = evaluations + 1
        if mv < f_trial {
          base = m
          fbase = mv
          if mv < best_val { best_val = mv; best_pos = m }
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
