# SIMP shared equation reference

Use the update with SIMP-ResearchTool at base `d6db8f1`. Extract the bundle into the repository root. Run `python -m unittest tests.test_shared_outputs` from that directory.

## Quick start

```python
from model import shared_eqn as eq

b = eq.get_model(dict(N_wc=85., H=4., n_layers=1, tau_D=2., k_D=.003))
for r in eq.get_equilibria(b):
    print(r.community, r.vectors.areal, r.stability.classification)
    eigenvalues = eq.get_eigenvalues(b, r.vectors.state)
    light = eq.get_light_budget(b, r.vectors.state)
    detrital_optical_depth = light["detritus"]

spectra = eq.get_eigenvalues(b)  # one spectrum per discovered equilibrium
```

## Units and equation choices

The areal vector is `[M,S,P_area,D_area,N_area]` in mmol N/m². The layer vector contains M and S in areal units, followed by all P, D and DIN concentrations in surface-to-bed order in mmol N/m³. The native ODE state omits bottom DIN and omits D when inactive. The conserved sum is M + P_area + D_area + N_area.

| Parameters or resident community | Reduction |
|---|---|
| Mixed, instantaneous | With P resident, its light-limited capacity and loss give required DIN. Inventory gives M. S follows from the required irradiance. At most one scalar search remains. |
| Mixed, delayed, non-shading | D = τ_D Q at equilibrium. MP gives explicit M(P). General MSP uses an inner M mass balance with up to three monotone intervals. At k_M = 0, M production on the P balance is known and M is explicit. |
| Mixed, delayed, shading | A single finite volume has zero diffusion and reproduces the mixed dynamics. Pure M or P has a scalar monotone bracket. Coupled coexistence retains M and P, eliminating DIN, D and S. |
| Layers | At equilibrium Wᵢ = Nᵢ+Pᵢ+Dᵢ = (N_wc−M)/H, because W follows diffusion plus bottom exchange proportional to dM/dt. Recover D from (I/τ_D−A)D=Q. In coexistence only the resident M and the P profile remain numerical unknowns. |
| No S-mediated M grazing | Solve M or MP once. If positive eelgrass biomass is feasible, reconstruct the corresponding MS or MSP state directly. |

Each layer contributes optical depth h(kw + k_P Pᵢ + k_D Dᵢ). At equilibrium write S₀ for the eelgrass light inversion before detritus shading. The corrected inversion is S + c g(S) = u, with c = k_D τ_D M/k_S and u = S₀ − (k_D τ_D/k_S)[hΣ(Pᵢℓ_Pᵢ)+M m_M]. Its left derivative is at least one. Linear grazing has an explicit inverse, and nonlinear grazing has a unique positive root if u > 0. Setting k_D = 0 preserves delayed recycling without attenuation. Setting τ_D = 0 removes the D pool.

## Invasion, continuation and orbits

At a boundary, absent benthic producers contribute their scalar invasion rates. Absent layered P contributes every eigenvalue of A + diag(G_Pᵢ − ℓ_P(0)). Its largest eigenvalue determines invasion. An M-free column also has explicit diffusion modes −4a sin²(jπ/2L), j=1,…,L−1, where a = 86400 K_z/h². get_eigenvalues returns all fixed-inventory dynamical modes, including multiplicity. get_persistence describes local attraction on a face and susceptibility to invasion.

For continuation use get_branch_coordinates and get_branch_residual at each parameter value. The latter returns the reduced residual and reconstructed ODE state. In two parameters get_event_residual adds a resident spectral or invasion condition. A zero is a candidate. Verify a simple zero or conjugate pair and the crossing conditions. Use explicit_macro=False when an axis passes between algebraic charts. At τ_D = 0, the dynamical dimension changes.

For a mixed instantaneous box, the boundary faces are scalar, triangular or competitive planar and cannot sustain a cycle. With delayed recycling the single-producer–D plane has negative Dulac divergence for multiplier 1/B, but this argument does not eliminate general mixed MS or MP. Multiple layers also require separate checks. For an orbit, integrate the variational equation over a period, retain every Floquet multiplier, and remove one phase multiplier for the stability test. Discovery is finite and can miss coexisting cycles or disconnected equilibrium branches. Standard root searches assume positive basal losses and positive seagrass self-shading.

## Function reference

### `get_model(parameters=None)`

Prepare a mixed or layered model from Parameters or a flat parameter mapping.  Pass n_layers and K_z (m²/s) in the mapping. A previously prepared backend is returned directly, allowing repeated calls to reuse its diffusion operators.

### `get_state_vectors(parameters, state)`

Return all three representations; physical profiles include bottom DIN and zero inactive D.

### `get_equilibria(parameters=None, **options)`

Discover isolated feasible roots. Return one EquilibriumOutput per root, including unstable roots.  Repeated community names denote distinct roots. grid_points and refinement_levels control discovery. The layered search also takes search_mode ('fast', 'thorough', 'legacy').

### `get_eigenvalues(parameters=None, state=None, *, resident_only=False, matrix=None, **search_options)`

Return the full fixed-inventory spectrum (per day) at one native state.  Without a state, return a tuple of spectra in get_equilibria order. With resident_only=True, omit absent producer directions and retain dynamic pools. A supplied matrix reuses a full ODE Jacobian already available to the caller. Eigenvalue order carries no meaning. An arbitrary state's spectrum is instantaneous.

### `get_invasion_rates(parameters, state)`

Return missing-species growth rates (per day), keyed by M, S, P; use at a resident equilibrium.  For layered P the rate is the largest eigenvalue of its rare-population diffusion and growth operator. For a time-varying resident use transverse Floquet multipliers.

### `get_persistence(parameters, state=None, *, eigenvalue_tol=1e-08, ode_tol=1e-08)`

Return local resident stability, missing-species rates and full equilibrium stability.  Omit state for one record per discovered equilibrium; otherwise supply a feasible stationary state. A positive invader grows from rarity. Local stability on a face and resistance to invasion answer different questions.

### `get_branch_coordinates(parameters, community, state, *, explicit_macro=True)`

Extract native-unit continuation coordinates for a named face from an ODE state.  Order is resident M followed by P layer(s), omitting M when its mixed-box P-balance inversion is explicit. S, organic N and all DIN are reconstructed.

### `get_branch_residual(parameters, community, coordinates, *, explicit_macro=True)`

Return (square resident residual in per-day units, reconstructed independent state).  Set explicit_macro=False to keep M as a coordinate while crossing a change of algebraic chart (for example k_D=0). For fixed community use F(x,parameter)=0 for a curve in one parameter, or add an event condition in two parameters. Use the same coordinate chart across a continuation step. Invalid light inversions or zero resident P are rejected.

### `get_event_residual(parameters, community, coordinates, event, *, target=0j, explicit_macro=True)`

Append one neutral condition to the equilibrium equations for two-parameter continuation.  event is 'invasion:M' (or S/P), 'fold', or 'hopf'. For spectral events target selects the nearest resident real mode or upper-half-plane mode. Update it along a curve. A zero is a candidate; simplicity and crossing still require verification.

### `get_orbit_exclusion(parameters, community='MSP', *, margin=1e-10)`

Return a sufficient reason excluding a nonconstant cycle on this exact face, or None.  Planar exclusions apply to the mixed box. Bounds use the full accessible inventory; layered P uses an upper comparison diffusion-growth operator. None signifies an open question, irrespective of how many equilibria were found.

### `get_floquet_multipliers(parameters, state, period)`

Return all fixed-inventory multipliers of a supplied nonstationary periodic solution.  Reintegrate and check physical states, relative closure, nonzero amplitude and a unit phase multiplier. Unstable cycles are accepted. Raises ValueError for unresolved candidates. period is in days; state uses independent ODE coordinates.

### `get_orbits(parameters=None, *, broad=False, wall_seconds=None, equilibria=None)`

Search for attracting cycles and return the existing SearchResult with diagnostics.  Reuse get_equilibria records when available. Results include native-state samples, periods in days, closure errors and full Floquet multipliers. Discovery is finite and can miss cycles coexisting with stable equilibria.

### `get_rhs(parameters, state, t=0.0)`

Return all native time derivatives, including mixing and dynamic organic N.  For repeated integration prepare b=get_model(parameters) and pass b.rhs directly to solve_ivp so the light and diffusion setup is reused.

### `get_jacobian(parameters, state)`

Return the full analytical ODE Jacobian in independent fixed-inventory coordinates.

### `get_light_budget(parameters, state)`

Return optical depths by source and irradiance at M, S and each P midpoint.  Arrays follow the receiver labels. The detritus contribution is independently available even when it is zero. total is dimensionless optical depth and irradiance has the same units as I_0.

### `get_light_budget.column(local)`

Integrate layer optical depths to the bed and each layer midpoint.

### `_state(y)`

Validate a finite mixed three-producer vector and return a NumPy view.

### `water_column_attenuation(P, p)`

Return mixed background plus phytoplankton optical depth over the full column.

### `attenuation_components(M, S, P, p)`

Component optical depths for diagnostics, in M,S,P order.

### `resource_expressions(M, S, P, p, exp, D=0.0)`

Single algebraic resource definition for NumPy and pyoomph expressions.

### `detritus_resource_expressions(M, S, P, D, p, exp)`

Return light with separate detrital optical depth and DIN after organic storage.

### `grazing_P(P, p)`

Per-capita P grazing, with constant and density-dependent components.  No branching on alpha_G: compatible with symbolic continuation parameters. Multiplication by P gives the grazing flux; losses recycle directly at tau_D=0, otherwise through D.

### `grazing_P_derivative(p)`

Return the constant slope of per-capita P grazing against P concentration.

### `nutrient_inventory(M, P, p)`

Return volumetric N+D after subtracting areal macroalgae and volumetric phytoplankton.

### `phyto_loss(P, p)`

Return total per-capita P mortality and grazing at the supplied P concentration.

### `macroalgal_interference(M, p)`

Return per-capita seagrass mortality caused by areal macroalgal biomass.

### `seagrass_loss(M, p)`

Return combined background and macroalgae-induced seagrass losses per day.

### `light_factor(I, K)`

Return the dimensionless light saturation I/(K+I).

### `nutrient_factor(N, K)`

Return the dimensionless DIN saturation N/(K+N).

### `light_limited_rate(mu, I, KI)`

Return maximum production scaled by the local light response, per day.

### `production_rate(mu, I, KI, N, KN)`

Return nutrient- and light-limited gross production per unit producer biomass per day.

### `production_expressions(I, N, p)`

Return gross per-capita production for M, S and P at their respective irradiances.

### `background_losses(p)`

Return the three background per-capita mortality rates in M, S, P order.

### `interaction_losses(M, S, P, p)`

Return S-dependent M grazing, M-induced S mortality and P grazing per day.

### `growth_expressions(M, S, P, p, exp)`

Authoritative per-capita equations for NumPy, Numba and PyOOMPH.

### `growth_upper_bounds(p, exp)`

Return mixed-box per-capita growth in the empty column as upper bounds for physical states.

### `_detritus_state(y)`

Validate a mixed state with an active organic pool and return four finite coordinates.

### `resources(y, p: Parameters)`

Return ((I_M, I_S, I_P), N), without clipping the equations.

### `grazing(S, p: Parameters)`

Return per-capita M grazing as a function of S, gamma and beta.

### `grazing_derivative(S, p: Parameters)`

Return the derivative of per-capita M grazing with respect to S.

### `per_capita(y, p: Parameters)`

Return mixed net growth rates of M, S and P, including active D in resources.

### `detritus_growth(M, S, P, D, p, exp)`

Return the three mixed per-capita rates using D-dependent DIN and light.

### `detritus_source(M, S, P, p)`

Return the volumetric recycling flux from M and P losses into the organic pool.

### `rhs(t, y, p: Parameters)`

ODE callback compatible with solve_ivp(..., args=(p,)).

### `growth_derivative(M, S, P, p, exp, D=0.0)`

Analytical D F in M,S,P at fixed organic N; D defaults to zero.

### `jacobian(y, p: Parameters)`

Full biomass Jacobian, including absent-species invasion rates.

### `classify_stability(y, p: Parameters, *, eigenvalue_tol=1e-08, matrix=None)`

Classify the full dynamical spectrum by its largest real part.

### `_stability(eig, eigenvalue_tol)`

Classify a supplied nonempty spectrum using a symmetric real-part tolerance.

### `seagrass_required_light(loss, p)`

Invert the S light response for the irradiance required to balance a given loss.

### `seagrass_from_light(M, P, required, p, log)`

Return signed S biomass from required canopy light before detrital shading.

### `seagrass_biomass(M, P, p: Parameters)`

A.33; NaN denotes undefined elimination, not zero biomass.

### `seagrass_biomass_grid(M, P, p)`

Evaluate the unshaded S inversion across trial points; zero extends infeasible values.

### `phyto_capacity(P, p, exp)`

Return mixed gross P production at its current light and saturating DIN, with D shading omitted.

### `phyto_required_nitrogen(loss, capacity, p)`

Invert the P Monod factor when gross capacity exceeds its per-capita loss.

### `macroalgae_from_nitrogen(P, N, p)`

Return remaining areal M from the mixed inventory at supplied P and N (or N+D).

### `macroalgae_from_phyto(P, p: Parameters)`

A.32, eliminating dissolved N from F_P=0.

### `macroalgae_from_phyto_grid(P, p)`

Vectorize the instantaneous-recycling M(P) inversion across the admissible P interval.

### `scalar_roots(function: Callable[[float], float], lower, upper, *, grid_points=257, refinement_levels=2, residual_tol=1e-10, x_tol=1e-11, dedup_tol=1e-07, grid_evaluator=None)`

Find sign-changing roots and resolve extrema before bracketing.  Unlike minimizing |F| around every crossing, optimizing signed extrema does not produce a second approximate copy of an already bracketed root. A finite grid still cannot guarantee detection of arbitrary root pairs.

### `scalar_roots.add(x)`

Validate and deduplicate a scalar candidate before adding it to the root list.

### `solve_equilibria(p: Parameters | None=None, *, grid_points=257, refinement_levels=2, growth_tol=1e-08, ode_tol=1e-08, biomass_tol=1e-08, eigenvalue_tol=1e-08, search_mode=None)`

Find and validate all eight classes using the five A.34 residuals.  Zero mortality/self-shading degeneracies can generate continua instead of isolated roots; these are rejected explicitly by this reduced solver.

### `solve_equilibria.accept(label, y)`

Validate feasibility, resident balance and the original ODE, then store a distinct equilibrium.

### `solve_equilibria.mono(i, upper)`

Bracket a positive mixed monoculture on its nitrogen-inventory interval.

### `solve_equilibria.mono.f(x)`

Evaluate the focal monoculture per-capita rate at a trial biomass.

### `solve_equilibria.search_S(M, P)`

Extend eliminated seagrass continuously by zero outside its feasible positive branch.

### `solve_equilibria.search(label, lo, hi, reconstruct)`

Find and validate roots on one mixed coexistence face.

### `solve_equilibria.search.residual(x)`

Return the remaining scalar macroalgal balance at a trial branch coordinate.

### `solve_equilibria.search.grid_residual(xs)`

Evaluate the scalar discovery residual over an entire NumPy grid.

### `solve_equilibria.reconstruct(P)`

Recover nonnegative M from P balance, handling the P-only endpoint explicitly.

### `_community(b, y)`

Identify exact resident groups; a partly populated P profile is resident.

### `_spectrum(matrix)`

Return every eigenvalue of a square block, including multiplicity.

### `_eliminate_macro(b, face)`

Test whether P balance and inventory give a single explicit mixed M(P).

### `shaded_seagrass(unshaded, M, mean_P_loss, p)`

Solve S + c G_M(S) = u for nonnegative S, scalar or broadcast arrays.  Inputs are the S light inversion before detrital shading, areal M, and depth-mean volumetric phytoplankton loss flux. Zero extends an infeasible positive-S branch for numerical discovery. With linear grazing inversion is explicit.

### `Parameters`

Fields: mu_M, mu_S, mu_P, K_I_M, K_I_S, K_I_P, K_N_M, K_N_P, k_P, k_M, k_S, m_M, m_S, m_P, g_P, g_M, K_G_S, gamma, beta, m_SM, N_wc, H, I_0, kw, alpha_G, P_ref, tau_D, k_D.

### `Parameters.__post_init__(self)`

Validate finite parameter values, positive denominators and supported grazing switches.

### `Parameters.from_mapping(cls, values: Mapping, *, allow_extra=False)`

Read a script's effective parameters; extras require explicit opt-in.

### `Stability`

Fields: classification, eigenvalues, spectral_abscissa, near_zero.

### `Equilibrium`

Fields: community, biomass, nitrogen, stability, residual_norm, per_capita_residual, feasible.

### `StateVectors`

Areal (M,S,P,D,N), physical (M,S,P layers,D layers,N layers), and ODE coordinates.

### `EquilibriumOutput`

An accepted equilibrium and its inventories, profile, native state and stability.

### `EquilibriumOutput.biomass(self)`

Independent state for compatibility with the existing orbit search.
