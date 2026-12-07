# SIMP — Mixed-box reduced pseudo-arclength continuation

**Version:** reduced-palc-v1  
**Scope:** autonomous mixed-box equilibria and 1D bifurcation candidates; existing optional recyclable organic nitrogen retained.  
**Target source:** `matteo-mvh/SIMP-ResearchTool`, synced `model/shared_eqn.py` blob `948396d45bb54794b0c6348e4b185a207b553b8c`.

## 1. Installation and rollback

Close SIMP Control Center and stop any running worker before installing. Open PowerShell in the local SIMP project, with its normal virtual environment available:

```powershell
cd 'C:\path\to\SIMP_Control_Center'
.\.venv\Scripts\python.exe "$HOME\Downloads\install_simp_reduced_continuation.py" --check
.\.venv\Scripts\python.exe "$HOME\Downloads\install_simp_reduced_continuation.py"
```

The first command validates source hashes and patch anchors and displays the planned changes without writing. The second saves a complete source snapshot of `model`, `scripts`, `app`, `tests`, `docs` and main launch files in a timestamped sibling directory, `SIMP_Control_Center_archive`. The original layer implementation, surface-shooting/certification code and native SIMP continuation are all in that snapshot. The archive is outside the live repository so it will not be added by normal Git sync.

The installer makes atomic per-file writes, runs a mixed-equilibrium regression and the smoke tests on the actual local checkout, and restores original files automatically if installation or verification fails. It does not modify results, seed databases, or the virtual environment. Stop workers first: atomic individual files do not make a running worker's imported Python modules consistent across an update.

If source hashes differ, the installer refuses to patch by default. After inspecting the difference, `--allow-source-drift` permits a patch attempt only if exact anchors and required definitions still match. Do not use it to bypass a substantially different implementation.

To restore the previous source, use the exact backup directory printed by the installer:

```powershell
.\.venv\Scripts\python.exe "$HOME\Downloads\install_simp_reduced_continuation.py" --rollback 'PATH_PRINTED_BY_INSTALLER'
```

Rollback verifies backup hashes and refuses to overwrite subsequent edits unless `--force-rollback` is explicitly supplied. Back up later changes before forcing restoration. Rerun the installed engine's smoke tests with `--test`.

## 2. What changes

| Component | New behavior |
|---|---|
| `model/shared_eqn.py` | Contains mixed reduced residual, analytical derivative, pseudo-arclength corrector, equilibrium branch discovery and local event locator. |
| `model/backend.py` | Only mixed backend accepted. Legacy one-box metadata remains compatible. |
| 1D continuation job | Routes directly through `shared_eqn.continue_1d`; no PyOOMPH native initialization for equilibrium tracing or local event correction. Existing CSVs, plots, preflight classification and periodic-attractor search remain connected. |
| Old native continuation | Old source preserved in archive. The 2D worker and region refinement now use the reduced pseudo-arclength event tracer in `model/reduced_continuation_2d.py`. Old 1D public entry points forward to the new engine. |
| Layered model | Actual profile equations, diffusion reductions, surface shooting, layer-based certification and profile integration replaced by archived-feature stubs; user-facing layer selectors hidden in the inspected forms. Legacy `n_layers=1` and `K_z` metadata are kept so existing mixed jobs remain readable. Multiple layers and `K_z` sweeps are unsupported. |
| Organic nitrogen | Original optically inactive DON solver retained. Optically active organic nitrogen uses a mixed-only reduced equilibrium discovery routine instead of the former one-layer finite-volume dependency. |
| Accuracy modes | Fast and Thorough remain finite mixed searches. Certified (the former layer-based certificate) is rejected rather than silently downgraded. |

Old layered seeds are not converted into mixed model runs automatically. Make a mixed seed deliberately or use the archived software to reproduce a layered run. Existing outputs are untouched. Old one-box seeds retain all biological parameter values and use the new 1D engine when rerun.

## 3. Equilibrium reduction

Write the mixed system in independent native coordinates as `y=(M,S,P)` for instantaneous recycling and `y=(M,S,P,D)` otherwise. Nitrogen conservation remains exactly:

$$N=(N_{wc}-M)/H-P-D.$$

For a specified resident community, every present producer has zero per-capita net growth. Every absent producer is fixed at zero. The recyclable organic pool obeys

$$D^*=\tau_D\left[\frac{M}{H}(m_M+G_M(S))+P(m_P+G_P(P))\right].$$

For positive eelgrass, its light balance is inverted using the existing `seagrass_biomass` function. With shading organic nitrogen, the existing `shaded_seagrass` monotone reconstruction is used. It solves the scalar equation in S arising from substitution of the organic nitrogen balance, without making S an independent Newton unknown.

At positive P, the nutrient Monod balance can be inverted to determine its required DIN when the light capacity exceeds losses. When the inventory and the P balance provide a unique explicit expression for M, `get_branch_residual(..., explicit_macro=True)` eliminates M as well. If the condition is not satisfied throughout the parameter interval, the engine keeps M and P as two free coordinates instead of incorrectly forcing a scalar chart. A regular explicit-M chart is also tried when a scalar chart fails.

| Resident community | Free coordinates in baseline mixed box | Residuals |
|---|---|---|
| 0, S | None | None (exact reconstruction) |
| M, MS | M | M growth |
| P, SP | P | P growth |
| MP, MSP | P if explicit M inversion applies; otherwise M, P | M, or M and P growth |

The same shared biological functions determine growth, light, grazing, nitrogen recycling and validation. No alternative ecological model is introduced.

## 4. Pseudo-arclength mathematics

Let `x` denote the remaining resident biomass coordinates and `u=(q-q_min)/(q_max-q_min)` the normalized continuation parameter. With coordinate scales `s`, use `z=(x/s,u)`. The equilibrium equation is

$$F(z)=0.$$

For a regular branch, `D_z F` has one-dimensional null space. A unit tangent `t` is computed by a small singular value decomposition and its sign is aligned with the previous tangent. Predict a point

$$z_p=z_k+\Delta s\,t_k.$$

Correct it by Newton iteration on

$$\begin{bmatrix}F(z)\\t_k^T(z-z_p)\end{bmatrix}=0.$$

The extra equation constrains the correction to the hyperplane perpendicular to the previous tangent. This allows `u` to reverse direction through a saddle-node, unlike natural parameter stepping. The corrector uses a line search, step reduction on failure/high curvature, step growth on easy corrections, and explicit correction at the requested range endpoints. Trace each discovered branch in both directions. The engine does not time-integrate trajectories to find equilibrium branches.

### Analytical reduced derivative

The full dynamic Jacobian is already available in `shared_eqn.jacobian`. For a present producer i, the per-capita residual derivative is obtained from the dynamic Jacobian by subtracting its growth rate from the diagonal and dividing its row by the producer biomass. The D flux row remains in dynamic units.

Partition these residual equations into remaining balances `R_r` and eliminated constraints `R_e`, and the coordinates into free x and eliminated w. For regular elimination, the implicit function theorem gives

$$\frac{dF}{dx}=R_{r,x}-R_{r,w}(R_{e,w})^{-1}R_{e,x}.$$

Use a small linear solve rather than an explicit matrix inverse. The derivatives in free biomass coordinates are analytical. For total nitrogen, the parameter derivative is also analytical: at fixed biomasses, `dN/dN_wc=1/H`. The other parameter derivatives use local centered differences (one-sided at invalid chart edges). If the analytical elimination is singular or its off-equilibrium constraint differs from the original D flux, fall back to numerical differences of the reduced residual rather than differentiating the wrong equation.

## 5. Stability and bifurcations

The eigenvalues of the reduced equilibrium residual do **not** generally describe ecological dynamics. Each accepted equilibrium is reconstructed and validated against the original ODE; stability uses the full fixed-inventory dynamic Jacobian. Invasion directions of absent species are included in full stability and omitted only when testing resident bifurcations.

The engine checks continuous event functions on adjacent branch points and corrects sign-changing candidates on actual local arclength sections:

- **Invasion:** the per-capita growth rate of an absent producer is zero. This is a transcritical candidate, not an automatic proof of a generic transcritical bifurcation.
- **Fold:** the normalized resident equilibrium derivative determinant is zero. Dividing producer rows by biomass avoids falsely identifying species extinction as an interior fold. A simple zero resident eigenvalue must validate the candidate.
- **Hopf:** use the resident characteristic-polynomial Hurwitz condition, followed by verification of a nonzero-frequency neutral conjugate pair. In three dimensions the condition is `a1*a2-a3=0`; in four dimensions it is `a1*a2*a3-a3**2-a1**2*a4=0`. The existing preflight classifier (three-state model) still determines genericity and Hopf criticality where supported. The four-state case is exported as a neutral candidate, not a proof of supercritical/subcritical Hopf.

Events are deduplicated using both parameter and reconstructed biomass coordinates. Tangencies, multiple zero modes, near-degenerate bifurcations and pairs of crossings inside one step can be missed. Do not equate no detected event with proof of absence.

## 6. Programmatic interface

```python
from model.shared_eqn import Parameters, continue_1d, locate_events_1d
from model.continuation_config import Axis

p = Parameters(H=4., N_wc=100., tau_D=0.)
axis = Axis('N_wc', 1., 600., 100)
data = continue_1d(p, axis, discovery_points=17, max_steps=1200)
for path in data['paths']:
    events, notes = locate_events_1d(p, [axis], [[r] for r in path], 0)
    print(path[0]['community'], len(path), len(events), notes)
```

`paths` contains ordered branch polylines, including unstable branches. Do not sort a branch by parameter: that would break folds. `scan` contains independent discovery equilibria, not interpolated branch points. `diagnostics` reports boundary terminations, singular charts, retries, step limits and uncovered discovery roots. `discovery_seconds` and `tracing_seconds` are separately recorded. Event correction is done by the worker after tracing. The existing output format and `branches_H*.csv` columns are retained; the method is now `reduced_pseudo_arclength`. Periodic analysis continues as the original separate stage.

The 1D runner accepts `branch_workers` for compatibility, but reduced branch tracing is serial per depth; existing depth parallelism and periodic seed workers remain. A high resolution requests a small maximum arclength step, not a uniform number of points. `max_steps` limits each arm separately.

## 7. Discovery and remaining limitations

1. Initial roots are discovered using existing mixed equilibrium routines at uniform and edge-clustered parameter values. This finite search is necessary to seed disconnected branches. Increase `discovery_points` and compare against independent grids for difficult cases.
2. A reduced corrector may terminate at a species-presence boundary or a singular inversion. A different face is a different chart. Independent discovery seeds its branches. Continuation does not prove that very short, disconnected, or near-coincident branches were detected; small roots can be below the presence tolerance.
3. For nonzero `tau_D` with nonzero `k_D`, M-only and P-only roots and MS use scalar searches; MP uses a nested scalar P balance; MSP uses a finite two-coordinate multistart because S-dependent recycling need not preserve monotonicity of the P balance. This replacement is not a certified exhaustive solver. Use Thorough and independently validate complicated shaded-DON cases.
4. A sweep through `tau_D=0` changes the ODE dimension. Run the exact zero case separately from positive recycling times. The engine is for autonomous equilibria; seasonal forcing requires a periodic-map/periodic-orbit continuation problem.
5. Periodic attractors can coexist with stable equilibria. Equilibrium continuation alone cannot exclude them. The existing orbit-search stage is retained, and unstable periodic branches and exact periodic folds are not traced by this engine.
6. 2D invasion, fold and Hopf curves use the shared arclength corrector. Finite discovery transects can miss disconnected curves. The optional native periodic-orbit strategies still use PyOOMPH.

## 8. Verification and performance

The installer smoke test checks synthetic saddle-node traversal, shared mixed-model roots and nitrogen budgets, the analytical reduced Jacobian against numerical differences, the full dynamic spectrum, 1D traces with and without DON, an independently calculated P invasion threshold, rejection of archived layers/certification, and actual 1D worker/CSV dispatch with periodic integration and plotting mocked. Installation also compares representative pre-install and post-install equilibrium results. Failures trigger rollback. Full Windows GUI interaction, the complete regression suite, and native-versus-reduced performance are not measured by this smoke test.

Compare the new run's `performance_H*.json` with an earlier matched native run, separating equilibrium time, discovery, tracing and orbit search. Do not attribute faster total runtime to the equilibrium engine if the difference comes from changed orbit-search coverage. Compare branch multiplicity, equilibrium residuals, fold/Hopf/invasion locations, stability and missing coverage before using the new results in the thesis. Expected speed benefits derive from smaller algebraic systems, elimination of native compilation and initialization, and shared analytical derivatives—not from a claim that Python is inherently faster than PyOOMPH.

### Verification completed before delivery

The installer and embedded Python sources passed syntax checks. The generic pseudo-arclength corrector passed a synthetic fold traversal, and a separately reconstructed mixed-equation test fixture passed branch reconstruction and analytical-versus-numerical derivative checks for instantaneous recycling, optically inactive DON, and shading DON. The fixture also traced four branches (140 points) in an invasion example and recovered the independently computed P invasion threshold. These are development tests, not execution of the complete synced repository. The exact local checkout is validated during installation; the full GUI and native-versus-reduced timing comparison have not been run here.
