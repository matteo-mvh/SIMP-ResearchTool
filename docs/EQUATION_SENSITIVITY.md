# Equation sensitivity · Eelgrass

Choose **Create job → Sensitivity → Equation sensitivity · Eelgrass**. This is a separate analysis; the existing LHS analysis is unchanged. Every variant calls the shared `model.shared_eqn.solve_equilibria` and its analytical stability classification. No ecological equation is copied into this analysis.

- One at a time (default): baseline, the alternative mesograzer responses at baseline alpha, and the alternative phytoplankton alphas at the baseline mesograzer response. Duplicate parameter vectors are removed. With default alpha values and model defaults this gives five variants.
- Mesograzers only / Phytoplankton only: isolate one formulation family.
- Full factorial: all three mesograzer responses crossed with the selected alpha values and baseline alpha (nine variants with defaults).
- Optional ablations: remove one mechanism at a time at the baseline; these are parameter-based mechanism removals, not additional functional responses. Eelgrass self-shading is not removed because the existing scalar reduction requires positive k_S.

The full model parameter form can be filled from a saved seed. All model parameters not explicitly changed by a variant or an axis remain fixed. `P_ref` is the shared comparison biomass, and stays unchanged across variants. For branch plots, select x and its range; blank `branch_depths` uses model H, or specify comma-separated depths. If x is H, the branch plots instead scan depth. For fields, select an independent y parameter and range; if H is neither axis, model H is fixed. Turn `map_enabled` off for branches only. Grid settings are independent of the scalar root-search resolution; increase both near narrow bistability regions. Workers control process parallelism.

## Outputs

- `figures/equation_branches_*.png/pdf`: overlaid strictly stable eelgrass equilibrium samples, with a row marking where distinct stable S levels were detected. Baseline is an open circle. Stable zero-eelgrass equilibria are plotted, not removed. Points are deliberately not connected across potential folds or gaps.
- `equation_branches_panels_*`: individual panels on common axes, with shading spanning consecutive samples with multiple stable S levels.
- `equation_fields_status`: one panel per equation with detected multiple stable S levels, no detected pair, or unresolved samples. 
- `equation_fields_delta`: same panels with common color scale for the difference between maximum and minimum stable S. Grey is unresolved.
- `equation_grid.csv`: status, root counts, min/max S, delta S and numerical errors for each sample.
- `stable_equilibria.csv`: full stable community states and spectral abscissa (M,S are areal; P,N volumetric).
- `equation_variants.json`: exact base parameters per variant, before axis overrides. `summary.json`: grid counts, known-grid fractions, sampled interval spans and neighbor brackets, settings and limitations.

Potential hysteresis means at least two strictly stable equilibria at the same forcing with different S beyond `S_difference_tol`. Distinct M/P communities with equal S are not counted as eelgrass bistability. Marginal or no stable equilibrium samples are unresolved unless a strictly stable pair is already detected. The plots are finite-grid equilibrium scans, not native continuation or dynamic hysteresis experiments. Shading and sampled span do not locate exact tipping points, and the fields cannot certify that unseen branches or periodic attractors are absent. Use the existing continuation analysis on interesting regions for exact branch/event tracking.
