# post_processing

Scripts and notebooks to post-process Mandyoc models from the NetCDF files created by tapioca
(`src/postrunning/meshes2netcdf.jl` and `src/postrunning/particles2netcdf.jl`, https://github.com/ggciag/tapioca),
converted to Zarr stores by `nc2zarr.py` (`<name>.nc` -> `<name>.zarr`).

## Layout

- `thermobarometry/track_particles_nc_dk.py`, `thermobarometry/track_particles_nc_rft.py`: select particles in the final step (double keel and
  rifting models), read their trajectories from `particles_trajectories.zarr`, interpolate P and T from
  `pressure.zarr`/`temperature.zarr` and write `_track_xzPT_all_steps.zarr`.
- `thermobarometry/plot_PTT_frames_dk.py`, `thermobarometry/plot_PTT_frames_rft.py`: frames of the lithology with the P-T-t paths of
  `_track_xzPT_all_steps.zarr` (temperature-coded for double keel, depth-coded for rifting), videos and gifs.
- `thermobarometry/plot_PTT_frames_rft2.py`: as `plot_PTT_frames_rft.py`, but only with the particles that, in the last step of the
  tracking, are in exhumed lithospheric mantle (mantle right below the air in `lithology.zarr`, ignoring an upper crust
  on top thinner than `max_thin_crust_elements` elements, with its pockets of air) thicker than `min_exhumed_elements`
  elements (dz of the Mandyoc mesh) in its column. Outputs with `plot_type` `*_exhumed`. Both rifting scripts color
  the particles by their initial depth down to the base of the lithosphere (`get_lithosphere_thickness`, 120 km
  without `infos_*.txt`).
- `frames_generator.py`: frames of the lithology, strain, isotherms and melt (accordion, rifting and double keel
  models, `lithology_colors = 'auto'`). `properties` defaults to `['lithology']`; the other properties are plotted
  with `plot_property` (one set of frames, video and gif per property). `plot_melt = 'auto'` plots the melt only if
  the model has it. The options `--prop`, `--plot-melt`/`--no-plot-melt`, `--xlims` and `--ylims` override the
  settings of the script (`--help`).
- `frames_generator_3d.py`: frames, video and gif of 3D models (`(time, z, y, x)` stores). Default `--view block`:
  the 3D domain in the view of panel (a) of `numerical_setup.png` of tapioca (`--elev`, `--azim`), with the layers on
  its faces, the top of the lithospheric mantle and the weak seed seen through the crust. `--view sections`: x-z
  cross-sections (`--y`), topography and map views (`--depth`). `frames_generator.py` runs it for 3D models.
- `plot_evol.py`: the frames of `frames_generator.py` (same plotting and the same command line options, plus
  `--n-snapshots`, 5 by default) of equally spaced steps from the first to the last one, stacked in one figure per
  property: `_output/<model>_evol_<prop>[_MeltFrac].png`.
  3D models (dims `(time, z, y, x)`, detected from `density.zarr`) are plotted in the 3D block view of
  `frames_generator_3d.py` (`--n-snapshots`, `--frames-dir`), only `lithology`, with the legend of the layers in the last
  snapshot: `_output/<model>_evol_lithology.png`.
- `plot_evol_txt.py`: as `plot_evol.py`, but from the `.txt` files of Mandyoc, to follow a scenario while it runs
  (no `.zarr` stores). The files can be in the folder of the scenario or in the folders of `0_organize_outputs.sh`
  (`density/`, `lithos/`, ...); the lithology comes from `litho_<step>_<rank>.txt` (`ix iz code` on the 5 times finer
  mesh, `iz = 0` at the top). Only the steps with all the files are used (the last one can still be being written).
  The fields are read into an `xarray.Dataset` with the structure of the tapioca files, so `plot_property` works;
  no `surface` (it needs `surface.zarr`), the air/crust interface comes from the density. Output:
  `_output/<model>_evol_txt_<prop>[_MeltFrac].png`. `get_lithology_colors` and `get_layers_legend` take the
  lithology of the first snapshot (`lithology=`) instead of `lithology.zarr`.
- `plot_snapshots.py`: snapshots of the scenario (equally spaced steps from the first to the last one) with
  `plot_property`, based on `Geometries.ipynb` without the measurements of the crust.
- `nc2zarr.py`: converts the `.nc` files of scenarios into Zarr v3 stores with sharding (one chunk per time step for
  the mesh fields, several chunks per file: the SSDs are exFAT with 1 MiB clusters), raw copy of the values and
  attributes, compared with the `.nc` before renaming the store; `--remove-nc` removes the `.nc` after the check.
  A store written by Mandyoc (`zarr_output = True`, Zarr v2) is kept, and its `.nc` removed with `--remove-nc` if
  the values match.
- `pipeline.sh`: from the zip of a scenario: extraction, `0_organize_outputs.sh`, `meshes2netcdf.jl` and
  `particles2netcdf.jl` (last step as reference), `nc2zarr.py --remove-nc`, removal of the extracted folders of the
  outputs (only after checking that the main `.zarr` stores exist; the zip is kept), `plot_snapshots.py` and
  `frames_generator.py`.
- `Geometries.ipynb`: a field at chosen instants (plotted with `plot_property`), crustal thickness and width of the
  rifted margins. It has no functions of its own: they are in `functions/mandyocIO.py`.
- `seismic/seismic_section.py`, `seismic/seismic_section_parallel.py` (and their notebooks): synthetic seismic sections (see
  `docs/source/user_guide/seismic_section.md`). In the parallel version `PROPAGATOR` chooses the wave propagation
  of the zoom: `functions/tremelique_parallel.py` (tremelique, multithreaded with numba) or
  `functions/devito_propagator.py` (Devito, `DevitoZeroOffset`, same interface as `ZeroOffset`).
- `functions/mandyocIO.py`: functions shared by the scripts and the notebook: lithology colors
  (`LITHOLOGY_COLORS`), readers of the tapioca files (`open_tapioca`, `tapioca_path`, `tapioca_exists`,
  `read_tapioca_datasets`, `read_params`, `read_times_steps`, `read_lithology`), `write_zarr`, crust measurements (`measure_crust_from_lithology`, `measure_crustal_thickness`,
  `measure_margins_width`), `plot_lithology_legend`, `plot_strain_legend`, `get_layers_legend` (legend of the layers below the lithology frames), `add_colorbar`, `plot_property`, the P-T-t path functions and
  helpers (`find_nearest`, `change_dataset`, `trim_axs`).
- `docs/`: Sphinx documentation (myst-parser, sphinx_rtd_theme), as in tapioca. The pages are Markdown files in
  `docs/source` (`user_guide/`, `references/`); `references/api.md` lists the functions of `functions/mandyocIO.py`
  with `autosummary`, which writes their pages in `docs/source/generated/` from the docstrings (NumPy style). Add
  new public functions of `functions/mandyocIO.py` to `references/api.md`.

## Data conventions (tapioca files)

- The scripts read `<name>.zarr` with `open_tapioca(model_path, name)` of `functions/mandyocIO.py` (`<name>.nc` if
  there is no store) and write their outputs (`_track_xzPT_all_steps.zarr`, `_gz_evolution.zarr`) with `write_zarr`; the zoom of the seismic sections is a NetCDF-4 file (`write_netcdf`). The stores have the names, dimensions, attributes and types of the `.nc`
  files of tapioca. Never call `xr.open_dataset("<name>.nc")` directly. `plot_evol_txt.py` reads the `.txt` files.

- Mesh fields (`<var>.zarr`): data with dims `(time, z, x)`, `x` from 0 to Lx and `z` from -Lz to 0 [m], so the first
  row is the bottom. The step is the coordinate `step` and the time is in Myr. There are no `nx`/`lx` attributes:
  get `Nx`, `Nz`, `Lx`, `Lz` from `sizes` and the coordinates.
- File names are the variable names: `Phi.zarr` (melt), `dPhi.zarr` (incremental melt), `X_depletion.zarr`, `heat.zarr`,
  `velocity.zarr` (`vx`, `vz`). Only `surface.zarr` has its own `x` (more points than the mesh): interpolate it to the
  mesh x.
- tapioca keeps the raw values in the air. Where a figure needs the air empty (strain shading, melt), set the
  values to zero where `density < 1200` kg/m3, as the old Julia files did.
- `lithology.zarr` has the Mandyoc layer codes (order of the layers in `interfaces.txt`, 0 = bottom layer) on a mesh
  5 times finer: `Nxl = 5*(Nx-1)+1`, `Nzl = 5*(Nz-1)+1`, and `lithology[:, ::5]` is on the mesh x. The lithology is
  plotted from `lithology.zarr`, never from the density. `plot_property` and the notebook use `LITHOLOGY_COLORS` of
  `functions/mandyocIO.py` (`get_lithology_colors`, `'auto'` handles any number of layers: colors from the names of the layers in `infos_*.txt`, from the
  number of layers or from the densities in `interfaces.txt`);
  `plot_PTT_frames_dk.py` and `plot_PTT_frames_rft.py` build a `lithology_colors` dict from their layer code variables. Plot with
  `ListedColormap(colors)`, `vmin=-0.5`, `vmax=len(colors)-0.5`. The codes depend on the model type
  (double keel: 11 layers; rifting: 7; accordion AR: 8, with a basaltic layer of 2900 kg/m3; SVG accordion of tapioca: 10).
- `particles_trajectories.zarr`: `x`, `z`, `lithology` with dims `(time, id)`, `-999` (and `-1` for the lithology)
  where the particle does not exist in a step. It only has the particles that exist in its reference step
  (attribute `reference_timestep`): the tracking scripts select particles in the final step, so the file should be
  created with the final step as reference.
- `_track_xzPT_all_steps.zarr` is read by the frame scripts and by `functions/mandyocIO.py`: keep its structure
  (`xtrack`, `ztrack`, `ptrack` [MPa], `ttrack` [oC] flattened as (time, particle) and reversed, `step`, `time`,
  `ntracked`, `particles_layers`).

## Conventions

- Keep the structure and the line of reasoning of the scripts: settings at the top (flags, region, layer codes,
  colors), the same variable names, `pymp` for the frames and the tracking. Prefer small changes over rewrites.
- The scripts run in the folder of the scenario (`model_path = os.getcwd()`) and import `functions/mandyocIO.py`
  from the folder of the script (`path_to_functions`).
- Legends and colorbars use `plot_lithology_legend` and `add_colorbar`: their size is fixed in inches (legend
  0.74 x 0.66 in, colorbar 1.8 x 0.11 in), only the position is relative to the axis.
- With `pymp` (fork), read the data needed by the parallel part before it, or open the stores inside it.
- The tracking scripts zip `track_xzPT_step_*.txt` in `track_<model>.zip` with `zip -m` (the files are removed after they are in the zip).
- `track_particles_nc_rft.py` sets `take_asthenosphere` and `instant_to_take` from the model name (`He`, `W1`/`S1`,
  ...). `frames_generator.py` has `oceanic_crust` (accordion AR models) and `plot_PTT_frames_dk.py` has
  `double_keel` to choose the layer codes.
- `Geometries.ipynb` measures the crust counting the cells of `crust_codes` in each column of `lithology.zarr`
  (thickness = number of cells x dz/5), as `thickness_oceanic_crust` in `frames_generator_litho_melt_thickness.py`.
- Code, comments, docstrings, commits and docs are written in English.

## Testing

There is no test suite. Test a change by running the scripts on a scenario converted by tapioca with a few steps
(link the `.txt` folders of a real scenario into a temporary folder with only some `time/time_*.txt` files and run
`meshes2netcdf.jl` and `nc2zarr.py` there, or write some steps of the `.nc` files of a scenario with `isel(time=...)`
in a temporary folder), never writing in the folders of the user's scenarios. Compare the outputs with the
previous version (the `_track_xzPT_all_steps.zarr` and the frames) and look at the figures.

After changing the docs or the docstrings, build the documentation (`make html` in `docs`) and check that there are
no warnings.

## Commands

```bash
conda activate tapioca                                                   # environment of tapioca
julia -t 14 ~/opt/tapioca/src/postrunning/meshes2netcdf.jl ${PWD}       # in the folder of the scenario
julia -t 14 ~/opt/tapioca/src/postrunning/particles2netcdf.jl ${PWD} <reference_step>
python ~/opt/post_processing/thermobarometry/track_particles_nc_dk.py                   # in the folder of the scenario
python ~/opt/post_processing/thermobarometry/plot_PTT_frames_dk.py
python ~/opt/post_processing/nc2zarr.py ${PWD} --remove-nc                # .nc -> .zarr
bash ~/opt/post_processing/pipeline.sh /path/to/scenario.zip 14             # zip -> .zarr, snapshots and video
cd ~/opt/post_processing/docs && make html                             # documentation in docs/build/html
```

Mandyoc runs are done on the group's cluster, Hypatia.
