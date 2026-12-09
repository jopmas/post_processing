# `functions/mandyocIO.py`

Plotting functions used by the scripts and the notebook. The fields come from the `.zarr` stores of the tapioca files (see
[Data format](data_format.md)).

## Colors of the lithology

`COLOR_AIR`, `COLOR_SED`, `COLOR_DEC`, `COLOR_BAS`, `COLOR_UC`, `COLOR_LC`, `COLOR_LIT`, `COLOR_MLIT_UC`,
`COLOR_MLIT_LC`, `COLOR_AST` are the colors of the lithologies, and `LITHOLOGY_COLORS` has one color per Mandyoc
layer code (order of the layers in `interfaces.txt`, 0 = bottom layer) of each model type:

| Key | Codes |
| --- | --- |
| `'double_keel'` | asthenosphere, lower craton, upper craton, lithospheric mantle, lower crust 1, seed, lower crust 2, upper crust, decolement, sediments, air |
| `'rifting'` | asthenosphere, lithospheric mantle, seed, lithospheric mantle, lower crust, upper crust, air |
| `'accordion'` | asthenosphere, lithospheric mantle (3 layers), lower crust, upper crust, basaltic crust, air |
| `'svg_accordion'` | asthenosphere, lower craton, upper craton, lithospheric mantle, seed, lower crust, upper crust, decolement, sediments, air |

`get_lithology_colors(model_path, lithology_colors='auto')` returns the colors of a key, of a list, or, with
`'auto'`, for any number of layers, of the first of these sources that fits the number of layers in `lithology.zarr`:

1. The names of the layers in `infos_*.txt`, written by tapioca: the crust and mantle layers get the standard colors
   of `LAYER_NAME_COLORS` (the same as the other scenarios); the other layers (basalt, decolement, water, ...) the
   colors of the shapes with these names in the SVG of the scenario or, without them, `LAYER_NAME_COLORS`. The other names, such as `weak_seed` and `mobile_belt`,
   get their color from the density of the layer. A line with a range of codes (e.g. `6-75: sediments ...`, the
   layers deposited by Mandyoc) gives the name to all the codes of the range, and the deposited sediment layers get
   the bands of `SEDIMENT_COLORS`, as below.
2. For scenarios with surface processes (`SP_vc.txt` or `sediment_layers.txt`) or a water layer (density between 500 and 1200 kg/m3):
   the role of each layer (`get_layer_roles`) and its color (`ROLE_COLORS`). The deposited sediment layers (one
   code per time interval) get the colors of `SEDIMENT_COLORS` in cycle (yellow, brown, ochre, orange), so the
   stratigraphy can be seen; the water is light blue and the basalt (extracted magma) dark grey blue.
3. The number of layers (11: `'double_keel'`, 7: `'rifting'`, 8: `'accordion'`, 10: `'svg_accordion'`,
   `MODEL_FROM_NUMBER_OF_LAYERS`).
4. The densities in `interfaces.txt`.

`get_layer_roles(model_path)` gives the role of each layer code (`ROLES`: asthenosphere, lithospheric mantle, lower
crust, upper crust, basalt, sediments, water, air) from the names in `infos_*.txt` (`LAYER_NAME_ROLES`), the sediment
codes of `SP_vc.txt` (or, without it, of `sediment_layers.txt` of tapioca) and the densities in `interfaces.txt` (`layer_roles`): < 500 kg/m3 air, < 1200 water, < 2550
sediments, ≥ 3200 mantle (code 0 is the asthenosphere), 2750–3200 lower crust or, above an upper crust layer,
basalt; upper crust otherwise. It is used by the colors above and by `seismic_section.py`.

`infos_*.txt` and `interfaces.txt` are read from the folder of the scenario or from its `inputs_*.zip`. Without any of
them it stops with a message. `plot_property`, `plot_snapshots.py` and `frames_generator.py` use it.

## Reading the tapioca files

- `open_tapioca(model_path, name)`: dataset of `<name>.zarr` (`<name>.nc` if there is no store); `tapioca_path` and
  `tapioca_exists` give its path and whether it exists. `write_zarr(dataset, path)` writes the outputs of the scripts.
- `read_tapioca_datasets(model_path, variables)`: merged dataset of the stores of `variables` (`melt`,
  `incremental_melt` and `radiogenic_heat` are read from `Phi.zarr`, `dPhi.zarr` and `heat.zarr`).
- `read_params(model_path)`: `Nx, Nz, Lx, Lz` from `temperature.zarr`.
- `read_times_steps(model_path)`: times [Myr] and steps.
- `read_lithology(model_path, step)`: layer codes of a step, `(Nzl, Nxl)` array (5 times finer mesh, first row at
  the bottom).

## Crust

- `measure_crust_from_lithology(model_path, step, crust_codes)`: top, base and thickness [km] of the crust in each
  column of the mesh, counting the cells of `crust_codes` in `lithology.zarr` (each cell has `dz/5`).
- `measure_crustal_thickness(model_path, step, Nx, Nz, Lx, Lz, x_begin, x_end, crust_codes)`: maximum thickness
  between `x_begin` and `x_end`.
- `measure_margins_width(model_path, step, Nx, Nz, Lx, Lz, xl_begin, xl_end, xr_begin, xr_end, crust_codes)`:
  width of the rifted margins (each one ends where the crust is thinner than 5 km).

See [Geometries notebook](../user_guide/geometries.md).

## Legend and colorbars

Both have a fixed size in inches, so they look the same whatever the size of the figure. Only the position is
relative to the axis: `position` is the point (x, y) in fraction of `ax` where the corner `loc` of the inset is
placed.

### `plot_lithology_legend(ax, colors, vmin=-0.5, vmax=0.7, alpha=0.2, position=(0.98, 0.08), loc='lower right', width=0.74, height=0.66, fsize=10)`

Lithology/strain legend: one band per color (`colors` from top to bottom) shaded by the strain from `vmin` to
`vmax` (log10) with `alpha`, which must be the values used to plot the strain. Returns the axis of the box.

```python
plot_lithology_legend(ax, colors=[color_uc, color_lc, color_lit, color_ast], vmin=-0.5, vmax=0.9,
                      position=(0.98, 0.20), loc='lower right')
```

### `add_colorbar(fig, ax, im, label, position=(0.02, 0.08), loc='lower left', length=1.8, thickness=0.11, orientation='horizontal', fsize=10, fmt=None, ticks=None)`

Colorbar of `im` (output of `imshow`, `contourf`, ...) inside `ax`. Returns the colorbar.

## Fields

### `plot_property(dataset, prop, xlims, ylims, model_path, fig, ax, ...)`

Plots a field of one time step (`dataset` with the variables needed, e.g. merged from `strain.zarr`, `density.zarr`,
`temperature.zarr`), with isotherms and the topography filled in white:

- `prop`: `lithology` (`lithology.zarr` + strain shading), `density`, `temperature`, `temperature_anomaly`, `pressure`,
  `strain`, `strain_rate`, `viscosity`, `radiogenic_heat` or `surface`.
- `plot_melt`: melt from `Phi` and `dPhi` in `dataset`.
- `topo_from_density`: topography from the density field (`True`) or from `surface.zarr` in `model_path`.
- `plot_particles`: particles of the step from `particles_trajectories.zarr` in `model_path`.
- `lithology_colors`: colors of the layer codes for `lithology` (`lithology.zarr` in `model_path`): a key of
  `LITHOLOGY_COLORS` or a list with one color per code. The legend shows the different colors, without the air.
- `label_isotherms`: write the temperature of the isotherms.
- `bbox_to_anchor`: the legend of `lithology` has its lower right corner at the lower right corner of this box
  (x, y, width, height in fraction of `ax`).

The colorbars use `add_colorbar` and the legend uses `plot_lithology_legend`.

## Tracked particles

They read `_track_xzPT_all_steps.zarr` (`trackdataset`) and plot the time index `i`:

- `plot_tracked_particles(trackdataset, ax, i, ...)` and `plot_ptt_paths_three_particles(trackdataset, ax, i, current_time, ...)`:
  the coldest, the hottest and an intermediate particle of the lithospheric mantle.
- `plot_tracked_particles_depth_coded(trackdataset, ax, i, hcrust, h_lithosphere, ...)` and
  `plot_ptt_paths_depth_coded_frame(trackdataset, ax, i, current_time, hcrust, h_lithosphere, ...)`: particles colored
  by their initial depth in the lithospheric mantle (upper, intermediate, lower, down to `h_lithosphere`, from
  `get_lithosphere_thickness`).

## Helpers

- `find_nearest(array, value)`: index of the element of `array` nearest to `value`.
- `trim_axs(axs, N)`: the first `N` axes of a grid of subplots as a 1D list (the others are removed).
- `change_dataset(properties, datasets)`: the fields to read to plot `properties` (e.g. `lithology` needs
  `strain` and `density`).
- `_extract_interface(z, Z, Nx, field_datai, value_to_search)`: depth where a field (e.g. the density) crosses a
  value, in each column.
