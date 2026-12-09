# post_processing

Scripts and notebooks to post-process [Mandyoc](https://github.com/ggciag/mandyoc) models from the NetCDF files
created by [tapIOca](https://github.com/ggciag/tapioca), converted to Zarr: particle tracking (P-T-t paths), frames and videos of the
lithology, and measurements of the crust (crustal thickness and width of the rifted margins).

## About

The scripts read the `.zarr` stores of the scenario: the `.nc` files created by the Julia scripts of tapIOca
(`src/postrunning/meshes2netcdf.jl` and `src/postrunning/particles2netcdf.jl`) converted by `nc2zarr.py`, or the stores
written by Mandyoc with `zarr_output = True`: `temperature.zarr`, `strain.zarr`, `lithology.zarr`,
`particles_trajectories.zarr`, ... (a `.nc` file is read if there is no store). See [docs/source/references/data_format.md](docs/source/references/data_format.md) for the structure of these files.  

| Script | What it does |
| --- | --- |
| `track_particles_nc_dk.py` | Selects particles of double keel models and interpolates P and T along their trajectories (`_track_xzPT_all_steps.zarr`). |
| `track_particles_nc_rft.py` | The same for rifting models. |
| `plot_PTT_frames_dk.py` | Frames of the lithology with the temperature-coded P-T-t paths (double keel models). |
| `plot_PTT_frames_rft.py` | Frames of the lithology with the depth-coded P-T-t paths (rifting models). |
| `frames_generator.py` | Frames and video of the lithology, strain, isotherms and melt (accordion, rifting and double keel models). |
| `Geometries.ipynb` | Lithology (or other field) at chosen instants, crustal thickness and width of the margins. |
| `seismic_section.py`, `seismic_section.ipynb` | Synthetic seismic section of a rifted margin (convolutional and [tremelique](https://www.fatiando.org/tremelique) with RTM), with or without sediments, extracted basalt and water. |
| `seismic_section_parallel.py`, `seismic_section_parallel.ipynb` | The same section with the zoom propagated with [Devito](https://www.devitoproject.org) (default, `PROPAGATOR`) or with the tremelique time step split between the cores (~6x faster, identical results). |
| `plot_snapshots.py` | Snapshots of the scenario (beginning, middle and end) to see its general evolution. |
| `nc2zarr.py` | Converts the `.nc` files of a scenario into `.zarr` stores (Zarr v3 with sharding), checking the values. |
| `pipeline.sh` | From the zip of a scenario: extraction, `.nc` files converted to `.zarr`, cleaning, snapshots and video. |
| `functions/mandyocIO.py` | Plotting functions used by the scripts (lithology legend, colorbars, P-T-t paths, `plot_property`). |
| `functions/devito_propagator.py` | `DevitoZeroOffset`: exploding reflector and RTM with Devito (8th order, OpenMP), same interface as the `ZeroOffset` of the scripts. |
| `functions/tremelique_parallel.py` | Multithreaded kernels of tremelique and `ParallelAcoustic`, a drop-in replacement for `tremelique.Acoustic`. |

## How to install

The scripts use the `tapioca` conda environment (python, xarray, zarr, h5netcdf, matplotlib, scipy, pymp, psutil, ffmpeg):

```
git clone https://github.com/ggciag/tapioca.git
cd tapioca
conda env create -f environment.yml -y
conda activate tapioca
pip install -e .
```

Then clone this repository next to tapioca, e.g. in `~/opt/post_processing`. See
[docs/source/user_guide/install.md](docs/source/user_guide/install.md).

## How to use

1. Convert the outputs of Mandyoc to NetCDF with tapioca, in the folder of the scenario:

   ```
   julia -t 14 ~/opt/tapioca/src/postrunning/meshes2netcdf.jl ${PWD}
   julia -t 14 ~/opt/tapioca/src/postrunning/particles2netcdf.jl ${PWD} <reference_step>
   ```

   and convert the `.nc` files to `.zarr` (`--remove-nc` removes each `.nc` after its store is checked):

   ```
   python ~/opt/post_processing/nc2zarr.py ${PWD} --remove-nc
   ```

2. Run the scripts **in the folder of the scenario** (they read and write there):

   ```
   python ~/opt/post_processing/thermobarometry/track_particles_nc_dk.py
   python ~/opt/post_processing/thermobarometry/plot_PTT_frames_dk.py
   ```

Or run the whole post-processing of a zipped scenario (extraction, `.nc` files converted to `.zarr`, cleaning of the extracted folders,
snapshots and video) with the [pipeline](docs/source/user_guide/pipeline.md):

```
bash ~/opt/post_processing/pipeline.sh /path/to/scenario/scenario.zip 14
```

Each script has a block of settings at the top (region of the particles, layer codes, colors, which frames and
videos to make). See the [user guide](docs/source/index.md):

- [Workflow](docs/source/user_guide/workflow.md)
- [Pipeline](docs/source/user_guide/pipeline.md)
- [Particle tracking](docs/source/user_guide/tracking.md)
- [Frames and videos](docs/source/user_guide/frames.md)
- [Geometries notebook](docs/source/user_guide/geometries.md)
- [Synthetic seismic section](docs/source/user_guide/seismic_section.md)
- [Reference of `functions/mandyocIO.py`](docs/source/references/mandyocIO.md)

## Documentation

The documentation (user guide and API of `functions/mandyocIO.py`) is built with Sphinx, as in tapioca. With the
`tapioca` environment, in the `docs` folder:

```
make html
```

and open `docs/build/html/index.html`.

## Contributing

Report bugs and suggest improvements in the issues. Keep the structure of the scripts (settings at the top, the
same variable names) when changing them, and test the changes on a scenario converted by tapioca (see
[AGENTS.md](AGENTS.md)).

## License

This is free software: you can redistribute it and/or modify it under the terms
of the **BSD 3-clause License**. A copy of this license is provided in [LICENSE](LICENSE).
