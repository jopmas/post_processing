#!/usr/bin/env python
# coding: utf-8

########################################################################
# Frames, video and gif of a 3D Mandyoc model (.zarr stores with dims  #
# (time, z, y, x)). Run in the folder of the scenario.                 #
# Each frame has, on the left, x-z cross-sections of the lithology     #
# (strain shading and isotherms) and, on the right, map views: the     #
# topography (surface.zarr) and the lithology at chosen depths.        #
# frames_generator.py runs this script for 3D models.                             #
########################################################################

import os
import sys
import argparse
import subprocess
import multiprocessing #needed to run pymp in mac
multiprocessing.set_start_method('fork') #needed to run pymp in mac
import pymp
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

matplotlib.use('agg')

path_to_functions = os.path.dirname(os.path.abspath(__file__)) # post_processing folder, with functions/mandyocIO.py
sys.path.append(os.path.abspath(path_to_functions))

if '' in sys.path:
    sys.path.remove('')
from functions.mandyocIO import get_lithology_colors, get_layers_legend, layers_legend_layout, plot_layers_legend, plot_strain_legend, open_tapioca, tapioca_exists, _read_layers_from_infos, COLOR_MLIT_UC

####################################################################################################################################
#Options of the command line: the settings below are used for the options that are not given
#e.g. python frames_generator_3d.py --y 0 300 --depth 30 80 --xlims 400 1200 --ylims -150 40
parser = argparse.ArgumentParser(description="Frames, video and gif of a 3D Mandyoc model (run in the folder of the scenario).")
parser.add_argument('--y', nargs='+', type=float, metavar='Y', help="y of the cross-sections [km] (default: 0, Ly/2 and Ly)")
parser.add_argument('--depth', nargs='+', type=float, metavar='D', help="depths of the map views [km], below the initial surface (default: map_depths of the script)")
parser.add_argument('--xlims', nargs=2, type=float, metavar=('XMIN', 'XMAX'), help="horizontal limits [km] (default: the whole model)")
parser.add_argument('--ylims', nargs=2, type=float, metavar=('ZMIN', 'ZMAX'), help="vertical limits of the cross-sections [km], 0 at the initial surface (default: the whole model)")
args, ignored = parser.parse_known_args() #frames_generator.py passes its command line to this script
if(ignored):
    print(f"Warning: options not available for 3D models, ignored: {' '.join(ignored)}")

model_path = os.getcwd() # Get local file
model_name = model_path.split('/')[-1]
print(f"Model name: {model_name}\n")
print(f"Model path: {model_path}\n")
os.makedirs('_output', exist_ok=True)

map_depths = [32.5, 80.0] #km: middle of the lower crust and lithospheric mantle
isotherms = [550, 700, 800, 1300] #oC
topo_lims = [-6, 6] #km
plot_isotherms = True
sediment_layers = True #each sediment layer with its own color (see frames_generator.py)
make_videos = True
make_gifs = True
fig_format = 'jpeg'
fps = 24

if(args.depth is not None):
    map_depths = list(args.depth)

#########################################
# Get domain informations               #
#########################################

with open_tapioca(model_path, "density") as mesh:
    if("y" not in mesh.dims):
        sys.exit("This is a 2D model: use frames_generator.py")
    x = mesh.x.values / 1.0e3 #km
    y = mesh.y.values / 1.0e3
    z = mesh.z.values / 1.0e3 #from -Lz to 0

has_surface = tapioca_exists(model_path, "surface")
if(has_surface): #thickness of the sticky air: depth of the initial surface
    with open_tapioca(model_path, "surface") as surface:
        h_air = -float(np.median(surface.surface.isel(time=0).values)) / 1.0e3
else:
    h_air = 40.0
    print(f"No surface.zarr: no topography map, sticky air of {h_air} km.")

sections = list(args.y) if args.y is not None else [y[0], y[-1] / 2, y[-1]]
sections = [float(y[np.argmin(np.abs(y - value))]) for value in sections] #nodes of the mesh
xlims = list(args.xlims) if args.xlims is not None else [x[0], x[-1]]
zlims = list(args.ylims) if args.ylims is not None else [z[0] + h_air, h_air]
print(f"Cross-sections at y = {sections} km, map views at {map_depths} km of depth")

#The stores can have different numbers of time steps: only the steps present in all of them are plotted
stores_used = ['lithology', 'strain', 'density', 'temperature'] + (['surface'] if has_surface else [])
sizes_stores = {}
for name in stores_used:
    with open_tapioca(model_path, name) as dataset:
        sizes_stores[name] = int(dataset.time.size)
end = min(sizes_stores.values())
if(len(set(sizes_stores.values())) > 1):
    print(f"Warning: stores with different numbers of time steps {sizes_stores}; plotting only the first {end}.")

with open_tapioca(model_path, "strain") as dataset:
    steps = np.array(dataset.step.values)
    times = np.array(dataset.time.values)

#Colors and legend of the layers, from the first cross-section of the first step
with open_tapioca(model_path, "lithology") as dataset:
    first_section = dataset.lithology.isel(time=0).sel(y=sections[0]*1.0e3, method='nearest').transpose('z', 'x').load()
colors = get_lithology_colors(model_path, 'auto', lithology=first_section)
if(not sediment_layers):
    from functions.mandyocIO import COLOR_SED, get_layer_roles
    sediment_codes = get_layer_roles(model_path).get('sediments', [])
    colors = [COLOR_SED if code in sediment_codes else color for code, color in enumerate(colors)]
#cratonic and non-cratonic lithospheric mantle in two greens, as in numerical_setup.png of tapioca
names = [name for name, rho in _read_layers_from_infos(model_path)]
if(len(names) == len(colors)):
    colors = [COLOR_MLIT_UC if name.startswith('cratonic') else color for name, color in zip(names, colors)]
cmap = ListedColormap(colors)
np.seterr(divide='ignore')

fig_width = 19.2 #inches
panels_height = max(10.0, 3.0 * max(len(sections), len(map_depths) + has_surface))
layers_legend = get_layers_legend(model_path, colors, thickness=False, lithology=first_section)
layers_legend_ncol, layers_legend_height = layers_legend_layout(layers_legend, fig_width)

def extent(horizontal, vertical):
    '''extent of imshow (origin='lower') with the nodes at the center of the cells'''
    dh, dv = horizontal[1] - horizontal[0], vertical[1] - vertical[0]
    return (horizontal[0] - dh/2, horizontal[-1] + dh/2, vertical[0] - dv/2, vertical[-1] + dv/2)

def plot_lithology(ax, lithology, strain, horizontal, vertical):
    '''Lithology (finer mesh) shaded by the strain, both (vertical, horizontal) DataArrays in km'''
    ax.imshow(lithology.values, origin='lower', aspect='auto', interpolation='nearest',
              extent=extent(lithology[horizontal].values/1.0e3, vertical[0]), cmap=cmap, vmin=-0.5, vmax=len(colors)-0.5)
    ax.imshow(np.log10(strain.values), origin='lower', aspect='auto', extent=extent(strain[horizontal].values/1.0e3, vertical[1]),
              cmap="Greys", vmin=-0.5, vmax=0.9, alpha=0.2)

def worker(i):
    fields = {}
    for name in ['lithology', 'strain', 'density', 'temperature']:
        with open_tapioca(model_path, name, cache=False) as dataset:
            fields[name] = dataset[name].isel(time=i).load()
    lithology, temperature = fields['lithology'], fields['temperature']
    strain = fields['strain'].where(fields['density'] >= 1200.0, 0.0) #tapioca keeps the values in the air

    fig = plt.figure(figsize=(fig_width, panels_height + layers_legend_height), constrained_layout=True)
    left, right = fig.subfigures(1, 2, width_ratios=[1.15, 1.0]) if len(layers_legend) == 0 else \
        fig.subfigures(2, 1, height_ratios=[panels_height, layers_legend_height])[0].subfigures(1, 2, width_ratios=[1.15, 1.0])
    fig.suptitle(f'{model_name}      Time = {float(times[i]):.2f} Myr', fontsize=16)

    #cross-sections
    axs = np.atleast_1d(left.subplots(len(sections), 1, sharex=True))
    for ax, section in zip(axs, sections):
        litho = lithology.sel(y=section*1.0e3, method='nearest').transpose('z', 'x')
        strain_section = strain.sel(y=section*1.0e3, method='nearest').transpose('z', 'x')
        plot_lithology(ax, litho, strain_section, 'x',
                       (litho.z.values/1.0e3 + h_air, strain_section.z.values/1.0e3 + h_air))
        if(plot_isotherms):
            ax.contour(x, z + h_air, temperature.sel(y=section*1.0e3, method='nearest').transpose('z', 'x').values,
                       levels=isotherms, colors='r', linewidths=1.0)
        ax.set_xlim(xlims)
        ax.set_ylim(zlims)
        ax.set_title(f'Cross-section at y = {section:g} km', fontsize=12)
        ax.set_ylabel('Depth [km]', fontsize=12)
    axs[-1].set_xlabel('Distance x [km]', fontsize=12)
    plot_strain_legend(axs[-1], vmin=-0.5, vmax=0.9, alpha=0.2, position=(0.98, 0.2), loc='lower right')

    #map views
    maps = np.atleast_1d(right.subplots(len(map_depths) + has_surface, 1, sharex=True))
    if(has_surface):
        with open_tapioca(model_path, "surface", cache=False) as dataset:
            topography = dataset.surface.isel(time=i).transpose('y', 'x').load()
        im = maps[0].imshow(topography.values/1.0e3 + h_air, origin='lower', aspect='auto',
                            extent=extent(topography.x.values/1.0e3, topography.y.values/1.0e3),
                            cmap='RdBu_r', vmin=topo_lims[0], vmax=topo_lims[1])
        right.colorbar(im, ax=maps[0], label='Topography [km]')
        maps[0].set_title('Topography', fontsize=12)
    for ax, depth in zip(maps[int(has_surface):], map_depths):
        level = -(depth + h_air) * 1.0e3 #m, coordinate of the mesh
        litho = lithology.sel(z=level, method='nearest').transpose('y', 'x')
        strain_map = strain.sel(z=level, method='nearest').transpose('y', 'x')
        plot_lithology(ax, litho, strain_map, 'x', (litho.y.values/1.0e3, strain_map.y.values/1.0e3))
        ax.set_title(f'Map view at {depth:g} km of depth', fontsize=12)
    for ax in maps:
        for section in sections:
            ax.axhline(section, color='k', linestyle='--', linewidth=0.8)
        ax.set_xlim(xlims)
        ax.set_ylim(y[0], y[-1])
        ax.set_ylabel('y [km]', fontsize=12)
    maps[-1].set_xlabel('Distance x [km]', fontsize=12)

    if(len(layers_legend) > 0):
        plot_layers_legend(fig, layers_legend, layers_legend_ncol, loc='lower center')

    fig.savefig(f"_output/{model_name}_3d_{int(steps[i]):06d}.{fig_format}", dpi=150)
    plt.close(fig)

print(f"Generating {end} frames...")
with pymp.Parallel() as p:
    for i in p.range(0, end):
        worker(i)
print("Done!")

##########################################################################################################################################################################
if(end < 2):
    print("Only one time step: no video or gif (the frame is in _output).")
else:
    videoname = f'{model_path}/_output/{model_name}_3d'
    if(make_videos):
        print("Generating video...")
        comand = f"ffmpeg -r {fps} -f image2 -pattern_type glob -i \"{videoname}_[0-9]*.{fig_format}\" -vcodec libx264 -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -r {fps} -y -an -crf 25 -pix_fmt yuv420p \"{videoname}.mp4\""
        subprocess.run(comand, shell=True, check=True, capture_output=True, text=True)
    if(make_videos and make_gifs):
        print("Converting video to gif...")
        comand = f"ffmpeg -y -ss 0 -t 15 -i \"{videoname}.mp4\" -vf \"fps=30,scale=1280:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse\" -loop 0 \"{videoname}.gif\""
        subprocess.run(comand, shell=True, check=True, capture_output=True, text=True)
    print("\tDone!")
