#!/usr/bin/env python
# coding: utf-8
'''
Frames, video and gif of the lithology of a double keel scenario with the lower crust particles tracked by
track_particles_nc_dk.py (_track_xzPT_all_steps.zarr) and their P-T paths, in the style of the figures of the
double keel article (double_keel_article/comparing_models.ipynb): lithology shaded by the strain with the isotherms,
P-T paths of the lower crust particles grouped by their maximum T and P, metamorphic facies (Palin et al. 2020) below
the paths with abbreviated labels and the legend of the layers below the figure.

Run it in the scenario directory (with the .zarr stores: .nc files of tapioca converted by nc2zarr.py).
'''

import os
import gc
import re
import sys
import multiprocessing #needed to run pymp in mac
multiprocessing.set_start_method('fork') #needed to run pymp in mac
import pymp
import subprocess
import numpy as np
import xarray as xr

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

path_to_functions = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # post_processing folder, with functions/mandyocIO.py
sys.path.append(os.path.abspath(path_to_functions))

if '' in sys.path:
    sys.path.remove('')
from functions.mandyocIO import (read_tapioca_datasets, plot_property, find_nearest, get_layer_codes, get_lithology_colors,
                                 plot_strain_legend, get_layers_legend, layers_legend_layout, plot_layers_legend, open_tapioca)

####################################################################################################################################
model_path = os.getcwd() # Get local file
model_name = model_path.split('/')[-1]
scenario_name = re.sub(r'_cp\d+$', '', model_name) #name of the scenario in the frames, without the suffix (e.g. _cp900)
output_path = '_output'
print(f"Model name: {model_name}\n")
print(f"Model path: {model_path}\n")
print(f"Output path: {output_path}\n")

if not os.path.isdir(output_path):
    os.makedirs(output_path)

start = 0
end = None #None: last step of the scenario
step = 4

make_videos = True
make_gifs = True
zip_files = True

##########################################################################################
# Functions as in double_keel_article/comparing_models.ipynb                             #
##########################################################################################
def read_track(model_path):
    """
    Read _track_xzPT_all_steps.zarr (track_particles_nc_dk.py) as arrays (time, particle), time in ascending order.
    P in GPa, x and z in m (z from -Lz to 0).
    """
    with open_tapioca(model_path, "_track_xzPT_all_steps") as ds:
        n = int(ds.ntracked.values)
        def as_matrix(name):
            return ds[name].values[::-1].reshape(-1, n)
        track = {'x': as_matrix('xtrack'),
                 'z': as_matrix('ztrack'),
                 'P': as_matrix('ptrack')/1.0e3, #MPa -> GPa
                 'T': as_matrix('ttrack'),
                 'layers': ds.particles_layers.values[::-1],
                 'time': ds.time.values[::-1],
                 'step': ds.step.values[::-1]}
    return track


def lower_crust_codes(model_path):
    """Codes of the lower crust layers (infos_*.txt when it has the names of the layers, otherwise the double keel codes)."""
    codes = get_layer_codes(model_path)
    if(codes is None):
        return [4, 6] #double keel: lower crust 1 and lower crust 2
    return [codes['lower_crust1'], codes['lower_crust2']]


def classify_particles(track, model_path):
    """
    Groups of the lower crust particles from the maximum T and P of their whole path:
    orogenic wedge (P < 2 GPa) or subducted (P >= 2 GPa), below or above 900 oC. Particles that never reach 400 oC are not plotted.
    """
    is_lower_crust = np.isin(track['layers'], lower_crust_codes(model_path))
    with np.errstate(invalid='ignore'):
        T_max = np.nanmax(track['T'], axis=0)
        P_max = np.nanmax(track['P'], axis=0)
    valid = is_lower_crust & (T_max >= 400.0)
    hot = T_max >= 900.0
    deep = P_max >= 2.0
    return {'wedge': valid & ~hot & ~deep,
            'wedge_HT': valid & hot & ~deep,
            'subducted': valid & ~hot & deep,
            'subducted_HT': valid & hot & deep}


def plot_ptt(ax_map, ax_pt, track, groups, i, colors, markersize=4, linewidth=0.15, line_alpha=0.6, h_air=40.0):
    """Particles of each group in the map (ax_map) and their P-T paths until the time index i (ax_pt)."""
    for key, selection in groups.items():
        if(selection.sum() == 0):
            continue
        T = track['T'][:i+1, selection]
        P = track['P'][:i+1, selection]
        #one line per particle in a single plot: the paths are separated by NaN
        nan_row = np.full((1, T.shape[1]), np.nan)
        ax_pt.plot(np.vstack([T, nan_row]).T.ravel(), np.vstack([P, nan_row]).T.ravel(), '-',
                   color=colors[key], linewidth=linewidth, alpha=line_alpha, zorder=60)
        ax_pt.plot(T[-1], P[-1], '.', color=colors[key], markersize=markersize, zorder=61)
        ax_map.plot(track['x'][i, selection]/1.0e3, track['z'][i, selection]/1.0e3 + h_air, '.',
                    color=colors[key], markersize=1.5, zorder=60)


def plot_PT_field(ax, vertices, label, color, position, alpha=0.3, linewidth=0.01, fsize=7):
    """P-T field as a polygon below the P-T paths, with its label (bold, above the paths) in the given position [T, P]."""
    polygon = patches.Polygon(vertices, closed=True, facecolor=color, alpha=alpha, edgecolor=color, linewidth=linewidth, zorder=1)
    ax.add_patch(polygon)
    ax.text(*position, label, fontsize=fsize, color=color, weight='bold', ha='center', va='center', zorder=100)


def lithology_colors_dk(model_path):
    """
    Colors of the layer codes: the lower cratonic lithospheric mantle gets the color of the upper one (the cratonic keels
    in one color, lighter than the non-cratonic lithospheric mantle).
    """
    colors = list(get_lithology_colors(model_path, 'auto'))
    codes = get_layer_codes(model_path)
    lower_craton, upper_craton = (1, 2) if codes is None else (codes['lower_craton'], codes['upper_craton'])
    if(0 <= lower_craton < len(colors) and 0 <= upper_craton < len(colors)):
        colors[lower_craton] = colors[upper_craton]
    return colors


def layers_legend_dk(model_path):
    """Legend of the layers: a single 'Cratonic lith. mantle' entry (properties of the upper one)."""
    handles = get_layers_legend(model_path, lithology_colors_dk(model_path), thickness=False)
    def title(handle):
        return handle.get_label().split('\n')[0].lower()
    cratonic = [k for k, handle in enumerate(handles) if 'cratonic' in title(handle) and 'non' not in title(handle)]
    if(len(cratonic) > 1):
        properties = [handles[k].get_label().split('\n')[1:] for k in cratonic]
        if(any(p != properties[0] for p in properties)):
            print("WARNING: the cratonic lithospheric mantle layers have different properties; the legend shows the properties of the upper one.")
        handles[cratonic[0]].set_label('\n'.join(['Cratonic lith. mantle'] + properties[0]))
        handles = [handle for k, handle in enumerate(handles) if k not in cratonic[1:]]
    return handles

#################################################################################################
# P-T fields (metamorphic facies from Palin et al. 2020): vertices [T (oC), P (MPa)], label    #
# (abbreviation of the facies), color, alpha and position of the label [T (oC), P (GPa)].      #
#################################################################################################
def field(vertices, label, color, alpha, position):
    vertices = np.array(vertices, dtype=float)
    vertices[:, 1] /= 1.0e3 #MPa -> GPa
    return dict(vertices=vertices, label=label, color=color, alpha=alpha, position=position)

PT_fields = [
    field([[900, 0], [1100, 0], [1100, 1400], [900, 1150]], 'UHT', 'xkcd:red', 0.1, [1025, 0.45]), #UHT field
    field([[674, 860], [1100, 1400], [1100, 2400], [1000, 2300], [615, 1360]], 'HPG', 'xkcd:brown', 0.3, [900, 1.57]), #HP granulites
    field([[575, 1265], [1000, 2300], [1100, 2400], [1100, 4500], [600, 4500], [347, 2300], [468, 2159], [488, 2083], [531, 1360]],
          'Ec', 'xkcd:blue', 0.2, [950, 3.5]), #eclogite (below the legend of the P-T paths)
    field([[800, 0], [900, 0], [900, 1180], [670, 860], [684, 589], [710, 318], [748, 118]], 'Gr', 'xkcd:pink', 0.5, [840, 0.14]), #granulite
    field([[420, 0], [790, 0], [748, 118], [710, 318], [674, 861], [615, 1360], [576, 1268], [531, 1360], [410, 859]],
          'Amph', 'xkcd:green', 0.5, [639, 0.21]), #amphibolite
    field([[100, 344], [408, 859], [531, 1360], [488, 2080], [468, 2160], [348, 2318], [100, 668]], 'Bl', 'xkcd:blue', 0.4, [286, 1.46]), #blueschist
    field([[331, 0], [420, 0], [408, 859], [349, 778]], 'Gre', 'xkcd:green', 0.3, [374, 0.12]), #greenschist
    field([[100, 0], [331, 0], [349, 778], [100, 344]], 'SGre', 'xkcd:green', 0.1, [159, 0.12]), #sub-greenschist
]

color_PT = {'wedge': 'xkcd:orange',                #orogenic wedge rocks 400<T<900 and P<2GPa
            'wedge_HT': 'xkcd:raspberry',           #orogenic wedge rocks T>=900 and P<2GPa
            'subducted': 'xkcd:teal',               #subducted crustal rocks 400<T<900 and P>2GPa
            'subducted_HT': 'xkcd:dirty purple'}    #subducted crustal rocks T>900 and P>2GPa
labels_PT = {'wedge': r'Orogenic wedge particles < 900$^{\circ}$C',
             'wedge_HT': r'Orogenic wedge particles > 900$^{\circ}$C',
             'subducted': r'Subducted particles < 900$^{\circ}$C',
             'subducted_HT': r'Subducted particles > 900$^{\circ}$C'}

##########################################################################################
# Data                                                                                   #
##########################################################################################
with open_tapioca(model_path, "strain") as mesh:
    Lx = float(mesh.x.values[-1] - mesh.x.values[0])
    Lz = float(mesh.z.values[-1] - mesh.z.values[0])
    steps = np.array(mesh.step.values)
    times = np.array(mesh.time.values)
if(end is None):
    end = int(times.size)

track = read_track(model_path)
groups = classify_particles(track, model_path)
print(f"{track['x'].shape[1]} tracked particles, {track['x'].shape[0]} steps, lower crust particles per group: "
      f"{ {k: int(v.sum()) for k, v in groups.items()} }")

lithology_colors = lithology_colors_dk(model_path)

#legend of the layers below the frames; the frames get the height of the legend besides their height
fig_width = 11 #inches
fig_height = 2.8 #inches, without the legend of the layers
layers_legend = layers_legend_dk(model_path)
layers_legend_ncol, layers_legend_height = layers_legend_layout(layers_legend, fig_width)

xlims = [0, Lx/1.0e3]
ylims = [-Lz/1.0e3 + 40, 40]
PT_ylims = np.array([0, 4.5]) #GPa
fsize = 14

##########################################################################################
# Frames                                                                                 #
##########################################################################################
print("Generating frames...")
with pymp.Parallel() as p:
    dataset = read_tapioca_datasets(model_path, ['density', 'temperature', 'strain'], cache=False)

    for idx in p.range(start, end, step):
        current_time = float(times[idx])
        i = find_nearest(track['time'], current_time) #index of the instant in the tracking

        fig, (ax_map, ax_pt) = plt.subplots(1, 2, figsize=(fig_width, fig_height + layers_legend_height), constrained_layout=True,
                                            gridspec_kw={'width_ratios': [1, 0.4]})

        plot_property(dataset.isel(time=idx), 'lithology', xlims, ylims, model_path, fig, ax_map,
                      print_time=False,
                      plot_isotherms=True,
                      isotherms=[500, 600, 700, 800, 900, 1300],
                      topo_from_density=True,
                      plot_colorbar=False, #strain bar and legend of the layers below
                      lithology_colors=lithology_colors)
        plot_strain_legend(ax_map, vmin=-0.5, vmax=0.7, alpha=0.2, position=(0.98, 0.2), loc='lower right', fsize=8)
        for collection in ax_map.collections: #thinner isotherms
            collection.set_linewidth(0.5)

        plot_ptt(ax_map, ax_pt, track, groups, i, color_PT)
        for PT_field in PT_fields:
            plot_PT_field(ax_pt, **PT_field)

        #titles: scenario on the left and time on the right
        ax_map.text(0.0, 1.03, scenario_name, transform=ax_map.transAxes, fontsize=fsize, ha='left', va='bottom')
        ax_map.text(1.0, 1.03, f"{current_time:.2f} Myr", transform=ax_map.transAxes, fontsize=fsize, ha='right', va='bottom')

        #map axes
        ax_map.set_xlabel('Distance [km]', fontsize=fsize)
        ax_map.set_ylabel('Depth [km]', fontsize=fsize)
        ax_map.tick_params(axis='both', labelsize=fsize-2)
        ax_map.set_yticks([-300, -200, -100, 0])

        #P-T axes
        ax_pt.set_xlim([100, 1100])
        ax_pt.set_xticks([200, 400, 600, 800, 1000])
        ax_pt.set_ylim(PT_ylims)
        ax_pt.set_xlabel(r'Temperature [$^{\circ}$C]', fontsize=fsize)
        ax_pt.set_ylabel('Pressure [GPa]', fontsize=fsize)
        ax_pt.tick_params(axis='both', labelsize=fsize-2)
        ax_pt.grid('-k', alpha=0.7)
        ax_depth = ax_pt.twinx() #depth from the pressure: 1 GPa ~ 33 km
        ax_depth.set_ylim(PT_ylims*1000/30)
        ax_depth.set_ylabel('Depth [km]', fontsize=fsize)
        ax_depth.tick_params(axis='y', labelsize=fsize-2)
        for key in color_PT:
            ax_pt.plot([], [], '-', color=color_PT[key], label=labels_PT[key])
        legend = ax_pt.legend(loc='upper left', ncol=1, fontsize=7, handlelength=0, handletextpad=0, labelcolor='linecolor', framealpha=0.8)
        legend.set_zorder(110)

        plot_layers_legend(fig, layers_legend, layers_legend_ncol)

        figname = f"{model_name}_lithology_and_PTt_temperature_coded_{str(int(steps[idx])).zfill(6)}.png"
        fig.savefig(f"{output_path}/{figname}", dpi=300)
        plt.close('all')
        gc.collect()

print("Done!")

##############################################################################################################################################################################
videoname = f'{model_path}/{output_path}/{model_name}_lithology_and_PTt'

if(make_videos):
    print("Generating video...")
    fps = 24
    subprocess.run(f"rm -f {videoname}.mp4", shell=True, check=True)
    comand = f"ffmpeg -r {fps} -f image2 -s 1920x1080 -pattern_type glob -i \"{videoname}_*.png\" -vcodec libx264 -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -r 24 -y -an -crf 25 -pix_fmt yuv420p {videoname}.mp4"
    subprocess.run(comand, shell=True, check=True, capture_output=True, text=True)
    print("\tDone!")

##########################################################################################################################################################################
# Converting videos to gifs
# ss: skip seconds; t: duration time of the output; vf: filtergraph (fps, scale with lanczos, custom palette with
# palettegen and paletteuse, split to do everything in one command); loop: 0 infinite, -1 no looping
if(make_gifs):
    print("Converting video to gif...")
    subprocess.run(f"rm -f {videoname}.gif", shell=True, check=True)
    comand = f"ffmpeg -ss 0 -t 15 -i '{videoname}.mp4' -vf \"fps=30,scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse\" -loop 0 {videoname}.gif"
    subprocess.run(comand, shell=True, check=True, capture_output=True, text=True)
    print("\tDone!")

##########################################################################################################################################################################
if(zip_files):
    #zip plots, videos and gifs (new zip files, without the frames of previous runs)
    print('Zipping figures, videos and gifs...')
    os.chdir(f'{model_path}/{output_path}/')
    for kind, pattern in [('imgs', '*.png'), ('videos', '*.mp4'), ('gifs', '*.gif')]:
        subprocess.run(f"rm -f {model_name}_{kind}.zip && zip {model_name}_{kind}.zip {pattern}", shell=True, check=True, capture_output=True, text=True)
    subprocess.run(f"rm *.png", shell=True, check=True, capture_output=True, text=True)
    print('Zipping complete!')
