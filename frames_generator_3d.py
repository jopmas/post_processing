#!/usr/bin/env python
# coding: utf-8

########################################################################
# Frames, video and gif of a 3D Mandyoc model (.zarr stores with dims  #
# (time, z, y, x)). Run in the folder of the scenario.                 #
# Each frame is the 3D domain in the view of panel (a) of the numerical  #
# setup of tapioca (--view block, default): the layers on the faces of   #
# the domain, the top of the lithospheric mantle and the weak seed seen  #
# through the crust. --view sections: x-z cross-sections and map views.  #
# frames_generator.py runs this script for 3D models.                             #
########################################################################

import os
import sys
import argparse
import subprocess
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgba
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import median_filter

matplotlib.use('agg')

path_to_functions = os.path.dirname(os.path.abspath(__file__)) # post_processing folder, with functions/mandyocIO.py
sys.path.append(os.path.abspath(path_to_functions))

if '' in sys.path:
    sys.path.remove('')
from functions.mandyocIO import get_lithology_colors, get_layers_legend, layers_legend_layout, plot_layers_legend, plot_strain_legend, open_tapioca, tapioca_exists, _read_layers_from_infos, get_layer_roles, COLOR_MLIT_UC

####################################################################################################################################
#Options of the command line: the settings below are used for the options that are not given
#e.g. python frames_generator_3d.py --y 0 300 --depth 30 80 --xlims 400 1200 --ylims -150 40
parser = argparse.ArgumentParser(description="Frames, video and gif of a 3D Mandyoc model (run in the folder of the scenario).")
parser.add_argument('--view', choices=['block', 'sections'], default='block', help="3D block (default) or cross-sections and map views")
parser.add_argument('--elev', type=float, default=28.0, help="elevation of the camera of the 3D block [deg]")
parser.add_argument('--azim', type=float, default=-72.0, help="azimuth of the camera of the 3D block [deg]")
parser.add_argument('--y', nargs='+', type=float, metavar='Y', help="y of the cross-sections [km] (default: 0, Ly/2 and Ly)")
parser.add_argument('--depth', nargs='+', type=float, metavar='D', help="depths of the map views [km], below the initial surface (default: map_depths of the script)")
parser.add_argument('--xlims', nargs=2, type=float, metavar=('XMIN', 'XMAX'), help="horizontal limits [km] (default: the whole model)")
parser.add_argument('--ylims', nargs=2, type=float, metavar=('ZMIN', 'ZMAX'), help="vertical limits of the cross-sections [km], 0 at the initial surface (default: the whole model)")
parser.add_argument('--n-snapshots', type=int, default=None, metavar='N', help="plot only N equally spaced steps from the first to the last one, without video or gif (default: all the steps)")
parser.add_argument('--frames-dir', default='_output', metavar='DIR', help="folder of the frames (default: _output)")
args, ignored = parser.parse_known_args() #frames_generator.py passes its command line to this script
if(ignored):
    print(f"Warning: options not available for 3D models, ignored: {' '.join(ignored)}")

model_path = os.getcwd() # Get local file
model_name = model_path.split('/')[-1]
print(f"Model name: {model_name}\n")
print(f"Model path: {model_path}\n")
os.makedirs('_output', exist_ok=True)
os.makedirs(args.frames_dir, exist_ok=True)

map_depths = [32.5, 80.0] #km: middle of the lower crust and lithospheric mantle
isotherms = [550, 700, 800, 1300] #oC
topo_lims = [-6, 6] #km
plot_isotherms = True
sediment_layers = True #each sediment layer with its own color (see frames_generator.py)
make_videos = True
make_gifs = True
fig_format = 'jpeg'
fps = None #frames per second of the video; None: videos of about 8 s, at most 24 frames per second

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
if(args.view == 'sections'):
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
    from functions.mandyocIO import COLOR_SED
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

roles = get_layer_roles(model_path)
mantle_codes = roles.get('lithospheric mantle', [])
seed_codes = [code for code, name in enumerate(names) if 'seed' in name] if len(names) == len(colors) else []
mantle_codes = [code for code in mantle_codes if code not in seed_codes]
#opacity of each layer on the faces of the block: air transparent, crust seen through
def alphas(crust, lithospheric_mantle, asthenosphere):
    values = np.full(len(colors), asthenosphere)
    for role in ['lower crust', 'upper crust', 'sediments', 'basalt', 'water']:
        values[roles.get(role, [])] = crust
    values[mantle_codes] = lithospheric_mantle
    values[roles.get('air', [])] = 0.0
    return values
alpha_front = alphas(0.55, 0.75, 0.5)
alpha_side = alphas(0.45, 0.85, 0.35)
alpha_back = alphas(0.15, 0.2, 0.2)
exaggeration = max(1.0, 0.3 * max(x[-1] - x[0], y[-1] - y[0]) / (z[-1] - z[0])) #as in numerical_setup.png
block_legend_ncol, block_legend_height = layers_legend_layout(layers_legend, fig_width * 0.75)
if(args.view == 'block'):
    layers_legend_height = block_legend_height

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

def nearest(nodes, values):
    '''Indices of the nodes (uniform, increasing) nearest to values'''
    return np.clip(np.rint((values - nodes[0]) / (nodes[1] - nodes[0])).astype(int), 0, len(nodes) - 1)

def edges(nodes):
    '''Edges of the cells centered on the nodes, cut at the sides of the domain'''
    return np.r_[nodes[0], (nodes[:-1] + nodes[1:]) / 2, nodes[-1]]

def shaded(codes, strain, alphas, factor=1.0):
    '''RGBA of the cells: color of the layer, darkened by the strain (same limits as the 2D frames)'''
    rgba = np.array([to_rgba(color) for color in colors])[codes]
    weight = np.clip((np.log10(np.maximum(strain, 1.0e-10)) + 0.5) / 1.4, 0.0, 1.0)
    rgba[..., :3] *= (factor * (1.0 - 0.6 * weight))[..., None]
    rgba[..., 3] = alphas[codes]
    return rgba

def add_cells(ax, corners, rgba, zorder):
    '''Cells with alpha > 0 as polygons. corners: (rows + 1, columns + 1, 3) vertices'''
    quads = np.stack([corners[:-1, :-1], corners[:-1, 1:], corners[1:, 1:], corners[1:, :-1]], axis=2)
    visible = rgba[..., 3] > 0
    if(visible.any()):
        ax.add_collection3d(Poly3DCollection(quads[visible], facecolors=rgba[visible], edgecolors='none',
                                             linewidths=0, antialiaseds=False, zorder=zorder))

def plot_block(ax, lithology, strain, temperature):
    '''3D domain in the view of panel (a) of the numerical setup of tapioca'''
    lithology = lithology.transpose('z', 'y', 'x').isel(x=slice(None, None, 2)) #the finer mesh is not visible
    codes = lithology.values.astype(int)
    xl, yl, zl = lithology.x.values/1.0e3, lithology.y.values/1.0e3, lithology.z.values/1.0e3 + h_air
    strain = strain.transpose('z', 'y', 'x').values
    ix, iy, iz = nearest(x, xl), nearest(y, yl), nearest(z + h_air, zl) #mesh node of each lithology node
    Lx, Ly, Lz = x[-1] - x[0], y[-1] - y[0], z[-1] - z[0]
    ax.computed_zorder = False #drawn from back to front

    def face(axis, index, alphas, factor, zorder):
        '''Vertical face y = yl[index] (axis 'y') or x = xl[index] (axis 'x')'''
        if(axis == 'y'):
            H, Z = np.meshgrid(edges(xl), edges(zl))
            corners = np.stack([H, np.full_like(H, yl[index]), Z], axis=-1)
            rgba = shaded(codes[:, index, :], strain[iz][:, iy[index], :][:, ix], alphas, factor)
        else:
            H, Z = np.meshgrid(edges(yl), edges(zl))
            corners = np.stack([np.full_like(H, xl[index]), H, Z], axis=-1)
            rgba = shaded(codes[:, :, index], strain[iz][:, iy, ix[index]], alphas, factor)
        add_cells(ax, corners, rgba, zorder)

    face('y', -1, alpha_back, 1.0, 1) #back faces
    face('x', 0, alpha_back, 1.0, 1)

    #top of the lithospheric mantle, with a light shading of its relief
    mantle = np.isin(codes, mantle_codes)
    has_mantle = mantle.any(axis=0)
    top = len(zl) - 1 - np.argmax(mantle[::-1], axis=0) #z increases upwards
    j, i = np.indices(top.shape)
    depth = np.where(has_mantle, zl[top], np.nan)
    filled = np.where(has_mantle, depth, np.nanmin(depth) if has_mantle.any() else 0.0)
    filled = median_filter(filled, size=(3, 5), mode='nearest') #noise of the particles at the interface
    slope_y, slope_x = np.gradient(filled, yl, xl)
    light = np.clip(1.0 - 0.6 * slope_x + 0.3 * slope_y, 0.6, 1.2)
    rgba = shaded(codes[top, j, i], strain[iz[top], iy[j], ix[i]], np.where(np.arange(len(colors)) >= 0, 0.95, 0.0))
    rgba[..., :3] = np.clip(rgba[..., :3] * light[..., None], 0, 1)
    rgba[..., 3] = np.where(has_mantle, rgba[..., 3], 0.0)

    def surface_cells(height, rgba, zorder):
        '''Horizontal cells of the columns (y, x) at the depth height'''
        #heights of the vertices: mean of the neighbouring columns
        padded = np.pad(height, 1, mode='edge')
        vertex = (padded[:-1, :-1] + padded[1:, :-1] + padded[:-1, 1:] + padded[1:, 1:]) / 4
        X, Y = np.meshgrid(edges(xl), edges(yl))
        add_cells(ax, np.stack([X, Y, vertex], axis=-1), rgba, zorder)

    surface_cells(filled, rgba, 2)

    #weak seed, seen through the crust
    seed = np.isin(codes, seed_codes)
    if(seed.any()):
        has_seed = seed.any(axis=0)
        seed_top = len(zl) - 1 - np.argmax(seed[::-1], axis=0)
        black = np.zeros(has_seed.shape + (4,))
        black[..., 3] = np.where(has_seed, 0.9, 0.0)
        surface_cells(np.where(has_seed, zl[seed_top], np.median(zl[seed_top][has_seed])), black, 3)

    face('x', -1, alpha_side, 0.92, 4) #east face
    face('y', 0, alpha_front, 1.0, 5) #front face

    if(plot_isotherms): #on the front face, drawn as 3D lines
        section = temperature.transpose('z', 'y', 'x').values[:, 0, :]
        helper = plt.figure()
        contours = helper.add_subplot().contour(x, z + h_air, section, levels=isotherms)
        for segments in contours.allsegs:
            for segment in segments:
                ax.plot(segment[:, 0], np.full(len(segment), y[0]), segment[:, 1], color='r', lw=0.8, zorder=7)
        plt.close(helper)

    #edges of the domain (dashed: the three behind the block)
    bottom, up = z[0] + h_air, z[-1] + h_air
    eye = np.array([np.cos(np.radians(args.elev)) * np.cos(np.radians(args.azim)),
                    np.cos(np.radians(args.elev)) * np.sin(np.radians(args.azim)), np.sin(np.radians(args.elev))])
    box = np.array([Lx, Ly, Lz * exaggeration])
    corners = [np.array(c) for c in np.ndindex(2, 2, 2)]
    hidden = min(corners, key=lambda c: float(np.dot((c - 0.5) * box, eye)))
    for c in corners:
        for k in range(3):
            if(c[k] == 0):
                c2 = c.copy()
                c2[k] = 1
                points = [(x[0] + p[0] * Lx, y[0] + p[1] * Ly, bottom + p[2] * Lz) for p in (c, c2)]
                behind = (c == hidden).all() or (c2 == hidden).all()
                ax.plot(*zip(*points), color='0.4', lw=0.8, ls=(0, (4, 3)) if behind else '-', zorder=8)

    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_zlim(bottom, up)
    ax.set_box_aspect(tuple(box), zoom=1.45)
    for artist in ax.collections + ax.lines:
        artist.set_clip_on(False)
    ax.set_proj_type('ortho')
    ax.view_init(elev=args.elev, azim=args.azim)
    ax.set_xlabel('x [km]', labelpad=30)
    ax.set_ylabel('y [km]', labelpad=6)
    ax.set_zlabel('z [km]', labelpad=2)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_alpha(0.0)

def block_worker(i, legend=True):
    fields = {}
    for name in ['lithology', 'strain', 'density', 'temperature']:
        with open_tapioca(model_path, name, cache=False) as dataset:
            fields[name] = dataset[name].isel(time=i).load()
    strain = fields['strain'].where(fields['density'] >= 1200.0, 0.0)
    legend_height = layers_legend_height if legend else 0.0
    height = 7.6 + legend_height
    fig = plt.figure(figsize=(fig_width * 0.75, height))
    ax = fig.add_axes([0.02, legend_height / height, 0.94, 7.4 / height], projection='3d')
    plot_block(ax, fields['lithology'], strain, fields['temperature'])
    fig.text(0.5, 1.0 - 0.4 / height, f'{model_name}      Time = {float(times[i]):.2f} Myr', ha='center', fontsize=16)
    if(legend and len(layers_legend) > 0):
        plot_layers_legend(fig, layers_legend, block_legend_ncol, loc='lower center')
    fig.savefig(f"{args.frames_dir}/{model_name}_3d_{int(steps[i]):06d}.{fig_format}", dpi=150)
    plt.close(fig)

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

    fig.savefig(f"{args.frames_dir}/{model_name}_3d_{int(steps[i]):06d}.{fig_format}", dpi=150)
    plt.close(fig)

idxs = list(range(end))
if(args.n_snapshots is not None): #equally spaced steps, as plot_evol.py
    idxs = np.unique(np.round(np.linspace(0, end - 1, args.n_snapshots)).astype(int)).tolist()
    make_videos = make_gifs = False
print(f"Generating {len(idxs)} frames...")
#one frame at a time (a few seconds each)
for i in idxs:
    if(args.view == 'block'):
        block_worker(i, legend=args.n_snapshots is None or i == idxs[-1]) #evolution: the legend only in the last frame
    else:
        worker(i)
print("Done!")

##########################################################################################################################################################################
if(fps is None):
    fps = min(24, max(1, round(end / 8)))
if(args.n_snapshots is not None):
    pass
elif(end < 2):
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
