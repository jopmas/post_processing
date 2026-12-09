########################################################################
# BEFORE RUNNING THIS SCRIPT:                                          #
#  - CREATE THE .nc FILES WITH tapioca's meshes2netcdf.jl AND CONVERT  #
#    THEM TO .zarr WITH nc2zarr.py                                     #
#    (density.zarr, temperature.zarr, surface.zarr)                          #
#  - RUN THIS SCRIPT IN THE SAME FOLDER WHERE THE .zarr STORES ARE     #
#                                                                      #
# Forward models the vertical component of gravity (g_z) of the        #
# effective density in each time step with harmonica.prism_gravity and #
# writes _gz_evolution.zarr, with g_z (time, x) in mGal.                 #
#                                                                      #
# - Far field: found by find_far_field (functions/mandyocIO.py) or     #
#   chosen with x_far_begin and x_far_end.                             #
# - Reference: median, in each depth, of the far-field columns in the  #
#   same time step, without water and without mass above the sea       #
#   level. g_z is zero in the far field.                               #
# - Surface: the top of the rock follows surface.zarr inside the cells.  #
# - Water (post-processing): fills the columns below the sea level,    #
#   which sink by Airy isostasy, so the mass of each column does not   #
#   change.                                                            #
# - Observation points: flat level, the same in all time steps,        #
#   obs_height above the highest surface of the whole simulation.      #
# - The columns at the sides extend the model in x.                    #
########################################################################

###########################################################################
# Decisions behind the corrections                                        #
#                                                                         #
# The numbers below were measured in Ho35S1_Clc40_Cmlit025_Ts0_1090 at    #
# about 40 Myr (except where noted). The same patterns were found in      #
# Ho35S1_dz05_Clc10_Cmlit025_Ts0_1080. They explain the choices: they are #
# not valid for other scenarios.                                          #
#                                                                         #
# Effective density                                                       #
#  density.zarr has only the density of the layers, without the thermal     #
#  effect: rho_eff = rho*(1 - alpha*T). Only the contrasts matter, so the #
#  temperature of reference (0 oC) has little effect.                     #
#                                                                         #
# From 2D to 3D                                                           #
#  The model is 2D, so the prisms are long in the northing direction.     #
#  half_y of 1e7 m and 1e9 m differ by only 0.02 mGal, and half_y is      #
#  3.2e7 m with half_y_factor = 20.                                       #
#                                                                         #
# Far field found in each scenario                                        #
#  The non-cratonic continental columns, away from the sides, that change #
#  the least during the whole simulation (crust and surface). One window  #
#  for all time steps, so the level of the profiles does not jump. The    #
#  columns most similar to PREM were not used: their misfit is about the  #
#  same everywhere (about 250 kg/m3), so the search chose rifted or       #
#  oceanic regions that jumped between time steps. With the reference     #
#  below, the window only sets the zero level: in                         #
#  compression_left_dec, two windows differ by 0.008 mGal.                #
#                                                                         #
# Reference without mass above the sea level                              #
#  As for the ellipsoid in real data, the reference has no mass above the #
#  sea level. The shift of the reference is removed with the mean of the  #
#  far field. The model is extended in x with its side columns, so that   #
#  the reference only shifts the profile. This increases the artifacts at #
#  the sides: do not use the first and the last 100 km.                   #
#                                                                         #
# Observation at a flat level above the highest surface                   #
#  Decided with Leonardo Uieda: no rock is above the observation level,   #
#  and the height does not change with x or with time, so the profiles    #
#  can be compared between time steps. Levels that followed the surface   #
#  had points above and below the rock of the reference (+421 mGal in the #
#  ocean of compression_left_dec) and inside the mean density of the cell #
#  with the surface (about 150 mGal with cells of 2 km).                  #
#  Consequence: the level depends on each scenario, and it is farther     #
#  from the sources where the topography is low, which smooths and        #
#  reduces their anomalies. Compare with data at the same height, not     #
#  directly with surface free-air anomalies.                              #
#                                                                         #
# Reference density: far-field columns in the same time step              #
#  - Not the first time step: the far field changes during the model. The #
#    Moho rises about 1.6 km and the lithosphere cools, which creates a   #
#    plateau of about +84 mGal away from the rift.                        #
#  - Not one column at the side of the model: the temperature is fixed    #
#    there, while the interior cools. With x = 0, the plateau is also     #
#    about +100 mGal.                                                     #
#  - Not the median of the whole model: it is close to the far field      #
#    until 40 Myr, but differs by about 14 mGal at 60 Myr, when the rifted #
#    region is larger.                                                    #
#  - Not PREM (Dziewonski and Anderson, 1981): a 1D reference only shifts #
#    the profile. With the model extended in x, the difference to the     #
#    far-field reference is about -2700 mGal, with a standard deviation   #
#    of 1.8 mGal, and matches the integral of the density difference. The #
#    crust of PREM is also a global average, not a continental column.    #
#    Without the extension in x, a 1D reference also bends the profile    #
#    near the sides.                                                      #
#  Consequence: the far field is zero by construction, so the absolute    #
#  level and its slow changes cannot be compared between time steps.      #
#                                                                         #
# Surface inside the cells                                                #
#  The nodes around the surface mix rock and air, and a mask on the nodes #
#  leaves noise of up to about 1000 kg/m3 in one row, which changes g_z   #
#  by up to about 25 mGal. So the rock is extended up to the surface, and #
#  each cell gets the fraction of rock, water and air from surface.zarr.    #
#                                                                         #
# Water with Airy isostasy                                                #
#  The model has air, not water, above the basin, so its surface is in    #
#  equilibrium without the water load. Water added without any adjustment #
#  is extra mass: the mean excess of the oceanic columns over the far     #
#  field goes from -44 to +166 mGal. Each column sinks so that its mass   #
#  does not change (the excess stays at -44 mGal). rho_m is the density   #
#  of the base of each column, the rock that leaves the model. The mean   #
#  depth of the ocean goes from 5.0 to 7.3 km.                            #
#  This is local isostasy, done after the simulation: there is no flexure #
#  and it does not change the evolution of the rift. The lithology of the #
#  model is not moved in the figures.                                     #
#  Sea level: the mean far-field surface in the first time step, computed #
#  for each scenario instead of a fixed value. Columns slightly below it  #
#  also get water.                                                        #
#                                                                         #
# Not included                                                          #
#  Sediments, surface processes and flexure. The peaks at the margins are #
#  still high (about 300 mGal at 20-30 Myr). In a test after the          #
#  simulation (t = 20, 40 and 60 Myr), with points following the surface  #
#  and a far field chosen by hand, so with other absolute values, most of #
#  the difference comes from                                              #
#  the scarp: without the rock above the sea level, the peaks are about   #
#  90-130 mGal, or about 150 mGal with isostatic rebound. A wedge of      #
#  sediments up to 8 km thick changes the peaks by about 20 mGal or less. #
#  Peaks of about 150 mGal and minimums of about -140 mGal remain.        #
###########################################################################

import numpy as np
import os
import sys
import xarray as xr
import harmonica as hm
import multiprocessing #needed to run pymp in macOS
multiprocessing.set_start_method('fork') #needed to run pymp in macOS arm architectures
import pymp

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # post_processing folder (parent of seismic/), with functions/mandyocIO.py
from functions.mandyocIO import find_far_field, open_tapioca, write_zarr

model_path = os.getcwd() # Get local file
model_name = model_path.split('/')[-1]

###########################################################################
# Settings                                                                #
###########################################################################

alpha = 3.28e-5 #thermal expansion coefficient [1/oC]

#Observation level: flat and the same in all time steps, obs_height above the highest surface of the whole simulation
obs_height = 1.0e3 #m

#Far-field columns: reference density, sea level and zero of g_z
x_far_begin = None #m. None: found by find_far_field
x_far_end = None #m

water = True #fills the columns below the sea level with water, with Airy isostasy
rho_water = 1000.0 #kg/m3
rho_air = 1.0 #kg/m3

half_y_factor = 20.0 #half length of the prisms in the northing direction, in units of Lx: extends the 2D model

stride = 1 #uses one of each stride time steps

###########################################################################
# Functions                                                               #
###########################################################################

def get_rock(density_i, rho_eff, surface_i):
    '''
    Effective density of the rock, extended upwards from the last node inside the rock of each column: the values
    around the surface mix rock and air.
    '''
    rock = rho_eff.copy()
    for j in range(Nx):
        inside = np.where((z <= surface_i[j] - dz) & (density_i[:, j] >= 1200.0))[0]
        rock[inside[-1]+1:, j] = rock[inside[-1], j]
    return rock

def get_columns(rock, surface_i, z_water=None):
    '''Density of the cells: rock below the surface inside the cells, water up to z_water (if any) and air.'''
    fraction_rock = np.clip((surface_i[None, :] - z_bottom[:, None])/dz, 0.0, 1.0)
    if(z_water is None):
        fraction_water = np.zeros_like(fraction_rock)
    else:
        fraction_water = np.clip((np.minimum(z_top[:, None], z_water) - np.maximum(z_bottom[:, None], surface_i[None, :]))/dz, 0.0, 1.0)
    return fraction_rock*rock + fraction_water*rho_water + (1.0 - fraction_rock - fraction_water)*rho_air

def sink_columns(rock, surface_i, z_water):
    '''
    Airy isostasy of the water load: each column below z_water sinks by rho_water*depth/(rho_m - rho_water), where
    rho_m is the density of the rock that leaves the column at the base of the model, so its mass does not change.
    '''
    depth = np.maximum(z_water - surface_i, 0.0)
    shift = rho_water*depth/(rock[0] - rho_water)
    sunk = np.empty_like(rock)
    for j in range(Nx):
        sunk[:, j] = np.interp(z + shift[j], z, rock[:, j])
    return sunk, surface_i - shift

def cut_reference(reference, z_water):
    '''Reference density without mass above z_water: only air there, inside the cells.'''
    fraction_below = np.clip((z_water - z_bottom)/dz, 0.0, 1.0)[:, None]
    return fraction_below*reference + (1.0 - fraction_below)*rho_air

###########################################################################
# Reading the mesh and the surface                                       #
###########################################################################

#tapioca files: data (time, z, x), x from 0 to Lx and z from -Lz to 0 [m]
with open_tapioca(model_path, "density") as mesh:
    x = mesh.x.values.astype(float)
    z = mesh.z.values.astype(float)
    time_mesh = mesh.time.values.astype(float)
    step_mesh = mesh.step.values

#surface.zarr has its own x, with more points than the mesh
with open_tapioca(model_path, "surface") as surface_dataset:
    surface_x = surface_dataset.x.values.astype(float)
    surface_step = surface_dataset.step.values
    surface_all = surface_dataset.surface.values.astype(float)

if(not np.array_equal(surface_step, step_mesh)):
    raise ValueError("The steps of surface.zarr and density.zarr are different.")

Nx = x.size
Nz = z.size
Lx = x[-1] - x[0]
Lz = z[-1] - z[0]
dx = Lx/(Nx-1)
dz = Lz/(Nz-1)
z_bottom = z - dz/2
z_top = z + dz/2

print(
    "nx:", Nx, "\n",
    "nz:", Nz, "\n",
    "Lx:", Lx, "\n",
    "Lz:", Lz
)

idx_times = np.arange(0, time_mesh.size, stride)
time = time_mesh[idx_times]
step = step_mesh[idx_times]
n_times = idx_times.size

#Surface on the mesh x
surface = np.array([np.interp(x, surface_x, surface_all[i]) for i in idx_times])

###########################################################################
# Far-field columns and sea level                                         #
###########################################################################

if(x_far_begin is None or x_far_end is None):
    far_field = find_far_field(model_path)
    x_far_begin = far_field["x_begin"]
    x_far_end = far_field["x_end"]
    print(f"Far field found: crust change up to {far_field['crust_change']/1000:.1f} km, "
          f"surface change up to {far_field['surface_change']/1000:.1f} km, strain {far_field['strain']:.2f}")
    if(far_field["deformed"]):
        print("WARNING: the far field is deformed. Check it, or choose x_far_begin and x_far_end.")

far_columns = (x >= x_far_begin) & (x <= x_far_end)
if(not far_columns.any()):
    raise ValueError("No columns between x_far_begin and x_far_end.")

#Sea level: the mean surface of the far-field columns in the first time step
cond_sea = (surface_x >= x_far_begin) & (surface_x <= x_far_end)
sea_level = float(surface_all[0, cond_sea].mean())

print(f"Far-field columns between {x_far_begin/1000} and {x_far_end/1000} km")
print(f"Sea level: {sea_level} m. Water: {water}")

#Observation level above all the surfaces (surface_all has all the time steps, whatever the stride)
highest_surface = max(float(surface_all.max()), sea_level)
z_obs = highest_surface + obs_height
coordinates = (x, np.zeros_like(x), np.full_like(x, z_obs))
print(f"Highest surface: {highest_surface} m. z_obs: {z_obs} m")

#The surface is inside the mean density of its cell, so the cell can reach above it
if(z_obs < np.ceil((highest_surface - z_bottom[0])/dz)*dz + z_bottom[0]):
    print("WARNING: z_obs is inside the cell of the highest surface. Use obs_height of at least dz to avoid it.")

###########################################################################
# Prisms                                                                  #
###########################################################################

half_y = Lx*half_y_factor

X, Z = np.meshgrid(x, z)

#west, east, south, north, bottom, top
prisms = np.column_stack([
                        X.ravel() - dx/2,
                        X.ravel() + dx/2,
                        np.full(X.size, -half_y),
                        np.full(X.size, half_y),
                        Z.ravel() - dz/2,
                        Z.ravel() + dz/2,
                        ])

#The columns at the sides extend the model in x
prisms_left = np.column_stack([
                        np.full(Nz, x[0] - dx/2 - half_y),
                        np.full(Nz, x[0] - dx/2),
                        np.full(Nz, -half_y),
                        np.full(Nz, half_y),
                        z_bottom,
                        z_top,
                        ])
prisms_right = np.column_stack([
                        np.full(Nz, x[-1] + dx/2),
                        np.full(Nz, x[-1] + dx/2 + half_y),
                        np.full(Nz, -half_y),
                        np.full(Nz, half_y),
                        z_bottom,
                        z_top,
                        ])
prisms = np.vstack([prisms, prisms_left, prisms_right])

print(f"Number of prisms: {prisms.shape[0]}, observation points: {Nx}, time steps: {n_times}")

###########################################################################
# Forward modelling                                                       #
###########################################################################

#Compiling the numba function before the fork, so each process does not need to compile it again
hm.prism_gravity((0.0, 0.0, 1.0), [-1.0, 1.0, -1.0, 1.0, -2.0, -1.0], 1.0, field="g_z", parallel=False)

#We need shared pymp arrays to store data.
gz = pymp.shared.array((n_times, Nx), dtype=np.float64)
surface_sunk = pymp.shared.array((n_times, Nx), dtype=np.float64) #surface with the water load
gz[:] = np.nan

sys.stdout.flush() #otherwise, when the output goes to a file, each forked process writes the buffered text again

with pymp.Parallel() as p:
    #Opening the files inside the parallel region: each process has its own handles
    density = open_tapioca(model_path, "density", cache=False)["density"]
    temperature = open_tapioca(model_path, "temperature", cache=False)["temperature"]

    for it in p.range(0, n_times):
        i = idx_times[it]
        density_i = density.isel(time=i).values.astype(float)
        temperature_i = temperature.isel(time=i).values.astype(float)

        rho_eff = density_i*(1 - alpha*temperature_i) #effective density
        rock = get_rock(density_i, rho_eff, surface[it])

        columns_dry = get_columns(rock, surface[it])
        reference = np.median(columns_dry[:, far_columns], axis=1, keepdims=True) #reference density in each depth
        reference = cut_reference(reference, sea_level)

        if(water):
            rock_sunk, surface_sunk[it] = sink_columns(rock, surface[it], sea_level)
            columns = get_columns(rock_sunk, surface_sunk[it], sea_level)
        else:
            surface_sunk[it] = surface[it]
            columns = columns_dry

        drho = columns - reference #density contrast
        density_contrast = np.concatenate([drho.ravel(), drho[:, 0], drho[:, -1]]) #with the columns that extend the model

        #parallel=False: the time steps are already split between the pymp processes
        gz_i = hm.prism_gravity(coordinates, prisms, density_contrast, field="g_z", parallel=False)
        gz[it] = gz_i - gz_i[far_columns].mean() #the far field is the zero of g_z

        p.print(f"Thread {p.thread_num}: time {time[it]:.2f} Myr, step {step[it]} ({it+1}/{n_times})")

if(np.isnan(gz).any()):
    raise ValueError("g_z has NaN values: a time step failed.")

###########################################################################
# Writing the dataset                                                     #
###########################################################################

ds = xr.Dataset(
    {
        "gz": (["time", "x"], np.array(gz), {"long_name": "downward component of gravity", "units": "mGal"}),
        "step": (["time"], step),
        "surface": (["time", "x"], surface, {"long_name": "surface of the model on the mesh x", "units": "m"}),
        "surface_sunk": (["time", "x"], np.array(surface_sunk), {"long_name": "surface with the water load", "units": "m"}),
    },
    coords={
        "time": ("time", time, {"units": "Myr"}),
        "x": ("x", x, {"units": "m"}),
    },
    attrs={
        "model_name": model_name,
        "sea_level": sea_level,
        "x_far_begin": x_far_begin,
        "x_far_end": x_far_end,
        "water": int(water),
        "rho_water": rho_water,
        "obs_height": obs_height,
        "z_obs": z_obs,
        "alpha": alpha,
        "half_y": half_y,
    },
)

write_zarr(ds, f"{model_path}/_gz_evolution.zarr")

print(f"gz min/max: {np.min(gz):.2f}/{np.max(gz):.2f} mGal")
print("_gz_evolution.zarr written")
