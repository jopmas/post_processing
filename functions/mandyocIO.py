"""
Functions to plot the outputs of Mandyoc converted to NetCDF by tapioca (meshes2netcdf.jl and particles2netcdf.jl)
and then to Zarr by nc2zarr.py (or written as Zarr by Mandyoc), used by the scripts and notebooks of post_processing.
"""
import fnmatch
import glob
import io
import os
import re
import zipfile
from xml.etree import ElementTree

import numpy as np
import xarray as xr
from matplotlib.colors import is_color_like
from scipy.ndimage import binary_dilation
from scipy.interpolate import interp1d

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.ticker import FormatStrFormatter


#Colors of the lithologies
cr = 255.
COLOR_AIR = (1., 1., 1.)
COLOR_WATER = 'xkcd:light blue'
COLOR_SED = (241./cr, 184./cr, 68./cr) #sediments
COLOR_DEC = (137./cr, 81./cr, 151./cr) #decolement
COLOR_BAS = 'xkcd:dark grey blue' #basaltic (oceanic) crust
COLOR_UC = (228./cr, 156./cr, 124./cr) #upper crust
COLOR_LC = (240./cr, 209./cr, 188./cr) #lower crust
COLOR_LIT = (155./cr, 194./cr, 155./cr) #lithospheric mantle
COLOR_MLIT_UC = (180./cr, 194./cr, 162./cr) #lithospheric mantle of the upper craton
COLOR_MLIT_LC = (155./cr, 194./cr, 155./cr) #lithospheric mantle of the lower craton
COLOR_AST = (207./cr, 226./cr, 205./cr) #asthenosphere

#Color of each Mandyoc layer code (order of the layers in interfaces.txt, 0 = bottom layer) of the model types
LITHOLOGY_COLORS = {
    #asthenosphere, lower craton, upper craton, lithospheric mantle, lower crust 1, seed, lower crust 2, upper crust, decolement, sediments, air
    'double_keel': [COLOR_AST, COLOR_MLIT_LC, COLOR_MLIT_UC, COLOR_LIT, COLOR_LC, COLOR_LC, COLOR_LC, COLOR_UC, COLOR_DEC, COLOR_SED, COLOR_AIR],
    #asthenosphere, lithospheric mantle, seed, lithospheric mantle, lower crust, upper crust, air
    'rifting': [COLOR_AST, COLOR_LIT, COLOR_LIT, COLOR_LIT, COLOR_LC, COLOR_UC, COLOR_AIR],
    #asthenosphere, lithospheric mantle (3 layers), lower crust, upper crust, basaltic crust, air
    'accordion': [COLOR_AST, COLOR_LIT, COLOR_LIT, COLOR_LIT, COLOR_LC, COLOR_UC, COLOR_BAS, COLOR_AIR],
    #asthenosphere, lower craton, upper craton, lithospheric mantle, seed, lower crust, upper crust, decolement, sediments, air
    'svg_accordion': [COLOR_AST, COLOR_MLIT_LC, COLOR_MLIT_UC, COLOR_LIT, COLOR_LC, COLOR_LC, COLOR_UC, COLOR_DEC, COLOR_SED, COLOR_AIR],
}

#Model type of LITHOLOGY_COLORS from the number of layers (lithology codes), used by lithology_colors='auto'
#for scenarios without the names of the layers (infos_*.txt)
MODEL_FROM_NUMBER_OF_LAYERS = {11: 'double_keel', 7: 'rifting', 8: 'accordion', 10: 'svg_accordion'}

#Color of a layer from its name, used by lithology_colors='auto': the first keyword found in the name gives the color.
#The other names (e.g. weak_seed, mobile_belt) get their color from the density, see _color_from_density.
LAYER_NAME_COLORS = [('air', COLOR_AIR),
                     ('water', COLOR_WATER),
                     ('asthenosphere', COLOR_AST),
                     ('lower_craton', COLOR_MLIT_LC),
                     ('upper_craton', COLOR_MLIT_UC),
                     ('lithospher', COLOR_LIT),
                     ('oceanic_crust', COLOR_BAS),
                     ('basalt', COLOR_BAS),
                     ('lower_crust', COLOR_LC),
                     ('upper_crust', COLOR_UC),
                     ('decol', COLOR_DEC),
                     ('sediment', COLOR_SED),
                     ('basin', COLOR_SED)]

def _color_from_density(rho):
    '''Color of a layer from its density [kg/m3].'''
    if(rho < 1200.0):
        return COLOR_AIR
    if(rho < 2750.0):
        return COLOR_UC
    if(rho < 2850.0):
        return COLOR_LC
    if(rho < 3000.0):
        return COLOR_BAS
    if(rho < 3350.0):
        return COLOR_LIT
    return COLOR_AST

def _color_from_layer(name, rho):
    '''Color of a layer from its name (LAYER_NAME_COLORS) or, for the other names, from its density.'''
    for keyword, color in LAYER_NAME_COLORS:
        if keyword in name.lower():
            return color
    return _color_from_density(rho)

def _read_scenario_text(model_path, pattern):
    '''Text of the first file of the scenario matching pattern, in its folder, in its inputs_*.zip or in <model>.zip. None if there is none.'''
    for filename in sorted(glob.glob(os.path.join(glob.escape(model_path), pattern))):
        if(os.path.basename(filename).startswith('infos_track_')): #written by track_particles_nc_*.py, without the layers
            continue
        with open(filename) as file:
            return file.read()

    model_name = os.path.basename(os.path.normpath(os.path.abspath(model_path)))
    zip_filenames = sorted(glob.glob(os.path.join(glob.escape(model_path), 'inputs_*.zip')))
    zip_filenames += glob.glob(os.path.join(glob.escape(model_path), f'{glob.escape(model_name)}.zip'))
    for zip_filename in zip_filenames:
        try:
            with zipfile.ZipFile(zip_filename) as zip_file:
                for name in sorted(zip_file.namelist()):
                    if fnmatch.fnmatch(os.path.basename(name), pattern) and not os.path.basename(name).startswith('infos_track_'):
                        return zip_file.read(name).decode()
        except zipfile.BadZipFile: #e.g. a zip that is still being downloaded
            print(f"WARNING: {zip_filename} is not a complete zip file and was ignored.")

    return None

def _read_layers_from_infos(model_path):
    '''
    (name, density) of the layers (0 = bottom layer) from infos_*.txt, written by tapioca. Empty if there is no file.
    A line with a range of codes (e.g. "6-75: sediments (wet_quartz): 70 layers ... rho = 2400.0 kg/m3", the layers
    deposited by Mandyoc) gives one entry per code.
    '''
    text = _read_scenario_text(model_path, 'infos_*.txt')
    if(text is None):
        return []
    lines = re.findall(r'^\s*(\d+)(?:-(\d+))?: (.+?) \(\S+\): .*rho = (\S+) kg/m3', text, flags=re.MULTILINE)
    layers = []
    for first, last, name, rho in lines:
        layers += [(name, float(rho))] * (int(last or first) - int(first) + 1)
    return layers

def get_layer_codes(model_path):
    '''
    Mandyoc layer codes of the layers (variables *_code of plot_PTT_frames_dk.py and plot_PTT_frames_rft.py) from the
    names of the layers in infos_*.txt.

    Parameters
    ----------
    model_path: str
        Path to the scenario directory.

    Returns
    -------
    codes: dict or None
        {'asthenosphere': code, 'lower_craton': code, ..., 'air': code}. A layer that is not in the model has code -1
        (no particle has it). lower_crust1 and lower_crust2 (mantle_lithosphere1 and mantle_lithosphere2) are the bottom
        and top lower crust (lithospheric mantle) layers, the same code if there is only one. None if there is no
        infos_*.txt.
    '''
    layers = _read_layers_from_infos(model_path)
    if(len(layers) == 0):
        return None

    names = [name for name, rho in layers]
    def codes_of(name):
        return [code for code, layer_name in enumerate(names) if layer_name == name] or [-1]

    return {'asthenosphere': codes_of('asthenosphere')[0],
            'lower_craton': codes_of('lower_cratonic_lithospheric_mantle')[0],
            'upper_craton': codes_of('upper_cratonic_lithospheric_mantle')[0],
            'mantle_lithosphere': codes_of('lithospheric_mantle')[0],
            'mantle_lithosphere1': codes_of('lithospheric_mantle')[0],
            'mantle_lithosphere2': codes_of('lithospheric_mantle')[-1],
            'seed': codes_of('weak_seed')[0],
            'lower_crust': codes_of('lower_crust')[0],
            'lower_crust1': codes_of('lower_crust')[0],
            'lower_crust2': codes_of('lower_crust')[-1],
            'upper_crust': codes_of('upper_crust')[0],
            'decolement': codes_of('decolement')[0],
            'sediments': codes_of('sediments')[0],
            'air': len(names) - 1} #the air is the top layer

def _rifting_layer_codes(layer_codes=None):
    '''
    Codes (asthenosphere, mantle lithosphere 1, seed, mantle lithosphere 2, lower crust, upper crust) used by the
    functions that plot the tracked particles of rifting models: from layer_codes (see get_layer_codes) or, if it is
    None, the codes of the rifting models with 7 layers.
    '''
    if(layer_codes is None):
        return 0, 1, 2, 3, 4, 5
    return (layer_codes['asthenosphere'], layer_codes['mantle_lithosphere1'], layer_codes['seed'],
            layer_codes['mantle_lithosphere2'], layer_codes['lower_crust'], layer_codes['upper_crust'])

def _velocity_from_input_velocity(model_path):
    '''
    Rate of the imposed velocity [cm/yr] from input_velocity_0.txt of Mandyoc (vx, vz of each node, x varying first, from
    the bottom) and nx, nz of param.txt. None if there are no files. The imposed velocity is the constant vx of each side
    (the most frequent nonzero value, the rest is the return flow; 0 if no value repeats), and the rate is the sum of the
    left and right sides (e.g. symmetric 0.5 + 0.5 cm/yr = 1 cm/yr).
    '''
    velocity_text = _read_scenario_text(model_path, 'input_velocity_0.txt')
    param_text = _read_scenario_text(model_path, 'param.txt')
    if(velocity_text is None or param_text is None):
        return None

    nx = int(re.search(r'^\s*nx\s*=\s*(\d+)', param_text, flags=re.MULTILINE).group(1))
    nz = int(re.search(r'^\s*nz\s*=\s*(\d+)', param_text, flags=re.MULTILINE).group(1))
    seconds_per_year = 365.25 * 24.0 * 3600.0
    vx = np.loadtxt(io.StringIO(velocity_text), comments='#')[0::2].reshape(nz, nx) * seconds_per_year * 100.0 #cm/yr

    def imposed(side):
        side = np.round(side, 6)
        side = side[side != 0.0]
        if(side.size == 0):
            return 0.0
        values, counts = np.unique(np.abs(side), return_counts=True)
        return values[np.argmax(counts)] if counts.max() > 1 else 0.0

    return float(imposed(vx[:, 0]) + imposed(vx[:, -1]))

def get_velocity(model_path):
    '''
    Rate of the imposed (initial) velocity of the model.

    Parameters
    ----------
    model_path: str
        Path to the scenario directory.

    Returns
    -------
    v: float or None
        Velocity [cm/yr] from "initial velocity" in infos_*.txt or, without it, from input_velocity_0.txt
        (see _velocity_from_input_velocity). None if the model has none of them. Files are read from the scenario
        directory or from its inputs_*.zip.
    '''
    text = _read_scenario_text(model_path, 'infos_*.txt')
    if(text is not None):
        match = re.search(r'initial velocity: (\S+) cm/yr', text)
        if(match):
            return float(match.group(1))

    return _velocity_from_input_velocity(model_path)

def get_lithosphere_thickness(model_path):
    '''
    Thickness of the lithosphere (crust and lithospheric mantle) of the model, used by the functions that plot the
    tracked particles colored by their initial depth (h_lithosphere).

    Parameters
    ----------
    model_path: str
        Path to the scenario directory.

    Returns
    -------
    h_lithosphere: float or None
        Thickness [m] from "lithosphere: ... km" in infos_*.txt (tapioca), read from the scenario directory or from its
        inputs_*.zip. None if there is no infos_*.txt or it has no thickness of the lithosphere.
    '''
    text = _read_scenario_text(model_path, 'infos_*.txt')
    if(text is not None):
        match = re.search(r'^\s*lithosphere:\s*(\S+)\s*km', text, flags=re.MULTILINE)
        if(match):
            return float(match.group(1))*1.0e3

    return None

def _read_colors_from_svg(model_path):
    '''{name of the layer: fill color} of the shapes of the SVG of the scenario (inkscape:label, or the id). Empty if there is no SVG.'''
    text = _read_scenario_text(model_path, '*.svg')
    if(text is None):
        return {}

    colors = {}
    for element in ElementTree.fromstring(text).iter():
        match = re.search(r'(?:^|;)\s*fill:\s*([^;]+)', element.get('style', ''))
        fill = match.group(1).strip() if match else element.get('fill')
        name = element.get('{http://www.inkscape.org/namespaces/inkscape}label') or element.get('id')
        if(name is not None and fill is not None and is_color_like(fill)):
            colors.setdefault(name, fill)

    return colors

def _read_densities_from_interfaces(model_path):
    '''Density of the layers (0 = bottom layer) from interfaces.txt. Empty if there is no file.'''
    text = _read_scenario_text(model_path, 'interfaces.txt')
    if(text is None):
        return []
    line = re.search(r'^rho\s+(.*)$', text, flags=re.MULTILINE)
    return [float(rho) for rho in line.group(1).split()] if line else []

def _colors_from_density_mesh(model_path, number_of_layers):
    '''
    Approximate colors of the layer codes from lithology.zarr and density.zarr at the first step of density.zarr, for scenarios without the
    input files. The density of a layer is its most frequent value out of the air, because the cells at the contacts
    between the layers are mixed. Layers with the same density get the same color and a layer not seen in the mesh of
    density.zarr gets the upper crust color. The top layer is the air. Empty if there is no density.zarr.
    '''
    if(not tapioca_exists(model_path, "density")):
        return []

    with open_tapioca(model_path, "lithology") as lithology_dataset, open_tapioca(model_path, "density") as density_dataset:
        density = density_dataset.density.isel(time=0)
        first_step = np.argmin(np.abs(lithology_dataset.step.values - density_dataset.step.values[0])) #the files can start at different steps
        lithology = lithology_dataset.lithology.isel(time=first_step).sel(x=density.x, z=density.z, method='nearest').values
        density = np.round(density.values)

    colors = []
    for code in range(number_of_layers-1):
        values, counts = np.unique(density[(lithology == code) & (density >= 1200.0)], return_counts=True) #without the cells with air
        colors.append(_color_from_density(values[np.argmax(counts)]) if values.size > 0 else COLOR_UC)

    return colors + [COLOR_AIR]

def _code_around_layer(lithology, code, air_code, thickness=3):
    '''Code of the layer that most surrounds the layer code (cells up to thickness cells away, without the air). None if there is none.'''
    layer = lithology == code
    around = binary_dilation(layer, iterations=thickness) & ~layer & (lithology != air_code)
    if(not np.any(around)):
        return None
    values, counts = np.unique(lithology[around], return_counts=True)
    return int(values[np.argmax(counts)])

#Roles of the layers (see get_layer_roles) and their colors
ROLES = ['asthenosphere', 'lithospheric mantle', 'lower crust', 'upper crust', 'basalt', 'sediments', 'water', 'air']
ROLE_COLORS = {'asthenosphere': COLOR_AST, 'lithospheric mantle': COLOR_LIT, 'lower crust': COLOR_LC,
               'upper crust': COLOR_UC, 'basalt': COLOR_BAS, 'sediments': COLOR_SED, 'water': COLOR_WATER,
               'air': COLOR_AIR}

#Colors of the deposited sediment layers (one Mandyoc code per time interval of the surface processes), used in
#cycle from the oldest code: yellow, brown, ochre and orange bands show the stratigraphy
SEDIMENT_COLORS = [(242./cr, 212./cr, 74./cr), (156./cr, 107./cr, 60./cr), (232./cr, 190./cr, 90./cr),
                   (214./cr, 140./cr, 64./cr)]

#Role of a layer from its name in infos_*.txt: the first keyword found in the name gives the role
LAYER_NAME_ROLES = [('air', 'air'), ('water', 'water'), ('sediment', 'sediments'), ('basin', 'sediments'),
                    ('basalt', 'basalt'), ('oceanic_crust', 'basalt'), ('magma', 'basalt'),
                    ('asthenosphere', 'asthenosphere'), ('lithospher', 'lithospheric mantle'),
                    ('craton', 'lithospheric mantle'), ('lower_crust', 'lower crust'),
                    ('upper_crust', 'upper crust'), ('decol', 'upper crust')]

def _read_sediment_codes(model_path):
    '''
    Layer codes of the sediments from SP_vc.txt of Mandyoc (time, code, ... per line) or, without it, from
    sediment_layers.txt of tapioca (first line: number of layers and first code; then time, code per line). Empty if
    there is no file.
    '''
    text = _read_scenario_text(model_path, 'SP_vc.txt')
    if(text is None):
        text = _read_scenario_text(model_path, 'sediment_layers.txt')
    if(text is None):
        return set()
    return {int(float(line.split()[1])) for line in text.splitlines() if len(line.split()) > 1}

def layer_roles(densities, names=(), sediment_codes=()):
    '''
    Role of each Mandyoc layer code, from the names of the layers or, without them, from the densities.

    Parameters
    ----------
    densities: list
        Density of each layer [kg/m3] (order of interfaces.txt, 0 = bottom layer).

    names: list
        Names of the layers (infos_*.txt). A name with a keyword of LAYER_NAME_ROLES gives the role.

    sediment_codes: set
        Codes of the sediments (SP_vc.txt or sediment_layers.txt).

    Returns
    -------
    roles: dict
        {role: [codes]}, with the roles of ROLES. Without a name, the role is, in this order: sediments for the
        codes of sediment_codes; air below 500 kg/m3, water below 1200, sediments below 2550, mantle from 3200
        (code 0 is the asthenosphere), lower crust from 2750 or, above an upper crust layer, basalt (extracted magma
        sits on top of the crust); upper crust otherwise.
    '''
    roles, above_upper_crust = {}, False
    for code, rho in enumerate(densities):
        name = names[code].lower() if code < len(names) else ''
        role = next((r for keyword, r in LAYER_NAME_ROLES if keyword in name), None)
        if(role is None and code in sediment_codes):
            role = 'sediments'
        if(role is None):
            if(rho < 500.0):
                role = 'air'
            elif(rho < 1200.0):
                role = 'water'
            elif(rho < 2550.0):
                role = 'sediments'
            elif(rho >= 3200.0):
                role = 'asthenosphere' if code == 0 else 'lithospheric mantle'
            elif(rho >= 2750.0):
                role = 'basalt' if above_upper_crust else 'lower crust'
            else:
                role = 'upper crust'
        above_upper_crust |= (role == 'upper crust')
        roles.setdefault(role, []).append(code)
    return roles

def get_layer_roles(model_path):
    '''
    Role of each Mandyoc layer code of the scenario (asthenosphere, lithospheric mantle, lower crust, upper crust,
    basalt, sediments, water, air), from the names of the layers in infos_*.txt, the sediment codes in SP_vc.txt (or
    sediment_layers.txt) and the densities in interfaces.txt (see layer_roles).

    Parameters
    ----------
    model_path: str
        Path to the scenario directory.

    Returns
    -------
    roles: dict
        {role: [codes]}.
    '''
    densities = _read_densities_from_interfaces(model_path)
    layers = _read_layers_from_infos(model_path)
    names = [name for name, rho in layers] if len(layers) == len(densities) else []
    return layer_roles(densities, names, _read_sediment_codes(model_path))

def _auto_lithology_colors(model_path, lithology=None):
    '''Colors of the layer codes from the names of the layers (LAYER_NAME_COLORS for the crust and mantle, colors of the SVG or LAYER_NAME_COLORS for the others), the number of layers, the densities in interfaces.txt or in density.zarr, in this order.
    lithology: layer codes of the first step (z, x), instead of lithology.zarr (e.g. read from the .txt files of Mandyoc).'''
    if(lithology is None):
        with open_tapioca(model_path, "lithology") as dataset:
            lithology = dataset.lithology.isel(time=0).values
    lithology = np.asarray(lithology)
    number_of_layers = int(lithology.max()) + 1

    layers = _read_layers_from_infos(model_path)
    if(len(layers) == number_of_layers):
        roles = layer_roles([rho for name, rho in layers], [name for name, rho in layers], _read_sediment_codes(model_path))
        role_of_code = {code: role for role, codes in roles.items() for code in codes}
        #Crust and mantle: the standard colors of the group (LAYER_NAME_COLORS); the other layers (basalt, decolement,
        #water, ...): the color of their shape in the SVG of the scenario or, without it, LAYER_NAME_COLORS
        svg_colors = _read_colors_from_svg(model_path)
        standard = ('asthenosphere', 'lithospheric mantle', 'lower crust', 'upper crust')
        colors = [_color_from_layer(name, rho) if role_of_code.get(code) in standard
                  else svg_colors.get(name, _color_from_layer(name, rho))
                  for code, (name, rho) in enumerate(layers)]
        #The weak seed gets the color of the layer around it
        for code, (name, rho) in enumerate(layers):
            if('seed' in name.lower()):
                code_around = _code_around_layer(lithology, code, number_of_layers-1)
                colors[code] = colors[code_around] if code_around is not None else _color_from_layer(name, rho)
        #The deposited sediment layers (one code per time interval) get bands of SEDIMENT_COLORS, as below
        sediment_codes = roles.get('sediments', [])
        if(len(sediment_codes) > 1):
            for k, code in enumerate(sorted(sediment_codes)):
                colors[code] = SEDIMENT_COLORS[k % len(SEDIMENT_COLORS)]
        return colors

    #Scenarios with surface processes (sediments) or a water layer: colors from the roles of the layers. The other
    #scenarios keep the colors from the number of layers or from the densities below.
    densities = _read_densities_from_interfaces(model_path)
    has_water = any(500.0 <= rho < 1200.0 for rho in densities)
    if(len(densities) >= number_of_layers and (has_water or len(_read_sediment_codes(model_path)) > 0)):
        roles = get_layer_roles(model_path)
        role_of_code = {code: role for role, codes in roles.items() for code in codes}
        colors = [ROLE_COLORS[role_of_code[code]] for code in range(len(densities))]
        for k, code in enumerate(sorted(roles.get('sediments', []))): #bands of SEDIMENT_COLORS
            colors[code] = SEDIMENT_COLORS[k % len(SEDIMENT_COLORS)]
        return colors

    if(number_of_layers in MODEL_FROM_NUMBER_OF_LAYERS):
        return LITHOLOGY_COLORS[MODEL_FROM_NUMBER_OF_LAYERS[number_of_layers]]

    if(len(densities) == number_of_layers):
        return [_color_from_density(rho) for rho in densities]

    colors = _colors_from_density_mesh(model_path, number_of_layers)
    if(len(colors) == number_of_layers):
        print(f"WARNING: no infos_*.txt or interfaces.txt with {number_of_layers} layers in {model_path} or in its "
              f"inputs_*.zip or <model>.zip. Approximate colors from density.zarr: layers with similar densities get the same "
              f"color. Copy infos_*.txt and the SVG to the scenario directory for the exact colors.")
        return colors

    raise ValueError(f"lithology_colors='auto': no infos_*.txt, interfaces.txt or density.zarr with {number_of_layers} "
                     f"layers in {model_path} or in its inputs_*.zip. Choose one of {list(LITHOLOGY_COLORS)} or give a "
                     f"list with {number_of_layers} colors.")

def get_lithology_colors(model_path, lithology_colors='auto', lithology=None):
    '''
    Colors of the Mandyoc layer codes (order of the layers in interfaces.txt, 0 = bottom layer).

    Parameters
    ----------
    model_path: str
        Path to the scenario directory (with lithology.zarr, used by lithology_colors='auto').

    lithology_colors: str or list
        A key of LITHOLOGY_COLORS ('double_keel', 'rifting', 'accordion', 'svg_accordion'), a list with one color per
        code, or 'auto': any number of layers, with the colors from, in this order, the names of the layers in
        infos_*.txt (LAYER_NAME_COLORS for the crust and mantle; for the other layers the colors of the shapes with
        these names in the SVG of the scenario or, without them, LAYER_NAME_COLORS, or the density for the other
        names; a weak seed gets the color of the layer around it), the number of layers in lithology.zarr
        (MODEL_FROM_NUMBER_OF_LAYERS), the densities in interfaces.txt or, approximately, the densities in density.zarr.
        infos_*.txt, the SVG and interfaces.txt are read from the scenario directory, its inputs_*.zip or <model>.zip.

    lithology: array_like or None
        Layer codes of the first step (z, x) for lithology_colors='auto', instead of lithology.zarr (e.g. read from the
        .txt files of Mandyoc while the scenario runs, see plot_evol_txt.py).

    Returns
    -------
    colors: list
        One color per layer code.
    '''
    if(isinstance(lithology_colors, str) and lithology_colors == 'auto'):
        return _auto_lithology_colors(model_path, lithology)

    if(isinstance(lithology_colors, str)):
        return LITHOLOGY_COLORS[lithology_colors]

    return list(lithology_colors)

def _legend_colors(colors):
    '''Colors of the lithology legend from top to bottom: the different colors of the layers, without the air (last code).'''
    legend = []
    for color in colors[-2::-1]:
        if color not in legend:
            legend.append(color)
    return legend


def plot_lithology_legend(ax, colors, vmin=-0.5, vmax=0.7, alpha=0.2, position=(0.98, 0.08), loc='lower right',
                          width=0.74, height=0.66, fsize=10):
    '''
    Plot the lithology/strain legend box as an inset of ax. The size of the box is fixed in inches, so it is
    the same whatever the size of the figure (the default is the size of the box in the frames of
    plot_PTT_frames_dk.py). Only the position is relative to ax.

    Parameters
    ----------
    ax: `~matplotlib.axes.Axes`
        Axis where the lithology is plotted.

    colors: list
        Lithology colors from top to bottom (e.g. [upper crust, lower crust, lithospheric mantle, asthenosphere]).

    vmin, vmax: float
        Limits of the log10(strain) shading. Must be the same used to plot the strain.

    alpha: float
        Alpha transparency of the strain shading. Must be the same used to plot the strain.

    position: tuple
        (x, y) of the corner of the box given by loc, in fraction of ax.

    loc: str
        Corner of the box placed in position (e.g. 'lower right', 'lower left', 'upper right').

    width, height: float
        Size of the box [inches].

    fsize: int
        Font size of the label and ticks.

    Returns
    -------
    bv1: `~matplotlib.axes.Axes`
        Axis of the legend box.
    '''

    bv1 = inset_axes(ax,
                     width=width, #inches
                     height=height, #inches
                     loc=loc,
                     bbox_to_anchor=position,
                     bbox_transform=ax.transAxes,
                     borderpad=0
                     )

    #lithology bands (first color on top)
    nbands = len(colors)
    bands = np.repeat(np.arange(nbands), 25)[:, None] * np.ones((1, 10))
    bv1.imshow(bands, extent=[vmin, vmax, 0, 1.5], cmap=ListedColormap(colors), vmin=-0.5, vmax=nbands-0.5, aspect='auto')

    #strain shading
    xA = np.linspace(vmin, vmax, 10)
    bv1.imshow(np.tile(xA, (100, 1)), extent=[vmin, vmax, 0, 1.5], zorder=100, alpha=alpha, cmap='Greys', vmin=vmin, vmax=vmax, aspect='auto')

    bv1.set_xlabel(r"log$(\varepsilon_{II})$", size=fsize)
    bv1.tick_params(axis='x', which='major', labelsize=fsize)
    bv1.set_xticks(np.linspace(vmin, vmax, 3))
    bv1.set_yticks([])
    bv1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    return bv1

def plot_strain_legend(ax, vmin=-0.5, vmax=0.9, alpha=0.2, position=(0.98, 0.2), loc='lower right',
                       width=1.0, height=0.12, fsize=10):
    '''
    Plot the legend of the strain shading as an inset of ax: a bar with the log10(strain) shading over white. The size
    of the bar is fixed in inches, so it is the same whatever the size of the figure. Only the position is relative to
    ax.

    Parameters
    ----------
    ax: `~matplotlib.axes.Axes`
        Axis where the lithology is plotted.

    vmin, vmax: float
        Limits of the log10(strain) shading. Must be the same used to plot the strain.

    alpha: float
        Alpha transparency of the strain shading. Must be the same used to plot the strain.

    position: tuple
        (x, y) of the corner of the bar given by loc, in fraction of ax.

    loc: str
        Corner of the bar placed in position (e.g. 'lower right', 'lower left', 'upper right').

    width, height: float
        Size of the bar [inches].

    fsize: int
        Font size of the label and ticks.

    Returns
    -------
    bar: `~matplotlib.axes.Axes`
        Axis of the bar.
    '''
    bar = inset_axes(ax, width=width, height=height, loc=loc, bbox_to_anchor=position, bbox_transform=ax.transAxes,
                     borderpad=0)
    bar.set_facecolor('white')
    shading = np.linspace(vmin, vmax, 100)
    bar.imshow(shading[None, :], extent=[vmin, vmax, 0, 1], alpha=alpha, cmap='Greys', vmin=vmin, vmax=vmax, aspect='auto')
    bar.set_xlabel(r"log$(\varepsilon_{II})$", size=fsize, labelpad=1)
    bar.tick_params(axis='x', which='major', labelsize=fsize, pad=1)
    bar.set_xticks(np.linspace(vmin, vmax, 3))
    bar.set_yticks([])
    bar.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    return bar

#Layers (name, rheology, title in the legend) of the scenarios of the double_keel scripts (generate_input_files_db_*.py),
#whose infos_*.txt has no list of the layers (order of LITHOLOGY_COLORS['double_keel'])
DOUBLE_KEEL_LAYERS = [('asthenosphere', 'wet_olivine', 'Asthenosphere'),
                      ('lower_cratonic_lithospheric_mantle', 'dry_olivine', 'Lower cratonic lith. mantle'),
                      ('upper_cratonic_lithospheric_mantle', 'dry_olivine', 'Upper cratonic lith. mantle'),
                      ('lithospheric_mantle', 'dry_olivine', 'Non-cratonic lith. mantle'),
                      ('lower_crust', 'wet_quartz', 'Lower crust'),
                      ('weak_seed', 'wet_quartz', 'Weak seed'),
                      ('lower_crust', 'wet_quartz', 'Lower crust'),
                      ('upper_crust', 'wet_quartz', 'Upper crust'),
                      ('decolement', 'wet_quartz', 'Decolement'),
                      ('sediments', 'wet_quartz', 'Sediments'),
                      ('air', 'air', 'Sticky air')]

def _double_keel_layers_properties(model_path):
    '''
    (name, rheology, C, density) of the layers (0 = bottom layer) of the scenarios of the double_keel scripts:
    DOUBLE_KEEL_LAYERS with C and rho of interfaces.txt. Empty for the other scenarios.
    '''
    text = _read_scenario_text(model_path, 'infos_*.txt')
    C = _read_interfaces_parameter(model_path, 'C')
    rho = _read_interfaces_parameter(model_path, 'rho')
    if(text is None or 'Double Cratonic Keel' not in text or not len(C) == len(rho) == len(DOUBLE_KEEL_LAYERS)):
        return []
    return [(name, rheology, C_i, rho_i) for (name, rheology, title), C_i, rho_i in zip(DOUBLE_KEEL_LAYERS, C, rho)]

def _read_layers_properties_from_infos(model_path):
    '''
    (name, rheology, C, density) of the layers (0 = bottom layer) from infos_*.txt, written by tapioca. Empty if there
    is no file. A line with a range of codes (the layers deposited by Mandyoc) gives one entry per code.
    '''
    text = _read_scenario_text(model_path, 'infos_*.txt')
    if(text is None):
        return []
    layers = []
    for first, last, name, rheology, rest in re.findall(r'^\s*(\d+)(?:-(\d+))?: (.+?) \((\S+)\): (.*)$', text, flags=re.MULTILINE):
        C = re.search(r'\bC = (\S+?),', rest)
        rho = re.search(r'\brho = (\S+) kg/m3', rest)
        if(rho is None):
            continue
        layers += [(name, rheology, float(C.group(1)) if C else None, float(rho.group(1)))] * (int(last or first) - int(first) + 1)
    return layers

def _read_titles_from_svg(model_path):
    '''{name of the layer: title} of the shapes of the SVG of the scenario (inkscape:label, or the id, and <title>). Empty if there is no SVG.'''
    text = _read_scenario_text(model_path, '*.svg')
    if(text is None):
        return {}

    titles = {}
    for element in ElementTree.fromstring(text).iter():
        name = element.get('{http://www.inkscape.org/namespaces/inkscape}label') or element.get('id')
        title = element.find('{http://www.w3.org/2000/svg}title')
        if(name is not None and title is not None and title.text and title.text.strip()):
            titles.setdefault(name, title.text.strip())

    return titles

def _read_interfaces_parameter(model_path, key):
    '''Values of the parameter key (e.g. C, rho) of the layers (0 = bottom layer) from interfaces.txt. Empty if there is no file.'''
    text = _read_scenario_text(model_path, 'interfaces.txt')
    if(text is None):
        return []
    line = re.search(rf'^{key}\s+(.*)$', text, flags=re.MULTILINE)
    return [float(value) for value in line.group(1).split()] if line else []

def get_layers_legend(model_path, colors, thickness=True, lithology=None):
    '''
    Legend entries of the layers of the scenario, as in the numerical setup of tapioca (numerical_setup.png): title,
    scale factor and rheology, density and thickness of each layer, from top to bottom.

    The layers are grouped by name (infos_*.txt) or, without infos_*.txt, by role (get_layer_roles). The titles are the
    titles of the shapes in the SVG of the scenario (or the names). The weak seed is not in the legend. The thickness h
    is measured in the first step of lithology.zarr: bodies that do not reach both sides of the domain (e.g. a basin):
    maximum thickness; bottom layer (asthenosphere): range of thickness along x; other layers: most common thickness
    along x. The sediments deposited by Mandyoc (several codes) get COLOR_SED. The basalt layers (extracted magma, see
    get_layer_roles) are in the legend even with zero thickness in the first step.

    Parameters
    ----------
    model_path: str
        Path to the scenario directory (lithology.zarr, infos_*.txt, the SVG and interfaces.txt, these three also in its
        inputs_*.zip or <model>.zip).

    colors: list
        One color per layer code (get_lithology_colors).

    thickness: bool
        Add the thickness h as the last line of each entry (True) or only the title, scale factor and rheology and
        density (False, e.g. in the frames of the videos, where the layers change their thickness).

    lithology: :class:`xarray.DataArray` or None
        Layer codes of the first step (z, x), with the coordinate z [m], instead of lithology.zarr (e.g. read from the
        .txt files of Mandyoc while the scenario runs, see plot_evol_txt.py).

    Returns
    -------
    handles: list
        `~matplotlib.patches.Patch` of the layers, from top to bottom, with the properties as labels.
    '''
    from matplotlib.patches import Patch

    if(lithology is None):
        with open_tapioca(model_path, "lithology") as dataset:
            lithology = dataset.lithology.isel(time=0).load()
    dz = float(abs(lithology.z.values[1] - lithology.z.values[0])) / 1.0e3 #km
    lithology = lithology.values
    number_of_codes = len(colors)

    roles = get_layer_roles(model_path)
    sediment_codes = set(roles.get('sediments', []))
    basalt_codes = set(roles.get('basalt', [])) #extracted magma: zero thickness in the first step
    layers = _read_layers_properties_from_infos(model_path)
    titles = _read_titles_from_svg(model_path)
    if(len(layers) == 0): #infos_*.txt without the list of the layers
        layers = _double_keel_layers_properties(model_path)
        if(len(layers) > 0):
            titles = {name: title for name, rheology, title in DOUBLE_KEEL_LAYERS}
    if(len(layers) == number_of_codes):
        groups = {} #name: codes
        for code, (name, rheology, C, rho) in enumerate(layers):
            if('seed' not in name.lower()):
                groups.setdefault(name, []).append(code)
        def properties(name, codes):
            name, rheology, C, rho = layers[codes[-1]]
            title = titles.get(name, name.replace('_', ' ').capitalize())
            scale = f"{C:g} x {rheology.replace('_', ' ')}" if C is not None else rheology.replace('_', ' ')
            return title, scale, rho
    else:
        roles = get_layer_roles(model_path)
        C_values = _read_interfaces_parameter(model_path, 'C')
        densities = _read_interfaces_parameter(model_path, 'rho')
        groups = {role: roles[role] for role in ROLES if role in roles}
        def properties(role, codes):
            C = [C_values[code] for code in codes if code < len(C_values)]
            rho = [densities[code] for code in codes if code < len(densities)]
            scale = f"C = {C[-1]:g}" if len(set(C)) == 1 else (f"C = {min(C):g}-{max(C):g}" if C else '')
            return role.capitalize(), scale, (rho[-1] if rho else np.nan)

    handles = []
    for name, codes in reversed(list(groups.items())): #top to bottom
        th = np.isin(lithology, codes).sum(axis=0) * dz #km, per column
        deposited = len(codes) > 1 and set(codes) <= sediment_codes
        extruded = set(codes) <= basalt_codes
        if(th.max() <= 0):
            if(deposited):
                h = 'deposited by Mandyoc'
            elif(extruded):
                h = 'extruded by Mandyoc'
            else:
                continue #layer that is not in the model
        elif(th[0] <= 0 or th[-1] <= 0): #body
            h = f"{th.max():.0f} km"
        elif(0 in codes and np.round(th.min()) != np.round(th.max())): #bottom layer
            h = f"{th.min():.0f}-{th.max():.0f} km"
        else:
            values, counts = np.unique(np.round(th[th > 0]), return_counts=True)
            h = f"{values[np.argmax(counts)]:.0f} km"

        title, scale, rho = properties(name, codes)
        lines = [title] + ([scale] if scale else []) + [fr"$\rho$ = {rho:.0f} kg/m³"]
        if(thickness):
            lines.append(f"$h$ = {h}")
        label = "\n".join(lines)
        color = COLOR_SED if deposited else colors[codes[-1]]
        handles.append(Patch(facecolor=color, edgecolor='black', label=label))

    return handles

def layers_legend_layout(handles, width, fontsize=8, title_fontsize=12, dpi=100):
    '''
    Number of columns and height [inches] of the legend of the layers (plot_layers_legend) in a figure of the given
    width [inches]: as few rows as fit in the width, with the entries spread evenly over the rows.

    Returns
    -------
    ncol: int
    height: float
        Height of the legend [inches].
    '''
    fig = plt.figure(figsize=(width, 2), dpi=dpi)
    renderer = fig.canvas.get_renderer()
    for rows in range(1, len(handles) + 1):
        ncol = int(np.ceil(len(handles) / rows))
        legend = plot_layers_legend(fig, handles, ncol, fontsize=fontsize, title_fontsize=title_fontsize, loc='center')
        bbox = legend.get_window_extent(renderer)
        if(bbox.width <= 0.95 * width * dpi or ncol == 1):
            break
        legend.remove()
    plt.close(fig)
    return ncol, bbox.height / dpi

def align_ptt_frame(fig, ax_map, ax_pt, ax_bottom, twin=None, width_ratio=0.4, pad=0.15):
    '''
    Align the panels of a P-T-t frame (plot_PTT_frames_rft*.py): the map (ax_map) and the P-T diagram (ax_pt) side by
    side in the first row, separated only by the space of their labels plus pad, and the bottom panel (ax_bottom) with
    the width of the first row (from the left of the map to the right of the P-T diagram). Call it after plotting
    everything, right before saving: the constrained layout gives the margins of the labels and is then turned off.

    Parameters
    ----------
    fig: `~matplotlib.figure.Figure`
    ax_map, ax_pt, ax_bottom: `~matplotlib.axes.Axes`
    twin: `~matplotlib.axes.Axes`, optional
        Twin axis of ax_pt (e.g. the depth axis), placed with it.
    width_ratio: float
        Width of the P-T diagram over the width of the map.
    pad: float
        Space between the labels of the map and of the P-T diagram [inches].
    '''
    fig.canvas.draw() #positions of the constrained layout
    fig.set_layout_engine('none')
    renderer = fig.canvas.get_renderer()
    width_px = fig.get_figwidth() * fig.dpi
    pos_map, pos_pt, pos_bottom = ax_map.get_position(), ax_pt.get_position(), ax_bottom.get_position()

    left = min(pos_map.x0, pos_bottom.x0)
    right = max(pos_pt.x1, pos_bottom.x1)
    #space between the panels of the first row: labels on the right of the map and on the left of the P-T diagram
    out_map = max(ax_map.get_tightbbox(renderer).x1 / width_px - pos_map.x1, 0.0)
    out_pt = max(pos_pt.x0 - ax_pt.get_tightbbox(renderer).x0 / width_px, 0.0)
    gap = out_map + out_pt + pad / fig.get_figwidth()
    width_map = (right - left - gap) / (1.0 + width_ratio)

    ax_map.set_position([left, pos_map.y0, width_map, pos_map.height])
    for ax in [ax_pt] + ([twin] if twin is not None else []):
        ax.set_position([left + width_map + gap, pos_pt.y0, right - left - width_map - gap, pos_pt.height])
    ax_bottom.set_position([left, pos_bottom.y0, right - left, pos_bottom.height])

def plot_layers_legend(fig, handles, ncol, fontsize=8, title_fontsize=12, loc='outside lower center'):
    '''
    Legend of the layers (get_layers_legend) below the axes of fig, with the title 'Layers properties'. With
    loc='outside lower center' the constrained layout of fig makes room for it: give the figure the height of the
    legend (layers_legend_layout) besides the height of the axes.

    Returns
    -------
    legend: `~matplotlib.legend.Legend`
    '''
    return fig.legend(handles=handles, ncol=ncol, loc=loc, frameon=False, title='Layers properties',
                      title_fontsize=title_fontsize, fontsize=fontsize, columnspacing=1.0)

def add_colorbar(fig, ax, im, label, position=(0.02, 0.08), loc='lower left', length=1.8, thickness=0.11,
                 orientation='horizontal', fsize=10, fmt=None, ticks=None):
    '''
    Add a colorbar as an inset of ax. The size of the colorbar is fixed in inches, so it is the same whatever the
    size of the figure. Only the position is relative to ax.

    Parameters
    ----------
    fig: `~matplotlib.figure.Figure`
        Figure of ax.

    ax: `~matplotlib.axes.Axes`
        Axis where the data is plotted.

    im: mappable
        Output of imshow, contourf, etc.

    label: str
        Label of the colorbar.

    position: tuple
        (x, y) of the corner of the colorbar given by loc, in fraction of ax.

    loc: str
        Corner of the colorbar placed in position (e.g. 'lower left', 'lower right', 'upper right').

    length, thickness: float
        Size of the colorbar [inches].

    orientation: str
        'horizontal' or 'vertical'.

    fsize: int
        Font size of the label and ticks.

    fmt: str or callable
        Format of the tick labels (e.g. '%.0f').

    ticks: list
        Position of the ticks.

    Returns
    -------
    clb: `~matplotlib.colorbar.Colorbar`
    '''

    if(orientation == 'horizontal'):
        width, height = length, thickness
    else:
        width, height = thickness, length

    cax = inset_axes(ax,
                     width=width, #inches
                     height=height, #inches
                     loc=loc,
                     bbox_to_anchor=position,
                     bbox_transform=ax.transAxes,
                     borderpad=0
                     )

    clb = fig.colorbar(im, cax=cax, orientation=orientation, format=fmt, ticks=ticks)
    clb.set_label(label, fontsize=fsize)
    clb.ax.tick_params(labelsize=fsize)
    clb.minorticks_off()

    return clb

def find_nearest(array, value):
    '''Return the index in array nearest to a given value.
    
    Parameters
    ----------
    
    array: array_like
        1D array used to find the index
        
    value: float
        Value to be seached
    '''
    
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx


def tapioca_path(model_path, name):
    '''
    Path of the Zarr store <name>.zarr of the scenario (outputs of tapioca converted by nc2zarr.py, or written by
    Mandyoc with zarr_output = True), or of <name>.nc if there is no store.

    Parameters
    ----------
    model_path: str
        Path to the scenario directory.

    name: str
        Name of the file without the extension (e.g. 'temperature', 'lithology', 'particles_trajectories').
    '''
    path = os.path.join(model_path, f"{name}.zarr")
    if(os.path.isdir(path)):
        return path
    return os.path.join(model_path, f"{name}.nc")

def tapioca_exists(model_path, name):
    '''
    True if the scenario has <name>.zarr (or <name>.nc).

    Parameters
    ----------
    model_path: str
        Path to the scenario directory.

    name: str
        Name of the file without the extension.
    '''
    return os.path.exists(tapioca_path(model_path, name))

def open_tapioca(model_path, name, **kwargs):
    '''
    Open <name>.zarr of the scenario (<name>.nc if there is no store) with :func:`xarray.open_dataset`.

    Parameters
    ----------
    model_path: str
        Path to the scenario directory.

    name: str
        Name of the file without the extension (e.g. 'temperature', 'lithology', 'particles_trajectories').

    **kwargs:
        Passed to :func:`xarray.open_dataset` (e.g. cache=False). The engine is 'zarr' for the stores (an engine
        given for the .nc files, as engine='h5netcdf', is used only for them).

    Returns
    -------
    dataset: :class:`xarray.Dataset`
    '''
    import warnings

    path = tapioca_path(model_path, name)
    if(path.endswith('.zarr')):
        kwargs = {**kwargs, 'engine': 'zarr'}
    with warnings.catch_warnings():
        #AppleDouble files (._*) written by macOS in the stores on exFAT
        warnings.filterwarnings('ignore', message='Object at .* is not recognized as a component of a Zarr hierarchy')
        return xr.open_dataset(path, **kwargs)

def write_zarr(dataset, path):
    '''
    Write a dataset (e.g. _track_xzPT_all_steps) as a Zarr v3 store, replacing the store if it exists.

    Parameters
    ----------
    dataset: :class:`xarray.Dataset`

    path: str
        Path of the store (<name>.zarr).
    '''
    import shutil
    import warnings

    if(os.path.isdir(path)):
        shutil.rmtree(path)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Consolidated metadata')
        dataset.to_zarr(path, mode='w', zarr_format=3, consolidated=True)
    #AppleDouble files (._*) written by macOS on exFAT for the extended attributes: one cluster (1 MiB) each
    for dirpath, dirnames, filenames in os.walk(path):
        for filename in filenames:
            if(filename.startswith('._')):
                os.remove(os.path.join(dirpath, filename))

def write_netcdf(dataset, path):
    '''
    Write a dataset (e.g. the zoom of the seismic sections) as a NetCDF-4 file with deflate (level 7) and shuffle,
    replacing the file if it exists.

    Parameters
    ----------
    dataset: :class:`xarray.Dataset`

    path: str or :class:`pathlib.Path`
        Path of the file (<name>.nc).
    '''
    if(os.path.isfile(path)):
        os.remove(path)
    encoding = {name: {'zlib': True, 'complevel': 7, 'shuffle': True} for name in dataset.data_vars}
    dataset.to_netcdf(path, engine='h5netcdf', encoding=encoding)

def read_tapioca_datasets(model_path, variables, **kwargs):
    '''
    Read and merge the Zarr stores of the given variables (created from the .nc files of tapioca by nc2zarr.py, or
    written by Mandyoc), see :func:`open_tapioca`.

    Parameters
    ----------
    model_path: str
        Path to the scenario directory (with the .zarr stores).

    variables: list of strings
        Mandyoc properties (e.g. 'density', 'temperature', 'strain', 'melt', 'incremental_melt', 'radiogenic_heat').
        'melt', 'incremental_melt' and 'radiogenic_heat' are read from Phi.zarr, dPhi.zarr and heat.zarr.

    **kwargs:
        Passed to :func:`open_tapioca` (e.g. cache=False).

    Returns
    -------
    dataset: :class:`xarray.Dataset`
        Data (time, z, x). The heat is named radiogenic_heat, as in plot_property.
    '''
    file_names = {'melt': 'Phi', 'incremental_melt': 'dPhi', 'radiogenic_heat': 'heat'}
    datasets = [open_tapioca(model_path, file_names.get(variable, variable), **kwargs) for variable in dict.fromkeys(variables)]
    dataset = xr.merge(datasets, compat='override')
    if('heat' in dataset):
        dataset = dataset.rename({'heat': 'radiogenic_heat'})

    return dataset

def read_params(model_path):
    '''
    Return Nx, Nz, Lx, Lz of the scenario reading temperature.zarr (created by tapioca).

    Parameters
    ----------
    model_path: str
        Path to the scenario directory (with the .zarr stores).
    '''
    with open_tapioca(model_path, "temperature") as dataset: #x from 0 to Lx and z from -Lz to 0 [m]
        Nx = int(dataset.sizes["x"])
        Nz = int(dataset.sizes["z"])
        Lx = float(dataset.x.values[-1] - dataset.x.values[0])
        Lz = float(dataset.z.values[-1] - dataset.z.values[0])

    return Nx, Nz, Lx, Lz

def read_times_steps(model_path):
    '''
    Return the times [Myr] and steps of the .zarr stores (.nc files of tapioca converted by nc2zarr.py).

    Parameters
    ----------
    model_path: str
        Path to the scenario directory (with the .zarr stores).
    '''
    with open_tapioca(model_path, "temperature") as dataset:
        times = np.round(dataset.time.values, 2)
        steps = dataset.step.values.astype('int')

    return times, steps

def read_lithology(model_path, step):
    '''
    Read lithology.zarr (created by tapioca) and return the Mandyoc layer codes (order of the layers in interfaces.txt,
    0 = bottom layer) in a (Nzl, Nxl) array, first row at the bottom. The lithology mesh is 5 times finer than the
    mesh of the other fields: Nxl = 5*(Nx-1)+1 and Nzl = 5*(Nz-1)+1.

    Parameters
    ----------
    model_path: str
        Path to the scenario directory (with the .zarr stores).

    step: int
        Time step of numerical scenario.
    '''
    with open_tapioca(model_path, "lithology") as dataset:
        idx = int(np.where(dataset.step.values == int(step))[0][0])
        litho = dataset.lithology.isel(time=idx).values

    return litho

def measure_crust_from_lithology(model_path, step, crust_codes):
    '''
    Measure the crust in each column of the mesh counting the cells of the crust in lithology.zarr, as done for the
    oceanic crust (thickness_oceanic_crust) in frames_generator_litho_melt_thickness.py: each cell of the lithology
    mesh has dz/5 of thickness.

    Parameters
    ----------
    model_path: str
        Path to the scenario directory (with the .zarr stores).

    step: int
        Time step of numerical scenario.

    crust_codes: list of int
        Mandyoc layer codes of the crust.

    Returns
    -------
    topography_interface: array_like
        Top of the crust [km] corrected from air layer (NaN where there is no crust).

    lower_crust_interface: array_like
        Base of the crust [km] corrected from air layer (NaN where there is no crust).

    total_crustal_thickness: array_like
        Crustal thickness [km] (sum of the crust cells in the column).
    '''
    Nx, Nz, Lx, Lz = read_params(model_path)
    h_air = 40.0 #km
    dz = Lz/(Nz-1)

    litho = read_lithology(model_path, step)[:, ::5] #one column of each 5: the columns in the x of the mesh
    cond = np.isin(litho, crust_codes)

    total_crustal_thickness = np.sum(cond, axis=0)/(5/dz)/1000 #km

    z_litho = np.linspace(-Lz/1000.0, 0, litho.shape[0])
    has_crust = np.any(cond, axis=0)
    idx_top = litho.shape[0] - 1 - np.argmax(cond[::-1, :], axis=0) #last crust cell from the bottom
    idx_base = np.argmax(cond, axis=0) #first crust cell from the bottom

    topography_interface = np.where(has_crust, z_litho[idx_top] + h_air, np.nan)
    lower_crust_interface = np.where(has_crust, z_litho[idx_base] + h_air, np.nan)

    return topography_interface, lower_crust_interface, total_crustal_thickness

def measure_crustal_thickness(model_path, step, Nx, Nz, Lx, Lz, x_begin=600.0, x_end=900.0, crust_codes=[4, 5]):
    '''
    Measure the maximum crustal thickness in a given region of the model, counting the cells of the crust in
    lithology.zarr (see measure_crust_from_lithology).

    Parameters
    ----------
    model_path: str
        Path to the scenario directory.

    step: int
        Step of Mandyoc output files.

    Nx, Nz: int
        Number of points in x and z directions.

    Lx, Lz: float
        Length of the model in x and z directions [m].

    x_begin, x_end: float
        Region to measure the crustal thickness [km].

    crust_codes: list of int
        Mandyoc layer codes of the crust.

    Returns
    -------
    position_max_thickness: float
        Position of the maximum crustal thickness in the selected region.

    topo_max_thickness: float
        Topography value in the maximum crustal thickness in the selected region.

    crustal_thickness: float
        Maximum crustal thickness in the selected region [km]

    lower_crust_interface: array_like
        Lower crust interface [km] corrected from air layer

    topography_interface: array_like
        Topography interface [km] corrected from air layer

    total_crustal_thickness: array_like
        Crustal thickness [km]
    '''
    x_aux = np.linspace(0, Lx/1000.0, Nx)

    topography_interface, lower_crust_interface, total_crustal_thickness = measure_crust_from_lithology(model_path, step, crust_codes)

    #selecting the region to measure the crustal thickness
    cond_x = (x_aux >= x_begin) & (x_aux <= x_end)

    x_region = x_aux[cond_x]
    topo_region = topography_interface[cond_x]
    crustal_thickness_region = total_crustal_thickness[cond_x]

    #index of the maximum crustal thickness
    idx = np.where(crustal_thickness_region == np.max(crustal_thickness_region))[0][0]

    #information of the maximum crustal thickness
    position_max_thickness = x_region[idx]
    topo_max_thickness = topo_region[idx]
    crustal_thickness = crustal_thickness_region[idx]

    return position_max_thickness, topo_max_thickness, crustal_thickness, lower_crust_interface, topography_interface, total_crustal_thickness

def measure_margins_width(model_path, step, Nx, Nz, Lx, Lz, xl_begin=600, xl_end=800, xr_begin=800, xr_end=1000, crust_codes=[4, 5]):
    '''
    Measure the width of the rifted margins in a given region of the model. Each margin ends where the crust
    (measured from lithology.zarr, see measure_crust_from_lithology) is thinner than 5 km.

    Parameters
    ----------
    model_path: str
        Path to the scenario directory.

    step: int
        Step of Mandyoc output files.

    Nx, Nz: int
        Number of points in x and z directions.

    Lx, Lz: float
        Length of the model in x and z directions [m].

    xl_begin, xl_end: float
        Region of the left margin [km]: it begins in xl_begin.

    xr_begin, xr_end: float
        Region of the right margin [km]: it begins in xr_end.

    crust_codes: list of int
        Mandyoc layer codes of the crust.

    Returns
    -------
    marginl_begin, marginl_end, marginl_wdt: float
        Initial position, final position and width of the left margin.

    marginr_begin, marginr_end, marginr_wdt: float
        Initial position, final position and width of the right margin.
    '''
    x = np.linspace(0, Lx/1000.0, Nx)

    topography_interface, lower_interface, crustal_thickness = measure_crust_from_lithology(model_path, step, crust_codes)

    #left side
    cond_xl = (x >= xl_begin) & (x <= xl_end)
    marginl_begin = xl_begin
    left_margin_region = crustal_thickness[cond_xl]
    idx_min_lithol = np.where(left_margin_region <=5.0)[0][0]
    marginl_end = x[cond_xl][idx_min_lithol]
    marginl_wdt = np.abs(marginl_end - marginl_begin)

    #right side
    cond_xr = (x >= xr_begin) & (x <= xr_end)
    marginr_begin = xr_end
    right_margin_region = crustal_thickness[cond_xr]
    idx_min_lithor = np.where(right_margin_region <=5.0)[0][-1]
    marginr_end = x[cond_xr][idx_min_lithor]
    marginr_wdt = np.abs(marginr_end - marginr_begin)

    return marginl_begin, marginl_end, marginl_wdt, marginr_begin, marginr_end, marginr_wdt

def find_far_field(model_path, width=200.0e3, edge=100.0e3, crust_min=25.0e3, lab_max=150.0e3, rho_crust=2900.0,
                   temperature_lab=1300.0, n_steps=30, tolerance=0.1, deformed_crust=10.0e3,
                   max_crust_change=5.0e3, max_strain=1.0):
    '''
    Find the far field of a scenario: the window of non-cratonic continental columns that changes the least during
    the whole simulation. The window is the same in all time steps.

    Parameters
    ----------
    model_path: str
        Path to the scenario directory (with density.zarr, temperature.zarr, surface.zarr and strain.zarr).

    width: float
        Width of the window [m].

    edge: float
        Distance from the sides of the model where the window is not allowed [m].

    crust_min: float
        Minimum thickness of the crust in the first time step [m]. Excludes the oceanic columns.

    lab_max: float
        Maximum depth of the base of the lithosphere in the first time step [m]. Excludes the cratonic columns.

    rho_crust: float
        Rock with a density below rho_crust is crust [kg/m3].

    temperature_lab: float
        Temperature of the base of the lithosphere [oC].

    n_steps: int
        Number of time steps used, equally spaced from the first to the last one.

    tolerance: float
        Windows with a score up to (1 + tolerance) times the lowest one are equivalent. The score is the mean of the
        largest changes of the thickness of the crust and of the surface. The chosen one is the farthest from the
        invalid columns and from the columns where the crust changed by more than deformed_crust.

    deformed_crust: float
        Change of the thickness of the crust of a deformed column [m].

    max_crust_change, max_strain: float
        Limits for the largest change of the thickness of the crust [m] and for the mean strain of the crust in the
        window. Above them, deformed is True in the result.

    Returns
    -------
    far_field: dict
        x_begin and x_end [m], crust_change and surface_change [m] (largest ones in the window), strain (mean of the
        largest strain of the crust of each column) and deformed (bool).
    '''
    density = open_tapioca(model_path, "density", cache=False)["density"]
    temperature = open_tapioca(model_path, "temperature", cache=False)["temperature"]
    surface = open_tapioca(model_path, "surface", cache=False)["surface"]
    strain = open_tapioca(model_path, "strain", cache=False)["strain"]

    x = density.x.values.astype(float)
    z = density.z.values.astype(float)
    surface_x = surface.x.values.astype(float)
    dx = x[1] - x[0]
    dz = z[1] - z[0]

    def fields(i):
        return (density.isel(time=i).transpose("z", "x").values.astype(float),
                np.interp(x, surface_x, surface.isel(time=i).values.astype(float)))

    def crust_thickness(density_i, surface_i):
        return ((density_i < rho_crust) & (density_i >= 1200.0) & (z[:, None] <= surface_i[None, :])).sum(axis=0)*dz

    density_0, surface_0 = fields(0)
    temperature_0 = temperature.isel(time=0).transpose("z", "x").values.astype(float)
    crust_0 = crust_thickness(density_0, surface_0)

    #Rows go from the bottom to the top: the base of the lithosphere is the last row at temperature_lab or above
    hot = temperature_0 >= temperature_lab
    last_hot = hot.shape[0] - 1 - np.argmax(hot[::-1], axis=0)
    lab_depth = surface_0 - z[last_hot]

    valid = (crust_0 >= crust_min) & (lab_depth <= lab_max) & (x >= x[0] + edge) & (x <= x[-1] - edge)

    #Largest changes during the simulation
    crust_change = np.zeros(x.size)
    surface_change = np.zeros(x.size)
    strain_crust = np.zeros(x.size)
    n_times = density.sizes["time"]
    for i in np.unique(np.linspace(0, n_times - 1, n_steps).astype(int)):
        density_i, surface_i = fields(int(i))
        crust_change = np.maximum(crust_change, np.abs(crust_thickness(density_i, surface_i) - crust_0))
        surface_change = np.maximum(surface_change, np.abs(surface_i - surface_0))
        strain_i = strain.isel(time=int(i)).transpose("z", "x").values.astype(float)
        strain_crust = np.maximum(strain_crust, np.where((density_i < rho_crust) & (density_i >= 1200.0), strain_i, 0.0).max(axis=0))

    n_window = int(round(width/dx))
    windows = np.array([j for j in range(x.size - n_window) if valid[j:j+n_window+1].all()])
    if(windows.size == 0):
        raise ValueError("No window of non-cratonic continental columns. Choose x_far_begin and x_far_end by hand.")

    score = np.array([crust_change[j:j+n_window+1].mean() + surface_change[j:j+n_window+1].mean() for j in windows])

    #Between the equivalent windows, the farthest from the deformed columns, the sides and the other lithospheres
    equivalent = windows[score <= score.min()*(1.0 + tolerance)]
    avoid_columns = x[(crust_change > deformed_crust) | (~valid)]
    distance = np.array([min(np.abs(avoid_columns - x[j]).min(), np.abs(avoid_columns - x[j+n_window]).min()) for j in equivalent])
    chosen = equivalent[np.argmax(distance)]

    window = slice(chosen, chosen + n_window + 1)
    far_field = {"x_begin": x[chosen], "x_end": x[chosen + n_window],
                 "crust_change": crust_change[window].max(), "surface_change": surface_change[window].max(),
                 "strain": strain_crust[window].mean()}
    far_field["deformed"] = bool(far_field["crust_change"] > max_crust_change or far_field["strain"] > max_strain)

    for dataarray in (density, temperature, surface, strain):
        dataarray.close()

    return far_field

def trim_axs(axs, N):
    '''Little helper to index the axs as 1D list

       Parameters
       ----------
       axs: `~matplotlib.axes.Axes` list of Axes

       N: int
           Total number of subplots.
    '''
    axs = axs.flat
    for ax in axs[N:]:
        ax.remove()
    return axs[:N]

def _extract_interface(z, Z, Nx, field_datai, value_to_search):
    '''
    Extract interface from Rhoi according to a given density (rho)

    Parameters
    ----------
    z: array_like
        Array representing z direction.

    Z: array_like
        Array representing z direction resampled with higher resolution.

    Nx: int
        Number of points in x direction.

    field_data: array_like (Nz, Nx)
        Mandyoc field from mandyoc (e.g.: density, temperature, etc).

    value_to_search: float
        Value of density to be searched in field_data array.

    Returns
    -------
    mapped_interface: array_like
        Interface extracted from Rhoi field
    '''

    mapped_interface = []

    for j in np.arange(Nx):

        interp_function = interp1d(z, field_datai[:,j]) #return a "function" of interpolation to apply in other array
        
        interface_inverted = interp_function(Z)[::-1] #inverted array: from top to bottom

        idx = np.argmax(interface_inverted > value_to_search) #first occurrence of rho in the inverted array
        idx_corrected = len(interface_inverted) - idx #correcting the index to the original array

        depth = Z[idx_corrected]

        mapped_interface = np.append(mapped_interface, depth)

    return mapped_interface


def _log_fmt(x, pos):
    return "{:.0f}".format(np.log10(x))


def change_dataset(properties, datasets):
    '''
    Create new_datasets based on the properties that will be plotted
    
    Parameters
    ----------
    properties: list of strings
        Properties to plot.

    datasets: list of strings
        List of saved properties.

    Returns
    -------
    new_datasets: list of strings
        New list of properties that will be read.
    '''
    
    new_datasets = []
    for prop in properties:
        if (prop in datasets) and (prop not in new_datasets):
            new_datasets.append(prop)
        if (prop == "lithology") and ("strain" not in new_datasets):
            new_datasets.append("strain")
        if (prop == "temperature_anomaly") and ("temperature" not in new_datasets):
            new_datasets.append("temperature")
        if(prop == 'melt'):
            new_datasets.append('melt')
        if(prop == 'incremental_melt'):
            new_datasets.append('incremental_melt')
        if (prop == "lithology" or prop == 'temperature_anomlay') and ("density" not in new_datasets):
            new_datasets.append("density")
            
    return new_datasets


def plot_tracked_particles(trackdataset, ax, i, plot_other_particles=False, color_other_particles='xkcd:black', size_other_particles=5, layer_codes=None):
    """
    Plot tracked particles in the subplot ax

    Parameters
    ----------
    trackdataset : xarray.Dataset
        Dataset containing the tracked particles
    ax : matplotlib.axes._subplots.AxesSubplot
        Subplot to plot the tracked particles
    i : int
        Current time step
    layer_codes : dict
        Codes of the layers (see get_layer_codes). If None, the codes of the rifting models with 7 layers
    """
    x_track = trackdataset.xtrack.values[::-1]
    z_track = trackdataset.ztrack.values[::-1]
    P = trackdataset.ptrack.values[::-1]
    T = trackdataset.ttrack.values[::-1]
    time = trackdataset.time.values[::-1]
    steps = trackdataset.step.values[::-1]
    n = int(trackdataset.ntracked.values)
    nTotal = np.size(x_track)
    steps = nTotal//n

    x_track = np.reshape(x_track,(steps,n))
    z_track = np.reshape(z_track,(steps,n))
    P = np.reshape(P,(steps,n))
    T = np.reshape(T,(steps,n))
    particles_layers = trackdataset.particles_layers.values[::-1] #code of the tracked layers

    asthenosphere_code, mantle_lithosphere1_code, seed_code, mantle_lithosphere2_code, lower_crust_code, upper_crust_code = _rifting_layer_codes(layer_codes)

    T_initial = T[0]
    P_initial = P[0]

    if(asthenosphere_code in particles_layers):
        cond_ast = particles_layers == asthenosphere_code
        particles_ast = particles_layers[cond_ast]

        cond_ast2plot = P_initial <= 4000 #only plot asthenosphere particles with initial pressure less than 4000 MPa
        plot_asthenosphere_particles = True
    else:
        plot_asthenosphere_particles = False
        cond_ast2plot = np.arange(0, n, 1) == np.arange(0, n, 1) + 1

    if((mantle_lithosphere1_code in particles_layers) | (mantle_lithosphere2_code in particles_layers)):
        cond_mlit = (particles_layers == mantle_lithosphere1_code) | (particles_layers == mantle_lithosphere2_code)
        particles_mlit = particles_layers[cond_mlit]

        T_initial_mlit = T_initial[cond_mlit] #initial temperature of lithospheric mantle particles
        T_initial_mlit_sorted = np.sort(T_initial_mlit)

        Ti_mlit_max = np.max(T_initial_mlit_sorted)
        mid_index = len(T_initial_mlit_sorted)//2
        Ti_mlit_mid = T_initial_mlit_sorted[mid_index]
        Ti_mlit_min = np.min(T_initial_mlit_sorted)

        cond_mantle_lithosphere2plot = (T_initial == Ti_mlit_min) | (T_initial == Ti_mlit_mid) | (T_initial == Ti_mlit_max)

        plot_mantle_lithosphere_particles = True

        dict_mlit_markers = {Ti_mlit_max: '*',
                            Ti_mlit_mid: '^',
                            Ti_mlit_min: 'D'}

        dict_mlit_colors = {Ti_mlit_min: 'xkcd:cerulean blue',
                            Ti_mlit_mid: 'xkcd:scarlet',
                            Ti_mlit_max: 'xkcd:dark green'}
    else:
        plot_mantle_lithosphere_particles = False
        cond_mantle_lithosphere2plot = np.arange(0, n, 1) == np.arange(0, n, 1) + 1

    if(lower_crust_code in particles_layers):
        cond_crust = particles_layers == lower_crust_code
        particles_crust = particles_layers[cond_crust]

        T_initial_lower_crust = T_initial[cond_crust] #initial temperature of crustal particles
        T_initial_lower_crust_sorted = np.sort(T_initial_lower_crust)

        Ti_lower_crust_max = np.max(T_initial_lower_crust_sorted)
        mid_index = len(T_initial_lower_crust_sorted)//2
        Ti_lower_crust_mid = T_initial_lower_crust_sorted[mid_index]
        Ti_lower_crust_min = np.min(T_initial_lower_crust_sorted)

        cond_lower_crust2plot = (T_initial == Ti_lower_crust_min) | (T_initial == Ti_lower_crust_mid) | (T_initial == Ti_lower_crust_max)
        plot_lower_crust_particles = True
    else:
        plot_lower_crust_particles = False
        cond_lower_crust2plot = np.arange(0, n, 1) == np.arange(0,n,1) + 1

    # linewidth = 0.85
    markersize = 8
    color_lower_crust='xkcd:brown'
    h_air = 40.0

    for particle, particle_layer in zip(range(n), particles_layers):
        #Plot particles in prop subplot

        if((plot_lower_crust_particles == True) & (particle_layer == lower_crust_code)): #crustal particles
            # print(particle_layer)
            if(cond_lower_crust2plot[particle] == True):
                ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air, '.', color=color_lower_crust, markersize=markersize-2, zorder=61)


        if((plot_mantle_lithosphere_particles == True) & ((particle_layer == mantle_lithosphere1_code) | (particle_layer == mantle_lithosphere2_code))): #lithospheric mantle particles
            if(cond_mantle_lithosphere2plot[particle]==True):
                # print(f"Particle: {particle}, Layer: {particle_layer}, T_initial: {T_initial[particle]}")
                ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air,
                            dict_mlit_markers[T_initial[particle]],
                            color=dict_mlit_colors[T_initial[particle]],
                            markersize=markersize-2, zorder=61)
            else:
                if(plot_other_particles == True):
                    ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air, '.', color=color_other_particles, markersize=size_other_particles, zorder=60)

        if((plot_asthenosphere_particles == True) & (particle_layer == asthenosphere_code)):
            if(cond_ast2plot[particle] == True):
                ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air, '.', color='xkcd:violet', markersize=markersize-6, zorder=60)


def plot_tracked_particles_depth_coded(trackdataset, ax, i, hcrust=35.0e3, h_lithosphere=120.0e3, markersize=4,
                                       plot_lower_crust_particles=False, plot_mantle_lithosphere_particles=True, plot_asthenosphere_particles=True,
                                       color_lower_crust='xkcd:brown',
                                       color_mlit_upper='xkcd:cerulean blue', color_mlit_intermediate='xkcd:scarlet', color_mlit_lower='xkcd:dark green', particles_alpha=0.7, layer_codes=None):
    """
    Plot tracked particles in the subplot ax

    Parameters
    ----------
    trackdataset : xarray.Dataset
        Dataset containing the tracked particles
    ax : matplotlib.axes._subplots.AxesSubplot
        Subplot to plot the tracked particles
    i : int
        Index of the current step
    hcrust : float
        Crustal thickness in m
    h_lithosphere : float
        Thickness of the lithosphere (crust and lithospheric mantle) in m (see get_lithosphere_thickness). The lower
        lithospheric mantle goes from the bottom of the intermediate one down to this depth
    markersize : float
        Size of the markers
    plot_lower_crust_particles : bool
        Whether to plot lower crust particles
    plot_mantle_lithosphere_particles : bool
        Whether to plot mantle lithosphere particles
    plot_asthenosphere_particles : bool
        Whether to plot asthenosphere particles
    color_lower_crust : str
        Color of the lower crust particles
    color_mlit_upper : str
        Color of the upper mantle lithosphere particles
    color_mlit_intermediate : str
        Color of the intermediate mantle lithosphere particles
    color_mlit_lower : str
        Color of the lower mantle lithosphere particles
    particles_alpha : float
        Alpha transparency of the particles
    layer_codes : dict
        Codes of the layers (see get_layer_codes). If None, the codes of the rifting models with 7 layers
    """
    x_track = trackdataset.xtrack.values[::-1]
    z_track = trackdataset.ztrack.values[::-1] #the values of z are negative, so we need to multiply by -1 to plot them in the correct position
    P = trackdataset.ptrack.values[::-1]
    T = trackdataset.ttrack.values[::-1]
    time = trackdataset.time.values[::-1]
    steps = trackdataset.step.values[::-1]
    n = int(trackdataset.ntracked.values)
    nTotal = np.size(x_track)
    steps = nTotal//n

    x_track = np.reshape(x_track,(steps,n))
    z_track = np.reshape(z_track,(steps,n))
    P = np.reshape(P,(steps,n))
    T = np.reshape(T,(steps,n))
    particles_layers = trackdataset.particles_layers.values[::-1] #code of the tracked layers

    asthenosphere_code, mantle_lithosphere1_code, seed_code, mantle_lithosphere2_code, lower_crust_code, upper_crust_code = _rifting_layer_codes(layer_codes)

    T_initial = T[0]
    P_initial = P[0]
    z_initial = z_track[0]
    x_initial = x_track[0]
    
    # color_lower_crust='xkcd:brown'
    # color_mlit_upper = 'xkcd:cerulean blue'
    # color_mlit_intermediate = 'xkcd:scarlet'
    # color_mlit_lower = 'xkcd:violet'

    h_air = 40.0e3 #m
    #thickness of mantle lithosphere sections
    thickness_upper = 30.0e3
    thickness_intermediate = 30.0e3
    thickness_lower = h_lithosphere - (hcrust + thickness_upper + thickness_intermediate)

    zb_crust_and_air = -1.0 * (hcrust + h_air) #m z depth of the bottom of the crust considering air layer
    zb_upper = zb_crust_and_air - thickness_upper #m. The values of z_initial are negative, so we need to subtract
    zb_intermediate = zb_upper - thickness_intermediate #m. The values of z_initial are negative, so we need to subtract
    zb_lower = -1.0 * (h_lithosphere + h_air) #m z depth of the bottom of the lithosphere considering air layer

    if(asthenosphere_code in particles_layers):
        cond_ast = particles_layers == asthenosphere_code
        particles_ast = particles_layers[cond_ast]

        cond_ast2plot = P_initial <= 4000 #only plot asthenosphere particles with initial pressure less than 4000 MPa

        cond_upper_2plot_ast = (P_initial <= 4000) & (z_initial < zb_crust_and_air) & (z_initial >= zb_upper) #condition for upper particles - the values of z_initial are negative, so the logical condition is inverted
        cond_intermediate_2plot_ast = (P_initial <= 4000) & (z_initial < zb_upper) & (z_initial >= zb_intermediate) #condition for intermediate particles
        cond_lower_2plot_ast = (P_initial <= 4000) & (z_initial < zb_intermediate) & (z_initial >= zb_lower) #condition for lower particles

    else:
        plot_asthenosphere_particles = False
        cond_ast2plot = np.arange(0, n, 1) == np.arange(0, n, 1) + 1

    if((mantle_lithosphere1_code in particles_layers) | (mantle_lithosphere2_code in particles_layers)):
        cond_mlit = (particles_layers == mantle_lithosphere1_code) | (particles_layers == mantle_lithosphere2_code)
        particles_mlit = particles_layers[cond_mlit]

        # x_initial_mlit = x_initial[cond_mlit] #initial x position of lithospheric mantle particles
        # z_initial_mlit = z_initial[cond_mlit] #initial depth of lithospheric mantle particles

        cond_upper_2plot_mlit = (z_initial < zb_crust_and_air) & (z_initial >= zb_upper) #condition for upper particles - the values of z_initial are negative, so the logical condition is inverted
        cond_intermediate_2plot_mlit = (z_initial < zb_upper) & (z_initial >= zb_intermediate) #condition for intermediate particles
        cond_lower_2plot_mlit = (z_initial < zb_intermediate) & (z_initial >= zb_lower) #condition for lower particles
        
    else:
        plot_mantle_lithosphere_particles = False
        cond_mantle_lithosphere2plot = np.arange(0, n, 1) == np.arange(0, n, 1) + 1

    if(lower_crust_code in particles_layers):
        cond_crust = particles_layers == lower_crust_code
        particles_crust = particles_layers[cond_crust]

        T_initial_lower_crust = T_initial[cond_crust] #initial temperature of crustal particles
        T_initial_lower_crust_sorted = np.sort(T_initial_lower_crust)

        Ti_lower_crust_max = np.max(T_initial_lower_crust_sorted)
        mid_index = len(T_initial_lower_crust_sorted)//2
        Ti_lower_crust_mid = T_initial_lower_crust_sorted[mid_index]
        Ti_lower_crust_min = np.min(T_initial_lower_crust_sorted)

        cond_lower_crust2plot = (T_initial == Ti_lower_crust_min) | (T_initial == Ti_lower_crust_mid) | (T_initial == Ti_lower_crust_max)

    else:
        plot_lower_crust_particles = False
        cond_lower_crust2plot = np.arange(0, n, 1) == np.arange(0,n,1) + 1


    for particle, particle_layer in zip(range(n), particles_layers):
        #Plot particles in prop subplot

        if((plot_lower_crust_particles == True) & (particle_layer == lower_crust_code)): #crustal particles
            if(cond_lower_crust2plot[particle] == True):
                ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air/1.0e3, '.', color=color_lower_crust, markersize=markersize, zorder=61, alpha=particles_alpha)

        if((plot_mantle_lithosphere_particles == True) & ((particle_layer == mantle_lithosphere1_code) | (particle_layer == mantle_lithosphere2_code))): #lithospheric mantle particles
            # if(cond_mantle_lithosphere2plot[particle]==True):
                # print(f"Particle: {particle}, Layer: {particle_layer}, T_initial: {T_initial[particle]}")
            if(cond_upper_2plot_mlit[particle] == True):
                ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air/1.0e3, '.', color=color_mlit_upper, markersize=markersize, zorder=60, alpha=particles_alpha)
            elif(cond_intermediate_2plot_mlit[particle] == True):
                ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air/1.0e3, '.', color=color_mlit_intermediate, markersize=markersize, zorder=60, alpha=particles_alpha)
            elif(cond_lower_2plot_mlit[particle] == True):
                ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air/1.0e3, '.', color=color_mlit_lower, markersize=markersize, zorder=60, alpha=particles_alpha)
            # else:
            #     if(plot_other_particles == True):
            #         ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air, '.', color=color_other_particles, markersize=size_other_particles, zorder=60)

        if((plot_asthenosphere_particles == True) & (particle_layer == asthenosphere_code)):
            if(cond_upper_2plot_ast[particle] == True):
                ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air/1.0e3, '.', color=color_mlit_upper, markersize=markersize, zorder=60, alpha=particles_alpha)
            elif(cond_intermediate_2plot_ast[particle] == True):
                ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air/1.0e3, '.', color=color_mlit_intermediate, markersize=markersize, zorder=60, alpha=particles_alpha)
            elif(cond_lower_2plot_ast[particle] == True):
                ax.plot(x_track[i, particle]/1.0e3, z_track[i, particle]/1.0e3+h_air/1.0e3, '.', color=color_mlit_lower, markersize=markersize, zorder=60, alpha=particles_alpha)


def plot_ptt_paths_depth_coded_frame(trackdataset, ax, i, current_time, hcrust=35.0e3, h_lithosphere=120.0e3, alpha_lines=1.0, markersize=6, linewidth=0.35,
                                     plot_lower_crust_particles=False, plot_mantle_lithosphere_particles=True, plot_asthenosphere_particles=True,
                                     color_lower_crust='xkcd:brown',
                                     color_mlit_upper='xkcd:cerulean blue', color_mlit_intermediate='xkcd:scarlet', color_mlit_lower='xkcd:dark green',
                                     plot_steps=False,
                                     alpha=0.7, layer_codes=None):
    """
    Plot PTt path of tracked particles in the subplot ax

    Parameters
    ----------
    trackdataset : xarray.Dataset
        Dataset containing the tracked particles
    ax : matplotlib.axes._subplots.AxesSubplot
        Subplot to plot the PTt path
    i : int
        Current step index to plot the PTt path
    current_time : float
        Current time to plot the PTt path
    hcrust : float
        Crustal thickness in m
    h_lithosphere : float
        Thickness of the lithosphere (crust and lithospheric mantle) in m (see get_lithosphere_thickness). The lower
        lithospheric mantle goes from the bottom of the intermediate one down to this depth
    plot_lower_crust_particles : bool
        Whether to plot lower crust particles
    plot_mantle_lithosphere_particles : bool
        Whether to plot mantle lithosphere particles
    plot_asthenosphere_particles : bool
        Whether to plot asthenosphere particles
    color_lower_crust : str
        Color for lower crust particles
    color_mlit_upper : str
        Color for upper mantle lithosphere particles
    color_mlit_intermediate : str
        Color for intermediate mantle lithosphere particles
    color_mlit_lower : str
        Color for lower mantle lithosphere particles
    plot_steps : bool
        Whether to plot steps as black dots along the PTt path
    linewidth : float
        Width of the lines to plot
    markersize : float
        Size of the markers to plot
    alpha : float
        Transparency of the lines to plot
    layer_codes : dict
        Codes of the layers (see get_layer_codes). If None, the codes of the rifting models with 7 layers
    """
    x_track = trackdataset.xtrack.values[::-1]
    z_track = trackdataset.ztrack.values[::-1]
    P = trackdataset.ptrack.values[::-1]
    T = trackdataset.ttrack.values[::-1]
    time = trackdataset.time.values[::-1]
    steps = trackdataset.step.values[::-1]
    n = int(trackdataset.ntracked.values)
    nTotal = np.size(x_track)
    steps = nTotal//n

    x_track = np.reshape(x_track,(steps,n))
    z_track = np.reshape(z_track,(steps,n))
    P = np.reshape(P,(steps,n))
    T = np.reshape(T,(steps,n))
    particles_layers = trackdataset.particles_layers.values[::-1] #code of the tracked layers
    
    z_initial = z_track[0]
    x_initial = x_track[0]
    
    # color_lower_crust='xkcd:brown'
    # color_mlit_upper = 'xkcd:cerulean blue'
    # color_mlit_intermediate = 'xkcd:scarlet'
    # color_mlit_lower = 'xkcd:violet'

    h_air = 40.0e3 #m
    #thickness of mantle lithosphere sections
    thickness_upper = 30.0e3
    thickness_intermediate = 30.0e3
    thickness_lower = h_lithosphere - (hcrust + thickness_upper + thickness_intermediate)

    zb_crust_and_air = -1.0 * (hcrust + h_air) #m z depth of the bottom of the crust considering air layer
    zb_upper = zb_crust_and_air - thickness_upper #m. The values of z_initial are negative, so we need to subtract
    zb_intermediate = zb_upper - thickness_intermediate #m. The values of z_initial are negative, so we need to subtract
    zb_lower = -1.0 * (h_lithosphere + h_air) #m z depth of the bottom of the lithosphere considering air layer

    asthenosphere_code, mantle_lithosphere1_code, seed_code, mantle_lithosphere2_code, lower_crust_code, upper_crust_code = _rifting_layer_codes(layer_codes)
    T_initial = T[0]
    P_initial = P[0]

    if(asthenosphere_code in particles_layers):
        cond_ast = particles_layers == asthenosphere_code
        particles_ast = particles_layers[cond_ast]

        cond_ast2plot = P_initial <= 4000 #only plot asthenosphere particles with initial pressure less than 4000 MPa

        cond_upper_2plot_ast = (P_initial <= 4000) & (z_initial < zb_crust_and_air) & (z_initial >= zb_upper) #condition for upper particles - the values of z_initial are negative, so the logical condition is inverted
        cond_intermediate_2plot_ast = (P_initial <= 4000) & (z_initial < zb_upper) & (z_initial >= zb_intermediate) #condition for intermediate particles
        cond_lower_2plot_ast = (P_initial <= 4000) & (z_initial < zb_intermediate) & (z_initial >= zb_lower) #condition for lower particles

    else:
        plot_asthenosphere_particles = False
        cond_ast2plot = np.arange(0, n, 1) == np.arange(0, n, 1) + 1

    if((mantle_lithosphere1_code in particles_layers) | (mantle_lithosphere2_code in particles_layers)):
        cond_mlit = (particles_layers == mantle_lithosphere1_code) | (particles_layers == mantle_lithosphere2_code)
        particles_mlit = particles_layers[cond_mlit]

        # x_initial_mlit = x_initial[cond_mlit] #initial x position of lithospheric mantle particles
        # z_initial_mlit = z_initial[cond_mlit] #initial depth of lithospheric mantle particles

        cond_upper_2plot_mlit = (z_initial < zb_crust_and_air) & (z_initial >= zb_upper) #condition for upper particles - the values of z_initial are negative, so the logical condition is inverted
        cond_intermediate_2plot_mlit = (z_initial < zb_upper) & (z_initial >= zb_intermediate) #condition for intermediate particles
        cond_lower_2plot_mlit = (z_initial < zb_intermediate) & (z_initial >= zb_lower) #condition for lower particles

    else:
        plot_mantle_lithosphere_particles = False
        cond_mantle_lithosphere2plot = np.arange(0, n, 1) == np.arange(0, n, 1) + 1

    if(lower_crust_code in particles_layers):
        cond_crust = particles_layers == lower_crust_code
        particles_crust = particles_layers[cond_crust]

        T_initial_lower_crust = T_initial[cond_crust] #initial temperature of crustal particles
        T_initial_lower_crust_sorted = np.sort(T_initial_lower_crust)

        Ti_lower_crust_max = np.max(T_initial_lower_crust_sorted)
        mid_index = len(T_initial_lower_crust_sorted)//2
        Ti_lower_crust_mid = T_initial_lower_crust_sorted[mid_index]
        Ti_lower_crust_min = np.min(T_initial_lower_crust_sorted)

        cond_lower_crust2plot = (T_initial == Ti_lower_crust_min) | (T_initial == Ti_lower_crust_mid) | (T_initial == Ti_lower_crust_max)

    else:
        plot_lower_crust_particles = False
        cond_lower_crust2plot = np.arange(0, n, 1) == np.arange(0,n,1) + 1


    for particle, particle_layer in zip(range(n), particles_layers):
        #Plot particles in prop subplot

        if((plot_lower_crust_particles == True) & (particle_layer == lower_crust_code)):
            if(cond_lower_crust2plot[particle] == True):
                ax.plot(T[:i, particle], P[:i, particle]/1.0e3, '-', color=color_lower_crust, linewidth=linewidth, alpha=alpha, zorder=60) #PTt path
                ax.plot(T[i, particle], P[i, particle]/1.0e3, '.', color=color_lower_crust, markersize=markersize) #current step
                #plotting points at each 5 Myr
                if(plot_steps==True):
                    for j in np.arange(0, current_time, 5):
                        idx = find_nearest(time, j)
                        ax.plot(T[idx, particle], P[idx, particle], '.', color='xkcd:black', markersize=2, zorder=60)

        if((plot_mantle_lithosphere_particles == True) & ((particle_layer == mantle_lithosphere1_code) | (particle_layer == mantle_lithosphere2_code))): #lithospheric mantle particles
            if(cond_upper_2plot_mlit[particle] == True):
                ax.plot(T[:i, particle], P[:i, particle]/1.0e3, '-', color=color_mlit_upper, linewidth=linewidth, alpha=alpha, zorder=60) #PTt path
                ax.plot(T[i, particle], P[i, particle]/1.0e3, '.', color=color_mlit_upper, markersize=markersize, zorder=61) #current step
                #plotting points at each 5 Myr
                if(plot_steps==True):
                    for j in np.arange(0, current_time, 5):
                        idx = find_nearest(time, j)
                        ax.plot(T[idx, particle], P[idx, particle], '.', color='xkcd:black', markersize=2, zorder=60)
            if(cond_intermediate_2plot_mlit[particle] == True):
                ax.plot(T[:i, particle], P[:i, particle]/1.0e3, '-', color=color_mlit_intermediate, linewidth=linewidth, alpha=alpha, zorder=60)
                ax.plot(T[i, particle], P[i, particle]/1.0e3, '.', color=color_mlit_intermediate, markersize=markersize, zorder=61) #current step
                #plotting points at each 5 Myr
                if(plot_steps==True):
                    for j in np.arange(0, current_time, 5):
                        idx = find_nearest(time, j)
                        ax.plot(T[idx, particle], P[idx, particle]/1.0e3, '.', color='xkcd:black', markersize=2, zorder=60)
            if(cond_lower_2plot_mlit[particle] == True):
                ax.plot(T[:i, particle], P[:i, particle]/1.0e3, '-', color=color_mlit_lower, linewidth=linewidth, alpha=alpha, zorder=60)
                ax.plot(T[i, particle], P[i, particle]/1.0e3, '.', color=color_mlit_lower, markersize=markersize, zorder=61) #current step
                #plotting points at each 5 Myr
                if(plot_steps==True):
                    for j in np.arange(0, current_time, 5):
                        idx = find_nearest(time, j)
                        ax.plot(T[idx, particle], P[idx, particle]/1.0e3, '.', color='xkcd:black', markersize=2, zorder=60)

        if((plot_asthenosphere_particles == True) & (particle_layer == asthenosphere_code)):
            if(cond_upper_2plot_ast[particle] == True):
                ax.plot(T[:i, particle], P[:i, particle]/1.0e3, '-', color=color_mlit_upper, linewidth=linewidth-1, alpha=alpha, zorder=60)
                ax.plot(T[i, particle], P[i, particle]/1.0e3, '.', color=color_mlit_upper, markersize=4, zorder=61) #current step
                #plotting points at each 5 Myr
                if(plot_steps==True):
                    for j in np.arange(0, current_time, 5):
                        idx = find_nearest(time, j)
                        ax.plot(T[idx, particle], P[idx, particle], '.', color='xkcd:black', markersize=2, zorder=60)
            if(cond_intermediate_2plot_ast[particle] == True):
                ax.plot(T[:i, particle], P[:i, particle]/1.0e3, '-', color=color_mlit_intermediate, linewidth=linewidth-1, alpha=alpha, zorder=60)
                ax.plot(T[i, particle], P[i, particle]/1.0e3, '.', color=color_mlit_intermediate, markersize=4, zorder=61) #current step
                #plotting points at each 5 Myr
                if(plot_steps==True):
                    for j in np.arange(0, current_time, 5):
                        idx = find_nearest(time, j)
                        ax.plot(T[idx, particle], P[idx, particle], '.', color='xkcd:black', markersize=2, zorder=60)
            if(cond_lower_2plot_ast[particle] == True):
                ax.plot(T[:i, particle], P[:i, particle]/1.0e3, '-', color=color_mlit_lower, linewidth=linewidth-1, alpha=alpha, zorder=60)
                ax.plot(T[i, particle], P[i, particle]/1.0e3, '.', color=color_mlit_lower, markersize=4, zorder=61) #current step
                #plotting points at each 5 Myr
                if(plot_steps==True):
                    for j in np.arange(0, current_time, 5):
                        idx = find_nearest(time, j)
                        ax.plot(T[idx, particle], P[idx, particle]/1.0e3, '.', color='xkcd:black', markersize=2, zorder=60)


def plot_ptt_paths_three_particles(trackdataset, ax, i, current_time, plot_other_particles=True, color_other_particles='xkcd:black', size_other_particles=0.7, layer_codes=None):
    """
    Plot PTt path of tracked particles in the subplot ax

    Parameters
    ----------
    trackdataset : xarray.Dataset
        Dataset containing the tracked particles
    ax : matplotlib.axes._subplots.AxesSubplot
        Subplot to plot the PTt path
    instants : list
        List of instants to plot the PTt path
    layer_codes : dict
        Codes of the layers (see get_layer_codes). If None, the codes of the rifting models with 7 layers
    """
    x_track = trackdataset.xtrack.values[::-1]
    z_track = trackdataset.ztrack.values[::-1]
    P = trackdataset.ptrack.values[::-1]
    T = trackdataset.ttrack.values[::-1]
    time = trackdataset.time.values[::-1]
    steps = trackdataset.step.values[::-1]
    n = int(trackdataset.ntracked.values)
    nTotal = np.size(x_track)
    steps = nTotal//n

    x_track = np.reshape(x_track,(steps,n))
    z_track = np.reshape(z_track,(steps,n))
    P = np.reshape(P,(steps,n))
    T = np.reshape(T,(steps,n))
    particles_layers = trackdataset.particles_layers.values[::-1] #code of the tracked layers

    asthenosphere_code, mantle_lithosphere1_code, seed_code, mantle_lithosphere2_code, lower_crust_code, upper_crust_code = _rifting_layer_codes(layer_codes)
    T_initial = T[0]
    P_initial = P[0]

    if(asthenosphere_code in particles_layers):
        cond_ast = particles_layers == asthenosphere_code
        particles_ast = particles_layers[cond_ast]

        cond_ast2plot = P_initial <= 4000 #only plot asthenosphere particles with initial pressure less than 4000 MPa
        plot_asthenosphere_particles = True
    else:
        plot_asthenosphere_particles = False
        cond_ast2plot = np.arange(0, n, 1) == np.arange(0, n, 1) + 1

    if((mantle_lithosphere1_code in particles_layers) | (mantle_lithosphere2_code in particles_layers)):
        cond_mlit = (particles_layers == mantle_lithosphere1_code) | (particles_layers == mantle_lithosphere2_code)
        particles_mlit = particles_layers[cond_mlit]

        T_initial_mlit = T_initial[cond_mlit] #initial temperature of lithospheric mantle particles
        T_initial_mlit_sorted = np.sort(T_initial_mlit)

        Ti_mlit_max = np.max(T_initial_mlit_sorted)
        mid_index = len(T_initial_mlit_sorted)//2
        Ti_mlit_mid = T_initial_mlit_sorted[mid_index]
        Ti_mlit_min = np.min(T_initial_mlit_sorted)

        cond_mantle_lithosphere2plot = (T_initial == Ti_mlit_min) | (T_initial == Ti_mlit_mid) | (T_initial == Ti_mlit_max)

        plot_mantle_lithosphere_particles = True

        dict_mantle_lithosphere_markers = {Ti_mlit_max: '*',
                            Ti_mlit_mid: '^',
                            Ti_mlit_min: 'D'}

        dict_mantle_lithosphere_colors = {Ti_mlit_min: 'xkcd:cerulean blue',
                            Ti_mlit_mid: 'xkcd:scarlet',
                            Ti_mlit_max: 'xkcd:dark green'}
    else:
        plot_mantle_lithosphere_particles = False
        cond_mantle_lithosphere2plot = np.arange(0, n, 1) == np.arange(0, n, 1) + 1

    if(lower_crust_code in particles_layers):
        cond_crust = particles_layers == lower_crust_code
        particles_crust = particles_layers[cond_crust]

        T_initial_crust = T_initial[cond_crust] #initial temperature of crustal particles
        T_initial_crust_sorted = np.sort(T_initial_crust)

        Ti_crust_max = np.max(T_initial_crust_sorted)
        mid_index = len(T_initial_crust_sorted)//2
        Ti_crust_mid = T_initial_crust_sorted[mid_index]
        Ti_crust_min = np.min(T_initial_crust_sorted)

        cond_crust2plot = (T_initial == Ti_crust_min) | (T_initial == Ti_crust_mid) | (T_initial == Ti_crust_max)
        plot_lower_crust_particles = True
    else:
        plot_lower_crust_particles = False
        cond_crust2plot = np.arange(0, n, 1) == np.arange(0,n,1) + 1

    linewidth = 0.85
    markersize = 8
    color_lower_crust='xkcd:brown'
    ast_color = 'xkcd:violet'

    for particle, particle_layer in zip(range(n), particles_layers):
        #Plot particles in prop subplot

        if((plot_lower_crust_particles == True) & (particle_layer == lower_crust_code)):
            if(cond_crust2plot[particle] == True):
                ax.plot(T[:i, particle], P[:i, particle], '-', color=color_lower_crust, linewidth=linewidth, alpha=1.0, zorder=60) #PTt path
                #plotting points at each 5 Myr
                for j in np.arange(0, current_time, 5):
                    idx = find_nearest(time, j)
                    ax.plot(T[idx, particle], P[idx, particle], '.', color='xkcd:black', markersize=2, zorder=60)

        if((plot_mantle_lithosphere_particles == True) & ((particle_layer == mantle_lithosphere1_code) | (particle_layer == mantle_lithosphere2_code))): #lithospheric mantle particles

                    if(cond_mantle_lithosphere2plot[particle]==True):
                        # print(f"Particle: {particle}, Layer: {particle_layer}, T_initial: {T_initial[particle]}"
                        ax.plot(T[i, particle], P[i, particle],
                                    dict_mantle_lithosphere_markers[T_initial[particle]],
                                    color=dict_mantle_lithosphere_colors[T_initial[particle]], markersize=10, zorder=61) #current PTt point

                        ax.plot(T[:i, particle], P[:i, particle], '-', color=dict_mantle_lithosphere_colors[T_initial[particle]], linewidth=linewidth, alpha=0.8, zorder=61) #PTt path
                        #plotting points at each 5 Myr
                        
                        for j in np.arange(0, current_time, 5):
                            idx = find_nearest(time, j)
                            ax.plot(T[idx, particle], P[idx, particle], '.', color='xkcd:black', markersize=2, zorder=60)
                    else:
                        if(plot_other_particles == True): #plotting the other lithospheric mantle particles instead only 3
                            ax.plot(T[i, particle], P[i, particle],
                                        '.', color='xkcd:black',
                                        markersize=int(markersize/2), zorder=60) #current PTt point
                            ax.plot(T[:i, particle], P[:i, particle],
                                        '-', color='xkcd:black',
                                        linewidth=0.1, alpha = 1.0, zorder=60) #PTt path
                                #plotting points at each 5 Myr
                            for j in np.arange(0, current_time, 5):
                                idx = find_nearest(time, j)
                                ax.plot(T[idx, particle], P[idx, particle], '.', color='xkcd:black', markersize=0.7, zorder=60)

        if((plot_asthenosphere_particles == True) & (particle_layer == asthenosphere_code)):
                    if(cond_ast2plot[particle] == True):
                        ax.plot(T[i, particle], P[i, particle], '.', color=ast_color, markersize=int(markersize/2), zorder=60)
                        ax.plot(T[:i, particle], P[:i, particle], '-', color=ast_color, linewidth=linewidth-1, alpha=1.0, zorder=60) #PTt path
                        #plotting points at each 5 Myr
                        for j in np.arange(0, current_time, 5):
                            idx = find_nearest(time, j)
                            ax.plot(T[idx, particle], P[idx, particle], '.', color='xkcd:black', markersize=0.5, zorder=59)

def plot_property(dataset, prop, xlims, ylims, model_path,
                fig,
                ax,
                print_time=True,
                correction_factor=0.0,
                plot_isotherms=True, isotherms=[400, 600, 800, 1000, 1300],
                topo_from_density=True,
                plot_particles=False,
                particle_size=0.2,
                particle_marker="o",
                plot_colorbar=True,
                bbox_to_anchor=(0.85,#horizontal position respective to parent_bbox or "loc" position
                                0.3,# vertical position
                                0.12,# width
                                0.35),
                ncores=None,
                step_plot=1,
                plot_melt=False,
                color_incremental_melt = 'xkcd:bright pink',
                color_depleted_mantle='xkcd:bright purple',
                lithology_colors='rifting',
                label_isotherms=False):
    '''
    Plot data from mandyoc according to a given property and domain limits.

    Parameters
    ----------
    dataset: :class:`xarray.Dataset`
        Dataset containing mandyoc data for a single time step, read from the .zarr stores (.nc files of tapioca converted by nc2zarr.py)
        (strain.zarr, temperature.zarr, density.zarr, Phi.zarr, ...): data (z, x), x from 0 to Lx and z from -Lz to 0 [m].
    
    prop: str
        Property from mandyoc.

    xlims: list
        List with the limits of x axis
        
    ylims: list
        List with the limits of y axis

    model_path: str
        Path to model (with lithology.zarr for prop='lithology', surface.zarr for prop='surface' with
        topo_from_density=False and particles_trajectories.zarr for plot_particles=True)

    lithology_colors: str or list
        Colors of the Mandyoc layer codes for prop='lithology': a key of LITHOLOGY_COLORS ('double_keel',
        'rifting', 'accordion'), a list with one color per code (order of the layers in interfaces.txt,
        0 = bottom layer, the air is the last one) or 'auto' (see get_lithology_colors).

    label_isotherms: bool
        Write the temperature of the isotherms.

    output_path: str
        Path to save outputs
        
    save_frames: bool
        True to save frame by frames
        False to do not save the frames
    '''
    
    props_label = {'density':              r'$\mathrm{[kg/m^3]}$',
                   'radiogenic_heat':       'log(W/kg)',
                   'lithology':            r'log$(\epsilon_{II})$',
                   'pressure':              'P [GPa]',
                   'strain':               r'Accumulated strain [$\varepsilon$]',
                   'strain_rate':          r'log($\dot{\varepsilon}$)',
#                    'strain_rate':          r'$\dot{\varepsilon}$',
                   'temperature':          r'$^{\circ}\mathrm{[C]}$',
                   'temperature_anomaly':  r'Temperature anomaly $^{\circ}\mathrm{[C]}$',
                   'topography':            'Topography [km]',
                   'viscosity':             'log(Pa.s)'
                   }
    
    props_cmap = {'density': 'viridis',
                  'radiogenic_heat': 'inferno',
                  'lithology': 'viridis',
                  'pressure': 'viridis',
#                   'strain': 'viridis', #Default. Comment this line and uncomment one of the options bellow
#                   'strain': 'cividis',
#                   'strain': 'Greys',
                  'strain': 'inferno',
#                   'strain': 'magma',
                  'strain_rate': 'viridis',
                  'temperature': 'viridis',
                  'temperature_anomaly': 'RdBu_r',
                  'topography': '',
                  'viscosity': 'viridis'
                   }

    #limits of colorbars
    vals_minmax = {'density':             [0.0, 3378.],
                   'radiogenic_heat':     [1.0E-13, 1.0E-9],
                   'lithology':           [None, None],
                   'pressure':            [-1.0E-3, 1.0],
                   'strain':              [None, None],
                   'strain_rate':         [1.0E-18, 1.0E-14],
                #    'strain_rate':         [1.0E-20, 1.0E-15],
#                    'strain_rate':         [np.log10(1.0E-19), np.log10(1.0E-14)],
                   'temperature':         [0, 1600],
                   'temperature_anomaly': [-150, 150],
                   'surface':             [-6, 6],
                   'viscosity':           [1.0E18, 1.0E25],
#                    'viscosity':           [np.log10(1.0E18), np.log10(1.0E25)]
                  }

    Nx = int(dataset.sizes["x"])
    Nz = int(dataset.sizes["z"])
    Lx = float(dataset.x.values[-1] - dataset.x.values[0])
    Lz = float(dataset.z.values[-1] - dataset.z.values[0])
    instant = np.round(float(dataset.time), 2)

    #tapioca keeps the values in the air (density < 1200 kg/m3): they are set to zero where they are plotted
    air = dataset.density.values < 1200.0 if "density" in dataset else np.zeros((Nz, Nx), dtype=bool)

    def tapioca_surface():
        '''surface.zarr of the time step of dataset [km], in the x of the mesh (surface.zarr has more points)'''
        surface = open_tapioca(model_path, "surface")
        surface = surface.surface.isel(time=int(np.where(surface.step.values == int(dataset.step))[0][0]))
        return np.interp(xi*1.0e3, surface.x.values, surface.values)
    
    xi = np.linspace(0, Lx/1000, Nx)
    zi = np.linspace(-Lz/1000+40, 0+40, Nz) #km, +40 to compensate the air layer above sea level
    xx, zz = np.meshgrid(xi, zi)
    
    #creating Canvas
    label_size=12
    plt.rc('xtick', labelsize = label_size)
    plt.rc('ytick', labelsize = label_size)
    
    #plot Time in Myr
    # ax.text(0.68, 1.035, ' {:01} Myr'.format(instant), bbox=dict(facecolor='white', edgecolor='white', alpha=0.0), fontsize = 14, zorder=52, transform=ax.transAxes)
    if(print_time == True):
        ax.text(0.78, 1.035, ' {:01} Myr'.format(instant), bbox=dict(facecolor='white', edgecolor='white', alpha=0.0), fontsize = 14, zorder=52, transform=ax.transAxes)
    
    val_minmax = vals_minmax[prop]
    
    if(plot_isotherms == True and prop != 'surface'): #Plot isotherms
        Temperi = dataset.temperature.values
        
        isot_colors = []
        for isotherm in isotherms:
            isot_colors.append('red')
            
        cs = ax.contour(xx, zz, Temperi, 100, levels=isotherms, colors=isot_colors)

        if(label_isotherms == True):
            fmt = {}
            for level in cs.levels:
                fmt[level] = str(level) + r'$^{\circ}$C'
            ax.clabel(cs, cs.levels, fmt=fmt, inline=True)
        
        # if(instant == instants[0]):
        #     fmt = {}
        #     for level, isot in zip(cs.levels, isotherms):
        #         fmt[level] = str(level) + r'$^{\circ}$C'

        #     ax.clabel(cs, cs.levels, fmt=fmt, inline=True, use_clabeltext=True)

    if(plot_melt == True and prop != 'surface'):

        #TRYING TO PLOT MELT
        melt = np.where(air, 0.0, dataset.Phi.values) #depleted mantle

        levels_contourf = np.arange(0.02, 0.5, 0.02)
        for i in levels_contourf:
            alpha = 0.9/levels_contourf[-1]*i + 0.1

            cs0 = ax.contourf(xx, zz, melt, levels=[i, i+0.02], colors='xkcd:black', alpha=alpha, zorder=30)


        levels_melt = [0.1, 0.2] #np.arange(0.2, 0.7, 0.4)#[0.2, 0.6]
        cs = ax.contour(xx,
                    zz,
                    melt,
                    levels = levels_melt,
                    colors='xkcd:blue',
                    # cmap = 'inferno',
                    zorder=30,
                    )
        
        
        incremental_melt = np.where(air, 0.0, dataset.dPhi.values)
        scale=1.0e4
        
        levels_incremental_melt = [5.0e-10, 1.0e-6]

        ax.contourf(xx,
                    zz,
                    incremental_melt/scale,#, 'dashdot', 'dashed'],
                    levels = levels_incremental_melt,
                    colors='xkcd:bright pink',#['xkcd:bright pink', 'xkcd:pink'],
                    # colors=colors,
                    alpha=0.4,
                    zorder=30)
        
        ax.contour(xx,
                    zz,
                    incremental_melt/scale,
                    linestyles=['solid'],#, 'dashdot', 'dashed'],
                    levels = [5.0E-10,1.0E-8],
                    colors='xkcd:bright pink',#['xkcd:bright pink', 'xkcd:pink'],
                    # colors=colors,
                    alpha=1.0,
                    zorder=30)
        
    #dealing with special data
    if(prop == 'lithology'):
        with np.errstate(divide='ignore'): #log10(0) in the air
            data = np.log10(np.where(air, 0.0, dataset['strain'].values)) #shaded log of the strain, as in the frame scripts
        
    elif(prop == 'temperature_anomaly'):
        #removing horizontal mean temperature
        B = dataset['temperature'].values #shape: (Nz, Nx)
        C = np.mean(B, axis=1) #shape: Nz
        D = (B - C[:, None]) #(Nz, Nx)
        data = D
        
    elif(prop == 'surface'):
        # print('Dealing with data')
        # topo_from_density = True
        # topo_from_density = False
        
        if(topo_from_density == True):
            Rhoi = dataset.density.values
            interfaces=[2900, 3365]
            ##Extract layer topography
            z = np.linspace(Lz/1000.0, 0, Nz)
            Z = np.linspace(Lz/1000.0, 0, 8001) #zi
            x = np.linspace(Lx/1000.0, 0, Nx)

            topo_interface = _extract_interface(z, Z, Nx, Rhoi, 300.) #200 kg/m3 = air/crust interface
            
            condx = (xi >= 100) & (xi <= 600)
            z_mean = np.mean(topo_interface[condx])
            
            topo_interface -= np.abs(z_mean)
            topo_interface = -1.0*topo_interface

            data = topo_interface
        else:
            surface = tapioca_surface()
            condx = (xi >= 100) & (xi <= 600)
            z_mean = np.mean(surface[condx])/1.0e3 + 40.0

            data = surface/1.0e3 + 40.0 + np.abs(z_mean) #km + air layer correction
            
            
    elif(prop == 'pressure'):
        data = dataset[prop].values/1.0E9 #GPa
        
    else:
        data = dataset[prop].values
        
    if(prop == 'strain_rate' or prop == 'radiogenic_heat' or prop == 'strain_rate' or prop == 'viscosity'): #properties that need a lognorm colorbar
        im = ax.imshow(data,
                       cmap = props_cmap[prop],
                       origin='lower',
                       extent = (0, Lx / 1.0E3, -Lz / 1.0E3 + 40, 0 + 40),
                       norm = LogNorm(vmin=val_minmax[0], vmax=val_minmax[1]),
#                        vmin=val_minmax[0], vmax=val_minmax[1],
                       aspect = 'auto')
        
        #creating colorbar
        if(plot_colorbar):
            #fixed size [inches], whatever the size of the figure
            add_colorbar(fig, ax, im, props_label[prop], position=(0.7, 0.3), loc='lower left', fmt=_log_fmt)
    
    elif (prop == 'density' or prop == 'pressure' or prop == 'temperature' or prop == 'temperature_anomaly'): #properties that need a regular colorbar
        im = ax.imshow(data,
                       cmap = props_cmap[prop],
                       origin='lower',
                       extent = (0, Lx / 1.0E3, -Lz / 1.0E3 + 40, 0 + 40),
                       vmin=val_minmax[0], vmax=val_minmax[1],
                       aspect = 'auto')
        
        if(plot_colorbar):
            #precision of colorbar ticks
            if(prop == 'pressure'): 
                fmt = '%.2f'
            else:
                fmt = '%.0f'

            #fixed size [inches], whatever the size of the figure
            add_colorbar(fig, ax, im, props_label[prop], position=(0.05, 0.3), loc='lower left', fmt=fmt)
        
    elif(prop == 'strain'):
        im = ax.imshow(data,
                       cmap = props_cmap[prop],
                       origin='lower',
                       extent = (0, Lx / 1.0E3, -Lz / 1.0E3 + 40, 0 + 40),
                       vmin = float(data.min()),
                       vmax = float(data.max()),
                       aspect = 'auto')
        
    elif(prop == 'surface'):
        ax.plot(xi, data, alpha = 1, linewidth = 2.0, color = "blueviolet")
        
    elif(prop == 'lithology'): #lithology.zarr (Mandyoc layer codes) shaded by the strain
        colors = get_lithology_colors(model_path, lithology_colors)

        litho = read_lithology(model_path, int(dataset.step)) #5 times finer mesh, first row at the bottom

        ax.imshow(litho,
                  cmap = ListedColormap(colors),
                  origin = 'lower',
                  extent = (0, Lx / 1.0E3, -Lz / 1.0E3 + 40+correction_factor, 0 + 40+correction_factor),
                  vmin = -0.5, vmax = len(colors) - 0.5, #code k gets colors[k]
                  interpolation = 'nearest',
                  aspect = 'auto')
        #Strain shaded areas
        im=ax.imshow(data,
                     cmap = 'Greys',
                     origin = 'lower',
                     extent = (0, Lx / 1.0E3, -Lz / 1.0E3 + 40+correction_factor, 0 + 40+correction_factor),
                     # extent = (xlims[0], xlims[1], ylims[0], ylims[1]),
                     zorder = 50,
                     alpha = 0.2, vmin=-0.5,
                     vmax = 0.7,
                     aspect = 'auto')
        #legend box: fixed size [inches], whatever the size of the figure.
        #Its lower right corner is at the lower right corner of bbox_to_anchor (x, y, width, height in fraction of ax)
        if(plot_colorbar == True):
            plot_lithology_legend(ax, colors=_legend_colors(colors), vmin=-0.5, vmax=0.7, alpha=0.2,
                                  position=(bbox_to_anchor[0] + bbox_to_anchor[2], bbox_to_anchor[1]), loc='lower right')
            
    
    if(plot_particles == True):
        if(prop != 'surface'):
            #particles of the time step of dataset from particles_trajectories.zarr (tapioca); -999 where the particle does not exist
            particles = open_tapioca(model_path, "particles_trajectories")
            particles = particles.isel(time=int(np.where(particles.step.values == int(dataset.step))[0][0]))
            exists = particles["x"].values != -999.0
            data_x = particles["x"].values[exists]
            data_z = particles["z"].values[exists]
            data_lithology = particles["lithology"].values[exists]
            # ax.scatter(data_x/1000, data_z/1000, 2, c='xkcd:black', marker='.', zorder=30)

            cond_litho = data_lithology > 1
            cond_mb = data_lithology == 1
            cond_ast = data_lithology == 0

            # if(prop=='lithology'):
            #     color_litho = 'xkcd:bright pink'
            #     color_ast = 'xkcd:black'
            # else:
            #     color_litho = 'xkcd:bright green'
            #     color_ast = 'xkcd:black'

            color_litho = 'xkcd:black'
            # color_mb = 'xkcd:neon green'
            color_mb = 'xkcd:black'
            color_ast = 'xkcd:bright pink'
            color_mb = 'xkcd:black'
            # color_mb = 'xkcd:neon green'

            ax.plot(data_x[cond_litho][::step_plot]/1000, data_z[cond_litho][::step_plot]/1000+40, particle_marker, color=color_litho, markersize=particle_size, alpha=1.0, zorder=30)
            ax.plot(data_x[cond_mb][::step_plot]/1000, data_z[cond_mb][::step_plot]/1000+40, particle_marker, color=color_mb, markersize=particle_size, alpha=1.0, zorder=30)
            ax.plot(data_x[cond_ast][::step_plot]/1000, data_z[cond_ast][::step_plot]/1000+40, particle_marker, color=color_ast, markersize=particle_size, alpha=1.0, zorder=30)
            # ax.plot(data_x[cond_ast][::step_plot*4]/1000, data_z[cond_ast][::step_plot*4]/1000+40, particle_marker, color=color_ast, markersize=particle_size-0.95, alpha=1.0, zorder=30)
    
    #Fill above topography with white color
    if(prop != 'surface'):
        # topo_from_density = True
        # topo_from_density = False
        if(topo_from_density==True):
            Rhoi = dataset.density.values
            # interfaces=[2900, 3365]
            # ##Extract layer topography
            z = np.linspace(Lz/1000.0, 0, Nz)
            Z = np.linspace(Lz/1000.0, 0, 8001) #zi
            x = np.linspace(Lx/1000.0, 0, Nx)

            topo_interface = _extract_interface(z, Z, Nx, Rhoi, 200.) #200 kg/m3 = air/crust interface
            # condx = (xi >= 100) & (xi <= 400)
            # z_mean = np.mean(topo_interface[condx])
            # topo_interface -= np.abs(z_mean)
            topo_interface = -1.0*topo_interface + 40.0 - correction_factor
        else:
            topo_interface = tapioca_surface()/1.0e3 + 40.0

        xaux = xx[0]
        condaux = (xaux>=xlims[0]) & (xaux<=xlims[1])
        xaux = xaux[condaux]
        xaux[0] += 2
        xaux[-1] -= 2
        ax.fill_between(xaux, topo_interface[condaux], ylims[-1]-0.8, color='white', alpha=1.0, zorder=51)

        ax.set_xlim(xlims)
        ax.set_ylim(ylims)
        # ax.set_xlabel("Distance (km)", fontsize = label_size)
        # ax.set_ylabel("Depth (km)", fontsize = label_size)
        
    else:
        ax.grid('-k', alpha=0.7)
        ax.set_xlim(xlims)
        ax.set_ylim(ylims)
