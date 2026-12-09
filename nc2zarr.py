#!/usr/bin/env python
'''
Convert the NetCDF files of a scenario (created by tapioca: meshes2netcdf.jl, particles2netcdf.jl, zarr2netcdf.py,
or by the scripts of post_processing: _track_xzPT_all_steps.nc, ...) into Zarr stores: <name>.nc -> <name>.zarr.

The values are copied raw (no decoding of fill values, scale or times), with the same names, dimensions, attributes
and types, so ``xr.open_zarr("<name>.zarr")`` gives the same dataset as ``xr.open_dataset("<name>.nc")``.

The stores are Zarr v3 with sharding: one chunk per time step for the mesh fields (data (time, z, x)), so a frame
reads only its step, and several chunks per file (shard). The SSDs are exFAT with clusters of 1 MiB: a store with one
file per chunk (as the Zarr v2 stores of Mandyoc) would waste up to 1 MiB per file. Compression: zstd (Blosc) with
shuffle. The AppleDouble files (._*) that macOS writes in the stores on exFAT are removed.

After writing a store, every variable is compared with the .nc file (same values, NaN included). A store that does
not match is removed. With ``--remove-nc`` the .nc file is removed after the store is checked.

A <name>.zarr that already exists (e.g. written by Mandyoc with zarr_output = True) is kept and the .nc is skipped;
with ``--remove-nc`` the .nc is removed if the store has the same values (the .nc was created from it by
zarr2netcdf.py of tapioca).

Usage: python nc2zarr.py SCENARIO_DIR [SCENARIO_DIR ...] [--remove-nc] [--files name ...]
'''
import argparse
import os
import shutil
import sys
import time

import dask
import numpy as np
import xarray as xr
import warnings
import zarr
warnings.filterwarnings('ignore', message='Consolidated metadata')
warnings.filterwarnings('ignore', message='Object at .* is not recognized as a component of a Zarr hierarchy')
from zarr.codecs import BloscCodec

MAX_SHARD_BYTES = 512 * 2**20
"""int: maximum uncompressed size of a shard (file of a store) [bytes]."""
PARTICLES_CHUNK = 2**16
"""int: particles per chunk in (time, id) variables (all the times of a particle in one chunk)."""
COMPRESSORS = (BloscCodec(cname='zstd', clevel=5, shuffle='shuffle'),)
THREADS = int(os.environ.get('NC2ZARR_THREADS', 4))


def chunks_and_shards(var):
    '''Chunks and shards of a variable: one time per chunk for (time, ...) fields (all the times for (time, id))'''
    shape = var.shape
    if var.ndim == 0:
        return None, None
    itemsize = var.dtype.itemsize
    if var.dims[0] == 'time' and var.ndim >= 2 and var.dims[1] != 'id':
        chunk = (1,) + shape[1:]
        per_step = int(np.prod(shape[1:])) * itemsize
        steps = max(1, min(shape[0], MAX_SHARD_BYTES // max(per_step, 1)))
        return chunk, (steps,) + shape[1:]
    if var.dims == ('time', 'id'):
        n_id = min(shape[1], PARTICLES_CHUNK)
        chunk = (shape[0], n_id)
        per_chunk = shape[0] * n_id * itemsize
        k = max(1, MAX_SHARD_BYTES // max(per_chunk, 1))
        return chunk, (shape[0], min(-(-shape[1] // n_id), k) * n_id) #multiple of the chunk
    #1D and other variables: one chunk (and one shard) up to MAX_SHARD_BYTES, split along the first dimension
    per_row = int(np.prod(shape[1:])) * itemsize if var.ndim > 1 else itemsize
    rows = max(1, min(shape[0], MAX_SHARD_BYTES // max(per_row, 1)))
    chunk = (rows,) + shape[1:]
    return chunk, None


def encoding_of(ds):
    '''Encoding of each variable (coordinates included) of a raw dataset for to_zarr'''
    encoding = {}
    for name, var in ds.variables.items():
        chunk, shard = chunks_and_shards(var)
        enc = {'compressors': COMPRESSORS}
        if chunk is not None:
            enc['chunks'] = chunk
        if shard is not None and shard != chunk:
            enc['shards'] = shard
        encoding[name] = enc
    return encoding


def engine_of(path):
    '''h5netcdf for NetCDF4 (HDF5) files, scipy for NetCDF3 files (e.g. _output_*.nc of the old python scripts)'''
    with open(path, 'rb') as f:
        return 'scipy' if f.read(3) == b'CDF' else 'h5netcdf'


def open_raw(path):
    '''Dataset of a .nc file without decoding (values as stored)'''
    return xr.open_dataset(path, engine=engine_of(path), mask_and_scale=False, decode_times=False,
                           decode_timedelta=False, decode_coords=False, chunks={})


def same_values(a, b):
    '''True if the variables a and b have the same values (NaN == NaN), read in blocks along the first dimension'''
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.ndim == 0:
        return bool(np.array_equal(a.values, b.values, equal_nan=a.dtype.kind == 'f'))
    step = max(1, MAX_SHARD_BYTES // max(int(np.prod(a.shape[1:])) * a.dtype.itemsize, 1))
    for i in range(0, a.shape[0], step):
        va = np.asarray(a[i:i + step].values)
        vb = np.asarray(b[i:i + step].values)
        if not np.array_equal(va, vb, equal_nan=va.dtype.kind == 'f'):
            return False
    return True


def same_attrs(a, b):
    '''True if the attributes a and b are the same (NaN == NaN)'''
    if a.keys() != b.keys():
        return False
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k]),
                              equal_nan=np.asarray(a[k]).dtype.kind == 'f') for k in a)


def attributes(nc_var, zarr_var):
    '''Attributes of zarr_var without the _FillValue that the raw reading of Zarr adds (fill value of the array)'''
    attrs = dict(zarr_var.attrs)
    if '_FillValue' not in nc_var.attrs:
        attrs.pop('_FillValue', None)
    return attrs


def remove_apple_double(store):
    '''Remove the AppleDouble files (._*) that macOS writes in the stores on exFAT for the extended attributes (e.g.
    com.apple.provenance): each one takes a cluster (1 MiB on the SSDs) and zarr warns about them'''
    for dp, dn, fn in os.walk(store):
        for f in fn:
            if f.startswith('._'):
                os.remove(os.path.join(dp, f))


def remove(nc_path):
    '''Remove the .nc file and its AppleDouble file (._<name>.nc, created by macOS on exFAT)'''
    os.remove(nc_path)
    apple_double = os.path.join(os.path.dirname(nc_path), '._' + os.path.basename(nc_path))
    if os.path.exists(apple_double):
        os.remove(apple_double)


def matches_existing(nc_path, zarr_path):
    '''True if the store has the variables of the .nc file with the same raw values (types can differ, e.g. the time
    in float32 in the stores of Mandyoc and in float64 in the .nc, up to the float32 rounding)'''
    try:
        #raw values (the stores of Mandyoc have no _FillValue)
        raw = dict(mask_and_scale=False, decode_times=False, decode_timedelta=False)
        with xr.open_dataset(nc_path, engine=engine_of(nc_path), chunks={}, **raw) as ds, \
             xr.open_zarr(zarr_path, **raw) as dz:
            for name in ds.variables:
                if name not in dz.variables or ds[name].shape != dz[name].shape:
                    return False
                a, b = ds[name], dz[name]
                step = max(1, MAX_SHARD_BYTES // max(int(np.prod(a.shape[1:])) * 8, 1)) if a.ndim else 1
                for i in range(0, a.shape[0] if a.ndim else 1, step):
                    va = np.asarray(a[i:i + step].values if a.ndim else a.values)
                    vb = np.asarray(b[i:i + step].values if b.ndim else b.values)
                    if va.dtype.kind == 'f' and np.isnan(va).any():
                        #NaN in the .nc of zarr2netcdf.py where the store of Mandyoc has -999 (particles that do not
                        #exist in the step)
                        va = np.where(np.isnan(va) & (vb == -999), vb, va)
                    if va.dtype.kind == 'f' and vb.dtype.kind == 'f':
                        va = va.astype(np.result_type(va, vb))
                        vb = vb.astype(np.result_type(va, vb))
                        #float32 rounding (e.g. time in float32 in the stores): relative to the largest value
                        scale = float(np.nanmax(np.abs(vb))) if np.isfinite(vb).any() else 0.0
                        if not np.allclose(va, vb, rtol=1e-6, atol=1e-6 * scale, equal_nan=True):
                            return False
                    elif not np.array_equal(va, vb, equal_nan=va.dtype.kind == 'f'):
                        return False
        return True
    except Exception as error:
        print(f'  cannot compare {nc_path} with {zarr_path}: {error}', flush=True)
        return False


def convert(nc_path, remove_nc=False):
    '''<name>.nc -> <name>.zarr. Returns 'converted', 'exists' or 'failed' '''
    zarr_path = nc_path[:-3] + '.zarr'
    if os.path.exists(zarr_path):
        #store written by Mandyoc (zarr_output = True), from which the .nc was created by zarr2netcdf.py
        if remove_nc:
            if not matches_existing(nc_path, zarr_path):
                print(f'  {zarr_path} exists and does not match the .nc file: the .nc is kept', flush=True)
                return 'failed'
            remove(nc_path)
        return 'exists'
    tmp_path = zarr_path + '.tmp'
    if os.path.exists(tmp_path):
        shutil.rmtree(tmp_path)
    try:
        with open_raw(nc_path) as ds:
            #dask chunks aligned with the shards (each task writes whole shards)
            ds_out = ds.copy()
            encoding = encoding_of(ds)
            for name in list(ds_out.variables):
                var = ds_out[name]
                if var.ndim == 0:
                    continue
                shape = encoding[name].get('shards', encoding[name]['chunks'])
                ds_out[name] = var.chunk(dict(zip(var.dims, shape)))
            for var in ds_out.variables.values():
                var.encoding = {}
            with dask.config.set(scheduler='threads', num_workers=THREADS):
                ds_out.to_zarr(tmp_path, mode='w', zarr_format=3, encoding=encoding, consolidated=True,
                               compute=True)
        with open_raw(nc_path) as ds, xr.open_zarr(tmp_path, mask_and_scale=False, decode_times=False,
                                                   decode_timedelta=False, decode_coords=False) as dz:
            ok = set(ds.variables) == set(dz.variables) and same_attrs(ds.attrs, dz.attrs)
            for name in ds.variables:
                if not ok:
                    break
                ok = same_values(ds[name], dz[name]) and same_attrs(ds[name].attrs, attributes(ds[name], dz[name]))
        if not ok:
            raise ValueError('the store does not match the .nc file')
        os.rename(tmp_path, zarr_path)
        remove_apple_double(zarr_path)
    except Exception as error:
        print(f'  FAILED {nc_path}: {error}', flush=True)
        if os.path.exists(tmp_path):
            shutil.rmtree(tmp_path)
        return 'failed'
    if remove_nc:
        remove(nc_path)
    return 'converted'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('scenarios', nargs='+', help='folders with the .nc files')
    parser.add_argument('--files', nargs='*', default=None,
                        help='names of the files to convert, without .nc (default: every .nc of the folder)')
    parser.add_argument('--remove-nc', action='store_true', help='remove each .nc after its store is checked')
    args = parser.parse_args()

    failed = []
    for scenario in args.scenarios:
        names = sorted(f for f in os.listdir(scenario) if f.endswith('.nc') and not f.startswith('._'))
        if args.files is not None:
            names = [f for f in names if f[:-3] in args.files]
        for name in names:
            path = os.path.join(scenario, name)
            start = time.time()
            status = convert(path, remove_nc=args.remove_nc)
            print(f'{status:9s} {path} ({time.time() - start:.0f} s)', flush=True)
            if status == 'failed':
                failed.append(path)
    if failed:
        print(f'{len(failed)} files failed:', *failed, sep='\n')
        sys.exit(1)


if __name__ == '__main__':
    main()
