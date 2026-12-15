import csv
import random
import re
import string
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import cv2
import geowombat as gw
import numpy as np
from affine import Affine
from geowombat.core import ndarray_to_xarray

from ..handler import logger
from .constants import (
    FILENAME_DATE_END_INDEX,
    FILENAME_DATE_INDEX,
    FILENAME_DATE_INDEX_GEE,
    FILENAME_DATE_START_INDEX,
    FILENAME_SENSOR_INDEX,
)
from .lookup import SENSOR_FAMILIES, SENSORS

_NON_IMAGE_TOKENS = ('angles', 'sharp')

def get_cell_list_from_grid_param(grid_param):
    """
    accepts grid parameter in multiple forms and converts is to list for uniform use  
    """
    cells = []
    if isinstance(grid_param, list):
        cells = grid_param
    elif isinstance(grid_param, str) and grid_param.endswith('.csv'): 
        with open(grid_param, newline='') as cell_file:
            for row in csv.reader(cell_file):
                cells.append(row[0])
    elif isinstance(grid_param, (int, str)): # if runing individual cells as array via bash script
        cells.append(grid_param) 
    else:
        logger.warning("ERROR: Problem parsing input as cell list. Needs to be list, .csv, or single int or string")

    return cells

#######################################################################################################  
#### sensor parsing helpers    --all sensor info should be in SENSORS in lookup.py
#######################################################################################################
def expand_sensors(tags):
    '''Sensor tag(s) -> ordered list of concrete SENSORS keys.'''
    tags = [tags] if isinstance(tags, str) else list(tags)
    out = []
    for tag in tags:
        entry = SENSORS.get(tag)
        if entry is None:
            logger.warning(f'  Unrecognized sensor tag {tag!r}; not in SENSORS (lookup.py).')
            continue
        out.extend(entry.get('members', [entry['unq']]))
    return list(dict.fromkeys(out))

def get_sensors(tags):
    '''Families covered by tags: subset of ['landsat', 'sentinel-2'].'''
    kinds = {SENSORS[k]['sensor'] for k in expand_sensors(tags) if 'sensor' in SENSORS[k]}
    return [f for f in SENSOR_FAMILIES if f in kinds]

def get_sensor_family(kind):
    '''Family entry (dir, metafile, prefix, ...) for 'landsat' or 'sentinel-2'.'''
    return SENSORS[SENSOR_FAMILIES[kind]]

def get_sensor_dirs(cell_dir, tags=None):
    '''{family: <cell_dir>/<folder>}, for the families in tags (all families if tags is None).'''
    fams = get_sensors(tags) if tags is not None else list(SENSOR_FAMILIES)
    return {f: Path(cell_dir) / get_sensor_family(f)['dir'] for f in fams}

def get_sensor_prefixes(tags):
    return tuple({p for k in expand_sensors(tags) for p in SENSORS[k]['matchstr']})

def get_sensor_code_from_filename(path, pos=FILENAME_SENSOR_INDEX, split_by='_'):
    parts = Path(path).name.split(split_by)
    return parts[pos] if len(parts) > pos else ''

def get_sensor_family_from_filename(name):
    ''''landsat' / 'sentinel-2' from a file name or scene id (looks at the first two tokens).'''
    tokens = Path(str(name)).name.split('_')[:2]
    for fam, key in SENSOR_FAMILIES.items():
        if any(t.startswith(tuple(SENSORS[key]['matchstr'])) for t in tokens):
            return fam
    return None

def get_sensor_param_for_mask(params, key, sensor=None):
    '''params['masking'][key], or '<prefix>_<key>' for the sensor family if set; None if unset.'''
    over = params['masking']
    unset = lambda v: v is None or (isinstance(v, str) and v.strip() in ('', 'None'))
    val = over.get(f"{get_sensor_family(sensor)['prefix']}_{key}") if sensor else None
    if unset(val):
        val = over.get(key)
    return None if unset(val) else val

def get_img_params_from_brdf_filename(name):
    parts = name.split('_')
    sensor, tile = parts[1], parts[2]
    if sensor.startswith('L'):
        grid_id, scene_date, lev, col = tile[4:10], parts[3], tile[10:12], tile[12:14]
        dlid = f'{sensor}_L2SP_{grid_id}_{scene_date}_{lev}_{col}'
    else:
        grid_id, col, lev, scene_date = tile[4:9], tile[9:10], tile[10:13], parts[3]
        dlid = f'{sensor}_{grid_id}_{scene_date}_{col}_{lev}'
    bp = 'True' if parts[0] == 'L3B' else ('False' if parts[0] == 'L3A' else np.nan)
    return {'dlid': dlid, 'sensor': sensor, 'grid_id': grid_id, 'scene_date': scene_date,
            'brdf_id': re.sub(r'(_coreg.*|X*)\.nc$', '.nc', name), 'bandpass': bp}

def parse_image_params_from_filename(name):
    name = Path(name).name
    parts = name.split('_')
    if parts[0].startswith('L3'):
        ## this is a brdf filename
        info = get_img_params_from_brdf_filename(name)
        info['proc_type'] = 'brdf'
        info['sensor_family'] = get_sensor_family_from_filename(name)
        return info

    ## otherwise, filename is assumed to still have download stem
    fam = get_sensor_family_from_filename(name)
    n_id, g, d = (6, 2, 3) if fam == 'landsat' else (5, 1, 2)
    return {'proc_type': 'dl' if fam else 'other', 'sensor_family': fam, 'sensor': parts[0],
            'dlid': '_'.join(parts[:n_id]), 'grid_id': parts[g], 'scene_date': parts[d],
            'brdf_id': np.nan, 'bandpass': np.nan}

def get_image_basename(im_path, brdf_to_dl=False):
    '''
    if <brdf_to_dl>, returns original download name (whether <im_path> has brdf naming or dl naming)
    otherwise, returns the original name for the state of im_path (e.g. if brdf file, returns original brdf name without coreg)
    '''   
    if brdf_to_dl and brdf_to_dl not in ('False',''):
        img_info = parse_image_params_from_filename(im_path.stem)
        im_base = img_info['dlid']   
    else:
        if 'coreg' in im_path.stem:
            im_base = im_path.stem.split('_coreg')[0]
        elif '_.nc' in im_path.name:
            im_base = im_path.name.split('_.nc')[0]
        elif '.nc' in im_path.name:
            im_base = im_path.name.split('.nc')[0]
        else:
            im_base = im_path.stem
    return im_base 

def select_names(names, sensors, date_range, brdf_date_pos=None):
    '''
    Names (file names, or ids from processing.info) that belong to <sensors> and were acquired within <date_range> (YYYYMMDD ints).
    Names/ids (download or STAC brdf) are parsed with parse_image_params_from_filename.
    For other brdf naming (e.g. GEE), give <brdf_date_pos> (index of the date in the split name).
    '''
    prefixes = get_sensor_prefixes(sensors)
    selected = []
    for name in names:
        try:
            if brdf_date_pos is None:    ## download or STAC brdf names (the sensor is in a different token for each)
                info = parse_image_params_from_filename(name)
                code, date = info['sensor'], info['scene_date']
            else:
                code, date = get_sensor_code_from_filename(name), name.split('_')[brdf_date_pos]
            if code.startswith(prefixes) and date_range[0] <= int(date[:8]) <= date_range[1]:
                selected.append(name)
        except (IndexError, ValueError):
            logger.warning(f'could not read sensor/date from {name}; skipping')
    return selected
    
def select_files(folder, pattern, *args, **kwargs):
    '''Files in <folder> matching glob <pattern> that pass select_names (same remaining arguments).'''
    files = sorted(Path(folder).glob(pattern))
    keep = set(select_names([f.name for f in files], *args, **kwargs))
    return [f for f in files if f.name in keep]

def list_metadata_files(cell_dir, sensor):
    '''Metadata files in the cell's download folder for <sensor> ('landsat' or 'sentinel-2'); listed once per call.'''
    fam = get_sensor_family(sensor)
    folder = Path(cell_dir) / fam['dir']
    if not folder.is_dir():
        logger.warning(f'{sensor}: download folder {folder} does not exist')
        return []
    key = fam['metafile'].lower()
    return [p for p in folder.iterdir() if p.is_file() and key in p.name.lower()]

def find_metadata_file(scene_id, meta_files):
    '''The metadata file for <scene_id> (its name starts with the id), or None.'''
    hits = sorted(p for p in meta_files if p.name.startswith(scene_id))
    if len(hits) > 1:
        logger.warning(f'{len(hits)} metadata files match {scene_id}; using {hits[0].name}')
    return hits[0] if hits else None
    
def get_full_numpix(params):
    '''{family: pixels in a full scene clipped to the buffered cell}, from params['grid_size'], 
    params['buffer'] and params['res'] (all m).'''
    buffer_m = float(params.get('buffer') or 0)
    side_px = (float(params['grid_size']) + 2 * buffer_m) / float(params['res'])
    n = round(side_px ** 2)
    return {fam: n for fam in get_sensors('All')}      # {'sentinel-2': n, 'landsat': n}
###################################################################################################
### image list and filter helpers
###################################################################################################
def filter_images_by_sensor(image_dict, tags):
    ''' filters images after they are collected into an ordered dict'''
    prefixes = get_sensor_prefixes(tags)
    return OrderedDict((k, v) for k, v in image_dict.items() if get_sensor_code_from_filename(k).startswith(prefixes))

def filter_images_by_date(image_dict, start, end):
    ''' filters images after they are collected into an ordered dict
    start/end are YYYY-MM-DD strings (or datetimes)'''
    naive = lambda d: (datetime.strptime(d, '%Y-%m-%d') if isinstance(d, str) else d).replace(tzinfo=None)
    start, end = naive(start), naive(end)
    return OrderedDict((k, v) for k, v in image_dict.items() if start <= v <= end)

def skip_match(skip_flag, suffix='nc'):
    '''
    when filtering images within a directory, can skip files ending in <skip_flag> (just before suffix).
       <skip_flag> is a single letter (or multiple, but will skip files ending in ANY of the letters)
    '''
    return f'*.{suffix}' if not skip_flag else f'*[!{skip_flag}].{suffix}'

def get_image_list_for_type(ipath, image_type, pattern='*.nc'):
    prefixes = get_sensor_prefixes(image_type)
    files = [f for f in Path(ipath).glob(f'L3?_{pattern}')
        if not any(t in f.name for t in _NON_IMAGE_TOKENS)]
    return sorted(f for f in files if get_sensor_code_from_filename(f).startswith(prefixes))

def get_pending_gee_files(gee_dir, tags, pattern='*[!_s].nc'):
    '''{SENSORS key: [files]} for sensors in tags that still have unprocessed GEE downloads in gee_dir.
    Sensors without a GEEunq (e.g. S2cp) are skipped. The glob excludes names ending in 's' (angles, cloudless).'''
    pending = {}
    for key in expand_sensors(tags):
        unq = SENSORS[key].get('GEEunq')
        if unq is None:
            continue
        files = list(Path(gee_dir).glob(f'{unq}{pattern}'))
        if files:
            pending[key] = files
    return pending

def get_brdf_sort_kwargs(params):
    '''Filename-date kwargs for sort_images_by_date; GEE file names have the date at a different position.'''
    if params['dlMethod'] == 'GEE':
        date_pos, prepend_str = FILENAME_DATE_INDEX_GEE, 'netcdf:'
    else:
        date_pos, prepend_str = FILENAME_DATE_INDEX, ''
    return {'date_start': FILENAME_DATE_START_INDEX, 'date_end': FILENAME_DATE_END_INDEX,
                'date_pos': date_pos, 'prepend_str': prepend_str}

def sort_images_by_date(image_path, image_wildcard, date_pos=0, date_start=0, date_end=8, split_by= '_', 
                        date_format='%Y%m%d', file_list=None, prepend_str=None):

    """Copied from geowombat.sort_images_by_date
    filters images in a directory and collects into an ordered dict, sorted by date

    Args:
        image_path (Path): The image directory.
        image_wildcard (str): The image search wildcard.
        date_pos (int): The date starting position in the file name.
        date_start (int): The date starting position in the split.
        date_end (int): The date ending position in the split.
        split_by (Optional[str]): How to split the file name.
        date_format (Optional[str]): The date format for :func:`datetime.datetime.strptime`.
        file_list (Optional[list of Paths]): A file list of names to sort. Overrides ``image_path``.
        prepend_str (Optional[str]): A string to prepend to each filename.

    Returns:
        ``collections.OrderedDict``
    """

    if file_list:
        fl = file_list
    else:
        fl = list(image_path.glob(image_wildcard))

    if prepend_str:
        fl = [Path(f'{prepend_str}{str(fn)}') for fn in fl]

    dates = [
        datetime.strptime(
            fn.name.split(split_by)[date_pos][date_start:date_end], date_format
        )
        for fn in fl
    ]

    return OrderedDict(
        sorted(
            dict(zip([str(fn) for fn in fl], dates)).items(),
            key=lambda x_: x_[1],
        )
    )

def get_sorted_images(directory, search_str, sort_kwargs, names=None):
    '''
    returns list of files that match <search_str> inside <directory>, sorted by date. 
    If <names> (set of file names) is given, keeps only those files.
          this allows single files to be passed along to function.
    '''
    image_dict = sort_images_by_date(directory, search_str, **sort_kwargs)
    if names is not None:
        image_dict = {k: v for k, v in image_dict.items() if Path(k).name in names}
    return image_dict

def get_sorted_brdf_images(in_dir, tags, skip_flag, sort_kwargs, names=None):
    '''Date-sorted brdf netcdfs in in_dir for the sensors in tags, minus angle / sharpened files.'''
    image_dict = get_sorted_images(in_dir, skip_match(skip_flag), sort_kwargs, names=names)
    image_dict = OrderedDict((k, v) for k, v in image_dict.items()
                             if not any(t in Path(k).name for t in _NON_IMAGE_TOKENS))
    return filter_images_by_sensor(image_dict, tags)
 
#####################################################################################################################
                                           
def random_id(string_length):
    """
    Generates a random string of letters and digits
    """

    letters_digits = string.ascii_letters + string.digits

    return ''.join(random.choice(letters_digits) for i in range(string_length))

                                           
def remove_angle_files(image_names, time_names):

    proc_names = []
    proc_times = []

    for fn, fnt in zip(image_names, time_names):

        if 'angles' not in fn:

            proc_names.append(fn)
            proc_times.append(fnt)

    return proc_names, proc_times


def pad_array(data, pad, scale_factor=1.0):
    return np.float64(cv2.copyMakeBorder(np.float32(data), pad, pad, pad, pad, cv2.BORDER_REFLECT)) * scale_factor


def check_missed_nodata(array, nodataval):

    for axis in [0, 1]:

        layer_vars = []

        for i, layer in enumerate(array):

            # Column-wise variance
            layer_vars.append(layer.var(axis=axis))

        # Check for 0 variance in all bands
        zero_vars = np.array(layer_vars).max(axis=0)

        idx = np.where(zero_vars == 0)[0]

        if idx.shape[0] > 0:

            for i in range(array.shape[0]):

                if axis == 0:
                    array[i, :, idx] = nodataval
                else:
                    array[i, idx, :] = nodataval

    return array


def resample(array, height, width, nodataval=None, mask=None):

    if len(array.shape) == 2:

        if isinstance(mask, np.ndarray):
            array[(array < 0) | (array > 10000) | (mask == 1)] = nodataval

        return np.float64(cv2.resize(np.float32(array),
                                     (height, width),
                                     interpolation=cv2.INTER_CUBIC))

    else:

        out = np.zeros((array.shape[0], height, width), dtype='float64')

        for i, layer in enumerate(array):

            if isinstance(mask, np.ndarray):
                layer[(layer < 0) | (layer > 10000) | (mask == 1)] = nodataval

            out[i] = np.float64(cv2.resize(np.float32(layer),
                                           (height, width),
                                           interpolation=cv2.INTER_CUBIC))

        return out


def band_is_ok(band, chunks):

    try:

        with gw.open(band, chunks=chunks) as src:
            _res = src.gw.read(band=1, num_workers=1)

        return True

    except (gw.backends.rasterio.rasterio.errors.RasterioIOError, OSError) as e:
        logger.warning(f'ERROR: {e}')
        return False
    
def tag_array(bands,
              dst_dim,
              src_crs,
              src_res,
              src_left,
              src_top,
              dst_crs,
              proj_bounds,
              params,
              extra_attrs,
              dtype,
              resampling,
              *arrays):

    # Combine the data
    if len(arrays) > 1:
        array_stack = np.vstack(arrays)
    else:
        array_stack = arrays[0]

    array_stack[(array_stack < 0) | (array_stack > 10000)] = params['nodata']

    _nbands, nrows, ncols = array_stack.shape

    src_res = params['storage']['res'] if not isinstance(src_res, float) else src_res

    attrs = {'transform': tuple(Affine(src_res,
                                       0.0,
                                       src_left,
                                       0.0,
                                       -src_res,
                                       src_top))[:6],
             'crs': src_crs,
             'res': (src_res, src_res),
             'is_tiled': 1,
             'nodatavals': tuple([params['nodata']]*array_stack.shape[0]),
             'scales': tuple([1]*array_stack.shape[0]),
             'offsets': tuple([0]*array_stack.shape[0])}

    if extra_attrs:
        attrs.update(extra_attrs)

    x = np.arange(src_left + src_res / 2.0, src_left + src_res / 2.0 + (src_res * ncols), src_res)[:ncols]
    y = np.arange(src_top - src_res / 2.0, src_top - src_res / 2.0 - (src_res * nrows), -src_res)[:nrows]

    # Store as an xarray and return
    res = ndarray_to_xarray(None,
                            array_stack.astype(dtype),
                            bands,
                            row_chunks=params['io']['n_chunks'],
                            col_chunks=params['io']['n_chunks'],
                            y=y,
                            x=x,
                            attrs=attrs).gw.transform_crs(dst_crs=dst_crs,
                                                          dst_bounds=proj_bounds,
                                                          dst_width=dst_dim,
                                                          dst_height=dst_dim,
                                                          src_nodata=params['nodata'],
                                                          dst_nodata=params['nodata'],
                                                          resampling=resampling,
                                                          num_threads=1)

    res.attrs['crs'] = dst_crs

    return res

#################################################################################################################                             
### old masking functions #######################################################################################
                                           
class BandQA:

    def __init__(self, sensor='landsat', collection='1'):
        
        # Bit flags for Landsat Tier 1 surface reflectance from Google Earth Engine
        bit_flags = {'landsat': {'fill': 1 << 0,
                                 'clear': 1 << 1,
                                 'water': 1 << 2,
                                 'shadow': 1 << 3,
                                 'snow': 1 << 4,
                                 'cloud': 1 << 5},
                     'd09a1': {'cloud': 1 << 0,
                               'shadow': 1 << 2}}
        
        self.sensor_flags = bit_flags[sensor]

    def mask(self, qa, mask_items=None):

        """
        Masks a QA array

        Args:
            qa (2d array): QA bit array.
            mask_items (list): QA bit flags.

        Returns:
            ``ndarray``:
                0: clear
                1: mask
        """

        if not mask_items:
            mask_items = ['cloud']

        mask_array = np.zeros(qa.shape, dtype='uint8')

        for mitem in mask_items:

            flag_mask = np.bitwise_and(qa, self.sensor_flags[mitem])
            mask_array = mask_array | flag_mask

        return np.uint8(np.where(mask_array > 0, 1, 0))


def mask_data(array, mask, nodataval):

    if len(array.shape) == 2:

        if isinstance(mask, np.ndarray):
            array[(array < 0) | (array > 10000) | (mask == 1)] = nodataval

        return array

    else:

        out = np.zeros(array.shape, dtype='float64')

        for i, layer in enumerate(array):

            if isinstance(mask, np.ndarray):
                layer[(layer < 0) | (layer > 10000) | (mask == 1)] = nodataval

            out[i] = layer

        return out


def get_qa_mask(array, sensor=None, mask_items=None):
    
    if not mask_items:
        mask_items = ['cloud', 'shadow', 'fill']

    lqa = BandQA(sensor=sensor)

    return lqa.mask(np.uint16(np.squeeze(array)),
                    mask_items=mask_items)

