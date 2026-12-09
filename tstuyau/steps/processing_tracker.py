from pathlib import Path

import numpy as np
import pandas as pd

from ..handler import logger
from .constants import FILENAME_DATE_INDEX, FILENAME_DATE_INDEX_GEE
from .project import ProjectPaths
from .utils import (
    get_img_params_from_brdf_filename, 
    get_sensor_prefixes, 
    get_sensor_dirs,
    parse_image_params_from_filename,
    select_names,
)

def read_scene_info(path):
    """Reads eostac file record 'scene.info': 
    input is path to scene.info, which holds image records indexed by date, 
        with columns id, metadata, granule_metadata, date (sorted by date)."""
    df = pd.read_pickle(path).set_index('date')
    df.index.name = None
    return df.assign(date=df.index).sort_index()

def filter_db(df, img_type, yrs=None, id_col=None, **kwargs):
    """
    Rows of a processing.info (ids in the index) or scene.info (ids in column <id_col>) table for sensor(s) <img_type> and years <yrs>.
    <img_type> is a sensor tag in SENSORS (not case sensitive): 'L' (Landsat), 'S2' (Sentinel), 'LS2' (both), or a single sensor (e.g. 'LC08').
    <yrs> is [YYYY, YYYY], inclusive (only the YYYY part is used if given as YYYYdoy, YYYY-MM-DD, etc.).
    Sensor and date come from the ids, so no sensor or date column is needed. Extra kwargs go to utils.select_names.
    """
    ids = df.index if id_col is None else df[id_col]
    y0, y1 = (int(str(y)[:4]) for y in yrs[:2]) if yrs else (1900, 2099)
    keep = set(select_names(ids, img_type.upper(), (y0 * 10000 + 101, y1 * 10000 + 1231), **kwargs))
    return df[[i in keep for i in ids]]

def get_img_list_from_db(in_dir, grid_cell, img_type, yrs=None, data_source='stac', db_source='scene.info'):
    """
    Returns the database records for a cell, for sensor(s) <img_type> and year range <yrs> (see filter_db).
    <in_dir> is the grid directory (or, for a scene.info in a brdf directory, the brdf directory).
    <db_source> is the preferred database: 'scene.info' (early in the process; one per download folder, or in the brdf directory)
        or 'processing.info' (one per cell). If the preferred one is not available, the other is used.
    The returned table differs by source:
        scene.info: indexed by date, with the columns of scene.info
        processing.info: indexed by id, with its columns plus 'sensor' (first 4 characters of id, lower case), 'date' (YYYYMMDD int) and 'yr'
    Returns None (with a warning) if neither database is available.
    """
    if data_source != 'stac':
        logger.warning(f'need to add method to script for data source {data_source}')
        return None
    if db_source not in ('scene.info', 'processing.info'):
        raise ValueError(f"db_source must be 'scene.info' or 'processing.info', not {db_source!r}")
    img_type = img_type.upper()
    if not get_sensor_prefixes(img_type):    ## warns if the tag is not in SENSORS
        return None
 
    cell_dir = Path(in_dir) / f'{int(grid_cell):06d}'
    scene_files = ([Path(in_dir) / 'scene.info'] if 'brdf' in str(in_dir)
                   else [d / 'scene.info' for d in get_sensor_dirs(cell_dir, img_type).values()])
    processing_file = cell_dir / 'processing.info'
 
    sources = [db_source, 'processing.info' if db_source == 'scene.info' else 'scene.info']
    for source in sources:
        if source == 'processing.info' and processing_file.is_file():
            df = filter_db(pd.read_pickle(processing_file), img_type, yrs).copy()
            df['sensor'] = [i[:4].lower() for i in df.index]
            df['date'] = [int(parse_image_params_from_filename(i)['scene_date'][:8]) for i in df.index]
            df['yr'] = df['date'] // 10000
            return df
        if source == 'scene.info' and scene_files and all(f.is_file() for f in scene_files):
            df = pd.concat([read_scene_info(f) for f in scene_files]).sort_index()
            return filter_db(df, img_type, yrs, id_col='id')
        logger.info(f'{source} is not available for cell {grid_cell}' + (f'; using {sources[1]}' if source == db_source else ''))
 
    logger.warning(f'No scene.info or processing.info found for cell {grid_cell} in {in_dir}')
    return None
    
def match_brdf_files_to_record(brdf_dir, processing_db, exclude=None, method='stac'):
    """
    Maps each BRDF file to its processing.info scene id.
    For 'stac' brdf names, the scene id is built from the file name itself (sensor, tile, date), so the match does not depend on
        the processing date or on text added to the name (e.g. '_coreg', '_cloudyX'), which change when files are reprocessed or flagged.
    Otherwise (or if that id is not in the database), the 'brdf_id' column is used: it matches the beginning of the actual filename,
        but the filename can have extra text appended before the suffix (e.g '_coreg').
    Suffix is usually .nc (based on default method 'stac'), but can be .tif (e.g. with method ='GEE')
    Option to skip files with text that matches <exclude> (usually 'X') just before the suffix
    """
    file_to_scene = {}
    unmatched = []
    suffix = '.nc' if method == 'stac' else '.tif'
    match_str = f'*{suffix}' if exclude is None else f'*[!{exclude}]{suffix}'
    candidates = list(Path(brdf_dir).glob(match_str))
    logger.info(f'there are {len(candidates)} images to process that match the criteria')
 
    for f in candidates:
        scene = None
        if method == 'stac':
            try:
                scene = get_img_params_from_brdf_filename(f.name)['dlid']
            except (IndexError, ValueError):
                pass
        if scene not in processing_db.index:
            fbase = f.stem.split('_coreg')[0] if 'coreg' in f.name else f.name.split(f'_{suffix}')[0] if f'_{suffix}' in f.name else f.stem
            rec_match = processing_db.index[processing_db['brdf_id'].str.startswith(fbase, na=False)].tolist()
            scene = rec_match[0] if rec_match else None
        if scene is None:
            unmatched.append(f.name)
        else:
            file_to_scene[f] = scene
 
    if unmatched:
        logger.warning(f"{len(unmatched)} brdf files had no matching scene: {unmatched[:5]}{'...' if len(unmatched) > 5 else ''}")
    
    return file_to_scene


def match_dl_files_to_record(dl_dir, processing_db):
    
    file_to_scene = {}
    unmatched = []
    
    candidates = [f for f in dl_dir.glob('*.tif') if not f.stem.endswith('_mask')]
    for f in candidates: 
        fbase = f.stem
        rec_match = processing_db.index[processing_db.index == fbase].tolist()
        
        if len(rec_match)==0:
            unmatched.append(f.name)
            continue
        file_to_scene[f] = rec_match[0]

    if unmatched:
        preview = unmatched[:5]
        logger.warning(
            f"{len(unmatched)} brdf files had no matching brdf_id: "
            f"{preview}{'...' if len(unmatched) > 5 else ''}"
        )

    return file_to_scene

    
def reconstruct_db(ppaths=None, gridcell=None, params=None):
    """
    This checks for an existing processing.info database and creates one if needed from download and brdf folders.
    requires <ppaths> or (<gridcell> and <params>)
    This is only for cases of corruption or accidental deletion. -- 
       processing.info is normally created as files are downloaded -- 
    Note: It is best to use original database whenever possible, as this will not recreate error notes,
       nor populate the numpix or coreg shift_x and shift_y columns that are in the original db
    """
    if not ppaths:
        ppaths = ProjectPaths(params, grid=gridcell)
    brdf_path = ppaths.ms
    landsat_path = ppaths.ms.parent / 'landsat'
    sentinel2_path = ppaths.ms.parent / 'sentinel2'
    processing_info_path = ppaths.ms.parent / 'processing.info'
    
    modified = False
    
    if brdf_path.is_dir():
        brdf_files = [fi.name for fi in brdf_path.glob('*.nc')]
    else:
        brdf_files = []
    if landsat_path.is_dir():
        landsat_files = [fi.name for fi in landsat_path.glob('*.tif')]
    else:
        landsat_files = []
    if sentinel2_path.is_dir():
        sentinel2_files = [fi.name for fi in sentinel2_path.glob('*.tif')]
    else:
        sentinel2_files = []
        
    if len(landsat_files) + len(sentinel2_files) + len(brdf_files) == 0:
        logger.info('WARNING: no images have been downloaded for this cell')
    else:
        ## Make new processing db if it does not already exist:
        if not processing_info_path.is_file():
            processing_dict = {}
            # First check for for files in the brdf folder (these are at the most processed stage)
            if len(brdf_files) > 0:
                for b in brdf_files:
                    img_info = get_img_params_from_brdf_filename(b)
                    dlid = img_info['dlid']
                    #processing_dict[dlid] = img_info
                    processing_dict[dlid]['beforeDB'] = True
                    processing_dict[dlid]['redownload'] = False
                    processing_dict[dlid]['brdf_id'] = img_info['brdf_id']
                    processing_dict[dlid]['brdf'] = True
                    processing_dict[dlid]['brdf_error'] = np.nan
                    processing_dict[dlid]['bandpass']= img_info['bandpass']
            ## If no files in brdf folder, reconstruct db from download folders
            else:
                for f in landsat_files:
                    processing_dict[Path(f).stem] = {'dl': f'{landsat_path}/{f}',
                                                     'beforeDB': True, 
                                                     'redownload': False
                                                    }
                for f in sentinel2_files:
                    processing_dict[Path(f).stem] = {'dl': f'{sentinel2_path}/{f}',
                                                     'beforeDB': True, 
                                                     'redownload': False
                                                    }

            new_processing_info = pd.DataFrame.from_dict(processing_dict,orient='index')
            new_processing_info.rename_axis('id', axis=1, inplace=True)
            pd.to_pickle(new_processing_info, processing_info_path)
            logger.info(f'{len(new_processing_info)} images downloaded and added to database.')
            
        # read in existing db (can be the one that was just created or pre-existing):
        processing_db = pd.read_pickle(processing_info_path)
        
        ## to fix issues from older version of db already created for some cells:
        if 'id' not in processing_db:
            processing_db.rename_axis('id', axis=0, inplace=True)
        
        logger.info(f'{len(processing_db)} records in db. {len(landsat_files)} landsat and {len(sentinel2_files)} sentinel images in downloads.')

        if len(processing_db) >= len(landsat_files) + len(sentinel2_files):
            logger.info('all downloaded images have probably been added to db already')
        else:
            logger.info('adding images to db...')
            new_dls = {}
            for f in landsat_files:
                if Path(f).stem in processing_db.index:
                    continue
                else:
                    new_dls[Path(f).stem]={'dl':f'{landsat_path}/{f}','beforeDB':True}
            for s in sentinel2_files:
                if Path(s).stem in processing_db.index:
                    continue
                else:
                    new_dls[Path(s).stem]={'dl':f'{sentinel2_path}/{s}','beforeDB':True}
        
            if len(new_dls) > 0:
                new_dl_db = pd.DataFrame.from_dict(new_dls, orient='index')
                processing_db = pd.concat([processing_db, new_dl_db], sort=False)
                modified = True
            
        if brdf_path.is_dir():
            if 'brdf' in processing_db:
                logger.info('brdf data already in database')
            
            else: 
                logger.info('adding brdf info to db...')
                processing_db['brdf_id'] = np.nan
                processing_db['brdf_error'] = np.nan
                processing_db['brdf'] = np.nan
                processing_db['bandpass'] = np.nan
                for idx, row in processing_db.iterrows():
                    match=None
                    for fi in Path(brdf_path).iterdir():
                        if fi.endswith('.nc') and (
                            (idx.startswith('S') and (idx.split('_')[1] in fi.split('_')[2]) and (idx.split('_')[2] == fi.split('_')[3])) or (
                                idx.startswith('L') and (idx.split('_')[0] == fi.split('_')[1]) and (
                                idx.split('_')[2] in fi.split('_')[2]) and (idx.split('_')[3] == fi.split('_')[3]))):
                                match = fi
                    processing_db.at[idx,'brdf_id']=match
                    if match is not None:
                        if match.split('_')[0] == 'L3B':
                            processing_db.at[idx,'bandpass']=True
                        elif match.split('_')[0] == 'L3A':
                            processing_db.at[idx,'bandpass']=False
                
                modified = True
            
            num_coreged_files = len([fi.name for fi in brdf_path.glob('*coreg.nc')])
            logger.info(f'{num_coreged_files} images have been coreged')
            if num_coreged_files == 0:
                logger.info('coregistration has not yet occured. Processing database is up to date')
            else:
                if 'shift_x' in processing_db:
                    logger.info('coreg data has already been added to database')
                else:
                    logger.info('adding coreg info to db...')
                    processing_db['coreg'] = np.nan
                    processing_db['shift_x'] = np.nan
                    processing_db['shift_y'] = np.nan
                    processing_db['coreg_error'] = np.nan
                    for idx, row in processing_db.iterrows():
                        match=None
                        for fi in  Path(brdf_path).iterdir():
                            if fi.endswith('.nc'):
                                if idx.startswith('S'):
                                    if (idx.split('_')[1] in fi.split('_')[2]) and (idx.split('_')[2] == fi.split('_')[3]):
                                        match = fi 
                                elif idx.startswith('L') and (
                                    idx.split('_')[0] == fi.split('_')[1]) and (idx.split('_')[2] in fi.split('_')[2]) and (idx.split('_')[3] == fi.split('_')[3]):
                                    match = fi
                        if match is not None:
                            if 'coreg' in match:
                                processing_db.at[idx,'coreg']=True
                            elif match.endswith('X.nc'):
                                processing_db.at[idx,'coreg']=False
                                processing_db.at[idx,'coreg_error']='unknown'
                            else:
                                processing_db.at[idx,'coreg']='NaN'                           
                    modified = True                        
        else:
            logger.info('brdfs have not yet been created. Processing database is up to date')

        if modified == True:
            pd.to_pickle(processing_db, processing_info_path)
            logger.info('saving new database')
        
        return processing_info_path

def sync_brdf_ids(brdf_dir, processing_db, dry_run=True):
    """
    Resets 'brdf_id' in processing_db to the name of the brdf file on disk (up to the processing date and collection, e.g.
    L3B_S2A_brdf35HNE0L2A_20220824_20261118_C01.nc) wherever the two disagree, e.g. when files were reprocessed but the database was not saved.
    Returns {scene id: (old brdf_id, new brdf_id)}. The database is only changed if dry_run is False (and is not saved here).
    """
    changes = {}
    for f, scene in match_brdf_files_to_record(brdf_dir, processing_db).items():
        new_id = '_'.join(f.stem.split('_')[:6]) + '.nc'
        old_id = processing_db.at[scene, 'brdf_id']
        if isinstance(old_id, str) and old_id.startswith(new_id[:-3]):
            continue
        if scene in changes:
            logger.warning(f'more than one brdf file for {scene}: {changes[scene][1]} and {new_id}; keeping the first')
            continue
        changes[scene] = (old_id, new_id)
    if not dry_run:
        for scene, (_, new_id) in changes.items():
            processing_db.at[scene, 'brdf_id'] = new_id
    logger.info(f"{len(changes)} brdf_ids {'differ from' if dry_run else 'reset to'} the files on disk")
    return changes
    
def get_processing_db(ppaths=None, cell=None, make_missing=False, params=None):
    """
    Returns a loaded (pandas object) version of the cell's processing.info table, 
    Requires either <ppaths> or (<params> and <celll>)
    Expects table as processing.info in cell's main directory. Warns if this table doesn't exist
        if <make_missing> is True, will reconstruct database from files if it does not already exist.
    """
    if not ppaths:
        ppaths = ProjectPaths(params, grid=cell)
    processing_db_path = ppaths.ms.parent / 'processing.info'
    if not processing_db_path.is_file():
        logger.warning(f'processing.info does not exist for cell {cell}.')
        if make_missing == True:
            logger.warning(f'making new one...')
            processing_db_path = reconstruct_db(ppaths=ppaths, gridcell=cell, params=params)
        else:
            return None
    return pd.read_pickle(processing_db_path)