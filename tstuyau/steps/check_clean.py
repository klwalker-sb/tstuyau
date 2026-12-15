import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..handler import logger
from .constants import FILENAME_DATE_INDEX, FILENAME_DATE_INDEX_GEE
from .processing_tracker import flag_skip, get_processing_db, reconstruct_db, sync_skip_flags
from .project import ProjectPaths
from .utils import(
    get_cell_list_from_grid_param,
    get_brdf_sort_kwargs,
    get_sensor_code_from_filename,
    get_sensor_dirs, 
    get_sensor_family, 
    get_sensor_family_from_filename,
    get_sensor_prefixes, 
    parse_image_params_from_filename,
    select_names,
)

## remove_items that only delete files by glob:  item -> (function giving the folder from ppaths, glob patterns)
SIMPLE_REMOVALS = {
    'gee':     (lambda p: p.ms.parent / 'gee', ['*.nc', '*.xml', '*.txt']),
    'old_seg': (lambda p: p.seg, ['edge_probas.tif', 'seg.tif']),
    'masks':   (lambda p: p.masks, ['*.tif']),
    'nodata':  (lambda p: p.nodata, ['*.tif']),
    'nocoreg': (lambda p: p.s2_nocoreg, ['*.tif', '*.nc']),
    'fusion':  (lambda p: p.fusion, ['*.tif']),
    'sis':     (lambda p: p.ts, ['**/*.window', '**/*.reindex', '**/*.tif']),
    'vrts':    (lambda p: p.ts, ['**/*.vrt']),
}

def remove_files(folder, *patterns):
    '''Deletes files in <folder> matching any glob pattern. No error if the folder or files do not exist.'''
    for pat in patterns:
        for f in Path(folder).glob(pat):
            if f.is_file():
                logger.info(f'deleting {f}')
                f.unlink()

def select_files(folder, pattern, *args, **kwargs):
    '''Files in <folder> matching glob <pattern> that pass select_names (same remaining arguments).'''
    files = sorted(Path(folder).glob(pattern))
    keep = set(select_names([f.name for f in files], *args, **kwargs))
    return [f for f in files if f.name in keep]
    
def update_processing_rec(fbase, processing_db, ppaths, stage, unblock=True, prep_rerun=False, treat_brdf='flag_X', db_only=False):
    '''
    Updates the record with id <fbase> in <processing_db> (usually processing.info)
        <stage> is 'download' or 'brdf'. 
        If <db_only> is False, may also delete, rename or copy files in download and/or brdf dirs.
        <unblock>: remove brdf file and record entries so the image can be processed again  in the future
        <prep_rerun>: same as unblock, but also copies the download to a new folder, brdfs_to_rerun
        if neither <unblock> or <prep_rerun> is true: flag the record (skip=True) so the image is not reprocessed
        
    The modified database is returned. The caller is responsible for saving it.
    '''
    if stage == 'download':
        rec = processing_db.index[processing_db.index == fbase].tolist()
    elif stage == 'brdf' and 'brdf_id' in processing_db.columns:
        rec = processing_db.index[processing_db['brdf_id'].str.startswith(fbase, na=False)].tolist()
    else:
        logger.warning(f"cannot update records at stage '{stage}' (stages are 'download' and 'brdf'. (If 'brdf', database needs a brdf_id column)")
        return processing_db
    if not rec:
        logger.warning(f'{fbase} is no longer found in the database')
        return processing_db
    if len(rec) > 1:
        logger.warning(f'{fbase} matches {len(rec)} records; only updating the first ({rec[0]})')
 
    idx = rec[0]
    cell_dir = ppaths.ms.parent
 
    if not unblock and not prep_rerun:
        ## Flag records rather than deleting them so they will not be reprocessed in future
        flag_skip(processing_db, idx, 'user QC')    ## keeps any existing skip_reason
    elif unblock:
        logger.info(f'removing all occurences of {fbase} -- brdf and record in processing database')
 
    if stage == 'download' and unblock:
        ## flag row for deletion from database after all files are processed
        processing_db.loc[idx, 'remove_entry'] = 1
 
    ## find any existing brdf file and delete/flag it
    brdf = processing_db.at[idx, 'brdf_id'] if 'brdf_id' in processing_db.columns else None
    if not db_only and isinstance(brdf, str) and '.nc' in brdf:
        delete = prep_rerun or unblock or (stage == 'download') or (treat_brdf == 'delete')
        ## file might not be exact match because info is sometimes added at end of brdf file names (e.g. during coreg)
        for b in (cell_dir / 'brdf').glob(f"{brdf.split('.')[0]}*"):
            if delete:    ## if existing brdf is not deleted, brdf script will prevent rewriting
                logger.info(f'deleting corresponding brdf file {b}')
                b.unlink()
            elif treat_brdf.startswith('flag'):
                alt = treat_brdf.partition('_')[2] or 'X'
                if not b.stem.endswith(alt):
                    b.rename(b.with_name(f'{b.stem}_{alt}{b.suffix}'))
    elif not db_only:
        logger.info(f'no brdf file recorded in database for {idx} (brdf_id = {brdf})')
 
    if stage == 'brdf' and (unblock or prep_rerun):
        ## flag for redownload in case original file was corrupted, and clear brdf record so it can be recreated
        processing_db.loc[idx, 'redownload'] = True
        processing_db.loc[idx, 'brdf_id'] = np.nan
        logger.info(f"updated database entry to: {processing_db.loc[[idx], ['redownload', 'brdf_id']]}")
 
    if stage == 'brdf' and prep_rerun and not db_only:
        sub = get_sensor_family(get_sensor_family_from_filename(idx))['dir']
        (cell_dir / 'brdfs_to_rerun' / sub).mkdir(parents=True, exist_ok=True)
        for cf in (cell_dir / sub).glob(f'{idx}*'):
            logger.info(f'copying {cf}')
            shutil.copy(cf, cell_dir / 'brdfs_to_rerun' / sub / cf.name)
 
    return processing_db

def clean_from_list(params, ppaths, processing_db, protected=()):
    '''Cleans the images named in <params:clean:xlist> (a list, or a csv/text file of basenames in the cell folder).'''

    if processing_db is None:
        logger.warning('processing database does not exist; cannot clean from list')
        return
    xlist = params['clean']['xlist']
    if not isinstance(xlist, list):
        listfile = ppaths.ms.parent / xlist
        logger.info(f'getting files to clean from list: {listfile}')
        xlist = [x.strip() for x in listfile.read_text().replace('\n', ',').split(',') if x.strip()]
        logger.info(f'there are {len(xlist)} images to remove')
 
    for fn in xlist:
        logger.info(f'cleaning {fn}')
        scene = get_img_params_from_brdf_filename(fn)['dlid'] if fn.startswith('L3') else fn.split('.')[0]
        if scene in protected:
            logger.info(f'skipping {fn}: flagged skip')
            continue
        if not fn.startswith('L3'):   ## these are already download ids and should match exactly
            update_processing_rec(fn.split('.')[0], processing_db, ppaths, stage='download', unblock=False)
        elif params['clean']['prep_rerun']:
            update_processing_rec(brdf_id, processing_db, ppaths, stage='brdf', unblock=False, prep_rerun=True)
        elif params['clean']['treat_brdf'].startswith('flag'):
            alt = params['clean']['treat_brdf'].split('_')[1]
            try:
                (ppaths.ms / f'{fn}.nc').rename(ppaths.ms / f'{fn}_{alt}.nc')
                update_processing_rec(brdf_id, processing_db, ppaths, stage='brdf', unblock=False,
                                      treat_brdf=params['clean']['treat_brdf'])
            except Exception as e:
                logger.warning(f'ERROR {e}')
        else:
            logger.warning("OOPS -- dont know what to do with these records. Need to set <clean:prep_rerun> to True"
                           "or give <clean:treat_brdf> a name starting with 'flag'")
 
 
def clean_by_filter(params, ppaths, processing_db):
    """
    Cleans the directories in <params:clean:remove_items>
        for the sensors given by <params:clean:sat_sensors> (options = tags in lookup.SENSORS, or 'All') 
        and dates given by <params:clean:date_range> ([YYYYMMDD, YYYYMMDD]
            or [YYYYMMDD] ff a single image is to be cleaned
            or [0] for all dates (default)
    Images are recorded in 'processing.info' and will not be reprocessed (download or brdf) if the file is removed
        unless the record is also deleted from 'processing.info' <params:clean:delete_record> or flagged for reprocessing.
        
    If params:clean:remove_items == 'downloads' removes raw downloads but leaves other files 
         unless <params:clean:delete_record> is True. In this case, also deletes the brdf file and the database record 
         so everything can be reprocessed in the future.
    If params:clean:remove_items == 'brdf' removes brdf files 
         and clears the brdf entry from the database record so that it can be reprocessed
    If params:clean:remove_items == 'nocoreg' removes all files in the backup directory (pre-coreged brdfs) created during check_coreg
    If params:clean:remove_items == 'processing_db', deletes the database itself!
    params:clean:remove_items can also be set to anything in SIMPLE_REMOVALS
    
    If <params:clean:db_only> is True, no files are touched: only the database records are updated.
         Use this when the files have already been removed but the images need to be reprocessed.
         if params:clean:remove_items == 'downloads', the full record is deleted if params:clean:delete_record is also True
         if params:clean:remove_items == 'brdf', the brdf entry is cleared and updated.
    
    Returns the (possibly modified) processing_db.
    """
    
    cell_dir = ppaths.ms.parent
    sensors = params['clean']['sat_sensors']
    date_range = params['clean']['date_range']
    date_range = (19000101, 20990101) if date_range[0] == 0 else (int(date_range[0]), int(date_range[-1]))
    db_only = False
    if params['clean']['db_only'] and params['clean']['db_only'] not in ('False',''):
        db_only = True
    delete_record = params['clean']['delete_record'] and processing_db is not None
    items = [params['clean']['remove_items']] if isinstance(params['clean']['remove_items'], str) else params['clean']['remove_items']
 
    if db_only and processing_db is None:
        logger.warning('db_only is True but there is no processing database; nothing to do')
        return processing_db
    elif processing_db is None:
        logger.info ('remaking database...')
        processing_db = get_processing_db(ppaths, cell=ppaths.ms.parent.name, make_missing=True)
    
    logger.info(f"cleaning {'database records' if db_only else 'files'} from sensors: {sensors} for dates: {date_range[0]} to {date_range[1]}")
 
    for item in items:
        logger.info(f'cleaning files from {item}...')
 
        if item == 'downloads':
            processing_db['remove_entry'] = 0
            if db_only:
                if delete_record:
                    for rid in select_names(processing_db.index, sensors, date_range):
                        update_processing_rec(rid, processing_db, ppaths, stage='download', unblock=True, db_only=True)
                else:
                    logger.warning("db_only with 'downloads' only removes records: set delete_record to True")
            else:
                for folder in get_sensor_dirs(cell_dir, sensors).values():
                    logger.info(f'removing files in {folder}...')
                    for fn in select_files(folder, '*.tif', sensors, date_range):
                        fbase = fn.name.split('.')[0]
                        if delete_record:
                            update_processing_rec(fbase, processing_db, ppaths, stage='download', unblock=True)
                        remove_files(folder, f'{fbase}*')    ## the download and its .xml/.txt companions
                remove_files(ppaths.ms, '*temp*', '*.nodata')
                remove_files(cell_dir, '*.window')

            if delete_record:
                processing_db = processing_db[processing_db['remove_entry'] == 0]
                logger.info(f'processing db now has {processing_db.shape[0]} images')
            processing_db = processing_db.drop(columns='remove_entry')    ## temporary flag column
 
        elif item == 'brdf':
            update_db = processing_db is not None and 'brdf_id' in processing_db.columns
            if not update_db:
                logger.info('processing database or brdf records do not exist')
            date_pos = get_brdf_sort_kwargs(params)['date_pos']
            if db_only:
                names = select_names(processing_db['brdf_id'].dropna().tolist() if update_db else [], sensors, date_range, brdf_date_pos=date_pos)
                for name in names:
                    update_processing_rec(name[:35], processing_db, ppaths, stage='brdf', unblock=True, db_only=True)
            else:
                for fn in select_files(ppaths.ms, '*.nc', sensors, date_range, brdf_date_pos=date_pos):
                    if update_db:
                        update_processing_rec(fn.name[:35], processing_db, ppaths, stage='brdf', unblock=True)
                    if fn.exists():   ## maybe already deleted in update_processing_rec
                        logger.info(f'deleting {fn}')
                        fn.unlink()
 
        elif db_only:
            logger.info(f"'{item}' has no database records; skipped because db_only is True")
 
        elif item == 'processing_db':
            (cell_dir / 'processing.info').unlink(missing_ok=True)
            processing_db = None
 
        elif item in SIMPLE_REMOVALS:
            get_folder, patterns = SIMPLE_REMOVALS[item]
            folder = get_folder(ppaths)
            logger.info(f'removing files in {folder}...')
            remove_files(folder, *patterns)
            if item == 'gee':    ## also temporary sub-directories
                for d in filter(Path.is_dir, folder.glob('*')):
                    shutil.rmtree(d)
 
        else:
            logger.warning(f'unrecognized remove_items entry: {item}')
 
    return processing_db

    
def clean(params):
    """
    Removes files that are not needed for further processing. 
    These can be the original downloads and other copies of pre-processed images or corrupted files that need to be reprocessed.
    In the case of the former, the record remains in the database so that these files are not reprocessed in any updating procedures.
    In the case of the later (corrupted files), the record needs to be removed from the database so that the processing step can be rerun.

    With <params:clean:xlist>, a list of images (or path to .csv file with a list of basenames) can be supplied to clean (see clean_from_list()).
    By default, no list is supplied and files are cleaned by date/sensor/directory (see clean_by_filter()).

     If <clean:delete_record> is True, the record is deleted from the database to unblock future processing of download and brdf files
        by default, <clean:delete_record> is False so that processes are not repeated after input files are removed.
     If <clean:keep_skipped> is True (default False), images flagged skip are never reprocessed: first the database is synced with the brdf
         file names (a name ending in <clean:skip_flag>, default 'X', sets db columns skip = True and, if empty, skip_reason), then records and
         brdf files of all skip == True images are left alone by 'downloads' (even with <delete_record>), 'brdf' and xlist cleaning.
     If clean() is being run specifically to clean out and rerun a corrupted file, set <clean:prep_rerun> to True to prep those files for filtered processing. 
     If <clean:db_only> is True, no files are touched: only the database records are updated.
         Use this when the files have already been removed but the images need to be reprocessed.
    """

    for grid in get_cell_list_from_grid_param(params['grids']):
 
        logger.info(f'  Cleaning directory for grid {grid} ...')
 
        ppaths = ProjectPaths(params, grid=grid)
        cell_dir = ppaths.ms.parent
 
        processing_db = get_processing_db(ppaths=ppaths, cell=grid, make_missing=False)
        if processing_db is not None:
            logger.info(f'processing db has {processing_db.shape[0]} entries')
 
        if params['clean']['prep_rerun']:
            ## make new folder to store temp copy of downloads to reprocess
            rerun_dir = cell_dir / 'brdfs_to_rerun'
            shutil.rmtree(rerun_dir, ignore_errors=True)
            logger.info(f'making folder at {rerun_dir}')
            for d in get_sensor_dirs(rerun_dir).values():
                d.mkdir(parents=True, exist_ok=True)

        protected = set()
        if params['clean'].get('keep_skipped') and processing_db is not None:
            protected = sync_skip_flags(ppaths.ms, processing_db, params['clean'].get('skip_flag', 'X'))
            logger.info(f'{len(protected)} images are flagged skip and will not be cleaned or reprocessed')
            
        if params['clean']['xlist']:
            clean_from_list(params, ppaths, processing_db)
        else:
            processing_db = clean_by_filter(params, ppaths, processing_db)
 
        ## save database updates (not needed if no db, or if it was deleted)
        if processing_db is not None:
            pd.to_pickle(processing_db, cell_dir / 'processing.info')
 
        logger.info(f'  Finished cleaning grid {grid}.')
