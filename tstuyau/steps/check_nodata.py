from pathlib import Path

import geowombat as gw
import numpy as np
import pandas as pd
import rasterio as rio

#import pickle
import xarray as xr

from ..handler import logger
from .utils import get_cell_list_from_grid_param
from .check_status import read_db
from .processing_tracker import get_img_list_from_db
from .project import ProjectPaths



def separate_missing_db_files(grid_cell, params):

    ppaths = ProjectPaths(params, grid=grid_cell)
    img_type = params['img_type']
    data_source = params['dlMethod'] 
    yrs = params['status']['period']
    ts_type = params['status']['ts_type']

    if ts_type == 'raw':
        in_dir = ppaths.ms.parent
        df = get_img_list_from_db(in_dir, grid_cell, img_type, yrs, data_source)          
        df['file_path'] = df.out_id.apply(lambda x: in_dir.joinpath(f'{x}'))
    elif ts_type == 'unprocessed':
        if img_type.lower().startswith('l'):
            in_dir = ppaths.ms.parent/'landsat'
        elif img_type == 'S2':
            in_dir = ppaths.ms.parent/'sentinel2'    
        df['file_path'] = df.id.apply(lambda x:in_dir.joinpath(f'{x}.tif'))

    df['file_path_exists'] = df.file_path.apply(lambda x: Path(x).is_file())
    df_existing = df.loc[df.file_path_exists]
    df_missing = df.loc[~df.file_path_exists]
    
    return df_existing, df_missing


def get_valid_pix_per(img_path):
    """
    returns the percent (as integer 0-100) of pixels with data for the input image
    for original .tif files and original or processed .nc files
    returns -99 if no file is found that matches the request
        (this is so that all brdfs are not marked as bad if this is run when 
        original file is no longer available (e.g. after cleaning downloads)
    """
    
    logger.info(f'getting pix count for {img_path}')

    if isinstance(img_path, str):
        img_path = Path(img_path)
        
    if img_path.suffix == '.tif':
        ## .tif file names should always be the same as the original download
        if img_path.exists():
            with rio.open(img_path) as src:
                no_data = src.nodata
                img = src.read(4)
            allpix = img.shape[0]*img.shape[1]
            nanpix = np.count_nonzero(np.isnan(img))
            #nanpix = np.count_nonzero(no_data)
            validpix = allpix-nanpix
        else:
            logger.warning(f'{img_path} no longer exists')
        
    elif img_path.suffix == '.nc':
        ## file might not be exact (e.g. if coreg has been run, coreg info is added at end of brdf file names)
        img_base = img_path.stem
        brdf_match = list(img_path.parent.glob(f'{img_base}*'))
        if len(brdf_match) > 0:
            try:
                with xr.open_dataset(brdf_match[0]) as xrimg:
                    xr_idx = xrimg['nir']
                xr_idx_valid = xr_idx.where(xr_idx < 10000)
                allpix = xr_idx.count() 
                validpix = xr_idx_valid.count()

                if allpix == 0:
                    validper = 0
                else:
                    #validper = int(100*validpix/float(allpix))
                    ## above checks if > min percent of scene area is not NaN, but scene area can be a sliver of cell area 
                    ## below will ensure that > min percent of entire cell is coevered 
                    ##   (note there is actually a bit more than 4,000,000 pixels per scene depending on buffer size)  
                    validper = int(100*validpix/float(4000000))  
            except Exception:
                return -99
        
            return validper
            
        else:
            logger.warning(f' no brdf file found for {img_path}')
    
    

def check_valid_pixels(ppaths, grid, params, check_missing_files=False):
    """
    Adds fields 'ValidPix_orig' and 'ValidPix_brdf' to processing database
    """
    
    if check_missing_files:
        df_brdf = separate_missing_db_files(ppaths, grid, params)[0]
    else:
        df_brdf = pd.read_pickle(ppaths.ms.parent.joinpath('processing.info'))
    
    df_brdf['ValidPix_orig'] = df_brdf.apply(lambda x: get_valid_pix_per(x['dl']), axis=1)
    df_brdf['ValidPix_brdf'] = df_brdf.apply(lambda x: -99 if x['brdf'] !=True else 
                                             get_valid_pix_per(ppaths.ms.joinpath(x['brdf_id'])),axis=1)
    out_df = ppaths.ms.parent.joinpath(f'processed_imgs_{grid}.info')
    df_brdf.to_pickle(out_df)
        
    return df_brdf

def move_nodata(params):

    """
    Moves or flags images with little to no data.
    If 'move_method' is set to 'nodata_folder' in parameters, will send to designated folder.
         otherwise, if set to 'flag_?', will flag brdf file by adding ? to the end of the file basename.
         (? can be anything, but should probably end with an X to be consistent with later processing methods)
    Can specify what qualifies as little data with filesize (if using 'filesize' method) 
         or percent valid pixels (if using 'pixel_check' method) 
    This targets the brdf directory, as brdfs are already processed before bringing in tstuyau
    Will flag brdfs that do not match with original pixel count for optional reprocessing
    Marks flagged images skipped in processing database
    """
    with gw.config.update(sensor='s2l7'):
        
        cells = get_cell_list_from_grid_param(params['grids'])
        for grid in cells:
            
            ppaths = ProjectPaths(params, grid=grid)
            
            if not ppaths.ms.is_dir():
                logger.warning(f"  The BRDF directory for grid {grid} does not exist.")
                continue
                
            if not ppaths.ms.parent.joinpath('processing.info').is_file:
                processing_db = pd.read_pickle(ppaths.ms.parent.joinpath('processing.info'))
                logger.info(f'found processing db with {processing_db.shape[0]} enteries')
            else:
                processing_db = None
                #TODO: make new one with method above 

            image_list = list(ppaths.ms.glob('L*.nc'))
            if not image_list:
                logger.warning(f"  No brdf images found for grid {grid}.")
                continue
                
            logger.info(f"  Checking grid {grid} ...")
            
            if params['move_no_data']['id_method']=='filesize':
                logger.info(f"moving all files with filesize < {params['move_no_data']['filesize']}")
                to_move = [fn for fn in image_list if fn.stat().st_size < params['move_no_data']['filesize']]
                ## TODO: mark in db['skip'] and [skip_reason] in processing database

            elif params ['move_no_data']['id_method']=='pixel_check':
                ## check pixel count for both download and brdf to check whether processing was bad for valid download data
                db = check_valid_pixels(ppaths, grid, params)
                
                ## check where brdf pixels != download pixels
                ## TODO: fix 'ValidPix_orig' for Sentinel images (always finding 100%) and remove 'numpix' from these calcs
                ##   or can just use 'numpix', but is calculated at download stage and won't be avaiable if db missing/corrupted.
                db['rerun_brdf'] = db.apply(lambda x: bool((x['numpix'] > 200000) & (
                    (x['ValidPix_orig'] + 1) / (x['ValidPix_brdf'] + 1) >= 2)), axis=1)
                to_rerun = db[db['rerun_brdf']==True]
                to_rerun[['brdf_id']].to_csv(ppaths.ms.parent.joinpath('rerun_brdfs.csv'), index=False, header=False) 
                logger.info(f'flagging {to_rerun.shape[0]} failed brdfs in database to rerun')

                weak_images = db[((db['ValidPix_orig'] < params['move_no_data']['exclude_below']) & 
                                  (db['ValidPix_orig'] > -1)) | (db['numpix'] < 200000)]
                
                ## mark as excluded in database: TODO: remove hardcoded 200000 and remove numpix if Sentinel check is fixed
                db['skip']= np.where(((db['ValidPix_orig'] < params['move_no_data']['exclude_below']) 
                                      & (db['ValidPix_orig'] > -1)) | (db['numpix'] < 200000), True, db['skip'])
                db['skip_reason']= np.where(((db['ValidPix_orig'] < params['move_no_data']['exclude_below']) 
                                            & (db['ValidPix_orig'] > -1))| (db['numpix'] < 200000),'not enough valid data', db['skip_reason'])
                
                ## resave db (TODO: maybe make this safer)
                pd.to_pickle(db, ppaths.ms.parent.joinpath('processing.info'))
                
                ## match brdf records to actual files for images to be removed
                to_move = []
                for img in weak_images['brdf_id']:
                    if img:
                        logger.debug(img)
                        img_base = img.split('.')[0]
                        match = list(ppaths.ms.glob(f'{img_base}*'))
                        if len(match) > 0:
                            to_move.append(match[0])
                    
            elif params['move_no_data']['id_method'] == 'quarters':
                offset = int(params['move_no_data']['offset'])
                to_move = []
                for fn in image_list:
                    with gw.open(str(fn),
                        chunks=512) as src:
                        i = int(src.gw.nrows / 2)
                        j = int(src.gw.ncols / 2)
                    flagged = False
                    
                    # Check center block
                    mean_value = src.sel(band='red')[i-offset:i+offset, j-offset:j+offset].data\
                                        .mean().compute(num_workers=params['num_workers'])
                    if 1 <= mean_value < 20:
                        to_move.append(fn)  
                        flagged = True
                        
                    # Check the top quarter
                    if not flagged:
                        i = int(src.gw.nrows * 0.25)
                        mean_value = src.sel(band='red')[:i, :].data.mean().compute(num_workers=params['num_workers'])
                        if 1 <= mean_value < 20:
                            to_move.append(fn)
                            flagged = True

                    # Check the bottom quarter
                    if not flagged:
                        i = int(src.gw.nrows * 0.25)
                        mean_value = src.sel(band='red')[-i:, :].data.mean().compute(num_workers=params['num_workers'])
                        if 1 <= mean_value < 20:
                            to_move.append(fn)
                            flagged = True

                    # Check the left quarter
                    if not flagged:
                        j = int(src.gw.ncols * 0.25)
                        mean_value = src.sel(band='red')[:, :j].data.mean().compute(num_workers=params['num_workers'])
                        if 1 <= mean_value < 20:
                            to_move.append(fn)
                            flagged = True

                    # Check the right quarter
                    if not flagged:
                        j = int(src.gw.ncols * 0.25)
                        mean_value = src.sel(band='red')[:, -j:].data.mean().compute(num_workers=params['num_workers'])
                        if 1 <= mean_value < 20:
                            to_move.append(fn)
                            flagged = True
                          
            if params['move_no_data']['move_method'] == 'nodata_folder':
                nodata_dir = ppaths.ms.parent.joinpath('brdf_nodata')
                nodata_dir.mkdir(parents=True, exist_ok=True)
                logger.info(f'moving {len(to_move)} files with little to no data into {nodata_dir}')
                for f in to_move:
                    f.replace(ppaths.nodata.joinpath(f.name))
                    #logger.info(f'moving {f.stem}')
                    #shutil.move(f,os.path.join(nodata_dir,fbase))  ## the above is cleaner. if it works remove this  
                    ## if in downloads, can remove angle files as well, but this is targeting brdf folder
                    #ppaths.ms.joinpath(f.name.replace('MTD.tif', 'MTD_angles.tif'))\
                    #.replace(ppaths.nodata.joinpath(f.name.replace('MTD.tif', 'MTD_angles.tif')))
                          
            elif params['move_no_data']['move_method'].startswith('flag'):
                for f in to_move:
                    alt= params['move_no_data']['move_method'].split('_')[1]
                    p = Path(f)
                    p.rename(Path(p.parent, f"{p.stem}_{alt}{p.suffix}"))
                
           
