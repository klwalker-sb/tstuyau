import calendar
from calendar import month_abbr, monthrange
from collections import namedtuple
from datetime import datetime, timedelta, timezone
#from datetime import UTC  ## only for >= Python 3.11
from pathlib import Path

import geopandas as gpd
import geowombat as gw
import numpy as np
import pandas as pd

from ..handler import logger
from .constants import FILENAME_DATE_INDEX
from .utils import expand_sensors, get_sensor_family_from_filename


def date_str_to_utc(date_str):
    '''<YYYY-MM-DD> string -> tz-aware (UTC) datetime.'''
    return datetime.strptime(date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)

    
def get_date_range(year,period,params,return_type='ymd',padded=False):
    '''returns start and stop dates for mapping period 
    
    The year is the starting year if period spans more than one year
    <period> can be 'yr', 'wet' or 'dry' based on seasonal <calendar> parameters (which are in julien doy)
        or a quarter ('Q1','Q2','Q3','Q4') or a single month ('Jan','Feb','Mar',etc) or multiple months ('NovDec','JanMar')
              (note: months must be consecutive and inclusive. 'JanMar' will behave the same as 'JanFebMar')
    
    if return_type is 'doy', returns int in format YYYYdoy
    otherwise returns strings in format YYYY-MM-DD 
    '''

    ## start of the year is the first day of the starting calendar month
    start_of_yr = datetime(year, params['calendar']['first_mo'], 1, tzinfo=timezone.utc)
    ## end of the year is 364 days from the start of the year
    end_of_yr = datetime(year, params['calendar']['first_mo'], 1, tzinfo=timezone.utc) + timedelta(364)
    
    if period == 'yr':
        start_date = start_of_yr
        end_date = end_of_yr

    elif any(month in period for month in ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']):
        ## match month to month in calendar package to get date range info
        month1_num = list(month_abbr).index(period[:3])   ## gives index location (should = normal month num since sequence in calendar starts with a blank)
        if month1_num >= params['calendar']['first_mo']:
            start_yr = year
        else:
            start_yr = year + 1
        start_date = datetime(start_yr, month1_num, 1, tzinfo=timezone.utc)
        ## if single month, end month is same as start month. But period can be range (e.g. 'JanMar') 
        end_month = month1_num if len(period) == 3 else list(month_abbr).index(period[-3:])
        if end_month >= params['calendar']['first_mo']:
            end_yr = year
        else:
            end_yr = year + 1
        last_day = monthrange(end_yr, end_month)[1]
        end_date = datetime(end_yr, end_month, last_day, tzinfo=timezone.utc)
    elif any (q in period for q in ['Q1','Q2','Q3','Q4']):
        quarter = int(period.split('Q')[1][0])
        qend = quarter * 91 - 1
        qstart = qend - 91

        start_date = datetime(year, params['calendar']['first_mo'], 1, tzinfo=timezone.utc) + timedelta(qstart)
        end_date = datetime(year, params['calendar']['first_mo'], 1, tzinfo=timezone.utc) + timedelta(qend)
    else:
        if period == 'wet':
            doys = [int(params['calendar']['start_wet']), int(params['calendar']['end_wet'])]

        elif period == 'dry':
            doys = [int(params['calendar']['start_dry']), int(params['calendar']['end_dry'])]
        
        if padded:
            doys = [doys[0] - params['feature_model']['pheno_pad_days'][0], doys[1] + params['feature_model']['pheno_pad_days'][1]]

        if datetime((int(year) + 1), 1, 1, tzinfo=timezone.utc) + timedelta(days=doys[0] - 1) > end_of_yr:
            start_date = datetime((int(year)), 1, 1, tzinfo=timezone.utc) + timedelta(days=(doys[0] - 1))
        else:
            start_date = datetime((int(year) + 1), 1, 1, tzinfo=timezone.utc) + timedelta(days=(doys[0]  - 1))

        if datetime((int(year) + 1), 1, 1, tzinfo=timezone.utc) + timedelta(days=doys[1] - 1) > end_of_yr:
            end_date = datetime((int(year)), 1, 1, tzinfo=timezone.utc) + timedelta(days=(doys[1] - 1))
        else:
            end_date = datetime((int(year) + 1), 1, 1, tzinfo=timezone.utc) + timedelta(days=(doys[1] - 1))

    if return_type == 'doy':
        return int(start_date.strftime("%Y%j")), int(end_date.strftime("%Y%j"))
    else:
        return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")

def get_img_date(img, ts_type, img_type):
    '''Returns image date as a YYYYdoy string from an image filename
    Currently works with Landsat, Sentinel and CHIRPS '''
    img_base = Path(img).stem if '.' in img else img

    if 'sm' in ts_type.lower():             # smoothed images are already named YYYYdoy
        return img_base

    if 'CHIRPS' in img_type:                # chirps-v3.0.YYYY.MM.<n>.tif; n = pentad / dekad number, or day
        step = {'pentad': 5, 'dekad': 10, 'daily': 1}[img_type.split('-')[1]]
        parts = img_base.split('.')
        year, month, n = int(parts[2]), int(parts[3]), int(parts[4])
        day = min(n * step, monthrange(year, month)[1])     # last pentad/dekad stops at month end (incl. leap Feb)
        return datetime(year, month, day, tzinfo=timezone.utc).strftime('%Y%j')

    if not expand_sensors(img_type):
        logger.warning(f'Unrecognized img_type {img_type!r} (ts_type={ts_type!r}): use a SENSORS key or CHIRPS-<pentad|dekad|daily>')
        return None
    
    # raw Sentinel-2 downloads have the date in token 2; everything else (incl. brdf output) uses FILENAME_DATE_INDEX
    is_s2_download = get_sensor_family_from_filename(img_base) == 'sentinel-2' and 'brdf' not in img_base
    pos = 2 if is_s2_download else FILENAME_DATE_INDEX
    dt = datetime.strptime(img_base.split('_')[pos][:8], '%Y%m%d')
    return dt.strftime('%Y%j')

def doy_to_month_array_vals(doy_array, year):
    """
    <doy_array> is a np array with values as integers representing day of year
    converts to array with values as integers representing month that doy falls in
    """
    is_leap = calendar.isleap(year)
    days_in_month = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    # cumulative day-of-year at the END of each month
    cum_days = np.cumsum(days_in_month)  # e.g. [31, 59, 90, ...]  or [31, 60, 91, ...]
    ## get index of the first cumulative value that is >= doy -- add 1 to conver to month 1-12
    month_array = np.searchsorted(cum_days, doy_array, side='left') + 1
    
    return month_array.astype('uint8')

def _period_label(start, end):
    '''Label from the real start/end of a period (before clipping), sortable as text:
    one month -> '202007'; a Jan-Dec year -> '2019'; anything longer -> '201907-202006'.'''
    if (start.year, start.month) == (end.year, end.month):
        return f'{start:%Y%m}'
    if (start.month, end.month, start.year) == (1, 12, end.year):
        return f'{start:%Y}'
    return f'{start:%Y%m}-{end:%Y%m}'

def get_period_table(first_date, last_date, stacking, params):
    '''Returns list of tuples [(label, start, end)] of periods overlapping first_date..last_date.
    <year_start> is the first month of the mapping year (passed in from params['calendar']['first_mo'])
    <first_date> and <last_date> are date_time objects for the full span of the period to be mapped
    <stacking> is the period of division for the mapping period. 
        None = no division
        'monthly' = the 12 months of each mapping year, starting at <year_start>
        'annual' / 'wet' / 'dry' / 'Q1' / 'JanMar' ...: one per mapping year. 
             all come from get_date_range, so they line up with the other map products.
    '''
    if stacking is None:
        return [('all', first_date, last_date)]
    year_start = params['calendar']['first_mo']
    if stacking == 'monthly':
        names = [month_abbr[(year_start - 1 + i) % 12 + 1] for i in range(12)]
    else:
        names = ['yr' if stacking == 'annual' else stacking]
    table = []
    for y in range(first_date.year - 1, last_date.year + 1):       # -1: a mapping year starting last year can reach into first
        for name in names:
            s, e = (pd.Timestamp(x).tz_localize(None) for x in get_date_range(y, name, params))
            if e >= first_date and s <= last_date:
                table.append((_period_label(s, e), max(s, first_date), min(e, last_date)))
    return table

def assign_obs_to_periods(groups, periods):
    '''{label: [((date, sensor), files), ...]} in date order; observations outside every period are dropped.'''
    by_period = {lab: [] for lab, _, _ in periods}
    for (date, sensor), gfiles in sorted(groups.items()):
        d = pd.Timestamp(date)
        for lab, s, e in periods:
            if s <= d <= e:
                by_period[lab].append(((date, sensor), gfiles))
                break
    return by_period

def query_frame_date(df_clip, year1, year2, params, method):
    return df_clip.query(f"(datetimes >= '{year1}-{params[method]['start']}') & (datetimes <= '{year2}-{params[method]['end']}')")


def year_to_index(dft, year1, year2, params, method):
    """
    Gets indices for a year-to-year time slice
    """
    # Add 1 because the time indexes start with 1 and are sliced by DataArray.sel(time=<>)
    return dft[f"{year1}-{params[method]['start']}":f"{year2}-{params[method]['end']}"].image_index.values + 1


def get_grid_years(time_names):
    return np.unique(np.array([dt.year for dt in time_names]))


def time_names_to_frame(time_names):
    return pd.DataFrame(data=range(len(time_names)), columns=['image_index'], index=time_names)


def get_sample_years(df, image_name, time_names):

    grid_years = get_grid_years(time_names)
    dft = time_names_to_frame(time_names)
    # Clip the samples to the current grid
    with gw.open(image_name) as src:
        df_clip = gpd.clip(df.to_crs(src.crs), src.gw.geodataframe)
    df_clip.sort_values(by=['datetimes'], inplace=True)
    return grid_years, dft, df_clip


def filter_tile_groups(tile_list, start, end):
    """
    Filters a list of tile groups (<tile_list>, list) by date parameters (<start> and <end>, str (yyyy-mm-dd))
    Returns filtered groups (list)
    """

    # Get the Julian days
    start_jd = datetime.strptime(start, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    end_jd = datetime.strptime(end, '%Y-%m-%d').replace(tzinfo=timezone.utc)

    # Filter the list by the requested time slice
    return [fn_tuple[1] for fn_tuple in tile_list
            if (datetime.strptime(str(fn_tuple[0]), '%Y%j').replace(tzinfo=timezone.utc) >= start_jd)
            and (datetime.strptime(str(fn_tuple[0]), '%Y%j').replace(tzinfo=timezone.utc) <= end_jd)]


def date_attrs_to_datetime(year, month, day):
    return datetime.strptime(f"{year:d}-{month}-{day}", '%Y-%m-%d').replace(tzinfo=timezone.utc)

def julian_attrs_to_datetime(jd):
    return datetime.strptime(str(jd), '%Y%j').replace(tzinfo=timezone.utc)

def date_to_julian(date):
    """
    Converts a date (<date>, datetime | str:'yyyymmdd') to Day-of-year and Julian day
    Returns [0]] Day-of-year [1] Julian day (str)
    """

    if isinstance(date, datetime):
        dt = date
    else:
        dt = datetime.strptime(date, '%Y%m%d').replace(tzinfo=timezone.utc)
    doy = dt.timetuple().tm_yday
    jdr = f"{dt.timetuple().tm_year:d}{doy:03d}"
    return doy, jdr

def check_day_dist(dta, dtb, max_days):
    """
    Checks if two dates (<dta> and <dtb>,datetime objects) fall within a day range (<max_days>, int)
    Returns bool
    """
    # Get the maximum number of days in the current month
    max_month_days = monthrange(dta.year, dtb.month)[1]
    month_day = min(dtb.day, max_month_days)

    dtc = datetime.strptime(f'{dta.year}-{dtb.month}-{month_day}', '%Y-%m-%d').replace(tzinfo=timezone.utc)

    if abs(dta - dtc).days <= max_days:
        return True

    # Get the maximum number of days in the current month
    max_month_days = monthrange(dta.year-1, dtb.month)[1]
    month_day = min(dtb.day, max_month_days)

    dtc = datetime.strptime(f'{dta.year-1}-{dtb.month}-{month_day}', '%Y-%m-%d').replace(tzinfo=timezone.utc)

    if abs(dta - dtc).days <= max_days:
        return True

    # Get the maximum number of days in the current month
    max_month_days = monthrange(dta.year+1, dtb.month)[1]
    month_day = min(dtb.day, max_month_days)

    dtc = datetime.strptime(f'{dta.year+1}-{dtb.month}-{month_day}', '%Y-%m-%d').replace(tzinfo=timezone.utc)

    return abs(dta - dtc).days <= max_days


def prepare_x(X, start, end, skip):

    """
    Prepares the X data for modelling

    Args:
        X (list): A list of datetime objects.
        start (str): The desired times series start date.
        end (str): The desired times series end date.
        skip (int): The time series skip interval.

    Returns:
        X information (namedtuple)
    """

    start_dt = datetime.strptime(start, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(end, '%Y-%m-%d').replace(tzinfo=timezone.utc)

    xd = [1000]
    dist = 1000
    for i in range(1, len(X)):
        dist += (X[i] - X[i - 1]).days
        xd.append(dist)

    xd = np.ascontiguousarray(np.array(xd, dtype='float64'))

    indices_series = pd.Series(xd, index=pd.DatetimeIndex(X))

    # Remove duplicate rows
    indices_series = indices_series[~indices_series.index.duplicated()]

    dates = indices_series.index.to_pydatetime()

    # Resample the uneven dates to a daily series
    indices_series_daily = indices_series.resample('D').interpolate('linear')

    xd_smooth = np.ascontiguousarray(indices_series_daily.values, dtype=np.float64)
    dates_smooth = indices_series_daily.index.to_pydatetime()

    start_orig_idx = np.argmin(np.abs(dates - start_dt))
    end_orig_idx = np.argmin(np.abs(dates - end_dt))

    skip_orig_idx = np.array([i for i in range(indices_series.shape[0])
                              if start_dt <= indices_series.index[i].to_pydatetime() <= end_dt],
                             dtype='uint64')

    start_idx = np.argmin(np.abs(dates_smooth - start_dt))
    end_idx = np.argmin(np.abs(dates_smooth - end_dt))

    py_dates_slice = dates_smooth[start_idx:end_idx]

    ###########################################################################################
    interp_idx = np.array([dtidx for dtidx in range(dates_smooth.shape[0])
                           if (dates_smooth[dtidx].timetuple().tm_mday == 1) or
                           (dates_smooth[dtidx].timetuple().tm_mday % skip == 0)],
                          dtype='uint64')

    xd_interp = xd_smooth[interp_idx]

    interp_start_idx = np.argmin(np.abs(dates_smooth[interp_idx] - start_dt))
    interp_end_idx = np.argmin(np.abs(dates_smooth[interp_idx] - end_dt))

    skip_interp_idx = np.arange(interp_start_idx, interp_end_idx+1)

    skip_interp_slice = dates_smooth[interp_idx][skip_interp_idx]
    ###########################################################################################

    # Get the indices for the time series interval
    skip_idx = np.array([dtidx for dtidx in range(py_dates_slice.shape[0])
                         if (py_dates_slice[dtidx].timetuple().tm_mday == 1) or
                         (py_dates_slice[dtidx].timetuple().tm_mday % skip == 0)],
                        dtype='uint64')

    XInfo = namedtuple('XInfo', 'xd xd_smooth xd_interp skip_interp_idx skip_interp_slice dates dates_smooth start_orig_idx end_orig_idx skip_orig_idx start_idx end_idx skip_idx skip_orig_slice skip_slice')

    return XInfo(xd=xd,
                 xd_smooth=xd_smooth,
                 xd_interp=xd_interp,
                 skip_interp_idx=skip_interp_idx,
                 skip_interp_slice=skip_interp_slice,
                 dates=dates,
                 dates_smooth=dates_smooth,
                 start_orig_idx=start_orig_idx,
                 end_orig_idx=end_orig_idx,
                 skip_orig_idx=skip_orig_idx,
                 start_idx=start_idx,
                 end_idx=end_idx,
                 skip_idx=skip_idx,
                 skip_orig_slice=dates[skip_orig_idx],
                 skip_slice=py_dates_slice[skip_idx])
