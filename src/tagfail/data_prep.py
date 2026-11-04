from tagfail.utils import first_nonzero, last_nonzero
import numpy as np
import pandas as pd

INPUT_DIR = 'data/telemetry/nps/'
START_YEAR = 2009
END_YEAR = 2025

def numpyro_data(island: str, annual: bool = False) -> dict:
    """Load data for NumPyro"""

    collar_data = get_collar_data(island)

    # transpose into more useful format for numpyro 
    fate = collar_data['fate'].T
    addition = collar_data['addition'].T

    age = collar_data['collar_age'].T
    # age = (age - age.mean()) / age.std()
    # age = (age - age.min()) / (age.max() - age.min())
    age = age / 12

    # OPTIONAL: coarsen to annual
    if annual:
        fate = fate.groupby('year').max()
        addition = addition.groupby('year').max()

    # ENCOURAGED: set y=1 any time there is an addition AND move mortality to next month
    # get indices for this addition
    add_row, add_col = np.where(addition == 1)
    for r, c in zip(add_row, add_col):
        their_fate = fate.iloc[r, c]

        # move mortality to following month 
        if their_fate == 2:
            fate.iloc[r + 1, c] = 2

        # set y=1 for this month
        fate.iloc[r, c] = 1

    # create a numpy array of effort
    effort = np.any(fate != 0, axis=1).values * 1

    # some useful keys and dimensions
    years = fate.index.get_level_values('year').to_numpy()
    year_idx, year_key = pd.factorize(years)

    months = fate.index.get_level_values('month').to_numpy()
    month_idx, month_key = pd.factorize(months)

    year_count = len(year_key)
    month_count = len(month_key)
    _, fox_count = fate.shape

    # put everything into a dict
    data_dict = dict(y=fate.values, effort=effort, year=year_idx, 
                    addition=addition.values, year_count=year_count, 
                    month=month_idx, month_count=month_count,
                    fox_count=fox_count, age=age)

    return data_dict

def get_collar_data(island: str, summarized: bool = False) -> dict:
    """Load collar data for a given island."""

    # load the known fate data
    fate = load_fate(island)

    # filter fates to just this date range
    fate = fate.loc[:, fate.columns.get_level_values('year') >= START_YEAR]
    fate = fate.loc[:, fate.columns.get_level_values('year') <= END_YEAR]

    # after filtering, some ids are missing data. remove them
    fate = fate.loc[(fate == 1).max(axis=1)]

    # summarize for the binomial model
    if summarized:
        return summarize_fate_data(fate)

    # load collar addition data
    addition = load_collar_additions(fate)

    # load the age of the collar
    collar_age = get_collar_age(addition)

    # optional: recode fate 
    fate = fate.replace({0: 2}).fillna(0).astype(int)

    return dict(fate=fate, addition=addition, collar_age=collar_age)

def load_fate(island: str) -> pd.DataFrame:
    """Load monthly known-fate data into an (n, t) matrix."""

    # load both sets of telemetry records  
    old_telem = prep_old_telem(island) #
    new_telem = prep_new_telem(island)

    # lowest code takes priority {0: 'dead', 1: 'alive'}
    def pivot_records(df):
        return pd.crosstab(df.animalID, [df.year, df.month], df.code, aggfunc=min)

    # create the (n, t) matrix for each set of records then join them on animalID
    old_crosstab = pivot_records(old_telem)
    new_crosstab = pivot_records(new_telem)
    fates = old_crosstab.join(new_crosstab, how='outer')

    # option: only worry about the first mortality signal
    # TODO: consider keeping to better estimate mortality signal probability
    # first_deaths = first_death(fates.values, axis=1)
    # for i, pos in enumerate(first_deaths):
    #     if not np.isnan(pos):
    #         idx = int(pos)
    #         remaining_fates = fates.iloc[i, (idx + 1):]
    #         if any(remaining_fates == 1):
    #             column_indices = np.where(remaining_fates == 1)[0]
    #             fates.iloc[i, column_indices] = np.nan

    # columns of fate only show month-years with effort
    effort_df = make_effort_df(fates)
    full_df = effort_df.drop('effort', axis=1)

    # fill in the missing month-years through some fancy transposing 
    fates = (
        full_df.merge(fates.T.reset_index(), how='left')
            .set_index(['year', 'month'])
            .T
            .rename_axis('animalID')
    )

    return fates

def prep_old_telem(island: str, start_doy: str | None = None, 
                   end_doy: str | None = None) -> pd.DataFrame:
    """Wrangle the telemetry data from before 2016."""

    # read in the data
    old_telem = pd.read_csv(INPUT_DIR + 'tele16.csv')
    old_telem['lastMortCheck'] = pd.to_datetime(old_telem['lastMortCheck'])

    if start_doy:
        during_sampling = old_telem.lastMortCheck.dt.dayofyear.between(start_doy, end_doy)
        old_telem = old_telem.loc[~during_sampling].reset_index(drop=True)

    # filter: island and date
    island_name = get_island_name(island)
    old_telem = old_telem.loc[old_telem.siteDesc == island_name]
    old_telem = old_telem.loc[old_telem.lastMortCheck.dt.year > 2007] 
    old_telem = old_telem.loc[old_telem.lastMortCheck.dt.year < 2017]

    # filter: removal events (not mortality signal)
    is_not_mort = old_telem.mortMode.isna()
    is_remove = old_telem.locName.str.lower().str.contains('remove')
    old_telem = old_telem.loc[~((is_not_mort) & (is_remove))]

    # sort
    data = old_telem.sort_values('lastMortCheck').reset_index(drop=True)

    # add
    data['month'] = data['lastMortCheck'].dt.month

    # would you like calendar year or CMR year?
    # data['year'] = data['lastMortCheck'].dt.to_period('Q-OCT').dt.qyear
    data['year'] = data['lastMortCheck'].dt.year

    # recode
    data['code'] = np.where(data['mortMode'].isna(), 1, 0)

    return data

def get_island_name(island: str) -> str:
    """Convert code to appropriate full name."""

    name_dict = {'SRI': 'Santa Rosa Island', 'SMI': 'San Miguel Island'}
    try:
        island_name = name_dict[island]
    except KeyError:
        raise ValueError('island must be SRI or SMI')

    return island_name

def prep_new_telem(island: str, start_doy: str | None = None, 
                   end_doy: str | None = None) -> pd.DataFrame:
    """Wrangle the telemetry data from after 2016"""

    # read in the data
    new_telem = pd.read_csv(
        INPUT_DIR + 'tele25.csv', 
        dtype={'5PitTagNumber': str, 'locName': str, 'comments' :str}
    )

    # reformat
    new_telem['yearMonthDay'] = pd.to_datetime(new_telem.yearMonthDay)

    # filter
    if start_doy:
        during_sampling = new_telem.yearMonthDay.dt.dayofyear.between(start_doy, end_doy)
        new_telem = new_telem.loc[~during_sampling].reset_index(drop=True)

    island_name = get_island_name(island)
    new_telem = new_telem.loc[new_telem.siteDesc == island_name]

    # recode
    new_telem['code'] = new_telem.action.copy()

    # mortality signals
    mort_code = "0"
    new_telem['code'] = new_telem.code.replace({"Mortality signal": mort_code})
    new_telem['code'] = new_telem.code.replace({"Mortality signal;Carcass/collar collected (mortality confirmed)": mort_code})
    new_telem['code'] = new_telem.code.replace({"Mortality signal;Heard by flight telemetry;Heard by ground telemetry": mort_code})

    # live signals
    live_code = "1"
    new_telem.loc[new_telem['code'].str.contains("Heard by ground telemetry"), 'code'] = live_code
    new_telem.loc[new_telem['code'].str.contains("Heard by flight telemetry"), 'code'] = live_code
    new_telem['code'] = new_telem.code.replace({"Fox heard from another island": live_code})
    new_telem['code'] = new_telem.code.replace({"Fox heard from another island;Visual of fox": live_code})

    # these all feel like "not detected by telemetry" data
    other_code = np.nan
    new_telem['code'] = new_telem.code.replace({"Captured- no collar action": other_code})
    new_telem['code'] = new_telem.code.replace({"Collar added": other_code})
    new_telem['code'] = new_telem.code.replace({"Collar switched": other_code})
    new_telem['code'] = new_telem.code.replace({"Collar removed": other_code})
    new_telem['code'] = new_telem.code.replace({"Visual of fox": other_code})
    new_telem['code'] = new_telem.code.replace({"Collar switched;Collar retrieved, no confirmed mortality": other_code})
    new_telem['code'] = new_telem.code.replace({"Suspected false mortality mode": other_code})
    new_telem['code'] = new_telem.code.replace({"Collar added;Collar retrieved, no confirmed mortality": other_code})
    new_telem['code'] = new_telem.code.replace({"Suspected false mortality mode;Visual of fox": other_code})
    new_telem['code'] = new_telem.code.replace({"Visual of fox;Captured- no collar action": other_code})

    # I'm not sure what to do with these
    new_telem['code'] = new_telem.code.replace({"Collar retrieved, no confirmed mortality": other_code})
    new_telem['code'] = new_telem.code.replace({"Carcass/collar collected (mortality confirmed)": other_code})
    new_telem['code'] = new_telem.code.replace({"Mortality signal;Collar retrieved, no confirmed mortality": other_code})

    # here appears to a specific error
    bad_day = (new_telem.animalID == 'M134') & (new_telem.yearMonthDay == '2023-11-12')
    new_telem.loc[bad_day, 'code'] = other_code

    # here also appears to be a specific error
    bad_day = (new_telem.animalID == 'M193') & (new_telem.yearMonthDay == '2025-07-27')
    new_telem.loc[bad_day, 'code'] = other_code

    # filter dummy and convert code to int
    new_telem = new_telem.loc[~new_telem.code.isna()].reset_index(drop=True)
    new_telem['code'] = new_telem.code.astype(int)

    # filter out dummy codes
    new_telem = new_telem.loc[new_telem.animalID != 'No Match']

    # add
    new_telem['month'] = new_telem.yearMonthDay.dt.month

    # would you like calendar year or CMR year?
    # new_telem['year'] = new_telem['yearMonthDay'].dt.to_period('Q-JUL').dt.qyear
    new_telem['year'] = new_telem['yearMonthDay'].dt.year

    return new_telem

def first_death(arr: np.ndarray, axis: int, invalid_val=np.nan) -> np.ndarray:
    """First mortality signal along an axis."""
    mask = arr == 0
    return np.where(mask.any(axis=axis), mask.argmax(axis=axis), invalid_val)

def make_effort_df(fate_df: pd.DataFrame) -> pd.DataFrame:
    """Return table where row is month-year with column indicating effort"""

    # which dates had effort?
    effort_df = (fate_df.isna().max(axis=0) * 1).rename('effort').reset_index()

    # start and end for full range
    start_year, start_month = fate_df.columns.min()
    end_year, end_month = fate_df.columns.max()
    start_date = f'{start_year}-{start_month}-01'
    end_date = f'{end_year}-{end_month}-01'

    # what's the full range of possible dates?
    full_seq = pd.date_range(start_date, end_date, freq='MS')
    full_df = pd.DataFrame({'year': full_seq.year, 'month': full_seq.month})

    # create a vector indicating whether there was effort in that year
    effort_df = full_df.merge(effort_df, how='left')
    effort_df['effort'] = effort_df['effort'].fillna(0).astype(int)

    return effort_df

def summarize_fate_data(fate_data: pd.DataFrame) -> pd.DataFrame:
    """Summarize the individual level data into binomial format."""

    survived = fate_data.diff(axis=1) == 0
    died = fate_data.diff(axis=1) == -1

    total_survived = survived.sum(axis=0).rename('total_survived')[1:]
    total_died = died.sum(axis=0).rename('total_died')[1:]
    total = (total_survived + total_died).rename('total')

    return pd.DataFrame([total_survived, total]).T.reset_index()

def load_collar_additions(fate_df: pd.DataFrame) -> pd.DataFrame:
    """Return table where row is animal and column is month-year of addition"""

    events = load_events()

    # filter
    events = events.loc[events.animalID.isin(fate_df.index.values)]

    # add 
    events['code'] = events['collarAction'].replace({'Switch': 0, 'Add': 1, 'Remove': 2})
    events['month'] = events.startDate.dt.month
    events['year'] = events.startDate.dt.year

    # pivot such that lowest codes correspond to add/switch (two kinds of add)
    codes = pd.crosstab(
        events.animalID,
        [events.year, events.month],
        events.code,
        aggfunc='min'
    )

    # fill in zeros for dates with no additions
    full_df = fate_df.columns.to_frame().reset_index(drop=True)
    codes = full_df.merge(codes.T.reset_index(), how='left').set_index(['year', 'month']).T

    # create table 
    collar_added = ((codes == 0) | (codes == 1)) * 1

    # some animals in fate_df are not represented in events table 
    # (typically those before 2009)
    animals_to_add = fate_df.index[~fate_df.index.isin(collar_added.index)].to_numpy()

    # some animals have no "add" event
    no_add_event = collar_added.index[collar_added.sum(axis=1) == 0].to_numpy()
    collar_added = collar_added.drop(no_add_event, axis=0)
    animals_to_add = np.concat([animals_to_add, no_add_event])

    # create an empty df for these guys 
    to_append = pd.DataFrame(0, index=animals_to_add, columns=collar_added.columns)
    collar_added = pd.concat([collar_added, to_append]).sort_index()

    # ensure that each first signal corresponds to an add
    first_signal = np.argmax(~np.isnan(fate_df), axis=1)
    for i, t in enumerate(first_signal):
        collar_added.iloc[i, t] = 1
        collar_added.iloc[i, t - 1] = 0

    # # for these ones, just say the first transmission is the addition 
    # their_fates = fate_df.loc[animals_to_add].values
    # first_signal = np.argmax(~np.isnan(their_fates), axis=1)

    # for i, t in enumerate(first_signal):
    #     to_append.iloc[i, t] = 1

    # # create final table
    # collar_added = pd.concat([collar_added, to_append]).sort_index()

    # # but wait, there's more!
    # first_signal = np.argmax(~np.isnan(fate_df), axis=1)
    # first_add = np.argmax(collar_added == 1, axis=1)

    # bad_indices = np.where(first_add > first_signal)[0]
    # their_first_signal = first_signal[bad_indices]
    # for i, t in zip(bad_indices, their_first_signal):
    #     collar_added.iloc[i, t] = 1

    return collar_added

def load_history():

    # read in the collar events
    history = pd.read_csv(INPUT_DIR + '/collar_history.csv')

    # reformat
    history['collarStartDate'] = pd.to_datetime(history['collarStartDate'])
    history['collarEndDate'] = pd.to_datetime(history['collarEndDate'])

    return history

def load_events():

    # read in the collar events
    events = pd.read_csv(INPUT_DIR + '/collar_events.csv')

    # reformat
    events['startDate'] = pd.to_datetime(events['startDate'])

    return events

def load_mort():

    # read in
    mort = pd.read_csv('data/telemetry/nps/' + 'mort.csv')

    # optional: remove     
    # mort = mort.loc[~mort.wildFoxID.isna()].reset_index(drop=True)

    # fix these godforsaken dates  
    mort.loc[mort.dateCarcassCollarFound == 'never found', 'dateCarcassCollarFound'] = pd.NA
    mort['dateCarcassCollarFound'] = mort.dateCarcassCollarFound.astype(float)
    mort['dateCarcassCollarFound'] = pd.to_datetime(mort.dateCarcassCollarFound, unit='D', origin="1899-12-30")

    mort.loc[mort.dateFirstHeardInMortMode == 'TBD', 'dateFirstHeardInMortMode'] = pd.NA
    mort.loc[mort.dateFirstHeardInMortMode == '09/17/17', 'dateFirstHeardInMortMode'] = pd.NA
    mort['dateFirstHeardInMortMode'] = mort['dateFirstHeardInMortMode'].astype(float)
    mort['dateFirstHeardInMortMode'] = pd.to_datetime(mort.dateFirstHeardInMortMode, unit='D', origin="1899-12-30")

    return mort 

def get_pit_id_key():

    # TODO: is the events table the best place to get this?

    collar_events = pd.read_csv(INPUT_DIR + 'collar_events.csv')

    # filter NA Pittags and NA animalIDs
    collar_events = collar_events.loc[~collar_events['animalID'].isna()].reset_index(drop=True)
    collar_events = collar_events.loc[~collar_events['fullPitTagNumber'].isna()].reset_index(drop=True)

    # I think Pittag 985113005968359 should be IF02, not IF08
    collar_events.loc[collar_events.fullPitTagNumber == '985113005968359', 'animalID'] = 'IF02'

    # this pittag looks like it was entered incorrectly 
    collar_events.loc[collar_events.fullPitTagNumber == '98900100123813', 'fullPitTagNumber'] = '989001000123813'

    # these animals have both a TORY or IF ID and a M/F ID. replace
    collar_events.loc[collar_events.fullPitTagNumber == '982000363798521', 'animalID'] = 'M196'
    collar_events.loc[collar_events.fullPitTagNumber == '982000363811709', 'animalID'] = 'M172'
    collar_events.loc[collar_events.fullPitTagNumber == '985113002752025', 'animalID'] = 'M194'
    collar_events.loc[collar_events.fullPitTagNumber == '985113005742466', 'animalID'] = 'M190'
    collar_events.loc[collar_events.fullPitTagNumber == '989001000124051', 'animalID'] = 'M191'

    # these Pittags appear to have a wrong animalID in the collar event table.
    # TODO sleuth correct animal ID later from a different table  
    bad_tags = ['985113007296851', '985113005968124', '985113002179694', '985113009231828']
    collar_events = collar_events.loc[~collar_events.fullPitTagNumber.isin(bad_tags)]

    # create a key
    pit_id_key = collar_events[['animalID', 'fullPitTagNumber']].drop_duplicates()
    pit_id_key.columns = ['animalID', 'Pittag']

    return pit_id_key

# def get_collar_removals(fate_df):

#     input_dir = get_input_dir()
#     events = pd.read_csv(input_dir + '/collar_events.csv')
#     events['startDate'] = pd.to_datetime(events['startDate'])

#     events = events.loc[events.siteDesc == 'Santa Rosa Island']
#     events = events.loc[events.animalID.isin(fate_df.index.values)]

#     switch_code = 0
#     add_code = 1
#     remove_code = 2
#     events['code'] = events['collarAction'].replace(
#         {'Switch': switch_code, 'Add': add_code, 'Remove': remove_code}
#     )

#     events['month'] = events.startDate.dt.month
#     events['year'] = events.startDate.dt.year

#     history = pd.read_csv(input_dir + '/collar_history.csv')
#     history['collarStartDate'] = pd.to_datetime(history['collarStartDate'])
#     history['collarEndDate'] = pd.to_datetime(history['collarEndDate'])

#     history = history.loc[history.animalID.isin(fate_df.index.values)]

#     # filter out animals in the events table
#     # TODO: check assumption that history and events same for foxes in both tables
#     history = history.loc[~history.animalID.isin(events.animalID)]

#     # check that there's one row per animal
#     assert history.animalID.nunique() == history.shape[0]


#     history_adds = history[['animalID', 'collarStartDate']]
#     history_adds['month'] = history_adds['collarStartDate'].dt.month
#     history_adds['year'] = history_adds['collarStartDate'].dt.year
#     history_adds['code'] = add_code
#     history_adds = history_adds.rename(columns={'collarStartDate': 'startDate'})

#     history_removes = history.loc[history.collarFate == 'Removed'].reset_index(drop=True)
#     history_removes = history_removes[['animalID', 'collarEndDate']]
#     history_removes['month'] = history_removes['collarEndDate'].dt.month
#     history_removes['year'] = history_removes['collarEndDate'].dt.year
#     history_removes['code'] = remove_code
#     history_removes = history_removes.rename(columns={'collarEndDate': 'startDate'})

#     history_to_add = pd.concat([history_adds, history_removes])

#     events_subset = events[['animalID', 'startDate', 'code', 'year', 'month']]

#     collar_info = pd.concat([history_to_add, events_subset]).reset_index()

#     codes = pd.crosstab(
#         collar_info.animalID,
#         [collar_info.year, collar_info.month],
#         collar_info.code,
#         aggfunc='min'
#     )

#     full_df = fate_df.columns.to_frame().reset_index(drop=True)
#     codes = full_df.merge(codes.T.reset_index(), how='left').set_index(['year', 'month']).T

#     fate_ids = fate_df.index.values
#     animals_to_add = fate_ids[~np.isin(fate_ids, codes.index)]
#     to_append = pd.DataFrame(index=animals_to_add, columns=codes.columns)
#     codes = pd.concat([codes, to_append]).sort_index()#.fillna(0).astype(int)

#     collar_removed = (codes == 2) * 1

#     return collar_removed

def get_collar_age(collar_added: pd.DataFrame) -> np.ndarray:
    """Create matrix of ages for each collar."""

    # fill indices before collar with NA
    add_recoded = collar_added.copy()
    first_collar = np.argmax(add_recoded == 1, axis=1)

    for i, t in enumerate(first_collar):
        add_recoded.iloc[i, :t] = None

    # add an NA every time there's a new collar and replace the intermediate periods with 1
    add_recoded = add_recoded.replace({1: None}).replace({0.0: 1.0}).values

    # some rows (e.g., collared once at first occasion) have no NA's
    add_recoded = np.column_stack((np.full(add_recoded.shape[0], np.nan), add_recoded)).astype(float)

    # storage for age
    collar_age = np.zeros_like(add_recoded)

    # Cumulative sum that resets every time it hits an NA
    # Source - https://stackoverflow.com/a/18197211
    # Posted by emprice
    # Retrieved 2026-10-01, License - CC BY-SA 3.0
    for i, v in enumerate(add_recoded):
        n = np.isnan(v)
        a = ~n
        c = np.cumsum(a)
        d = np.diff(np.concatenate(([0.], c[n])))
        v[n] = -d
        collar_age[i] = np.cumsum(v)

    # remove negative values, and ignore the dummy column
    collar_age = np.abs(collar_age)[:, 1:]
    return collar_age

def print_statistics(data):
    fate = data['fate']

    total_collars, total_occasions = fate.shape
    death_recorded = np.any(fate == 2, axis=1)

    total_dead = death_recorded.sum()
    total_censored = total_collars - total_dead

    first_signal = first_nonzero(fate.loc[death_recorded].values, axis=1)
    first_dead_signal = np.argmin(fate.loc[death_recorded].values != 2, axis=1)

    months_between = first_dead_signal - first_signal
    years_between = months_between / 12
    surv_stat = years_between.mean()

    time_frame = np.ptp(fate.columns.get_level_values('year').values)
    months_with_effort = np.any(fate != 0, axis=0).sum()
    months_without_effort = np.all(fate == 0, axis=0).sum()

    print(f'number of months with effort                 : {months_with_effort}')
    print(f'number of months without effort              : {months_without_effort}')
    print(f'number of tags with a mortality signal       : {total_dead}')
    print(f'number of censored tags                      : {total_censored}')
    print(f'mean years between first signal and mortality: {surv_stat:.2f}')

    return None

if __name__ == '__main__':
    print('\nSan Miguel', '=' * 60)
    smi_data = get_collar_data('SMI')
    print_statistics(smi_data)

    print('\nSanta Rosa', '=' * 60)
    sri_data = get_collar_data('SRI')
    print_statistics(sri_data)

