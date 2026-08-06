# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

def get_orbit_data_as_pandas(fits_flname_read, GDF_NStars_per_stream=1, GDF_astro_constants=None, pos_scale=1.0, vel_scale=1.0, J_scale=1.0, T_scale=1.0):
    import astropy.io.fits as fits
    from astropy.table import Column, Table

    tab = fits.open(fits_flname_read)

    NStars_per_stream = GDF_NStars_per_stream

    labels = tab[2].header
    raw_data = tab[2].data

    labels_list = []
    for i in range(0,len(labels)):
        if 'TTYPE'+str(i) in labels:
            labels_list.append(labels['TTYPE'+str(i)])

    table = Table(raw_data,names=labels_list)
    nv = len(table)

    orig_datav = table.copy()


    labels = tab[3].header
    raw_data = tab[3].data

    labels_list = []
    for i in range(0,len(labels)):
        if 'TTYPE'+str(i) in labels:
            labels_list.append(labels['TTYPE'+str(i)])

    table = Table(raw_data,names=labels_list)
    nJ = len(table)

    orig_dataJ = table.copy()


    labels = tab[4].header
    raw_data = tab[4].data

    labels_list = []
    for i in range(0,len(labels)):
        if 'TTYPE'+str(i) in labels:
            labels_list.append(labels['TTYPE'+str(i)])

    table = Table(raw_data,names=labels_list)
    nt = len(table)

    orig_datat = table.copy()


    labels = tab[5].header
    raw_data = tab[5].data

    labels_list = []
    for i in range(0,len(labels)):
        if 'TTYPE'+str(i) in labels:
            labels_list.append(labels['TTYPE'+str(i)])

    table = Table(raw_data,names=labels_list)
    nO = len(table)

    orig_dataO = table.copy()


    labels = tab[6].header
    raw_data = tab[6].data

    labels_list = []
    for i in range(0,len(labels)):
        if 'TTYPE'+str(i) in labels:
            labels_list.append(labels['TTYPE'+str(i)])

    table = Table(raw_data,names=labels_list)
    na = len(table)

    orig_dataa = table.copy()



    labels = tab[1].header
    raw_data = tab[1].data

    labels_list = []
    for i in range(0,len(labels)):
        if 'TTYPE'+str(i) in labels:
            labels_list.append(labels['TTYPE'+str(i)])

    table = Table(raw_data,names=labels_list)
    n = len(table)

    orig_data = table.copy()

    assert nv == n, "The fits file must be sensible"
    assert nJ == n, "The fits file must be sensible"
    assert nt == n, "The fits file must be sensible"
    assert nO == n, "The fits file must be sensible"
    assert na == n, "The fits file must be sensible"


    physical_data = table.copy()
    Js_data = table.copy()
    thetas_data = table.copy()
    Omegas_data = table.copy()
    accels_data = table.copy()
    dJs_data = table.copy()
    dthetas_data = table.copy()
    targets_data = table.copy()


    del physical_data[[labels_list[:]][0]]
    del Js_data[[labels_list[:]][0]]
    del thetas_data[[labels_list[:]][0]]
    del Omegas_data[[labels_list[:]][0]]
    del accels_data[[labels_list[:]][0]]
    del dJs_data[[labels_list[:]][0]]
    del dthetas_data[[labels_list[:]][0]]
    del targets_data[[labels_list[:]][0]]

    # Expected inputs:
    # dis (distance in kpc), xl (Galactic longitude in radians), xb (Galactic latitude in radians)
    # vr (Heliocentric radial velocity in km/s),
    # ld (mu_l*cos(b), proper motion along Galactic longitude in mas/yr)
    # bd (mu_b, proper motion along Galactic latitude in mas/yr)
    for i in range(0,NStars_per_stream):
        ii = "%03d" % (i,)

        colname='dis' + ii
        var = Column(orig_data[colname], name = colname)
        var = var/pos_scale
        physical_data.add_column(var)

        colname='xl' + ii
        var = Column(orig_data[colname], name = colname)
        physical_data.add_column(var)

        colname='xb' + ii
        var = Column(orig_data[colname], name = colname)
        physical_data.add_column(var)

        colname='vr' + ii
        var = Column(orig_datav[colname], name = colname)
        var = var/GDF_astro_constants.vel_unit # put into units with G=1
        var = var/vel_scale
        physical_data.add_column(var)

        colname='ld' + ii
        var = Column(orig_datav[colname], name = colname)
        var = var/GDF_astro_constants.PM_conv_masyr_radGyr # put into units with G=1 (radians/Gyr)
        var = var/T_scale
        physical_data.add_column(var)

        colname='bd' + ii
        var = Column(orig_datav[colname], name = colname)
        var = var/GDF_astro_constants.PM_conv_masyr_radGyr # put into units with G=1 (radians/Gyr)
        var = var/T_scale
        physical_data.add_column(var)


    # The reference angles tp,tz,tr conjugate to Jp,Jz,Jr (useful for checks, if not available give dummy values!)
    for i in range(0,NStars_per_stream):
        ii = "%03d" % (i,)

        colname='tp' + ii
        var = Column(orig_datat[colname], name = colname)
        thetas_data.add_column(var)
        targets_data.add_column(var)

        colname='tz' + ii
        var = Column(orig_datat[colname], name = colname)
        thetas_data.add_column(var)
        targets_data.add_column(var)

        colname='tr' + ii
        var = Column(orig_datat[colname], name = colname)
        thetas_data.add_column(var)
        targets_data.add_column(var)


    # The reference actions Jp,Jz,Jr (useful for checks, if not available give dummy values!)
    for i in range(0,NStars_per_stream):
        ii = "%03d" % (i,)

        colname='Jp' + ii
        var = Column(orig_dataJ[colname], name = colname)
        var = var/J_scale
        Js_data.add_column(var)
        targets_data.add_column(var)

        colname='Jz' + ii
        var = Column(orig_dataJ[colname], name = colname)
        var = var/J_scale
        Js_data.add_column(var)
        targets_data.add_column(var)

        colname='Jr' + ii
        var = Column(orig_dataJ[colname], name = colname)
        var = var/J_scale
        Js_data.add_column(var)
        targets_data.add_column(var)


    # The reference frequencies Op,Oz,Or
    for i in range(0,NStars_per_stream):
        ii = "%03d" % (i,)

        colname='Op' + ii
        var = Column(orig_dataO[colname], name = colname)
        var = var/T_scale
        Omegas_data.add_column(var)

        colname='Oz' + ii
        var = Column(orig_dataO[colname], name = colname)
        var = var/T_scale
        Omegas_data.add_column(var)

        colname='Or' + ii
        var = Column(orig_dataO[colname], name = colname)
        var = var/T_scale
        Omegas_data.add_column(var)


    # The reference acceleration ax,ay,az
    for i in range(0,NStars_per_stream):
        ii = "%03d" % (i,)

        colname='ax' + ii
        var = Column(orig_dataa[colname], name = colname)
        var = var/(vel_scale*T_scale)
        accels_data.add_column(var)

        colname='ay' + ii
        var = Column(orig_dataa[colname], name = colname)
        var = var/(vel_scale*T_scale)
        accels_data.add_column(var)

        colname='az' + ii
        var = Column(orig_dataa[colname], name = colname)
        var = var/(vel_scale*T_scale)
        accels_data.add_column(var)

    physical = physical_data.to_pandas()
    targets = targets_data.to_pandas()

    feature_columns = []
    target_columns = []

    for i in range(0, NStars_per_stream):
        ii = "%03d" % (i,)
        # Position and velocity columns go to features
        feature_columns.extend([f'dis{ii}', f'xl{ii}', f'xb{ii}', f'vr{ii}', f'ld{ii}', f'bd{ii}'])
        # Actions go to targets
        target_columns.extend( [f'tp{ii}',  f'tz{ii}', f'tr{ii}', f'Jp{ii}', f'Jz{ii}', f'Jr{ii}'])

    # Create the feature and target DataFrames
    x_data = physical[feature_columns]
    y_data = targets[target_columns]


    # Get the number of feature columns
    num_xcolumns = len(feature_columns)
    tab.close()

    # Return in the format expected by PhysDataset
    return x_data, y_data, num_xcolumns
