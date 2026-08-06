# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import os
from collections.abc import Mapping

import numpy as np
import pandas as pd
import torch
from torch.utils.data import dataset

from nestynet.default_setup import global_seed

try:
    import nestynet_extras
except ModuleNotFoundError:
    nestynet_extras = None


def Isochrone_Analytic_fun_local(SetOfStars,M_iso,b_iso, tiny=1.0e-10):
    # Some Convenience functions
    def replace_slice(a,b,condition):
        mask = (condition).float()
        return mask*b + (1 - mask)*a

    def replace_slice_val(a,val,condition):
        mask = (condition).float()
        return mask*val + (1 - mask)*a

    def switch_slice(a,b,switch):
        mask = switch.float()
        return mask*b + (1 - mask)*a,mask*a + (1 - mask)*b

    x=SetOfStars[...,0:1]
    y=SetOfStars[...,1:2]
    z=SetOfStars[...,2:3]
    vx=SetOfStars[...,3:4]
    vy=SetOfStars[...,4:5]
    vz=SetOfStars[...,5:6]

    r2 = x**2+y**2+z**2
    r  = torch.sqrt(r2)
    r_soft = torch.sqrt(b_iso**2+r2)
    R2 = x**2+y**2
    R  = torch.sqrt(R2)
    phi= torch.atan2(y,x)
    v2 = vx**2+vy**2+vz**2
    torch.sqrt(v2)
    vR = (x*vx+y*vy)/R

    Lx = y*vz-z*vy
    Ly = z*vx-x*vz
    Lz = x*vy-y*vx

    L2 = Lx**2+Ly**2+Lz**2
    L  = torch.sqrt(L2)

    pot= -M_iso/(b_iso+r_soft)
    E  = pot+0.5*v2
    mask_unbound = (E > -tiny)
    E = replace_slice_val(E,-tiny,mask_unbound) # NOTE!!! energy of unbound orbits is fudged here to avoid numerical problems below

    J2 = L - torch.abs(Lz)
    J3 = M_iso/torch.sqrt(-2.0*E)-0.5*(L+torch.sqrt(L2+4*M_iso*b_iso))
    J3 = replace_slice_val(J3,tiny,torch.isnan(J3))


    #Frequencies
    Omegar= (-2.0*E)**1.5/M_iso
    Omegar=replace_slice_val(Omegar,0.0,torch.isnan(Omegar))
    Omegaz= 0.5*(1.0+L/torch.sqrt(L2+4.0*M_iso*b_iso))*Omegar
    Omegap= Omegaz.clone()

    indx= (Lz < 0.0)
    Omegap = replace_slice(Omegap,-Omegap,indx)

    #Angles
    c  = -M_iso/2.0/E-b_iso
    e  = torch.sqrt( 1.0 - L2/M_iso/c*(1.0+b_iso/c) )

    if b_iso == 0.0:
        coseta = 1.0/e*(1.0-torch.sqrt(r2)/c)
    else:
        s= 1.0+torch.sqrt(1.0+r2/b_iso**2)
        coseta= 1.0/e*(1.0-b_iso/c*(s-2.0))

    coseta = torch.clamp(coseta, min=-1.0,max=1.0)
    eta= torch.acos(coseta)
    costheta= z/r
    sintheta= R/r
    vrindx= ((vR*sintheta+vz*costheta) < 0.0)
    eta = replace_slice(eta,2.0*torch.pi-eta,vrindx)
    angler= eta-e*c/(c+b_iso)*torch.sin(eta)
    tan11= torch.atan(torch.sqrt((1.0+e)/(1.0-e))*torch.tan(0.5*eta))
    tan12= torch.atan(torch.sqrt((1.0+e+2.0*b_iso/c)/(1.0-e+2.0*b_iso/c))*torch.tan(0.5*eta))

    vzindx= ((-vz*sintheta+vR*costheta) > 0.0)

    tan11 = replace_slice(tan11,tan11+torch.pi,tan11 < 0.0)
    tan12 = replace_slice(tan12,tan12+torch.pi,tan12 < 0.0)

    pindx1= (Lz/L >  1.0)
    pindx2= (Lz/L < -1.0)
    Lz_clamped = Lz.clone()
    Lz_clamped = replace_slice(Lz_clamped, L,pindx1)
    Lz_clamped = replace_slice(Lz_clamped,-L,pindx2)

    sini= torch.sqrt(L2-Lz_clamped**2)/L
    tani= torch.sqrt(L2-Lz_clamped**2)/Lz_clamped
    sinpsi= costheta/sini

    pindx1= (sinpsi > 1.0)*torch.isfinite(sinpsi)
    sinpsi = replace_slice_val(sinpsi,1.0,pindx1)
    pindx2= (sinpsi < -1.0)*torch.isfinite(sinpsi)
    sinpsi = replace_slice_val(sinpsi,-1.0,pindx2)

    psi= torch.asin(sinpsi)
    psi = replace_slice(psi,torch.pi-psi,vzindx)

    # For non-inclined orbits, set Omega=0 by convention
    psi = replace_slice(psi,phi,~torch.isfinite(psi))
    psi= psi % (2.0*torch.pi)
    anglez= psi+Omegaz/Omegar*angler-tan11-1.0/torch.sqrt(1.0+4*M_iso*b_iso/L2)*tan12
    sinu= z/R/tani

    pindx3= (sinu > 1.0)*torch.isfinite(sinu)
    sinu = replace_slice_val(sinu,1.0,pindx3)
    pindx4= (sinu < -1.0)*torch.isfinite(sinu)
    sinu = replace_slice_val(sinu,-1.0,pindx4)

    u= torch.asin(sinu)
    u = replace_slice(u,torch.pi-u,vzindx)

    # For non-inclined orbits, set Omega=0 by convention
    u = replace_slice(u,phi,~torch.isfinite(u))
    Omega = phi-u
    anglep= Omega.clone()

    anglep = replace_slice(anglep,anglep-anglez,indx)
    anglep = replace_slice(anglep,anglep+anglez,~indx)

    indxp = torch.isnan(anglep)
    indxz = torch.isnan(anglez)
    indxr = torch.isnan(angler)

    Anglep= anglep % (2*torch.pi)
    Anglez= anglez % (2*torch.pi)
    Angler= angler % (2*torch.pi)

    Anglep = replace_slice_val(Anglep,0.0,indxp)
    Anglez = replace_slice_val(Anglez,0.0,indxz)
    Angler = replace_slice_val(Angler,0.0,indxr)

    acc_fac = M_iso/( r_soft * (b_iso+r_soft)**2 )
    -x*acc_fac
    -y*acc_fac
    -z*acc_fac

    return torch.cat([Anglep,Anglez,Angler,Lz,J2,J3],dim=-1)

def get_csv_data_as_pandas(csv_flname_read, y_prefix='y'):
    data = pd.read_csv(csv_flname_read)
    y_columns = [col for col in data.columns if col.startswith(y_prefix)]
    if not y_columns:
        raise ValueError(f"No target columns found with prefix {y_prefix!r}")
    y_data = data[y_columns]
    x_data = data.drop(y_columns, axis=1)

    num_xcolumns = x_data.shape[1]
    y_data.shape[1]

    return x_data, y_data, num_xcolumns #, num_ycolumns


def get_fits_image_data_as_pandas(filename):
    import astropy.io.fits as fits

    try:
        with fits.open(filename) as hdul:
            image_data = hdul[0].data  # Ensure you are accessing the correct extension
            if image_data is None:
                raise ValueError("No data found in the FITS file.")
    except Exception as e:
        print(f"Error loading FITS file: {e}")
        raise

    # Ensure the image data is in the native byte order and float32 format
    # image_data = image_data.astype(np.float32).newbyteorder('=')
    image_data = image_data.astype(np.float32).view(image_data.dtype.newbyteorder('='))

    # Get the image dimensions
    height, width = image_data.shape

    # Create arrays of x and y coordinates
    x_coords, y_coords = np.meshgrid(np.arange(width), np.arange(height))

    # Flatten the coordinate arrays and the pixel value array
    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()
    pixel_values = image_data.flatten()  # This will be the 'y' values

    # Create a DataFrame where columns are 'x', 'y' and 'pixel_value'
    data = pd.DataFrame({'x': x_flat, 'y': y_flat, 'pixel_value': pixel_values})

    # Separate 'x' (features) from 'y' (target)
    x_data = data[['x', 'y']]  # 'x' is a combination of the pixel positions
    y_data = data[['pixel_value']]  # 'y' is the pixel value

    return x_data, y_data, x_data.shape[1]


class PhysDataset(dataset.Dataset):
    """
    Class for feeding data within a DataLoader object.

    Notes:
      - Supports loading from a file via `data_loader(filepath, **kwargs)` which must return
        (X_df, Y_df, nx) where X_df and Y_df are pandas DataFrames and nx is the number of X columns.
      - Supports loading directly from in-memory arrays via X_data / y_data.
      - Uses in-process class-level caches for performance:
          * cached_file_data[(abs_path, loader_id, kwargs_key)] = (X_df, Y_df, nx)
          * cached_array_data[(id(X_data), id(y_data), dtype)] = (X_df, Y_df, nx)
      - Supports mixed-type input tables through ``feature_encoder``:
          * fit the encoder only on the training split with ``fit_feature_encoder=True``
          * reuse the fitted encoder for validation/test datasets
          * retain the selected source rows as ``raw_df`` while ``df``/``x_arr`` hold
            the encoded floating-point basis
      - Supports coordinate type metadata for ODE/PDE applications:
          * coord_types: dict mapping 't'/'x'/'y' to lists of encoded column indices
          * coord_names: list of encoded column names (inferred or explicit)
      - Supports grid metadata (data remains flattened):
          * grid_shape: tuple of grid dimensions
          * grid_axes: list of axis names corresponding to grid_shape
      - Train/validation membership is controlled explicitly by `split_policy`:
          * "random" (default): apply one deterministic permutation generated
            from `split_seed`
          * "contiguous": preserve source row order
    """

    # Class-level caches
    cached_file_data = {}
    cached_array_data = {}

    def __init__(self, filepath='dummy.csv', mode='train', split_policy='random', split_seed=global_seed,
                 use_cache=True, data_loader=None,
                 ndata_select=None, ndata_select_val=None, allow_overlap=False, Nxvars=None, np_dtype=None, y_operator=None,
                 data_function_kwargs=None, X_data=None, y_data=None, y_sigma_data=None,
                 feature_encoder=None, fit_feature_encoder=False,
                 coord_types=None, coord_names=None, grid_shape=None, grid_axes=None,
                 infer_coord_types=True):
        super().__init__()

        self.split_policy = str(split_policy).strip().lower()
        if self.split_policy not in {"contiguous", "random"}:
            raise ValueError(
                "split_policy must be one of {'contiguous','random'}, "
                f"got {split_policy!r}"
            )
        self.split_seed = None if split_seed is None else int(split_seed)
        if self.split_policy == "random" and self.split_seed is None:
            raise ValueError("split_seed is required when split_policy='random'.")
        if self.split_seed is not None and self.split_seed < 0:
            raise ValueError(f"split_seed must be >= 0, got {split_seed}")

        self.use_cache = use_cache
        self.data_loader = data_loader or get_csv_data_as_pandas
        self.ndata_select = ndata_select
        self.ndata_select_val = ndata_select_val
        self.allow_overlap = bool(allow_overlap)
        self.Nxvars = Nxvars
        self.np_dtype = np_dtype or np.float64
        self.y_operator = y_operator
        self.y_op_error = False
        self.data_function_kwargs = data_function_kwargs or {}
        self.feature_encoder = feature_encoder
        self.fit_feature_encoder = bool(fit_feature_encoder)
        if self.fit_feature_encoder and self.feature_encoder is None:
            raise ValueError("fit_feature_encoder=True requires feature_encoder=...")
        self.raw_df = None
        self.raw_Nxvars = None
        self.encoded_feature_names = None
        self._X_input = X_data; self._Y_input = y_data; self._Sigma_input = y_sigma_data
        if (self._X_input is None) ^ (self._Y_input is None):
            raise ValueError("X_data and y_data must be provided together.")

        # Coordinate type metadata (for ODE/PDE applications)
        self._coord_types_input = coord_types
        self._coord_names_input = coord_names
        self._infer_coord_types = infer_coord_types
        self.coord_types = None  # Will be set in extract_or_load_data
        self.coord_names = None

        # Grid metadata (data remains flattened)
        self.grid_shape = grid_shape
        self.grid_axes = grid_axes
        if grid_shape is not None and grid_axes is not None:
            if len(grid_shape) != len(grid_axes):
                raise ValueError(f"grid_shape and grid_axes must have same length, got {len(grid_shape)} vs {len(grid_axes)}")

        # Pre-warm cache for file-backed datasets
        if self._X_input is None and self.use_cache:
            key = self._file_cache_key(filepath)
            if key not in PhysDataset.cached_file_data:
                PhysDataset.cached_file_data[key] = self.load_data(filepath)

        # Extract the relevant data for the current instance
        self.extract_or_load_data(filepath, mode)

    def load_data(self, filepath, **kwargs):
        """Load data via data_loader; supports (X_df, Y_df, nx) or (X_df, Y_df, nx, Y_sigma_df)."""
        dl_kwargs = dict(self.data_function_kwargs); dl_kwargs.update(kwargs)
        out = self.data_loader(filepath, **dl_kwargs)
        if len(out) == 3: df, df_ref, nx = out; df_sigma = None
        elif len(out) == 4: df, df_ref, nx, df_sigma = out
        else: raise ValueError("data_loader must return (X_df,Y_df,nx) or (X_df,Y_df,nx,Y_sigma_df)")
        if self.Nxvars is None: self.Nxvars = nx
        return df, df_ref, nx, df_sigma

    def _to_numpy(self, a):
        if isinstance(a, pd.DataFrame): return a.to_numpy()
        if isinstance(a, np.ndarray): return a
        if hasattr(a, "detach"): return a.detach().cpu().numpy()
        return np.asarray(a)

    def _prepare_from_arrays(self, X, Y, Sigma):
        # Preserve pandas column names and non-numeric values when a mixed-feature
        # encoder is present; targets and uncertainties remain numeric.
        if self.feature_encoder is not None and isinstance(X, (pd.DataFrame, Mapping)):
            Xdf = X.copy(deep=False) if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
            Xn = Xdf.to_numpy()
        else:
            Xn = self._to_numpy(X)
            Xdf = pd.DataFrame(Xn)
        Yn = self._to_numpy(Y)
        Sn = None if Sigma is None else self._to_numpy(Sigma)
        if Xn.ndim != 2: raise ValueError("X_data must be 2D")
        if Yn.ndim == 1: Yn = Yn.reshape(-1, 1)
        if Yn.ndim != 2: raise ValueError("y_data must be 1D or 2D")
        if Sn is not None and Sn.ndim == 1: Sn = Sn.reshape(-1, 1)
        if Sn is not None and Sn.ndim > 2: raise ValueError("y_sigma_data must be 1D or 2D")
        if Xn.shape[0] != Yn.shape[0]: raise ValueError("X_data and y_data must have same length")
        if Sn is not None and Sn.shape[0] != Xn.shape[0]: raise ValueError("y_sigma_data must have same length as X_data")
        self.Nxvars = self.Nxvars or Xn.shape[1]
        if self.Nxvars != Xn.shape[1]:
            raise ValueError(f"Nxvars={self.Nxvars} does not match X_data.shape[1]={Xn.shape[1]}")
        if self.feature_encoder is None:
            Xdf = pd.DataFrame(Xn.astype(self.np_dtype, copy=False))
        Yn = Yn.astype(self.np_dtype, copy=False)
        if Sn is not None: Sn = Sn.astype(self.np_dtype, copy=False)
        nx = Xn.shape[1]
        return Xdf, pd.DataFrame(Yn), nx, (None if Sn is None else pd.DataFrame(Sn))

    def _array_cache_key(self):
        return (
            id(self._X_input), id(self._Y_input), id(self._Sigma_input),
            np.dtype(self.np_dtype).str, bool(self.feature_encoder is not None),
        )

    def _file_cache_key(self, filepath):
        # key on absolute path, loader identity, and data_loader kwargs to avoid cross-file contamination
        try:
            loader_id = getattr(self.data_loader, '__qualname__',
                                getattr(self.data_loader, '__name__', repr(self.data_loader)))
        except Exception:
            loader_id = repr(self.data_loader)
        try:
            kwargs_key = frozenset(sorted(self.data_function_kwargs.items()))
        except Exception:
            kwargs_key = repr(self.data_function_kwargs)
        return (os.path.abspath(str(filepath)), loader_id, kwargs_key)

    def extract_or_load_data(self, filepath, mode):
        """
        Extract the relevant portion of the data based on the mode.
        """
        if self._X_input is not None:
            key=self._array_cache_key()
            if self.use_cache and key in PhysDataset.cached_array_data:
                df, df_ref, nx, df_sigma = PhysDataset.cached_array_data[key]
                if self.Nxvars is not None and self.Nxvars != nx:
                    raise ValueError(f"Nxvars={self.Nxvars} does not match cached Nxvars={nx}")
                self.Nxvars = self.Nxvars or nx
            else:
                df, df_ref, nx, df_sigma = self._prepare_from_arrays(self._X_input, self._Y_input, self._Sigma_input)
                self.Nxvars = self.Nxvars or nx
                if self.use_cache:
                    PhysDataset.cached_array_data[key]=(df, df_ref, self.Nxvars, df_sigma)
        else:
            if self.use_cache:
                key = self._file_cache_key(filepath)
                if key not in PhysDataset.cached_file_data:
                    PhysDataset.cached_file_data[key] = self.load_data(filepath)
                df, df_ref, nx, df_sigma = PhysDataset.cached_file_data[key]
            else:
                df, df_ref, nx, df_sigma = self.load_data(filepath)
            if self.Nxvars is not None and self.Nxvars != nx:
                raise ValueError(f"Nxvars={self.Nxvars} does not match loader Nx={nx}")
            self.Nxvars = self.Nxvars or nx

        # Split semantics:
        # - contiguous: source-order disjoint train/validation slices
        # - random: the same seed-derived permutation in every dataset instance,
        #   so independently constructed train/validation objects remain disjoint
        # - allow_overlap=True: train head / validation tail in the chosen order
        n_total = len(df)
        def _norm_size(name, val):
            if val is None:
                return None
            out = int(val)
            if out < 0:
                raise ValueError(f"{name} must be >= 0, got {val}")
            return out

        n_train_req = _norm_size("ndata_select", self.ndata_select)
        n_val_req = _norm_size("ndata_select_val", self.ndata_select_val)

        split_order = np.arange(n_total, dtype=np.int64)
        split_is_requested = n_train_req is not None or n_val_req is not None
        if self.split_policy == "random" and split_is_requested:
            split_order = np.random.default_rng(self.split_seed).permutation(n_total)

        if (
            (n_train_req is not None)
            and (n_val_req is not None)
            and (not self.allow_overlap)
            and (n_train_req + n_val_req > n_total)
        ):
            raise ValueError(
                f"Requested disjoint split exceeds dataset size: "
                f"ndata_select={n_train_req}, ndata_select_val={n_val_req}, N={n_total}. "
                f"Use allow_overlap=True to use head/tail overlap semantics."
            )

        if n_train_req is None and n_val_req is None:
            tr0, tr1 = 0, n_total
            va0, va1 = 0, n_total
        elif self.allow_overlap:
            tr0, tr1 = 0, n_total if n_train_req is None else min(n_train_req, n_total)
            va1 = n_total
            va0 = 0 if n_val_req is None else max(0, n_total - min(n_val_req, n_total))
        else:
            tr0 = 0
            if n_train_req is None:
                tr1 = n_total if n_val_req is None else max(0, n_total - n_val_req)
            else:
                tr1 = min(n_train_req, n_total)
            va0 = tr1
            va1 = n_total if n_val_req is None else min(va0 + n_val_req, n_total)

        train_indices = split_order[tr0:tr1]
        val_indices = split_order[va0:va1]

        train_df = df.iloc[train_indices]
        val_df = df.iloc[val_indices]
        train_df_ref = df_ref.iloc[train_indices]
        val_df_ref = df_ref.iloc[val_indices]
        train_df_sig = None if df_sigma is None else df_sigma.iloc[train_indices]
        val_df_sig = None if df_sigma is None else df_sigma.iloc[val_indices]

        if mode =='train':
            self.df = train_df
            self.df_ref = train_df_ref
            self.df_sigma = train_df_sig
            self.selected_indices = train_indices.copy()
        elif mode =='validation':
            self.df = val_df
            self.df_ref = val_df_ref
            self.df_sigma = val_df_sig
            self.selected_indices = val_indices.copy()
        elif mode =='all':
            self.df = df
            self.df_ref = df_ref
            self.df_sigma = df_sigma
            self.selected_indices = np.arange(n_total, dtype=np.int64)
        else:
            raise ValueError("mode must be one of {'train','validation','all'}")

        self.mode = mode

        # Optional mixed-type feature encoding.  The raw split is retained for
        # diagnostics/counterfactuals while self.df becomes the numeric encoded
        # frame consumed by DataLoader and the model.
        if self.feature_encoder is not None:
            self.raw_df = self.df.copy(deep=False)
            self.raw_Nxvars = int(self.raw_df.shape[1])
            is_fitted = bool(getattr(self.feature_encoder, "is_fitted", False))
            if self.fit_feature_encoder:
                if mode not in {"train", "all"}:
                    raise ValueError(
                        "fit_feature_encoder=True is only allowed for mode='train' or mode='all'; "
                        "fit on training data and reuse the encoder for validation/test data."
                    )
                self.feature_encoder.fit(self.raw_df)
                is_fitted = True
            if not is_fitted:
                raise ValueError(
                    "feature_encoder is not fitted. Use fit_feature_encoder=True on the training dataset, "
                    "then reuse that fitted encoder for validation/test datasets."
                )
            encoded = self.feature_encoder.transform(self.raw_df)
            names = list(self.feature_encoder.get_feature_names_out())
            self.df = pd.DataFrame(encoded, index=self.raw_df.index, columns=names)
            self.encoded_feature_names = names
            self.Nxvars = int(encoded.shape[1])
        else:
            self.Nxvars = int(self.Nxvars or self.df.shape[1])

        # Materialize numpy arrays
        self.x_arr      = self.df.to_numpy(dtype=self.np_dtype, copy=True)
        self.y_ref_arr  = self.df_ref.to_numpy(dtype=self.np_dtype, copy=True)
        self.y_sig_arr  = None if self.df_sigma is None else self.df_sigma.to_numpy(dtype=self.np_dtype, copy=True)

        # Optionally apply y_operator with safety
        if self.y_operator is not None:
            _y_orig = self.y_ref_arr.copy()
            try:
                y_new = self.y_operator(self.y_ref_arr)
                y_new = np.asarray(y_new)
                if np.any(~np.isfinite(y_new)):
                    print("Invalid values (nan/inf) encountered in y_operator result; keeping original y")
                    self.y_op_error = True
                else:
                    self.y_ref_arr = y_new.astype(self.np_dtype, copy=False)
                    op_name = getattr(self.y_operator, '__name__', str(self.y_operator))
                    print(f"y_operator '{op_name}' applied to y")
            except Exception:
                print("Error applying y_operator to y; keeping original y")
                self.y_op_error = True
                self.y_ref_arr = _y_orig

        # Setup coordinate type metadata
        self._validate_and_setup_coord_types()


    def __getitem__(self,idx):
        """Return (x, y_ref) or (x, y_ref, y_sigma) for a particular index."""
        x     = self.x_arr[idx,:]
        y_ref = self.y_ref_arr[idx,:]
        if self.y_sig_arr is None: return x, y_ref
        y_sig = self.y_sig_arr[idx,:]
        return x, y_ref, y_sig


    def __len__(self):
        """Total number of elements in the dataset."""
        return len(self.df)

    @classmethod
    def clear_caches(cls):
        cls.cached_file_data.clear()
        cls.cached_array_data.clear()

    def _infer_coord_types_from_names(self, column_names):
        """Infer coordinate types from column names.

        Convention:
          - 't', 't0', 't1', ... -> time-like coordinates
          - 'x', 'x0', 'x1', ... -> space-like coordinates
          - Other columns are treated as space-like by default

        Returns:
          coord_types dict: {'t': [...], 'x': [...]}
        """
        coord_types = {'t': [], 'x': []}

        for i, name in enumerate(column_names):
            name_lower = str(name).lower()
            if name_lower == 't' or (name_lower.startswith('t') and name_lower[1:].isdigit()):
                coord_types['t'].append(i)
            else:
                # Default: treat as space-like
                coord_types['x'].append(i)

        return coord_types

    def _validate_and_setup_coord_types(self):
        """Validate and setup coordinate type metadata after data is loaded."""
        # If explicit coord_types provided, validate and use it
        if self._coord_types_input is not None:
            coord_types = self._coord_types_input.copy()

            # Validate indices
            all_indices = []
            for key in ['t', 'x', 'y']:
                if key in coord_types:
                    indices = coord_types[key]
                    if not isinstance(indices, (list, tuple)):
                        raise ValueError(f"coord_types['{key}'] must be a list or tuple, got {type(indices)}")
                    all_indices.extend(indices)

            # Check for duplicates
            if len(all_indices) != len(set(all_indices)):
                raise ValueError("coord_types contains duplicate indices")

            # Validate indices are within range
            if 't' in coord_types or 'x' in coord_types:
                max_idx = max(all_indices) if all_indices else -1
                if max_idx >= self.Nxvars:
                    raise ValueError(f"coord_types index {max_idx} exceeds number of x variables {self.Nxvars}")

            self.coord_types = coord_types

        # Otherwise, try to infer from column names if enabled
        elif self._infer_coord_types and self._coord_names_input is not None:
            self.coord_types = self._infer_coord_types_from_names(self._coord_names_input)

        # If we have dataframe columns available, try to infer from those
        elif self._infer_coord_types and hasattr(self, 'df') and hasattr(self.df, 'columns'):
            self.coord_types = self._infer_coord_types_from_names(self.df.columns)

        else:
            # No coord_types metadata available
            self.coord_types = None

        # Set coord_names if provided
        if self._coord_names_input is not None:
            if len(self._coord_names_input) != self.Nxvars:
                raise ValueError(f"coord_names length {len(self._coord_names_input)} != Nxvars {self.Nxvars}")
            self.coord_names = list(self._coord_names_input)
        elif hasattr(self, 'df') and hasattr(self.df, 'columns'):
            self.coord_names = list(self.df.columns)
        else:
            # Generate default names
            self.coord_names = [f'x{i}' for i in range(self.Nxvars)]

    def get_time_coords(self):
        """Get indices of time-like coordinates.

        Returns:
          list of int or None if no coord_types metadata
        """
        if self.coord_types is None:
            return None
        return self.coord_types.get('t', [])

    def get_space_coords(self):
        """Get indices of space-like coordinates.

        Returns:
          list of int or None if no coord_types metadata
        """
        if self.coord_types is None:
            return None
        return self.coord_types.get('x', [])

    def get_all_coord_indices(self):
        """Get all coordinate indices organized by type.

        Returns:
          dict with keys 't', 'x' or None if no metadata
        """
        return self.coord_types

    def get_coord_names(self):
        """Get coordinate names.

        Returns:
          list of str
        """
        return self.coord_names

    def has_coord_metadata(self):
        """Check if coordinate type metadata is available.

        Returns:
          bool
        """
        return self.coord_types is not None

class OrbitDataset(PhysDataset):
    """
    Specialized dataset class for astronomical data that extends PhysDataset with orbit-specific data.
    """

    def __init__(self,
                 filepath='dummy.fits',
                 mode='train',
                 shuffle_stream_members=True,
                 split_policy='random',
                 split_seed=global_seed,
                 use_cache=True,
                 ndata_select=None,
                 ndata_select_val=None,
                 get_data_function=None,
                 astro_constants=None,
                 prng_global=None,
                 NStars_per_stream=None,
                 NPhase=None,
                 np_dtype=np.float64,
                 **kwargs):

        # Store defined parameters as instance attributes
        self.astro_constants = astro_constants
        # Stream-member shuffling is independent of train/validation splitting.
        self.shuffle_stream_members = bool(shuffle_stream_members)
        if self.shuffle_stream_members and prng_global is None:
            self.prng_global = np.random.default_rng()
        else:
            self.prng_global = prng_global
        self.NStars_per_stream = NStars_per_stream
        self.NPhase = NPhase
        self.data_function_kwargs = kwargs  # Store the extra kwargs

        # Check if a data loading function was provided
        if get_data_function is None:
            raise ValueError("get_data_function must be provided")

        # Calculate derived values
        Nxvars = NStars_per_stream * NPhase if NStars_per_stream and NPhase else None

        # Initialize the parent class
        super().__init__(
            filepath=filepath,
            mode=mode,
            split_policy=split_policy,
            split_seed=split_seed,
            use_cache=use_cache,
            data_loader=get_data_function,  # Use the provided function directly
            ndata_select=ndata_select,
            ndata_select_val=ndata_select_val,
            Nxvars=Nxvars,
            np_dtype=np_dtype,
            y_operator=None,
            data_function_kwargs=kwargs  # Pass kwargs to PhysDataset
        )

    def extract_or_load_data(self, filepath, mode):
        """
        Override to add specialized astronomical data processing
        """
        # First, call the parent method to load the basic data
        super().extract_or_load_data(filepath, mode)

        def map_to_range(angles):
            return angles/2.0 + torch.pi/2

        # Now perform the specialized processing
        nelem = len(self.df)

        # Reshape the data array
        self.variables_arr = np.zeros((nelem, self.NStars_per_stream * self.NPhase), dtype=self.np_dtype)
        self.variables_arr[:,:] = self.x_arr  # Use x_arr from parent class
        self.variables_arr = np.reshape(self.variables_arr, (nelem, self.NStars_per_stream, self.NPhase))

        self.indx_arr = np.arange(nelem * self.NStars_per_stream)

        # Calculate astronomical vectors and corrections
        dis    = self.variables_arr[:,:,0:1]
        cos_xl = np.cos(self.variables_arr[:,:,1:2])
        sin_xl = np.sin(self.variables_arr[:,:,1:2])
        cos_xb = np.cos(self.variables_arr[:,:,2:3])
        sin_xb = np.sin(self.variables_arr[:,:,2:3])

        rvec = np.concatenate((cos_xl*cos_xb, sin_xl*cos_xb, sin_xb), axis=2)
        lvec = np.concatenate((-sin_xl, cos_xl, np.zeros_like(cos_xl)), axis=2)
        bvec = np.concatenate((-cos_xl*sin_xb, -sin_xl*sin_xb, cos_xb), axis=2)

        # Use the passed astro_constants
        vr_vcorr = np.einsum('bci,i->bc', rvec, self.astro_constants.vSun)[:,:,None]
        vl_vcorr = np.einsum('bci,i->bc', lvec, self.astro_constants.vSun)[:,:,None]
        vb_vcorr = np.einsum('bci,i->bc', bvec, self.astro_constants.vSun)[:,:,None]

        self.vcorr_arr = np.concatenate((vr_vcorr, vl_vcorr, vb_vcorr,
                                         vr_vcorr/dis, vl_vcorr/dis, vb_vcorr/dis), axis=2)

        # Remove the Solar motion
        self.variables_arr[:,:,3:4] = self.variables_arr[:,:,3:4] + self.vcorr_arr[:,:,0:1]
        self.variables_arr[:,:,4:5] = self.variables_arr[:,:,4:5] + self.vcorr_arr[:,:,1:2]/self.variables_arr[:,:,0:1]
        self.variables_arr[:,:,5:6] = self.variables_arr[:,:,5:6] + self.vcorr_arr[:,:,2:3]/self.variables_arr[:,:,0:1]

        # Convert numpy array to PyTorch tensor
        variables_tensor = torch.from_numpy(self.variables_arr)

        pos_scale =  20.0   # will scale all input distances  by this factor
        vel_scale = 200.0   # will scale all input velocities by this factor

        Rsun = 8.224/pos_scale
        zsun = 0.000/pos_scale
        if nestynet_extras is None:
            raise ImportError(
                "nestynet_extras is required for read_as_Variables_xv(...) (astro_utils.convert_input2xv)."
            )
        variables_tensor_xv = nestynet_extras.astro_utils.convert_input2xv(variables_tensor, Rsun, zsun)

        M_iso_ref=1500000.0/(pos_scale*vel_scale**2) # masses in N-body units (i.e. 1.5e6*2.222e5=3.333e11 Msun)
        b_iso_ref=5.0/pos_scale
        M_iso = M_iso_ref * 1.0
        b_iso = b_iso_ref * 1.0
        result_tensor = Isochrone_Analytic_fun_local(variables_tensor_xv, M_iso, b_iso)
        # result_tensor = map_to_range(result_tensor)
        # self.y_ref_arr = result_tensor[:,:,0:1].detach().cpu().numpy()

        angles = result_tensor[..., 0:3]
        Js     = result_tensor[..., 3:6]
        cos_angles = torch.cos(angles)
        sin_angles = torch.sin(angles)
        torch.stack([cos_angles, sin_angles], dim=-1).reshape(angles.shape[0], angles.shape[1], -1)
        result = torch.cat([angles, Js], dim=-1)
        zeros = self.y_ref_arr[:,-3:-1]
        zeros = zeros[:,None,:]
        self.y_ref_arr = result.detach().cpu().numpy()
        # self.y_ref_arr = np.concatenate((self.y_ref_arr, zeros), axis=-1)
        print(f"self.y_ref_arr.shape: {self.y_ref_arr.shape}")

        M_iso = M_iso_ref * 2.0
        b_iso = b_iso_ref * 2.0
        result_tensor = Isochrone_Analytic_fun_local(variables_tensor_xv, M_iso, b_iso)
        # result_tensor = map_to_range(result_tensor)
        # self.variables_arr = result_tensor.detach().cpu().numpy()

        angles = result_tensor[..., 0:3]
        Js     = result_tensor[..., 3:6]
        cos_angles = torch.cos(angles)
        sin_angles = torch.sin(angles)
        torch.stack([cos_angles, sin_angles], dim=-1).reshape(angles.shape[0], angles.shape[1], -1)
        result = torch.cat([angles, Js], dim=-1)
        self.variables_arr = result.detach().cpu().numpy()

        extra_steps = False
        if extra_steps:

            result = torch.cat([angles, variables_tensor_xv[..., 3:6]], dim=-1)
            self.y_ref_arr = result.detach().cpu().numpy()

            result = torch.cat([variables_tensor_xv[..., 0:3], Js], dim=-1)
            self.variables_arr = result.detach().cpu().numpy()

            variables_tensor_xJ = torch.cat([variables_tensor_xv[..., 0:3], Js], dim=-1)
            if nestynet_extras is None:
                raise ImportError(
                    "nestynet_extras is required for Isochrone analytic conversions (isochrone.*)."
                )
            result_tensor_tv = nestynet_extras.isochrone.Isochrone_Analytic_fun_xJ_to_tv_AllBranches(variables_tensor_xJ, M_iso, b_iso)

            for batch in range(variables_tensor_xv.shape[0]):
                for orbit in range(variables_tensor_xv.shape[1]):
                    diff = variables_tensor_xv[batch,orbit,None,3:6] - result_tensor_tv[batch,orbit,:,3:6]
                    diff_sq = torch.sqrt( torch.sum(diff**2, dim=-1) )
                    if torch.all(diff_sq > 1.0e-5):
                        print(f"diff_sq {torch.min(diff_sq)}, batch {batch}, orbit {orbit}")


            v_data = variables_tensor_xv[..., 3:6]  # shape: [B, N, 3]
            theta_data = angles  # shape: [B, N, 3]

            def angle_diff(a, b):
                # Compute minimal (wrapped) difference between angles a and b, elementwise.
                return torch.remainder(a - b + torch.pi, 2*torch.pi) - torch.pi

            B, N = v_data.shape[:2]

            # ======= Branch selection based on velocity RMS error =======
            # Extract predicted velocities from the candidate branches.
            v_model = result_tensor_tv[..., 3:6]            # shape: [B, N, 4, 3]

            # Expand v_data to have a branch dimension (we add it at dimension 2, i.e. -2)
            v_data_exp = v_data.unsqueeze(2)                # shape: [B, N, 1, 3]

            # Compute the RMS error per candidate branch.
            vel_diff = v_data_exp - v_model                   # shape: [B, N, 4, 3]
            rms_err = torch.sqrt(torch.mean(vel_diff**2, dim=-1))  # shape: [B, N, 4]

            # For each [B, N] point, select the branch with minimum velocity RMS error.
            min_branch_idx = torch.argmin(rms_err, dim=-1)   # shape: [B, N]

            # ======= Gather the corresponding angles and velocities =======
            # Predicted angles: shape [B, N, 4, 3]
            angles_model = result_tensor_tv[..., 0:3]

            # To gather along the branch (dim=2), build an index tensor of shape [B, N, 1, 3]:
            idx = min_branch_idx.unsqueeze(2).unsqueeze(-1).expand(B, N, 1, 3)

            # Gather the selected angles along dimension 2 (the branch dimension):
            angles_selected = torch.gather(angles_model, dim=2, index=idx).squeeze(2)  # [B, N, 3]

            # Similarly, gather the selected velocities:
            v_selected = torch.gather(v_model, dim=2, index=idx).squeeze(2)            # [B, N, 3]

            # ======= Compute vectorized RMS errors =======
            # Velocity RMS error per [B, N]
            vel_err = torch.sqrt(torch.mean((v_selected - v_data)**2, dim=-1))  # [B, N]
            print("Overall mean velocity RMS error: {:.2e}".format(vel_err.mean().item()))

            # Angle error: first compute wrapped difference, then RMS error per [B, N]
            theta_diff = angle_diff(angles_selected, theta_data)  # [B, N, 3]
            theta_err = torch.sqrt(torch.mean(theta_diff**2, dim=-1))  # [B, N]
            print("Overall mean angle RMS error: {:.2e}".format(theta_err.mean().item()))

            # for batch in range(100): #range(variables_tensor_xv.shape[0]):
            #     for orbit in range(variables_tensor_xv.shape[1]):
            #         # print(theta_diff[batch,orbit,:])
            #         for branch in range(4):
            #             diff = variables_tensor_xv[batch,orbit,None,3:6] - result_tensor_tv[batch,orbit,:,3:6]
            #             diff_sq = torch.sqrt( torch.sum(diff**2, dim=-1) )
            #             diff_ang = theta_data[batch,orbit,None,:] - result_tensor_tv[batch,orbit,branch,0:3]
            #             print(f"{diff_sq} {diff_ang} batch {batch}, orbit {orbit}, branch {branch}")

    def __getitem__(self, idx):
        """
        Override to add the randomization and star selection logic
        """
        # Optionally randomize the order of members within this stream.
        if self.shuffle_stream_members:
            # Use the passed prng_global
            pick_timestep = self.prng_global.permutation(self.NStars_per_stream)
        else:
            pick_timestep = np.arange(self.NStars_per_stream)

        # Select the specified number of stars
        variables = self.variables_arr[idx, pick_timestep[0:self.NStars_per_stream], :]

        # Get the corresponding y values from the parent class
        y_ref = self.y_ref_arr[idx]

        return variables, y_ref
