from torch.utils.data import dataset

from astropy.table import Column
import astropy.io.fits as fits 
from astropy.table import Table, Column
import numpy as np
import pandas as pd
import torch
# import utils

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
    v  = torch.sqrt(v2)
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
    ax = -x*acc_fac
    ay = -y*acc_fac
    az = -z*acc_fac        
    
    return torch.cat([Anglep,Anglez,Angler,Lz,J2,J3],dim=-1)

def get_csv_data_as_pandas(csv_flname_read, y_prefix='y'):
    data = pd.read_csv(csv_flname_read)
    y_columns = [col for col in data.columns if col.startswith(y_prefix)]
    y_data = data[y_columns]
    x_data = data.drop(y_columns, axis=1)
    
    num_xcolumns = x_data.shape[1]
    num_ycolumns = y_data.shape[1]
    
    return x_data, y_data, num_xcolumns #, num_ycolumns


def get_fits_image_data_as_pandas(filename):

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
    pixel_values = image_data.flatten()  # This will be your 'y' values
    
    # Create a DataFrame where columns are 'x', 'y' and 'pixel_value'
    data = pd.DataFrame({'x': x_flat, 'y': y_flat, 'pixel_value': pixel_values})
    
    # Separate 'x' (features) from 'y' (target)
    x_data = data[['x', 'y']]  # 'x' is a combination of the pixel positions
    y_data = data[['pixel_value']]  # 'y' is the pixel value
    
    return x_data, y_data, x_data.shape[1]


class PhysDataset(dataset.Dataset):
    """
    Class for feeding data within a DataLoader object.
    """

    # Class variable to hold the dataset in memory
    cached_data = None
    
    def __init__(self, filepath = 'dummy.csv',   mode='train', randomize=True, use_cache=True, data_loader=None, ndata_select=None, ndata_select_val=None, Nxvars=None, np_dtype=None, y_operator=None, data_function_kwargs=None):
        super().__init__()
        
        self.use_cache = use_cache
        self.data_loader = data_loader or get_csv_data_as_pandas  # Default to get_data_as_pandas if none provided
        self.ndata_select = ndata_select
        self.ndata_select_val = ndata_select_val
        self.Nxvars = Nxvars
        self.randomize = randomize
        self.np_dtype = np_dtype
        self.y_operator = y_operator
        self.y_op_error = False
        self.data_function_kwargs = data_function_kwargs or {}  # Store kwargs, default to empty dict
        
        # Load data only if it's not already cached
        if self.use_cache and PhysDataset.cached_data is None:
            PhysDataset.cached_data = self.load_data(filepath)

        # Extract the relevant data for the current instance
        self.extract_or_load_data(filepath, mode)

    def load_data(self, filepath):
        """
        Load data from the csv file and return it.
        """
        df, df_ref, _ = self.data_loader(filepath, **self.data_function_kwargs)
        return df, df_ref


    def extract_or_load_data(self, filepath, mode):
        """
        Extract the relevant portion of the data based on the mode.
        """
        if self.use_cache:
            df, df_ref = PhysDataset.cached_data
        else:
            df, df_ref = self.load_data(filepath, **self.data_function_kwargs)

        train_df = df[:self.ndata_select]
        val_df  = df[len(df)-self.ndata_select_val:]

        train_df_ref = df_ref[:self.ndata_select]
        val_df_ref  = df_ref[len(df)-self.ndata_select_val:]

        if mode =='train':
            nlen=min(len(train_df),self.ndata_select)
            self.df = train_df[:nlen]
            self.df_ref = train_df_ref[:nlen]
        elif mode =='validation':
            nlen=min(len(val_df),self.ndata_select_val)
            self.df = val_df[:nlen]
            self.df_ref = val_df_ref[:nlen]
        elif mode =='all':
            self.df = df
            self.df_ref = df_ref
        else:
            raise ValueError("Cannot understand mode for training, available choices::{train,validation,all}, aborting ...")
    
        self.mode = mode
       

        nelem=len(self.df)
        
        self.x_arr        = np.zeros((nelem,self.Nxvars),dtype=self.np_dtype)
        self.x_arr[:,:]   = self.df.iloc[:,:].astype(self.np_dtype)
        
        Nyvars = self.df_ref.shape[1]
        self.y_ref_arr      = np.zeros((nelem,Nyvars),dtype=self.np_dtype)
        self.y_ref_arr[:,:] = self.df_ref.iloc[:,:].values.astype(self.np_dtype)

        try:
            if self.y_operator is not None:
                self.y_ref_arr = self.y_operator(self.y_ref_arr)
                if np.any(np.isnan(self.y_ref_arr)) or np.any(np.isinf(self.y_ref_arr)):
                    self.y_op_error = True
                    print(f"Invalid values (nan/inf) encountered in y_operator result")
                else:
                    print(f"y_operator applied to y")
        except Exception as e:
            print(f"Error applying y_operator to y")
            self.y_op_error = True

        
    def __getitem__(self,idx):
        """
        This function returns the the input to the network, and ground truth for a particular index. 
        """
        
        x     = self.x_arr[idx,:]
        y_ref = self.y_ref_arr[idx,:]
        
        return x, y_ref

    
    def __len__(self):
        """
        This function returns the length of the dataset, total elements. 
        """
        return len(self.df)


class OrbitDataset(PhysDataset):
    """
    Specialized dataset class for astronomical data that extends PhysDataset with orbit-specific data.
    """
    
    def __init__(self, 
                 filepath='dummy.fits', 
                 mode='train', 
                 randomize=True, 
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
            randomize=randomize,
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
        dis = np.cos(self.variables_arr[:,:,0:1])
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
        variables_tensor_xv = utils.astro_utils.convert_input2xv(variables_tensor, Rsun, zsun)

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
        cos_sin_interleaved = torch.stack([cos_angles, sin_angles], dim=-1).reshape(angles.shape[0], angles.shape[1], -1)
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
        cos_sin_interleaved = torch.stack([cos_angles, sin_angles], dim=-1).reshape(angles.shape[0], angles.shape[1], -1)
        result = torch.cat([angles, Js], dim=-1)
        self.variables_arr = result.detach().cpu().numpy()

        extra_steps = False
        if extra_steps:

            result = torch.cat([angles, variables_tensor_xv[..., 3:6]], dim=-1)
            self.y_ref_arr = result.detach().cpu().numpy()

            result = torch.cat([variables_tensor_xv[..., 0:3], Js], dim=-1)
            self.variables_arr = result.detach().cpu().numpy()

            variables_tensor_xJ = torch.cat([variables_tensor_xv[..., 0:3], Js], dim=-1)
            result_tensor_tv = utils.isochrone.Isochrone_Analytic_fun_xJ_to_tv_AllBranches(variables_tensor_xJ, M_iso, b_iso)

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

            print(banana)

    def __getitem__(self, idx):
        """
        Override to add the randomization and star selection logic
        """
        # Apply randomization if enabled
        if self.randomize:
            # Use the passed prng_global
            pick_timestep = self.prng_global.permutation(self.NStars_per_stream)
        else:
            pick_timestep = np.arange(self.NStars_per_stream)
        
        # Select the specified number of stars
        variables = self.variables_arr[idx, pick_timestep[0:self.NStars_per_stream], :]
        
        # Get the corresponding y values from the parent class
        y_ref = self.y_ref_arr[idx]

        return variables, y_ref
