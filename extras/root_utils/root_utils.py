import torch

def construct_identity_matrix(t_vals):
    if t_vals.ndim == 1:
        I = torch.eye(t_vals.shape[-1],dtype=t_vals.dtype,device=t_vals.device)
    elif t_vals.ndim == 2:
        I = torch.eye(t_vals.shape[-1],dtype=t_vals.dtype,device=t_vals.device).unsqueeze(0).expand(t_vals.size(0), -1, -1)
    # elif t_vals.ndim == 3:
    #     I = torch.eye(t_vals.shape[-1], dtype=t_vals.dtype, device=t_vals.device)
    #     I = I.unsqueeze(0).unsqueeze(0).expand(t_vals.size(0), t_vals.size(1), -1, -1)
    else:
        raise ValueError("Unsupported shape for inputs")

    return I

def udl_inv_decomposition_3D(A,I):
    """
    UDL Decomposition of a square 3x3 matrix A or batch of square matrices. Then take the inverses.
    """
    n = A.size(-1)
    L0 = torch.zeros_like(A)
    U0 = torch.zeros_like(A)
    L1 = torch.zeros_like(A)
    U1 = torch.zeros_like(A)
    L2 = torch.zeros_like(A)
    U2 = torch.zeros_like(A)


    i = n-1 # i.e. i=2
    sum_l = 0.0
    L2_update = A[...,i:i+1, :i+1] - sum_l
    L2_col = torch.cat([L2_update,torch.zeros_like(A[...,i:i+1, i+1:])] ,dim=-1)
    L2_add = torch.cat([torch.zeros_like(A[...,:i, :]),L2_col] ,dim=-2)
    L2 += L2_add        

    sum_u = 0.0
    U2_update = (A[..., :i, i:i+1] - sum_u) / L2[..., i:i+1, i:i+1]
    U2_row = torch.cat([U2_update,torch.zeros_like(A[...,i:, i:i+1])] ,dim=-2)
    U2_add = torch.cat([torch.zeros_like(A[..., :, :i]),U2_row] ,dim=-1)
    U2 += U2_add


    i = 1
    sum_l = torch.einsum('...ik,...kj->...ij', U2[...,i:i+1, i+1:], L2[...,i+1:, :i+1])
    L1 += L2
    L1_update = A[...,i:i+1, :i+1] - sum_l
    L1_col = torch.cat([L1_update,torch.zeros_like(A[...,i:i+1, i+1:])] ,dim=-1)
    L1_add = torch.cat([torch.zeros_like(A[...,:i, :]),L1_col,torch.zeros_like(A[...,i+1:, :])] ,dim=-2)
    L1 += L1_add        

    sum_u = torch.einsum('...jk,...ki->...ji', U2[..., :i, i+1:], L1[..., i+1:, i:i+1])
    U1 += U2
    U1_update = (A[..., :i, i:i+1] - sum_u) / L1[..., i:i+1, i:i+1]
    U1_row = torch.cat([U1_update,torch.zeros_like(A[...,i:, i:i+1])] ,dim=-2)
    U1_add = torch.cat([torch.zeros_like(A[..., :, :i]),U1_row,torch.zeros_like(A[..., :, i+1:])] ,dim=-1)
    U1 += U1_add


    i = 0
    sum_l = torch.einsum('...ik,...kj->...ij', U1[...,i:i+1, i+1:], L1[...,i+1:, :i+1])
    L0 += L1
    L0_update = A[...,i:i+1, :i+1] - sum_l
    L0_col = torch.cat([L0_update,torch.zeros_like(A[...,i:i+1, i+1:])] ,dim=-1)
    L0_add = torch.cat([L0_col,torch.zeros_like(A[...,i+1:, :])] ,dim=-2)
    L0 = L0 + L0_add        

    sum_u = torch.einsum('...jk,...ki->...ji', U1[..., :i, i+1:], L0[..., i+1:, i:i+1])
    U0 += U1
    U0_update = (A[..., :i, i:i+1] - sum_u) / L0[..., i:i+1, i:i+1]
    U0_row = torch.cat([U0_update,torch.zeros_like(A[...,i:, i:i+1])] ,dim=-2)
    U0_add = torch.cat([U0_row,torch.zeros_like(A[..., :, i+1:])] ,dim=-1)
    U0 += U0_add


    # so far we have U.DL (with U with zeros on the diagonal) but we really want U.D.L:
    D = torch.diagonal(L0,dim1=-2,dim2=-1)
    D_inv = 1.0/D
    L = L0 * D_inv.unsqueeze(-1)
    U = (U0 + I)

    zero = torch.zeros_like(A[...,0:1,0:1])
    one = torch.ones_like(A[...,0:1,0:1])

    U_inv1 = torch.cat([one,-U[...,0:1,1:2],-U[...,0:1,2:3]+U[...,0:1,1:2]*U[...,1:2,2:3]],dim=-1)
    U_inv2 = torch.cat([zero,one,-U[...,1:2,2:3]],dim=-1)
    U_inv3 = torch.cat([zero,zero,one],dim=-1)
    U_inv = torch.cat([U_inv1,U_inv2,U_inv3],dim=-2)

    L_inv1 = torch.cat([one,zero,zero],dim=-1)
    L_inv2 = torch.cat([-L[...,1:2,0:1]/L[...,0:1,0:1],one,zero],dim=-1)
    L_inv3 = torch.cat([-L[...,2:3,0:1]+L[...,1:2,0:1]*L[...,2:3,1:2],-L[...,2:3,1:2],one],dim=-1)
    L_inv = torch.cat([L_inv1,L_inv2,L_inv3],dim=-2)

    return U_inv, D_inv, L_inv


def udl_inv_decomposition_3D_optimized(A, I, eps=1e-10):
    """
    Optimized UDL Decomposition of a square 3x3 matrix A or batch of square matrices. Then take the inverses. Optimized by Claude from version above.
    """
    L = torch.zeros_like(A)
    U = torch.zeros_like(A)
    
    # i = 2: Compute the bottom row of L and rightmost column of U
    L[..., 2, :] = A[..., 2, :]
    
    # Safe division for U computation
    divisor = L[..., 2, 2]
    safe_divisor = torch.where(torch.abs(divisor) > eps, divisor, eps * torch.sign(divisor + eps))
    U[..., 0, 2] = A[..., 0, 2] / safe_divisor
    U[..., 1, 2] = A[..., 1, 2] / safe_divisor
    
    # i = 1: Compute the middle row of L and middle column of U
    sum_l = torch.einsum('...ik,...kj->...ij', U[..., 1:2, 2:3], L[..., 2:3, :2])
    L[..., 1, 0] = A[..., 1, 0] - sum_l[..., 0, 0]
    L[..., 1, 1] = A[..., 1, 1] - sum_l[..., 0, 1]
    
    sum_u = torch.einsum('...jk,...ki->...ji', U[..., :1, 2:3], L[..., 2:3, 1:2])
    
    # Safe division for U computation
    divisor = L[..., 1, 1]
    safe_divisor = torch.where(torch.abs(divisor) > eps, divisor, eps * torch.sign(divisor + eps))
    U[..., 0, 1] = (A[..., 0, 1] - sum_u[..., 0, 0]) / safe_divisor
    
    # i = 0: Compute the top row of L
    sum_l = torch.einsum('...ik,...kj->...ij', U[..., 0:1, 1:3], L[..., 1:3, 0:1])
    L[..., 0, 0] = A[..., 0, 0] - sum_l[..., 0, 0]
    
    # Extract diagonal and compute D_inv with safe division
    D = torch.diagonal(L, dim1=-2, dim2=-1)
    safe_D = torch.where(torch.abs(D) > eps, D, eps * torch.sign(D + eps))
    D_inv = 1.0 / safe_D
    
    # Compute normalized L elements for use in L_inv with safe division
    safe_divisor_1_1 = torch.where(torch.abs(L[..., 1, 1]) > eps, L[..., 1, 1], eps * torch.sign(L[..., 1, 1] + eps))
    safe_divisor_2_2 = torch.where(torch.abs(L[..., 2, 2]) > eps, L[..., 2, 2], eps * torch.sign(L[..., 2, 2] + eps))
    
    L1_0 = L[..., 1, 0] / safe_divisor_1_1
    L2_0 = L[..., 2, 0] / safe_divisor_2_2
    L2_1 = L[..., 2, 1] / safe_divisor_2_2
    
    # Add identity to U
    U = U + I
    
    # Compute inverses directly without concatenations
    U_inv = torch.zeros_like(U)
    L_inv = torch.zeros_like(L)
    
    # U_inv computation (directly setting values instead of concatenating)
    U_inv[..., 0, 0] = 1.0
    U_inv[..., 0, 1] = -U[..., 0, 1]
    U_inv[..., 0, 2] = -U[..., 0, 2] + U[..., 0, 1] * U[..., 1, 2]
    U_inv[..., 1, 1] = 1.0
    U_inv[..., 1, 2] = -U[..., 1, 2]
    U_inv[..., 2, 2] = 1.0
    
    # L_inv computation (directly setting values instead of concatenating)
    L_inv[..., 0, 0] = 1.0
    L_inv[..., 1, 0] = -L1_0
    L_inv[..., 1, 1] = 1.0
    L_inv[..., 2, 0] = -L2_0 + L1_0 * L2_1
    L_inv[..., 2, 1] = -L2_1
    L_inv[..., 2, 2] = 1.0
    
    return U_inv, D_inv, L_inv

def W4_iteration(x, p, f , J, I):
        
    U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(J, I) # Does a UDL decomposition of J and returns the inverses of U, D, L
    
    # Update equations from the Okawa+2023 W4 method: (https://www.sciencedirect.com/science/article/pii/S0168927422002240)
    x_new = x + 0.5 * torch.einsum('...ij,...j->...i', L_inv, p)
    p_new = - 0.5 * torch.einsum('...i,...ij,...j->...i', D_inv , U_inv, f) # momentum
    
    return x_new, p_new, U_inv, D_inv, L_inv
