import torch
import re
import itertools


def check_additivity(symb, derivatives, precision=0.0001, very_verbose=False):

    def map_to_symbols(indices):
        return [symb[i] for i in indices]

    n_variables = len(symb)
    rest = None
    solutions = []
    # assign: 0 - exclusive to func1, 1 - exclusive to func2, 2 - in both
    for assignment in itertools.product([0,1,2], repeat=n_variables):
        group1 = {i for i, a in enumerate(assignment) if a in (0,2)}
        group2 = {i for i, a in enumerate(assignment) if a in (1,2)}
        exclusive1 = {i for i, a in enumerate(assignment) if a == 0}
        exclusive2 = {i for i, a in enumerate(assignment) if a == 1}
        if not exclusive1 or not exclusive2: continue
        valid = True
        for i in exclusive1:
            for j in exclusive2:
                if torch.abs(derivatives[:, i, j]).median() >= precision:
                    valid = False
                    break
            if not valid: break
        if valid:
            if very_verbose: print(f"Additivity between x{map_to_symbols(sorted(group1))} and x{map_to_symbols(sorted(group2))}")
            non_intersecting = (2 not in assignment)
            rank_val = min(len(group1), len(group2))
            solutions.append((non_intersecting, rank_val, assignment, group1, group2))
    if not solutions:
        if very_verbose:
            for i in range(n_variables):
                for j in range(n_variables):
                    if i != j:
                        print(f"Derivs between x{map_to_symbols([i])} and x{map_to_symbols([j])}: {torch.abs(derivatives[:, i, j]).median().item()}")
            print(f"There is no additivity (in NN{map_to_symbols(_ for _ in range(n_variables))})")
        return False, -1, -1, False, rest
    # Sort: non-intersecting solutions come first (using not non_intersecting as key component), then by the size of the smallest group.
    solutions.sort(key=lambda x: (not x[0], x[1]))
    solution_best = solutions[0]
    group1 = sorted(solution_best[3])
    group2 = sorted(solution_best[4])
    complete_add = set(group1).isdisjoint(set(group2))
    rest = list(set(group1) & set(group2))      # elements that are in both groups, i.e. not uniquely assigned.
    if very_verbose: 
        for i in range(n_variables):
            for j in range(n_variables):
                if i != j:
                    print(f"Derivs between x{map_to_symbols([i])} and x{map_to_symbols([j])}: {torch.abs(derivatives[:, i, j]).median().item()}")
    if not rest:
        print(f"All additive for x{map_to_symbols(group1)}, complement x{map_to_symbols(group2)} (in NN{map_to_symbols(_ for _ in range(n_variables))})")
    else:
        print(f"There is additivity between x{map_to_symbols(group1)} and x{map_to_symbols(group2)} (in NN{map_to_symbols(_ for _ in range(n_variables))}), rest: {map_to_symbols(rest)}")
    return True, group1, group2, complete_add, rest


def check_multiplicativity(symb, d2ydx2_vals, dydx_vals, y_vals, precision=0.0001, mad_b_precision=0.1, big=1e10, eps=1e-10, very_verbose=False):
    # The multiplicative separability condition is less trivial than the additive condition.

    # Say we have
    # y = f(x1) * g(x2) = f * g
    # Diff wrt x1:
    # =>  dy/dx1 = df/dx1 * g
    # => (dy/dx1) / y = (df/dx1) / f
    
    # Diff wrt x2:
    # (d^2y/dx1 dx2) / y -  (dy/dx1)/y^2 * (dy/dx2) = 0
    
    # So our multiplicative separability constraint is:
    # y * d^2y/dx1 dx2 = (dy/dx1) * (dy/dx2)
    
    # For the case where an additive constant is present, say y = f(x1) * g(x2) + b
    # all the above stays the same, except that “naked” versions of y become (y-b).
    
    # So we want to check if there is a "b" such that:
    # (y-b) * d^2y/dx1 dx2 = (dy/dx1) * (dy/dx2)          
    # => b = y - (dy/dx1) * (dy/dx2) / (d^2y/dx1 dx2)    has small scatter.

    # Since we're building up the network with additive and multiplicative parts, we may end up with, e.g.:
    # F = h(x0) + f(x1)*g(x2) + c
    
    # where h(x0=0) isn’t zero. However, we can always imagine that we have fitted a H(x0) which does obey H(x0=0)=0. Then
    
    # F = H(x0) + f(x1)*g(x2) + b
    
    # We can then define
    
    # y = F - H(x0) = f(x1)*g(x2) + b

    # Just like above, this means we have separability if
    
    # (y-b) * d^2y/dx1 dx2 = (dy/dx1) * (dy/dx2)
    # =>
    # b = y - (dy/dx1) * (dy/dx2) / (d^2y/dx1 dx2)
    
    # i.e. we can find a value of b for each set of y, and its derivatives. 
    # So we have multiplicative separability if there is a small scatter in the values of b derived from the sample.

    def map_to_symbols(indices):   # Helper function to map indices to symbols
        return [symb[i] for i in indices]

    n_variables = len(symb)
    best_sep = big
    found_any = False
    best_g1, best_g2 = [], []
    rest = None

    y = y_vals.squeeze()
    y_scale = torch.median(abs(y))
    b_vals = y.unsqueeze(-1).unsqueeze(-1) - (dydx_vals.unsqueeze(-1) * dydx_vals.unsqueeze(-2))/d2ydx2_vals
    
    multiplicativity = torch.zeros(n_variables, n_variables, dtype=torch.bool, device=y_vals.device)
    for i in range(n_variables):
        all_multiplicative_for_i = True
        for j in range(n_variables):
            if j == i:
                continue

            b_list = b_vals[:, i, j][torch.abs(d2ydx2_vals[:, i, j]) > eps]   # to avoid cases where d2ydx2_vals is ~zero
            b_median = torch.median(b_list.clone().detach())

            mad_b = torch.median(torch.abs(b_list.clone().detach() - b_median))
            mad_b_scaled = mad_b / (y_scale + eps)

            d2lnydx2_vals = d2ydx2_vals[:, i, j]/(y - b_median) - dydx_vals[:, i] * dydx_vals[:, j]/(y - b_median)**2
            med_derivs_ij = torch.abs(d2lnydx2_vals.median())

            # print(f"i={i}, j={j}, med_derivs_ij={med_derivs_ij}, mad_b_scaled={mad_b_scaled}, b_median={b_median}, mad_b={mad_b}")
            if med_derivs_ij < precision and mad_b_scaled < mad_b_precision:
                if very_verbose: print(f"There is     multiplicativity between x{i} and x{j}: derivs {med_derivs_ij.item()}, mad_b {mad_b_scaled.item()}")
                multiplicativity[i, j] = True
                if med_derivs_ij < best_sep:
                    best_sep = med_derivs_ij
                    best_g1, best_g2 = [i], [j]
                found_any = True
            else:
                if very_verbose: print(f"There is NOT multiplicativity between x{i} and x{j}: derivs {med_derivs_ij.item()}, mad_b {mad_b_scaled.item()}")
                all_multiplicative_for_i = False

        # If x_i is multiplicative with all others, return that group
        if all_multiplicative_for_i:
            group1 = [i]
            group2 = [k for k in range(n_variables) if k != i]
            print(f"All multiplicative for x{map_to_symbols(group1)}, complement x{map_to_symbols(group2)} (in NN{map_to_symbols(_ for _ in range(n_variables))})")
            return True, group1, group2, True, rest  # (sep, g1, g2, complete_sep, rest)

    # If we found at least one pair, produce a grouping
    if found_any:
        rest = [x for x in range(n_variables) if x not in best_g1 and x not in best_g2]

        rest1, rest2, rest_both = [], [], []
        for x in rest:
            if   not multiplicativity[best_g1[0], x] and not multiplicativity[best_g2[0], x]:
                rest1.append(x)
                rest2.append(x)
            elif     multiplicativity[best_g1[0], x] and not multiplicativity[best_g2[0], x]:
                rest2.append(x)
            elif not multiplicativity[best_g1[0], x] and     multiplicativity[best_g2[0], x]:
                rest1.append(x)
            elif     multiplicativity[best_g1[0], x] and     multiplicativity[best_g2[0], x]:
                # rest1.append(x)
                # rest2.append(x)
                rest_both.append(x)
        # if an element of rest_both is mutiplicative with all elements of rest1, then it should be in rest2 and vice versa. Otherwise, it should be in both.
        for x in rest_both:
            if all([multiplicativity[x, y] for y in rest1]):
                rest2.append(x)
                # print(f"appending x{map_to_symbols([x])} to rest2")
            elif all([multiplicativity[x, y] for y in rest2]):
                rest1.append(x)
                # print(f"appending x{map_to_symbols([x])} to rest1")
            else:
                rest1.append(x)
                rest2.append(x)

        # print(f"Initial multiplicativity between x{map_to_symbols(best_g1)} and x{map_to_symbols(best_g2)}, rest: {map_to_symbols(rest)} (in NN{map_to_symbols(_ for _ in range(n_variables))})")
        group1 = sorted(best_g1 + rest1)
        group2 = sorted(best_g2 + rest2)
        print(f"There is multiplicativity between x{map_to_symbols(group1)} and x{map_to_symbols(group2)} (in NN{map_to_symbols(_ for _ in range(n_variables))}), rest: {map_to_symbols(rest)}")
        return True, group1, group2, False, map_to_symbols(rest)
    
    print(f"There is no multiplicativity (in NN{map_to_symbols(_ for _ in range(n_variables))})")
    return False, -1, -1, False, rest


def check_separability(symb, index, model, datagen, precision_sum=0.0001, precision_mult=0.0001, device=None, eps=1.0e-8):

    var_x_all = []
    for batch_data in datagen:
        x, _ = batch_data
        var_x_all.append(x)
    var_x = torch.cat(var_x_all, dim=0)

    var_x = var_x.to(device)
    y_vals      = model(var_x)
    dydx_vals   = model.grad(var_x)
    d2ydx2_vals = model.grad_grad(var_x)

    print(f"symb: {symb}, index: {index}, var_x: {var_x.shape}, y_vals: {y_vals.shape}, dydx_vals: {dydx_vals.shape}, d2ydx2_vals: {d2ydx2_vals.shape}")

    # Our separability checks are currently only possible for scalar-valued functions, so we're slicing out the first element here.
    # We're currently ignoring all the other output dimensions of the model. ********BEWARE********
    # This could be generalized to multiple output dimensions, but it would require a more complex separability check.

    y_med = torch.median(y_vals[:, 0, ...])
    y_mad = torch.median(torch.abs(y_vals[:, 0, ...] - y_med))
    print(f"Median of sub-model: {y_med}, median absolute deviation: {y_mad}")
    y_med = torch.abs(y_med) + eps

    # Normalize by the median absolute deviation of the *sub-model* (the idea being that the precision of the separability relates to the precision of the sub-model)
    y_vals = y_vals[:, 0, ...]           / y_mad
    dydx_vals = dydx_vals[:, 0, ...]     / y_mad
    d2ydx2_vals = d2ydx2_vals[:, 0, ...] / y_mad

    rest_add = None
    rest_mult = None

    add,  g1_add,  g2_add,  complete_add,  resta_new = check_additivity(      symb, d2ydx2_vals,                    precision_sum)
    mult, g1_mult, g2_mult, complete_mult, restm_new = check_multiplicativity(symb, d2ydx2_vals, dydx_vals, y_vals, precision_mult)
    rest_add  = resta_new if rest_add  is None else (rest_add  + resta_new if resta_new else rest_add)
    rest_mult = restm_new if rest_mult is None else (rest_mult + restm_new if restm_new else rest_mult)
    
    def map_to_symbols(indices):   # Helper function to map indices to symbols
        return [symb[i] for i in indices]
    
    proposed_separabily_list = []
    if complete_mult:
        proposed_separabily_list.append([torch.multiply, map_to_symbols(g1_mult), map_to_symbols(g2_mult)])
    if complete_add:
        proposed_separabily_list.append([torch.add,      map_to_symbols(g1_add),  map_to_symbols(g2_add)])
    if mult and not complete_mult:
        proposed_separabily_list.append([torch.multiply, map_to_symbols(g1_mult), map_to_symbols(g2_mult)])
    if add and not complete_add:
        proposed_separabily_list.append([torch.add,      map_to_symbols(g1_add),  map_to_symbols(g2_add)])

    return proposed_separabily_list, rest_add, rest_mult


def check_separability_ops(symb, index, model, datagen, precision_sum=0.0001, precision_mult=0.0001, device=None, eps=1.0e-8):

    var_x_all = []
    var_y_all = []
    for batch_data in datagen:
        x, y = batch_data
        var_x_all.append(x)
        var_y_all.append(x)
    var_x = torch.cat(var_x_all, dim=0)
    var_y = torch.cat(var_y_all, dim=0)

    var_x = var_x.to(device)
    var_y = var_y.to(device)
    y_vals      = model(var_x)
    dydx_vals   = model.grad(var_x)
    d2ydx2_vals = model.grad_grad(var_x)

    print(f"symb: {symb}, index: {index}, var_x: {var_x.shape}, y_vals: {y_vals.shape}, dydx_vals: {dydx_vals.shape}, d2ydx2_vals: {d2ydx2_vals.shape}")

    # Our separability checks are currently only possible for scalar-valued functions, so we're slicing out the first element here.
    # We're currently ignoring all the other output dimensions of the model. ********BEWARE********
    # This could be generalized to multiple output dimensions, but it would require a more complex separability check.
    y_vals = y_vals[:, 0, ...]
    dydx_vals = dydx_vals[:, 0, ...]
    d2ydx2_vals = d2ydx2_vals[:, 0, ...]

    y_ops = [torch.nn.Identity(), torch.reciprocal, 
            torch.sqrt, torch.square,
            torch.sin, torch.asin, 
            torch.cos, torch.acos, 
            torch.tan, torch.atan,
            torch.exp, torch.log]

    dy_ops = [lambda x: torch.ones_like(x), lambda x: -1/x**2,
            lambda x: 1/(2*torch.sqrt(x)), lambda x: 2*x,
            torch.cos, lambda x: 1/torch.sqrt(1-x**2),
            lambda x: -torch.sin(x), lambda x: -1/torch.sqrt(1-x**2),
            lambda x: 1/torch.cos(x)**2, lambda x: 1/(1+x**2),
            torch.exp, lambda x: 1/x]

    d2y_ops = [lambda x: torch.zeros_like(x), lambda x: 2/x**3,
            lambda x: -1/(4*x**(3/2)), lambda x: 2*torch.ones_like(x),
            lambda x: -torch.sin(x), lambda x: x/((1-x**2)**(3/2)),
            lambda x: -torch.cos(x), lambda x: -x/((1-x**2)**(3/2)),
            lambda x: 2*torch.sin(x)/torch.cos(x)**3, lambda x: -2*x/(1+x**2)**2,
            torch.exp, lambda x: -1/x**2]
    
    candidate_sep_ops = [False] * len(y_ops)
    for i, (op, dop, d2op) in enumerate(zip(y_ops, dy_ops, d2y_ops)):
        op_str = op.__name__ if hasattr(op, '__name__') else str(op)
        print(f"Trying transformation {op_str}")
        try:
            transformed_var_y = op(var_y)
            if torch.isnan(transformed_var_y).any() or torch.isinf(transformed_var_y).any():
                raise ValueError("Invalid y DATA values from op")
            transformed_y_vals = op(y_vals)
            if torch.isnan(transformed_y_vals).any() or torch.isinf(transformed_y_vals).any():
                raise ValueError("Invalid values from op")
            tmp_dop = dop(y_vals)
            if torch.isnan(tmp_dop).any() or torch.isinf(tmp_dop).any():
                raise ValueError("Invalid values from dop")
            tmp_d2op = d2op(y_vals)
            if torch.isnan(tmp_d2op).any() or torch.isinf(tmp_d2op).any():
                raise ValueError("Invalid values from d2op")
            # print(f"{tmp_dop.shape=}, {tmp_d2op.shape=}, {dydx_vals.shape=}, {d2ydx2_vals.shape=}")
            transformed_dydx_vals = torch.einsum('b,bn->bn', tmp_dop, dydx_vals)
            # print(f"{transformed_dydx_vals.shape=}")
            outer_dydx = torch.einsum('bi,bj->bij', dydx_vals, dydx_vals)
            # print(f"{outer_dydx.shape=}")
            transformed_d2ydx2_vals = torch.einsum('b,bij->bij', tmp_d2op, outer_dydx) + \
                                      torch.einsum('b,bij->bij', tmp_dop, d2ydx2_vals)
            # print(f"{transformed_d2ydx2_vals.shape=}")
        except Exception as e:
            print("Skipping transformation", op.__name__ if hasattr(op, '__name__') else str(op), "due to domain error:", e)
            continue
 
        y_med = torch.median(transformed_var_y)
        y_mad = torch.median(torch.abs(transformed_var_y - y_med))
        print(f"Median of model: {y_med}, median absolute deviation: {y_mad}, precision: {precision_sum}, {precision_mult}")
        y_med = torch.abs(y_med) + eps

        # Normalize by the median absolute deviation of the *DATA*
        transformed_y_vals = transformed_y_vals           / y_mad
        transformed_dydx_vals = transformed_dydx_vals     / y_mad
        transformed_d2ydx2_vals = transformed_d2ydx2_vals / y_mad


        add,  g1_add,  g2_add,  complete_add,  resta_new = check_additivity(      symb, transformed_d2ydx2_vals,                                            precision_sum)
        mult, g1_mult, g2_mult, complete_mult, restm_new = check_multiplicativity(symb, transformed_d2ydx2_vals, transformed_dydx_vals, transformed_y_vals, precision_mult)
        
        if add or mult:
            print(f"Found separability candidate separability for op {op_str}, {i}\n")
            candidate_sep_ops[i] = True
        else:
            print(f"No candidate separability for op {op_str}, {i}\n")
            candidate_sep_ops[i] = False

    print(f"Recap:")
    for (op, possible) in zip(y_ops, candidate_sep_ops):
        op_str = op.__name__ if hasattr(op, '__name__') else str(op)
        if possible:
            print(f"Transformation {op_str} is a candidate for separability: {possible}")
    print()

    return candidate_sep_ops


# Recursively parse a "prefix" expression (operator first, then subexpressions)
def parse_prefix(tokens, idx=0):
    op_map = {
        torch.add: '+',
        torch.multiply: '*',
        torch.sub: '-',
        torch.div: '/',
    }

    if idx >= len(tokens):
        return "", idx

    current = tokens[idx]

    # If current is an operator, parse the next two subexpressions
    if callable(current) and current in op_map:
        left_expr, next_idx = parse_prefix(tokens, idx+1)
        right_expr, next_idx = parse_prefix(tokens, next_idx)
        return f"({left_expr} {op_map[current]} {right_expr})", next_idx

    # If current is a list, parse that entire sub-list
    elif isinstance(current, list):
        return f"NN{current}", idx+1

    # If current is an integer, interpret it as a neural-network block
    elif isinstance(current, int):
        return f"NN[{current}]", idx+1

    # Fallback for anything else (e.g. literal number)
    else:
        return str(current), idx+1


class Var:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"Var({self.name})"

class BinOp:
    def __init__(self, op, left, right):
        self.op = op
        self.left = left
        self.right = right

    def __repr__(self):
        return f"BinOp({self.op}, {self.left}, {self.right})"

def tokenize(expr_str):
    token_pattern = r'\(|\)|\+|\*|NN\[[^\]]*\]'
    tokens = re.findall(token_pattern, expr_str)
    return tokens

def parse_expression(tokens, i=0):
    (left_node, i) = parse_term(tokens, i)
    while i < len(tokens) and tokens[i] == '+':
        op = tokens[i]
        i += 1
        (right_node, i) = parse_term(tokens, i)
        left_node = BinOp(op, left_node, right_node)
    return (left_node, i)

def parse_term(tokens, i=0):
    (left_node, i) = parse_factor(tokens, i)
    while i < len(tokens) and tokens[i] == '*':
        op = tokens[i]
        i += 1
        (right_node, i) = parse_factor(tokens, i)
        left_node = BinOp(op, left_node, right_node)
    return (left_node, i)

def parse_factor(tokens, i=0):
    t = tokens[i]
    if t == '(':
        i += 1
        (node, i) = parse_expression(tokens, i)
        if i >= len(tokens) or tokens[i] != ')':
            raise ValueError("Missing closing parenthesis")
        i += 1
        return (node, i)
    else:
        # Must be something like NN[...] (including possible spaces)
        if not (t.startswith('NN[') and t.endswith(']')):
            raise ValueError(f"Unexpected token: {t}")
        node = Var(t)
        i += 1
        return (node, i)

def parse(expr_str):
    ts = tokenize(expr_str)
    (node, idx) = parse_expression(ts, 0)
    if idx != len(ts):
        raise ValueError("Extra tokens after valid expression.")
    return node

def precedence(op):
    if op == '+':
        return 1
    elif op == '*':
        return 2
    return 0

def to_string(ast, parent_op=None):
    if isinstance(ast, Var):
        return ast.name

    if isinstance(ast, BinOp):
        left_str = to_string(ast.left, ast.op)
        right_str = to_string(ast.right, ast.op)
        s = f"{left_str} {ast.op} {right_str}"

        if parent_op is not None:
            if precedence(ast.op) < precedence(parent_op):
                s = f"({s})"
        return s

    raise ValueError("Unknown AST node type.")

def simplify_expression_string(expr_str):
    ast = parse(expr_str)
    return to_string(ast)

def conv_expression(expressions):
    expression = parse_prefix(expressions, 0)[0]
    expression = simplify_expression_string(expression)
    expression = re.sub(r'\[(\d+(?:,\s*\d+)*)\]', 
                       lambda m: '[x' + m.group(1).replace(', ', ', x') + ']', 
                       expression)
    return expression
