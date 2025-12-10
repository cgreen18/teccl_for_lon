# Copyright (c) 2025 Purdue University
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met: redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer;
# redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution;
# neither the name of the copyright holders nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Authors: Conor Green

"""
Description:
    Provide wrapper for LP/ILP/MILP solvers
    Allows "under the hood" switching between proprietary (e.g., Gurobi) and open-source (e.g., HiGHS)

"""

# std
import argparse
import os
from enum import Enum

# pipd
import numpy as np

# HiGHS
import highspy

# Gurobi
import gurobipy as gp
from gurobipy import GRB

# OR-tools
from ortools.linear_solver.python import model_builder
from ortools.math_opt.python import mathopt
from ortools.math_opt.python import solve as mathopt_solve


# Related
################################################################################
class GenericMILPAPIException(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message

class GenericMILPAPISolvers(str, Enum):
    GUROBI = 'gurobi'
    HIGHS = 'highs'
    ORTOOLS = 'ortools'
    ORTOOLS_MB = 'ortools_mb'
    # TODO SCIPY
    # TODO CPLEX

class GenericMILPAPISolverParams(Enum):
    METHOD = 'method'
    TIME_LIMIT = 'time_limit'

# TODO decide best way to handle these types of things?
class GenericMILPAPIRelations(Enum):
    EQUAL = '=='
    LTE = '<='
    GTE = '>='

class GenericMILPAPIVariableTypes(Enum):
    CONTINUOUS = 'continuous'
    INTEGER = 'integer'
    BINARY = 'binary'

class GenericMILPAPIObjectiveSense(Enum):
    MAX = 'maximization'
    MIN = 'minimization'

class GenericMILPAPIStatus(Enum):
    SOLVED = 'solved'

# API class
################################################################################

class GenericMILPAPI:

    # class vars
    # ----------
    verbose = False

    # basic info
    licensed_solvers = [GenericMILPAPISolvers.GUROBI]

    supported_solvers = [GenericMILPAPISolvers.GUROBI, GenericMILPAPISolvers.HIGHS, GenericMILPAPISolvers.ORTOOLS, GenericMILPAPISolvers.ORTOOLS_MB]

    # translations for each solver
    TRANSLATE_INFINITY = {GenericMILPAPISolvers.HIGHS : highspy.kHighsInf,
                GenericMILPAPISolvers.GUROBI : float('inf'),
                GenericMILPAPISolvers.ORTOOLS : np.inf,
                GenericMILPAPISolvers.ORTOOLS_MB : np.inf}

    # init(s)
    # ################################################################################

    def __init__(self, solver='highs', license_filepath=None):

        self.solver_type = self.translate_solver_to_enum_(solver)

        self.license_filepath = license_filepath
        if self.requires_license_(self.solver_type) and license_filepath is None:
            raise GenericMILPAPIException(f"ERROR: Solver {self.solver_type} requires license.")

        self.model = self.build_model_(self.solver_type)

        # some solvers like to return a "solver" object
        self.result_solver = None

        self.obj_sense = None

        # helpful stats (often for asserts)
        self.n_vars = 0
        self.n_constrs = 0

        # assume lp
        self.is_continuous = True

        self.solved = False

        # tracking
        self.var_bounds = {}
        self.var_name_to_ptr_map = {}
        self.var_ptr_to_name_map = {}
        self.vars = []

        # for M and epsilon constraints
        # TODO tune this...
        self.bigM = 10**2
        self.smallE = 0.0001

    # class methods
    # ################################################################################
    @classmethod
    def translate_solver_to_enum_(cls, solver):
        if isinstance(solver,str):
            cleansed_solver_str = solver.lower().replace('-','')
            return GenericMILPAPISolvers(cleansed_solver_str)
        elif isinstance(solver,GenericMILPAPISolvers):
            return solver
        raise GenericMILPAPIException(f"Unknown solver_type {solver} of type {type(solver)}. Options : {cls.supported_solvers}")

    @classmethod
    def calc_model_type_(cls, model):

        if isinstance(model, highspy.Highs):
            return GenericMILPAPISolvers.HIGHS
        elif isinstance(model, gp.Model):
            return GenericMILPAPISolvers.GUROBI
        # depends on how it was built
        elif isinstance(model, model_builder.ModelBuilder):
            return GenericMILPAPISolvers.ORTOOLS_MB
        elif isinstance(model, mathopt.Model):
            return GenericMILPAPISolvers.ORTOOLS

        # else
        raise GenericMILPAPIException(f"ERROR: Unrecognized model type for {model} of type {type(model)}.")

    @classmethod
    def requires_license_(cls, solver_type):
        if solver_type in cls.licensed_solvers:
            return True
        return False

    @classmethod
    def build_model_(cls, solver_type):

        # calc_model_type_ errors on unrecognized type
        model_type = cls.translate_solver_to_enum_(solver_type)

        if model_type == GenericMILPAPISolvers.HIGHS:
            return highspy.Highs()
        elif model_type == GenericMILPAPISolvers.GUROBI:
            return gp.Model()
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            return model_builder.ModelBuilder()
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            return mathopt.Model()

    # building model
    # ################################################################################

    # expressions
    # -----------

    def create_expression_sum(self, var_list, coeffs=None):
        assert(self.model)

        if coeffs is None:
            coeffs = [1]*len(var_list)

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if model_type == GenericMILPAPISolvers.HIGHS:
            expr = 0
            for i, var in enumerate(var_list):
                expr += var*coeffs[i]
            return expr
        elif model_type == GenericMILPAPISolvers.GUROBI:
            expr = gp.LinExpr()
            for i, var in enumerate(var_list):
                expr += var*coeffs[i]
            return expr
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            raise GenericMILPAPIException(f"UNSUPPORTED: Expression generation for model type {model_type}.")
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            raise GenericMILPAPIException(f"UNSUPPORTED: Expression generation for model type {model_type}.")

    # constraints
    # -----------
    def _add_linear_constr_equal(self, lhs, rhs, name):
        assert(self.model)

        if name == None:
            name = f'constr{self.n_constrs}'

        constr_ptr = None

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if model_type == GenericMILPAPISolvers.HIGHS:
            constr_ptr = self.model.addConstr(lhs == rhs, name=name)
        elif model_type == GenericMILPAPISolvers.GUROBI:
            constr_ptr = self.model.addConstr(lhs == rhs, name=name)
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            constr_ptr = self.model.add(lhs == rhs, name=name)
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            constr_ptr = self.model.add_linear_constraint(lhs == rhs, name=name)

        self.n_constrs += 1

        return constr_ptr

    def _add_linear_constr_lte(self, lhs, rhs, name):
        assert(self.model)

        if name == None:
            name = f'constr{self.n_constrs}'

        constr_ptr = None

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if model_type == GenericMILPAPISolvers.HIGHS:
            constr_ptr = self.model.addConstr(lhs <= rhs, name=name)
        elif model_type == GenericMILPAPISolvers.GUROBI:
            constr_ptr = self.model.addConstr(lhs <= rhs, name=name)
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            constr_ptr = self.model.add(lhs <= rhs, name=name)
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            constr_ptr = self.model.add_linear_constraint(lhs <= rhs, name=name)

        self.n_constrs += 1

        return constr_ptr

    def _add_linear_constr_gte(self, lhs, rhs, name):
        assert(self.model)

        if name == None:
            name = f'constr{self.n_constrs}'

        constr_ptr = None

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if model_type == GenericMILPAPISolvers.HIGHS:
            constr_ptr = self.model.addConstr(lhs >= rhs, name=name)
        elif model_type == GenericMILPAPISolvers.GUROBI:
            constr_ptr = self.model.addConstr(lhs >= rhs, name=name)
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            constr_ptr = self.model.add(lhs >= rhs, name=name)
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            constr_ptr = self.model.add_linear_constraint(lhs >= rhs, name=name)

        self.n_constrs += 1

        return constr_ptr

    def add_linear_constr(self, lhs, rhs, relation, name=None, coeffs=None):

        if relation == GenericMILPAPIRelations.EQUAL:
            return self._add_linear_constr_equal(lhs,rhs,name)
        if relation == GenericMILPAPIRelations.LTE:
            return self._add_linear_constr_lte(lhs,rhs,name)
        if relation == GenericMILPAPIRelations.GTE:
            return self._add_linear_constr_gte(lhs,rhs,name)

    def add_indicator_constr(self, cond, result, name=None):
        assert(self.model)

        if name == None:
            name = f'constr{self.n_constrs}'

        constr_ptr = None

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        # TODO
        raise GenericMILPAPIException(f"UNSUPPORTED: Indicator constr.")

        return constr_ptr

    def add_min_constr(self, lhs, rhs_list, name=None, bigM=None):
        assert(self.model)

        if name == None:
            name = f'constr{self.n_constrs}'
        
        if bigM is None:
            # use global
            bigM = self.bigM

        rhs_size = len(rhs_list)

        constr_ptr = None

        # NOTE: may only works if the lhs (result) var is being minimized in objective

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if model_type == GenericMILPAPISolvers.HIGHS:
            # indicators for min
            zees = [self.add_variable_binary() for _ in range(rhs_size)]
            # sum(zees) == 1 => only one selection
            _expr = self.create_expression_sum(zees)
            self.add_linear_constr(_expr, 1, GenericMILPAPIRelations.EQUAL)

            # lhs <= rhs_i
            for rhs in rhs_list:
                _lhs_vars = [lhs, rhs]
                _coeffs = [1, -1]
                _expr = self.create_expression_sum(_lhs_vars, coeffs=_coeffs)
                self.add_linear_constr(_expr, 0, GenericMILPAPIRelations.LTE)

            # lhs >= rhs_i - bigM(1-zees_i)
            # lhs - rhs_i - bigM*zees_i >= -bigM
            for i, rhs in enumerate(rhs_list):
                _lhs_vars = [lhs, rhs, zees[i]]
                _coeffs = [1, -1, -bigM]
                _expr = self.create_expression_sum(_lhs_vars, coeffs=_coeffs)
                self.add_linear_constr(_expr, -bigM, GenericMILPAPIRelations.GTE)

        # TODO
        else:
            raise GenericMILPAPIException(f"UNSUPPORTED: Min constr for model type {model_type}")

        # no single constraint
        return None

    def add_max_constr(self, lhs, rhs_list, name=None, bigM=None):
        assert(self.model)

        if name is None:
            name = f'constr{self.n_constrs}'
        if bigM is None:
            bigM = self.bigM

        rhs_size = len(rhs_list)

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if model_type == GenericMILPAPISolvers.HIGHS:
            # selector binaries for which rhs is the maximum
            zees = [self.add_variable_binary() for _ in range(rhs_size)]
            # sum(zees) == 1  => select exactly one
            _expr = self.create_expression_sum(zees)
            self.add_linear_constr(_expr, 1, GenericMILPAPIRelations.EQUAL)

            # 1) lhs >= rhs_i   (lhs must be at least every candidate)
            for rhs in rhs_list:
                _lhs_vars = [lhs, rhs]
                _coeffs   = [1.0, -1.0]            # lhs - rhs_i >= 0
                _expr = self.create_expression_sum(_lhs_vars, coeffs=_coeffs)
                self.add_linear_constr(_expr, 0.0, GenericMILPAPIRelations.GTE)

            # 2) lhs <= rhs_i + M(1 - z_i)
            #    <=> lhs - rhs_i + M*z_i <= M
            for i, rhs in enumerate(rhs_list):
                _lhs_vars = [lhs, rhs, zees[i]]
                _coeffs   = [1.0, -1.0, bigM]      # lhs - rhs_i + M*z_i <= M
                _expr = self.create_expression_sum(_lhs_vars, coeffs=_coeffs)
                self.add_linear_constr(_expr, bigM, GenericMILPAPIRelations.LTE)

        else:
            raise GenericMILPAPIException(f"UNSUPPORTED: Max constr for model type {model_type}")

        self.n_constrs += 1

        # no single constraint to return (mirrors add_min_constr)
        return None

    def add_and_constr(self, resultant, lhs_list, rhs, relationship, name=None, bigM=None, smallE=None):
        assert(self.model)

        assert(isinstance(relationship,GenericMILPAPIRelations))

        # TODO assert lhs are vars
        # TODO assert rhs are numerics

        if name == None:
            name = f'constr{self.n_constrs}'
        
        if bigM is None:
            # use global
            bigM = self.bigM
        if smallE is None:
            # use global
            smallE = self.smallE

        # TODO improve this!
        # Let v = lhs_list - rhs => L <= v <= U
        # for binary lhs_list then L = -rhs, U = |lhs_list| - rhs
        L = -rhs
        U = len(lhs_list) - rhs

        constr_ptr = None

        # NOTE: may only works if the lhs (result) var is being minimized in objective

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if model_type == GenericMILPAPISolvers.HIGHS:

            if relationship == GenericMILPAPIRelations.LTE:
                raise GenericMILPAPIException(f"UNSUPPORTED: And LTE constr.")
            elif relationship == GenericMILPAPIRelations.GTE:
                raise GenericMILPAPIException(f"UNSUPPORTED: And GTE constr.")
            elif relationship == GenericMILPAPIRelations.EQUAL:
                v = self.add_variable_continuous(lb=L, ub=U)

                # v - lhs_list == -rhs
                _lhs_vars = [v]
                _coeffs = [1]
                for l in lhs_list:
                    _lhs_vars.append(l)
                    _coeffs.append(-1)
                _expr = self.create_expression_sum(_lhs_vars, coeffs=_coeffs)
                self.add_linear_constr(_expr, -rhs, GenericMILPAPIRelations.LTE)


                t1 = self.add_variable_binary()
                t2 = self.add_variable_binary()

                # v <= smallE + (U - smallE)*(1 - t1)
                # v <= smallE + U - smallE - U*t1 + smallE*t1
                # v - smallE*t1 + U*t1 <= U
                _lhs_vars = [v, t1, t1]
                _coeffs = [1, -smallE, U]
                _expr = self.create_expression_sum(_lhs_vars, coeffs=_coeffs)
                self.add_linear_constr(_expr, U, GenericMILPAPIRelations.LTE)

                # -v <= smallE + (-L - smallE)*(1 - t2)
                # -v <= smallE - L - smallE + L*t2 + smallE*t2
                # -v - L*t2 - smallE*t2 <= -L
                _lhs_vars = [v, t2, t2]
                _coeffs = [-1, -L, -smallE]
                _expr = self.create_expression_sum(_lhs_vars, coeffs=_coeffs)
                self.add_linear_constr(_expr, -L, GenericMILPAPIRelations.LTE)

                # resultant <= t1, resultant <= t2, resultant >= t1 + t2 - 1
                _lhs_vars = [resultant, t1]
                _coeffs = [1, -1]
                _expr = self.create_expression_sum(_lhs_vars, coeffs=_coeffs)
                self.add_linear_constr(_expr, 0, GenericMILPAPIRelations.LTE)

                _lhs_vars = [resultant, t2]
                _coeffs = [1, -1]
                _expr = self.create_expression_sum(_lhs_vars, coeffs=_coeffs)
                self.add_linear_constr(_expr, 0, GenericMILPAPIRelations.LTE)

                _lhs_vars = [resultant, t1, t2]
                _coeffs = [1, -1, -1]
                _expr = self.create_expression_sum(_lhs_vars, coeffs=_coeffs)
                self.add_linear_constr(_expr, -1, GenericMILPAPIRelations.GTE)

        # TODO
        else:
            raise GenericMILPAPIException(f"UNSUPPORTED: And constr.")

        # no single constraint
        return None

    # variables
    # ---------

    def add_variable_continuous(self, name=None, lb=0.0, ub=None):
        assert(self.model)

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if name == None:
            name = f'var{self.n_constrs}'

        if ub is None:
            ub = self.TRANSLATE_INFINITY[model_type]

        var_ptr = None

        if model_type == GenericMILPAPISolvers.HIGHS:
            var_ptr = self.model.addVariable(lb=lb, ub=ub, name=name)
        elif model_type == GenericMILPAPISolvers.GUROBI:
            var_ptr = self.model.addVar(lb=lb, ub=ub, vtype=GRB.CONTINUOUS,name=name)
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            var_ptr = self.model.new_num_var(lb,ub, name=name)
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            var_ptr = self.model.add_variable(lb=lb, ub=ub, name=name)

        self.n_vars += 1
        self.var_name_to_ptr_map[name] = var_ptr
        self.var_ptr_to_name_map[var_ptr] = name
        self.vars.append(var_ptr)

        self.var_bounds[var_ptr] = (lb,ub)

        # TODO tune
        self.bigM = max(self.bigM, 2*ub)

        return var_ptr

    def add_variable_binary(self, name=None):
        assert(self.model)

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if name == None:
            name = f'var{self.n_constrs}'

        var_ptr = None

        if model_type == GenericMILPAPISolvers.HIGHS:
            var_ptr = self.model.addBinary(name=name)
        elif model_type == GenericMILPAPISolvers.GUROBI:
            var_ptr = self.model.addVar(vtype=GRB.BINARY, name=name)
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            var_ptr = self.model.new_bool_var(myvarname)
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            raise GenericMILPAPIException(f"UNSUPPORTED: Binary variables for ortools.")

        self.n_vars += 1
        self.var_name_to_ptr_map[name] = var_ptr
        self.var_ptr_to_name_map[var_ptr] = name
        self.vars.append(var_ptr)

        self.var_bounds[var_ptr] = (0,1)

        return var_ptr

    def add_variable_integer(self, name=None, lb=0.0, ub=None):

        assert(self.model)

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if name == None:
            name = f'var{self.n_constrs}'

        if ub is None:
            ub = self.TRANSLATE_INFINITY[model_type]

        var_ptr = None

        if model_type == GenericMILPAPISolvers.HIGHS:
            var_ptr = self.model.addIntegral(name=name, lb=lb, ub=ub)
        elif model_type == GenericMILPAPISolvers.GUROBI:
            var_ptr = self.model.addVar(vtype=GRB.INTEGER, name=name, lb=lb, ub=ub)
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            raise GenericMILPAPIException(f"UNSUPPORTED: Integer variables for ortools model builder.")
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            raise GenericMILPAPIException(f"UNSUPPORTED: Integer variables for ortools.")

        self.n_vars += 1
        self.var_name_to_ptr_map[name] = var_ptr
        self.var_ptr_to_name_map[var_ptr] = name
        self.vars.append(var_ptr)

        self.var_bounds[var_ptr] = (lb,ub)

        # TODO tune
        self.bigM = max(self.bigM, 2*ub)

        return var_ptr

    def get_vars(self):
        return self.vars

    def get_var_name(self, var):
        if var not in self.var_ptr_to_name_map.keys():
            raise GenericMILPAPIException(f"ERROR: Variable {var} unrecognized")
        return self.var_ptr_to_name_map[var]

    # objectives
    # ----------

    def set_objective(self, var_or_expr, sense):

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        _gurobi_translation = {GenericMILPAPIObjectiveSense.MAX : GRB.MAXIMIZE,
                                GenericMILPAPIObjectiveSense.MIN : GRB.MINIMIZE}

        if model_type == GenericMILPAPISolvers.HIGHS:
            # if sense == GenericMILPAPIObjectiveSense.MAX:
            #     self.model.maximize(var_or_expr)
            # else:
            #     self.model.minimize(var_or_expr)
            self.obj_expr = var_or_expr
        elif model_type == GenericMILPAPISolvers.GUROBI:
            self.model.setObjective(var_or_expr, _gurobi_translation[sense])
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            if sense == GenericMILPAPIObjectiveSense.MAX:
                self.model.maximize(var_or_expr)
            else:
                self.model.minimize(var_or_expr)
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            if sense == GenericMILPAPIObjectiveSense.MAX:
                self.model.maximize(var_or_expr)
            else:
                self.model.minimize(var_or_expr)
        
        self.obj_sense = sense

    # solving model
    # ################################################################################

    def solve_model(self, solver_params={}):
        assert(self.model)

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if model_type == GenericMILPAPISolvers.HIGHS:
            self.solve_highs(solver_params)
        elif model_type == GenericMILPAPISolvers.GUROBI:
            self.solve_gurobi(solver_params)
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            self.solve_ortools(solver_params)
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            self.solve_ortools_model_builder(solver_params)
        
        self.solved = True

    def solve_highs(self, solver_params):
        assert(self.model)
        assert(self.obj_sense)
        assert(self.obj_expr)

        # TODO handle solver_params

        if self.obj_sense == GenericMILPAPIObjectiveSense.MAX:
            self.model.maximize(self.obj_expr)
        else:
            self.model.minimize(self.obj_expr)

        # self.run()

    def solve_gurobi(self, solver_params): 
        assert(self.model)

        # TODO handle solver_params

        self.model.optimize()

    def solve_ortools_model_builder(self, solver_params):
        assert(self.model)

        # TODO handle solver_params

        solver = model_builder.ModelSolver("PDLP")
        solver.enable_output(True)
        self.result_solver = solver.solve(self.model)

    def solve_ortools(self, solver_params):
        assert(self.model)

        # TODO handle solver_params

        # required
        solver_type = mathopt.SolverType.Simplex

        params = mathopt.SolveParameters(
            enable_output=True
        )
        solver = model_builder.ModelSolver(solver_type)

        self.result_solver = mathopt_solve.solve(self.model, solver_type, params=params)

    # post solve
    # ################################################################################

    def get_objective_value(self):
        assert(self.model)
        assert(self.solved)

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if model_type == GenericMILPAPISolvers.HIGHS:
            return self.model.getObjectiveValue()
        elif model_type == GenericMILPAPISolvers.GUROBI:
            return self.model.objVal
        elif model_type == GenericMILPAPISolvers.ORTOOLS:
            assert(self.result_solver)
            return self.result_solver.objective_value()
        elif model_type == GenericMILPAPISolvers.ORTOOLS_MB:
            assert(self.result_solver)
            return self.result_solver.objective_value

    def get_solved_vars_values(self, var_list):

        return [self.get_solved_var_value(v) for v in var_list]

    def get_solved_var_value(self, var):
        assert(self.model)
        assert(self.solved)

        if isinstance(var,int) or isinstance(var,float):
            return var

        # calc_model_type_ errors on unrecognized type
        model_type = self.calc_model_type_(self.model)

        if model_type == GenericMILPAPISolvers.HIGHS:
            solution = self.model.getSolution()
            solution_vals = solution.col_value
            idx = var.index
            return solution_vals[idx]
        else:
            raise GenericMILPAPIException(f'UNIMPLEMENTED: get_solved_var_values() for model_type {model_type}')

    def get_solved_vars_values_by_name(self, var_name_list):

        return [self.get_solved_var_value_by_name(v) for v in var_name_list]

    def get_solved_var_value_by_name(self, var_name):
        assert(self.model)
        assert(self.solved)

        var = self.var_name_to_ptr_map[var_name]

        return self.get_solved_var_value[var]

# main/testing
################################################################################


def main():

    # basic test

    generic_solver = GenericMILPAPI(solver='highs')

    x0 = generic_solver.add_variable_continuous()
    x1 = generic_solver.add_variable_continuous()

    generic_solver.add_linear_constr([x0, x1], 3, GenericMILPAPIRelations.LTE, coeffs=[1.5, 1])
    generic_solver.add_linear_constr([x1], 2, GenericMILPAPIRelations.LTE, coeffs=[1])

    generic_solver.set_objective(x0 + x1, GenericMILPAPIObjectiveSense.MAX)

    generic_solver.solve_model()

    var_values = generic_solver.get_solved_var_values()

if __name__ == "__main__":
    main()