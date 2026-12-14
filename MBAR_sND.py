#! /usr/bin/env python3
# -*- coding: utf-8 -*-
# vim:fenc=utf-8
#
#
# Distributed under terms of the MIT license.


import os,gc, random,time
import csv
import copy
import hashlib
import json
import sys
import numpy      as np

from   scipy.optimize import minimize
from scipy.stats import norm, skew, chi2
from scipy.linalg import sqrtm, inv
from scipy.special import log_ndtr
from multiprocessing import Pool


from argparse import ArgumentParser

cp_log_ndtr = None
log_ndtr_fallback_warned = False

def configure_backend(const):
    """Validate backend flags before calculation.

    CPU runs never import CuPy and require dist_ApproxQ=False.
    GPU runs import CuPy; missing dependencies terminate with an error message.
    Approximation requires both CuPy and usecupyQ=True.
    """
    global cp, cpndtr, cp_log_ndtr, log_ndtr_fallback_warned
    if not const.usecupyQ:
        if const.dist_ApproxQ:
            raise SystemExit("Error: dist_ApproxQ=True requires CuPy and usecupyQ=True; "
                             "approximation is unavailable with usecupyQ=False.")
        return
    try:
        import cupy as cp
        from cupyx.scipy import special as cp_special
        from cupyx.scipy.special import ndtr as cpndtr
    except ImportError as exc:
        raise SystemExit("Error: usecupyQ=True requires CuPy, but CuPy is not "
                         "installed or could not be imported: %s" % exc) from exc
    cp_log_ndtr = getattr(cp_special, "log_ndtr", None)
    if not const.dist_ApproxQ and cp_log_ndtr is None and not log_ndtr_fallback_warned:
        print("Warning: CuPy log_ndtr is unavailable; EM log-CDF evaluation will "
              "transfer values to the CPU and use scipy.special.log_ndtr. "
              "Other GPU calculations are unchanged.", file=sys.stderr, flush=True)
        log_ndtr_fallback_warned = True

def validate_variance(variance, source):
    values = np.asarray(variance)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise SystemExit("Error: variance/covariance eigenvalues must be finite and "
                         "positive in %s (got %s). Check the analysis and data "
                         "processing." % (source, values))

def validate_finite(value, source):
    values = np.asarray(value)
    if not np.isrealobj(values) or not np.all(np.isfinite(values)):
        raise SystemExit("Error: %s must contain finite real values (got %s)."
                         % (source, values))

def validate_em_covariance(value, dim, source):
    validate_finite(value, source)
    matrix = np.atleast_2d(value)
    if matrix.shape != (dim, dim):
        raise SystemExit("Error: invalid covariance shape in %s: %s."
                         % (source, matrix.shape))
    if not np.allclose(matrix, matrix.T):
        raise SystemExit("Error: covariance must be symmetric in %s." % source)
    validate_variance(np.linalg.eigvalsh(matrix), source)

class EMConvergenceError(RuntimeError):
    """An EM initial-value trial failed to converge."""

def validate_optimization(result, shape, source, failure_type=SystemExit,
                          require_success=True):
    if not result.success and require_success:
        raise failure_type("Error: %s failed (status=%s): %s"
                           % (source, result.status, result.message))
    if np.shape(result.x) != shape:
        raise SystemExit("Error: invalid solution shape in %s: expected %s, got %s."
                         % (source, shape, np.shape(result.x)))
    validate_finite(result.x, source + " solution")
    validate_finite(result.fun, source + " objective")
    if "jac" in result:
        validate_finite(result.jac, source + " gradient")
    if not result.success:
        print("Warning: %s failed (status=%s): %s; continuing with the returned solution."
              % (source, result.status, result.message), file=sys.stderr, flush=True)

def em_needs_update(initial, final, threshold, source):
    validate_finite(initial, source + " initial likelihood")
    validate_finite(final, source + " final likelihood")
    validate_finite(threshold, source + " convergence threshold")
    if threshold < 0:
        raise SystemExit("Error: EM convergence threshold must be nonnegative in %s."
                         % source)
    # This also handles a zero likelihood without dividing by zero.
    difference = abs(final - initial)
    limit = threshold * abs(initial)
    validate_finite(difference, source + " likelihood difference")
    validate_finite(limit, source + " convergence limit")
    return difference > limit

def validate_em_limit(value):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value <= 0):
        raise SystemExit("Error: whileNmax must be a positive integer (got %r)." % value)

def validate_bootstrap_settings(const):
    value = const.pmfDensityMin
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or value < 0):
        raise SystemExit("Error: pmfDensityMin must be a finite nonnegative number.")
    if not isinstance(const.bootstrapQ, (bool, np.bool_)):
        raise SystemExit("Error: bootstrapQ must be True or False.")
    if not const.bootstrapQ:
        return
    for name, minimum in (("bootstrapN", 2), ("bootstrapBlockLength", 1),
                           ("bootstrapSeed", 0)):
        value = getattr(const, name)
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer)) or value < minimum):
            raise SystemExit("Error: %s must be an integer >= %s (got %r)."
                             % (name, minimum, value))
    if const.bootstrapReference not in ("minimum", "mean", "point"):
        raise SystemExit("Error: bootstrapReference must be 'minimum', 'mean', or 'point'.")
    if const.bootstrapReference == "point":
        value = const.bootstrapReferenceIndex
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer)) or value < 0):
            raise SystemExit("Error: bootstrapReferenceIndex must be a nonnegative "
                             "integer indexing the PMF evaluation points from zero.")
    if not isinstance(const.bootstrapSaveReplicates, (bool, np.bool_)):
        raise SystemExit("Error: bootstrapSaveReplicates must be True or False.")
    if not isinstance(const.bootstrapOutput, str) or not const.bootstrapOutput.strip():
        raise SystemExit("Error: bootstrapOutput must be a nonempty directory path.")
    if const.calcUmbrellaIntegration or const.normalMBARQ or const.importSDinfo:
        raise SystemExit("Error: bootstrapQ requires distribution-model MBAR and raw "
                         "trajectories; UI, normalMBARQ, and importSDinfo are unsupported.")

def configure_periodicity(const):
    if (isinstance(const.dim, (bool, np.bool_))
            or not isinstance(const.dim, (int, np.integer)) or const.dim <= 0):
        raise SystemExit("Error: dim must be a positive integer (got %r)." % const.dim)
    mask = const.periodicQlist
    if mask is None:
        if not isinstance(const.allperiodicQ, (bool, np.bool_)):
            raise SystemExit("Error: allperiodicQ must be True or False.")
        mask = [const.allperiodicQ] * const.dim
    if (not isinstance(mask, (list, tuple, np.ndarray))
            or (isinstance(mask, np.ndarray) and mask.ndim != 1)
            or len(mask) != const.dim):
        raise SystemExit("Error: periodicQlist must be a one-dimensional boolean "
                         "list with exactly dim=%s entries." % const.dim)
    if any(not isinstance(value, (bool, np.bool_)) for value in mask):
        raise SystemExit("Error: periodicQlist entries must be True or False.")
    mask = [bool(value) for value in mask]
    const.periodicQlist = mask
    const.allperiodicQ = any(mask)
    if not const.allperiodicQ:
        return
    selected = np.array(mask, dtype=bool)
    for name in ("periodicmin", "periodicmax"):
        try:
            bounds = np.asarray(getattr(const, name))
            if not np.isrealobj(bounds):
                raise ValueError("bounds must be real")
            bounds = np.asarray(bounds, dtype=float)
        except (TypeError, ValueError) as exc:
            raise SystemExit("Error: %s must be a numeric array: %s"
                             % (name, exc)) from exc
        if bounds.ndim != 1 or bounds.size < const.dim:
            raise SystemExit("Error: %s must be a one-dimensional array with at "
                             "least dim=%s entries." % (name, const.dim))
        if not np.all(np.isfinite(bounds[:const.dim][selected])):
            raise SystemExit("Error: %s must be finite in periodic dimensions." % name)
        setattr(const, name, bounds)
    with np.errstate(over="ignore"):
        widths = const.periodicmax[:const.dim][selected] - const.periodicmin[:const.dim][selected]
    if not np.all(np.isfinite(widths)) or np.any(widths <= 0.0):
        raise SystemExit("Error: periodicmax - periodicmin must be finite and "
                         "positive in periodic dimensions.")

def sd_fields(const):
    fields = ["ave", "cov"]
    if const.chkSkewnessQ:
        fields.extend(["skewness", "kurtosis"])
        if const.SkewNormalDistQ:
            fields.extend(["xi", "eta", "Psi", "Omega", "SQ"])
    return fields

def sd_path(filename):
    return os.path.normcase(os.path.realpath(os.path.abspath(filename)))

def sd_value(field, values, dim, source):
    if field in ("ave", "xi") or (field == "eta" and dim > 1):
        shape = (dim,)
    elif field in ("skewness", "kurtosis") or (dim == 1 and field != "SQ"):
        shape = ()
    else:
        shape = (dim, dim)
    try:
        point = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise SystemExit("Error: invalid numeric data in %s: %s" % (source, exc)) from exc
    if point.size != int(np.prod(shape)) or not np.all(np.isfinite(point)):
        raise SystemExit("Error: %s requires finite data with shape %s; got %s."
                         % (source, shape, point))
    point = point.reshape(shape)
    if field in ("cov", "Psi", "Omega"):
        if dim == 1:
            validate_variance(point, source)
        else:
            if not np.allclose(point, point.T):
                raise SystemExit("Error: matrix must be symmetric in %s." % source)
            validate_variance(np.linalg.eigvalsh(point), source)
    return point.item() if shape == () else point

class SDinfoClass():
    def __init__(self):
        self.ave = {}
        self.cov = {}
        self.skewness = {}
        self.kurtosis = {}
        self.xi = {}
        self.eta = {}
        self.Psi = {}
        self.Omega = {}
        self.SQ = {}
    def readSDinfo(self, constC, exportpath):
        print("Start readSDinfo")
        self._keys = {}
        for field in sd_fields(constC):
            path = os.path.join(exportpath or ".", field + ".csv")
            table = {}
            keys = {}
            try:
                with open(path, newline="") as stream:
                    for number, row in enumerate(csv.reader(stream), 1):
                        source = "%s:%s" % (path, number)
                        if len(row) < 2 or not row[0].strip():
                            raise SystemExit("Error: missing key or data in %s." % source)
                        key = row[0].strip()
                        normalized = sd_path(key)
                        if normalized in keys:
                            raise SystemExit("Error: duplicate key %s in %s." % (key, source))
                        values = [value.strip() for value in row[1:]]
                        # Older 1D exports used an array string for SQ.
                        if field == "SQ" and constC.dim == 1 and len(values) == 1:
                            if values[0].startswith("[") and values[0].endswith("]"):
                                values[0] = values[0][1:-1].strip()
                        table[key] = sd_value(field, values, constC.dim, source)
                        keys[normalized] = key
            except (OSError, csv.Error) as exc:
                raise SystemExit("Error: cannot read required statistics file %s: %s"
                                 % (path, exc)) from exc
            setattr(self, field, table)
            self._keys[field] = keys
        if constC.allperiodicQ:
            self.ave = {key: periodic_centering(constC, value)
                        for key, value in self.ave.items()}

    def importSDinfo(self, UI, constC):
        fields = sd_fields(constC)
        for field in fields:
            keys = self._keys[field]
            normalized = sd_path(UI.filename)
            if normalized not in keys:
                raise SystemExit("Error: required statistics file %s.csv is missing key %s."
                                 % (field, UI.filename))
            value = getattr(self, field)[keys[normalized]]
            setattr(UI, field, value.copy() if isinstance(value, np.ndarray) else value)
        if constC.dim == 1:
            UI.sigma = UI.cov
            UI.sigma2 = UI.sigma * UI.sigma
            validate_variance(UI.sigma2, UI.filename)
            UI.sigmainv = 1.0 / UI.sigma
            UI.sigmainv2 = 1.0 / UI.sigma2
            UI.sigmainv3 = UI.sigmainv * UI.sigmainv2
            UI.sigmainv4 = UI.sigmainv2 * UI.sigmainv2
            UI.hes = constC.betainv * UI.sigmainv2 - UI.K[0, 0]
            UI.Pbiasave = constC.Pbiasconst * UI.sigmainv
            if "SQ" not in fields:
                UI.SQ = np.array([[UI.sigmainv2]])
        else:
            UI.covinv = np.linalg.inv(UI.cov)
            UI.hes = constC.betainv * UI.covinv - UI.K
            UI.Pbiasave = constC.Pbiasconst / np.sqrt(np.linalg.det(UI.cov))
            if "SQ" not in fields:
                eigN, eigV = np.linalg.eigh(UI.cov)
                UI.SQ = SQaxes(eigN, eigV.T, constC.dim)
        UI.skewQ = (constC.chkSkewnessQ and constC.SkewNormalDistQ
                    and constC.skewnessTH <= np.abs(UI.skewness))
        if constC.chkSkewnessQ and constC.SkewNormalDistQ:
            UI.Psiinv = 1.0 / UI.Psi if constC.dim == 1 else inv(UI.Psi)
            UI.Omegainv = 1.0 / UI.Omega if constC.dim == 1 else inv(UI.Omega)
        return True
        
class constClass():
    """CPU runs set usecupyQ=False; CDF approximation is disabled by default."""

    def __init__(self):
        self.dim        = 0
        self.whileNmax  = 1000000
        #self.distmin    = 1.0e-5
        self.distmin    = 0.002
        #self.Weightmin  = 1.0e-5
        self.allperiodicQ    = False
        self.periodicQlist   = None
        self.periodicmax     = np.array([ 1.0e30     for _ in range(50)])
        self.periodicmin     = np.array([-1.0e30     for _ in range(50)])
        self.usempi          = False
        self.chkSkewnessQ    = True
        self.skewnessTH      = 0.5
        self.SkewNormalDistQ = False
        self.parallelPy      = 2
        self.sND_llhTh       = 1.0e-7
        self.makexlistMSNQ   = False
        self.makexlistMSNkNNQ = True
        self.makexlistQ      = False
        self.usecupyQ        = True
        self.dist_ApproxQ    = False
        self.Ngpus           = 1
        self.NiterSkew       = 10
        self.MBAR_Ninternal  = 2
        self.kNN_number      = 3
        self.exportxlist      = False
        self.exportSDinfo    = True
        self.importSDinfo    = False
        self.exportLikelihoodQ = False
        self.tol    = False
        self.chkMBARconvQ = True
        self.normalMBARQ     = False
        self.reuseMBARgraphQ = False
        self.reuseMBARweightQ = False
        self.indicatorRange = 0.1
        self.calcUmbrellaIntegration = False
        self.pmfDensityMin = 0.0
        self.bootstrapQ = False
        self.bootstrapN = 1000
        self.bootstrapBlockLength = None
        self.bootstrapSeed = 0
        self.bootstrapReference = "minimum"
        self.bootstrapReferenceIndex = None
        self.bootstrapOutput = "./MBAR_bootstrap"
        self.bootstrapSaveReplicates = False
class UIstep():
    """
    This is the Class of UIstep
    to analyze .dat file and obtain gradient and hessian
    with Umbrella Integration.
    """
    def __init__(self,const):
        self.const = const
        self.write_auxiliary = True
        self.const.Pbiasconst      = 1.0 / np.power(2.0 * np.pi, const.dim * 0.5)
    def readdat(self, filename):
        """
        read $filename and analyse data
        """
        #self.path   = os.path.dirname(filename)
        self.filename   = filename
        self.connections = [0]
        chkfileexist(filename)
        ldamp = read_numeric_matrix(filename, self.const.dim, skip_first=True)
        return self.analyze_data(ldamp)

    def analyze_data(self, data):
        self.data = np.array(data, dtype=float, copy=True)
        if self.data.ndim != 2 or self.data.shape[1] != self.const.dim or len(self.data) < 2:
            raise SystemExit("Error: %s requires at least two samples with dim=%s columns."
                             % (self.filename, self.const.dim))
        validate_finite(self.data, "%s trajectory" % self.filename)
        if self.const.bootstrapQ:
            if self.const.bootstrapBlockLength > len(self.data):
                raise SystemExit("Error: bootstrapBlockLength exceeds the sample count "
                                 "in %s." % self.filename)
            self.bootstrap_data = self.data.copy()
        if self.const.allperiodicQ:
            for i in range(len(self.data)):
                self.data[i] = periodicpoint(self.const, self.data[i], self.ref)
        self.N = len(self.data)
        #print(self.data)
        if self.const.dim == 1:
            self.sigma           = np.std(self.data)
            self.sigma2          = self.sigma * self.sigma
            validate_variance(self.sigma2, self.filename)
            self.sigmainv        = 1.0/self.sigma
            self.sigmainv2       = 1.0/self.sigma2
            self.sigmainv3       = self.sigmainv*self.sigmainv2
            self.sigmainv4       = self.sigmainv2*self.sigmainv2
            self.hes             = self.const.betainv * self.sigmainv2 - self.K[0,0]
        else:
            self.cov             = np.cov(self.data.T)
            self.cov_eigN, _cov_eigV = np.linalg.eigh(self.cov)
            validate_variance(self.cov_eigN, self.filename)
            self.covinv          = np.linalg.inv(self.cov)
            #self.hes             = self.const.betainv * self.covinv - self.K
        self.avep             = self.data.mean(0)
        if self.const.allperiodicQ:
            self.ave = periodic_centering(self.const, self.avep)
        #if self.const.dim == 1:
            #self.hesinv          = 1.0 / self.hes
            #self.eigN = [self.hes]
            #self.eigV = np.array([1.0])
        #else:
            #self.hesinv          = np.linalg.inv(self.hes)
            #self.eigN, _eigV     = np.linalg.eigh(self.hes)
            #self.eigV = []
            #for i in range(self.const.dim):
                #self.eigV.append(_eigV[:,i])
            #self.eigV =np.array(self.eigV)
        else:
            self.ave = self.avep
        if self.const.dim == 1:
            self.Pbiasave        = self.const.Pbiasconst * self.sigmainv
            self.cov_eigN = [self.sigma]
            self.cov_eigV = np.array([1.0])
            self.SQ = np.array([[self.sigmainv2]])
        else:
            self.Pbiasave        = self.const.Pbiasconst / np.sqrt(np.linalg.det(self.cov))
            self.cov_eigV = []
            for i in range(self.const.dim):
                self.cov_eigV.append(_cov_eigV[:,i])
            self.cov_eigV = np.array(self.cov_eigV)
            self.SQ = SQaxes(self.cov_eigN,self.cov_eigV,self.const.dim)

        self.skewQ = False
        if self.const.chkSkewnessQ:
            self.calc_skewness()
            if self.skewness  > 100:
                print(self.filename)
                print(self.ref)
                print(self.ave)

            if self.const.skewnessTH <= np.abs(self.skewness):
                if self.const.SkewNormalDistQ:
                    self.skewQ = True
                    self.sND_EMalg()
            else:
                self.xi = self.ave
                if self.const.dim == 1:
                    self.eta = 0.0
                    self.Psi = self.sigma
                    self.Omega = self.sigma
                else:
                    self.Psi = self.cov
                    self.Omega = self.cov
                    self.eta = np.zeros(self.const.dim)

        if not self.const.normalMBARQ:
            del self.data
        gc.collect()
        return True
    def readkappa(self, filename):
        """
        import kappa from file
        """
        chkfileexist(filename)
        self.K = read_numeric_matrix(filename, self.const.dim)
        if self.K.shape != (self.const.dim, self.const.dim):
            raise SystemExit("Error: %s must contain a %s by %s bias matrix."
                             % (filename, self.const.dim, self.const.dim))
    def Pbias(self, s):
        """
        normal distribution on s
        """
        if self.skewQ:
            return self.Pbias_skew(s)
        if self.const.allperiodicQ:
            _s = periodicpoint(self.const, s, self.ave)
        else:
            _s = s
        if self.const.dim == 1:
            dis = _s-self.ave[0]
            dis = float(dis.flatten()[0])
            return self.Pbiasave*np.exp(-0.5*self.sigmainv*self.sigmainv*dis*dis)
        else:
            dis = _s-self.ave
            _Pbias = np.exp(-0.5 * dis.T@self.covinv@dis) * self.Pbiasave
            return _Pbias
    def Pbias_skew(self,s):
        """
        skewed-normal distribution on s
        """
        # Azzalini-based modified skew-normal: Mondal, Arellano-Valle & Genton,
        # Stat. Pap. 65 (2024), 511-555. DOI: 10.1007/s00362-023-01397-1.
        if self.const.allperiodicQ:
            _ave = periodicpoint(self.const, self.ave,s)
        else:
            _ave = self.ave
        _s = s - _ave
        q  = calcq(_s, self.SQ)
        if self.const.dim == 1:
            deltas = q - self.xi
            deltas = deltas[0]
            #deltas = calcq(deltas, self.SQ)
            #damp = deltaxi*self.Omegainv
            #_Pbias = damp * deltaxi
            #_Pbias = np.exp(-0.5 * _Pbias) *self.const.Pbiasconst / np.sqrt(self.Omega)
            _Pbias = np.exp(-0.5 * deltas*self.Omegainv*deltas) *self.const.Pbiasconst * np.sqrt(self.Omegainv)
    
            cdf_in  = self.eta*self.Psiinv*deltas
            cdf_in /= np.sqrt(1.0+self.eta*self.Psiinv*self.eta)
            cdf_in /= np.sqrt(1.0+deltas*self.Omegainv*deltas)
            _Pbias *= 2.0*(CDF_app(cdf_in) if self.const.dist_ApproxQ else norm.cdf(cdf_in))
        else:
            deltas = q - self.xi
            #print("deltas =",deltas)
            #deltas = deltas[0]
            #print("deltas =",deltas)
            #deltas = calcq(deltas, self.SQ)
            #print("deltas =",deltas)
            _Pbias = np.exp(-0.5 * deltas.T@self.Omegainv@deltas) *self.const.Pbiasconst / np.sqrt(np.linalg.det(self.Omega))
            cdf_in  = self.eta.T@self.Psiinv@deltas
            cdf_in /= np.sqrt(1.0+self.eta.T@self.Psiinv@self.eta)
            #print("deltas =",deltas)
            #print("Omegainv =",self.Omegainv)
            cdf_in /= np.sqrt(1.0+deltas.T@self.Omegainv@deltas)
            _Pbias *= 2.0*(CDF_app(cdf_in) if self.const.dist_ApproxQ else norm.cdf(cdf_in))
        return _Pbias
    def Dbias(self, xi):
        """
        Maharanobis distance at xi
        """
        if self.const.allperiodicQ:
            _xi = periodicpoint(self.const, xi, self.ave)
        else:
            _xi = xi
        dis = _xi-self.ave
        if self.const.dim == 1:
            D = np.sqrt(dis*self.sigmainv*dis)
        else:
            D = np.sqrt(dis.T@self.covinv@dis)
        return D
    def Ubias(self, xi):
        """
        restraint force 
        """
        if self.const.allperiodicQ:
            _xi = periodicpoint(self.const, xi, self.ref)
        else:
            _xi = xi
        refdelta = _xi-self.ref
        returnU = 0.0
        for i in range(self.const.dim):
            for j in range(self.const.dim):
                returnU += 0.5*self.K[i,j]*refdelta[i]*refdelta[j]
        if self.const.dim ==1:
            return float(returnU.flatten()[0])
        else:
            return returnU
    def calc_skewness(self):
        """
        calculation of skewness
        """
        print("start calc_skewness", flush=True)
        if len(self.data)>50000:
            X = getattr(self, "random", random).sample([x for x in self.data],50000)
        else:
            X = self.data
        X = np.array(X)
        _ave = X.mean(0)
        #print("_cov",_cov)
        #print("_ave = ",_ave)
        dataUIdamp = []
        for i in range(len(X)):
            _point = X[i]
            if self.const.allperiodicQ:
                _point = periodicpoint(self.const, _point, _ave)
            dataUIdamp.append(_point - _ave)
        Ndata = len(dataUIdamp)
        if self.const.dim == 1:
            sk, kt = self.calcsk_1D(dataUIdamp)
            self.skewness=sk/Ndata
            self.kurtosis= kt/Ndata
            self.skewness = float(self.skewness.flatten()[0])
            self.kurtosis = float(self.kurtosis.flatten()[0])
        else:
            _cov             = np.cov(X.T)
            _cov_eigN, _cov_eigVdamp = np.linalg.eigh(_cov)
            _cov_eigV = []
            for i in range(self.const.dim):
                _cov_eigV.append(_cov_eigVdamp[:,i])
            _cov_eigV = np.array(_cov_eigV)
            sk, kt = self.calcsk_eig(dataUIdamp, _cov_eigN, _cov_eigV)
            self.skewness=sk/Ndata/Ndata
            self.kurtosis= kt/Ndata
        

        print("skewness = % 5.4f"%self.skewness)
        print("kurtosis = % 5.2f"%self.kurtosis)
    def calcsk_1D(self, dataUIdamp):
        """
        calculation of skewness and kurtosis
        in one-dimensional
        """
        skewness = 0.0
        kurtosis = 0.0
        for j in range(len(dataUIdamp)):
            d = dataUIdamp[j]
            skewness += d*d*d
            kurtosis += d*d*d*d
        skewness *= self.sigmainv3
        kurtosis *= self.sigmainv4
        return skewness, kurtosis
    def calcsk_eig(self, dataUIdamp, _cov_eigN, _cov_eigV):
        validate_variance(_cov_eigN, self.filename)
        """
        calculation of skewness and kurtosis
        by using eigenvectors and eigenvalues of variance-covariance matrix
        """
        skewness = 0.0
        kurtosis = 0.0
        for i in range(self.const.dim):
            ddamp3 = 0.0
            ddamp4 = 0.0
            for j in range(len(dataUIdamp)):
                ymat = np.zeros(self.const.dim)
                for k in range(self.const.dim):
                    ymat[k] += _cov_eigV[k][i]*dataUIdamp[j][k]
                for j in range(self.const.dim):
                    ddamp = ymat[j]*ymat[j]*ymat[j]
                    ddamp3 += ddamp
                    ddamp4 += ddamp*ymat[j]
            l = 1.0/_cov_eigN[i]
            skewness += l*l*l*ddamp3*ddamp3
            kurtosis += l*l*ddamp4
        return skewness, kurtosis

    def write_em_samples(self, X):
        writeline = ""
        for x in X:
            xstr = [str(x_i) for x_i in x]
            writeline += ",".join(xstr)
            writeline += "\n"
        #print(self.filename)
        qlistpath = str(self.filename)
        qlistpath = qlistpath.replace("step","qlist")
        if self.const.exportLikelihoodQ and sd_path(qlistpath) == sd_path(self.filename):
            qlistpath += ".qlist"
            print("Warning: EM auxiliary output would overwrite the trajectory; "
                  "writing %s instead." % qlistpath, file=sys.stderr, flush=True)
        if os.path.isdir(qlistpath):
            raise IsADirectoryError("Auxiliary output path is a directory: %s" % qlistpath)
        if os.path.lexists(qlistpath):
            backup_number = 1
            backuppath = "%s.back%s" % (qlistpath, backup_number)
            while os.path.lexists(backuppath):
                backup_number += 1
                backuppath = "%s.back%s" % (qlistpath, backup_number)
            os.rename(qlistpath, backuppath)
            print("Backup: %s -> %s" % (qlistpath, backuppath), flush=True)
        with open(qlistpath,"x") as wf:
            wf.write(writeline)

    def sND_EMalg(self):
        """
        EM optimization of skewed-normal distribution
        """
        configure_backend(self.const)
        X = np.array([calcq(x-self.avep,self.SQ) for x in self.data])
        if self.write_auxiliary:
            self.write_em_samples(X)

        X_cupy = cp.asarray(X) if self.const.usecupyQ else None
        size = self.const.parallelPy
        #self.EMmkgrobal(X,size)
        #p = Pool(size)
        n = len(X)
        self.x_bar = X.mean(0)
        self.S = np.cov(X.T)
        #self.S_q = np.cov(Q.T)
        ini_xi = self.x_bar
        ini_Omega = self.S
        if self.const.dim == 1:
            inv_ini_Omega = 1.0/ini_Omega
        else:
            inv_ini_Omega = inv(ini_Omega)
        #ini_lambda = np.array([skew(X[:, i],bias=False) for i in range(self.const.dim)])
        ini_lambda = np.array([skew(X[:, i]) for i in range(self.const.dim)])
        #print("ini_lambda = ",ini_lambda)
        #ini_lambda = np.array([0.0 for i in range(self.const.dim)])
        resultbefore = None
        before_llh = -np.inf
        last_failure = None
        try:
            self.EMalg_main(ini_xi,ini_Omega,inv_ini_Omega,ini_lambda, X, X_cupy, n, size)
        except EMConvergenceError as exc:
            last_failure = exc
            source = "EM (%s), rank=%s" % (self.filename, self.rank)
            print("Warning: %s: skipping initial-value trial 0 (ini_xi=%s): %s"
                  % (source, ini_xi, exc), file=sys.stderr, flush=True)
        else:
            print("%s; 0: llh = %s"%(self.rank,self.llh),flush=True)
            resultbefore = copy.deepcopy((self.lam, self.eta, self.Omega, self.Omegainv,
                                           self.Psi, self.Psiinv, self.xi, self.llh))
            before_llh = self.llh
#        return 
        #rng = np.random.default_rng()
        #ini_xilist = random.sample([x for x in X],self.const.NiterSkew)
#        ini_xilist = []
#        if self.const.dim != 1:
#            covinv = inv(self.S)
#        d_dim =np.sqrt(chi2.ppf(q = 0.9973, df = self.const.dim))/3.0
#        for dmax in [0.5,1.0,1.5,2.0,2.5,3.0,999.999]:
#            whileN = 0
#            while whileN < len(X):
#                whileN += 1
#                #ini_xidamp = random.sample(X)
#                ini_xidamp = random.choice(X)
#                if self.const.allperiodicQ:
#                    _ix = periodicpoint(self.const, ini_xidamp, self.x_bar)
#                else:
#                    _ix = ini_xidamp
#                dis = _ix - self.x_bar
#                if self.const.dim == 1:
#                    D = np.sqrt(dis*dis/self.S)
#                else:
#                    D = np.sqrt(dis.T@covinv@dis)
#                #print(D)
#                #if D < 3.0:
#                if D < dmax*d_dim:
#                    ini_xilist.append(ini_xidamp)
#                if len(ini_xilist) >= self.const.NiterSkew:
#                    break
#            if len(ini_xilist) >= self.const.NiterSkew:
#                break
#        for ini_xi in ini_xilist:
            #ini_xi = self.x_bar + rng.standard_normal(self.const.dim)
            #ini_xi = random.sample([x for x in X],1)
            #print("ini_xi = ",ini_xi)
        ini_params = []
        while True:
            Xlistdamp = np.array(getattr(self, "random", random).sample([x for x in X], max(1, len(X)//10)))
            ini_xi    = Xlistdamp.mean(0)
            ini_Omega = self.S
            ini_lambda = np.array([skew(X[:, i]) for i in range(self.const.dim)])
            ini_params.append([ini_xi,ini_Omega,ini_lambda])
            if len(ini_params) >= self.const.NiterSkew:
                break
            
        #for ini_xi in ini_xilist:
        iterN = 0
        for ini_xi, ini_Omega, ini_lambda in ini_params:
            iterN += 1
            ini_Omega = self.S
            #inv_ini_Omega = inv(ini_Omega)
            if self.const.dim == 1:
                inv_ini_Omega = 1.0/ini_Omega
            else:
                inv_ini_Omega = inv(ini_Omega)
            #ini_lambda = np.array([skew(X[:, i],bias=False) for i in range(self.const.dim)]) + rng.standard_normal(self.const.dim)
            ini_lambda = np.array([skew(X[:, i]) for i in range(self.const.dim)]) 
            #ini_lambda = np.array([0.0 for i in range(self.const.dim)])
            try:
                self.EMalg_main(ini_xi,ini_Omega,inv_ini_Omega,ini_lambda, X, X_cupy, n, size)
            except EMConvergenceError as exc:
                last_failure = exc
                source = "EM (%s), rank=%s" % (self.filename, self.rank)
                print("Warning: %s: skipping initial-value trial %s (ini_xi=%s): %s"
                      % (source, iterN, ini_xi, exc), file=sys.stderr, flush=True)
                continue
            print("%s; %s: llh = %s"%(self.rank, iterN,self.llh), flush=True)
            if self.llh < before_llh:
                self.lam, self.eta, self.Omega, self.Omegainv, self.Psi, self.Psiinv, self.xi, self.llh = resultbefore
            else:
                print("before_llh -> new_llh = %s -> %s\n self.llh > before_llh; update llh"%(before_llh,self.llh), flush=True)
                #print("self.llh > before_llh; update llh")
                #print("        x_bar:", self.x_bar)
                #print("Estimated  xi:", self.xi)
                #print("Estimated eta:", self.eta)
                #print("Estimated Psi:", self.Psi)
                #print("Estimated Psiinv:", self.Psiinv)
                #print("Estimated Omega:", self.Omega)
                #print("Estimated Omegainv:", self.Omegainv)
                resultbefore = copy.deepcopy((self.lam, self.eta, self.Omega, self.Omegainv,
                                               self.Psi, self.Psiinv, self.xi, self.llh))
                before_llh = self.llh
        if resultbefore is None:
            raise SystemExit("Error: %s: no initial-value trial converged (%s trials); "
                             "last failure: %s" % (source, iterN + 1, last_failure))
        self.lam, self.eta, self.Omega, self.Omegainv, self.Psi, self.Psiinv, self.xi, self.llh = resultbefore
        #if self.const.dim == 1:
        #if False:
            #self.lam = float(self.lam.flatten()[0])
            #self.Omega = float(self.Omega.flatten()[0])
            #self.eta = float(self.eta.flatten()[0])
            #self.Omegainv = float(self.Omegainv.flatten()[0])
            #self.Psi = float(self.Psi.flatten()[0])
            #self.Psiinv = 1.0/self.Psi
    def EMalg_main(self,ini_xi,ini_Omega,inv_ini_Omega,ini_lambda, X, X_cupy, n, size):
        global gX, gsize, gxi, glambda, ginvB, gslist, gWlist
        validate_em_limit(self.const.whileNmax)
        source = "EM (%s)" % self.filename if hasattr(self, "filename") else "EM"
        for name, value in (("samples", X), ("initial xi", ini_xi),
                            ("initial lambda", ini_lambda), ("inverse covariance", inv_ini_Omega),
                            ("sample mean", self.x_bar), ("sample covariance", self.S)):
            validate_finite(value, source + " " + name)
        validate_em_covariance(ini_Omega, self.const.dim, source + " initial covariance")
        fin_lambda = np.zeros(self.const.dim)
        P  = np.zeros((self.const.dim, self.const.dim))
        PX = np.zeros(self.const.dim)
        s  = np.zeros(self.const.dim)
        
        self.B          = ini_Omega
        self.invB       = inv_ini_Omega
        self.ini_xi     = ini_xi
        self.ini_lambda = ini_lambda
        gX      = X
        gxi     = ini_xi
        glambda = ini_lambda
        ginvB   = inv_ini_Omega
        gsize   = size
        #calc_xdeltalist(self.const)
        if self.const.usecupyQ:
            #X_cupy = cp.asarray(X)
            xi_cupy = cp.asarray(gxi)
            #print(type(ginvB))
            #if type(ginvB) == np.float64:
            if False:
                invB_cupy = cp.asarray(np.array([[ginvB]]))
            else:
                invB_cupy = cp.asarray(ginvB)
            lambda_cupy = cp.asarray(glambda)
            calc_slist_cupy(X_cupy,xi_cupy, invB_cupy, lambda_cupy,self.const)

            calcW_cupy(self.const)
            fin_lambda, P, PX,s = EMevalf_cupy(X_cupy, xi_cupy,invB_cupy, lambda_cupy, self.const)
        else:
            calc_slist(self.const)
            fin_lambda, P, PX, s = EMevalf_cpu(self.const, size)
        for name, value in (("lambda", fin_lambda), ("P", P), ("PX", PX), ("s", s)):
            validate_finite(value, source + " E-step " + name)
        
        if self.const.dim == 1:
            A = P -fin_lambda*fin_lambda
            validate_em_covariance(A, self.const.dim, source + " A")
            #A = P -fin_lambda*fin_lambda/n #?
            #A = float(A.flatten()[0])
            
            self.sqrtmA=np.sqrt(A)
            self.sqrtmAinv=1.0/self.sqrtmA
        else:
            A = P - np.outer(fin_lambda, fin_lambda)
            validate_em_covariance(A, self.const.dim, source + " A")
            #A = P - np.outer(fin_lambda, fin_lambda)/n #?
            self.sqrtmA=sqrtm(A)
            self.sqrtmAinv=inv(self.sqrtmA)
        def fun_xi(da):
            a = ini_xi+da
            if len(ini_xi) == 1:
                H = self.S +(self.x_bar - a)*(self.x_bar - a)
                B = np.sqrt(H/A)
                returndata =  0.5 * n * ((self.S + (self.x_bar - a)*(self.x_bar - a))/B + B * P - fin_lambda* B * fin_lambda + a*P*a - 2 * PX*a + 2 * s*a)
                return returndata.item()
            else:
                H = self.S + np.outer(self.x_bar - a, self.x_bar - a)
                B = inv(self.sqrtmA) @ sqrtm(self.sqrtmA @ H @ self.sqrtmA) @ inv(self.sqrtmA)
                #return 0.5 * n * (np.trace(inv(B) @ self.S) + (self.x_bar - a).T@inv(B)@(self.x_bar - a) + np.trace(B @ P) - fin_lambda.T @ B @ fin_lambda + a.T @ P @ a - 2 * PX.T @ a + 2 * s.T @ a)
                return 0.5 * n * (np.trace(inv(B) @ (self.S + np.outer(self.x_bar - a, self.x_bar - a))) + np.trace(B @ P) - fin_lambda.T @ B @ fin_lambda + a.T @ P @ a - 2 * PX.T @ a + 2 * s.T @ a)
        def jac_xi(da):
            # The captured M-step parameters are also updated by the EM loop below.
            a = ini_xi + da
            if len(ini_xi) == 1:
                H = self.S + (self.x_bar - a)*(self.x_bar - a)
                B = np.sqrt(H/A)
                gradient = n*((a - self.x_bar)/B + P*a - PX + s)
            else:
                H = self.S + np.outer(self.x_bar - a, self.x_bar - a)
                B = self.sqrtmAinv @ sqrtm(self.sqrtmA @ H @ self.sqrtmA) @ self.sqrtmAinv
                gradient = n*(np.linalg.solve(B, a - self.x_bar) + P @ a - PX + s)
            return np.asarray(gradient).reshape(self.const.dim)
        #bdlist = [(-0.1,0.1) for _ in range(self.const.dim)]
        
        #result = minimize(fun_xi, np.zeros(self.const.dim), method='L-BFGS-B',bounds = bdlist)
        result = minimize(fun_xi, np.zeros(self.const.dim), method='L-BFGS-B', jac=jac_xi,
                          **({'tol': 1.0e-3} if self.const.dist_ApproxQ else {}))
        validate_optimization(result, (self.const.dim,), source + " xi optimization",
                              failure_type=EMConvergenceError)
        fin_xi = ini_xi + result.x
        validate_finite(fin_xi, source + " updated xi")
        if self.const.dim == 1:
            self.sqrtmA=np.sqrt(A)
            sqrtmAinv=1.0/self.sqrtmA
            fin_Omega = sqrtmAinv * np.sqrt(A * (self.S + (self.x_bar - fin_xi)*(self.x_bar - fin_xi))) * sqrtmAinv
            validate_em_covariance(fin_Omega, self.const.dim, source + " updated Omega")
            inv_fin_Omega = 1.0/fin_Omega
        else:
            self.sqrtmA    = sqrtm(A)
            sqrtmAinv = inv(self.sqrtmA)
            fin_Omega = sqrtmAinv @ sqrtm(self.sqrtmA @ (self.S + np.outer(self.x_bar - fin_xi, self.x_bar - fin_xi)) @ self.sqrtmA) @ sqrtmAinv
            validate_em_covariance(fin_Omega, self.const.dim, source + " updated Omega")
            inv_fin_Omega = inv(fin_Omega)
        validate_finite(inv_fin_Omega, source + " updated inverse Omega")
        gxi         = ini_xi
        glambda     = ini_lambda
        if self.const.usecupyQ:
            xi_cupy     = cp.asarray(gxi)
            invB_cupy   = cp.asarray(ginvB)
            lambda_cupy = cp.asarray(glambda)
            calc_slist_cupy(X_cupy,xi_cupy, invB_cupy, lambda_cupy,self.const)
            calcW_cupy(self.const)
        else:
            calc_slist(self.const)
        #_p = Pool(size)
        _p = None

        ini_llh = fun_llh(self.const,size, self.x_bar, self.B,self.invB,self.S, _p)
        validate_finite(ini_llh, source + " initial likelihood")
        #_p.close()
        self.B    = fin_Omega
        self.invB = inv_fin_Omega
        ginvB     = self.invB
        gxi       = fin_xi
        glambda   = fin_lambda
        #calc_xdeltalist(self.const)
        if self.const.usecupyQ:
            #X_cupy = cp.asarray(X)
            xi_cupy = cp.asarray(gxi)
            #print(type(ginvB))
            #if type(ginvB) == np.float64:
            if False:
                invB_cupy = cp.asarray(np.array([[ginvB]]))
            else:
                invB_cupy = cp.asarray(ginvB)
            lambda_cupy = cp.asarray(glambda)
            calc_slist_cupy(X_cupy,xi_cupy, invB_cupy, lambda_cupy,self.const)
            #slist_cpu = calc_slist(self.const)
            #print(type(gslist))
            #print(type(slist_cpu))
            #sdelta = cp.asnumpy(gslist)-slist_cpu
            #for sd in sdelta:
                #if np.abs(sd) > 0.1:
                    #print("sd = ",sd)
            calcW_cupy(self.const)
        else:
            calc_slist(self.const)
        #_p = Pool(size)
        _p = None
        fin_llh = fun_llh(self.const,size, self.x_bar, self.B,self.invB,self.S, _p)
        #print("fin_llh/ini_llh -1 = % 10.9f"%(fin_llh/ini_llh-1))
        # Stopping criteria for the EM algorithm
        #while abs((fin_llh / ini_llh) - 1) > 1e-7:
        whileN = 0
        while em_needs_update(ini_llh, fin_llh, self.const.sND_llhTh, source):
            whileN += 1
            if whileN > self.const.whileNmax:
                raise EMConvergenceError("Error: %s did not converge within %s EM iterations "
                                         "(initial likelihood=%s, final likelihood=%s)."
                                         % (source, self.const.whileNmax, ini_llh, fin_llh))
            ini_xi = fin_xi
            ini_Omega = fin_Omega
            inv_ini_Omega = inv_fin_Omega
            ini_lambda = fin_lambda
            ini_llh = fin_llh
            fin_lambda = np.zeros(self.const.dim)
            P = np.zeros((self.const.dim, self.const.dim))
            PX = np.zeros(self.const.dim)
            s = np.zeros(self.const.dim)
            if self.const.usecupyQ:
                fin_lambda, P, PX,s = EMevalf_cupy(X_cupy, xi_cupy,invB_cupy, lambda_cupy, self.const)
            else:
                fin_lambda, P, PX, s = EMevalf_cpu(self.const, size)
            for name, value in (("lambda", fin_lambda), ("P", P), ("PX", PX), ("s", s)):
                validate_finite(value, source + " E-step " + name)

            if self.const.dim == 1:
                A = P -fin_lambda*fin_lambda
                validate_em_covariance(A, self.const.dim, source + " A")
                #A = P -fin_lambda*fin_lambda/n #?
                self.sqrtmA=np.sqrt(A)
                self.sqrtmAinv=1.0/self.sqrtmA
            else: 
                A = P - np.outer(fin_lambda, fin_lambda)
                validate_em_covariance(A, self.const.dim, source + " A")
                #A = P - np.outer(fin_lambda, fin_lambda)/n #?
                self.sqrtmA=sqrtm(A)
                self.sqrtmAinv=inv(self.sqrtmA)
            def fun_xi(da):
                a = ini_xi+da
                if len(ini_xi) == 1:
                    H = self.S +(self.x_bar - a)*(self.x_bar - a)
                    B = np.sqrt(H/A)
                    #returndata =  0.5 * n * ((self.S + (self.x_bar - a)*(self.x_bar - a))/B + B * P - fin_lambda* B * fin_lambda + a*P*a - 2 * PX*a + 2 * s*a)
                    returndata = 0.5 * n * ((self.S + (self.x_bar - a)*(self.x_bar - a))/B +B*P -fin_lambda * B * fin_lambda + a*P*a - 2.0*PX*a + 2.0*s*a)
                    return returndata.item()
                else:
                    H = self.S + np.outer(self.x_bar - a, self.x_bar - a)
                    B = inv(self.sqrtmA) @ sqrtm(self.sqrtmA @ H @ self.sqrtmA) @ inv(self.sqrtmA)
                    #return 0.5 * n * (np.trace(inv(B) @ self.S) + (self.x_bar - a).T@inv(B)@(self.x_bar - a) + np.trace(B @ P) - fin_lambda.T @ B @ fin_lambda + a.T @ P @ a - 2 * PX.T @ a + 2 * s.T @ a)
                    return 0.5 * n * (np.trace(inv(B) @ (self.S + np.outer(self.x_bar - a, self.x_bar - a))) + np.trace(B @ P) - fin_lambda.T @ B @ fin_lambda + a.T @ P @ a - 2 * PX.T @ a + 2 * s.T @ a)
            #result = minimize(fun_xi, np.zeros(self.const.dim), method='L-BFGS-B',bounds = bdlist)
            result = minimize(fun_xi, np.zeros(self.const.dim), method='L-BFGS-B', jac=jac_xi,
                              **({'tol': 1.0e-3} if self.const.dist_ApproxQ else {}))
            validate_optimization(result, (self.const.dim,), source + " xi optimization",
                                  failure_type=EMConvergenceError)
            fin_xi = ini_xi + result.x
            validate_finite(fin_xi, source + " updated xi")
            if self.const.dim == 1:
                fin_Omega = self.sqrtmAinv * np.sqrt(A * (self.S + (self.x_bar - fin_xi)*(self.x_bar - fin_xi))) * self.sqrtmAinv
                validate_em_covariance(fin_Omega, self.const.dim, source + " updated Omega")
                inv_fin_Omega = 1.0/fin_Omega
            else:
                fin_Omega = self.sqrtmAinv @ sqrtm(self.sqrtmA @ (self.S + np.outer(self.x_bar - fin_xi, self.x_bar - fin_xi)) @ self.sqrtmA) @ self.sqrtmAinv
                validate_em_covariance(fin_Omega, self.const.dim, source + " updated Omega")
                inv_fin_Omega = inv(fin_Omega)
            validate_finite(inv_fin_Omega, source + " updated inverse Omega")

            self.B    = fin_Omega
            self.invB = inv_fin_Omega
            #_p.close()
            gxi = fin_xi
            glambda = fin_lambda
            #ginvB = inv_ini_Omega
            ginvB = inv_fin_Omega
            #calc_xdeltalist(self.const)
            if self.const.usecupyQ:
                #X_cupy = cp.asarray(X)
                xi_cupy = cp.asarray(gxi)
                #print(type(ginvB))
                #if type(ginvB) == np.float64:
                if False:
                    invB_cupy = cp.asarray(np.array([[ginvB]]))
                else:
                    invB_cupy = cp.asarray(ginvB)
                lambda_cupy = cp.asarray(glambda)
                calc_slist_cupy(X_cupy,xi_cupy, invB_cupy, lambda_cupy,self.const)
                calcW_cupy(self.const)
            else:
                calc_slist(self.const)
            #_p = Pool(size)
            _p = None
            fin_llh = fun_llh(self.const,size, self.x_bar, self.B,self.invB, self.S, _p)
            #print("fin_llh/ini_llh -1 = % 10.9f"%(fin_llh/ini_llh-1))
        #_p.close()
        
        if self.const.dim == 1:
            self.lam = float(fin_lambda.flatten()[0])
            self.Omega = float(fin_Omega.flatten()[0])
            validate_variance(1.0 + self.lam*self.Omega*self.lam, source + " eta denominator")
            self.eta = 1.0 / np.sqrt(1.0 + self.lam*self.Omega*self.lam)*self.Omega*self.lam
            self.Omegainv = float(inv_fin_Omega.flatten()[0])
            self.Psi = self.Omega - self.eta*self.eta
            validate_em_covariance(self.Psi, self.const.dim, source + " Psi")
            self.Psiinv = 1.0/self.Psi
            self.xi = fin_xi
            self.llh = fin_llh
            epsie = 1.0+self.eta*self.Psiinv*self.eta
            validate_variance(epsie, source + " skew normalization")
        else:
            self.lam = fin_lambda
            self.Omega = fin_Omega
            self.Omegainv = inv_fin_Omega
            #if self.const.dim == 1:
                #self.eta = 1.0 / np.sqrt(1.0 + fin_lambda*fin_Omega*fin_lambda) * fin_Omega*fin_lambda
                #self.Psi = fin_Omega - self.eta*self.eta
                #self.Psiinv = 1.0/self.Psi
            #else:
            if True:
                validate_variance(1.0 + fin_lambda.T @ fin_Omega @ fin_lambda,
                                  source + " eta denominator")
                self.eta = 1.0 / np.sqrt(1.0 + fin_lambda.T @ fin_Omega @ fin_lambda) * fin_Omega @ fin_lambda
                self.Psi = fin_Omega - np.outer(self.eta, self.eta)
                validate_em_covariance(self.Psi, self.const.dim, source + " Psi")
                self.Psiinv = inv(self.Psi)
            self.xi = fin_xi
            self.llh = fin_llh
        for name in ("lam", "Omega", "Omegainv", "eta", "Psi", "Psiinv", "xi", "llh"):
            validate_finite(getattr(self, name), source + " final " + name)
        #epsie = 1.0+self.eta*self.Psiinv*se・とeta
        #if epsie < 0.0:
            #print("1.0+eta*psiinv*eta:", epsie)
            #print("sqrt(1.0+eta*psiinv*eta):", np.sqrt(epsie))
        if False:

            print("        x_bar:", self.x_bar)
            print("Estimated  xi:", fin_xi)
            print("Estimated eta:", self.eta)
            print("Estimated Psi:", self.Psi)
            print("Estimated Psiinv:", self.Psiinv)
            print("Estimated Omega:", self.Omega)
            print("Estimated Omegainv:", self.Omegainv)
    ### end EMalg ###
    def gradUmbInt(self, xi):
        if self.const.allperiodicQ:
            xidamp = periodicpoint(self.const, xi, self.ref)
            refdelta = xidamp - self.ref
            xidamp = periodicpoint(self.const, xi, self.ave)
            avedelta = xidamp - self.ave
        else:
            xidamp = xi
            refdelta = xidamp - self.ref
            avedelta = xidamp - self.ave
        dim = len(xi)
        grad = np.zeros(dim)
        if self.const.dim == 1:
            grad[0] = (self.const.betainv * self.sigmainv * self.sigmainv * avedelta[0]
                       - self.K[0,0] * refdelta[0])
        else:
            for x in range(dim):
                for y in range(dim):
                    grad[x] += self.const.betainv * self.covinv[x,y] * avedelta[y]
                    grad[x] -= self.K[x,y]  * refdelta[y]
        return grad
### end class UIstep ###
# programs of skewed normal dist.
def fun_llh(const, size,x_bar, B,invB,S,_p):
    """
    fun_llh(log-likelihood)
    """
    global gX, gsize, gxi, glambda, ginvB, gslist,gslsit_cupy, gWlist, gXBX
    n = len(gX)
    if const.usecupyQ:
        h = fun_llh_cupy(const)
    else:
        h = np.sum(log_ndtr(gslist))
    #elif size == 1:
        #h = fun_llh_calch(0)
    #else:
        #with Pool(size) as _p:
            #h = sum(_p.map(fun_llh_calch,[rank for rank in range(size)]))
    #if const.allperiodicQ:
        #xdamp = periodicpoint(const, x_bar, gxi)
        #xdelta_bar = xdamp - gxi 
    #else:
        #xdelta_bar = x_bar - gxi
    if len(x_bar) == 1:
        #returndata = -n * 0.5 * (np.log(1.0/B) + S*ginvB) + xdelta_bar*ginvB*xdelta_bar + h
        returndata =   n*np.log(2)-n*0.5*np.log(2.0*np.pi)
        #returndata += -n*0.5*(np.log(B) + S*ginvB+xdelta_bar*ginvB*xdelta_bar) + h
        sumxbx = float(np.sum(gXBX))
        #print("sumxbx = ",sumxbx)
        #print("n*xbar@invb@xbar = ",n*xdelta_bar*ginvB*xdelta_bar)
        returndata += -n*0.5*(np.log(B)) -0.5*np.array([sumxbx]) + h
        #returndata += -n*0.5*(np.log(B) + xdelta_bar*invB*xdelta_bar) + h
        return float(returndata.flatten()[0])
    else:
        returndata  =  n*np.log(2)-const.dim*n*0.5*np.log(2.0*np.pi)
        #returndata += -n * 0.5 * (np.log(np.linalg.det(B)) + np.trace(S @ ginvB) + xdelta_bar.T @ ginvB @ xdelta_bar) + h
        #returndata += -n * 0.5 * (np.log(np.linalg.det(B)) + xdelta_bar.T @ invB @ xdelta_bar) + h
        #returndata += -n * 0.5 * (np.log(np.linalg.det(B)) + np.trace(S@invB)+xdelta_bar.T @ invB @ xdelta_bar) + h
        sumxbx = float(np.sum(gXBX))
        #returndata += -n * 0.5 * (np.log(np.linalg.det(B))+np.trace(S@invB)) - 0.5*sumxbx + h
        returndata += -n * 0.5 *np.log(np.linalg.det(B)) - 0.5*sumxbx + h
        return returndata

#def fun_llh_calch(rank):
#    global gX, gsize, gxi, glambda, ginvB, gslist, gWlist
#    returninfo = 0.0
#    for i, xdelta in enumerate(gxdeltalist):
#        if i % gsize != rank:
#            continue
#        returninfo += np.log(norm.cdf(s_f(glambda,xdelta, ginvB)))
#    return returninfo
def fun_llh_cupy(const):
    global gX, gsize, gxi, glambda, ginvB, gslist, gWlist
    if const.dist_ApproxQ:
        probabilities = cpndtr_app(gslist)
        values = cp.asnumpy(probabilities)
        validate_finite(values, "GPU EM approximate CDF")
        if np.any(values <= 0.0) or np.any(values > 1.0):
            raise SystemExit("Error: GPU EM approximate CDF must be in (0, 1] for "
                             "log-likelihood evaluation. Try dist_ApproxQ=False.")
        returninfo = cp.asnumpy(cp.sum(cp.log(probabilities)))
    elif cp_log_ndtr is not None:
        returninfo = cp.asnumpy(cp.sum(cp_log_ndtr(gslist)))
    else:
        returninfo = np.sum(log_ndtr(cp.asnumpy(gslist)))
    validate_finite(returninfo, "GPU EM log-CDF sum")
    return returninfo
def EMevalf_cpu(const, size):
    state = (gX, size, gxi, glambda, ginvB, gslist, gxdeltalist)
    if size == 1:
        results = [EMevalf(0, const, state)]
    else:
        with Pool(size) as pool:
            results = pool.starmap(EMevalf, [(rank, const, state) for rank in range(size)])
    n = len(gX)
    fin_lambda, P, PX, s = [sum(result[i] for result in results)/n for i in range(4)]
    return fin_lambda, P, PX, s

def EMevalf(rank, const, state=None):
    global gX, gsize, gxi, glambda, ginvB, gslist, gWlist, gxdeltalist
    if state is not None:
        gX, gsize, gxi, glambda, ginvB, gslist, gxdeltalist = state
    dim = len(gxi)
    fin_lambda = np.zeros(dim)
    P = np.zeros((dim, dim))
    PX = np.zeros(dim)
    s = np.zeros(dim)
    #print("rank, gsize = %s, %s"%(rank,gsize),flush=True)
    #xdeltalist = calc_xdeltalist(self.const)
    for i, point_ in enumerate(gX):
        if i % gsize != rank:
            continue
        xdelta = gxdeltalist[i]
        #Wsf = W(s_f(glambda,xdelta, ginvB))
        Wsf = W(gslist[i], const)
        fin_lambda += fun_q(glambda, Wsf,xdelta, ginvB)
        P          += fun_P(glambda, Wsf,xdelta, ginvB)
        PX         += point_.T @ fun_P(glambda,Wsf,xdelta, ginvB)
        s          += fun_s(glambda, Wsf,xdelta, ginvB)
    return [fin_lambda, P, PX, s]
def W(x, const):
    """
    W_phi
    """
    return norm.pdf(x) / (CDF_app(x) if const.dist_ApproxQ else norm.cdf(x))
def s_f(l,xdelta, invB):
    """
    inside Phi(skewing function)
    """
    if len(xdelta) == 1:
        returndata = (l* xdelta) / np.sqrt(1.0 + xdelta* invB * xdelta)
        return float(returndata.flatten()[0])
    else:
        return (l.T @ xdelta) / np.sqrt(1 + xdelta.T @ invB @ xdelta)
def q_f(xdelta, invB):
    """
    inside fun_q
    """
    if len(xdelta) == 1:
        return (1.0 / np.sqrt(1.0 + xdelta*invB*xdelta)) * invB * xdelta
    else:
        return (1.0 / np.sqrt(1.0 + xdelta.T @ invB @ xdelta)) * invB @ xdelta
def fun_q(l, Wsf, xdelta, invB):
    """
    fun_q = E(Y|X=x)
    """
    if len(xdelta) == 1:
        returndata = l + Wsf * q_f(xdelta, invB)
        #print(float(returndata[0]))
        return float(returndata.flatten()[0])
    else:
        return l + Wsf * q_f(xdelta, invB)
def fun_P(l, Wsf,xdelta,invB):
    """
    fun_P = E(YY^\top|X=x)
    """
    q = q_f(xdelta,invB) 
    if len(xdelta) == 1:

        return (l*l + invB + Wsf *
            ((q*l) + (l* q) - s_f(l,xdelta, invB) * (q*q)))
    else:
        return (np.outer(l, l) + invB + Wsf *
            (np.outer(q, l) + np.outer(l, q) - s_f(l,xdelta, invB) * np.outer(q, q)))
def fun_t(l, Wsf,xdelta, invB):
    """
    fun_t = E(W|X=x)
    """

    if len(xdelta) == 1:
        return xdelta*l + np.sqrt(1.0 + xdelta*invB*xdelta) * Wsf 
    else:
        return xdelta.T @ l + np.sqrt(1 + xdelta.T @ invB @ xdelta) * Wsf 
def fun_r(l,Wsf, xdelta, invB):
    """
    fun_r = E(W^2|X=x)
    """
    if len(xdelta) == 1:
        return (xdelta*l)**2 + (1 + xdelta*invB*xdelta) + xdelta*l * np.sqrt(1 + xdelta*invB*xdelta) * Wsf 
    else:
        return (xdelta.T @ l)**2 + (1 + xdelta.T @ invB @ xdelta) + xdelta.T @ l * np.sqrt(1 + xdelta.T @ invB @ xdelta) * Wsf 
def fun_s(l, Wsf,xdelta, invB):
    """
    fun_s = E(WY|X=x)
    """
    if len(xdelta) == 1:
        returndata =  fun_t(l,Wsf,xdelta, invB) * l + (fun_r(l,Wsf,xdelta, invB) - xdelta*l * fun_t(l,Wsf,xdelta, invB)) * q_f(xdelta, invB)/ np.sqrt(1.0 + xdelta*invB*xdelta)
        #print(float(returndata[0]))
        #exit()
        return float(returndata.flatten()[0])
    else:
        return fun_t(l,Wsf,xdelta, invB) * l + (fun_r(l,Wsf,xdelta, invB) - xdelta.T @ l * fun_t(l,Wsf,xdelta, invB)) * q_f(xdelta, invB)/ np.sqrt(1.0 + xdelta.T @ invB @ xdelta)
def calcW_cupy(const):
    global gX, gsize, gxi, glambda, ginvB, gslist, gWlist, gXBX, gXdelta, gXdelta_B
    pdflist = cp.exp(-0.5*cp.square(gslist))
    try:
        Wlist_cupy = pdflist/(cpndtr_app(gslist) if const.dist_ApproxQ else cpndtr(gslist))/np.sqrt(2.0*np.pi)
    except TypeError as exc:
        raise SystemExit("Error: GPU EM weight calculation failed: %s "
                         "(lambda=%s, inverse covariance=%s)."
                         % (exc, glambda, ginvB)) from exc
    #gWlist = cp.asnumpy(Wlist_cupy)
    gWlist = Wlist_cupy
def EMevalf_cupy(X_cupy, xi_cupy,invB_cupy, lambda_cupy, const):
    global  gX, gsize, gxi, glambda, ginvB, gslist,gslsit_cupy, gWlist, gXdelta
    dim = len(gxi)
    #qf = gXdelta_B/cp.sqrt(1.0+gXBX)
    #print(1.0/cp.sqrt(1.0+gXBX))
    #print("gXdelta_B.shape = ",gXdelta_B.shape)
    qf = (1.0/cp.sqrt(1.0+gXBX))
    qf = cp.array([qf for _ in range(const.dim)]).T
    #print("qf = ",qf)
    #print("qf.shape = ",qf.shape)
    qf = gXdelta_B*qf
    #qf = cp.matmul(1.0/cp.sqrt(1.0+gXBX),gXdelta_B)
    #print(qf)
    if dim == 1:
        qf = qf.flatten()
    fin_lambda_cupy = fun_q_cupy(lambda_cupy, qf)
    P_cupy,PX_cupy  = fun_P_cupy(X_cupy, invB_cupy, lambda_cupy,qf)
    s_cupy  = fun_s_cupy(X_cupy, invB_cupy, lambda_cupy,qf)
    #if np.abs(fin_lambda-cp.asnumpy(fin_lambda_cupy)) > 0.1:
        #print("fin_lambda = ", fin_lambda)
        #print("fin_lambda_cupy = ",fin_lambda_cupy)
        #print("P = ", P)
        #print("P_cupy = ",P_cupy)
        #print("PX = ", PX)
        #print("PX_cupy = ",PX_cupy)
        #print("s = ", s)
        #print("s_cupy = ",s_cupy)

    #exit()
    n = len(gX)
    fin_lambda = glambda + cp.asnumpy(fin_lambda_cupy)/n
    #fin_lambda = cp.asnumpy(fin_lambda_cupy)/n
    #print("lambda_cupy, glambda, fin_lambda = %s, %s, %s"%(lambda_cupy,glambda, fin_lambda))
    P = cp.asnumpy(P_cupy)/n
    PX = cp.asnumpy(PX_cupy)/n
    s = cp.asnumpy(s_cupy)/n
    if dim == 1:
        Atest = P-fin_lambda*fin_lambda
    else:
        Atest = P-np.outer(fin_lambda,fin_lambda)
    #print("Atest.shape =" ,Atest.shape)
    #Atest_sqrt_cupy = sqrtm(Atest)
    #print("Atest_sqrt_cupy = ",Atest_sqrt_cupy)
    #if (Atest < 0.0).any():
    #if True:
    if False:
        print("Atest =" ,Atest)
        Atest_sqrt_cupy = sqrtm(Atest)
        print("Atest_sqrt_cupy = ",Atest_sqrt_cupy)
        Atest_cupy = cp.asnumpy(Atest)
        fin_lambda = np.zeros(dim)
        P = np.zeros((dim, dim))
        PX = np.zeros(dim)
        s = np.zeros(dim)
        #Wlist = cp.asnumpy(gWlist)
        xdeltalist_numpy = calc_xdeltalist(const)
        xdeltalist_cupy  = cp.asnumpy(gXdelta)
        #print(xdeltalist)
        #print(xdeltalist_cupy)
        #exit()
        for i, point_ in enumerate(gX):
            #if i % gsize != rank:
                #continue
            xdelta = xdeltalist_numpy[i]
            xdeltac = xdeltalist_cupy[i]
            #print(xdelta-xdeltac)
            #print("xdelta  = ",xdelta)
            #print("xdeltac = ",xdeltac)
            #Wsf = Wlist[i]
            Wsf = W(s_f(glambda,xdelta, ginvB), const)
            fin_lambda += fun_q(glambda, Wsf,xdelta, ginvB)
            P          += fun_P(glambda, Wsf,xdelta, ginvB)
            PX         += point_.T @ fun_P(glambda,Wsf,xdelta, ginvB)
            s          += fun_s(glambda, Wsf,xdelta, ginvB)
        print("fin_lambda = ", fin_lambda/n)
        print("fin_lambda_cupy = ",glambda+cp.asnumpy(fin_lambda_cupy)/n)
        print("P       = ", P)
        print("P_cupy  = ", P_cupy)
        print("PX      = ", PX)
        print("PX_cupy = ", PX_cupy)
        print("s       = ", s)
        print("s_cupy  = ", s_cupy)
        fin_lambda /=n
        P  /=n
        PX /=n
        s  /=n
        Atest = P-np.outer(fin_lambda,fin_lambda)
        Atest_sqrt = sqrtm(Atest)
        print("Atest_numpy = ",Atest,flush=True)
        print("Atest_sqrt = ",Atest_sqrt,flush=True)
        print("Atest_error = ",Atest-Atest_cupy,flush=True)
        #exit()
    return [fin_lambda, P, PX, s]

def calc_xdeltalist(const):
    global gX, gsize, gxi, glambda, ginvB, gslist, gWlist
    xdeltalist = []
    for point_ in gX:
        # EM coordinates have already been unwrapped and transformed by SQ.
        xdelta = point_ - gxi
        xdeltalist.append(xdelta)
    return xdeltalist
def calc_slist(const, xdeltalist=None):
    global gX, gsize, gxi, glambda, ginvB, gslist, gWlist, gxdeltalist, gXBX
    if xdeltalist is None:
        xdeltalist = calc_xdeltalist(const)
    gxdeltalist = np.asarray(xdeltalist)
    if const.dim == 1:
        gXBX = (gxdeltalist*gxdeltalist*ginvB).flatten()
    else:
        gXBX = np.sum((gxdeltalist @ ginvB)*gxdeltalist, axis=1)
    slist = np.zeros(len(gX))
    for i, xdelta in enumerate(xdeltalist):
        slist[i] = s_f(glambda,xdelta, ginvB)
    gslist = slist
    return slist
    #if const.usecupyQ:
        #gslist=  cp.asarray(slist)
    #else:
        #gslist = slist
def calc_slist_cupy(X_cupy, xi_cupy,invB_cupy, lambda_cupy, const):
    global gX, gsize, gxi, glambda, ginvB, gslist, gWlist, gXBX, gXdelta, gXdelta_B

    # ステップ 1: $ Xdelta $ の計算
    Xdelta = X_cupy - xi_cupy  # vは自動的にブロードキャストされます
#    #if const.allperiodicQ:
#    if False:
#        Xdelta = periodicdist_cupy(X_cupy, xi_cupy, const.periodicmax, const.periodicmin)
#        #periodicmax_cupy = cp.array(const.periodicmax)
#        #periodicmin_cupy = cp.array(const.periodicmin)
#        #Xdelta = cp.empty((len(X_cupy),len(xi_cupy)))
#        #for i in range(len(X_cupy)):
#            #Xdelta[i] = periodicpoint_cupy(X_cupy[i],xi_cupy,periodicmax_cupy, periodicmin_cupy)
#    else:
#        Xdelta = X_cupy - xi_cupy  # vは自動的にブロードキャストされます
#        #Xdelta *= -1


    # ステップ 2: $ XBX $ の計算
    # XBX_k = sum_ij Xdelta_ki * B_ij * Xdelta_jk
    # ここで、Xdelta.T  @ B @ Xdelta を計算し、対角を取る

    if len(gxi) == 1:
        Xdelta_B = Xdelta*invB_cupy  # (N, d) @ (d, d) -> (N, d)
        XBX = (Xdelta * Xdelta_B)  # d次元のベクトル
    else:
        Xdelta_B = cp.matmul(Xdelta, invB_cupy)  # (N, d) @ (d, d) -> (N, d)
        #print(Xdelta.shape)
        #print(Xdelta_B.shape)
        XBX = Xdelta*Xdelta_B  # d次元のベクトル
        #print(XBX.shape)
        XBX = cp.sum(Xdelta * Xdelta_B, axis=1)  # d次元のベクトル
        #print(XBX)


    # ステップ 3: $ s $ の計算
    # s_k = dot(l.T, Xdelta[:,k]) / sqrt(1.0 + XBX_k)
    if len(gxi) == 1:
        l_dot_Xdelta = Xdelta*lambda_cupy  # (N, 1) @ (1,) -> (N,) 各サンプルに対して
    else:
        l_dot_Xdelta = cp.dot(Xdelta, lambda_cupy)  # (N, d) @ (d,) -> (N,) 各サンプルに対して
    denom = cp.sqrt(1.0 + XBX)
    #print(denom)
    gslist = l_dot_Xdelta / denom
    gXBX = XBX
    gXdelta = Xdelta
    gXdelta_B = Xdelta_B

    if len(gxi) == 1:
        gslist = gslist.flatten()

def fun_q_cupy(lambda_cupy,qf):
    global  gX, gsize, gxi, glambda, ginvB, gslist,gslsit_cupy, gWlist, gXBX, gXdelta, gXdelta_B
    if len(gxi) ==1:
        fin_lambda = cp.sum(gWlist*qf)
        #print(fin_lambda)
    else:
        gWdamp = cp.array([gWlist for _ in range(len(gxi))]).T
        gWdamp = gWdamp*qf
        fin_lambda = cp.sum(gWdamp,axis=0)
    return fin_lambda
def fun_P_cupy(X_cupy, invB_cupy, lambda_cupy,qf):
    global  gX, gsize, gxi, glambda, ginvB, gslist,gslsit_cupy, gWlist, gXBX, gXdelta, gXdelta_B
    if len(gxi) == 1:
        P  = gWlist * ((qf*lambda_cupy + lambda_cupy*qf).flatten() - gslist * qf*qf)
        P += (lambda_cupy*lambda_cupy + invB_cupy)[0]
        PX = P*X_cupy.flatten()
        PX = cp.sum(PX)
        P = cp.sum(P)
    else:
#        #qfl  = cp.array([cp.outer(qf[i],lambda_cupy) for i in range(len(qf))])
#        #lqf  = cp.array([cp.outer(lambda_cupy,qf[i]) for i in range(len(qf))])
#        #qfqf = cp.array([cp.outer(qf[i],qf[i])*gslist[i] for i in range(len(qf))])
#        #P  = qfl+lqf - qfqf
#
#        # qfl: 各要素に対して outer(qf[i], lambda_cupy) を計算
#        # (10001, 2) -> (10001, 2, 1) と (2,) -> (1, 2) をブロードキャスト
#        qfl = qf[:, :, cp.newaxis] * lambda_cupy[cp.newaxis, :]
#        # lqf: 各要素に対して outer(lambda_cupy, qf[i]) を計算
#        # (2,) -> (2, 1) と (10001, 2) -> (10001, 1, 2) にブロードキャスト
#        lqf = lambda_cupy[:, cp.newaxis] * qf[:, cp.newaxis, :]
#        # qfqf: 各要素に対して outer(qf[i], qf[i]) * gslist[i] を計算
#        qf_outer = qf[:, :, cp.newaxis] * qf[:, cp.newaxis, :]
#        qfqf = qf_outer * gslist[:, cp.newaxis, cp.newaxis]
#        # P: 各要素について qfl + lqf - qfqf を計算
#        P = qfl + lqf - qfqf
#
#        # ll の計算
#        ll = cp.outer(lambda_cupy, lambda_cupy) + invB_cupy
#
#        # P = [gWlist[i] * P[i] + ll for i in range(len(P))]
#        # 各行列に gWlist をブロードキャストで掛け、llをブロードキャストで足す
#        P = P * gWlist[:, cp.newaxis, cp.newaxis] + ll
#
#        # PX = [cp.dot(X_cupy[i].T, P[i]) for i in range(len(X_cupy))]
#        # XとPの要素毎のドット積を計算し、結果を合計する
#        PX = cp.einsum('ij,ijk->ik', X_cupy, P)
#
#        # PX の合計
#        PX = cp.sum(PX, axis=0)
#
#        # P の合計
#        P = cp.sum(P, axis=0)
#
#        #ll =  cp.outer(lambda_cupy, lambda_cupy) + invB_cupy 
#        #P = cp.array([gWlist[i]*P[i]+ll for i in range(len(P))])
#        #PX = cp.array([cp.dot(X_cupy[i].T,P[i]) for i in range(len(X_cupy))])
#        #PX = cp.sum(PX,axis=0)
#        #P = cp.sum(P,axis=0)
        # qfl、lqf、qfqfの計算: ベクトル化処理
        qf_reshaped = qf[:, :, cp.newaxis]
        lambda_reshaped = lambda_cupy[cp.newaxis, :]
        # qfl, lqf
        qfl = qf_reshaped * lambda_reshaped
        lqf = lambda_cupy[:, cp.newaxis] * qf[:, cp.newaxis, :]
        # qfqfの計算
        qf_outer = qf_reshaped * qf[:, cp.newaxis, :]
        qfqf = qf_outer * gslist[:, cp.newaxis, cp.newaxis]
        # Pの計算
        P = qfl + lqf - qfqf
        # ll の計算
        ll = cp.outer(lambda_cupy, lambda_cupy) + invB_cupy
        # Pの更新：gWlist * P + ll （ブロードキャストの使用）
        P = P * gWlist[:, cp.newaxis, cp.newaxis] + ll
        # PXの計算：einsumを用いた効率的な積算
        PX = cp.einsum('ij,ijk->ik', X_cupy, P)
        # 各行列の合計
        PX = cp.sum(PX, axis=0)
        P = cp.sum(P, axis=0)

    return P, PX
def fun_s_cupy(X_cupy, invB_cupy, lambda_cupy,qf):
    global  gX, gsize, gxi, glambda, ginvB, gslist,gslsit_cupy, gWlist, gXBX, gXdelta, gXdelta_B
    t = fun_t_cupy(X_cupy, invB_cupy, lambda_cupy)
    r = fun_r_cupy(X_cupy, invB_cupy, lambda_cupy)
    if len(gxi) == 1:
        #print(qf)
        returndata =  t * lambda_cupy.flatten() + (r - gXdelta.flatten()*lambda_cupy.flatten() * t) * qf.flatten()/ cp.sqrt(1.0 + gXBX.flatten())
        #print(float(returndata[0]))
        #print(returndata)
        #exit()
        return cp.sum(returndata)
    else:
        #print("t = ",t)
        #print("r = ",r)
        #print("t.shape = ",t.shape)
        #print("r.shape = ",r.shape)
        #print("gXBX.shape = ",gXBX.shape)
        #exit()
        #print("qf = ",qf)
        #return t * lambda_cupy + (r - cp.dot(gXdelta,lambda_cupy) * t) * qf/ cp.sqrt(1.0 + gXBX)
        #s1= cp.array([t[i]*lambda_cupy for i in range(len(t))])
        #XBXinv = (1.0/cp.sqrt(1.0+gXBX))
        #XBXinv = cp.array([XBXinv for _ in range(len(gxi))]).T
        #s2= cp.array([(r[i]-cp.dot(gXdelta[i].T,lambda_cupy)*t[i])*qf[i] for i in range(len(t))])
        #s2= cp.array([s1[i]+s2[i]*XBXinv[i] for i in range(len(t))])

        # s1 の計算
        s1 = t[:, cp.newaxis] * lambda_cupy[cp.newaxis, :]
        # XBXinv の計算
        XBXinv = 1.0 / cp.sqrt(1.0 + gXBX)
        # s2 の計算
        gXdelta_lambda = cp.dot(gXdelta, lambda_cupy)
        s2 = (r - gXdelta_lambda * t)[:, cp.newaxis] * qf
        # s3 の計算 (s1 に XBXinv をブロードキャストして s2 を加算)
        s2 = s1 + s2 * XBXinv[:, cp.newaxis]
        return cp.sum(s2,axis=0)
        #exit()
def fun_t_cupy(X_cupy, invB_cupy, lambda_cupy):
    """
    fun_t = E(W|X=x)
    """
    global  gX, gsize, gxi, glambda, ginvB, gslist,gslsit_cupy, gWlist, gXBX, gXdelta, gXdelta_B

    if len(gxi) == 1:
        #print(gXBX)
        return gXdelta.flatten()*lambda_cupy + cp.sqrt(1.0 + gXBX.flatten()) * gWlist.flatten()
    else:
        return cp.dot(gXdelta, lambda_cupy) + cp.sqrt(1.0 + gXBX) * gWlist 
def fun_r_cupy(X_cupy, invB_cupy, lambda_cupy):
    """
    fun_r = E(W^2|X=x)
    """
    global  gX, gsize, gxi, glambda, ginvB, gslist,gslsit_cupy, gWlist, gXBX
    if len(gxi) == 1:
        return (gXdelta.flatten()*lambda_cupy)**2 + (1.0 + gXBX.flatten()) + gXdelta.flatten()*lambda_cupy * cp.sqrt(1.0 + gXBX.flatten()) * gWlist 
    else:
        return cp.dot(gXdelta, lambda_cupy)**2 + (1.0 + gXBX) + np.dot(gXdelta,lambda_cupy) * cp.sqrt(1 + gXBX) * gWlist 


def get_option():
    argparser = ArgumentParser()
    argparser.add_argument('-m', '--meta',
                            default="./meta.dat",
                           help='name of meta file')
    argparser.add_argument('-p', '--points',
                            default="./point.dat",
                           help='name of point file')
    argparser.add_argument('-x', '--xlist',
                            default=False,
                           help='name of xlist file (if not defined, the original method was utilized.')
    argparser.add_argument('-i', '--input',
                            default="./input.dat",
                           help='name of option file')
    argparser.add_argument('-o', '--output',
                            default="./MBAR_PMF.csv",
                           help='name of output file')
    argparser.add_argument('-ox', '--outputxlist',
                            default="./xlist.csv",
                           help='name of output file of xlist')
    return argparser.parse_args()
def select_xlist(const, UIlist, samplepoints, xlistpath):
    if (const.reuseMBARgraphQ
            and (const.normalMBARQ or xlistpath is not False
                 or not (const.makexlistMSNQ or const.makexlistMSNkNNQ))):
        raise SystemExit("Error: reuseMBARgraphQ requires MSN or MSN+kNN integration points.")
    if const.normalMBARQ:
        return [x for UI in UIlist for x in UI.data]
    if xlistpath is not False:
        return list(read_numeric_matrix(xlistpath, const.dim))
    if const.makexlistMSNQ:
        return makexlistMSN(const, UIlist)
    if const.makexlistMSNkNNQ:
        return makexlistMSNkNN(const, UIlist)
    if const.makexlistQ:
        return makexlist(const, UIlist)
    return samplepoints

def write_mbar_output(UIlist, samplepoints, pmflist, outputname):
    with open("./MBARweight.csv", "w", newline="") as wf:
        csv.writer(wf).writerows((UI.filename, UI.fmbar) for UI in UIlist)
    print("./MBARweight.csv is writen")
    with open(outputname, "w", newline="") as wf:
        csv.writer(wf).writerows(list(point) + [pmf]
                                for point, pmf in zip(samplepoints, pmflist))
    print("MBAR output: %s is written" % outputname)


def _read_mbar_weights(windows):
    path = "./MBARweight.csv"
    values = {}
    try:
        with open(path, newline="") as stream:
            for number, row in enumerate(csv.reader(stream), 1):
                if len(row) != 2 or not row[0].strip():
                    raise ValueError("row %s must contain a window name and coefficient" % number)
                key = sd_path(row[0].strip())
                if key in values:
                    raise ValueError("duplicate window in row %s" % number)
                value = float(row[1])
                if not np.isfinite(value):
                    raise ValueError("non-finite coefficient in row %s" % number)
                values[key] = value
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        raise SystemExit("Error: cannot read MBAR coefficients from %s: %s" % (path, exc)) from exc
    keys = [sd_path(window.filename) for window in windows]
    if len(set(keys)) != len(keys) or any(key not in values for key in keys):
        raise SystemExit("Error: %s does not contain one coefficient for each window." % path)
    print("Reusing initial MBAR coefficients from %s" % path, flush=True)
    return np.array([values[key] for key in keys], dtype=float)


def _read_mbar_graph(windows, dim):
    import networkx as nx

    path = "./MBARgraph.json"
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
        if (not isinstance(data, dict) or type(data.get("version")) is not int
                or data["version"] != 1 or type(data.get("dim")) is not int or data["dim"] != dim):
            raise ValueError("invalid version or dimension")
        nodes = data.get("nodes")
        edges = data.get("edges")
        if (not isinstance(nodes, list) or not isinstance(edges, list)
                or any(not isinstance(node, str) or not node for node in nodes)):
            raise ValueError("nodes and edges must be lists with valid window names")
        normalized = [sd_path(node) for node in nodes]
        if len(set(normalized)) != len(normalized):
            raise ValueError("duplicate graph window")
        lookup = {sd_path(window.filename): window.filename for window in windows}
        if len(lookup) != len(windows) or not set(lookup).issubset(normalized):
            raise ValueError("graph is missing one or more current windows")
        graph = nx.Graph()
        graph.add_nodes_from(lookup.values())
        seen = set()
        known = set(normalized)
        for edge in edges:
            if (not isinstance(edge, list) or len(edge) != 3
                    or not isinstance(edge[0], str) or not isinstance(edge[1], str)
                    or isinstance(edge[2], bool) or not isinstance(edge[2], (int, float))):
                raise ValueError("each edge must contain two window names and a numeric weight")
            left, right = sd_path(edge[0]), sd_path(edge[1])
            weight = float(edge[2])
            pair = frozenset((left, right))
            if (left not in known or right not in known or len(pair) != 2 or pair in seen
                    or not np.isfinite(weight) or weight > 0):
                raise ValueError("invalid, duplicate, or non-finite graph edge")
            seen.add(pair)
            if left in lookup and right in lookup:
                graph.add_edge(lookup[left], lookup[right], weight=weight)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, OverflowError) as exc:
        raise SystemExit("Error: cannot read MBAR graph from %s: %s" % (path, exc)) from exc
    print("Reusing graph from %s" % path, flush=True)
    print("Warning: saved graph weights may come from another MBAR method and affect results.",
          file=sys.stderr, flush=True)
    return graph


def _write_mbar_graph(graph, dim):
    import tempfile

    path = "./MBARgraph.json"
    payload = {"version": 1, "dim": int(dim), "nodes": list(graph.nodes),
               "edges": [[left, right, float(data["weight"])]
                         for left, right, data in graph.edges(data=True)]}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=".",
                                         prefix=".MBARgraph-", delete=False) as stream:
            temporary = stream.name
            json.dump(payload, stream, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    except (OSError, ValueError) as exc:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
        raise SystemExit("Error: cannot write MBAR graph to %s: %s" % (path, exc)) from exc
    print("Saved MBAR graph to %s" % path, flush=True)


def _pbias_candidate_graph(const, windows):
    import networkx as nx

    if const.reuseMBARgraphQ and os.path.exists("./MBARgraph.json"):
        return _read_mbar_graph(windows, const.dim)
    graph = nx.Graph()
    graph.add_nodes_from(window.filename for window in windows)
    if len(graph) != len(windows) or len({sd_path(window.filename) for window in windows}) != len(windows):
        raise SystemExit("Error: graph window filenames must be unique.")
    for i, left in enumerate(windows):
        for right in windows[i + 1:]:
            weight = min(-left.Pbias(right.ave), -right.Pbias(left.ave))
            if not np.isfinite(weight) or weight > 0:
                raise FloatingPointError("Invalid graph weight for %s and %s"
                                         % (left.filename, right.filename))
            graph.add_edge(left.filename, right.filename, weight=float(weight))
    if const.reuseMBARgraphQ:
        _write_mbar_graph(graph, const.dim)
    return graph


def _validate_graph_cache_paths(const, args, metainfos):
    if not const.reuseMBARgraphQ:
        return
    reserved = [args.input, args.meta, args.points, args.output, "./MBARweight.csv"]
    if args.xlist is not False:
        reserved.append(args.xlist)
    if const.exportxlist:
        reserved.append(args.outputxlist)
    if const.bootstrapQ:
        reserved.append(const.bootstrapOutput)
    for row in metainfos:
        reserved.extend(row[:2])
    if sd_path("./MBARgraph.json") in {sd_path(path) for path in reserved}:
        raise SystemExit("Error: MBARgraph.json must not overwrite an input, output, or bootstrap directory.")


def calcMBAROptgrad(const, UIlist, samplepoints, outputname, outputname_xlist, xlistpath,
        comm=None,rank=0,size=1,root=0, fixed_xlist=None, write_output=True,
        initial_flist=None):
    if not isinstance(const.chkMBARconvQ, (bool, np.bool_)):
        raise SystemExit("Error: chkMBARconvQ must be True or False.")
    if const.reuseMBARweightQ and initial_flist is None:
        initial_flist = _read_mbar_weights(UIlist) if rank == root else None
        if const.usempi:
            initial_flist = comm.bcast(initial_flist, root=root)
    if rank == root:
        print("Start calculation of Bias and Distribution")
        xlist = (select_xlist(const, UIlist, samplepoints, xlistpath)
                 if fixed_xlist is None else fixed_xlist)
    else:
        xlist = None
    if const.usempi:
        xlist = comm.bcast(xlist, root=0)

    if const.exportxlist and write_output and rank == root:
        writeline = ""
        for x in xlist:
            for x_i in x:
                writeline += "%s, "%x_i
            writeline = writeline.rstrip(", ") + "\n"
        with open(outputname_xlist, "w") as wf:
            wf.write(writeline)
        print("%s is written"%outputname_xlist)
    Nwindow = len(UIlist)
    Npoint = len(xlist)
    if Nwindow == 0 or Npoint == 0:
        raise SystemExit("Error: MBAR optimization requires windows and evaluation points.")
    if initial_flist is not None:
        if np.shape(initial_flist) != (Nwindow,):
            raise SystemExit("Error: MBAR initial coefficients must have shape (%s,)."
                             % Nwindow)
        validate_finite(initial_flist, "MBAR initial coefficients")
    #xlist_addQ = [False for _ in range(Npoint)]
    xlist_addQ = [True for _ in range(Npoint)]
    Ubiasmat = np.zeros((Nwindow,Npoint), dtype=float)
    Pbiasmat = np.zeros((Nwindow,Npoint), dtype=float)

    mpicounter = -1
    for i,UI in enumerate(UIlist):
        for n, x_n in enumerate(xlist):
            mpicounter += 1
            if mpicounter % size != rank:
                continue
            if const.normalMBARQ:
                Pbiasmat[i,n] = 1.0
            else:
                Pbiasmat[i,n] = UI.Pbias(x_n)
            Ubiasmat[i,n] = np.exp(-const.beta*UI.Ubias(x_n))
    if const.usempi:
        Pbiasmatg = comm.gather(Pbiasmat, root=0)
        Ubiasmatg = comm.gather(Ubiasmat, root=0)
        if rank == root:
            Ubiasmat = np.zeros((Nwindow,Npoint), dtype=float)
            Pbiasmat = np.zeros((Nwindow,Npoint), dtype=float)
            for Ubiasmatdamp in Ubiasmatg:
                Ubiasmat += Ubiasmatdamp
            for Pbiasmatdamp in Pbiasmatg:
                Pbiasmat += Pbiasmatdamp
            print("Pbiasmat and Ubiasmat is calcualted")
            #print("Pbiasmat[0,0] = ",Pbiasmat[0,0])
        Ubiasmat = comm.bcast(Ubiasmat, root=0)
        Pbiasmat = comm.bcast(Pbiasmat, root=0)

    validate_finite(Pbiasmat, "MBAR density matrix")
    validate_finite(Ubiasmat, "MBAR bias matrix")
    Pnorm      = np.sum(Pbiasmat,axis=1)
    if np.any(Pnorm <= 0) or np.any(np.sum(Ubiasmat, axis=0) <= 0):
        raise SystemExit("Error: MBAR optimization has zero or negative density/bias "
                         "normalization. Check the evaluation points and numerical underflow.")
    Pnormpoint = np.sum(Pbiasmat,axis=0)
    #for n in range(Npoint):
        #if const.distmin < Pnormpoint[n]:
            #xlist_addQ[n] = True
    Pnorm = 1.0/Pnorm
    Weightmat = np.zeros((Nwindow,Npoint), dtype=float)
    for i in range(Nwindow):
        Weightmat[i,:]= Pbiasmat[i,:]*Pnorm[i]
    #Ubiasmat=np.exp(-const.beta*Ubiasmat)

    if initial_flist is None:
        flist = np.zeros(Nwindow, dtype=float)
        WEU = [np.sum(np.outer(Weightmat[:,n],Ubiasmat[:,n]), axis=0) for n in range(Npoint)]
        for n in range(Npoint):
            flist += WEU[n] / np.sum(Ubiasmat[:,n])
        flist = -np.log(flist)
        flistmax = max(flist)
        flist -= flistmax
    else:
        flist = np.array(initial_flist, dtype=float, copy=True)
    validate_finite(flist, "MBAR initial coefficients")
    validate_finite(Weightmat, "MBAR normalized weights")

    #expflist = np.exp(flist)
    for i in range(Nwindow):
        UIlist[i].fmbar = flist[i]
        UIlist[i].Pnorm = Pnorm[i]
    #felistbefore = []
    #for n, x in enumerate(xlist):
        #if xlist_addQ[n]:
            #felistbefore.append(calcFE(const,UIlist,x))
        #else:
            #felistbefore.append(0.0)
    #felistbefore = np.array(felistbefore)
    #WEU = [np.sum(np.outer(Weightmat[:,n],Ubiasmat[:,n]), axis=0) for n in range(Npoint)]
    #WEU = np.zeros((Nwindow,Nwindow))
    #for i in range(Nwindow):
        #for j in range(Nwindow):
            #WEU[i,j] = np.dot(Ubiasmat[i,:],Weightmat[j,:])
    if rank == root:
        print("End calculation of Bias and Distribution")
        print("Start Optimization", flush=True)
        setglobal(Weightmat,Ubiasmat,Npoint,Nwindow, comm,rank,size,root)
        if const.tol is False:
            result = minimize(fconvfunc, flist, jac=fgrad, method="L-BFGS-B")
        else:
            print("tol =",const.tol)
            result = minimize(fconvfunc, flist, jac=fgrad, method="L-BFGS-B", tol=const.tol)
            #result = minimize(fconvfunc, flist, jac=fgrad, method="L-BFGS-B", tol=.0e-100)
            #result = minimize(fconvfunc, flist, jac=fgrad, method="L-BFGS-B", options={"ftol":const.tol})
        #result = minimize(fconvfunc, flist, method="L-BFGS-B")
    #result = minimize(fconvfunc, flist, jac=fgrad)
        validate_optimization(result, (Nwindow,), "MBAR optimization",
                              require_success=const.chkMBARconvQ)
        flist = result.x
    #if rank == root:
        print("End Optimization", flush= True)
    if const.usempi:
        flist = comm.bcast(flist, root=0)

    #flistmean = np.mean(flist)
    #flist -= flistmean
    flistmax = max(flist)
    flist -= flistmax
    validate_finite(flist, "MBAR shifted coefficients")
    for i in range(Nwindow):
        UIlist[i].fmbar = flist[i]
    if rank == root:
        print("Start PMF calculation", flush=True)
    pmflist = np.zeros(len(samplepoints))
    for n, x_n in enumerate(samplepoints):
        if n % size != rank:
            continue
        pmf = calcFE(const,UIlist,x_n)
        #pmflist.append([x_n,pmf])
        pmflist[n] = pmf
    if const.usempi:
        pmflistg = comm.gather(pmflist, root=0)
        if rank == root:
            pmflist = np.zeros(len(samplepoints))
            for pmflistdamp in pmflistg:
                pmflist += pmflistdamp
    if rank == root:
        valid = ~np.isnan(pmflist)
        validate_finite(pmflist[valid], "MBAR PMF")
        if not np.any(valid):
            raise SystemExit("Error: no valid PMF evaluation points above pmfDensityMin=%s."
                             % const.pmfDensityMin)
        if not np.all(valid):
            print("Warning: %s PMF points have density <= pmfDensityMin=%s; "
                  "writing NaN for invalid points."
                  % (np.count_nonzero(~valid), const.pmfDensityMin), flush=True)
        if write_output:
            pmfmin = min(pmflist[valid])
            print("pmfmin = ",pmfmin)
            shifted = pmflist - pmfmin
            validate_finite(shifted[valid], "MBAR shifted PMF")
            write_mbar_output(UIlist, samplepoints, shifted, outputname)
        return pmflist, np.array(xlist, dtype=float, copy=True)
def chkfileexist(filename):
    if os.path.exists(filename):
        return True
    else:
        raise SystemExit("Error: required file does not exist: %s." % filename)
def readfile(filename):
    ldamp = []
    extention = filename.split(".")[-1]
    if "dat" in extention:
        datQ = True
    else:
        datQ = False
    if "csv" in extention:
        csvQ = True
    else:
        csvQ = False
    try:
        with open(filename) as stream:
            for line in stream:
                if "#" in line:
                    continue
                if datQ:
                    line = line.split()
                elif csvQ:
                    line = line.split(",")
                else:
                    raise SystemExit("Error: file %s is not .dat or .csv." % filename)
                if len(line) == 0:
                    continue
                ldamp.append(line)
    except OSError as exc:
        raise SystemExit("Error: cannot read %s: %s" % (filename, exc)) from exc
    return ldamp

def read_numeric_matrix(filename, columns, skip_first=False):
    rows = readfile(filename)
    values = []
    for number, row in enumerate(rows, 1):
        if skip_first:
            row = row[1:]
        if len(row) != columns:
            raise SystemExit("Error: %s row %s must contain %s numeric columns%s."
                             % (filename, number, columns,
                                " after the first column" if skip_first else ""))
        try:
            values.append([float(value) for value in row])
        except ValueError as exc:
            raise SystemExit("Error: invalid numeric value in %s row %s."
                             % (filename, number)) from exc
    if not values:
        raise SystemExit("Error: %s contains no data." % filename)
    result = np.asarray(values, dtype=float)
    validate_finite(result, filename)
    return result
def periodicpoint(const,xi,beforepoint):
    xidamp = np.empty(const.dim)
    mask = const.periodicQlist
    if mask is None:
        mask = [const.allperiodicQ] * const.dim
    for i in range(const.dim):
        if not mask[i]:
            xidamp[i] = xi[i]
            continue
        beforepointdamp = beforepoint[i] - (const.periodicmin[i]*0.5+const.periodicmax[i]*0.5)
        if xi[i] < const.periodicmin[i] + beforepointdamp or const.periodicmax[i] + beforepointdamp < xi[i]:
            xidamp[i]  = (xi[i] - const.periodicmax[i] - beforepointdamp) % (const.periodicmin[i] - const.periodicmax[i])
            xidamp[i] += const.periodicmax[i] + beforepointdamp
        else:
            xidamp[i] = xi[i]
    return xidamp
def periodic_centering(const,xi):
    xidamp = np.empty(const.dim)
    mask = const.periodicQlist
    if mask is None:
        mask = [const.allperiodicQ] * const.dim
    for i in range(const.dim):
        if not mask[i]:
            xidamp[i] = xi[i]
            continue
        if xi[i] < const.periodicmin[i] or const.periodicmax[i] < xi[i]:
            xidamp[i]  = (xi[i] - const.periodicmax[i]) % (const.periodicmin[i] - const.periodicmax[i])
            xidamp[i] += const.periodicmax[i]
        else:
            xidamp[i] = xi[i]
    return xidamp
def periodicdist_cupy(X_cupy,xi_cupy,periodicmax_cupy,periodicmin_cupy):
    periodicmax_cupy = cp.array(periodicmax_cupy)
    periodicmin_cupy = cp.array(periodicmin_cupy)
    d = periodicmin_cupy - periodicmax_cupy
    #print(d)
    xidamp = xi_cupy-(periodicmin_cupy+periodicmax_cupy)*0.5
    #print("xidamp = ",xidamp)
    Xdamp = (X_cupy - periodicmax_cupy - xidamp) % d
    #Xdamp = cp.array([cp.mod(X_cupy[i] - periodicmax_cupy - xidamp, d) for i in range(len(X_cupy))])
    #print("Xdamp = ",Xdamp)
    #Xdamp = cp.array([Xdamp[i] + periodicmax_cupy + xidamp for i in range(len(X_cupy))])
    Xdamp += periodicmax_cupy + xidamp - xi_cupy
    
    #dim = len(xi_cupy)
    #Xdamp = cp.empty(dim)
    #for i in range(dim):
        #xidamp = xi_cupy[i] - (periodicmin_cupy[i]+periodicmax_cupy[i])*0.5
        #if Xpoint_cupy[i] < periodicmin_cupy[i] + xidamp \
             #or periodicmax_cupy[i] + xidamp < Xpoint_cupy[i]:
            #Xdamp[i]  = (Xpoint_cupy[i] - periodicmax_cupy[i] - xidamp) % d[i]
            #Xdamp[i] += periodicmax_cupy[i] + xidamp
        #else:
            #Xdamp[i] = Xpoint_cupy[i]
    return Xdamp
#@profile
def calcFE(const,UIlist,x):
    if const.normalMBARQ:
        ftargetPMF = 0.0
        for UI in UIlist:
            if UI.Pbias(x) < const.distmin:
                continue
            for x_n in UI.data:
                if const.allperiodicQ:
                    x_ndamp = periodicpoint(const, x_n, x)
                else:
                    x_ndamp = x_n
                xnorm = np.linalg.norm(x_ndamp - x)
                if xnorm  < const.indicatorRange:
                    ftargetPMF += 1/UI.N
    else:
        ftargetPMF = np.sum([UI.Pbias(x)*UI.Pnorm for UI in UIlist])
    validate_finite(ftargetPMF, "PMF target density at %s" % x)
    if ftargetPMF < 0:
        raise SystemExit("Error: negative PMF target density at %s." % x)
    if ftargetPMF <= const.pmfDensityMin:
        return float("nan")
    denominator = np.sum([np.exp(UI.fmbar-const.beta*UI.Ubias(x)) for UI in UIlist])
    validate_finite(denominator, "PMF bias denominator at %s" % x)
    if denominator <= 0:
        raise SystemExit("Error: nonpositive PMF bias denominator at %s." % x)
    pmf = -const.betainv*(np.log(ftargetPMF) - np.log(denominator))
    validate_finite(pmf, "PMF at %s" % x)
    return float(pmf)
def setglobal(Weightmat,Ubiasmat,Npoint, Nwindow,comm,rank,size,root):
    global gWeightmat, gUbiasmat, gNpoint, gNwindow,gcomm,grank,gsize,groot
    gWeightmat = Weightmat
    gUbiasmat  = Ubiasmat
    gNwindow   = Nwindow
    gNpoint   = Npoint
    gcomm   = comm
    grank   = rank
    gsize   = size
    groot   = root
def fconvfunc(flist):
    global gWeightmat, gUbiasmat, gNwindow,grank,groot
    fexp = np.exp(flist)
    lnvec = np.log(np.dot(fexp,gUbiasmat))
    returnf = np.sum(np.dot(gWeightmat,lnvec))
    returnf -= np.sum(flist)
    returnf /= gNwindow
    if grank == groot:
        #print("flist = ",flist)
        print("returnf = ",returnf, flush=True)
    return returnf
def fgrad(flist):
    global gWeightmat, gUbiasmat, gNpoint, gNwindow,gcomm,grank,gsize,groot
    fexp       = np.exp(flist)
    fexpEU     = np.dot(fexp,gUbiasmat)
    returngrad = np.zeros(gNwindow)
    Wmat = np.zeros((gNwindow,gNpoint))
    for n in range(gNpoint):
        Wmat[:,n] = gWeightmat[:,n]/fexpEU[n]
    for i in range(gNwindow):
        #if i%gsize!=grank:
            #continue
        #returngrad[i] = -np.sum([np.sum([gWeightmat[j,n]*gUbiasmat[i,n]/fexpEU[n] for n in range(gNpoint)]) for j in range(gNwindow)])
        #for j in range(gNwindow):
            #returngrad[i] += np.sum(gWeightmat[j,n]*gUbiasmat[i,n]/fexpEU[n] for n in range(gNpoint))
        #returngrad[i] = -np.sum([np.dot(Wmat[j,:],gUbiasmat[i,:]) for j in range(gNwindow)])
        returngrad[i] = np.sum(np.dot(Wmat,gUbiasmat[i,:]))
        returngrad[i] *= fexp[i]
        returngrad[i] -= 1.0
    #if gsize != 1:
    if False:
        returngradg = gcomm.gather(returngrad, root=0)
        if grank == groot:
            returngrad = np.zeros(gNwindow)
            for rgdamp in returngradg:
                returngrad += rgdamp
        returngrad = gcomm.bcast(returngrad, root=0)
    returngrad /= gNwindow
    if grank == groot:
        #print("max(flist) = ",max(flist))
        #print("min(flist) = ",min(flist))
        print("norm(grad) = ",np.linalg.norm(returngrad),flush=True)
    return returngrad
def read_windows(constC, metainfos, inputpath, comm=None, rank=0, size=1, root=0,
                 metapath="metadata"):
    SDinfos = SDinfoClass()
    UIlist = []
    for i, metainfo in enumerate(metainfos):
        if i == 0:
            if constC.importSDinfo:
                if rank == root:
                    exportpath = os.path.dirname(sd_path(metainfo[0]))
                    SDinfos.readSDinfo(constC,exportpath)
                if constC.usempi:
                    SDinfos = comm.bcast(SDinfos, root=0)
        if i%size!=rank:
            continue
        colname = metainfo[0]
        print("%s; %s"%(rank, colname), flush=True)
        kappaname = metainfo[1]
        UI = UIstep(constC)
        UI.rank = rank
        UI.meta_index = i
        if constC.bootstrapQ:
            UI.write_auxiliary = False
            UI.random = bootstrap_fit_random(constC.bootstrapSeed, 0, i)
        UI.filename = colname
        UI.path   = os.path.dirname(colname)
        try:
            UI.ref = np.array(metainfo[2:], dtype=float)
        except ValueError as exc:
            raise SystemExit("Error: invalid reference coordinate in %s row %s."
                             % (metapath, i + 1)) from exc
        if len(UI.ref) != constC.dim:
            raise SystemExit("Error in line %s at %s: reference dimension %s "
                             "does not match dim=%s in %s."
                             % (i + 1, metapath, len(UI.ref), constC.dim, inputpath))
        validate_finite(UI.ref, "%s row %s reference coordinates" % (metapath, i + 1))
        UI.readkappa(kappaname)
        if constC.importSDinfo:
            SDinfos.importSDinfo(UI,constC)
        else:
            UI.readdat(colname)
        if constC.exportLikelihoodQ:
            UI.likelihoods = window_likelihoods(UI)
        UIlist.append(UI)
    if constC.usempi:
        UIlistg = comm.gather(UIlist, root=0)
        if rank == root:
            UIlist = []
            for UIlistdamp in UIlistg:
                UIlist.extend(UIlistdamp)
            UIlist.sort(key=lambda UI: UI.meta_index)
            print("Number of windows: ",len(UIlist),flush=True)
            print("Number of threds : ",size,flush=True)
        UIlist = comm.bcast(UIlist, root=0)
    return UIlist

def evaluate_likelihoods(normal, data, fitted):
    const = normal.const
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] != const.dim or len(data) < 2:
        raise SystemExit("Error: invalid trajectory shape for likelihood in %s."
                         % normal.filename)
    validate_finite(data, normal.filename + " likelihood samples")
    center = periodicpoint(const, normal.ave, normal.ref) if const.allperiodicQ else normal.ave
    fit_center = getattr(fitted, "avep", fitted.ave)
    if const.allperiodicQ:
        fit_center = periodicpoint(const, fit_center, fitted.ref)
    covariance = np.atleast_2d(normal.sigma2 if const.dim == 1 else normal.cov)
    omega = np.atleast_2d(fitted.Omega)
    psi = np.atleast_2d(fitted.Psi)
    transform = np.asarray(fitted.SQ).reshape(const.dim, const.dim)
    for matrix, label in ((covariance, "normal covariance"), (omega, "skew Omega"),
                          (psi, "skew Psi")):
        validate_em_covariance(matrix, const.dim, normal.filename + " " + label)
    _, log_cov = np.linalg.slogdet(covariance)
    _, log_omega = np.linalg.slogdet(omega)
    sign, log_transform = np.linalg.slogdet(transform)
    if sign == 0:
        raise SystemExit("Error: singular skew coordinate transform in %s." % normal.filename)
    delta_normal = data - center
    normal_quad = np.einsum("ni,ni->n", delta_normal,
                            np.linalg.solve(covariance, delta_normal.T).T)
    q = (data - fit_center) @ transform.T - np.asarray(fitted.xi).reshape(const.dim)
    quadratic = np.einsum("ni,ni->n", q, np.linalg.solve(omega, q.T).T)
    eta = np.asarray(fitted.eta).reshape(const.dim)
    psi_eta = np.linalg.solve(psi, eta)
    cdf_arg = (q @ psi_eta) / np.sqrt((1.0 + eta @ psi_eta) * (1.0 + quadratic))
    if const.dist_ApproxQ:
        probabilities = np.asarray([CDF_app(value) for value in cdf_arg])
        validate_finite(probabilities, normal.filename + " approximate CDF")
        if np.any(probabilities <= 0.0) or np.any(probabilities > 1.0):
            raise SystemExit("Error: approximate CDF must be in (0, 1] for likelihood.")
        log_cdf = np.log(probabilities)
    else:
        log_cdf = log_ndtr(cdf_arg)
    n = len(data)
    common = const.dim * np.log(2.0 * np.pi)
    normal_llh = -0.5 * (n * (common + log_cov) + normal_quad.sum())
    skew_llh = (n * (np.log(2.0) - 0.5 * (common + log_omega) + log_transform)
                - 0.5 * quadratic.sum() + np.sum(log_cdf))
    validate_finite([normal_llh, skew_llh], normal.filename + " log-likelihoods")
    return float(normal_llh), float(skew_llh)

def window_likelihoods(UI):
    const = UI.const
    diagnostic_const = copy.copy(const)
    diagnostic_const.chkSkewnessQ = False
    diagnostic_const.normalMBARQ = True
    diagnostic_const.bootstrapQ = False
    diagnostic = UIstep(diagnostic_const)
    diagnostic.filename = UI.filename
    diagnostic.ref = UI.ref.copy()
    diagnostic.K = UI.K.copy()
    diagnostic.rank = UI.rank
    diagnostic.write_auxiliary = False
    diagnostic.readdat(UI.filename)
    if const.importSDinfo:
        use_saved = const.chkSkewnessQ and const.SkewNormalDistQ
        message = "evaluating saved skew model" if use_saved else "fitting missing skew model"
    else:
        use_saved = UI.skewQ
        message = "evaluating fitted skew model" if use_saved else "fitting diagnostic skew model"
    print("Likelihood: %s: %s" % (UI.filename, message), flush=True)
    if use_saved:
        fitted = UI
    else:
        diagnostic.const = const
        diagnostic.random = bootstrap_fit_random(0, 0, UI.meta_index)
        diagnostic.sND_EMalg()
        fitted = diagnostic
    return evaluate_likelihoods(UI, diagnostic.data, fitted)

def write_likelihoods(windows):
    path = "likelihood.csv"
    try:
        with open(path, "w", newline="") as stream:
            writer = csv.writer(stream)
            for UI in windows:
                writer.writerow([UI.filename] + list(UI.likelihoods))
    except OSError as exc:
        raise SystemExit("Error: cannot write %s: %s" % (path, exc)) from exc
    print("Likelihood output: %s" % path, flush=True)

def bootstrap_fit_random(seed, replicate, window):
    state = np.random.SeedSequence([int(seed), int(replicate), int(window), 1])
    words = state.generate_state(4)
    return random.Random(sum(int(word) << (32*i) for i, word in enumerate(words)))

def bootstrap_indices(count, length, seed, replicate, window):
    if length < 1 or length > count:
        raise SystemExit("Error: bootstrap block length must be between 1 and N=%s."
                         % count)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), int(replicate), int(window), 0]))
    starts = rng.integers(0, count - length + 1, size=(count + length - 1)//length)
    return (starts[:, None] + np.arange(length)).ravel()[:count]

def bootstrap_summary(const, pmfs):
    pmfs = np.asarray(pmfs, dtype=float)
    if pmfs.ndim != 2 or pmfs.shape[0] != const.bootstrapN + 1 or pmfs.shape[1] == 0:
        raise SystemExit("Error: invalid bootstrap PMF array shape.")
    validate_finite(pmfs[~np.isnan(pmfs)], "bootstrap PMFs")
    valid = ~np.isnan(pmfs)
    common = np.all(valid, axis=0)
    if not np.any(common):
        raise SystemExit("Error: no common PMF points meet pmfDensityMin in the "
                         "original calculation and every bootstrap replicate.")
    reference_index = None
    if const.bootstrapReference == "mean":
        offsets = np.mean(pmfs[:, common], axis=1)
    else:
        if const.bootstrapReference == "minimum":
            if not np.any(valid[0]):
                raise SystemExit("Error: the original PMF has no valid minimum.")
            reference_index = int(np.nanargmin(pmfs[0]))
        else:
            reference_index = const.bootstrapReferenceIndex
        if reference_index is None or not 0 <= reference_index < pmfs.shape[1]:
            raise SystemExit("Error: bootstrapReferenceIndex is outside the PMF evaluation points.")
        if not common[reference_index]:
            raise SystemExit("Error: the fixed bootstrap reference point is not valid "
                             "in the original calculation and every replicate.")
        offsets = pmfs[:, reference_index]
    aligned = np.full_like(pmfs, np.nan)
    aligned[:, common] = pmfs[:, common] - offsets[:, None]
    validate_finite(aligned[:, common], "aligned bootstrap PMFs")
    statistics = np.full((pmfs.shape[1], 5), np.nan)
    statistics[common, 0] = aligned[0, common]
    samples = aligned[1:, common]
    statistics[common, 1] = np.mean(samples, axis=0)
    statistics[common, 2] = np.std(samples, axis=0, ddof=1)
    statistics[common, 3:5] = np.percentile(samples, [2.5, 97.5], axis=0).T
    validate_finite(statistics[common], "bootstrap summary")
    return statistics, np.sum(valid[1:], axis=0), common, aligned, reference_index

def bootstrap_json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("Cannot serialize bootstrap metadata value %r." % (value,))

def write_bootstrap_status(directory, metadata):
    path = os.path.join(directory, "status.json")
    with open(path + ".tmp", "w") as stream:
        json.dump(metadata, stream, indent=2, default=bootstrap_json_value, allow_nan=False)
        stream.write("\n")
    os.replace(path + ".tmp", path)

def run_bootstrap(const, metainfos, samplepoints, args, comm=None, rank=0, size=1, root=0):
    validate_bootstrap_settings(const)
    validate_finite(samplepoints, "bootstrap evaluation points")
    if samplepoints.ndim != 2 or samplepoints.shape[1] != const.dim or len(samplepoints) == 0:
        raise SystemExit("Error: bootstrap evaluation points must have shape (N, dim), N > 0.")
    if (const.bootstrapReference == "point"
            and const.bootstrapReferenceIndex >= len(samplepoints)):
        raise SystemExit("Error: bootstrapReferenceIndex is outside the PMF evaluation points.")
    directory = os.path.abspath(const.bootstrapOutput)
    outputs = [args.output, "./MBARweight.csv"]
    if const.exportLikelihoodQ:
        outputs.append("./likelihood.csv")
    if const.exportxlist:
        outputs.append(args.outputxlist)
    resolved_outputs = [sd_path(path) for path in outputs]
    inputs = [args.input, args.meta, args.points, __file__]
    inputs.extend(row[0] for row in metainfos)
    inputs.extend(row[1] for row in metainfos)
    if args.xlist is not False:
        inputs.append(args.xlist)
    if (len(set(resolved_outputs)) != len(resolved_outputs)
            or set(resolved_outputs).intersection(sd_path(path) for path in inputs)
            or any(os.path.commonpath([sd_path(directory), path]) == sd_path(directory)
                   for path in resolved_outputs)):
        raise SystemExit("Error: bootstrap output paths must be distinct, outside "
                         "bootstrapOutput, and must not overwrite input files.")
    metadata = {
        "status": "running", "completed_replicates": 0, "current_replicate": 0,
        "seed": int(const.bootstrapSeed), "replicates": int(const.bootstrapN),
        "block_length_frames": int(const.bootstrapBlockLength),
        "method": "nonparametric moving-block bootstrap; no wrap; truncate last block",
        "reference": const.bootstrapReference, "reference_index": None,
        "density_min": float(const.pmfDensityMin), "fixed_xlist": True,
        "numpy_version": np.__version__, "mpi_size": size,
        "settings": {name: repr(value) for name, value in vars(const).items()},
    }
    if rank == root:
        if not os.path.exists(directory):
            os.mkdir(directory)
        # os.mkdir(directory)  # This line is redundant and removed
        with open(__file__, "rb") as stream:
            metadata["script_sha256"] = hashlib.sha256(stream.read()).hexdigest()
        write_bootstrap_status(directory, metadata)
    if const.usempi:
        comm.Barrier()
    replicate = 0
    try:
        originals = read_windows(const, metainfos, args.input, comm, rank, size, root,
                                 metapath=args.meta)
        if const.exportLikelihoodQ and rank == root:
            write_likelihoods(originals)
        original_result = calcMBAROptgrad(
            const, originals, samplepoints, args.output, args.outputxlist, args.xlist,
            comm, rank, size, root, write_output=False)
        original_flist = np.array([UI.fmbar for UI in originals], dtype=float)
        if rank == root:
            original_pmf, xlist = original_result
            pmfs = np.full((const.bootstrapN + 1, len(samplepoints)), np.nan)
            pmfs[0] = original_pmf
            np.savetxt(os.path.join(directory, "xlist.csv"), xlist, delimiter=",")
            metadata["windows"] = [
                {"filename": UI.filename, "samples": UI.N,
                 "meta_index": UI.meta_index, "reference": UI.ref, "K": UI.K}
                for UI in originals]
            metadata["skew_selection_counts"] = [0] * len(originals)
            metadata["original_skew_selection"] = [UI.skewQ for UI in originals]
        else:
            xlist = None
        if const.usempi:
            xlist = comm.bcast(xlist, root=root)
        replicate_const = copy.copy(const)
        replicate_const.bootstrapQ = False
        for replicate in range(1, const.bootstrapN + 1):
            if rank == root:
                print("Bootstrap replicate %s/%s (seed=%s)"
                      % (replicate, const.bootstrapN, const.bootstrapSeed), flush=True)
                metadata["current_replicate"] = replicate
                write_bootstrap_status(directory, metadata)
            windows = []
            for original in originals:
                if original.meta_index % size != rank:
                    continue
                UI = UIstep(replicate_const)
                UI.filename = original.filename
                UI.ref = original.ref.copy()
                UI.K = original.K.copy()
                UI.rank = rank
                UI.meta_index = original.meta_index
                UI.write_auxiliary = False
                UI.random = bootstrap_fit_random(const.bootstrapSeed, replicate, UI.meta_index)
                indices = bootstrap_indices(original.N, const.bootstrapBlockLength,
                                             const.bootstrapSeed, replicate, UI.meta_index)
                UI.analyze_data(original.bootstrap_data[indices])
                windows.append(UI)
            if const.usempi:
                gathered = comm.gather(windows, root=root)
                if rank == root:
                    windows = sorted([UI for batch in gathered for UI in batch],
                                     key=lambda UI: UI.meta_index)
                windows = comm.bcast(windows, root=root)
            result = calcMBAROptgrad(
                replicate_const, windows, samplepoints, args.output, args.outputxlist, False,
                comm, rank, size, root, fixed_xlist=xlist, write_output=False,
                initial_flist=original_flist)
            if rank == root:
                pmfs[replicate] = result[0]
                metadata["completed_replicates"] = replicate
                metadata["skew_selection_counts"] = [
                    count + int(UI.skewQ)
                    for count, UI in zip(metadata["skew_selection_counts"], windows)]
                write_bootstrap_status(directory, metadata)
        if rank == root:
            statistics, counts, common, aligned, reference_index = bootstrap_summary(const, pmfs)
            metadata["reference_index"] = reference_index
            metadata["common_point_indices"] = np.flatnonzero(common).tolist()
            metadata["skew_selection_fractions"] = [
                count / const.bootstrapN for count in metadata["skew_selection_counts"]]
            path = os.path.join(directory, "summary.csv")
            with open(path, "w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["CV%s" % (i + 1) for i in range(const.dim)]
                                + ["pmf_original", "bootstrap_mean", "bootstrap_se",
                                   "ci95_low", "ci95_high", "n_valid", "common_valid"])
                writer.writerows(list(point) + list(values) + [int(count), int(usable)]
                                 for point, values, count, usable
                                 in zip(samplepoints, statistics, counts, common))
            if const.bootstrapSaveReplicates:
                np.savez_compressed(os.path.join(directory, "replicates.npz"),
                                    points=samplepoints, raw_pmfs=pmfs, aligned_pmfs=aligned,
                                    valid=np.isfinite(pmfs), common_valid=common)
            write_mbar_output(originals, samplepoints, aligned[0], args.output)
            if const.exportxlist:
                np.savetxt(args.outputxlist, xlist, delimiter=",")
            metadata["status"] = "complete"
            write_bootstrap_status(directory, metadata)
            print("Bootstrap complete: %s" % path, flush=True)
    except (Exception, SystemExit) as exc:
        failure = {"status": "failed", "rank": rank, "replicate": replicate,
                   "seed": int(const.bootstrapSeed), "error": str(exc)}
        with open(os.path.join(directory, "rank_%s_failure.json" % rank), "w") as stream:
            json.dump(failure, stream, indent=2)
            stream.write("\n")
        if rank == root:
            metadata.update(failure)
            write_bootstrap_status(directory, metadata)
        print("Error: bootstrap replicate %s failed on rank %s (seed=%s): %s"
              % (replicate, rank, const.bootstrapSeed, exc), file=sys.stderr, flush=True)
        raise

def main():
    starttime = time.time()
    args = get_option()
    chkfileexist(args.input)
    constC = constClass()
    inputs = readfile(args.input)
    for inputoptions in inputs:
        if len(inputoptions) != 2:
            raise SystemExit("Error in %s: %s is not fit for options."
                             % (args.input, inputoptions))
        if inputoptions[0] == "fthreshold":
            raise SystemExit("Error: fthreshold has been removed; delete it from %s."
                             % args.input)
        exec(f'constC.{inputoptions[0]} = {inputoptions[1]}')
    validate_em_limit(constC.whileNmax)
    if not isinstance(constC.chkMBARconvQ, (bool, np.bool_)):
        raise SystemExit("Error: chkMBARconvQ must be True or False.")
    if not isinstance(constC.exportLikelihoodQ, (bool, np.bool_)):
        raise SystemExit("Error: exportLikelihoodQ must be True or False.")
    for name in ("reuseMBARgraphQ", "reuseMBARweightQ"):
        if not isinstance(getattr(constC, name), (bool, np.bool_)):
            raise SystemExit("Error: %s must be True or False." % name)
    if constC.calcUmbrellaIntegration and (constC.reuseMBARgraphQ or constC.reuseMBARweightQ):
        raise SystemExit("Error: MBAR graph and coefficient reuse are not used by umbrella integration.")
    if (constC.reuseMBARgraphQ
            and (constC.normalMBARQ or args.xlist is not False
                 or not (constC.makexlistMSNQ or constC.makexlistMSNkNNQ))):
        raise SystemExit("Error: reuseMBARgraphQ requires MSN or MSN+kNN integration points.")
    configure_periodicity(constC)
    validate_bootstrap_settings(constC)
    configure_backend(constC)
    skip_sd_import = constC.importSDinfo and (constC.dim == 1 or constC.calcUmbrellaIntegration)
    if skip_sd_import:
        constC.importSDinfo = False
    if constC.importSDinfo and constC.normalMBARQ:
        raise SystemExit("Error: importSDinfo cannot be combined with normalMBARQ "
                         "in multidimensional MBAR: statistics CSV files do not "
                         "contain raw data.")
    constC.betainv = constC.Temp * constC.k_B * constC.N_A
    constC.beta = 1.0/constC.betainv
    comm = None
    if constC.usempi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        root = 0
        if constC.usecupyQ and constC.Ngpus != 1:
            deviceNumber = rank % constC.Ngpus
            print("(rank, deviceNumber) = (%s, %s)"%(rank,deviceNumber))
            cp.cuda.Device(deviceNumber).use()
    else:
        rank = 0
        size = 1
        root = 0
    if skip_sd_import and rank == root:
        print("Warning: importSDinfo=True is ignored for test calculations "
              "(dim=%s, calcUmbrellaIntegration=%s); reading raw time series instead."
              % (constC.dim, constC.calcUmbrellaIntegration), flush=True)
    if rank == root:
        print("""
*** MBAR_sND ***
### The multistate Bennett acceptance ratio (MBAR) method with normal or skewed-normal distributions
### Copyright 2026 Yuki Mitsuta (Osaka Metropolitan Univ.)
### Distributed under terms of the MIT license.

""", flush=True)
    chkfileexist(args.meta)
    chkfileexist(args.points)
    samplepoints = read_numeric_matrix(args.points, constC.dim)
    metarows = readfile(args.meta)
    if not metarows:
        raise SystemExit("Error: %s contains no metadata." % args.meta)
    for number, row in enumerate(metarows, 1):
        if len(row) != constC.dim + 2:
            raise SystemExit("Error: %s row %s requires two paths and %s coordinates."
                             % (args.meta, number, constC.dim))
    metainfos = np.array(metarows)
    _validate_graph_cache_paths(constC, args, metainfos)
    xlistpath = args.xlist
    if constC.exportLikelihoodQ:
        reserved = [args.input, args.meta, args.points, args.output, "./MBARweight.csv"]
        if args.xlist is not False:
            reserved.append(args.xlist)
        if constC.exportxlist:
            reserved.append(args.outputxlist)
        for row in metainfos:
            reserved.extend(row[:2])
        if len(metainfos):
            statdir = os.path.dirname(sd_path(metainfos[0][0]))
            reserved.extend(os.path.join(statdir, field + ".csv") for field in sd_fields(constC))
        if sd_path("likelihood.csv") in {sd_path(path) for path in reserved}:
            raise SystemExit("Error: likelihood.csv must not overwrite an input, statistics, "
                             "or another output file.")
    if constC.bootstrapQ:
        run_bootstrap(constC, metainfos, samplepoints, args, comm, rank, size, root)
        return
    UIlist = read_windows(constC, metainfos, args.input, comm, rank, size, root,
                          metapath=args.meta)
    if constC.exportLikelihoodQ and rank == root:
        write_likelihoods(UIlist)
    outputname = args.output
    outputname_xlist = args.outputxlist
    if constC.calcUmbrellaIntegration:
        calcUmbInt(constC,UIlist,samplepoints,outputname, outputname_xlist, xlistpath,
                    comm,rank,size,root)
    elif constC.usempi:
        if rank == root:
            if constC.exportSDinfo:
                exportSD(constC, UIlist)
        #calcMBARiteration(constC,UIlist,samplepoints,outputname,
                    #comm,rank,size,root)
        calcMBAROptgrad(constC,UIlist,samplepoints,outputname, outputname_xlist, xlistpath,
                    comm,rank,size,root)
    else:
        if constC.exportSDinfo:
            exportSD(constC, UIlist)
        #calcMBARiteration(constC,UIlist,samplepoints,outputname)
        calcMBAROptgrad(constC,UIlist,samplepoints,outputname, outputname_xlist, xlistpath)
    endtime = time.time()
    if rank == root:
        print("End of MBAR_sND.py")
        print("Elapsed time: %s seconds"%(endtime-starttime))
        print("Output file: %s"%outputname)
        print("Output xlist file: %s"%outputname_xlist)
def makexlistMSN(const,UIlist):
    """
    calculation of connection of Minimum Spanning Tree
    between windows
    """
    import networkx as nx
    xlist = []
    Nwindow = len(UIlist)
    print("makexlistMSN: Nwindow = ",Nwindow)
    #for i in range(Nwindow):
        #xlist.append(UIlist[i].ave)
    xlist.append(UIlist[0].ave)
    G = _pbias_candidate_graph(const, UIlist)
    T = nx.minimum_spanning_tree(G)
    #print(T)
    for path_i,path_j,weight in T.edges(data=True):
        #print("%s => %s; weight: %s"%(path_i,path_j,weight))
        find_i = False
        for UI in UIlist:
            if UI.filename == path_i:
                UI_i = UI
                find_i = True
                break
        if find_i is False:
            raise SystemExit("Error: MST window %s cannot be found in UI_i." % path_i)
        find_j = False
        for UI in UIlist:
            if UI.filename == path_j:
                UI_j = UI
                find_j = True
                break
        if find_j is False:
            raise SystemExit("Error: MST window %s cannot be found in UI_j." % path_j)
        if const.allperiodicQ:
            UIiave = periodicpoint(const, UI_i.ave, UI_j.ave)
        else:
            UIiave = UI_i.ave
        v = UIiave-UI_j.ave
        for k in range(1,const.MBAR_Ninternal+1):
            point = UI_j.ave+ v/(const.MBAR_Ninternal+1)*k
            if const.allperiodicQ:
                point = periodicpoint(const, point, np.zeros(const.dim))
            xlist.append(point)


    print("len(xlist) =",len(xlist))
    #exit()
    return xlist
def makexlistMSNkNN(const,UIlist):
    """
    calculation of connection of Minimum Spanning Tree or k-nearest neighbor
    between windows
    """
    import networkx as nx
    xlist = []
    Nwindow = len(UIlist)
    print("makexlist of MSN and kNN: Nwindow = ",Nwindow)
    #for i in range(Nwindow):
        #xlist.append(UIlist[i].ave)
    xlist.append(UIlist[0].ave)
    G = _pbias_candidate_graph(const, UIlist)
    T = nx.minimum_spanning_tree(G)
    knn = k_nearest_neighbors(nx, G,const.kNN_number)
    #for path_i,path_j,weight in T.edges(data=True):
        #find_i = False
        #for UI in UIlist:
            #if UI.filename == path_i:
                #UI_i = UI
                #find_i = True
                #break
        #if find_i is False:
            #print("Error; %s cannot find in UI_i:"%path_i)
            #exit()
        #find_j = False
        #for UI in UIlist:
            #if UI.filename == path_j:
                #UI_j = UI
                #find_j = True
                #break
        #if find_j is False:
            #print("Error; %s cannot find in UI_j:"%path_j)
            #exit()
    for i in range(Nwindow):
        UI_i = UIlist[i]
        for j in range(i+1,Nwindow):
            UI_j = UIlist[j]
            if not T.has_edge(UI_i.filename, UI_j.filename):
                if not knn.has_edge(UI_i.filename, UI_j.filename):
                    continue
            if const.allperiodicQ:
                UIiave = periodicpoint(const, UI_i.ave, UI_j.ave)
            else:
                UIiave = UI_i.ave
            v = UIiave-UI_j.ave
            for k in range(1,const.MBAR_Ninternal+1):
                point = UI_j.ave+ v/(const.MBAR_Ninternal+1)*k
                if const.allperiodicQ:
                    point = periodicpoint(const, point, np.zeros(const.dim))
                xlist.append(point)
    print("len(xlist) =",len(xlist))
    #exit()
    return xlist
def k_nearest_neighbors(nx,graph, k):
    knn_graph = nx.Graph()
    for node in graph.nodes():
        neighbors = list(graph.neighbors(node))
        distances = [graph[node][nbr]['weight'] for nbr in neighbors]
        sorted_neighbors = sorted(zip(distances, neighbors))
        for _, nbr in sorted_neighbors[:k]:
            knn_graph.add_edge(node, nbr, weight=graph[node][nbr]['weight'])
    return knn_graph
def makexlist(const,UIlist):
    d =np.sqrt(chi2.ppf(q = 0.9973, df = const.dim))/3.0
    didpointsigmaTH = 1.5*d
    ADDstepsigmaTH  = 3.0*d
    xlist = []
    Nwindow = len(UIlist)
    print("Nwindow = ",Nwindow)
    for i in range(Nwindow):
        xlist.append(UIlist[i].ave)
    #return xlist
    #xlist = []
    for i in range(Nwindow):
        UI_i = UIlist[i]
        UIlistdamp = []
        for UI_k in UIlist:
            if  UI_i.Dbias(UI_k.ave) < ADDstepsigmaTH:
                UIlistdamp.append(UI_k)
        for j in range(i,Nwindow):
            UI_j = UIlist[j]
            if const.allperiodicQ:
                UIiave = periodicpoint(const, UI_i.ave, UI_j.ave)
            else:
                UIiave = UI_i.ave
            v = UIiave-UI_j.ave
            vnorm = np.linalg.norm(v)
            if vnorm == 0.0:
                continue
            point = UI_j.ave+ 0.5*v
            if const.allperiodicQ:
                point = periodicpoint(const, point, np.zeros(const.dim))

            for UI_k in UIlistdamp:
                if UI_k.Dbias(point) <= didpointsigmaTH:
                    break
            else:
                if UI_i.Dbias(point) <= ADDstepsigmaTH:
                    if UI_j.Dbias(point) <= ADDstepsigmaTH:
                        xlist.append(point)
    print("len(xlist) =",len(xlist))
    return xlist
def exportSD(constC, UIlist):
    if not UIlist:
        raise SystemExit("Error: cannot export statistics without windows.")
    exportpath = os.path.dirname(sd_path(UIlist[0].filename))
    rows = {field: [] for field in sd_fields(constC)}
    keys = set()
    for UI in UIlist:
        normalized = sd_path(UI.filename)
        if normalized in keys:
            raise SystemExit("Error: duplicate statistics key %s." % UI.filename)
        keys.add(normalized)
        for field in rows:
            attribute = "sigma" if field == "cov" and constC.dim == 1 else field
            if not hasattr(UI, attribute):
                raise SystemExit("Error: cannot export %s.csv: missing %s for %s."
                                 % (field, attribute, UI.filename))
            value = sd_value(field, getattr(UI, attribute), constC.dim,
                             "%s.csv (%s)" % (field, UI.filename))
            rows[field].append([UI.filename] + np.asarray(value).reshape(-1).tolist())
    for field, values in rows.items():
        path = os.path.join(exportpath, field + ".csv")
        try:
            with open(path, "w", newline="") as stream:
                csv.writer(stream).writerows(values)
        except OSError as exc:
            raise SystemExit("Error: cannot write statistics file %s: %s" % (path, exc)) from exc
def SQaxes(eigNlist, eigVlist, dim):
    validate_variance(eigNlist, "SQaxes")
    _SQaxes = np.array([
            1.0 / np.sqrt(eigNlist[i]) * eigVlist[i]
            for i in range(dim)
            ])
    #_SQaxes = np.transpose(_SQaxes)
    return _SQaxes
def SQaxes_inv(eigNlist, eigVlist, dim):
    validate_variance(eigNlist, "SQaxes_inv")
    SQaxes = np.array([
            np.sqrt(eigNlist[i]) * eigVlist[i]
            for i in range(dim)
            ])
    return SQaxes
def calcq(x, SQaxes):
    return np.dot(SQaxes, x)
def calcUmbInt(const, UIlist, samplepoints, outputname, outputname_xlist, xlistpath,
        comm=None,rank=0,size=1,root=0):
    """Run the test integration serially on root, without MPI communication."""
    if rank != root:
        return
    from scipy.integrate import quad
    beforepoint = samplepoints[0]
    pmflist = np.zeros(len(samplepoints))
    pmf = 0.0
    for i in range(1, len(samplepoints)):
        point = samplepoints[i]
        v = point-beforepoint
        d = np.linalg.norm(v)
        e = v/d
        Deltapmf, _ = quad(lambda x: np.dot(gradUIall(const,UIlist,beforepoint + x*e),e),0.0,d)
        pmf += Deltapmf
        pmflist[i] = pmf
        beforepoint = point
        print("pmf = ",pmf,flush=True)
    writeline = ""
    for n, x_n in enumerate(samplepoints):
        for s in x_n:
            writeline += "%s, "%s
        writeline += "%s\n"%(pmflist[n])
    with open(outputname, "w") as wf:
        wf.write(writeline)
    print("Umbrella Integration is converged: %s is writen"%outputname)
    
    
def gradUIall(const,UIlist, xi, comm=None, rank=0,size=1, root=0):
    """Evaluate all windows serially; legacy MPI arguments are ignored."""
    pbiasall = 0.0
    for UI in UIlist:
        pbiasall += UI.N* UI.Pbias(xi)
    grad = np.zeros(const.dim)
    for UI in UIlist:
        grad += UI.N*UI.Pbias(xi)*UI.gradUmbInt(xi)/pbiasall
    return grad
def cpndtr_app(x):
    """
    apploximated CDF for cupy
    apploximated function of error function by Bhaduri and Jennings
    R.K. Bhaduri, B.K. Jennings: Note on the error function, Amer. J. Phys.
44 (1976), no. 6, 590 - 592
    """
    z = x / np.sqrt(2.0)
    erf = cp.exp(-4.0*z*z/np.pi)*(1.0+(8.0*z*z*z*z/np.pi)*(1.0/3.0-1.0/np.pi))
    erf = cp.sqrt(1.0-erf)
    erfsign = cp.where(x<0.0,-1.0,1.0)
    erf = erfsign*erf
    returnx = 0.5*(1.0+erf)
    return returnx
def CDF_app(x):
    """
    apploximated function of error function
     R.K. Bhaduri, B.K. Jennings: Note on the error function, Amer. J. Phys.
44 (1976), no. 6, 590 - 592
    """
    z = x / np.sqrt(2.0)
    erf = np.exp(-4.0*z*z/np.pi)*(1.0+(8.0*z*z*z*z/np.pi)*(1.0/3.0-1.0/np.pi))
    erf = np.sqrt(1.0-erf)
    if x < 0.0:
        erf *= -1.0
    returnx = 0.5*(1.0+erf)
    return returnx
    

def run_main():
    try:
        main()
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and exc.code in (None, 0):
            raise
        mpi = sys.modules.get("mpi4py.MPI")
        if mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized():
            comm = mpi.COMM_WORLD
            if comm.Get_size() > 1:
                # Peers may already be waiting in a collective operation.
                print("Error on MPI rank %s: %s" % (comm.Get_rank(), exc),
                      file=sys.stderr, flush=True)
                comm.Abort(1)
        raise

if __name__ == "__main__":
    run_main()
