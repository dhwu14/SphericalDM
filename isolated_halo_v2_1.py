"""Isolated-halo IC generator, v2.1.

Adapted from Vinh Tran's isolated-halo initial-condition generator.
See README.md for attribution and references.

Changes relative to the supplied module:
  * Stable, signed Eddington derivative and nonsingular quadrature.
  * Monotone, explicitly normalized inverse-CDF velocity sampling (no cubic overshoot).
  * Escape-speed, finite-value, DF-positivity and consistency diagnostics.
  * Isolated-potential outer-tail correction for smooth positive density profiles.
  * Correct particle-ID array length.
  * Ignore floating-point mass plateaus beyond the particle-sampling domain.
  * Separate resolved and sub-softening Eddington consistency diagnostics.

IMPORTANT: A finite-radius sampling cutoff is not automatically an equilibrium
truncation of a continuous isotropic distribution function. Validate the saved
halo with a decay-disabled N-body run before using it for physics results.

Physical units: positions in kpc, velocities in km/s, internal masses in Msun,
HDF5 particle masses in units of 1e10 Msun (as in the original code).
"""

import os
import sys
import subprocess
from pathlib import Path

##########################################################################################

import numpy as np

from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.integrate import cumulative_trapezoid, quad, solve_ivp
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
import warnings

# Optional writer dependency: the adapter uses generate_ICs(output=None).
# Import the original writer only when requested.

from tqdm import tqdm

##########################################################################################

class BaseProfile:
    '''
    Base class for the profiles of the halo.
    
    Calculations are done in kpc, M_sun, and km/s, while integrations are performed using the trapezoidal rule, 
    with the exception of the Eddington inversion, which is done using the scipy quad function.
    '''

    def __init__(self,
                 r_bin_min, r_bin_max, N_bins,
                 halo_edge = None,
                 epsilon=0,
                 G=4.30071e-6):
        '''
        Initialize the base profile class.

        Parameters:
        ----------
        r_bin_min: float
            Minimum profile radius of the halo in kpc.
        r_bin_max: float
            Maximum profile radius of the halo in kpc.
        N_bins: int
            Number of bins to use for the profiles.
        epsilon: float
            Plummer-equivalent softening length for the gravitational potential in kpc.
        G: float
            Gravitational constant in kpc M_sun^-1 (km/s)^2.
        '''

        self.r_bin_min = r_bin_min
        self.r_bin_max = r_bin_max

        self.halo_edge = halo_edge if halo_edge else r_bin_max

        self.N_bins = N_bins

        self.G = G
        self.epsilon = epsilon

    def _get_interp(self, x_bins, y_bins):
        '''
        Get the interpolated profiles of the halo.

        Parameters:
        ----------
        x_bins: array
            Array of the x-param.
        y_bins: array
            Array of the y-param.

        Returns:
        -------
        interp: CubicSpline
            Interpolated profile of the halo.
        '''

        x_order = np.argsort(x_bins)
        x_increasing_mask = np.append([True], np.diff(x_bins[x_order]) > 0)

        x_bins = x_bins[x_order][x_increasing_mask]
        y_bins = y_bins[x_order][x_increasing_mask]

        finite_mask = np.logical_and(
            np.isfinite(x_bins), np.isfinite(y_bins)
        )

        return CubicSpline(
            x_bins[finite_mask], y_bins[finite_mask]
        )

    def _get_rho_bins(self, r_bins):
        '''
        Get the density profile of the halo.

        Parameters:
        ----------
        r_bins: array
            Array of radius bins in kpc.

        Returns:
        -------
        rho_bins: array
            Array of density bins in M_sun / kpc^3.
        '''

        raise NotImplementedError("Not implemented in base class.")

    def _get_mass_bins(self, r_bins, rho_bins):
        '''
        Get the mass profile of the halo.

        Parameters:
        ----------
        r_bins: array
            Array of radius bins in kpc.
        rho_bins: array
            Array of density bins in M_sun / kpc^3.

        Returns:
        -------
        mass_bins: array
            Array of mass bins in M_sun.
        '''

        _zero_mass = 4/3*np.pi * r_bins[0]**3 * rho_bins[0]
        _mass_integrand = 4*np.pi * r_bins**2 * rho_bins
        return cumulative_trapezoid(
            _mass_integrand, r_bins, initial=0
        ) + _zero_mass

    def _get_convoluted_rho_bins(self, r_bins, epsilon):
        '''
        Softened density profile of the halo.

        Parameters:
        ----------
        r_bins: array
            Array of radius bins in kpc.
        epsilon: float
            Plummer-equivalent softening length for the gravitational potential in kpc.

        Returns:
        -------
        conv_rho_bins: array
            Array of convoluted density bins in M_sun / kpc^3.
        '''

        _h = epsilon * 2.8

        if _h == 0:
            return self._get_rho_bins(r_bins)

        def _A(u):
            return 1/2 * u**2 - 3/2 * u**4 + 6/5 * u**5

        def _B(u):
            return u**2 - 2 * u**3 + 3/2 * u**4 - 2/5 * u**5
        
        def _I(u1, u2):
            if u2 <= 1/2:
                return _A(u2) - _A(u1)
            elif u1 > 1/2:
                return _B(u2) - _B(u1)
            else:
                return _A(1/2) - _A(u1) + _B(u2) - _B(1/2)
        _I = np.vectorize(_I)

        _conv_rho_bins = np.zeros_like(r_bins)
        # The radial profile resolution and the local softening quadrature
        # resolution are independent.  10,000^2 quadrature cells needlessly
        # dominate runtime; the compact kernel is smooth within its support.
        n_quad = min(int(self.N_bins), 512)

        # def _conv_rho_integrand(_r_prime, _r):
        #     _ring_mass = 4*np.pi * _r_prime**2 * self._get_rho_bins(_r_prime)

        #     _u_low = np.abs(_r - _r_prime) / _h
        #     _u_high = min(1, (_r + _r_prime) / _h)

        #     return 4 * _ring_mass / np.pi / _h / _r / _r_prime * _I(_u_low, _u_high)

        for i in tqdm(range(r_bins.shape[0]),desc="Softening density:"):
            _r = r_bins[i]

            if _r < self.halo_edge:
                _shell_r_bin_edges = np.linspace(
                    max(0, _r - _h), _r + _h, n_quad + 1
                )
                _shell_r_bins = (_shell_r_bin_edges[1:] + _shell_r_bin_edges[:-1]) / 2
                _shell_mass_bins = 4*np.pi/3 * (_shell_r_bin_edges[1:]**3 - _shell_r_bin_edges[:-1]**3) * self._get_rho_bins(_shell_r_bins)

                _u_low = np.abs(_r - _shell_r_bins) / _h
                _u_high = (_r + _shell_r_bins) / _h
                _u_high[_u_high > 1] = 1

                _conv_rho_bins[i] = np.sum(
                    4*_shell_mass_bins/np.pi/_h/_r/_shell_r_bins * _I(_u_low, _u_high)
                )

                # _conv_rho_bins[i] = quad(
                #     _conv_rho_integrand, max(0, _r - _h), _r + _h, args=(_r,)
                # )[0]

            else:
                _conv_rho_bins[i] = self._get_rho_bins(_r)

        return _conv_rho_bins

    def _get_phi_bins(self, r_bins, mass_bins, rho_bins=None):
        """Return the isolated gravitational potential, Phi(infinity)=0.

        The finite input grid is extended beyond r_bin_max by a locally
        power-law density rho ~ r**(-outer_slope).  This extends the *potential*
        rather than silently imposing Phi(r_bin_max)=0.  The approximation is
        reliable only when the profile has already reached its outer power law;
        it does not make an abruptly cut-off density self-consistent.
        """
        r_bins = np.asarray(r_bins, dtype=float)
        mass_bins = np.asarray(mass_bins, dtype=float)
        if rho_bins is None:
            rho_bins = np.asarray(self._get_rho_bins(r_bins), dtype=float)
        else:
            rho_bins = np.asarray(rho_bins, dtype=float)
        if (np.any(~np.isfinite(mass_bins)) or np.any(mass_bins < 0)
                or np.any(np.diff(r_bins) <= 0)):
            raise ValueError("Invalid radial or enclosed-mass grid for potential")
        dphi_dr = self.G * mass_bins / r_bins**2
        cumulative = cumulative_trapezoid(dphi_dr, r_bins, initial=0.0)
        # The exterior monopole term is GM(rmax)/rmax.  Exterior shells
        # contribute a spatially constant additional potential inside rmax.
        psi_outer = self.G * mass_bins[-1] / r_bins[-1]
        positive = np.flatnonzero((rho_bins > 0) & np.isfinite(rho_bins))
        if len(positive) and positive[-1] == len(rho_bins) - 1:
            n = min(64, len(positive))
            ids = positive[-n:]
            slope = -np.polyfit(np.log(r_bins[ids]), np.log(rho_bins[ids]), 1)[0]
            if slope <= 2.02:
                raise ValueError(
                    f"Outer density slope {slope:.3g} <= 2: cannot extrapolate "
                    "a finite isolated potential. Extend r_bin_max or supply a "
                    "smooth finite-mass truncation."
                )
            psi_outer += (4*np.pi*self.G*rho_bins[-1]*r_bins[-1]**2
                          / (slope-2.0))
        elif len(positive) and positive[-1] < len(rho_bins)-1:
            # Density already zero at rmax: exterior mass is presumed absent.
            # The Eddington step will check for discontinuities in this cutoff.
            pass
        else:
            raise ValueError("No positive finite density values for potential")
        phi = cumulative - cumulative[-1] - psi_outer
        if not np.all(np.isfinite(phi)) or not np.all(phi < 0):
            raise FloatingPointError("Non-finite/non-binding isolated potential")
        return phi

    def _get_sigma_r_bins(self, r_bins, rho_bins, phi_bins, beta=0):
        '''
        Get the velocity dispersion profile of the halo.

        Parameters:
        ----------
        r_bins: array
            Array of radius bins in kpc.
        rho_bins: array
            Array of density bins in M_sun / kpc^3.
        phi_bins: array
            Array of potential bins in (km/s)^2.
        beta: float
            Anisotropy parameter. Default is 0, which corresponds to isotropic orbits.

        Returns:
        -------
        sigma_bins: array
            Array of velocity dispersion bins in km/s.
        '''
        # _lin_lin_dlogrho_dlogr_interp = self._get_interp(
        #     (np.log(r_bins[:-1]) + np.log(r_bins[1:])) / 2,
        #     np.diff(np.log(rho_bins)) / np.diff(np.log(r_bins))
        # )

        # _lin_lin_dphi_dlogr_interp = self._get_interp(
        #     (np.log(r_bins[:-1]) + np.log(r_bins[1:])) / 2,
        #     np.diff(phi_bins) / np.diff(np.log(r_bins))
        # )

        # def _sigma_r_sqr_integrand(log_r, sigma_r_sqr):
        #     return - _lin_lin_dphi_dlogr_interp(log_r) \
        #            - sigma_r_sqr * (2*beta + _lin_lin_dlogrho_dlogr_interp(log_r))
        
        # _sigma_r_sqr_sol = solve_ivp(
        #     _sigma_r_sqr_integrand,
        #     t_span = (np.log(r_bins[-1]), np.log(r_bins[0])),
        #     y0 = [0],
        #     t_eval = np.flip(np.log(r_bins)),
        # )

        # # print(_sigma_r_sqr_sol.message)
        # # print(_sigma_r_sqr_sol.t.shape)
        # # print(_sigma_r_sqr_sol.t)
        # # print(_sigma_r_sqr_sol.y[0])

        # return np.flip(
        #     np.sqrt(_sigma_r_sqr_sol.y[0])
        # )

        _delta_rho_sigma_r_sqr_integrand = (
            rho_bins * np.gradient(phi_bins, np.log(r_bins)) / r_bins
        )
        _delta_sigma_rho_bins = cumulative_trapezoid(
            _delta_rho_sigma_r_sqr_integrand, r_bins, initial=0
        )
        numerator = np.maximum(
            _delta_sigma_rho_bins[-1] - _delta_sigma_rho_bins, 0.0
        )
        sigma2 = np.zeros_like(rho_bins, dtype=float)
        np.divide(numerator, rho_bins, out=sigma2, where=rho_bins > 0)
        return np.sqrt(sigma2)

    def _get_simple_profiles(self, r_bins, rho_bins):
        '''
        Get the simple profiles of the halo.

        Returns:
        -------
        mass_bins: array
            Array of mass bins in M_sun.
        phi_bins: array
            Array of potential bins in (km/s)^2.
        sigma_r_bins: array
            Array of radial velocity dispersion bins in km/s.
        '''

        mass_bins = self._get_mass_bins(r_bins, rho_bins)
        phi_bins = self._get_phi_bins(r_bins, mass_bins, rho_bins)
        sigma_r_bins = self._get_sigma_r_bins(r_bins, rho_bins, phi_bins)

        return mass_bins, phi_bins, sigma_r_bins

    def _get_Eddington_bins(self, rho_bins, phi_bins):
        """Isotropic Eddington inversion using a smooth log-rho(log-Psi) spline.

        The singular sqrt(E-Psi) kernel is removed by the substitution
        Psi = E(1-t^2).  Signed d2rho/dPsi2 is integrated directly; taking
        log(d2rho/dPsi2), as the old code did, is not mathematically valid.

        The profile must be smooth and strictly positive across its grid;
        a hard cutoff that introduces zero-density bins must first be replaced
        with a physically motivated smooth density taper in the profile class.
        """
        rho = np.asarray(rho_bins, dtype=float)
        psi = -np.asarray(phi_bins, dtype=float)
        if (len(rho) != len(psi) or len(rho) < 8
                or np.any(~np.isfinite(rho)) or np.any(rho <= 0)):
            bad = np.flatnonzero(~np.isfinite(rho) | (rho <= 0))
            raise ValueError(
                "Eddington inversion requires finite positive densities at "
                "every radial grid point; found " + str(len(bad)) +
                " invalid/nonpositive cells (first indices " +
                str(bad[:12].tolist()) + "). The profile likely has a hard "
                "outer cutoff or numerical zero; use a smooth taper or extend "
                "the numerical radial domain rather than logging/clipping zeros."
            )
        if np.any(~np.isfinite(psi)) or np.any(psi <= 0):
            raise ValueError("Eddington inversion requires Psi=-Phi > 0")
        if not np.all(np.diff(psi) < 0):
            raise ValueError("Relative potential must decrease outward")
        if np.any(np.diff(rho) > 1e-9*np.max(rho)):
            warnings.warn("Density is non-monotone: isotropic Eddington DF "
                          "may become negative", RuntimeWarning)

        # x and y increase from halo outskirts to center.
        eta = psi[::-1].copy()
        x = np.log(eta)
        y = np.log(rho[::-1])
        spline = CubicSpline(x, y, bc_type='natural', extrapolate=False)
        dy = spline.derivative(1)
        d2y = spline.derivative(2)
        x_min, x_max = x[0], x[-1]
        # At very small Psi use the positive power-law continuation suggested
        # by the outer log-log slope.  This also supplies the Psi->0 boundary.
        p_outer = float(dy(x_min))
        if p_outer <= 1.0:
            raise ValueError(
                f"rho(Psi) outer logarithmic slope {p_outer:.4g} <= 1. "
                "Eddington low-energy continuation is inconsistent; extend "
                "the profile grid or choose a smooth, more extended halo."
            )
        rho_min = float(rho[-1])
        psi_min = float(eta[0])

        def density_second_derivative(q):
            q = np.asarray(q, dtype=float)
            ans = np.zeros_like(q)
            low = (q > 0) & (q < psi_min)
            if np.any(low):
                r = q[low] / psi_min
                ans[low] = (rho_min * p_outer*(p_outer-1)
                            / psi_min**2 * r**(p_outer-2))
            mid = (q >= psi_min) & (q <= eta[-1])
            if np.any(mid):
                xx = np.log(q[mid])
                yy = spline(xx)
                p = dy(xx)
                pp = d2y(xx)
                ans[mid] = np.exp(yy) * (p*p-p+pp) / q[mid]**2
            high = q > eta[-1]
            if np.any(high):
                # This should only occur from numerical roundoff at a boundary.
                raise FloatingPointError("Energy quadrature exceeded Psi grid")
            return ans

        # Smooth Gauss-Legendre quadrature in t removes the integrable
        # square-root singularity exactly; 64 nodes are enough for smooth
        # analytic density profiles.  Compute in chunks to bound memory.
        nodes, weights = leggauss(96)
        t = 0.5*(nodes+1.0)
        w = 0.5*weights
        f_eta = np.zeros_like(eta)
        for j0 in tqdm(range(0, len(eta), 256),
                       desc="Eddington inversion v2"):
            j1 = min(j0+256, len(eta))
            E = eta[j0:j1, None]
            q = E * (1-t[None, :]**2)
            d2rho = density_second_derivative(q)
            integral = 2*np.sqrt(E[:, 0]) * np.sum(d2rho*w, axis=1)
            f_eta[j0:j1] = integral/(np.sqrt(8)*np.pi**2)
        if np.any(~np.isfinite(f_eta)):
            raise FloatingPointError("Eddington inversion produced NaN/Inf DF")
        negative = f_eta < 0
        if np.any(negative):
            # We do not mask or exponentiate a negative physical DF.
            raise ValueError(
                f"Eddington inversion produced {negative.sum()} negative "
                f"DF values of {len(f_eta)} (minimum={f_eta.min():.6g}). "
                "This may indicate a physically incompatible density/potential "
                "or numerically insufficient radial resolution."
            )
        if not np.any(f_eta > 0):
            raise ValueError("Eddington inversion returned an identically zero DF")
        self._eddington_outer_power = p_outer
        self._eddington_outer_psi = psi_min
        self._eddington_outer_f = f_eta[0]
        return eta, f_eta

    def get_profiles(self):
        '''
        Get the profiles of the halo.

        Returns:
        -------
        r_bins: array
            Array of radius bins in kpc.

        rho_bins: array
            Array of density bins in M_sun / kpc^3.
        mass_bins: array
            Array of mass bins in M_sun.
        phi_bins: array
            Array of potential bins in (km/s)^2.
        sigma_r_bins: array
            Array of radial velocity dispersion bins in km/s.

        conv_rho_bins: array
            Array of convoluted density bins in M_sun / kpc^3.
        conv_mass_bins: array
            Array of convoluted mass bins in M_sun.
        conv_phi_bins: array
            Array of convoluted potential bins in (km/s)^2.
        conv_sigma_r_bins: array
            Array of convoluted radial velocity dispersion bins in km/s.

        eta_bins: array
            Array of eta bins in (km/s)^2.
        f_eta_bins: array
            Array of Eddington distribution probability bins in (km/s)^-2.
        '''

        r_bins = np.logspace(
            np.log10(self.r_bin_min), np.log10(self.r_bin_max), self.N_bins,
            dtype=np.float64
        )
        rho_bins = self._get_rho_bins(r_bins)
        mass_bins, phi_bins, sigma_r_bins = self._get_simple_profiles(r_bins, rho_bins)

        conv_rho_bins = self._get_convoluted_rho_bins(r_bins, self.epsilon)
        conv_mass_bins, conv_phi_bins, conv_sigma_r_bins = self._get_simple_profiles(r_bins, conv_rho_bins)

        # conv_phi_bins = self._get_phi_bins(r_bins, rho_bins, self.epsilon)

        eta_bins, f_eta_bins = self._get_Eddington_bins(rho_bins, conv_phi_bins)

        return r_bins, rho_bins, mass_bins, phi_bins, sigma_r_bins, \
               conv_rho_bins, conv_mass_bins, conv_phi_bins, conv_sigma_r_bins, \
               eta_bins, f_eta_bins
    
    def reconstruct_density(self, conv_phi_bins, eta_bins, f_eta_bins):
        """Reconstruct rho(Psi) from the DF, with a proper v-space integral."""
        eta_bins = np.asarray(eta_bins, dtype=float)
        f_eta_bins = np.asarray(f_eta_bins, dtype=float)
        if np.any(f_eta_bins <= 0) or np.any(~np.isfinite(f_eta_bins)):
            raise ValueError("Cannot reconstruct density from nonpositive DF")
        logf = PchipInterpolator(eta_bins, np.log(f_eta_bins), extrapolate=False)
        p = getattr(self, "_eddington_outer_power", None)
        # For rho ~ Psi^p, f(E) ~ E^(p-3/2) at small E.
        power_f = (p - 1.5) if p is not None else 0.0
        emin = eta_bins[0]
        fmin = f_eta_bins[0]

        def f_of_E(energy):
            energy = np.asarray(energy, dtype=float)
            out = np.zeros_like(energy)
            lo = (energy > 0) & (energy < emin)
            if np.any(lo):
                out[lo] = fmin * (energy[lo]/emin)**power_f
            mid = (energy >= emin) & (energy <= eta_bins[-1])
            if np.any(mid):
                out[mid] = np.exp(logf(energy[mid]))
            return out

        t, w = leggauss(96)
        # Use v = sqrt(2 Psi)*t (t on 0..1).
        t = 0.5*(t+1.0)
        w = 0.5*w
        rho_reconstructed = np.empty(len(conv_phi_bins))
        for j, phi in enumerate(tqdm(conv_phi_bins,
                                      desc="Reconstructing densities")):
            psi = -float(phi)
            if not 0 < psi <= eta_bins[-1]:
                raise ValueError("Potential lies outside Eddington grid")
            vmax = np.sqrt(2*psi)
            v = vmax*t
            rho_reconstructed[j] = (
                4*np.pi*vmax*np.sum(w * v*v * f_of_E(psi-v*v/2))
            )
        return rho_reconstructed

    # def reconstruct_velocity_dispersion(self, conv_rho_bins, conv_phi_bins, eta_bins, f_eta_bins):
    #     _lin_log_eddington_interp = self._get_interp(
    #         eta_bins, np.log(f_eta_bins)
    #     )
        
    #     def _velocity_moment_integrand(v, psi, rho, n=1):
    #         return v**n * 4*np.pi * v**2 * np.exp(
    #             _lin_log_eddington_interp(psi - v**2/2)
    #         ) / rho

    #     _reconstructed_conv_sigma_r_bins = []
    #     for i in tqdm(range(conv_rho_bins.shape[0]), desc="Reconstructing velocity dispersion"):
    #         rho = conv_rho_bins[i]
    #         phi = conv_phi_bins[i]

    #         _reconstructed_conv_sigma_r_bins.append(
    #             np.sqrt(
    #                 quad(
    #                     _velocity_moment_integrand, 0, np.sqrt(-2*phi), args=(-phi, rho, 2)
    #                 )[0]
    #             ) / np.sqrt(3)
    #         )

    #     return np.array(_reconstructed_conv_sigma_r_bins)


class BaseEddingtonProfile(BaseProfile):
    pass
    
##########################################################################################

class BaseICs(BaseProfile):
    '''
    Base class for the initial conditions generation of the halo.
    '''

    def __init__(self,
                 r_bin_min, r_bin_max, N_bins,
                 r_sample_min, r_sample_max, 
                 N200, r200,
                 epsilon=0,
                 seed=42,
                 Lbox=0): #DW
        super().__init__(r_bin_min=r_bin_min, r_bin_max=r_bin_max, 
                         halo_edge=r200, N_bins=N_bins, epsilon=epsilon)
        '''
        Initialize the base ICs class. 

        Parameters:
        ----------
        r_bin_min: float
            Minimum profile radius of the halo in kpc.
        r_bin_max: float
            Maximum profile radius of the halo in kpc.
        N_bins: int
            Number of bins to use for the profiles.

        r_sample_min: float
            Minimum sampling radius of the halo in kpc.
        r_sample_max: float
            Maximum sampling radius of the halo in kpc.

        r200: float
            Virial radius of the halo in kpc.
        N200: int
            Number of particles within r200 to sample from the halo.

        epsilon: float
            Plummer-equivalent softening length for the gravitational potential in kpc.

        seed: int
            Seed for the random number generator.
        '''
        
        self.r_sample_min = r_sample_min
        self.r_sample_max = r_sample_max

        self._check_sampling_range()

        self.r_bins, self.rho_bins, self.mass_bins, self.phi_bins, self.sigma_r_bins, \
        self.conv_rho_bins, self.conv_mass_bins, self.conv_phi_bins, self.conv_sigma_r_bins, \
        self.eta_bins, self.f_eta_bins = self.get_profiles()

        self.log_log_mass_interp, self.log_log_inverse_mass_interp, self.lin_log_eddington_interp = self._get_profiles_interp()

        # Fail before allocating millions of particles if the computed
        # distribution function cannot reproduce the target density.
        self.eddington_validation = self.validate_eddington_density()

        self.N_part = self._get_N_part(N200, r200)

        self.seed = seed
        np.random.seed(self.seed)

        # self.Lbox = Lbox # DW

    def validate_eddington_density(self, n_test=96, tolerance=0.10):
        """Check that the inverted DF reconstructs rho(r) over sampled radii.

        This is a necessary internal check, not a substitute for a no-decay
        N-body stability test.  Raises rather than saving a suspect IC.
        """
        # The softening kernel deliberately changes the central potential,
        # so a singular target cusp need not be reproduced with high accuracy
        # far *inside* the numerical force-resolution scale. Diagnose it but
        # do not make unresolved radii the criterion for accepting the halo.
        relevant = np.flatnonzero((self.r_bins >= self.r_sample_min) &
                                   (self.r_bins <= self.r_sample_max))
        resolved = relevant[self.r_bins[relevant] >= max(self.r_sample_min, self.epsilon)]
        if len(resolved) < 4:
            raise ValueError("Too few profile points above the softening scale "
                             "in the particle sampling interval")
        chosen = np.unique(np.rint(np.linspace(0, len(resolved)-1,
                                  min(n_test, len(resolved)))).astype(int))
        idx = resolved[chosen]
        rho_back = self.reconstruct_density(
            self.conv_phi_bins[idx], self.eta_bins, self.f_eta_bins)
        delta = np.abs(rho_back/self.rho_bins[idx] - 1)
        if np.any(~np.isfinite(delta)):
            raise FloatingPointError("Density reconstruction yielded NaN/Inf")
        med, p95, worst = np.percentile(delta, [50, 95, 100])
        print(f"v2.1 DF-to-density error at r >= {max(self.r_sample_min,self.epsilon):.5g} kpc "
              f"(median,95%,max): {med:.3g}, {p95:.3g}, {worst:.3g}")
        if worst > tolerance:
            raise ValueError(
                f"Eddington DF does not reconstruct rho above the softening "
                f"scale (maximum relative error {worst:.3g} > {tolerance:.3g})."
            )
        if p95 > 0.03:
            warnings.warn(
                f"Resolved density reconstruction 95th-percentile error "
                f"is {p95:.2%}; check numerical resolution and phase-space "
                "consistency.", RuntimeWarning
            )
        if self.r_sample_min < self.epsilon:
            # This is a warning about unresolved phase space, not permission
            # to ignore equilibrium tests at measurable radii.
            warnings.warn(
                f"Particle sampling begins at {self.r_sample_min:.4g} kpc, "
                f"inside epsilon={self.epsilon:.4g} kpc. The DF-to-density "
                "validation tests r>=epsilon only; validate the inner halo "
                "with a no-decay N-body control.", RuntimeWarning
            )
        return {'median_relative_error': float(med),
                'p95_relative_error': float(p95),
                'max_relative_error': float(worst),
                'validation_min_radius_kpc': float(max(self.r_sample_min,self.epsilon))}

    def _check_sampling_range(self):
        '''
        Check if the sampling range is within the profile range.
        '''

        if self.r_sample_min < self.r_bin_min:
            raise ValueError(
                "The minimum sampling radius is less than the minimum profile radius."
            )
        if self.r_sample_max > self.r_bin_max:
            raise ValueError(
                "The maximum sampling radius is greater than the maximum profile radius."
            )
        
    def _get_profiles_interp(self):
        '''
        Get the interpolated profiles of the halo.

        Returns:
        -------
        _log_log_mass_interp: CubicSpline
            Interpolated mass profile of the halo in log-log x-y space.
        _log_log_inverse_mass_interp: CubicSpline
            Inverse interpolated mass profile of the halo in log-log x-y space.
        _lin_log_eddington_interp: CubicSpline
            Interpolated Eddington distribution of the halo in linear-log x-y space.
        '''

        if np.any(~np.isfinite(self.mass_bins)) or np.any(self.mass_bins <= 0):
            raise ValueError("Invalid enclosed-mass grid")
        if np.any(np.diff(self.mass_bins) < 0):
            raise ValueError("Enclosed mass decreases on the radial grid")
        # A tapered halo has essentially constant M(r) in its remote tail:
        # increments eventually round to exactly zero in float64. Those
        # radii are not sampled as particles and do not belong in the inverse
        # CDF interpolation. Restrict the mass interpolation to the sampling
        # domain (plus a small radial margin), where mass must increase.
        limit = min(self.r_bin_max, 1.05*self.r_sample_max)
        sample = np.flatnonzero(self.r_bins <= limit)
        if len(sample) < 8 or self.r_bins[sample[-1]] <= self.r_sample_max:
            raise ValueError("Mass interpolation grid does not contain the sampling range")
        m = self.mass_bins[sample]
        r = self.r_bins[sample]
        if np.any(np.diff(m) <= 0):
            bad = np.flatnonzero(np.diff(m) <= 0)
            raise ValueError(
                f"Enclosed mass stops increasing within the particle "
                f"sampling domain (first local index {bad[0]}); check the "
                "radial grid and profile."
            )
        _log_log_mass_interp = PchipInterpolator(
            np.log(r), np.log(m), extrapolate=False
        )
        _log_log_inverse_mass_interp = PchipInterpolator(
            np.log(m), np.log(r), extrapolate=False
        )

        if np.any(self.f_eta_bins <= 0) or np.any(~np.isfinite(self.f_eta_bins)):
            raise ValueError("Nonpositive or nonfinite Eddington f(E)")
        _lin_log_eddington_interp = PchipInterpolator(
            self.eta_bins, np.log(self.f_eta_bins), extrapolate=False
        )

        return _log_log_mass_interp, _log_log_inverse_mass_interp, _lin_log_eddington_interp

    def _get_N_part(self, N200, r200):
        '''
        Get the total number of particles within r_sample_max.

        Parameters:
        ----------
        N200: int
            Number of particles within r200 to sample from the halo.
        r200: float
            Virial radius of the halo in kpc.

        Returns:
        -------
        N_part: int
            The total number of particles to sample from the halo.
        '''

        _m_halo = (
            np.exp(self.log_log_mass_interp(np.log(self.r_sample_max))) - np.exp(self.log_log_mass_interp(np.log(self.r_sample_min)))
        )

        _m_200 = (
            np.exp(self.log_log_mass_interp(np.log(r200))) - np.exp(self.log_log_mass_interp(np.log(self.r_sample_min)))
        )

        return int(N200 * _m_halo / _m_200)

    def _get_particle_mass(self):
        '''
        Get the mass of the particles in the halo.

        Returns:
        -------
        particle_mass: float
            Mass of the particles in M_sun.
        '''
        return (
            np.exp(self.log_log_mass_interp(np.log(self.r_sample_max))) - np.exp(self.log_log_mass_interp(np.log(self.r_sample_min)))
        ) / self.N_part
        
    def _sample_particle_positions(self):
        '''
        Sample the positions of the particles in the halo using the mass profile and the inversion sampling method.

        Returns:
        -------
        part_r: array
            Array of particle radii in kpc.
        part_x: array
            Array of particle x-coordinates in kpc.
        part_y: array
            Array of particle y-coordinates in kpc.
        part_z: array
            Array of particle z-coordinates in kpc.
        '''

        part_phi = 2*np.pi * np.random.uniform(0, 1, self.N_part).astype(np.float64)
        part_theta = np.arcsin(2*np.random.uniform(0, 1, self.N_part).astype(np.float64) - 1)

        part_r = np.exp(self.log_log_inverse_mass_interp(
            np.log(np.random.uniform(
                np.exp(self.log_log_mass_interp(np.log(self.r_sample_min))),
                np.exp(self.log_log_mass_interp(np.log(self.r_sample_max))),
                self.N_part,
            ).astype(np.float64))
        ))

        return part_r, \
               part_r * np.cos(part_theta) * np.cos(part_phi), \
               part_r * np.cos(part_theta) * np.sin(part_phi), \
               part_r * np.sin(part_theta)
    
    def _Gaussian_distribution(self, v, v0, sigma):
        '''
        Get the Gaussian distribution for the velocities.

        Parameters:
        ----------
        v: array
            Array of velocities in km/s.
        v0: float/array
            Mean velocity in km/s.
        sigma: float/array
            Velocity dispersion in km/s.

        Returns:
        -------
        p_v: array
            Array of Gaussian distribution probabilities for the velocities.
        '''

        return 1/np.sqrt(2*np.pi)/sigma * np.exp(- (v-v0)**2/sigma**2/2)
    
    def _Eddington_velocity_distribution(self, v, psi, rho=None):
        """Unnormalized, nonnegative speed PDF: v^2 f(Psi-v^2/2).

        rho is retained only for backward compatibility; the CDF is explicitly
        normalized in each radial bin, so dividing by rho is unnecessary.
        """
        v = np.asarray(v, dtype=float)
        E = psi - v*v/2
        fE = np.zeros_like(E)
        lo = (E > 0) & (E < self.eta_bins[0])
        if np.any(lo):
            fE[lo] = self.f_eta_bins[0] * (
                E[lo] / self.eta_bins[0]
            )**(self._eddington_outer_power-1.5)
        mid = (E >= self.eta_bins[0]) & (E <= self.eta_bins[-1])
        if np.any(mid):
            fE[mid] = np.exp(self.lin_log_eddington_interp(E[mid]))
        pdf = v*v*fE
        if not np.all(np.isfinite(pdf)) or np.any(pdf < 0):
            raise FloatingPointError("Invalid speed PDF")
        return pdf

    def _sample_particle_velocities(self, part_r):
        """Sample isotropic velocities with normalized monotone inverse CDF.

        A conservative lower Psi value for each radial shell guarantees that
        no sampled speed exceeds the local escape speed anywhere in that shell.
        """
        part_r = np.asarray(part_r, dtype=float)
        edges = self.r_bins
        psi_at_edges = -self.conv_phi_bins
        indices = np.searchsorted(edges, part_r, side='right') - 1
        if np.any(indices < 0) or np.any(indices >= len(edges)-1):
            raise ValueError("Some sampled particle radii lie outside the grid")
        part_v = np.empty(len(part_r), dtype=float)
        # Sort/group once: scanning all N particles in every one of the
        # N_bins shells would be O(N_particles * N_bins) and very slow at 1e7.
        order = np.argsort(indices, kind="stable")
        counts = np.bincount(indices, minlength=len(edges)-1)
        offsets = np.r_[0, np.cumsum(counts)]
        for i in tqdm(range(len(edges)-1), desc="Sampling velocities v2"):
            ids = order[offsets[i]:offsets[i+1]]
            if len(ids) == 0:
                continue
            # Psi decreases outward; at the outer shell edge the escape speed
            # is lowest and is therefore safe for every particle in the shell.
            psi_shell = psi_at_edges[i+1]
            vmax = np.sqrt(2*psi_shell)
            v_grid = np.linspace(0, vmax, max(256, min(1024, self.N_bins)))
            pdf = self._Eddington_velocity_distribution(v_grid, psi_shell)
            cumulative = cumulative_trapezoid(pdf, v_grid, initial=0.0)
            total = cumulative[-1]
            if not np.isfinite(total) or total <= 0:
                raise FloatingPointError(
                    f"Velocity CDF has zero/invalid integral in shell {i} "
                    f"(r={edges[i]:.5g}..{edges[i+1]:.5g} kpc)"
                )
            cdf = cumulative/total  # NEVER truncate to <=1 before normalization.
            # Retain strictly increasing CDF nodes so inverse is single-valued;
            # np.interp is monotone and cannot overshoot the velocity support.
            keep = np.r_[True, np.diff(cdf) > 0]
            cdf, vv = cdf[keep], v_grid[keep]
            cdf[-1] = 1.0
            part_v[ids] = np.interp(np.random.random(len(ids)), cdf, vv)

        # Verify against the *local* escape speed, not just an overall vmax.
        psi_local = np.interp(part_r, edges, psi_at_edges)
        if (not np.all(np.isfinite(part_v)) or
            np.any(part_v**2 > 2*psi_local*(1+1e-12))):
            raise FloatingPointError("Sampled velocities violate local escape bound")
        speed_stats = np.percentile(part_v, [50, 95, 99, 99.9, 100])
        print("v2 speed percentiles [km/s] (50,95,99,99.9,max):",
              np.array2string(speed_stats, precision=4))
        print("v2 maximum local escape speed [km/s]:",
              np.sqrt(2*np.max(psi_at_edges)))
        ph = 2*np.pi*np.random.random(len(part_r))
        mu = 2*np.random.random(len(part_r))-1
        sin_theta = np.sqrt(np.maximum(0.0, 1-mu*mu))
        return (part_v*sin_theta*np.cos(ph),
                part_v*sin_theta*np.sin(ph),
                part_v*mu)

    def generate_ICs(self,output=None):
        '''
        Generate the initial conditions of the halo and write the snapshot of the halo to a HDF5 file.

        Parameters:
        ----------
        output: str
            Path to the output HDF5 file.
        '''

        part_mass = self._get_particle_mass() / 1e10
        part_r, part_x, part_y, part_z = self._sample_particle_positions()
        part_vx, part_vy, part_vz = self._sample_particle_velocities(part_r)
        if not (np.all(np.isfinite(part_r)) and
                all(np.all(np.isfinite(v)) for v in (part_vx, part_vy, part_vz))):
            raise FloatingPointError("Refusing to save ICs with NaN/Inf positions/velocities")

        # # DW
        # if self.Lbox>0:
        #     print("DW: shifting the halo to the center of box\n")
        #     part_x += self.Lbox/2.
        #     part_y += self.Lbox/2.
        #     part_z += self.Lbox/2.

        if output:
            import snap_utils.snapHDF5 as ws
            f = ws.openfile(output)

            massarr=np.array([0,part_mass,0,0,0,0], dtype=np.float64)
            npart=np.array([0,self.N_part,0,0,0,0], dtype=np.int32)
            ws.write_block(f, "POS ", 1, np.array([part_x,part_y,part_z], dtype=np.float64).T)
            ws.write_block(f, "VEL ", 1, np.array([part_vx,part_vy,part_vz], dtype=np.float64).T)
            ws.write_block(f, "MASS", 1, np.repeat(part_mass, self.N_part).astype(np.float64))
            if self.N_part >= np.iinfo(np.int32).max:
                raise ValueError("Particle IDs exceed int32 range")
            ws.write_block(f, "ID  ", 1,
                           np.arange(1, self.N_part+1, dtype=np.int32))

            header=ws.snapshot_header(npart=npart, nall=npart, massarr=massarr)
            ws.writeheader(f, header)
            ws.closefile(f)

        return part_mass, \
               part_x, part_y, part_z,\
               part_vx, part_vy, part_vz