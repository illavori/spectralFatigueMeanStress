# -*- coding: utf-8 -*-
"""Spectral fatigue models used by the IEC numerical evaluation.

Authors: Eguzkiñe Martinez-Puente, Diego Díaz-Salamanca, Iñigo Llavori,
Miguel Muñiz-Calvente, Markel Penalba
Original module created on: 2023-03-07

Moments use angular-frequency weights (2*pi*f)**n with integration over Hz.
Damage rates use the RANGE-based S-N coefficient: N = C*(2*Sa)**(-k).
NB, legacy TB multiplier, component-level TB and DK are included.
Goodman PSD scaling is performed in numerical_evaluation.py; the direct
Goodman integral options are retained within the shared damage functions.
"""
import numpy as np
from scipy import integrate

def per_spectral_mom(f, Pxx, n):
    '''
    Function that calculates the spectral moments
    '''
    # Compute the spectral moments using Simpson's rule
    Mo = np.zeros_like(n, dtype=float)
    for i, ni in enumerate(n):
        integrand = (2 * np.pi * f)**ni * Pxx
        Mo[i] = integrate.simpson(integrand, x=f)
    return Mo

def spectral_moments(f, Pxx):
    '''
    Function that returns the first five spectral moments
    '''
    Mo = per_spectral_mom(f, Pxx, n=[0, 1, 2, 3, 4])
    return Mo

def gamma_func(z):
    '''
    Function that returns the gamma function
    '''
    gamma = integrate.quad(lambda alfa: alfa**(z - 1)
                           * np.exp(-alfa), 0, np.inf)
    return gamma[0]

def Narrowband(k, C, Mo, ZUCF, Sm_cor=None, Sm = 0, Su = 0, gamma = None):
    if Sm_cor == None:
        return ZUCF / C * (2 * np.sqrt(2 * Mo[0]))**k * gamma_func(1 + k / 2)
    elif Sm_cor == 'SWT':
        def integrand(s):
            sar = (s**2 + Sm*s)**(1/2)
            return 2**k * sar**k * s/Mo[0] * np.exp(-s**2/(2*Mo[0]))
        return ZUCF / C * integrate.quad(lambda s: integrand(s), 0, np.inf)[0]
    elif Sm_cor == 'Walker':
        def integrand(s):
            sar = (Sm+s)**(1-gamma)*s**gamma
            return 2**k * sar**k * s/Mo[0] * np.exp(-s**2/(2*Mo[0]))
        return ZUCF / C * integrate.quad(lambda s: integrand(s), 0, np.inf)[0]
    elif Sm_cor == 'Goodman':
        def integrand(s):
            sar = s / (1 - Sm/Su)
            return 2**k * sar**k * s/Mo[0] * np.exp(-s**2/(2*Mo[0]))  
        return ZUCF / C * integrate.quad(lambda s: integrand(s), 0, np.inf)[0]

def Tovo_Benasciutti(Mo, k):
    """Return the conventional TB multiplier applied to NB damage.

    Applying it to nonlinear SWT/Walker-corrected NB damage is an approximation.
    """
    alfa_1 = Mo[1] / np.sqrt(Mo[0] * Mo[2])
    alfa_2 = Mo[2] / np.sqrt(Mo[0] * Mo[4])
    b = ((alfa_1 - alfa_2) * (1.112 * (1 + alfa_1 * alfa_2 - (alfa_1 + alfa_2))
         * np.exp(2.11 * alfa_2) + (alfa_1 - alfa_2))) / (alfa_2 - 1)**2
    rho_TB = (b + (1 - b) * alfa_2**(k - 1))
    return rho_TB

def Tovo_Benasciutti_components(Mo, k, C, Sm_cor=None, Sm=0.0,
                                Su=None, gamma=None, return_components=False):
    """Constant-process-mean TB, correcting LC/NB and RC independently.

    Benasciutti and Tovo (2006), Section 6.2: the damaging LC contribution
    uses Rayleigh scale sqrt(m0) at rate nu0, and RC uses scale alpha2*sqrt(m0)
    at rate nup. For SWT/Walker, changing the RC integration variable gives
    d_RC(m) = alpha2**(k-1) * d_NB(m/alpha2). The physical mean in both
    original component integrals remains Sm. C is RANGE-based, as in Narrowband.
    Retains the TB cycle-distribution and constant-cycle-mean approximations.
    Only nonnegative process means (Sm >= 0) are supported.
    """
    m0, m1, m2, _, m4 = np.asarray(Mo, dtype=float)
    if not (np.all(np.isfinite([m0,m1,m2,m4,k,C,Sm]))
            and m0 > 0 and m2 > 0 and m4 > 0 and k > 0 and C > 0):
        raise ValueError('TB components require finite positive moments, k and C.')
    if Sm < 0:
        raise ValueError('This TB component implementation requires Sm >= 0.')
    if Sm_cor not in (None, 'SWT', 'Walker', 'Goodman'):
        raise ValueError('Unknown mean-stress correction.')
    if Sm_cor == 'Walker' and (gamma is None or not 0 < gamma <= 1):
        raise ValueError('Walker requires 0 < gamma <= 1.')
    if Sm_cor == 'Goodman' and (Su is None or not np.isfinite(Su) or Su <= Sm):
        raise ValueError('Goodman requires finite Su > Sm.')
    a1 = m1 / np.sqrt(m0*m2)
    a2 = m2 / np.sqrt(m0*m4)
    if not 0 < a2 <= 1+1e-12:
        raise ValueError('TB requires 0 < alpha2 <= 1.')
    nu0 = np.sqrt(m2/m0)/(2*np.pi)
    if a2 >= 1-1e-10:
        a2, weight = 1.0, 1.0
    else:
        weight = ((a1-a2)*(1.112*(1+a1*a2-(a1+a2))*np.exp(2.11*a2)
                            +(a1-a2)))/(a2-1)**2
        if not -1e-12 <= weight <= 1+1e-12:
            raise ValueError('TB mixture weight is outside [0,1].')
    kwargs = dict(Sm_cor=Sm_cor, Sm=Sm, Su=Su, gamma=gamma)
    lc = Narrowband(k,C,Mo,nu0,**kwargs)
    if a2 == 1:
        rc = lc
    elif Sm_cor in ('SWT','Walker') and Sm != 0:
        kwargs['Sm'] = Sm/a2
        rc = a2**(k-1)*Narrowband(k,C,Mo,nu0,**kwargs)
    else:
        # Power-law amplitude damage and fixed-mean Goodman scale linearly.
        rc = a2**(k-1)*lc
    damage = weight*lc+(1-weight)*rc
    if return_components:
        return dict(damage=float(damage), LC=float(lc), RC=float(rc),
                    weight=float(weight), alpha2=float(a2), nu0=float(nu0),
                    nup=float(nu0/a2))
    return float(damage)


def Dirlik(Mo, k, C, Sm_cor=None, Sm=0.0, Su=None, gamma=None):
    """
    Dirlik damage rate with optional mean-stress correction:
      - None (or Sm=0): closed form
      - 'SWT': numerical integral with Sar = sqrt(Sa*(Sa+Sm))
      - 'Goodman': numerical integral with Sar = Sa/(1-Sm/Su)
      - 'Walker': numerical integral with Sar = (Sa+Sm)^(1-gamma) * Sa^gamma

    Notes:
      - Walker requires gamma.
      - For Walker, we use Smax = Sm + Sa. If Smax<=0 and (1-gamma) is fractional,
        power is not defined. We clamp Smax to a tiny positive value.
    """
    m0, m1, m2, _, m4 = [float(Mo[i]) for i in range(5)]
    if not (m0 > 0 and m2 > 0 and m4 > 0):
        return 0.0

    sigma = np.sqrt(m0)
    vp    = (1.0/(2.0*np.pi)) * np.sqrt(m4 / m2)           # peak rate
    alfa2 = m2 / np.sqrt(m0 * m4)
    xm    = (m1 / m0) * np.sqrt(m2 / m4)
    D1    = 2.0 * (xm - alfa2**2) / (1.0 + alfa2**2)

    denom = (1.0 - alfa2 - D1 + D1**2)
    if abs(denom) < 1e-15:
        denom = np.sign(denom) * 1e-15
    Rc    = (alfa2 - xm - D1**2) / denom
    D2    = (1.0 - alfa2 - D1 + D1**2) / (1.0 - Rc + 1e-15)
    D3    = 1.0 - D1 - D2
    Q     = 1.25 * (alfa2 - D3 - D2*Rc) / max(abs(D1), 1e-15)

    # ---------- Uncorrected: exact closed form (amplitude-based) ----------
    if (Sm_cor is None) or (Sm == 0.0):
        return float(
            vp * (2.0 * sigma)**k / C * (
                D1 * Q**k * gamma_func(1.0 + k) +
                (np.sqrt(2.0))**k * gamma_func(1.0 + 0.5*k) *
                (D2 * (abs(Rc))**k + D3)
            )
        )

    # ---------- Amplitude pdf p_Sa(s) = (1/σ)[ ... ] with Z = s/σ ----------
    inv_sigma = 1.0 / max(sigma, 1e-30)
    Rc2 = Rc*Rc if abs(Rc) > 1e-15 else 1e-15

    def p_sa(s):
        z = s * inv_sigma
        return inv_sigma * (
            (D1 / Q)          * np.exp(-z / Q) +
            (D2 * z / Rc2)    * np.exp(-(z*z) / (2.0 * Rc2)) +
            (D3 * z)          * np.exp(-0.5 * z*z)
        )

    # mean-stress mapping: Sa -> Sar
    def Sar(s):
        if s <= 0.0:
            return 0.0

        if Sm_cor == 'SWT':
            val = s * (s + Sm)
            return np.sqrt(val) if val > 0.0 else 0.0

        elif Sm_cor == 'Goodman':
            if Su is None:
                raise ValueError("Goodman requires Su.")
            dnm = 1.0 - Sm / float(Su)
            if dnm <= 0.0:
                dnm = 1e-15
            return s / dnm

        elif Sm_cor == 'Walker':
            if gamma is None:
                raise ValueError("Walker requires gamma.")
            Smax = Sm + s  # Smax = Sm + Sa
            # If Smax <= 0 and (1-gamma) is fractional, power is invalid.
            # Clamp to a tiny positive value to avoid NaNs/complex values.
            if Smax <= 0.0:
                Smax = 1e-15
                # Alternative (more conservative / physically strict):
                # return 0.0
            return (Smax ** (1.0 - gamma)) * (s ** gamma)

        else:
            raise ValueError("Sm_cor must be None, 'SWT', 'Goodman', or 'Walker'.")

    # corrected moment E[(2*Sar)^k]
    def integrand_cor(s):
        return (2.0 * Sar(s))**k * p_sa(s)

    E_cor, _ = integrate.quad(integrand_cor, 0.0, np.inf, limit=400,
                              epsrel=1e-8, epsabs=0.0)

    return float(vp * E_cor / C)
