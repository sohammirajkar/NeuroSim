"""
pkpd.py

PK/PD utilities for Thanatos NeuroSim.

Features:
- Attempts to fetch compound-target binding data from ChEMBL REST API.
- Simple 1-compartment oral PK model (analytic solution for first-order absorption).
- PD: Hill (Emax) receptor occupancy / effect model using EC50 (from Ki or fallback).
- Map receptor occupancy to local production multiplier for neurotransmitter production.

Behavior: network-safe — if remote fetches fail, the code falls back to synthetic parameter values.
"""

import requests
import math
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"

def fetch_chembl_molecule(compound_name: str) -> Optional[Dict[str,Any]]:
    """Try to find molecule summary from ChEMBL by name. Returns None on failure."""
    try:
        url = f"{CHEMBL_BASE}/molecule?pref_name__icontains={compound_name}"
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json()
        if data.get('page_meta',{}).get('total_count',0) > 0:
            # return first match
            return data['molecules'][0]
    except Exception as e:
        # network / API error
        return None
    return None


def fetch_chembl_activities(mol_chembl_id: str, limit: int = 100) -> Optional[pd.DataFrame]:
    """Fetch activity records for a molecule (molecule_chembl_id)."""
    try:
        url = f"{CHEMBL_BASE}/activity?molecule_chembl_id={mol_chembl_id}&limit={limit}"
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json()
        records = []
        for rec in data.get('activities', []):
            records.append({
                'target_chembl_id': rec.get('target_chembl_id'),
                'pchembl_value': rec.get('pchembl_value'),
                'standard_type': rec.get('standard_type'),
                'standard_value': rec.get('standard_value'),
                'standard_units': rec.get('standard_units')
            })
        if records:
            return pd.DataFrame(records)
    except Exception:
        return None
    return None


# Simple PK model
def one_compartment_oral(D, ka, ke, Vd, times):
    """Analytic concentration-time for one-compartment oral (first-order absorption).
    C(t) = D*ka/(Vd*(ka-ke))*(e^{-ke t} - e^{-ka t})
    D: dose (mass), ka: absorption rate, ke: elimination rate, Vd: volume of distribution
    returns concentrations at times (array)
    """
    times = np.asarray(times)
    if abs(ka - ke) < 1e-9:
        # limiting case where ka ~ ke
        C = (D * ka / Vd) * times * np.exp(-ke*times)
    else:
        C = (D * ka) / (Vd * (ka - ke)) * (np.exp(-ke*times) - np.exp(-ka*times))
    return C


def hill_effect(C, EC50, Emax=1.0, h=1.0):
    """Hill equation: effect or occupancy from concentration C."""
    C = np.asarray(C)
    return Emax * (C**h) / (C**h + EC50**h)


def get_compound_profile(name: str) -> Dict[str,Any]:
    """Try ChEMBL for binding/EC50 info. Fallback to literature-informed defaults for psilocin/ketamine.
    Returns a profile dict with keys: name, mol_id (if found), targets: dict of target->EC50 (uM),
    pk_defaults: dict with ka, ke, Vd, half-life etc.
    """
    profile = {'name': name, 'mol_id': None, 'targets': {}, 'pk': {}}
    mol = fetch_chembl_molecule(name)
    if mol is not None:
        profile['mol_id'] = mol.get('molecule_chembl_id') or mol.get('molecule_chembl_id')
        # try to fetch activities
        if profile['mol_id']:
            df = fetch_chembl_activities(profile['mol_id'], limit=200)
            if df is not None and not df.empty:
                # use pchembl_value if present (pIC50/pKi), convert to uM
                for _, row in df.iterrows():
                    t = row.get('target_chembl_id') or 'unknown'
                    pval = row.get('pchembl_value')
                    stype = (row.get('standard_type') or '').upper()
                    sval = row.get('standard_value')
                    if pval is not None:
                        try:
                            val = 10**(-float(pval))  # in M
                            profile['targets'][t] = val * 1e6  # uM
                        except Exception:
                            pass
                    elif sval is not None:
                        try:
                            # assume nM or uM depending on units
                            units = (row.get('standard_units') or '').lower()
                            v = float(sval)
                            if 'nm' in units:
                                profile['targets'][t] = v / 1000.0
                            elif 'um' in units or 'μm' in units:
                                profile['targets'][t] = v
                            else:
                                profile['targets'][t] = v
                        except Exception:
                            pass
    # Fallback synthetic profiles for psilocin and ketamine
    name_low = name.strip().lower()
    if not profile['targets']:
        if 'psilocin' in name_low or 'psilocybin' in name_low:
            # psilocin acts primarily at 5-HT2A. EC50 ~ 4-10 nM (literature), use 0.005 uM
            profile['targets'] = {'5-HT2A': 0.005}
            # PK defaults (psilocin active metabolite): t1/2 ~ 2-4 h
            profile['pk'] = {'ka': 1.0, 't_half': 3.0, 'Vd': 100.0}  # Vd L, ka 1/hr
        elif 'ketamine' in name_low:
            # ketamine: NMDA antagonist; typical Ki in low micromolar; use 5 uM
            profile['targets'] = {'NMDA': 5.0}
            profile['pk'] = {'ka': 1.0, 't_half': 2.5, 'Vd': 300.0}
        else:
            # generic fallback
            profile['targets'] = {'5-HT2A': 1.0}
            profile['pk'] = {'ka': 1.0, 't_half': 3.0, 'Vd': 200.0}
    # compute ke from half-life if given
    if 't_half' in profile['pk']:
        th = float(profile['pk']['t_half'])
        profile['pk']['ke'] = math.log(2) / th
    else:
        profile['pk']['ke'] = 0.23
    # ensure ka, Vd
    profile['pk'].setdefault('ka', 1.0)
    profile['pk'].setdefault('Vd', 200.0)

    return profile


def concentration_time(profile: Dict[str,Any], dose_mg: float, times_hr: np.ndarray):
    """Compute concentration-time (assume dose in mg and simple conversion to mg->mg/L via Vd).
    Returns concentration in mg/L approximated; PD uses relative units so exact units are flexible.
    """
    pk = profile.get('pk', {})
    ka = float(pk.get('ka', 1.0))
    ke = float(pk.get('ke', 0.23))
    Vd = float(pk.get('Vd', 200.0))
    # treat dose_mg / Vd as initial magnitude scaling
    C = one_compartment_oral(dose_mg, ka, ke, Vd, times_hr)
    return C


def occupancy_time_from_profile(profile: Dict[str,Any], dose_mg: float, times_hr: np.ndarray) -> Dict[str, np.ndarray]:
    """Return occupancy time-series per target in microM units; converts EC50 (uM) to occupancy via Hill.
    If target EC50 missing, use a default.
    """
    C = concentration_time(profile, dose_mg, times_hr)  # in arbitrary concentration units
    # scale C to uM by an arbitrary factor so EC50 units make sense — here we normalize by max(C)
    if C.max() > 0:
        CuM = C / C.max()  # normalized 0-1
    else:
        CuM = C
    occupancies = {}
    for t, ec50 in profile.get('targets', {}).items():
        # if ec50 in uM, but CuM is normalized — we map ec50 to a relative EC50 between 0-1
        rel_ec50 = min(1.0, ec50 / (ec50 + 1.0)) if ec50>0 else 0.5
        occ = hill_effect(CuM, rel_ec50, Emax=1.0, h=1.0)
        occupancies[t] = occ
    return occupancies


# Local test
if __name__ == '__main__':
    for name in ['psilocin', 'ketamine', 'unknown_compound']:
        prof = get_compound_profile(name)
        print('PROFILE', name, prof['targets'], prof['pk'])
        times = np.linspace(0, 24, 49)
        C = concentration_time(prof, dose_mg=10.0, times_hr=times)
        occ = occupancy_time_from_profile(prof, dose_mg=10.0, times_hr=times)
        for k,v in occ.items():
            print(f'  target {k}: occupancy sample {v[:5]}')