"""Numerical workflows for the SIPNNL Studio interface.

SIPy model equations are reimplemented from the recorded equation map. Solvers
and regularization are explicit here; these are not copies of the SIPy GUI.
"""
from __future__ import annotations
import csv
import re
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, lsq_linear, curve_fit
from scipy.signal import savgol_filter
from .data import Spectrum
from .analysis import quality_check
from .vendor import sip_analysis as helpers
from .vendor import sip_models as models


def load_measurements(path, delimiter=",", skip=0, custom=False, resistor_override=None):
    path = Path(path)
    rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines(), delimiter=delimiter))
    markers = [i for i, row in enumerate(rows) if row and row[0].strip() == "***End_Of_Header***"]
    metadata = {}
    if markers and not custom:
        if len(markers) < 2:
            raise ValueError("PSIP export needs two header end markers")
        end = markers[1]
        metadata = {r[0].strip(): r[1].strip() for r in rows[:end] if len(r) > 1}
        header, labels, body = rows[end + 2], rows[end + 1], rows[end + 3:]
        resistor = float(metadata["Current Resistor[Ohms]"])
        acquired = datetime.strptime(metadata["Date"] + " " + metadata["Time"], "%d/%m/%Y %H:%M:%S")
    else:
        header, body, labels = rows[skip], rows[skip + 1:], []
        resistor = 1.0
        acquired = None
        match = re.search(r"(20\d{6})", path.stem)
        if match:
            acquired = datetime.strptime(match[1], "%Y%m%d")
    header = [h.strip() for h in header]
    if resistor_override is not None:resistor=float(resistor_override)
    if not np.isfinite(resistor) or resistor<=0:raise ValueError("Current resistor must be positive in ohms")
    def indices(name):
        return [i for i, h in enumerate(header) if h == name or re.fullmatch(re.escape(name) + r"\.\d+", h)]
    def column(name, default=None):
        return header.index(name) if name in header else default
    fi, li, ti = column("Frequency[Hz]"), column("Loop"), column("TimeStamp[Sec]")
    if fi is None:
        raise ValueError("CSV needs Frequency[Hz]")
    mags, phases, impedances = indices("Magnitude[ratio]"), indices("Phase_Shift[rad]"), indices("Impedance[Ohms]")
    if not phases or not (mags or impedances):
        raise ValueError("CSV needs phase in radians and magnitude ratio or impedance in ohms")
    n_channels = len(phases)
    real_columns,imag_columns=indices("RealCond[S/m]"),indices("ImgCond[S/m]")
    if bool(real_columns)!=bool(imag_columns) or real_columns and (len(real_columns)!=n_channels or len(imag_columns)!=n_channels):
        raise ValueError("Supply matching real and imaginary conductivity columns for every channel")
    if custom and mags and not impedances and resistor_override is None:
        raise ValueError("Custom magnitude-ratio input requires a current-resistor override")
    if mags and len(mags) != n_channels or impedances and len(impedances) != n_channels:
        raise ValueError("Channel counts differ between magnitude, phase, and impedance columns")
    grouped = {}
    for number, row in enumerate(body, 1):
        if not row or not any(v.strip() for v in row):
            continue
        try:
            f = float(row[fi]); loop = int(row[li]) if li is not None else 1
            seconds = float(row[ti]) if ti is not None else 0.0
            stamp_col = column("acquired_at", column("DateTime"))
            stamp = datetime.fromisoformat(row[stamp_col]) if stamp_col is not None else acquired
            if stamp is None:
                raise ValueError("custom CSV needs acquired_at/DateTime or a YYYYMMDD filename")
            for ch in range(n_channels):
                phase = float(row[phases[ch]])
                recorded = float(row[impedances[ch]]) if impedances else np.nan
                magnitude = float(row[mags[ch]]) if mags else recorded / resistor
                channel = row[column("Chan")] if column("Chan") is not None else (
                    labels[phases[ch]].strip() if len(labels) > phases[ch] and labels[phases[ch]].strip() else f"Channel {ch+1}")
                if f <= 0 or magnitude <= 0 or not np.all(np.isfinite([f, magnitude, phase, seconds])):
                    raise ValueError("nonfinite or nonpositive measurement")
                provided=complex(float(row[real_columns[ch]]),float(row[imag_columns[ch]])) if real_columns else None
                if provided is not None and not np.isfinite(provided):raise ValueError("Invalid conductivity")
                amplitude=recorded if custom and impedances else resistor*magnitude
                if not np.isfinite(amplitude) or amplitude<=0:raise ValueError("Invalid impedance")
                grouped.setdefault((channel, loop), []).append((f, amplitude*np.exp(1j*phase), seconds, magnitude, phase, recorded, stamp,provided))
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{path.name}: data row {number}: {exc}") from exc
    result = []
    for (channel, loop), points in grouped.items():
        points.sort(key=lambda p: p[0])
        if len(points) < 4 or np.any(np.diff([p[0] for p in points]) <= 0):
            raise ValueError(f"{channel}, loop {loop}: need at least four unique positive frequencies")
        result.append(Spectrum(path, loop, np.array([p[0] for p in points]), np.array([p[1] for p in points]),
                               points[0][6], np.array([p[2] for p in points]), resistor,
                               np.array([p[3] for p in points]), np.array([p[4] for p in points]),
                               np.array([p[5] for p in points]), channel,
                               np.array([p[7] for p in points]) if points[0][7] is not None else None))
    if not result:
        raise ValueError("No measurements found")
    return result


def prepare(s, low=None, high=None, phase_correction=False):
    mask = np.ones(len(s.frequency_hz), dtype=bool)
    if low is not None: mask &= s.frequency_hz >= low
    if high is not None: mask &= s.frequency_hz <= high
    if mask.sum() < 4: raise ValueError("At least four frequencies must remain")
    phase = s.phase_rad.copy()
    if phase_correction:
        flagged = np.abs(phase) >= 2.5
        phase[flagged] = np.sign(phase[flagged]) * (np.abs(phase[flagged]) - np.pi)
    return replace(s, frequency_hz=s.frequency_hz[mask], impedance_ohm=np.abs(s.impedance_ohm[mask])*np.exp(1j*phase[mask]),
                   phase_rad=phase[mask], elapsed_s=s.elapsed_s[mask], magnitude_ratio=s.magnitude_ratio[mask],
                   impedance_recorded_ohm=s.impedance_recorded_ohm[mask],
                   provided_conductivity_s_m=s.provided_conductivity_s_m[mask] if s.provided_conductivity_s_m is not None and np.array_equal(phase,s.phase_rad) else None)


def noise_score(s):
    def score(x):
        x = np.asarray(x); x = x[x != 0]
        return float(np.mean(100*np.abs(np.diff(x))/np.abs(x[:-1]))) if len(x)>1 else np.inf
    return max(score(s.phase_rad[::-1]), score(s.magnitude_ratio[::-1]))


def calibrate(conductivities_s_m, impedances_ohm):
    x, z = np.asarray(conductivities_s_m, float), np.asarray(impedances_ohm, float)
    if len(x)<2 or np.any(x<=0) or np.any(z<=0) or not np.all(np.isfinite([x,z])):
        raise ValueError("Enter at least two positive conductivity/impedance calibration pairs")
    slope = float(x @ (1/z) / (x @ x))
    return {"k_cm":100*slope, "slope":slope, "conductance":1/z, "predicted":slope*x}


def sigma(s, k_cm):
    if k_cm is None and s.provided_conductivity_s_m is not None:return s.provided_conductivity_s_m
    if k_cm is None or k_cm<=0: raise ValueError("Set a calibrated cell constant k in cm in Geometric Factor")
    return 100/(k_cm*s.impedance_ohm)  # S/m


def remote_fit(s, family="RQ", order=2, automatic=True, kk_first=True):
    qc = quality_check(s)
    mask = np.ones(len(s.frequency_hz), bool)
    if kk_first:
        mask = (s.frequency_hz>=qc.valid_range_hz[0]) & (s.frequency_hz<=qc.valid_range_hz[1])
        # Explicitly exclude flagged points even if they fall inside the band.
        mask &= ~np.isin(s.frequency_hz, qc.outliers)
    f,z=s.frequency_hz[mask],s.impedance_ohm[mask]
    max_order=min(order,len(f)//(5 if family=="HN" else 4))
    if max_order<1 or (not automatic and max_order<order): raise ValueError("Too few usable points for this model order")
    configurations = {
        "RQ": (helpers.generate_initial_guess_sets, helpers.physical_bounds, models.fit_series_cole_cole, helpers.assess_physical_admissibility),
        "Pelton": (helpers.generate_pelton_guess_sets, helpers.pelton_physical_bounds, models.fit_pelton_cole_cole, helpers.assess_pelton_admissibility),
        "HN": (helpers.generate_hn_guess_sets, helpers.hn_physical_bounds, models.fit_series_hn, helpers.assess_hn_admissibility),
    }
    guesses,bounds,fit,physical=configurations[family]
    candidates=[]
    for n in range(1,max_order+1) if automatic else [order]:
        best=None
        for guess in guesses(f,z,n):
            try:
                model=fit(f,z,n,guess,bounds(f,z,n),max_nfev=8000)
                metrics=helpers.evaluate_model_fit(f,z,model)
                valid=physical(model)
                candidate={"model":model,"n":n,"bic":metrics["bic"],"physical":valid,"converged":bool(model.fit_result.success)}
                key=(not candidate["converged"],not valid["is_physical"],metrics["bic"])
                if best is None or key<best[0]: best=(key,candidate)
            except (ValueError, RuntimeError, FloatingPointError): continue
        if best: candidates.append(best[1])
    if not candidates: raise ValueError("All model fits failed")
    pool=[c for c in candidates if c["physical"]["is_physical"] and c["converged"]] or candidates
    minimum=min(c["bic"] for c in pool)
    chosen=min([c for c in pool if c["bic"]<=minimum+2],key=lambda c:c["n"])
    model=chosen["model"]
    grid=np.geomspace(f.min(),f.max(),300)
    components=[]; parameters=[]
    uncertainties={"RQ":helpers.series_parameter_uncertainties,"Pelton":helpers.pelton_parameter_uncertainties,"HN":helpers.hn_parameter_uncertainties}[family](model)
    ordered=sorted(model.elements,key=lambda e: e.tau if family=="RQ" else e.tau_s)
    for i,e in enumerate(ordered):
        if family=="RQ": r,tau,c,beta=e.r,e.tau,e.c,1
        elif family=="Pelton": r,tau,c,beta=model.z_dc*e.chargeability,e.tau_s,e.c,1
        else: r,tau,c,beta=e.r_ohm,e.tau_s,e.alpha,e.beta
        components.append(r/(1+(2j*np.pi*grid*tau)**c)**beta)
        parameters.append({"element":i+1,"R_ohm":r,"tau_s":tau,"c_or_alpha":c,"beta":beta,
                           "standard_errors":uncertainties[i] if uncertainties else None,
                           "peak_in_band":bool(f.min()<=1/(2*np.pi*tau)<=f.max())})
    baseline=model.z_dc*(1-model.total_chargeability) if family=="Pelton" else model.r_inf
    at_bounds={"RQ":helpers.assess_series_bound_proximity,"Pelton":helpers.assess_pelton_bound_proximity,"HN":helpers.assess_hn_bound_proximity}[family](model,bounds(f,z,chosen["n"]))
    return {"frequency":grid,"prediction":model.predict_z(grid),"components":components,"baseline":baseline,
            "fit_frequency":f,"measured":z,"fitted_points":model.predict_z(f),"domain":"impedance",
            "parameters":parameters,"summary":{"family":family,"selected_order":chosen["n"],"bic":chosen["bic"],
            "physical":chosen["physical"],"bounds":at_bounds,"converged":chosen["converged"],
            "candidates":[{k:v for k,v in c.items() if k!="model"} for c in candidates],
            "excluded_frequencies":s.frequency_hz[~mask].tolist()}}


def conductivity_model(f, p, family, dielectric=False):
    base=np.exp(p[0]); w=2*np.pi*np.asarray(f)
    if family=="Halverson–Wait":
        v,rs,ks=p[1],np.exp(p[2]),p[3]
        value=base/(1+1.5*v-9*v/(2+3*v)*(1-1/(1+rs*(1j*w)**ks)))
    else:
        m,tau,c=p[1],np.exp(p[2]),p[3]
        q=(1j*w*tau)**c
        if family=="Pelton conductivity": value=base*(1+m*q/(1+(1-m)*q))
        elif family=="Generalized": value=base*(1+m/(1-m)*(1-1/(1+q)**p[4]))
        elif family=="Cole–Davidson": value=base*(1+m/(1-m)*(1-1/(1+1j*w*tau)**p[3]))
        else: value=base*(1+m/(1-m)*(1-1/(1+q)))
    if dielectric: value=value+1j*w*8.8541878128e-12*np.exp(p[-1])
    return value


def conductivity_fit(s,k_cm,family="Standard",dielectric=False,imag_only=False):
    f=s.frequency_hz; y=sigma(s,k_cm); scale=max(np.max(np.abs(y)),1e-20)
    tau0=1/(2*np.pi*f[np.argmax(y.imag)])
    initial=[np.log(max(y.real.min(),1e-20)),.2,np.log(tau0),.5]
    low=[np.log(scale)-20,1e-8,np.log(1/(2*np.pi*f.max()))-9,.02]
    high=[np.log(scale)+10,.98,np.log(1/(2*np.pi*f.min()))+9,1.0]
    if family=="Halverson–Wait":
        initial[1:]=[.1,0,.2]; low[1:]=[0,-30,.001]; high[1:]=[.99,30,.4]
    if family == "Generalized":
        initial.append(.7);low.append(.02);high.append(1)
    if dielectric: initial.append(np.log(80));low.append(-10);high.append(30)
    def residual(p):
        difference=(conductivity_model(f,p,family,dielectric)-y)/scale
        return difference.imag if imag_only else np.r_[difference.real,difference.imag]
    best=None
    for factor in (.1,1,10):
        start=np.array(initial); start[2]=np.clip(start[2]+np.log(factor),low[2]+1e-6,high[2]-1e-6)
        fit=least_squares(residual,start,bounds=(low,high),max_nfev=10000)
        if best is None or np.sum(fit.fun**2)<np.sum(best.fun**2):best=fit
    p=best.x; grid=np.geomspace(f.min(),f.max(),300)
    dof=len(best.fun)-len(p)
    errors=np.sqrt(np.maximum(0,np.diag(np.linalg.pinv(best.jac.T@best.jac))*np.sum(best.fun**2)/max(dof,1)))
    uncertainty_available=np.linalg.matrix_rank(best.jac)==len(p) and dof>0
    if not uncertainty_available:errors[:]=np.nan
    labels=["sigma_base_S_m","volume_fraction" if family=="Halverson–Wait" else "chargeability_m","rs" if family=="Halverson–Wait" else "tau_s","ks" if family=="Halverson–Wait" else "c"]
    values=p.copy();values[0]=np.exp(p[0]);values[2]=np.exp(p[2]);errors[0]*=values[0];errors[2]*=values[2]
    if family == "Generalized":labels.append("a")
    if family == "Cole–Davidson":labels[3]="a"
    if dielectric:labels.append("epsilon_r");values[-1]=np.exp(p[-1]);errors[-1]*=values[-1]
    parameters=[{"parameter":key,"value":float(v),"standard_error":float(err) if np.isfinite(err) else None} for key,v,err in zip(labels,values,errors)]
    return {"frequency":grid,"prediction":conductivity_model(grid,p,family,dielectric),"components":[],"baseline":values[0],
            "fit_frequency":f,"measured":y,"fitted_points":conductivity_model(f,p,family,dielectric),"domain":"conductivity",
            "parameters":parameters,"summary":{"family":family,"success":bool(best.success),"message":best.message,
            "parameters_at_bound":bool(np.any(np.isclose(p,low,atol=1e-5)) or np.any(np.isclose(p,high,atol=1e-5))),
            "imaginary_only":imag_only,"identifiability_note":"Imaginary-only fits do not independently determine the DC conductivity.",
            "uncertainty_available":bool(uncertainty_available),
            "rmse_S_m":float(np.sqrt(np.mean(np.abs(conductivity_model(f,p,family,dielectric)-y)**2)))}}


def imaginary_fit(s,k_cm,max_terms=2):
    f=s.frequency_hz;y=sigma(s,k_cm);scale=max(np.max(abs(y.imag)),1e-20)
    candidates=[]
    def components(f,p):
        return [np.exp(p[i])*(2j*np.pi*f*np.exp(p[i+1]))**p[i+2]/(1+(2j*np.pi*f*np.exp(p[i+1]))**p[i+2]) for i in range(0,len(p),3)]
    for n in range(1,min(max_terms,len(f)//4)+1):
        lower=np.tile([np.log(scale)-15,np.log(1/(2*np.pi*f.max()))-7,.05],n)
        upper=np.tile([np.log(scale)+10,np.log(1/(2*np.pi*f.min()))+7,1],n)
        best=None
        for shift in (-1,0,1):
            times=np.geomspace(1/(2*np.pi*f.max()),1/(2*np.pi*f.min()),n+2)[1:-1]*np.exp(shift)
            initial=np.array([[np.log(scale*3/n),np.log(t),.6] for t in times]).ravel()
            r=least_squares(lambda p:(sum(components(f,p)).imag-y.imag)/scale,initial,bounds=(lower,upper),max_nfev=8000)
            if best is None or np.sum(r.fun**2)<np.sum(best.fun**2):best=r
        rss=max(float(np.sum(best.fun**2)),1e-300);bic=len(f)*np.log(rss/len(f))+3*n*np.log(len(f))
        candidates.append((n,bic,best))
    if not candidates:raise ValueError("Too few frequencies")
    minimum=min(c[1] for c in candidates);n,bic,best=min((c for c in candidates if c[1]<=minimum+2),key=lambda c:c[0])
    errors=np.sqrt(np.maximum(0,np.diag(np.linalg.pinv(best.jac.T@best.jac))*np.sum(best.fun**2)/max(1,len(f)-3*n)))
    if np.linalg.matrix_rank(best.jac)<len(best.x):errors[:]=np.inf
    parameters=[]
    for i in range(n):
        strength,tau,c=np.exp(best.x[3*i]),np.exp(best.x[3*i+1]),best.x[3*i+2]
        tau_std=tau*errors[3*i+1];peak=1/(2*np.pi*tau)
        parameters.append({"element":i+1,"delta_sigma_S_m":strength,"tau_s":tau,"c":c,"tau_std_s":tau_std if np.isfinite(tau_std) else None,
                           "tau_identifiable":bool(tau_std/tau<=.5 and f.min()<=peak<=f.max())})
    grid=np.geomspace(f.min(),f.max(),300);parts=components(grid,best.x)
    return {"frequency":grid,"prediction":sum(parts),"components":parts,"baseline":0.,"fit_frequency":f,"measured":y,
            "fitted_points":sum(components(f,best.x)),"domain":"imaginary conductivity","parameters":parameters,
            "summary":{"family":"Imaginary conductivity","selected_order":n,"bic":bic,"success":bool(best.success),
                       "candidates":[{"order":c[0],"bic":c[1]} for c in candidates],"note":"DC conductivity and chargeability require an independent baseline."}}


def debye(s,k_cm,count=60,regularization=.1,imag_weight=1.0):
    f=s.frequency_hz; y=sigma(s,k_cm); scale=max(np.max(abs(y)),1e-20)
    tau=np.geomspace(1/(2*np.pi*f.max())/10,1/(2*np.pi*f.min())*10,count)
    kernel=(2j*np.pi*f[:,None]*tau)/(1+2j*np.pi*f[:,None]*tau)
    basis=np.column_stack([np.ones(len(f)),kernel])
    matrix=np.vstack([basis.real,imag_weight*basis.imag])
    target=np.r_[y.real,y.imag*imag_weight]/scale
    smooth=np.column_stack([np.zeros(count-2),np.diff(np.eye(count),n=2,axis=0)])
    result=lsq_linear(np.vstack([matrix,np.sqrt(regularization)*smooth]),np.r_[target,np.zeros(count-2)],bounds=(0,np.inf),tol=1e-10,max_iter=1000)
    coefficients=result.x*scale
    prediction=basis@coefficients
    return {"frequency":f,"prediction":prediction,"measured":y,"tau":tau,"strength":coefficients[1:],
            "sigma0":coefficients[0],"sigma_inf":coefficients.sum(),
            "chargeability":float(coefficients[1:].sum()/coefficients.sum()),
            "success":bool(result.success),"regularization":regularization,"imag_weight":imag_weight,
            "rmse":float(np.sqrt(np.mean(abs(prediction-y)**2)))}


def single_frequency(groups,frequency=1.0,axis="Calendar",quantity="Impedance",k_cm=None):
    rows=[];offset=0.;origin=min(s.acquired_at for group in groups for s in group)
    for group in sorted(groups,key=lambda g:g[0].acquired_at):
        for s in group:
            i=int(np.argmin(abs(np.log(s.frequency_hz/frequency))))
            if not s.frequency_hz.min()<=frequency<=s.frequency_hz.max():continue
            z=s.impedance_ohm[i]
            value={"Impedance":abs(z),"Phase":-np.angle(z)*1000}.get(quantity)
            if quantity in ("Real conductivity","Imaginary conductivity"):
                sig=sigma(s,k_cm)[i];value=sig.real if quantity.startswith("Real") else sig.imag
            seconds=s.elapsed_s[i]
            x=((s.acquired_at-origin).total_seconds()+seconds) if axis=="Calendar" else (offset+seconds if axis=="Stacked" else seconds)
            rows.append({"source":s.source.name,"channel":s.channel,"loop":s.loop,"datetime":(s.acquired_at+timedelta(seconds=float(seconds))).isoformat(),
                         "time_h":float(x/3600),"frequency_hz":float(s.frequency_hz[i]),"value":float(value)})
        offset+=max(float(s.elapsed_s.max()) for s in group)
    return sorted(rows,key=lambda r:r["time_h"])


def trend(x,y,kind="Linear",degree=2,weights=None):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if len(x)<3 or np.ptp(x)==0:raise ValueError("Need at least three points at different times")
    if weights is not None and (len(weights)!=len(x) or np.any(np.asarray(weights)<=0)):raise ValueError("Weights must be positive, one per point")
    if kind=="Savitzky–Golay":
        if len(x)<5:raise ValueError("Smoothing needs at least five points")
        # Resample to uniform time before applying this equally spaced filter.
        grid=np.linspace(x.min(),x.max(),len(x));window=min(7,len(x) if len(x)%2 else len(x)-1)
        return grid,savgol_filter(np.interp(grid,x,y),window,min(degree,window-1))
    grid=np.linspace(x.min(),x.max(),300)
    if kind in ("Linear","Polynomial"):
        n=1 if kind=="Linear" else degree
        if len(x)<=n:raise ValueError("More points than polynomial degree are required")
        fit=np.polynomial.Polynomial.fit(x,y,n,w=weights)
        return grid,fit(grid)
    if kind in ("Power law","Logarithmic") and np.any(x<=0):raise ValueError("Power/log trends require positive time values")
    if kind=="Logarithmic":
        coefficients=np.polyfit(np.log(x),y,1,w=weights);return grid,np.polyval(coefficients,np.log(grid))
    if np.any(y<=0):raise ValueError("Exponential/power trends require positive values")
    xx=np.log(x) if kind=="Power law" else x
    coefficients=np.polyfit(xx,np.log(y),1,w=weights)
    return grid,np.exp(np.polyval(coefficients,np.log(grid) if kind=="Power law" else grid))
