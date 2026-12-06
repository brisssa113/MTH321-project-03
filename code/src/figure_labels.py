"""Conclusion titles and explicit nondimensional labels for final report figures."""
TITLES={
'convergence':'Both spatial orders are two; time orders are two and four',
'bathymetry':'Prescribed routes encounter different independent depth profiles',
'variable_convergence':'Space error is second order; RK4 time error is fourth order',
'variable_stability':'The most dangerous mode grows above each spectral limit',
'phase_energy':'Energy preservation does not prevent accumulated phase lag',
'variable_energy':'Leapfrog preserves its invariant; RK4 dissipates energy',
'interface':'Reflected and transmitted pulses approach the analytic solution',
'goal_bound':'Applicable conditioned bounds contain the measured crossing error',
'waveform':'Onset agreement does not imply waveform agreement',
'joint':'Several width and depth combinations pass the same arrival rule',
'source_ablation':'Signed sources change the fit but do not establish transfer',
'source_profile':'The training objective depends on the imposed source separation',
'model_comparison':'A calibrated route does not guarantee station transfer',
'plan_a_skill':'Temporal skill does not guarantee held-out station skill',
'plan_a_window_sensitivity':'Station scores depend on the evaluation window',
'plan_a_cross':'Source and propagation changes have distinct error contributions',
'plan_a_inverse_grid':'Independent refitting separates inverse-grid effects',
'source_sensitivity_regularization':'A weak prior does not resolve source-model uncertainty',
'inverse_stability_duration':'Available training duration changes the inferred source',
'inverse_stability_multistart':'Independent searches reproduce the best objective basins',
'inverse_stability_constraints':'Source estimates must be checked against imposed constraints',
'inverse_stability_profiles':'Amplitude profiles expose constraint sensitivity',
'inverse_stability_perturbations':'Declared data perturbations give bounded predictive changes',
'source_structure_continuation':'Source-region assumptions do not remove transfer failure',
'source_structure_synthetic':'Matching the generating model restores synthetic transfer',
}
DIMENSIONLESS={'Grid spacing':'Grid spacing [1]','Time step':'Time step [1]',
'RMS error':'RMS error [1]','h':r'$h$ [1]','Discrete L² error':r'Discrete $L_h^2$ error [1]',
'Time':'Time [1]','Step':'Step [1]','Mode amplitude':'Mode amplitude [1]',
'Physical periods':'Physical periods [1]','Phase lag (rad)':'Phase lag [rad]',
'Relative discrete energy change':'Relative discrete energy change [1]'}
def apply(fig,key):
    if key in ('convergence','variable_convergence'):
        refinement_fits(fig)
    if key in TITLES:
        # Keep per-panel station/algorithm labels; place the shared conclusion above.
        fig.suptitle(TITLES[key],fontsize=10,wrap=True)
    if key in ('convergence','variable_convergence','variable_stability','phase_energy','variable_energy','interface'):
        for ax in fig.axes:
            ax.set_xlabel(DIMENSIONLESS.get(ax.get_xlabel(),ax.get_xlabel()))
            ax.set_ylabel(DIMENSIONLESS.get(ax.get_ylabel(),ax.get_ylabel()))
            if key=='interface':ax.set_xlabel('x [1]');ax.set_ylabel('Elevation [1]')

def refinement_fits(fig):
    """Reproduce the manuscript's OLS slopes from every plotted error point."""
    import numpy as np
    from matplotlib.ticker import NullLocator
    for ax in fig.axes:
        for line in list(ax.lines):
            label=line.get_label()
            if label not in ('Leapfrog','RK4'):
                continue
            x=np.asarray(line.get_xdata(),float);y=np.asarray(line.get_ydata(),float)
            if len(x)<3 or np.any(x<=0) or np.any(y<=0):
                raise ValueError('Refinement fits require at least three positive points')
            lx,ly=np.log(x),np.log(y);centered=lx-lx.mean()
            slope=float(centered@(ly-ly.mean())/(centered@centered))
            intercept=float(ly.mean()-slope*lx.mean())
            residual=ly-intercept-slope*lx
            se=float(np.sqrt((residual@residual)/((len(x)-2)*(centered@centered))))
            ax.plot(x,np.exp(intercept+slope*lx),'--',color=line.get_color(),lw=1,
                    label=rf'{label} fit: $p={slope:.6f}\pm{se:.6f}$')
            ticks=np.sort(x)
            ax.set_xticks(ticks,[f'{value:.4g}' for value in ticks])
            ax.xaxis.set_minor_locator(NullLocator())
        ax.legend(fontsize=7)
