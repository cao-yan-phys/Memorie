# Memorie

Memorie is a perturbative calculator for vacuum nonlinear null gravitational-wave memory modes in an asymptotically flat spacetime.

## Install

```bash
pip install -e .
```

The examples below also use:

- [`SEOBNRv5EHM` and `SEOBNRv5PHM` through `pyseobnr`](https://github.com/AEI-ACR/pyseobnr)
- [`NRHybSur3dq8_CCE` through `gwsurrogate`](https://github.com/sxs-collaboration/gwsurrogate)
- [`TEOBResumS`](https://bitbucket.org/teobresums/teobresums)
- [`FastEMRIWaveforms`](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms)
- [`1PAT1` and `0PASchwarz` through `WaSABI`](https://github.com/BlackHolePerturbationToolkit/WaSABI)
- [`BHPTNRSur1dq1e4` through `BHPTNRSurrogate`](https://github.com/BlackHolePerturbationToolkit/BHPTNRSurrogate)
- [`SuperRad`](https://www.bitbucket.org/weast/superrad)
- [`qnm`](https://github.com/duetosymmetry/qnm)
- [`scri`](https://github.com/moble/scri)

## Functionality

`compute_memory_modes` reconstructs nonlinear null memory modes (see [Favata 2009](https://arxiv.org/abs/0812.0069); [Nichols 2017](https://arxiv.org/abs/1702.03300); [Nichols 2018](https://arxiv.org/abs/1807.08767)) from the supplied strain modes $h_{l,m}(t)=\int d\Omega_2\,h_{ij}\left(\frac{\mathbf{e}^+_{ij}-i\mathbf{e}^\times_{ij}}{2}\right)\,{}_{-2}Y_{l,m}^*(\Theta,\Phi)$ (with $e^+=\mathbf{e}^\Theta \otimes \mathbf{e}^\Theta-\mathbf{e}^\Phi \otimes \mathbf{e}^\Phi$ and $e^\times=\mathbf{e}^\Phi \otimes \mathbf{e}^\Theta+\mathbf{e}^\Theta \otimes \mathbf{e}^\Phi$):

```python
from memorie import compute_memory_modes

memory = compute_memory_modes(
    t,
    oscillatory_modes,
    targets=[(2, 0), (3, 0)],
    lmax=10,
)

hD20 = memory[(2, 0)]["h_displacement"]
hS20 = memory[(2, 0)]["h_spin"]
hCM20 = memory[(2, 0)]["h_cm"]
```

With the default `include_cm=True`, the result contains $h^{\mathrm{D}}_{l,m}$, $h^{\mathrm{S}}_{l,m}$, and $h^{\mathrm{CM}}_{l,m}$ for every requested $(l,m)$ mode.

The calculation uses the supplied strain modes in their given Bondi frame. If a waveform model returns only positive-$m$ modes and the source is known to be reflection symmetric across the $\Theta=\pi/2$ plane, the missing partners may first be constructed with `complete_nonprecessing_modes`, which applies $h_{l,-m}=(-1)^l h_{l,m}^{*}$.

Besides the nonlinear null GW memory, Memorie can also compute the energy, linear-momentum, angular-momentum, and helicity fluxes from the supplied strain modes, together with their cumulative integrals. These are implemented in `compute_poincare_fluxes` and `compute_helicity_flux`.

Additionally, `particle_displacement_memory.py` evaluates the linear displacement memory offset $\Delta h_{l,m}$ from initial and final particle states of a scattering process.

## Examples

We write $\Delta h_{l,m}(t)=h_{l,m}(t)-h_{l,m}(t_0)$. The superscripts $\mathrm{D}$, $\mathrm{S}$, and $\mathrm{CM}$ denote the nonlinear null contributions to the strain associated with displacement, spin, and center-of-mass memory, respectively.

### `SEOBNRv5EHM` Example

```bash
python examples/seobnrv5ehm_circular_memory_demo.py
```

The example reconstructs $h^{\mathrm{D}}_{2,0}$, $h^{\mathrm{S}}_{3,0}$, $h^{\mathrm{D}}_{4,0}$, and $h^{\mathrm{CM}}_{l,m}$ for a nonprecessing, nonspinning, quasicircular compact binary based on the `SEOBNRv5EHM` oscillatory modes. The effective 0PN extrapolations use the PN parameter $x_{\mathrm{eff}}$ inferred from the initial value of $\dot h^{\mathrm D}_{2,0}$.

The default initial PN parameter is $x_0=0.015$, implemented as `omega_start = 0.015**1.5`. Before calculating the CM memory modes, the example sets $h^{\mathrm{D}}_{2,0}(t_0)=h^{\mathrm{D},\mathrm{0PN}}_{2,0}(x_{\mathrm{eff}})$ and $h^{\mathrm{D}}_{4,0}(t_0)=h^{\mathrm{D},\mathrm{0PN}}_{4,0}(x_{\mathrm{eff}})$, with $h^{\mathrm{D},\mathrm{0PN}}_{2,0}(0)=h^{\mathrm{D},\mathrm{0PN}}_{4,0}(0)=0$. The chosen binary mass ratio is $q=2$.

Warning: `SEOBNRv5EHM` does not provide the $h_{3,1}$ mode, so this example adds the 0PN expression for that mode. The truncated calculation uses only input modes entering the 0PN CM memory calculation: $\{h_{2,\pm1},h_{2,\pm2},h_{3,\pm1},h_{3,\pm3},h_{2,0},h_{4,0}\}$.

<p align="center"><img src="examples/output/seobnrv5ehm_circular_memory_q2_omega0.00183712.png?v=e2064eb8978c" width="85%"></p>

The following figure compares effective 0PN and 3.5PN extrapolations. The latter uses the 3.5PN expressions for $h^{\mathrm{D}}_{2,0}(x)$ [[Cunningham et al.]](https://arxiv.org/html/2410.23950v2#S3.SS3) and $\dot{x}$ [[Favata]](https://arxiv.org/pdf/0812.0069#page=14).

<p align="center"><img src="https://raw.githubusercontent.com/cao-yan-phys/Memorie/main/examples/output/seobnrv5ehm_circular_memory_q2_omega0.00183712_h20_effective_prehistory.png?v=16f54b18b349" width="85%"></p>

### `SEOBNRv5EHM` and `NRHybSur3dq8_CCE` Comparison

```bash
python examples/seobnrv5ehm_nrhybsur3dq8_cce_h20_h30_comparison.py
```

This example matches the initial orbital frequency of the `SEOBNRv5EHM` waveform to that inferred from the phase of the `NRHybSur3dq8_CCE` $h_{2,2}$ mode at orbital frequency $M\Omega=0.015^{3/2}$, and compares the changes since $t_0$ in the supplied `NRHybSur3dq8_CCE` $h_{2,0}$ and $h_{3,0}$ modes with the corresponding null memory modes reconstructed from the `SEOBNRv5EHM` oscillatory modes. The additional $h_{2,0}$ plot also includes the null memory mode reconstructed from the `NRHybSur3dq8_CCE` oscillatory modes.

<p align="center"><img src="examples/output/seobnrv5ehm_nrhybsur3dq8_cce_h20_h30_q2_x0.015.png" width="85%"></p>

<p align="center"><img src="https://raw.githubusercontent.com/cao-yan-phys/Memorie/main/examples/output/seobnrv5ehm_nrhybsur3dq8_cce_h20_h30_q2_x0.015_h20_linear.png" width="85%"></p>

The contributions of the final Kerr black hole to the ordinary displacement memory, evaluated with `NRSur3dq8Remnant` through `nrsur3dq8_remnant.py`, are $\Delta h_{2,0}/(\nu M/R)\approx -2.21\times10^{-6}$ and $\Delta h_{3,0}=0$; both are negligible on the scale of this comparison.

The following figure shows the cumulative integrals, starting at $t_0$, of the Poincaré fluxes computed from the supplied strain modes:

<p align="center"><img src="https://raw.githubusercontent.com/cao-yan-phys/Memorie/main/examples/output/seobnrv5ehm_nrhybsur3dq8_cce_h20_h30_q2_x0.015_fluxes.png?v=04ebfedd2e5c" width="85%"></p>

Here $M_{\mathrm{f}}$ is returned by `NRSur3dq8Remnant` and $\mathbf{v}_{\mathrm{f}}$ by `NRSur3dq8BMSRemnant`, with $\gamma_{\mathrm{f}}=(1-|\mathbf{v}_{\mathrm{f}}|^2)^{-1/2}$.

### `SEOBNRv5PHM` Example

```
python examples/seobnrv5phm_sxs_extcce_0008_h20_h30_comparison.py
```

This example compares the `SEOBNRv5PHM` waveform (including null memory modes computed perturbatively) with the [SXS:BBH_ExtCCE:0008](https://data.black-holes.org/waveforms/extcce_catalog.html) Ext-CCE waveform.

<p align="center"><img src="examples/output/seobnrv5phm_sxs_bbh_extcce_0008_h20_h30_q1.png" width="85%"></p>


### `TEOBResumS` Example

```
python examples/teobresums_bbh_bns_bhns_h20_h30_comparison.py
```

The example reconstructs $h^{\mathrm{D}}_{2,0}$ and $h^{\mathrm{S}}_{3,0}$ based on the `TEOBResumS-Giotto` oscillatory modes for nonspinning, circular BBH, BNS, and BH–NS binaries with $m_1=m_2=1.4M_\odot$, using NS quadrupolar tidal deformabilities calculated from the SLy EOS. Each waveform extends from an initial orbital frequency of $100~\mathrm{Hz}$ to its last finite sample.

<p align="center"><img src="https://raw.githubusercontent.com/cao-yan-phys/Memorie/main/examples/output/teobresums_bbh_bns_bhns_h20_h30_m1p4_m1p4_sly_f200.png" width="85%"></p>

### `FastEMRIWaveforms` Examples

```bash
python examples/fastemriwaveforms_emri_h20_h30_demo.py
```

This example uses `FastEMRIWaveforms` to generate 0PA waveforms for equatorial Kerr inspirals with initial eccentricities $e_0=0$ and $e_0=0.8$, mass ratio $q=10^5$, and spin $\chi=0.8$. It reconstructs $h^{\mathrm{D}}_{2,0}$ and $h^{\mathrm{S}}_{3,0}$ from the oscillatory modes with $l\le 10$ and compares the results with effective 0PN extrapolations. The calculation retains only the nonoscillatory ("DC") component of each memory mode. With the default `frequency_source = "geodesic"`, the initial frequency parameter is $x_0=\left[M\Omega_\phi(t_0)\right]^{2/3}$, where $\Omega_\phi$ is the azimuthal fundamental frequency of the Kerr geodesic.

For an eccentric Newtonian binary, [Favata](https://arxiv.org/abs/1108.3121) gives $\left\langle d h^{\mathrm{D},\mathrm{0PN}}_{2,0}/d(t/M)\right\rangle=\frac{256}{7}\sqrt{\frac{\pi}{30}}\frac{\nu^2 M}{R}(M/p)^5(1-e^2)^{3/2}\left(1+\frac{145}{48}e^2+\frac{73}{192}e^4\right)$, where $p$ is the semilatus rectum. The leading spin-memory mode is $\left\langle h^{\mathrm{S},\mathrm{0PN}}_{3,0}(e)\right\rangle=i\frac{16\pi}{25}\sqrt{\frac{30}{7\pi}}\frac{\nu^2 M}{R}(M/p)^{7/2}(1-e^2)^{3/2}\left(1+\frac{7}{8}e^2\right)$. The effective 0PN extrapolation uses $p(e)$ following the [Peters](https://journals.aps.org/pr/abstract/10.1103/PhysRev.136.B1224) evolution from the initial effective value $p_{\mathrm{eff}}$ matched to the $h^{\mathrm{D}}_{2,0}$ DC slope.

<p align="center"><img src="examples/output/fastemriwaveforms_emri_h20_h30_q100000_p0_100_chi0p8.png" width="85%"></p>

The additional `fastemriwaveforms_arxiv_2407_19017_h20_comparison.py` example compares $h^{\mathrm{D}}_{2,0}$ calculated from `FastEMRIWaveforms` (with effective 0PN and 3.5PN extrapolations matched at $(\nu/M)t\approx-1.971\times10^6$) with the result reported in [arXiv:2407.19017](https://arxiv.org/abs/2407.19017).

<p align="center"><img src="examples/output/fastemriwaveforms_arxiv_2407_19017_h20_comparison_q100000_chi0.png" width="85%"></p>

<p align="center"><img src="https://raw.githubusercontent.com/cao-yan-phys/Memorie/main/examples/output/fastemriwaveforms_arxiv_2407_19017_h20_comparison_q100000_chi0_h2_minus2_h20.png" width="85%"></p>

### `WaSABI` Example

```bash
python examples/wasabi_1pat1_h20.py
```

This example compares $\Delta h^{\mathrm{D}}_{2,0}(t)$ reconstructed from the `1PAT1`,  `0PASchwarz` (both with $l\le 5$), `SEOBNRv5EHM`, `BHPTNRSur1dq1e4` and `FastEMRIWaveforms` (with $l\le 10$) oscillatory modes for nonspinning, quasicircular binaries. The effective 3.5PN extrapolation is matched to the `1PAT1` result at $t_0$.

<p align="center"><img src="examples/output/wasabi_1pat1_h20_q10.png" width="85%"></p>



<p align="center"><img src="examples/output/wasabi_1pat1_h20_q10000.png" width="85%"></p>

### `SuperRad` Example

```bash
python examples/superrad_vector_cloud_h20_h30_demo.py
```

The example reconstructs $h^{\mathrm{D}}_{2,0}$ and $h^{\mathrm{S}}_{3,0}$ for a relativistic vector $\lvert1011\rangle$ cloud based on the `SuperRad` oscillatory modes. The calculation retains only the nonoscillatory ("DC") component of the memory waveform. The red dashed curves are quadrupolar approximations matched to the numerical values at $t_{\mathrm{sat}}$ and at the final time. For $t\geq t_{\mathrm{sat}}$, $h^{\mathrm{D}}_{2,0}(t)-h^{\mathrm{D}}_{2,0}(t_{\mathrm{sat}})\propto1-[1+(t-t_{\mathrm{sat}})/\tau_{\mathrm{gw}}]^{-1}$, while $h^{\mathrm{S}}_{3,0}(t)-h^{\mathrm{S}}_{3,0}(t_{\mathrm{sat}})\propto1-[1+(t-t_{\mathrm{sat}})/\tau_{\mathrm{gw}}]^{-2}$.

<p align="center"><img src="examples/output/superrad_vector_1011_h20_h30_alpha0p2_chi0p7.png" width="85%"></p>

### Kerr Axial-Plunge Example

```bash
python examples/kerr_axial_plunge_e1p01_h20_h30_demo.py --input-csv INPUT.csv
```

This example reconstructs the null memory modes $h^{\mathrm{D/S}}_{2,0}$ and $h^{\mathrm{D/S}}_{3,0}$ from the $(2\le l\le 7,m=0)$ linear Teukolsky modes of a test body plunging along the north axis of a Kerr black hole. For the linear modes we choose $h_{l,m}(t=-\infty)=0$. The parameters are $E=1.01$, $\chi=0.999$, and $\nu=10^{-4}$. The figure shows $\Delta h^{\mathrm{linear}}_{l,0}$ in blue, $10^5\Delta(h^{\mathrm{D}}_{l,0}+h^{\mathrm{S}}_{l,0})$ in black, and $10^5\Delta h^{\mathrm{D}}_{l,0}$ as a red dashed curve.

<p align="center"><img src="https://raw.githubusercontent.com/cao-yan-phys/Memorie/main/examples/output/kerr_axial_plunge_e1p01_h20_h30_nu1em04.png" width="85%"></p>

### `qnm` Example

```bash
python examples/qnm_kerr_220_h20_h30_demo.py
```

This example reconstructs $h^{\mathrm{D/S}}_{2,0}$ and $h^{\mathrm{D/S}}_{3,0}$ from the fundamental spin-weighted spheroidal $(l_{\mathrm{s}},m,n)=(2,2,0)$ QNM of a Kerr black hole with spin $\chi=0.7$. Spheroidal-to-spherical mixing preserves $m$, so the input waveform has vanishing $h_{2,0}$ and $h_{3,0}$ modes. For $u=(t-t_0)/M$ and $\omega_{220}=\omega_R+i\omega_I$ with $\omega_I<0$, each of the displayed displacement and spin components is proportional to $1-e^{2\omega_Iu}$. The QNM frequency is evaluated with `qnm`. The plotted memory modes are normalized by $|A_{220}|^2$, with $A_{220}$ denoting the spheroidal-mode amplitude at $t_0$.

<p align="center"><img src="https://raw.githubusercontent.com/cao-yan-phys/Memorie/main/examples/output/qnm_kerr_220_h20_h30_chi0p7.png?v=a87be8487b8f" width="85%"></p>

### Particle Scattering Example

```
python examples/particle_scattering_supertranslation.py
```

The following panels show the supertranslation field $\alpha/M$ from ordinary, null, and total linear displacement memory for a $2 \to 3$ scattering process. The two massive particles have $m_1=m_2=M/2$, initial velocities $\mathbf{v}_{1,2}=\pm(3/5)\mathbf{e}_z$, and identical final velocities $\mathbf{v}'_1=\mathbf{v}'_2=-(9/41)\mathbf{e}_x$; in the final state, a massless particle is emitted along $\mathbf{e}_x$ with energy $9M/40$.

<p align="center"><img src="https://raw.githubusercontent.com/cao-yan-phys/Memorie/main/examples/output/particle_scattering_supertranslation_q1_p0p375.png?v=5c6dc579c3e0" width="100%"></p>

### GW Scattering Example

```bash
python examples/schwarzschild_scattering.py
```

`schwarzschild_scattering` uses linear perturbation theory to compute gravitational-wave scattering by a Schwarzschild black hole with mass $M$. Let $\lim_{r\to\infty}rh=H$. The waveforms $H_{l,m}^-(v)$ and $H_{l,m}^+(u)$ at past and future null infinities are parametrized by the advanced and retarded times $v=t+r_*$ and $u=t-r_*$, respectively, where  $r_*=r + 2M\ln\!\left(\frac{r}{2M}-1\right)$ is the tortoise coordinate, and $(t,r)$ are the Schwarzschild coordinates. This example considers an incident waveform $H_{2,0}(v)$ with displacement memory $\Delta H_{2,0}=H_{2,0}^-(\infty)-H_{2,0}^-(-\infty)$.

<p align="center"><img src="examples/output/schwarzschild_scattering_l2m0.png?v=743281da9755" width="85%"></p>

## The Persistence of Displacement Memory

The effective source of null displacement memory can be modeled by $[r^2T_{ij}(u=t-r,\mathbf{x}=r\mathbf{n})]=\left(\frac{dE_\text{null}}{dud\Omega_\mathbf{n}}\right)_u n_i n_j$, with $|\mathbf{n}|=1$. This describes the null radiation emitted by a point source. Following [Wiseman and Will](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.44.R2945), a solution of the linearized Einstein equations on a flat background takes the following form after TT projection:

$$
h(t,R,\hat{\mathbf{k}})=\sum_{l,m}h_{l,m}(t,R){}_{-2}Y_{lm}(\hat{\mathbf{k}})=\int_{-\infty}^{t-R}\frac{du}{4\pi(t-u)}\int_{\mathbf{n}} \frac{16\pi [r^2T_{ij}(u,\mathbf{x}=r\mathbf{n})]\frac{e_{ij}^+(\hat{\mathbf{k}})-ie_{ij}^\times(\hat{\mathbf{k}})}{2}}{1-\left(\frac{R}{t-u}\right)\mathbf{n}\cdot\hat{\mathbf{k}}}.
$$

(At finite radius, this TT projection does not by itself isolate the radiation field.) It follows that

$$
h_{l,m}(t,R)=\int_{-\infty}^{t-R}du \frac{4}{t-u}\int_{\mathbf{n}} \left(\frac{dE_\text{null}}{dud\Omega_\mathbf{n}}\right)_u F_l(v)Y_{lm}^*(\mathbf{n}),
$$

with $v=\frac{R}{t-u}\in(0,1]$ [since $u=t-r\le t-R$], and

$$
\begin{align}
F_l(v)&=4\pi\sqrt{\frac{(l-2)!}{(l+2)!}}\frac{(1-v^2)^2}{2v^2}\int_{-1}^1dz \frac{P_l(z)}{(1-vz)^3}
\\
&=\frac{2^{l+1}\pi(l!)^2}{(2l+1)!}\sqrt{\frac{(l+1)(l+2)}{(l-1)l}}v^{l-2}{}_2F_1\left(\frac{l-1}{2},\frac{l}{2};l+\frac{3}{2};v^2\right)
,
\end{align}
$$

where $P_l(z)$ denotes the Legendre polynomial of degree $l$. In the null limit, $F_l(1)=4\pi\sqrt{\frac{(l-2)!}{(l+2)!}}$.

Let $U=t-R$. Taking $R\to\infty$ at fixed $U$ gives $v\to1$ and hence

$$
h_{l,m}(t,R)=\frac{16\pi}{R}\sqrt{\frac{(l-2)!}{(l+2)!}}\int_{-\infty}^{U}du\int_{\mathbf{n}} \left(\frac{dE_\text{null}}{dud\Omega_\mathbf{n}}\right)_u Y_{lm}^*(\mathbf{n})\equiv h_{l,m}^\infty(U).
$$

Relative to the null-infinity limit, the integrand for fixed radius $R$ acquires a factor:

$$
\frac{\frac{F_l(v)}{t-u}}{\frac{F_l(1)}{R}}=\frac{(1-v^2)^2}{2v}\int_{-1}^1dz \frac{P_l(z)}{(1-vz)^3}\equiv  \mathcal{A}_l(v),
$$

such that

$$
h_{l,m}(U)=\int_{-\infty}^U du \mathcal{A}_l\left(\frac{1}{1+U/R-u/R}\right) \frac{d h_{l,m}^\infty(u)}{du}.
$$

For fixed $R$ and $t\to \infty$, $v\to \frac{R}{t}\equiv V$, and the finite-radius mode has the late-time asymptotic behavior (assuming that $\frac{d h_{l,m}^\infty(u\ge u_*)}{du}=0$)

$$
h_{l,m}(t,R)\sim \mathcal{A}_l(V)h_{l,m}^\infty(u_*).
$$

See also the related discussion by [Caldwell](https://arxiv.org/abs/2506.20751v1). For $l\le 4$, the explicit expressions are

$$
\begin{aligned}
\mathcal{A}_2(V)&=\frac{V \left(5 V^2-3\right)+3 \left(V^2-1\right)^2 \text{arctanh} V}{2 V^4}\overset{V\to0}{\to}\frac{4}{5}V,
\\
\mathcal{A}_3(V)&=\frac{-8 V^5+25 V^3+15 \left(V^2-1\right)^2 \text{arctanh} V-15 V}{2 V^5}\overset{V\to0}{\to}\frac{4}{7}V^2,
\\
\mathcal{A}_4(V)&=-\frac{81 V^5-190 V^3+15 \left(V^2-7\right) \left(V^2-1\right)^2 \text{arctanh}  V+105 V}{4 V^6} \overset{V\to0}{\to}\frac{8}{21}V^3.
\end{aligned}
$$

Recall that $\mathcal{A}_l(1)=1$.

<div id="forgetting-curve" class="forgetting-curve"></div>
<p align="center"><sub>The forgetting curve</sub></p>

At finite radius, the early-time growth of $h_{l,m}$ is also suppressed relative to its null-infinity counterpart. As a concrete example, consider a quasi-circular binary with $M=m_1+m_2$, $\nu=m_1m_2/M^2$, and $x=(M\Omega)^{2/3}$, where $\Omega$ is the orbital frequency. At leading PN order,

$$
\frac{d h_{2,0}^\infty(u)}{du}=\frac{128}{105}\sqrt{30\pi}\frac{\nu^2}{R}x^5,
$$

while $\frac{dx(u)}{du}=\frac{64}{5}\frac{\nu}{M}x^5$ gives $x(u)=\left[\frac{5M}{256\nu(u_c-u)}\right]^{1/4}$, where $u_c$ is the formal 0PN coalescence time. For $h_{2,0}^\infty(-\infty)=0$, we thus obtain

$$
h_{2,0}(U)=\mathcal{B}\left(\rho\right)h_{2,0}^\infty(U),\quad h_{2,0}^\infty(U)=\frac{2}{21}\sqrt{30\pi}\frac{\nu M}{R}x(U),
$$

with $\rho=\frac{R}{u_c-U}$, and

$$
\mathcal{B}(\rho)=\frac{1}{4}\int_0^\infty dz(1+z)^{-5/4}\mathcal{A}_2\left(\frac{\rho}{\rho+z}\right).
$$

In the null-infinity limit, $\mathcal{B}(\rho\to\infty)\to 1$. At fixed finite $R$, the limit $U\to-\infty$ gives $\rho\to0$ and $\mathcal{B}(\rho)=-\frac{\rho}{5}\ln\rho+\mathcal{O}(\rho)\to0$.

However, for a distant interferometric detector in the wave zone, the memory waveform $h_{l,m}^\infty(U)$ at null infinity gives the complete detector response at leading order in $1/R$, even though $h_{l,m}(t,R)$ eventually fades away.
