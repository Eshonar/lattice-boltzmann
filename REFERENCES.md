# References / 참고 문헌

Published papers, reports and books this program is based on, or is compared with. The documents in
`docs/` say how each one is used and where the program differs from it.

- Sections 1 to 5 list the sources that the documents, the code or the case files cite. Some of them
  were known to us only through an abstract, a later paper or a reprint of their data; the citing
  document says so where that matters.
- Section 6 lists the original publications of methods that this repository uses or names without a
  citation. They are here to give credit, not because the program follows them in every detail.
- Being listed here does not mean that the authors of a work have reviewed or endorse this program,
  nor that a method is free of patents (see [DISCLAIMER.md](DISCLAIMER.md)).

이 프로그램이 바탕으로 삼았거나 결과를 비교한 논문, 보고서, 책입니다. 각각을 어떻게 썼고 어디가 다른지는 `docs/`의 문서에
있습니다.

- 1~5절은 문서, 코드, 케이스 파일이 인용하는 문헌입니다. 일부는 초록, 뒤에 나온 논문, 또는 다른 곳에 다시 실린 자료로만
  확인했습니다. 그 점이 중요한 곳에는 인용한 문서에 적어 두었습니다.
- 6절은 이 저장소가 인용 없이 이름만 쓰는 방법들의 원 논문입니다. 원저자를 밝히려고 실었으며, 프로그램이 그 논문을 그대로
  따른다는 뜻은 아닙니다.
- 여기에 실렸다고 해서 저자가 이 프로그램을 검토했거나 보증한다는 뜻이 아니고, 그 방법에 특허가 없다는 뜻도 아닙니다
  ([DISCLAIMER.md](DISCLAIMER.md)).

## 1. Collision and compressible model / 충돌과 압축성 모델

- M. Geier, M. Schönherr, A. Pasquali, M. Krafczyk, "The cumulant lattice Boltzmann equation in three
  dimensions: Theory and validation", *Computers & Mathematics with Applications* 70(4), 507–547,
  2015. [doi:10.1016/j.camwa.2015.05.001](https://doi.org/10.1016/j.camwa.2015.05.001)
- F. Renard, Y. Feng, J.-F. Boussuge, P. Sagaut, "Improved compressible hybrid lattice Boltzmann
  method on standard lattice for subsonic and supersonic flows", *Computers & Fluids* 219, 104867,
  2021. [doi:10.1016/j.compfluid.2021.104867](https://doi.org/10.1016/j.compfluid.2021.104867),
  [arXiv:2002.03644](https://arxiv.org/abs/2002.03644)
- G. Wissocq, T. Coratger, G. Farag, S. Zhao, P. Boivin, P. Sagaut, "Restoring the conservativity of
  characteristic-based segregated models: Application to the hybrid lattice Boltzmann method",
  *Physics of Fluids* 34(4), 046102, 2022.
  [doi:10.1063/5.0083377](https://doi.org/10.1063/5.0083377)
- E. F. Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed., Springer, 2009.
  [doi:10.1007/b79761](https://doi.org/10.1007/b79761)

## 2. Turbulence and wall model / 난류와 벽 모델

- P. R. Spalart, S. R. Allmaras, "A one-equation turbulence model for aerodynamic flows",
  *La Recherche Aérospatiale* 1, 5–21, 1994.
- S. R. Allmaras, F. T. Johnson, P. R. Spalart, "Modifications and clarifications for the
  implementation of the Spalart–Allmaras turbulence model", ICCFD7-1902, 2012.
  [paper](https://iccfd.org/iccfd7/assets/pdf/papers/ICCFD7-1902_paper.pdf)
- P. R. Spalart, S. Deck, M. L. Shur, K. D. Squires, M. Kh. Strelets, A. Travin, "A new version of
  detached-eddy simulation, resistant to ambiguous grid densities", *Theoretical and Computational
  Fluid Dynamics* 20(3), 181–195, 2006.
  [doi:10.1007/s00162-006-0015-0](https://doi.org/10.1007/s00162-006-0015-0)
- S. Deck, N. Renard, "Towards an enhanced protection of attached boundary layers in hybrid RANS/LES
  methods", *Journal of Computational Physics* 400, 108970, 2020.
  [doi:10.1016/j.jcp.2019.108970](https://doi.org/10.1016/j.jcp.2019.108970)
- J. J. Wagner, W. K. Anderson, L. Wang, V. N. Vatsa, "A Simple DDES Shielding Technique to Mitigate
  Modeled-Stress Depletion and Promote Rapid RANS-to-LES Transition", AIAA SciTech Forum, 2026.
  [NTRS 20250010849](https://ntrs.nasa.gov/citations/20250010849)
- K. P. Griffin, L. Fu, P. Moin, "Velocity transformation for compressible wall-bounded turbulent
  flows with and without heat transfer", *Proceedings of the National Academy of Sciences* 118(34),
  e2111144118, 2021. [doi:10.1073/pnas.2111144118](https://doi.org/10.1073/pnas.2111144118),
  [arXiv:2108.07397](https://arxiv.org/abs/2108.07397)
- K. P. Griffin, L. Fu, P. Moin, "Near-wall model for compressible turbulent boundary layers based on
  an inverse velocity transformation", *Journal of Fluid Mechanics* 970, A36, 2023.
  [doi:10.1017/jfm.2023.627](https://doi.org/10.1017/jfm.2023.627),
  [arXiv:2307.04958](https://arxiv.org/abs/2307.04958)
- P. S. Iyer, M. R. Malik, "Analysis of the equilibrium wall model for high-speed turbulent flows",
  *Physical Review Fluids* 4(7), 074604, 2019.
  [doi:10.1103/PhysRevFluids.4.074604](https://doi.org/10.1103/PhysRevFluids.4.074604)
- F. R. Menter, "Two-equation eddy-viscosity turbulence models for engineering applications",
  *AIAA Journal* 32(8), 1598–1605, 1994. [doi:10.2514/3.12149](https://doi.org/10.2514/3.12149)
- F. R. Menter, M. Kuntz, R. Langtry, "Ten years of industrial experience with the SST turbulence
  model", in *Turbulence, Heat and Mass Transfer 4*, Begell House, 625–632, 2003.
- P. R. Spalart, C. L. Rumsey, "Effective inflow conditions for turbulence models in aerodynamic
  calculations", *AIAA Journal* 45(10), 2544–2553, 2007.
  [doi:10.2514/1.29373](https://doi.org/10.2514/1.29373)
- M. S. Gritskevich, A. V. Garbaruk, J. Schütze, F. R. Menter, "Development of DDES and IDDES
  formulations for the k-ω shear stress transport model", *Flow, Turbulence and Combustion* 88(3),
  431–449, 2012. [doi:10.1007/s10494-011-9378-4](https://doi.org/10.1007/s10494-011-9378-4)
- Wall models that solve thin-layer equations on a fine line between the wall and the cells
  (`docs/spec/wall_column.md` 9: the wall columns are of this family, but hand their profile back
  to the cells, which these do not):
  - E. Balaras, C. Benocci, U. Piomelli, "Two-layer approximate boundary conditions for large-eddy
    simulations", *AIAA Journal* 34(6), 1111–1119, 1996.
    [doi:10.2514/3.13200](https://doi.org/10.2514/3.13200)
  - M. Wang, P. Moin, "Dynamic wall modeling for large-eddy simulation of complex turbulent flows",
    *Physics of Fluids* 14(7), 2043–2051, 2002.
    [doi:10.1063/1.1476668](https://doi.org/10.1063/1.1476668)
  - S. Kawai, J. Larsson, "Wall-modeling in large eddy simulation: Length scales, grid resolution,
    and accuracy", *Physics of Fluids* 24(1), 015105, 2012.
    [doi:10.1063/1.3678331](https://doi.org/10.1063/1.3678331)
  - G. I. Park, P. Moin, "An improved dynamic non-equilibrium wall-model for large eddy
    simulation", *Physics of Fluids* 26(1), 015108, 2014.
    [doi:10.1063/1.4861069](https://doi.org/10.1063/1.4861069)
  - S. T. Bose, G. I. Park, "Wall-modeled large-eddy simulation for complex turbulent flows",
    *Annual Review of Fluid Mechanics* 50, 535–561, 2018.
    [doi:10.1146/annurev-fluid-122316-045241](https://doi.org/10.1146/annurev-fluid-122316-045241)
  - M. J. Berger, M. J. Aftosmis, "An ODE-based wall model for turbulent flow simulations", 55th AIAA
    Aerospace Sciences Meeting, 2017. [NTRS 20180000808](https://ntrs.nasa.gov/citations/20180000808)
  - A. Kleb, K. J. Fidkowski, J. R. R. A. Martins, "Solving high Reynolds number flows on Cartesian
    cut-cell meshes using an ODE wall function with momentum balance", *Computers & Fluids* 304,
    106882, 2026.
    [doi:10.1016/j.compfluid.2025.106882](https://doi.org/10.1016/j.compfluid.2025.106882)
  - F. Capizzano, "Turbulent wall model for immersed boundary methods", *AIAA Journal* 49(11),
    2367–2381, 2011. (Known to us through papers that cite it.)
  - O. Malaspinas, P. Sagaut, "Wall model for large-eddy simulation based on the lattice Boltzmann
    method", *Journal of Computational Physics* 275, 25–40, 2014. (Known to us through papers that
    cite it.)
  - S. Mozaffari, J. Jacob, P. Sagaut, "Assessment of wall modeling with adverse pressure gradient
    for high Reynolds number separated flows", *Flow, Turbulence and Combustion* 113(4), 923–945,
    2024. [doi:10.1007/s10494-024-00562-2](https://doi.org/10.1007/s10494-024-00562-2)
- NASA Turbulence Modeling Resource, pages on the Spalart–Allmaras model and the validation cases.
  [tmbwg.github.io/turbmodels](https://tmbwg.github.io/turbmodels/)

## 3. Open boundaries / 열린 경계

- A. Najafi-Yazdi, L. Mongeau, "An absorbing boundary condition for the lattice Boltzmann method based
  on the perfectly matched layer", *Computers & Fluids* 68, 203–218, 2012.
  [doi:10.1016/j.compfluid.2012.07.017](https://doi.org/10.1016/j.compfluid.2012.07.017)
  (considered, not implemented / 검토만 하고 쓰지 않음)

## 4. Geometry / 형상 처리

- A. Jacobson, L. Kavan, O. Sorkine-Hornung, "Robust inside-outside segmentation using generalized
  winding numbers", *ACM Transactions on Graphics* 32(4), article 33, 2013.
  [doi:10.1145/2461912.2461916](https://doi.org/10.1145/2461912.2461916)
- G. Barill, N. G. Dickson, R. Schmidt, D. I. W. Levin, A. Jacobson, "Fast winding numbers for soups
  and clouds", *ACM Transactions on Graphics* 37(4), article 43, 2018.
  [doi:10.1145/3197517.3201337](https://doi.org/10.1145/3197517.3201337)
- J. A. Bærentzen, H. Aanæs, "Signed distance computation using the angle weighted pseudonormal",
  *IEEE Transactions on Visualization and Computer Graphics* 11(3), 243–253, 2005.
  [doi:10.1109/TVCG.2005.49](https://doi.org/10.1109/TVCG.2005.49)
- T. Akenine-Möller, "Fast 3D triangle-box overlap testing", *Journal of Graphics Tools* 6(1), 29–33,
  2001. [doi:10.1080/10867651.2001.10487535](https://doi.org/10.1080/10867651.2001.10487535)

## 5. Validation data and comparisons / 검증 자료와 비교 대상

Cavity / 공동 유동

- U. Ghia, K. N. Ghia, C. T. Shin, "High-Re solutions for incompressible flow using the Navier–Stokes
  equations and a multigrid method", *Journal of Computational Physics* 48(3), 387–411, 1982.
  [doi:10.1016/0021-9991(82)90058-4](https://doi.org/10.1016/0021-9991%2882%2990058-4)
- O. Botella, R. Peyret, "Benchmark spectral results on the lid-driven cavity flow", *Computers &
  Fluids* 27(4), 421–433, 1998.
  [doi:10.1016/S0045-7930(98)00002-4](https://doi.org/10.1016/S0045-7930%2898%2900002-4)
- S. Albensoeder, H. C. Kuhlmann, "Accurate three-dimensional lid-driven cavity flow", *Journal of
  Computational Physics* 206(2), 536–558, 2005.
  [doi:10.1016/j.jcp.2004.12.024](https://doi.org/10.1016/j.jcp.2004.12.024)
- C.-H. Bruneau, M. Saad, "The 2D lid-driven cavity problem revisited", *Computers & Fluids* 35(3),
  326–348, 2006.
  [doi:10.1016/j.compfluid.2004.12.004](https://doi.org/10.1016/j.compfluid.2004.12.004)
- A. Povitsky, "Mixing in three-dimensional cavity by moving cavity walls", *Theoretical and
  Computational Fluid Dynamics* 34, 593–617, 2020.
  [doi:10.1007/s00162-020-00535-x](https://doi.org/10.1007/s00162-020-00535-x),
  [arXiv:1807.04896](https://arxiv.org/abs/1807.04896)

Square cylinder and channel / 사각 기둥과 채널

- A. Sohankar, C. Norberg, L. Davidson, "Low-Reynolds-number flow around a square cylinder at
  incidence: study of blockage, onset of vortex shedding and outlet boundary condition",
  *International Journal for Numerical Methods in Fluids* 26(1), 39–56, 1998.
- R. M. Darekar, S. J. Sherwin, "Flow past a square-section cylinder with a wavy stagnation face",
  *Journal of Fluid Mechanics* 426, 263–295, 2001.
  [doi:10.1017/S0022112000002299](https://doi.org/10.1017/S0022112000002299)
- R. B. Dean, "Reynolds number dependence of skin friction and other bulk flow variables in
  two-dimensional rectangular duct flow", *Journal of Fluids Engineering* 100(2), 215–223, 1978.
  [doi:10.1115/1.3448633](https://doi.org/10.1115/1.3448633)

RAE 2822

- P. H. Cook, M. A. McDonald, M. C. P. Firmin, "Aerofoil RAE 2822 – Pressure Distributions, and
  Boundary Layer and Wake Measurements", AGARD AR 138, 1979.
- Z. Belligoli, R. Dwight, G. Eitelberg, "Assessment of a Data Assimilation Technique for Wind Tunnel
  Wall Interference Corrections", AIAA 2019-0939, 2019.
  [doi:10.2514/6.2019-0939](https://doi.org/10.2514/6.2019-0939)
- X. Chen, G. Wang, Z. Ye, "Wind tunnel wall interference correction for transonic airfoils with
  data-reduced ensemble Kalman filter", *Physics of Fluids* 36(10), 105139, 2024.
  [doi:10.1063/5.0228209](https://doi.org/10.1063/5.0228209)
- R. C. Swanson, "Solving Two-Equation Turbulence Models With a Perspective on Solving Transport
  Equations", NASA TM-20210016636, 2021. [NTRS](https://ntrs.nasa.gov/citations/20210016636)
- A. S. Rezaei, M. J. Sobhani, A. Nejat, "Aerodynamic Loads Alteration by Gurney Flap on Supercritical
  Airfoils at Transonic Speeds", 2018. [arXiv:1809.06975](https://arxiv.org/abs/1809.06975)
- M. Righi, "A Gas-Kinetic Scheme For The Simulation Of Compressible Turbulent Flows", 2013.
  [arXiv:1302.2132](https://arxiv.org/abs/1302.2132)

NACA 0012, NACA 4412

- C. L. Ladson, "Effects of independent variation of Mach and Reynolds numbers on the low-speed
  aerodynamic characteristics of the NACA 0012 airfoil section", NASA TM 4074, 1988.
  [NTRS](https://ntrs.nasa.gov/citations/19880019495)
- C. L. Ladson, A. S. Hill, W. G. Johnson Jr., "Pressure distributions from high Reynolds number
  transonic tests of an NACA 0012 airfoil in the Langley 0.3-meter transonic cryogenic tunnel", NASA TM
  100526, 1987. [NTRS](https://ntrs.nasa.gov/citations/19880009181)
- N. Gregory, C. L. O'Reilly, "Low-speed aerodynamic characteristics of NACA 0012 aerofoil section,
  including the effects of upper-surface roughness simulating hoar frost", ARC R&M 3726, 1970.
- I. H. Abbott, A. E. von Doenhoff, *Theory of Wing Sections*, Dover.
- W. J. McCroskey, "A critical assessment of wind tunnel results for the NACA 0012 airfoil", AGARD
  CP-429, 1988 (also NASA TM 100019, 1987).
- D. Coles, A. J. Wadcock, "Flying-hot-wire study of flow past an NACA 4412 airfoil at maximum lift",
  *AIAA Journal* 17(4), 321–329, 1979. [doi:10.2514/3.61127](https://doi.org/10.2514/3.61127)
- A. J. Wadcock, "Structure of the turbulent separated flow around a stalled airfoil", NASA
  CR-152263, 1979. [NTRS](https://ntrs.nasa.gov/citations/19790012839)

A few more sources are named second-hand in [`cases/validation/README.md`](cases/validation/README.md).

## 6. Original publications of methods named in this repository / 이름만 쓰는 방법들의 원 논문

- Hybrid recursive regularization (HRR): J. Jacob, O. Malaspinas, P. Sagaut, "A new hybrid recursive
  regularised Bhatnagar–Gross–Krook collision model for lattice Boltzmann method-based large eddy
  simulation", *Journal of Turbulence* 19(11–12), 1051–1076, 2018.
  [doi:10.1080/14685248.2018.1540879](https://doi.org/10.1080/14685248.2018.1540879)
- Compressible HRR with a separate energy equation: Y. Feng, P. Boivin, J. Jacob, P. Sagaut, "Hybrid
  recursive regularized thermal lattice Boltzmann model for high subsonic compressible flows",
  *Journal of Computational Physics* 394, 82–99, 2019.
  [doi:10.1016/j.jcp.2019.05.031](https://doi.org/10.1016/j.jcp.2019.05.031)
- Distributions stored as deviations from the rest state: P. A. Skordos, "Initial and boundary
  conditions for the lattice Boltzmann method", *Physical Review E* 48(6), 4823–4842, 1993.
  [doi:10.1103/PhysRevE.48.4823](https://doi.org/10.1103/PhysRevE.48.4823)
- AA pattern (one distribution buffer): P. Bailey, J. Myre, S. D. C. Walsh, D. J. Lilja, M. O. Saar,
  "Accelerating lattice Boltzmann fluid flow simulations using graphics processors", *International
  Conference on Parallel Processing*, 550–557, 2009.
  [doi:10.1109/ICPP.2009.38](https://doi.org/10.1109/ICPP.2009.38)
- WALE: F. Nicoud, F. Ducros, "Subgrid-scale stress modelling based on the square of the velocity
  gradient tensor", *Flow, Turbulence and Combustion* 62(3), 183–200, 1999.
  [doi:10.1023/A:1009995426001](https://doi.org/10.1023/A:1009995426001)
- Ducros sensor: F. Ducros, V. Ferrand, F. Nicoud, C. Weber, D. Darracq, C. Gacherieu, T. Poinsot,
  "Large-eddy simulation of the shock/turbulence interaction", *Journal of Computational Physics*
  152(2), 517–549, 1999. [doi:10.1006/jcph.1999.6238](https://doi.org/10.1006/jcph.1999.6238)
- Refluxing on refined grids: M. J. Berger, P. Colella, "Local adaptive mesh refinement for shock
  hydrodynamics", *Journal of Computational Physics* 82(1), 64–84, 1989.
  [doi:10.1016/0021-9991(89)90035-1](https://doi.org/10.1016/0021-9991%2889%2990035-1)
- Perfectly matched layer: J.-P. Berenger, "A perfectly matched layer for the absorption of
  electromagnetic waves", *Journal of Computational Physics* 114(2), 185–200, 1994.
  [doi:10.1006/jcph.1994.1159](https://doi.org/10.1006/jcph.1994.1159)
- Wall elements (surfels) in lattice Boltzmann methods: H. Chen, C. Teixeira, K. Molvig, "Realization
  of fluid boundary conditions via discrete Boltzmann dynamics", *International Journal of Modern
  Physics C* 9(8), 1281–1292, 1998.
  [doi:10.1142/S0129183198001151](https://doi.org/10.1142/S0129183198001151)
- Law of the wall in one formula: D. B. Spalding, "A single formula for the 'law of the wall'",
  *Journal of Applied Mechanics* 28(3), 455–458, 1961.
  [doi:10.1115/1.3641728](https://doi.org/10.1115/1.3641728)
- Velocity transformation of the compressible wall law: E. R. van Driest, "Turbulent boundary layer in
  compressible fluids", *Journal of the Aeronautical Sciences* 18(3), 145–160, 1951.
  [doi:10.2514/8.1895](https://doi.org/10.2514/8.1895)
- Viscosity of a gas against temperature: W. Sutherland, "The viscosity of gases and molecular force",
  *Philosophical Magazine* 36(223), 507–531, 1893.
  [doi:10.1080/14786449308620508](https://doi.org/10.1080/14786449308620508)
- Shock tube test: G. A. Sod, "A survey of several finite difference methods for systems of nonlinear
  hyperbolic conservation laws", *Journal of Computational Physics* 27(1), 1–31, 1978.
  [doi:10.1016/0021-9991(78)90023-2](https://doi.org/10.1016/0021-9991%2878%2990023-2)
