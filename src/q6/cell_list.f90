!------------------------------------------------------------------------------!
!  cell_list.f90 — O(N) 3D Linked-Cell Neighbor Lists, Fast Exact LRF Tensor   !
!  Accumulation, and Verlet Buffer Skin Displacement Checking for Q6.          !
!------------------------------------------------------------------------------!
module CELL_LIST
  use SIZES, only: AI
  implicit none
  private

  public :: cell_grid_t
  public :: cell_grid_build, cell_grid_query_bounds, cell_grid_free
  public :: lrf_sym_t, lrf_sym_prepare, lrf_sym_prepare_solute, lrf_sym_free
  public :: lrf_accum_atom, lrf_accum_water_pair, lrf_accum_solute_water_lrf
  public :: lrf_accum_waters_range_simd, lrf_accum_waters_excl_simd
  public :: lrf_accum_atoms_range_simd, lrf_accum_atoms_excl_simd
  public :: lrf_unpack_add
  public :: verlet_check_rebuild

  integer, parameter :: MAX_CELLS_PER_DIM = 128
  integer, parameter :: LRF_SIMD_VL       = 16

  type :: cell_grid_t
    integer :: npts   = 0
    integer :: nx     = 0
    integer :: ny     = 0
    integer :: nz     = 0
    integer :: ncells = 0
    real(8) :: xmin   = 0.0_8
    real(8) :: ymin   = 0.0_8
    real(8) :: zmin   = 0.0_8
    real(8) :: inv_cx = 1.0_8
    real(8) :: inv_cy = 1.0_8
    real(8) :: inv_cz = 1.0_8
    integer, allocatable :: cell_start(:)  ! (0:ncells)
    integer, allocatable :: cell_cnt(:)    ! (0:ncells-1)
    integer, allocatable :: pt_cell(:)     ! (1:npts)
    real(8), allocatable :: px(:)          ! (1:npts) packed in cell order
    real(8), allocatable :: py(:)          ! (1:npts)
    real(8), allocatable :: pz(:)          ! (1:npts)
    integer, allocatable :: pidx(:)        ! (1:npts) original index (iw or ig)
  end type cell_grid_t

  ! Compact 20-component symmetric LRF tensor accumulator per charge group:
  !   1     : phi0
  !   2..4  : phi1(1..3)
  !   5..10 : phi2 unique: xx, xy, xz, yy, yz, zz
  !  11..20 : phi3 unique: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
  type :: lrf_sym_t
    integer :: ncgp = 0
    real(8), allocatable :: sym(:,:)       ! (20, ncgp)
    ! Contiguous SoA active water cache for fast LRF loops
    integer :: nwat_act = 0
    integer, allocatable :: w_iw(:)
    integer, allocatable :: w_ja(:)
    integer, allocatable :: w_cgp(:)
    real(8), allocatable :: wx1(:), wy1(:), wz1(:)
    real(8), allocatable :: wx2(:), wy2(:), wz2(:)
    real(8), allocatable :: wx3(:), wy3(:), wz3(:)
    real(8), allocatable :: wq1(:), wq2(:), wq3(:)
    real(8), allocatable :: wcx(:), wcy(:), wcz(:)
    ! Contiguous SoA active solute-atom cache for fast SIMD LRF loops
    integer :: nsol_act = 0
    real(8), allocatable :: sx(:), sy(:), sz(:), sq(:)
    real(8), allocatable :: srx(:), sry(:), srz(:)
  end type lrf_sym_t

contains

  subroutine cell_grid_free(grid)
    type(cell_grid_t), intent(inout) :: grid
    if (allocated(grid%cell_start)) deallocate(grid%cell_start)
    if (allocated(grid%cell_cnt))   deallocate(grid%cell_cnt)
    if (allocated(grid%pt_cell))    deallocate(grid%pt_cell)
    if (allocated(grid%px))         deallocate(grid%px)
    if (allocated(grid%py))         deallocate(grid%py)
    if (allocated(grid%pz))         deallocate(grid%pz)
    if (allocated(grid%pidx))       deallocate(grid%pidx)
    grid%npts = 0
    grid%ncells = 0
  end subroutine cell_grid_free

  subroutine cell_grid_build(grid, npts, x_in, y_in, z_in, idx_in, cell_len)
    type(cell_grid_t), intent(inout) :: grid
    integer, intent(in)              :: npts
    real(8), intent(in)              :: x_in(npts), y_in(npts), z_in(npts)
    integer, intent(in)              :: idx_in(npts)
    real(8), intent(in)              :: cell_len

    integer :: i, ix, iy, iz, c, ncells, pos
    real(8) :: xmin, xmax, ymin, ymax, zmin, zmax
    real(8) :: cl, cx, cy, cz

    grid%npts = npts
    if (npts <= 0) then
      grid%ncells = 0
      grid%nx = 0; grid%ny = 0; grid%nz = 0
      return
    end if

    xmin = x_in(1); xmax = x_in(1)
    ymin = y_in(1); ymax = y_in(1)
    zmin = z_in(1); zmax = z_in(1)
    do i = 2, npts
      if (x_in(i) < xmin) xmin = x_in(i)
      if (x_in(i) > xmax) xmax = x_in(i)
      if (y_in(i) < ymin) ymin = y_in(i)
      if (y_in(i) > ymax) ymax = y_in(i)
      if (z_in(i) < zmin) zmin = z_in(i)
      if (z_in(i) > zmax) zmax = z_in(i)
    end do

    cl = max(cell_len, 1.0d-3)
    grid%nx = max(1, min(MAX_CELLS_PER_DIM, int((xmax - xmin) / cl) + 1))
    grid%ny = max(1, min(MAX_CELLS_PER_DIM, int((ymax - ymin) / cl) + 1))
    grid%nz = max(1, min(MAX_CELLS_PER_DIM, int((zmax - zmin) / cl) + 1))

    ! Actual cell widths are always >= cl, guaranteeing 27-cell completeness
    cx = max(cl, (xmax - xmin) / real(grid%nx, 8) + 1.0d-6)
    cy = max(cl, (ymax - ymin) / real(grid%ny, 8) + 1.0d-6)
    cz = max(cl, (zmax - zmin) / real(grid%nz, 8) + 1.0d-6)

    grid%xmin   = xmin
    grid%ymin   = ymin
    grid%zmin   = zmin
    grid%inv_cx = 1.0_8 / cx
    grid%inv_cy = 1.0_8 / cy
    grid%inv_cz = 1.0_8 / cz

    ncells = grid%nx * grid%ny * grid%nz
    grid%ncells = ncells

    ! Grow scratch/output arrays only when needed
    if (.not. allocated(grid%cell_start)) then
      allocate(grid%cell_start(0:ncells))
    else if (ubound(grid%cell_start, 1) < ncells) then
      deallocate(grid%cell_start)
      allocate(grid%cell_start(0:ncells))
    end if

    if (.not. allocated(grid%cell_cnt)) then
      allocate(grid%cell_cnt(0:ncells-1))
    else if (ubound(grid%cell_cnt, 1) < ncells - 1) then
      deallocate(grid%cell_cnt)
      allocate(grid%cell_cnt(0:ncells-1))
    end if

    if (.not. allocated(grid%pt_cell)) then
      allocate(grid%pt_cell(npts), grid%px(npts), grid%py(npts), grid%pz(npts), grid%pidx(npts))
    else if (size(grid%pt_cell) < npts) then
      deallocate(grid%pt_cell, grid%px, grid%py, grid%pz, grid%pidx)
      allocate(grid%pt_cell(npts), grid%px(npts), grid%py(npts), grid%pz(npts), grid%pidx(npts))
    end if

    grid%cell_cnt(0:ncells-1) = 0

    do i = 1, npts
      ix = min(grid%nx - 1, max(0, int((x_in(i) - xmin) * grid%inv_cx)))
      iy = min(grid%ny - 1, max(0, int((y_in(i) - ymin) * grid%inv_cy)))
      iz = min(grid%nz - 1, max(0, int((z_in(i) - zmin) * grid%inv_cz)))
      c = ix + grid%nx * (iy + grid%ny * iz)
      grid%pt_cell(i) = c
      grid%cell_cnt(c) = grid%cell_cnt(c) + 1
    end do

    ! Prefix sum -> cell_start(0:ncells)
    grid%cell_start(0) = 1
    do c = 0, ncells - 1
      grid%cell_start(c + 1) = grid%cell_start(c) + grid%cell_cnt(c)
      grid%cell_cnt(c) = grid%cell_start(c)
    end do

    ! Scatter points into contiguous cell order
    do i = 1, npts
      c = grid%pt_cell(i)
      pos = grid%cell_cnt(c)
      grid%cell_cnt(c) = pos + 1
      grid%px(pos)   = x_in(i)
      grid%py(pos)   = y_in(i)
      grid%pz(pos)   = z_in(i)
      grid%pidx(pos) = idx_in(i)
    end do
  end subroutine cell_grid_build

  pure subroutine cell_grid_query_bounds(grid, qx, qy, qz, ix0, ix1, iy0, iy1, iz0, iz1)
    type(cell_grid_t), intent(in) :: grid
    real(8), intent(in)           :: qx, qy, qz
    integer, intent(out)          :: ix0, ix1, iy0, iy1, iz0, iz1
    integer :: ix, iy, iz

    ix = floor((qx - grid%xmin) * grid%inv_cx)
    iy = floor((qy - grid%ymin) * grid%inv_cy)
    iz = floor((qz - grid%zmin) * grid%inv_cz)

    ix0 = max(0, ix - 1); ix1 = min(grid%nx - 1, ix + 1)
    iy0 = max(0, iy - 1); iy1 = min(grid%ny - 1, iy + 1)
    iz0 = max(0, iz - 1); iz1 = min(grid%nz - 1, iz + 1)
  end subroutine cell_grid_query_bounds

  !----------------------------------------------------------------------------
  ! LRF Symmetric Tensor Helpers (exact FP64 arithmetic, 20 unique components)
  !----------------------------------------------------------------------------
  subroutine lrf_sym_free(ws)
    type(lrf_sym_t), intent(inout) :: ws
    if (allocated(ws%sym))   deallocate(ws%sym)
    if (allocated(ws%w_iw))  deallocate(ws%w_iw, ws%w_ja, ws%w_cgp)
    if (allocated(ws%wx1))   deallocate(ws%wx1, ws%wy1, ws%wz1)
    if (allocated(ws%wx2))   deallocate(ws%wx2, ws%wy2, ws%wz2)
    if (allocated(ws%wx3))   deallocate(ws%wx3, ws%wy3, ws%wz3)
    if (allocated(ws%wq1))   deallocate(ws%wq1, ws%wq2, ws%wq3)
    if (allocated(ws%wcx))   deallocate(ws%wcx, ws%wcy, ws%wcz)
    if (allocated(ws%sx))    deallocate(ws%sx, ws%sy, ws%sz, ws%sq)
    if (allocated(ws%srx))   deallocate(ws%srx, ws%sry, ws%srz)
    ws%ncgp = 0
    ws%nwat_act = 0
    ws%nsol_act = 0
  end subroutine lrf_sym_free

  subroutine lrf_sym_prepare_solute(ws, nsol)
    type(lrf_sym_t), intent(inout) :: ws
    integer, intent(in)            :: nsol

    ws%nsol_act = 0
    if (nsol <= 0) return

    if (.not. allocated(ws%sx)) then
      allocate(ws%sx(nsol), ws%sy(nsol), ws%sz(nsol), ws%sq(nsol))
      allocate(ws%srx(nsol), ws%sry(nsol), ws%srz(nsol))
    else if (size(ws%sx) < nsol) then
      deallocate(ws%sx, ws%sy, ws%sz, ws%sq)
      deallocate(ws%srx, ws%sry, ws%srz)
      allocate(ws%sx(nsol), ws%sy(nsol), ws%sz(nsol), ws%sq(nsol))
      allocate(ws%srx(nsol), ws%sry(nsol), ws%srz(nsol))
    end if
  end subroutine lrf_sym_prepare_solute

  subroutine lrf_sym_prepare(ws, ncgp, nwat)
    type(lrf_sym_t), intent(inout) :: ws
    integer, intent(in)            :: ncgp, nwat

    ws%ncgp = ncgp
    if (.not. allocated(ws%sym)) then
      allocate(ws%sym(20, max(1, ncgp)))
    else if (size(ws%sym, 2) < ncgp) then
      deallocate(ws%sym)
      allocate(ws%sym(20, max(1, ncgp)))
    end if
    ws%sym(:, 1:ncgp) = 0.0_8

    if (nwat > 0) then
      if (.not. allocated(ws%w_iw)) then
        allocate(ws%w_iw(nwat), ws%w_ja(nwat), ws%w_cgp(nwat))
        allocate(ws%wx1(nwat), ws%wy1(nwat), ws%wz1(nwat))
        allocate(ws%wx2(nwat), ws%wy2(nwat), ws%wz2(nwat))
        allocate(ws%wx3(nwat), ws%wy3(nwat), ws%wz3(nwat))
        allocate(ws%wq1(nwat), ws%wq2(nwat), ws%wq3(nwat))
        allocate(ws%wcx(nwat), ws%wcy(nwat), ws%wcz(nwat))
      else if (size(ws%w_iw) < nwat) then
        deallocate(ws%w_iw, ws%w_ja, ws%w_cgp)
        deallocate(ws%wx1, ws%wy1, ws%wz1)
        deallocate(ws%wx2, ws%wy2, ws%wz2)
        deallocate(ws%wx3, ws%wy3, ws%wz3)
        deallocate(ws%wq1, ws%wq2, ws%wq3)
        deallocate(ws%wcx, ws%wcy, ws%wcz)
        allocate(ws%w_iw(nwat), ws%w_ja(nwat), ws%w_cgp(nwat))
        allocate(ws%wx1(nwat), ws%wy1(nwat), ws%wz1(nwat))
        allocate(ws%wx2(nwat), ws%wy2(nwat), ws%wz2(nwat))
        allocate(ws%wx3(nwat), ws%wy3(nwat), ws%wz3(nwat))
        allocate(ws%wq1(nwat), ws%wq2(nwat), ws%wq3(nwat))
        allocate(ws%wcx(nwat), ws%wcy(nwat), ws%wcz(nwat))
      end if
    end if
  end subroutine lrf_sym_prepare

  pure subroutine lrf_accum_atom(dx, dy, dz, q, acc)
    real(8), intent(in)    :: dx, dy, dz, q
    real(8), intent(inout) :: acc(20)

    real(8) :: dx2, dy2, dz2, r2, inv_r, inv_r2
    real(8) :: f0, f1, f2, f2_5

    dx2 = dx * dx
    dy2 = dy * dy
    dz2 = dz * dz
    r2  = dx2 + dy2 + dz2

    inv_r  = 1.0_8 / sqrt(r2)
    inv_r2 = inv_r * inv_r
    f0     = q * inv_r * inv_r2
    f1     = 3.0_8 * f0 * inv_r2
    f2     = -f1 * inv_r2
    f2_5   = 5.0_8 * f2

    ! phi0
    acc(1)  = acc(1)  + q * inv_r
    ! phi1
    acc(2)  = acc(2)  - f0 * dx
    acc(3)  = acc(3)  - f0 * dy
    acc(4)  = acc(4)  - f0 * dz
    ! phi2 (xx, xy, xz, yy, yz, zz)
    acc(5)  = acc(5)  + f1 * dx2 - f0
    acc(6)  = acc(6)  + f1 * dx * dy
    acc(7)  = acc(7)  + f1 * dx * dz
    acc(8)  = acc(8)  + f1 * dy2 - f0
    acc(9)  = acc(9)  + f1 * dy * dz
    acc(10) = acc(10) + f1 * dz2 - f0
    ! phi3 (xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz)
    ! Note: f2 * r2 = -f1
    acc(11) = acc(11) + (f2_5 * dx2 + 3.0_8 * f1) * dx
    acc(12) = acc(12) + (f2_5 * dx2 + f1) * dy
    acc(13) = acc(13) + (f2_5 * dx2 + f1) * dz
    acc(14) = acc(14) + (f2_5 * dy2 + f1) * dx
    acc(15) = acc(15) + f2_5 * dx * dy * dz
    acc(16) = acc(16) + (f2_5 * dz2 + f1) * dx
    acc(17) = acc(17) + (f2_5 * dy2 + 3.0_8 * f1) * dy
    acc(18) = acc(18) + (f2_5 * dy2 + f1) * dz
    acc(19) = acc(19) + (f2_5 * dz2 + f1) * dy
    acc(20) = acc(20) + (f2_5 * dz2 + 3.0_8 * f1) * dz
  end subroutine lrf_accum_atom

  ! Accumulate mutual LRF contribution between two 3-atom waters (i and j)
  pure subroutine lrf_accum_water_pair( &
      ix1, iy1, iz1, ix2, iy2, iz2, ix3, iy3, iz3, iq1, iq2, iq3, icx, icy, icz, acc_i, &
      jx1, jy1, jz1, jx2, jy2, jz2, jx3, jy3, jz3, jq1, jq2, jq3, jcx, jcy, jcz, acc_j)
    real(8), intent(in)    :: ix1, iy1, iz1, ix2, iy2, iz2, ix3, iy3, iz3
    real(8), intent(in)    :: iq1, iq2, iq3, icx, icy, icz
    real(8), intent(inout) :: acc_i(20)
    real(8), intent(in)    :: jx1, jy1, jz1, jx2, jy2, jz2, jx3, jy3, jz3
    real(8), intent(in)    :: jq1, jq2, jq3, jcx, jcy, jcz
    real(8), intent(inout) :: acc_j(20)

    call lrf_accum_atom(ix1 - jcx, iy1 - jcy, iz1 - jcz, iq1, acc_j)
    call lrf_accum_atom(ix2 - jcx, iy2 - jcy, iz2 - jcz, iq2, acc_j)
    call lrf_accum_atom(ix3 - jcx, iy3 - jcy, iz3 - jcz, iq3, acc_j)

    call lrf_accum_atom(jx1 - icx, jy1 - icy, jz1 - icz, jq1, acc_i)
    call lrf_accum_atom(jx2 - icx, jy2 - icy, jz2 - icz, jq2, acc_i)
    call lrf_accum_atom(jx3 - icx, jy3 - icy, jz3 - icz, jq3, acc_i)
  end subroutine lrf_accum_water_pair

  ! Accumulate water j's 3 atoms onto solute CG i
  pure subroutine lrf_accum_solute_water_lrf( &
      jx1, jy1, jz1, jx2, jy2, jz2, jx3, jy3, jz3, jq1, jq2, jq3, icx, icy, icz, acc_i)
    real(8), intent(in)    :: jx1, jy1, jz1, jx2, jy2, jz2, jx3, jy3, jz3
    real(8), intent(in)    :: jq1, jq2, jq3, icx, icy, icz
    real(8), intent(inout) :: acc_i(20)

    call lrf_accum_atom(jx1 - icx, jy1 - icy, jz1 - icz, jq1, acc_i)
    call lrf_accum_atom(jx2 - icx, jy2 - icy, jz2 - icz, jq2, acc_i)
    call lrf_accum_atom(jx3 - icx, jy3 - icy, jz3 - icz, jq3, acc_i)
  end subroutine lrf_accum_solute_water_lrf

  !----------------------------------------------------------------------------
  ! One-sided, branch-free SIMD LRF accumulation of 3-atom waters onto a single
  ! target CG center (cx, cy, cz), including all waters k with:
  !   rcut2 < ||(wx1(k), wy1(k), wz1(k)) - (rx, ry, rz)||^2 <= rclrf2.
  ! Uses lane-blocked accumulators v(VL, 20) with zero scalar FP reductions
  ! inside the inner lane loop so -O3 auto-vectorizes without -ffast-math.
  !----------------------------------------------------------------------------
  pure subroutine lrf_accum_waters_range_simd( &
      n, wx1, wy1, wz1, wx2, wy2, wz2, wx3, wy3, wz3, wq1, wq2, wq3, &
      rx, ry, rz, cx, cy, cz, rcut2, rclrf2, acc)
    integer, intent(in)    :: n
    real(8), intent(in)    :: wx1(*), wy1(*), wz1(*)
    real(8), intent(in)    :: wx2(*), wy2(*), wz2(*)
    real(8), intent(in)    :: wx3(*), wy3(*), wz3(*)
    real(8), intent(in)    :: wq1(*), wq2(*), wq3(*)
    real(8), intent(in)    :: rx, ry, rz, cx, cy, cz, rcut2, rclrf2
    real(8), intent(inout) :: acc(20)

    integer, parameter :: VL = LRF_SIMD_VL
    real(8) :: v(VL, 20), m(VL), or2
    real(8) :: dx, dy, dz, dx2, dy2, dz2, r2, inv_r, inv_r2
    real(8) :: f0, f1, f1_2, f2_5, f1_dx, f1_dy, f1_dz, t_dx, t_dy, t_dz, qm
    real(8) :: s1, s2, s3, s4, s5, s6, s7, s8, s9, s10
    real(8) :: s11, s12, s13, s14, s15, s16, s17, s18, s19, s20
    integer :: base, lane, k, n_vec

    if (n <= 0) return
    v = 0.0_8
    n_vec = (n / VL) * VL

    do base = 0, n_vec - VL, VL
      do lane = 1, VL
        k = base + lane
        dx = wx1(k) - rx; dy = wy1(k) - ry; dz = wz1(k) - rz
        or2 = dx * dx + dy * dy + dz * dz
        if (or2 > rcut2 .and. or2 <= rclrf2) then
          m(lane) = 1.0_8
        else
          m(lane) = 0.0_8
        end if
      end do
      if (sum(m) == 0.0_8) cycle

      do lane = 1, VL
        k = base + lane
        ! Atom 1 (O)
        dx = wx1(k) - cx; dy = wy1(k) - cy; dz = wz1(k) - cz
        dx2 = dx * dx; dy2 = dy * dy; dz2 = dz * dz
        r2 = m(lane) * (dx2 + dy2 + dz2) + (1.0_8 - m(lane))
        qm = m(lane) * wq1(k)
        inv_r = 1.0_8 / sqrt(r2); inv_r2 = inv_r * inv_r
        f0 = qm * inv_r * inv_r2; f1 = 3.0_8 * f0 * inv_r2; f1_2 = 2.0_8 * f1
        f2_5 = -5.0_8 * f1 * inv_r2
        f1_dx = f1 * dx; f1_dy = f1 * dy; f1_dz = f1 * dz
        t_dx = f2_5 * dx2 + f1; t_dy = f2_5 * dy2 + f1; t_dz = f2_5 * dz2 + f1
        s1  = qm * inv_r
        s2  = -f0 * dx; s3 = -f0 * dy; s4 = -f0 * dz
        s5  = f1_dx * dx - f0; s6 = f1_dx * dy; s7 = f1_dx * dz
        s8  = f1_dy * dy - f0; s9 = f1_dy * dz; s10 = f1_dz * dz - f0
        s11 = (t_dx + f1_2) * dx; s12 = t_dx * dy; s13 = t_dx * dz
        s14 = t_dy * dx; s15 = (f2_5 * dx * dy) * dz; s16 = t_dz * dx
        s17 = (t_dy + f1_2) * dy; s18 = t_dy * dz; s19 = t_dz * dy; s20 = (t_dz + f1_2) * dz

        ! Atom 2 (H1)
        dx = wx2(k) - cx; dy = wy2(k) - cy; dz = wz2(k) - cz
        dx2 = dx * dx; dy2 = dy * dy; dz2 = dz * dz
        r2 = m(lane) * (dx2 + dy2 + dz2) + (1.0_8 - m(lane))
        qm = m(lane) * wq2(k)
        inv_r = 1.0_8 / sqrt(r2); inv_r2 = inv_r * inv_r
        f0 = qm * inv_r * inv_r2; f1 = 3.0_8 * f0 * inv_r2; f1_2 = 2.0_8 * f1
        f2_5 = -5.0_8 * f1 * inv_r2
        f1_dx = f1 * dx; f1_dy = f1 * dy; f1_dz = f1 * dz
        t_dx = f2_5 * dx2 + f1; t_dy = f2_5 * dy2 + f1; t_dz = f2_5 * dz2 + f1
        s1  = s1  + qm * inv_r
        s2  = s2  - f0 * dx; s3 = s3 - f0 * dy; s4 = s4 - f0 * dz
        s5  = s5  + f1_dx * dx - f0; s6 = s6 + f1_dx * dy; s7 = s7 + f1_dx * dz
        s8  = s8  + f1_dy * dy - f0; s9 = s9 + f1_dy * dz; s10 = s10 + f1_dz * dz - f0
        s11 = s11 + (t_dx + f1_2) * dx; s12 = s12 + t_dx * dy; s13 = s13 + t_dx * dz
        s14 = s14 + t_dy * dx; s15 = s15 + (f2_5 * dx * dy) * dz; s16 = s16 + t_dz * dx
        s17 = s17 + (t_dy + f1_2) * dy; s18 = s18 + t_dy * dz; s19 = s19 + t_dz * dy; s20 = s20 + (t_dz + f1_2) * dz

        ! Atom 3 (H2)
        dx = wx3(k) - cx; dy = wy3(k) - cy; dz = wz3(k) - cz
        dx2 = dx * dx; dy2 = dy * dy; dz2 = dz * dz
        r2 = m(lane) * (dx2 + dy2 + dz2) + (1.0_8 - m(lane))
        qm = m(lane) * wq3(k)
        inv_r = 1.0_8 / sqrt(r2); inv_r2 = inv_r * inv_r
        f0 = qm * inv_r * inv_r2; f1 = 3.0_8 * f0 * inv_r2; f1_2 = 2.0_8 * f1
        f2_5 = -5.0_8 * f1 * inv_r2
        f1_dx = f1 * dx; f1_dy = f1 * dy; f1_dz = f1 * dz
        t_dx = f2_5 * dx2 + f1; t_dy = f2_5 * dy2 + f1; t_dz = f2_5 * dz2 + f1
        v(lane, 1)  = v(lane, 1)  + (s1  + qm * inv_r)
        v(lane, 2)  = v(lane, 2)  + (s2  - f0 * dx)
        v(lane, 3)  = v(lane, 3)  + (s3  - f0 * dy)
        v(lane, 4)  = v(lane, 4)  + (s4  - f0 * dz)
        v(lane, 5)  = v(lane, 5)  + (s5  + f1_dx * dx - f0)
        v(lane, 6)  = v(lane, 6)  + (s6  + f1_dx * dy)
        v(lane, 7)  = v(lane, 7)  + (s7  + f1_dx * dz)
        v(lane, 8)  = v(lane, 8)  + (s8  + f1_dy * dy - f0)
        v(lane, 9)  = v(lane, 9)  + (s9  + f1_dy * dz)
        v(lane, 10) = v(lane, 10) + (s10 + f1_dz * dz - f0)
        v(lane, 11) = v(lane, 11) + (s11 + (t_dx + f1_2) * dx)
        v(lane, 12) = v(lane, 12) + (s12 + t_dx * dy)
        v(lane, 13) = v(lane, 13) + (s13 + t_dx * dz)
        v(lane, 14) = v(lane, 14) + (s14 + t_dy * dx)
        v(lane, 15) = v(lane, 15) + (s15 + (f2_5 * dx * dy) * dz)
        v(lane, 16) = v(lane, 16) + (s16 + t_dz * dx)
        v(lane, 17) = v(lane, 17) + (s17 + (t_dy + f1_2) * dy)
        v(lane, 18) = v(lane, 18) + (s18 + t_dy * dz)
        v(lane, 19) = v(lane, 19) + (s19 + t_dz * dy)
        v(lane, 20) = v(lane, 20) + (s20 + (t_dz + f1_2) * dz)
      end do
    end do

    do lane = 1, 20
      acc(lane) = acc(lane) + sum(v(:, lane))
    end do

    do k = n_vec + 1, n
      dx = wx1(k) - rx; dy = wy1(k) - ry; dz = wz1(k) - rz
      or2 = dx * dx + dy * dy + dz * dz
      if (or2 > rcut2 .and. or2 <= rclrf2) then
        call lrf_accum_atom(wx1(k) - cx, wy1(k) - cy, wz1(k) - cz, wq1(k), acc)
        call lrf_accum_atom(wx2(k) - cx, wy2(k) - cy, wz2(k) - cz, wq2(k), acc)
        call lrf_accum_atom(wx3(k) - cx, wy3(k) - cy, wz3(k) - cz, wq3(k), acc)
      end if
    end do
  end subroutine lrf_accum_waters_range_simd

  !----------------------------------------------------------------------------
  ! One-sided, branch-free SIMD LRF accumulation of 3-atom waters onto (cx,cy,cz),
  ! including all waters k with:
  !   not_near(k) == 1.0_8  AND  ||(wx1(k),wy1(k),wz1(k)) - (rx,ry,rz)||^2 <= rclrf2.
  !----------------------------------------------------------------------------
  pure subroutine lrf_accum_waters_excl_simd( &
      n, wx1, wy1, wz1, wx2, wy2, wz2, wx3, wy3, wz3, wq1, wq2, wq3, &
      not_near, rx, ry, rz, cx, cy, cz, rclrf2, acc)
    integer, intent(in)    :: n
    real(8), intent(in)    :: wx1(*), wy1(*), wz1(*)
    real(8), intent(in)    :: wx2(*), wy2(*), wz2(*)
    real(8), intent(in)    :: wx3(*), wy3(*), wz3(*)
    real(8), intent(in)    :: wq1(*), wq2(*), wq3(*), not_near(*)
    real(8), intent(in)    :: rx, ry, rz, cx, cy, cz, rclrf2
    real(8), intent(inout) :: acc(20)

    integer, parameter :: VL = LRF_SIMD_VL
    real(8) :: v(VL, 20), m(VL), or2
    real(8) :: dx, dy, dz, dx2, dy2, dz2, r2, inv_r, inv_r2
    real(8) :: f0, f1, f1_2, f2_5, f1_dx, f1_dy, f1_dz, t_dx, t_dy, t_dz, qm
    real(8) :: s1, s2, s3, s4, s5, s6, s7, s8, s9, s10
    real(8) :: s11, s12, s13, s14, s15, s16, s17, s18, s19, s20
    integer :: base, lane, k, n_vec

    if (n <= 0) return
    v = 0.0_8
    n_vec = (n / VL) * VL

    do base = 0, n_vec - VL, VL
      do lane = 1, VL
        k = base + lane
        dx = wx1(k) - rx; dy = wy1(k) - ry; dz = wz1(k) - rz
        or2 = dx * dx + dy * dy + dz * dz
        if (or2 <= rclrf2) then
          m(lane) = not_near(k)
        else
          m(lane) = 0.0_8
        end if
      end do
      if (sum(m) == 0.0_8) cycle

      do lane = 1, VL
        k = base + lane
        ! Atom 1 (O)
        dx = wx1(k) - cx; dy = wy1(k) - cy; dz = wz1(k) - cz
        dx2 = dx * dx; dy2 = dy * dy; dz2 = dz * dz
        r2 = m(lane) * (dx2 + dy2 + dz2) + (1.0_8 - m(lane))
        qm = m(lane) * wq1(k)
        inv_r = 1.0_8 / sqrt(r2); inv_r2 = inv_r * inv_r
        f0 = qm * inv_r * inv_r2; f1 = 3.0_8 * f0 * inv_r2; f1_2 = 2.0_8 * f1
        f2_5 = -5.0_8 * f1 * inv_r2
        f1_dx = f1 * dx; f1_dy = f1 * dy; f1_dz = f1 * dz
        t_dx = f2_5 * dx2 + f1; t_dy = f2_5 * dy2 + f1; t_dz = f2_5 * dz2 + f1
        s1  = qm * inv_r
        s2  = -f0 * dx; s3 = -f0 * dy; s4 = -f0 * dz
        s5  = f1_dx * dx - f0; s6 = f1_dx * dy; s7 = f1_dx * dz
        s8  = f1_dy * dy - f0; s9 = f1_dy * dz; s10 = f1_dz * dz - f0
        s11 = (t_dx + f1_2) * dx; s12 = t_dx * dy; s13 = t_dx * dz
        s14 = t_dy * dx; s15 = (f2_5 * dx * dy) * dz; s16 = t_dz * dx
        s17 = (t_dy + f1_2) * dy; s18 = t_dy * dz; s19 = t_dz * dy; s20 = (t_dz + f1_2) * dz

        ! Atom 2 (H1)
        dx = wx2(k) - cx; dy = wy2(k) - cy; dz = wz2(k) - cz
        dx2 = dx * dx; dy2 = dy * dy; dz2 = dz * dz
        r2 = m(lane) * (dx2 + dy2 + dz2) + (1.0_8 - m(lane))
        qm = m(lane) * wq2(k)
        inv_r = 1.0_8 / sqrt(r2); inv_r2 = inv_r * inv_r
        f0 = qm * inv_r * inv_r2; f1 = 3.0_8 * f0 * inv_r2; f1_2 = 2.0_8 * f1
        f2_5 = -5.0_8 * f1 * inv_r2
        f1_dx = f1 * dx; f1_dy = f1 * dy; f1_dz = f1 * dz
        t_dx = f2_5 * dx2 + f1; t_dy = f2_5 * dy2 + f1; t_dz = f2_5 * dz2 + f1
        s1  = s1  + qm * inv_r
        s2  = s2  - f0 * dx; s3 = s3 - f0 * dy; s4 = s4 - f0 * dz
        s5  = s5  + f1_dx * dx - f0; s6 = s6 + f1_dx * dy; s7 = s7 + f1_dx * dz
        s8  = s8  + f1_dy * dy - f0; s9 = s9 + f1_dy * dz; s10 = s10 + f1_dz * dz - f0
        s11 = s11 + (t_dx + f1_2) * dx; s12 = s12 + t_dx * dy; s13 = s13 + t_dx * dz
        s14 = s14 + t_dy * dx; s15 = s15 + (f2_5 * dx * dy) * dz; s16 = s16 + t_dz * dx
        s17 = s17 + (t_dy + f1_2) * dy; s18 = s18 + t_dy * dz; s19 = s19 + t_dz * dy; s20 = s20 + (t_dz + f1_2) * dz

        ! Atom 3 (H2)
        dx = wx3(k) - cx; dy = wy3(k) - cy; dz = wz3(k) - cz
        dx2 = dx * dx; dy2 = dy * dy; dz2 = dz * dz
        r2 = m(lane) * (dx2 + dy2 + dz2) + (1.0_8 - m(lane))
        qm = m(lane) * wq3(k)
        inv_r = 1.0_8 / sqrt(r2); inv_r2 = inv_r * inv_r
        f0 = qm * inv_r * inv_r2; f1 = 3.0_8 * f0 * inv_r2; f1_2 = 2.0_8 * f1
        f2_5 = -5.0_8 * f1 * inv_r2
        f1_dx = f1 * dx; f1_dy = f1 * dy; f1_dz = f1 * dz
        t_dx = f2_5 * dx2 + f1; t_dy = f2_5 * dy2 + f1; t_dz = f2_5 * dz2 + f1
        v(lane, 1)  = v(lane, 1)  + (s1  + qm * inv_r)
        v(lane, 2)  = v(lane, 2)  + (s2  - f0 * dx)
        v(lane, 3)  = v(lane, 3)  + (s3  - f0 * dy)
        v(lane, 4)  = v(lane, 4)  + (s4  - f0 * dz)
        v(lane, 5)  = v(lane, 5)  + (s5  + f1_dx * dx - f0)
        v(lane, 6)  = v(lane, 6)  + (s6  + f1_dx * dy)
        v(lane, 7)  = v(lane, 7)  + (s7  + f1_dx * dz)
        v(lane, 8)  = v(lane, 8)  + (s8  + f1_dy * dy - f0)
        v(lane, 9)  = v(lane, 9)  + (s9  + f1_dy * dz)
        v(lane, 10) = v(lane, 10) + (s10 + f1_dz * dz - f0)
        v(lane, 11) = v(lane, 11) + (s11 + (t_dx + f1_2) * dx)
        v(lane, 12) = v(lane, 12) + (s12 + t_dx * dy)
        v(lane, 13) = v(lane, 13) + (s13 + t_dx * dz)
        v(lane, 14) = v(lane, 14) + (s14 + t_dy * dx)
        v(lane, 15) = v(lane, 15) + (s15 + (f2_5 * dx * dy) * dz)
        v(lane, 16) = v(lane, 16) + (s16 + t_dz * dx)
        v(lane, 17) = v(lane, 17) + (s17 + (t_dy + f1_2) * dy)
        v(lane, 18) = v(lane, 18) + (s18 + t_dy * dz)
        v(lane, 19) = v(lane, 19) + (s19 + t_dz * dy)
        v(lane, 20) = v(lane, 20) + (s20 + (t_dz + f1_2) * dz)
      end do
    end do

    do lane = 1, 20
      acc(lane) = acc(lane) + sum(v(:, lane))
    end do

    do k = n_vec + 1, n
      if (not_near(k) > 0.5_8) then
        dx = wx1(k) - rx; dy = wy1(k) - ry; dz = wz1(k) - rz
        or2 = dx * dx + dy * dy + dz * dz
        if (or2 <= rclrf2) then
          call lrf_accum_atom(wx1(k) - cx, wy1(k) - cy, wz1(k) - cz, wq1(k), acc)
          call lrf_accum_atom(wx2(k) - cx, wy2(k) - cy, wz2(k) - cz, wq2(k), acc)
          call lrf_accum_atom(wx3(k) - cx, wy3(k) - cy, wz3(k) - cz, wq3(k), acc)
        end if
      end if
    end do
  end subroutine lrf_accum_waters_excl_simd

  !----------------------------------------------------------------------------
  ! One-sided, branch-free SIMD LRF accumulation of flattened solute atoms
  ! onto target center (cx, cy, cz), including all atoms k with:
  !   rcut2 < ||(arx(k), ary(k), arz(k)) - (rx, ry, rz)||^2 <= rclrf2.
  !----------------------------------------------------------------------------
  pure subroutine lrf_accum_atoms_range_simd( &
      n, ax, ay, az, aq, arx, ary, arz, &
      rx, ry, rz, cx, cy, cz, rcut2, rclrf2, acc)
    integer, intent(in)    :: n
    real(8), intent(in)    :: ax(*), ay(*), az(*), aq(*)
    real(8), intent(in)    :: arx(*), ary(*), arz(*)
    real(8), intent(in)    :: rx, ry, rz, cx, cy, cz, rcut2, rclrf2
    real(8), intent(inout) :: acc(20)

    integer, parameter :: VL = LRF_SIMD_VL
    real(8) :: v(VL, 20), m(VL), sr2
    real(8) :: dx, dy, dz, dx2, dy2, dz2, r2, inv_r, inv_r2
    real(8) :: f0, f1, f1_2, f2_5, f1_dx, f1_dy, f1_dz, t_dx, t_dy, t_dz, qm
    integer :: base, lane, k, n_vec

    if (n <= 0) return
    v = 0.0_8
    n_vec = (n / VL) * VL

    do base = 0, n_vec - VL, VL
      do lane = 1, VL
        k = base + lane
        dx = arx(k) - rx; dy = ary(k) - ry; dz = arz(k) - rz
        sr2 = dx * dx + dy * dy + dz * dz
        if (sr2 > rcut2 .and. sr2 <= rclrf2) then
          m(lane) = 1.0_8
        else
          m(lane) = 0.0_8
        end if
      end do
      if (sum(m) == 0.0_8) cycle

      do lane = 1, VL
        k = base + lane
        dx = ax(k) - cx; dy = ay(k) - cy; dz = az(k) - cz
        dx2 = dx * dx; dy2 = dy * dy; dz2 = dz * dz
        r2 = m(lane) * (dx2 + dy2 + dz2) + (1.0_8 - m(lane))
        qm = m(lane) * aq(k)
        inv_r = 1.0_8 / sqrt(r2); inv_r2 = inv_r * inv_r
        f0 = qm * inv_r * inv_r2; f1 = 3.0_8 * f0 * inv_r2; f1_2 = 2.0_8 * f1
        f2_5 = -5.0_8 * f1 * inv_r2
        f1_dx = f1 * dx; f1_dy = f1 * dy; f1_dz = f1 * dz
        t_dx = f2_5 * dx2 + f1; t_dy = f2_5 * dy2 + f1; t_dz = f2_5 * dz2 + f1
        v(lane, 1)  = v(lane, 1)  + qm * inv_r
        v(lane, 2)  = v(lane, 2)  - f0 * dx
        v(lane, 3)  = v(lane, 3)  - f0 * dy
        v(lane, 4)  = v(lane, 4)  - f0 * dz
        v(lane, 5)  = v(lane, 5)  + f1_dx * dx - f0
        v(lane, 6)  = v(lane, 6)  + f1_dx * dy
        v(lane, 7)  = v(lane, 7)  + f1_dx * dz
        v(lane, 8)  = v(lane, 8)  + f1_dy * dy - f0
        v(lane, 9)  = v(lane, 9)  + f1_dy * dz
        v(lane, 10) = v(lane, 10) + f1_dz * dz - f0
        v(lane, 11) = v(lane, 11) + (t_dx + f1_2) * dx
        v(lane, 12) = v(lane, 12) + t_dx * dy
        v(lane, 13) = v(lane, 13) + t_dx * dz
        v(lane, 14) = v(lane, 14) + t_dy * dx
        v(lane, 15) = v(lane, 15) + (f2_5 * dx * dy) * dz
        v(lane, 16) = v(lane, 16) + t_dz * dx
        v(lane, 17) = v(lane, 17) + (t_dy + f1_2) * dy
        v(lane, 18) = v(lane, 18) + t_dy * dz
        v(lane, 19) = v(lane, 19) + t_dz * dy
        v(lane, 20) = v(lane, 20) + (t_dz + f1_2) * dz
      end do
    end do

    do lane = 1, 20
      acc(lane) = acc(lane) + sum(v(:, lane))
    end do

    do k = n_vec + 1, n
      dx = arx(k) - rx; dy = ary(k) - ry; dz = arz(k) - rz
      sr2 = dx * dx + dy * dy + dz * dz
      if (sr2 > rcut2 .and. sr2 <= rclrf2) then
        call lrf_accum_atom(ax(k) - cx, ay(k) - cy, az(k) - cz, aq(k), acc)
      end if
    end do
  end subroutine lrf_accum_atoms_range_simd

  !----------------------------------------------------------------------------
  ! One-sided, branch-free SIMD LRF accumulation of flattened solute atoms
  ! onto target center (cx, cy, cz), including all atoms k with:
  !   not_near(k) == 1.0_8  AND  ||(arx(k),ary(k),arz(k)) - (rx,ry,rz)||^2 <= rclrf2.
  !----------------------------------------------------------------------------
  pure subroutine lrf_accum_atoms_excl_simd( &
      n, ax, ay, az, aq, arx, ary, arz, &
      not_near, rx, ry, rz, cx, cy, cz, rclrf2, acc)
    integer, intent(in)    :: n
    real(8), intent(in)    :: ax(*), ay(*), az(*), aq(*)
    real(8), intent(in)    :: arx(*), ary(*), arz(*), not_near(*)
    real(8), intent(in)    :: rx, ry, rz, cx, cy, cz, rclrf2
    real(8), intent(inout) :: acc(20)

    integer, parameter :: VL = LRF_SIMD_VL
    real(8) :: v(VL, 20), m(VL), sr2
    real(8) :: dx, dy, dz, dx2, dy2, dz2, r2, inv_r, inv_r2
    real(8) :: f0, f1, f1_2, f2_5, f1_dx, f1_dy, f1_dz, t_dx, t_dy, t_dz, qm
    integer :: base, lane, k, n_vec

    if (n <= 0) return
    v = 0.0_8
    n_vec = (n / VL) * VL

    do base = 0, n_vec - VL, VL
      do lane = 1, VL
        k = base + lane
        dx = arx(k) - rx; dy = ary(k) - ry; dz = arz(k) - rz
        sr2 = dx * dx + dy * dy + dz * dz
        if (sr2 <= rclrf2) then
          m(lane) = not_near(k)
        else
          m(lane) = 0.0_8
        end if
      end do
      if (sum(m) == 0.0_8) cycle

      do lane = 1, VL
        k = base + lane
        dx = ax(k) - cx; dy = ay(k) - cy; dz = az(k) - cz
        dx2 = dx * dx; dy2 = dy * dy; dz2 = dz * dz
        r2 = m(lane) * (dx2 + dy2 + dz2) + (1.0_8 - m(lane))
        qm = m(lane) * aq(k)
        inv_r = 1.0_8 / sqrt(r2); inv_r2 = inv_r * inv_r
        f0 = qm * inv_r * inv_r2; f1 = 3.0_8 * f0 * inv_r2; f1_2 = 2.0_8 * f1
        f2_5 = -5.0_8 * f1 * inv_r2
        f1_dx = f1 * dx; f1_dy = f1 * dy; f1_dz = f1 * dz
        t_dx = f2_5 * dx2 + f1; t_dy = f2_5 * dy2 + f1; t_dz = f2_5 * dz2 + f1
        v(lane, 1)  = v(lane, 1)  + qm * inv_r
        v(lane, 2)  = v(lane, 2)  - f0 * dx
        v(lane, 3)  = v(lane, 3)  - f0 * dy
        v(lane, 4)  = v(lane, 4)  - f0 * dz
        v(lane, 5)  = v(lane, 5)  + f1_dx * dx - f0
        v(lane, 6)  = v(lane, 6)  + f1_dx * dy
        v(lane, 7)  = v(lane, 7)  + f1_dx * dz
        v(lane, 8)  = v(lane, 8)  + f1_dy * dy - f0
        v(lane, 9)  = v(lane, 9)  + f1_dy * dz
        v(lane, 10) = v(lane, 10) + f1_dz * dz - f0
        v(lane, 11) = v(lane, 11) + (t_dx + f1_2) * dx
        v(lane, 12) = v(lane, 12) + t_dx * dy
        v(lane, 13) = v(lane, 13) + t_dx * dz
        v(lane, 14) = v(lane, 14) + t_dy * dx
        v(lane, 15) = v(lane, 15) + (f2_5 * dx * dy) * dz
        v(lane, 16) = v(lane, 16) + t_dz * dx
        v(lane, 17) = v(lane, 17) + (t_dy + f1_2) * dy
        v(lane, 18) = v(lane, 18) + t_dy * dz
        v(lane, 19) = v(lane, 19) + t_dz * dy
        v(lane, 20) = v(lane, 20) + (t_dz + f1_2) * dz
      end do
    end do

    do lane = 1, 20
      acc(lane) = acc(lane) + sum(v(:, lane))
    end do

    do k = n_vec + 1, n
      if (not_near(k) > 0.5_8) then
        dx = arx(k) - rx; dy = ary(k) - ry; dz = arz(k) - rz
        sr2 = dx * dx + dy * dy + dz * dz
        if (sr2 <= rclrf2) then
          call lrf_accum_atom(ax(k) - cx, ay(k) - cy, az(k) - cz, aq(k), acc)
        end if
      end if
    end do
  end subroutine lrf_accum_atoms_excl_simd

  ! Unpack 20 symmetric components and ADD to full Q6 phi0, phi1(3), phi2(9), phi3(27)
  pure subroutine lrf_unpack_add(s, phi0, phi1, phi2, phi3)
    real(8), intent(in)    :: s(20)
    real(8), intent(inout) :: phi0
    real(8), intent(inout) :: phi1(3)
    real(8), intent(inout) :: phi2(9)
    real(8), intent(inout) :: phi3(27)

    phi0    = phi0    + s(1)
    phi1(1) = phi1(1) + s(2)
    phi1(2) = phi1(2) + s(3)
    phi1(3) = phi1(3) + s(4)

    phi2(1) = phi2(1) + s(5)
    phi2(2) = phi2(2) + s(6)
    phi2(3) = phi2(3) + s(7)
    phi2(4) = phi2(4) + s(6)
    phi2(5) = phi2(5) + s(8)
    phi2(6) = phi2(6) + s(9)
    phi2(7) = phi2(7) + s(7)
    phi2(8) = phi2(8) + s(9)
    phi2(9) = phi2(9) + s(10)

    phi3(1)  = phi3(1)  + s(11)
    phi3(2)  = phi3(2)  + s(12)
    phi3(3)  = phi3(3)  + s(13)
    phi3(4)  = phi3(4)  + s(12)
    phi3(5)  = phi3(5)  + s(14)
    phi3(6)  = phi3(6)  + s(15)
    phi3(7)  = phi3(7)  + s(13)
    phi3(8)  = phi3(8)  + s(15)
    phi3(9)  = phi3(9)  + s(16)
    phi3(10) = phi3(10) + s(12)
    phi3(11) = phi3(11) + s(14)
    phi3(12) = phi3(12) + s(15)
    phi3(13) = phi3(13) + s(14)
    phi3(14) = phi3(14) + s(17)
    phi3(15) = phi3(15) + s(18)
    phi3(16) = phi3(16) + s(15)
    phi3(17) = phi3(17) + s(18)
    phi3(18) = phi3(18) + s(19)
    phi3(19) = phi3(19) + s(13)
    phi3(20) = phi3(20) + s(15)
    phi3(21) = phi3(21) + s(16)
    phi3(22) = phi3(22) + s(15)
    phi3(23) = phi3(23) + s(18)
    phi3(24) = phi3(24) + s(19)
    phi3(25) = phi3(25) + s(16)
    phi3(26) = phi3(26) + s(19)
    phi3(27) = phi3(27) + s(20)
  end subroutine lrf_unpack_add

  !----------------------------------------------------------------------------
  ! Verlet buffer skin displacement check: rebuild if 2 * max_disp > skin
  !----------------------------------------------------------------------------
  pure subroutine verlet_check_rebuild(natom, x, x_ref, skin, need_rebuild)
    integer, intent(in)  :: natom
    real(8), intent(in)  :: x(3*natom), x_ref(3*natom)
    real(8), intent(in)  :: skin
    logical, intent(out) :: need_rebuild

    integer :: i, i3
    real(8) :: dx, dy, dz, d2, thresh2

    thresh2 = 0.25_8 * skin * skin
    need_rebuild = .false.
    do i = 1, natom
      i3 = 3 * i - 3
      dx = x(i3 + 1) - x_ref(i3 + 1)
      dy = x(i3 + 2) - x_ref(i3 + 2)
      dz = x(i3 + 3) - x_ref(i3 + 3)
      d2 = dx * dx + dy * dy + dz * dz
      if (d2 > thresh2) then
        need_rebuild = .true.
        return
      end if
    end do
  end subroutine verlet_check_rebuild

end module CELL_LIST
